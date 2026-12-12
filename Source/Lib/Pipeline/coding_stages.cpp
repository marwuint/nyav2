#include "Codec/adaptive_quantization.hpp"
#include "Codec/decision_log.hpp"
#include "Codec/delta_q.hpp"
#include "Codec/inter_frame.hpp"
#include "Codec/loop_filter.hpp"
#include "Codec/mode_decision.hpp"
#include "Codec/motion_estimation.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/segmentation.hpp"
#include "Codec/stream_headers.hpp"
#include "Codec/temporal_filter.hpp"
#include "Codec/tile_writer.hpp"
#include "Codec/tip_prediction.hpp"
#include "Codec/tpl.hpp"
#include "Pipeline/digest.hpp"
#include "Pipeline/stages.hpp"
#include "Runtime/object_pool.hpp"

#include <algorithm>
#include <concepts>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <variant>

// The stages that code a picture, from rate control to packetization: every block is coded as
// an intra block, in key and inter frames alike, and filtered by the in-loop filters
// `Codec/loop_filter.hpp` describes.

namespace nyav2 {

namespace {

// Constant quality: the picture manager chose the quantizer, in decode order, because later
// frame headers read it (RefBaseQIdx). This stage runs what needs it: the temporal filter of a
// key or base-layer picture (Codec/temporal_filter.hpp), one strip per unit, and then the
// superblock priors of the temporal dependency model (Codec/tpl.hpp).
class RateControl final : public ParallelStage {
  public:
    explicit RateControl(SequenceControl const& sequence)
        : sequence_(sequence)
        // One per worker, and one for a caller that helps, when the encoder's filter runs.
        , scratch_(
              temporal_filter_enabled(sequence) && sequence.lookahead_tools.prefilter == nullptr
                  ? static_cast<size_t>(sequence.thread_count) + 1
                  : 0,
              [](size_t) {
                  return FilterScratch();
              }
          ) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        bool const strips = picture.filter_buffer && sequence_.lookahead_tools.prefilter == nullptr;
        return {
            .rows = strips ? filter_strip_count(sequence_) : 1,
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        if (!picture.filter_buffer) {
            return;
        }
        if (TemporalPrefilter const* const prefilter = sequence_.lookahead_tools.prefilter) {
            std::inplace_vector<PrefilterNeighbour, max_filter_neighbours> neighbours;
            for (SourceReference const& neighbour : picture.filter_neighbours) {
                neighbours.push_back({
                    .distance = static_cast<int>(neighbour.display_order - picture.display_order),
                    .source = &neighbour.picture->source,
                });
            }
            prefilter
                ->filter(picture.source, neighbours, sequence_.bit_depth, *picture.filter_buffer);
            return;
        }
        PoolPtr<FilterScratch> scratch = scratch_.try_acquire();
        NY_ASSERT(static_cast<bool>(scratch));
        filter_strip(
            sequence_,
            picture,
            filter_strength(picture.noise_q8, picture.qindex, sequence_.bit_depth),
            row,
            *scratch,
            *picture.filter_buffer
        );
    }

    void finish(PictureControl& picture) const override {
        picture.digest = digest_mix(picture.digest, static_cast<uint64_t>(picture.qindex));
        if (picture.filter_buffer) {
            // Nothing reads the original any more: the analysis of the pictures after this one
            // is done, and no other picture is filtered with it.
            std::swap(picture.source, *picture.filter_buffer);
            picture.filter_buffer.reset();
            extend_borders(picture.source);
            ConstPlaneView const luma = std::as_const(picture.source).coded_plane(0);
            picture.source_pyramid.build(luma, motion_kernels(*sequence_.kernels));
            for (int y = 0; y < luma.height; ++y) {
                uint64_t sum = 0;
                for (Sample const sample : luma.row(y)) {
                    sum = (sum * 31) + sample;
                }
                picture.digest = digest_mix(picture.digest, sum);
            }
        }
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        tpl_superblock_priors(grid, picture, picture.superblock_priors);
        adaptive_quantization(sequence_, picture);
        for (SuperblockCell const& cell : picture.superblock_priors) {
            picture.digest = digest_mix(
                picture.digest,
                (uint64_t{cell.lambda_scale_q4} << 8U) | static_cast<uint8_t>(cell.qindex_offset)
            );
        }
    }

  private:
    SequenceControl const& sequence_;
    // Taking a scratch is the only thing a unit shares with the others.
    mutable ObjectPool<FilterScratch> scratch_;
};

// Per-picture setup of mode decision: the quantizer tables and lambda, the decision map, later
// the motion-field projection.
class ModeDecisionConfiguration final : public ParallelStage {
  public:
    explicit ModeDecisionConfiguration(SequenceControl const& sequence)
        : sequence_(sequence)
        // One per worker, and one for a caller that helps.
        , scratch_(static_cast<size_t>(sequence.thread_count) + 1, [](size_t) {
            return Scratch();
        }) {}

    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        load_frame_cdfs(grid, picture);
        {
            PoolPtr<Scratch> scratch = scratch_.try_acquire();
            NY_ASSERT(static_cast<bool>(scratch));
            // The references are reconstructed: the frame's filter is chosen on them, before
            // the frame's tools are derived from its header.
            if (!picture.is_intra() && picture.features.inter_frame_filter != 0) {
                if (!scratch->motion) {
                    scratch->motion.emplace();
                }
                picture.frame.inter.interpolation_filter =
                    choose_interpolation_filter(grid, picture, *scratch->motion);
            }
            prepare_mode_decision(grid, picture, scratch->field);
        }
        prepare_superblock_quantizers(grid, picture);
        choose_loop_filters(grid, picture);
        PictureFeatures const& features = picture.features;
        for (uint8_t const level : {
                 features.ext_partition_level,
                 features.rect_partition_level,
                 features.partition_early_exit,
                 features.intra_angle_delta_level,
                 features.intra_gradient_pruning,
                 features.intra_luma_exact_count,
                 features.intra_luma_refine_count,
                 features.intra_chroma_level,
                 features.intra_chroma_exact_count,
                 features.tx_partition_level,
                 features.tx_type_level,
                 features.tx_type_early_exit,
                 features.motion_search_level,
             }) {
            picture.digest = digest_mix(picture.digest, level);
        }
    }

  private:
    struct Scratch {
        MotionFieldScratch field;
        // Motion estimation for the frame's filter choice, made when a picture first asks.
        std::optional<SuperblockMotion> motion;
    };

    SequenceControl const& sequence_;
    // Taking a scratch is the only thing a unit shares with the others.
    mutable ObjectPool<Scratch> scratch_;
};

// Mode decision and reconstruction, one superblock per unit, in wavefront order.
class EncDec final : public ParallelStage {
  public:
    explicit EncDec(SequenceControl const& sequence)
        : sequence_(sequence)
        // One per worker, and one for a caller that helps.
        , scratch_(static_cast<size_t>(sequence.thread_count) + 1, [&sequence](size_t) {
            return ModeDecisionScratch(sequence);
        }) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        return {
            .rows = grid.sb_rows,
            .cols = grid.sb_cols,
            .dependency = UnitDependency::Wavefront,
        };
    }

    void run_unit(PictureControl& picture, int row, int col) const override {
        PoolPtr<ModeDecisionScratch> scratch = scratch_.try_acquire();
        NY_ASSERT(static_cast<bool>(scratch));
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        decide_superblock(grid, picture, *scratch, row, col);
        int const index = grid.superblock_index(row, col);
        picture.coding->superblocks[static_cast<size_t>(index)].digest =
            digest_mix(picture.digest, static_cast<uint64_t>(index));
    }

    // CurrentQIndex as the decoder derives it, which the deblocking filter reads.
    void finish(PictureControl& picture) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        choose_aq_segments(grid, picture);
        settle_delta_q(grid, picture);
    }

  private:
    SequenceControl const& sequence_;
    // Taking a scratch is the only thing a unit shares with the others.
    mutable ObjectPool<ModeDecisionScratch> scratch_;
};

// Deblocking in two passes over the superblock rows: unit (row, 0) filters the row's vertical
// edges and unit (row, 1) its horizontal edges, which reach into the row above.
class Deblock final : public ParallelStage {
  public:
    explicit Deblock(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        return {
            .rows = sequence_.for_frame(picture.is_intra()).sb_rows,
            .cols = 2,
            .dependency = UnitDependency::TwoPass,
        };
    }

    void run_unit(PictureControl& picture, int row, int col) const override {
        EdgeDirection const edges = col == 0 ? EdgeDirection::Vertical : EdgeDirection::Horizontal;
        deblock_superblock_row(sequence_.for_frame(picture.is_intra()), picture, edges, row);
    }

  private:
    SequenceControl const& sequence_;
};

// The statistics pass in front of a filter whose parameters are searched (`FilterSearchPass`):
// its units measure at the same time, and `finish`, which runs alone after the last of them,
// decides the parameters. The filter's stage starts after that. A picture that does not search
// passes through as one empty unit.
class FilterSearch final : public ParallelStage {
  public:
    FilterSearch(SequenceControl const& sequence, FilterSearchPass const& pass)
        : sequence_(sequence)
        , pass_(pass)
        // One per worker, and one for a caller that helps.
        , scratch_(static_cast<size_t>(sequence.thread_count) + 1, [](size_t) {
            return FilterSearchScratch();
        }) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        return {
            .rows = std::max(pass_.units(sequence_.for_frame(picture.is_intra()), picture), 1),
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        if (pass_.units(grid, picture) == 0) {
            return;
        }
        PoolPtr<FilterSearchScratch> scratch = scratch_.try_acquire();
        NY_ASSERT(static_cast<bool>(scratch));
        pass_.measure(grid, picture, *scratch, row);
    }

    void finish(PictureControl& picture) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        if (pass_.units(grid, picture) != 0) {
            pass_.decide(grid, picture);
        }
    }

  private:
    SequenceControl const& sequence_;
    FilterSearchPass const& pass_;
    // Taking a scratch is the only thing a unit shares with the others.
    mutable ObjectPool<FilterSearchScratch> scratch_;
};

// Statistics are private to each unit of the pooled coding state. Only the last worker
// decides the frame parameters, before any row of the next stage can read them.
template<auto Member, class Scratch = std::monostate>
class ParameterSearch final : public ParallelStage {
  public:
    explicit ParameterSearch(SequenceControl const& sequence)
        : sequence_(sequence)
        , scratch_(has_scratch ? static_cast<size_t>(sequence.thread_count) + 1 : 0, [](size_t) {
            return Scratch{};
        }) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        auto const& search = picture.coding->filters.*Member;
        return {.rows = search.level == 0 ? 1 : sequence_.for_frame(picture.is_intra()).sb_rows};
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        auto& search = picture.coding->filters.*Member;
        if (search.level == 0) {
            return;
        }
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        if constexpr (has_scratch) {
            auto scratch = scratch_.try_acquire();
            NY_ASSERT(static_cast<bool>(scratch));
            search.measure(grid, picture, row, *scratch);
        } else {
            search.measure(grid, picture, row);
        }
    }

    void finish(PictureControl& picture) const override {
        (picture.coding->filters.*Member).decide(sequence_.for_frame(picture.is_intra()), picture);
    }

  private:
    static constexpr bool has_scratch = !std::same_as<Scratch, std::monostate>;
    SequenceControl const& sequence_;
    mutable ObjectPool<Scratch> scratch_;
};

// A filter whose superblock rows are independent of each other once the previous filter has
// finished the picture (see `Codec/loop_filter.hpp`).
class RowFilter : public ParallelStage {
  public:
    using Filter = void (*)(SequenceControl const&, PictureControl&, int);

    RowFilter(SequenceControl const& sequence, Filter filter)
        : sequence_(sequence)
        , filter_(filter) {}

    [[nodiscard]] WorkShape shape(PictureControl const& picture) const override {
        return {
            .rows = sequence_.for_frame(picture.is_intra()).sb_rows,
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        filter_(sequence_.for_frame(picture.is_intra()), picture, row);
    }

  protected:
    [[nodiscard]] SequenceControl const& sequence() const {
        return sequence_;
    }

  private:
    SequenceControl const& sequence_;
    Filter filter_;
};

// Folds the coded samples of every plane into `digest`, four samples at a time.
[[nodiscard]] uint64_t digest_samples(uint64_t digest, Picture const& picture) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        ConstPlaneView const view = picture.coded_plane(plane);
        for (int y = 0; y < view.height; ++y) {
            std::span<Sample const> const row = view.row(y);
            uint64_t word = 0;
            for (size_t x = 0; x < row.size(); ++x) {
                word = (word << 16U) | row[x];
                if (x % 4 == 3 || x + 1 == row.size()) {
                    digest = digest_mix(digest, word);
                    word = 0;
                }
            }
        }
    }
    return digest;
}

// The last in-loop filter. When it is done the reconstruction is final, so this stage publishes
// it with the motion field to the pictures that refer to this one.
class Gdf final : public RowFilter {
  public:
    explicit Gdf(StageContext const& context)
        : RowFilter(context.sequence, gdf_superblock_row)
        , pipeline_(context.pipeline)
        , reconstructions_(context.reconstructions) {}

    void finish(PictureControl& picture) const override {
        for (SuperblockState const& superblock : picture.coding->superblocks) {
            picture.digest = digest_mix(picture.digest, superblock.digest);
        }
        // In an all-intra stream the filters change no bit of the stream, so the digest holds
        // their output for the determinism test.
        if (sequence().inter_tools.tip && !picture.is_intra()) {
            choose_tip_output(sequence().for_frame(false), picture);
        }
        picture.digest = digest_samples(picture.digest, *picture.reconstruction);
        if (reconstructions_ != nullptr) {
            reconstructions_->push(copy_visible(picture));
        }
        extend_borders(*picture.reconstruction);
        if (picture.plan.is_reference) {
            picture.reference->motion_pyramid().build(
                std::as_const(*picture.reconstruction).coded_plane(0),
                motion_kernels(*sequence().kernels)
            );
        }
        save_motion_field(sequence().for_frame(picture.is_intra()), picture);
        picture.reference->publish_reconstruction(
            std::move(picture.reconstruction),
            picture.digest,
            filter_memory(picture)
        );
        pipeline_.wake(StageId::PictureManager);
    }

  private:
    [[nodiscard]] static ReconstructedPicture copy_visible(PictureControl const& picture) {
        ReconstructedPicture copy{.display_order = picture.display_order, .samples = {}};
        Picture const& reconstruction = *picture.reconstruction;
        for (int plane = 0; plane < reconstruction.plane_count(); ++plane) {
            ConstPlaneView const view = reconstruction.plane(plane);
            for (int y = 0; y < view.height; ++y) {
                std::ranges::copy(view.row(y), std::back_inserter(copy.samples));
            }
        }
        return copy;
    }

    Pipeline& pipeline_;
    ReconstructionQueue* reconstructions_;
};

// Writes the tile data, one tile per unit. It runs after the filters because their parameters
// are coded inside the tiles.
class EntropyCoding final : public ParallelStage {
  public:
    explicit EntropyCoding(StageContext const& context)
        : sequence_(context.sequence)
        , pipeline_(context.pipeline) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {
            .rows = static_cast<int>(sequence_.tiles.size()),
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        write_tile(grid, picture, row);
        auto const tile = static_cast<size_t>(row);
        std::span const alternatives{picture.frame.primary_alternatives};
        for (size_t i = 0; i < alternatives.size(); ++i) {
            picture.coding->tile_trial_bytes[tile][i] =
                static_cast<uint32_t>(tile_bytes(grid, picture, row, alternatives[i].cdf_sources));
        }
    }

    // The picture is coded: it gives back the coding state, lets go of its references, and
    // then publishes its saved CDFs, which tells the picture manager it is finished.
    void finish(PictureControl& picture) const override {
        SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
        choose_primary_reference(grid, picture);
        write_temporal_unit(grid, picture);
        for (uint8_t const byte : picture.temporal_unit) {
            picture.digest = digest_mix(picture.digest, byte);
        }
        keep_superblock_rates(grid, picture);
        save_frame_cdfs(grid, picture);
        picture.coding.reset();
        picture.references.clear();
        picture.reference->set_coded_bits(8 * std::ssize(picture.temporal_unit));
        picture.reference->publish_entropy();
        picture.reference.reset();
        pipeline_.wake(StageId::PictureManager);
    }

  private:
    // The primary reference by comparison (AVM encoder.c, the primary_ref_frame loop): where
    // the tiles take fewer bytes from an alternative's CDFs than from the derived reference's,
    // the frame signals the best alternative and its tiles are coded again from those CDFs,
    // which also become the ones it saves. A tie keeps the earlier candidate. From level 3 of
    // `primary_ref_search` the best alternative is signalled whatever the derived one takes.
    static void choose_primary_reference(SequenceControl const& grid, PictureControl& picture) {
        std::span const alternatives{picture.frame.primary_alternatives};
        CodingState const& coding = *picture.coding;
        size_t least = std::numeric_limits<size_t>::max();
        if (picture.features.primary_ref_search < 3) {
            least = 0;
            for (std::vector<uint8_t> const& tile : coding.tiles) {
                least += tile.size();
            }
        }
        PrimaryAlternative const* best = nullptr;
        for (size_t i = 0; i < alternatives.size(); ++i) {
            size_t bytes = 0;
            for (auto const& trials : coding.tile_trial_bytes) {
                bytes += trials[i];
            }
            if (bytes < least) {
                least = bytes;
                best = &alternatives[i];
            }
        }
        if (best == nullptr) {
            return;
        }
        signal_primary_reference(picture, *best);
        load_frame_cdfs(grid, picture);
        for (int tile = 0; std::cmp_less(tile, coding.tiles.size()); ++tile) {
            write_tile(grid, picture, tile);
        }
    }

    SequenceControl const& sequence_;
    Pipeline& pipeline_;
};

// Emits packets in decode order, and hands the decisions mode decision collected to the sink.
class Packetization final : public OrderedStage {
  public:
    Packetization(SequenceControl const& sequence, PacketQueue& output)
        : sequence_(sequence)
        , output_(output) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Decode;
    }

    void process(PicturePtr picture, Emitter& /*out*/) override {
        if (DecisionSink* const sink = sequence_.decisions.sink) {
            sink->picture(collect_decisions(sequence_.for_frame(picture->is_intra()), *picture));
        }
        if (sequence_.rate_control.buffer.padding) {
            auto& unit = picture->temporal_unit;
            size_t const coded = unit.size();
            pad_cbr(sequence_.rate_control, picture->decode_order, bits_sent_, unit);
            bits_sent_ += 8 * std::ssize(unit);
            for (uint8_t const byte : std::span(unit).subspan(coded)) {
                picture->digest = digest_mix(picture->digest, byte);
            }
        }
        stream_digest_ = digest_mix(stream_digest_, picture->digest);
        output_.push({
            .decode_order = picture->decode_order,
            .display_order = picture->display_order,
            .type = picture->type,
            .temporal_layer = picture->temporal_layer,
            .qindex = picture->qindex,
            .scene_cut = picture->scene_cut,
            .first_pass = picture->first_pass.stats,
            .data = std::move(picture->temporal_unit),
            .digest = stream_digest_,
        });
    }

    void flush(Emitter& /*out*/) override {
        output_.close();
    }

  private:
    SequenceControl const& sequence_;
    PacketQueue& output_;
    int64_t bits_sent_ = 0;
    uint64_t stream_digest_ = 0;
};

} // namespace

void install_coding_stages(StageContext const& context) {
    Pipeline& pipeline = context.pipeline;
    SequenceControl const& sequence = context.sequence;
    pipeline.set_stage(StageId::RateControl, std::make_unique<RateControl>(sequence));
    pipeline.set_stage(
        StageId::ModeDecisionConfiguration,
        std::make_unique<ModeDecisionConfiguration>(sequence)
    );
    pipeline.set_stage(StageId::EncDec, std::make_unique<EncDec>(sequence));
    pipeline.set_stage(
        StageId::DeblockSearch,
        std::make_unique<FilterSearch>(sequence, deblock_search_pass)
    );
    pipeline.set_stage(StageId::Deblock, std::make_unique<Deblock>(sequence));
    pipeline.set_stage(
        StageId::CdefSearch,
        std::make_unique<FilterSearch>(sequence, cdef_search_pass)
    );
    pipeline.set_stage(StageId::Cdef, std::make_unique<RowFilter>(sequence, cdef_superblock_row));
    pipeline.set_stage(
        StageId::CcsoSearch,
        std::make_unique<ParameterSearch<&LoopFilterState::ccso_search>>(sequence)
    );
    pipeline.set_stage(StageId::Ccso, std::make_unique<RowFilter>(sequence, ccso_superblock_row));
    pipeline.set_stage(
        StageId::LoopRestorationSearch,
        std::make_unique<ParameterSearch<&LoopFilterState::restoration_search, RestorationScratch>>(
            sequence
        )
    );
    pipeline.set_stage(
        StageId::LoopRestoration,
        std::make_unique<RowFilter>(sequence, restore_superblock_row)
    );
    pipeline.set_stage(
        StageId::GdfSearch,
        std::make_unique<ParameterSearch<&LoopFilterState::gdf_search>>(sequence)
    );
    pipeline.set_stage(StageId::Gdf, std::make_unique<Gdf>(context));
    pipeline.set_stage(StageId::EntropyCoding, std::make_unique<EntropyCoding>(context));
    pipeline.set_stage(
        StageId::Packetization,
        std::make_unique<Packetization>(sequence, context.output)
    );
}

} // namespace nyav2
