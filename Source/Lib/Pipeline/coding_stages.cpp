#include "Codec/intra_coder.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/stream_headers.hpp"
#include "Codec/tile_writer.hpp"
#include "Pipeline/digest.hpp"
#include "Pipeline/stages.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

// The stages that code a picture, from rate control to packetization: every picture is coded
// as an all-intra key frame (milestone (a) of Docs/architecture.md). The in-loop filters are
// stubs that walk the data the real filter will walk, in the same units, and call a kernel.

namespace nyav2 {

namespace {

constexpr int probe_size = 8;

// Constant quality: the quantizer follows from the picture's place in the structure.
class RateControl final : public ParallelStage {
  public:
    explicit RateControl(SequenceControl const& sequence)
        : sequence_(sequence) {}

    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        picture.qindex = assign_qp(
                             sequence_.rate_control,
                             {
                                 .type = picture.type,
                                 .temporal_layer = picture.temporal_layer,
                                 .bit_depth = sequence_.bit_depth,
                             }
        )
                             .qindex;
        picture.digest = digest_mix(picture.digest, static_cast<uint64_t>(picture.qindex));
    }

  private:
    SequenceControl const& sequence_;
};

// Per-picture setup of mode decision: the quantizer tables, later the lambda tables, the
// entropy contexts each tile starts from, and the motion-field projection.
class ModeDecisionConfiguration final : public ParallelStage {
  public:
    explicit ModeDecisionConfiguration(SequenceControl const& sequence)
        : sequence_(sequence) {}

    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
        prepare_intra_picture(sequence_, picture);
        PictureFeatures const& features = picture.features;
        for (uint8_t const level : {
                 features.ext_partition_level,
                 features.partition_depth_range,
                 features.intra_mode_level,
                 features.tx_search_level,
                 features.candidate_level,
                 features.motion_search_level,
             }) {
            picture.digest = digest_mix(picture.digest, level);
        }
    }

  private:
    SequenceControl const& sequence_;
};

// Mode decision and reconstruction, one superblock per unit, in wavefront order.
class EncDec final : public ParallelStage {
  public:
    explicit EncDec(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {
            .rows = sequence_.sb_rows,
            .cols = sequence_.sb_cols,
            .dependency = UnitDependency::Wavefront,
        };
    }

    void run_unit(PictureControl& picture, int row, int col) const override {
        code_intra_superblock(sequence_, picture, row, col);
        int const index = sequence_.superblock_index(row, col);
        picture.coding->superblocks[static_cast<size_t>(index)].digest =
            digest_mix(picture.digest, static_cast<uint64_t>(index));
    }

  private:
    SequenceControl const& sequence_;
};

// One in-loop filter, one superblock row per unit. Every filter is off in the stream, so the
// stage leaves the reconstruction as it is; the stub measures the first block of each
// superblock with the kernel a real filter's search calls.
class InLoopFilter : public ParallelStage {
  public:
    InLoopFilter(SequenceControl const& sequence, StageId id)
        : sequence_(sequence)
        , id_(id) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {.rows = sequence_.sb_rows, .cols = 1, .dependency = UnitDependency::None};
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        for (int col = 0; col < sequence_.sb_cols; ++col) {
            PlaneRect const rect = sequence_.superblock_rect(0, row, col);
            ConstPlaneView const source = std::as_const(picture.source)
                                              .coded_plane(0)
                                              .subview(rect.x, rect.y, probe_size, probe_size);
            ConstPlaneView const reconstruction =
                std::as_const(*picture.reconstruction)
                    .coded_plane(0)
                    .subview(rect.x, rect.y, probe_size, probe_size);
            auto const index = static_cast<size_t>(sequence_.superblock_index(row, col));
            SuperblockState& superblock = picture.coding->superblocks[index];
            superblock.digest = digest_mix(superblock.digest, measure(source, reconstruction));
        }
    }

  protected:
    [[nodiscard]] SequenceControl const& sequence() const {
        return sequence_;
    }

  private:
    [[nodiscard]] uint64_t measure(ConstPlaneView source, ConstPlaneView reconstruction) const {
        KernelTable const& kernels = *sequence_.kernels;
        switch (id_) {
        case StageId::Cdef: {
            CdefDirection const direction =
                kernels.cdef_find_dir(reconstruction, sequence_.bit_depth);
            return (static_cast<uint64_t>(direction.var) << 8U)
                   | static_cast<uint64_t>(direction.dir);
        }
        case StageId::Ccso:
            return kernels.sad(source, reconstruction);
        case StageId::LoopRestoration:
            return kernels.variance(source, reconstruction, sequence_.bit_depth).sse;
        default:
            return static_cast<uint64_t>(kernels.sse(source, reconstruction));
        }
    }

    SequenceControl const& sequence_;
    StageId id_;
};

// The last in-loop filter. When it is done the reconstruction is final, so this stage hands
// it to the decoded picture buffer.
class Gdf final : public InLoopFilter {
  public:
    explicit Gdf(StageContext const& context)
        : InLoopFilter(context.sequence, StageId::Gdf)
        , pipeline_(context.pipeline)
        , reconstructions_(context.reconstructions) {}

    void finish(PictureControl& picture) const override {
        for (SuperblockState const& superblock : picture.coding->superblocks) {
            picture.digest = digest_mix(picture.digest, superblock.digest);
        }
        if (reconstructions_ != nullptr) {
            reconstructions_->push(copy_visible(picture));
        }
        extend_borders(*picture.reconstruction);
        picture.reference->publish(std::move(picture.reconstruction), picture.digest);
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
    explicit EntropyCoding(SequenceControl const& sequence)
        : sequence_(sequence) {}

    [[nodiscard]] WorkShape shape(PictureControl const& /*picture*/) const override {
        return {
            .rows = static_cast<int>(sequence_.tiles.size()),
            .cols = 1,
            .dependency = UnitDependency::None,
        };
    }

    void run_unit(PictureControl& picture, int row, int /*col*/) const override {
        write_intra_tile(sequence_, picture, row);
    }

    // The picture is coded: it gives back the coding state and lets go of its references.
    void finish(PictureControl& picture) const override {
        write_temporal_unit(sequence_, picture);
        for (uint8_t const byte : picture.temporal_unit) {
            picture.digest = digest_mix(picture.digest, byte);
        }
        picture.coding.reset();
        picture.references.clear();
        picture.reference.reset();
    }

  private:
    SequenceControl const& sequence_;
};

// Emits packets in decode order.
class Packetization final : public OrderedStage {
  public:
    explicit Packetization(PacketQueue& output)
        : output_(output) {}

    [[nodiscard]] StageOrder order() const override {
        return StageOrder::Decode;
    }

    void process(PicturePtr picture, Emitter& /*out*/) override {
        stream_digest_ = digest_mix(stream_digest_, picture->digest);
        output_.push({
            .decode_order = picture->decode_order,
            .display_order = picture->display_order,
            .type = picture->type,
            .temporal_layer = picture->temporal_layer,
            .qindex = picture->qindex,
            .data = std::move(picture->temporal_unit),
            .digest = stream_digest_,
        });
    }

    void flush(Emitter& /*out*/) override {
        output_.close();
    }

  private:
    PacketQueue& output_;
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
    for (StageId const id :
         {StageId::Deblock, StageId::Cdef, StageId::Ccso, StageId::LoopRestoration}) {
        pipeline.set_stage(id, std::make_unique<InLoopFilter>(sequence, id));
    }
    pipeline.set_stage(StageId::Gdf, std::make_unique<Gdf>(context));
    pipeline.set_stage(StageId::EntropyCoding, std::make_unique<EntropyCoding>(sequence));
    pipeline.set_stage(StageId::Packetization, std::make_unique<Packetization>(context.output));
}

} // namespace nyav2
