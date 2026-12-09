#include "Codec/block_geometry.hpp"
#include "Codec/rate_control.hpp"
#include "Pipeline/digest.hpp"
#include "Pipeline/stages.hpp"

#include <algorithm>
#include <inplace_vector>
#include <iterator>
#include <utility>

// The stages that code a picture, from rate control to packetization. They are stubs: each
// walks the data the real stage will walk, in the same units, and calls a kernel or two.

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

// Per-picture setup of mode decision: later the quantizer and lambda tables, the entropy
// contexts each tile starts from, and the motion-field projection.
class ModeDecisionConfiguration final : public ParallelStage {
  public:
    void run_unit(PictureControl& picture, int /*row*/, int /*col*/) const override {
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
        copy_source(picture, row, col);
        PlaneRect const rect = sequence_.superblock_rect(0, row, col);
        ConstPlaneView const source = std::as_const(picture.source)
                                          .coded_plane(0)
                                          .subview(rect.x, rect.y, probe_size, probe_size);
        int const index = sequence_.superblock_index(row, col);
        uint64_t digest = digest_mix(picture.digest, static_cast<uint64_t>(index));
        for (PoolRef<ReferenceEntry const> const& reference : picture.references) {
            ConstPlaneView const predictor = reference->reconstruction()
                                                 .coded_plane(0)
                                                 .subview(rect.x, rect.y, probe_size, probe_size);
            digest = digest_mix(digest, reference->digest());
            digest = digest_mix(digest, sequence_.kernels->sad(source, predictor));
        }
        digest = code_superblock(picture, row, col, digest);
        picture.coding->superblocks[static_cast<size_t>(index)].digest = digest;
    }

  private:
    struct Node {
        BlockRect rect;
        PartitionType partition = PartitionType::None;
    };

    // The reconstruction of a stub is the source.
    void copy_source(PictureControl& picture, int row, int col) const {
        for (int plane = 0; plane < plane_count(sequence_.format); ++plane) {
            PlaneRect const rect = sequence_.superblock_rect(plane, row, col);
            ConstPlaneView const from = std::as_const(picture.source).coded_plane(plane);
            PlaneView const to = picture.reconstruction->coded_plane(plane);
            for (int y = rect.y; y < rect.y + rect.height; ++y) {
                std::ranges::copy(
                    from.row(y)
                        .subspan(static_cast<size_t>(rect.x), static_cast<size_t>(rect.width)),
                    to.row(y).begin() + rect.x
                );
            }
        }
    }

    // Partition types the picture's feature level lets the stub pick.
    [[nodiscard]] static bool allowed(PartitionType partition, PictureFeatures const& features) {
        switch (partition) {
        case PartitionType::Horz:
        case PartitionType::Vert:
        case PartitionType::Split:
            return true;
        case PartitionType::Horz3:
        case PartitionType::Vert3:
            return features.ext_partition_level >= 1;
        case PartitionType::Horz4A:
        case PartitionType::Horz4B:
        case PartitionType::Vert4A:
        case PartitionType::Vert4B:
            return features.ext_partition_level >= 2;
        case PartitionType::None:
        case PartitionType::Invalid:
            break;
        }
        return false;
    }

    // Walks a partition tree chosen by hash and places its leaves in the mode-info grid.
    uint64_t code_superblock(PictureControl& picture, int row, int col, uint64_t digest) const {
        std::inplace_vector<Node, 64> stack;
        BlockRect const superblock{
            .mi_row = row * sequence_.superblock_size_mi,
            .mi_col = col * sequence_.superblock_size_mi,
            .size = sequence_.superblock_size,
        };
        stack.push_back({.rect = superblock, .partition = PartitionType::None});
        while (!stack.empty()) {
            Node const node = stack.back();
            stack.pop_back();
            BlockRect const& rect = node.rect;
            if (rect.mi_row >= sequence_.mi_rows || rect.mi_col >= sequence_.mi_cols) {
                continue;
            }
            uint64_t const choice = digest_mix(
                digest_mix(
                    digest,
                    (static_cast<uint64_t>(rect.mi_row) << 16U) | static_cast<uint64_t>(rect.mi_col)
                ),
                to_index(rect.size)
            );
            PartitionType const partition = choose_partition(rect, picture.features, choice);
            if (partition == PartitionType::None) {
                digest = place_leaf(picture, node, choice);
                continue;
            }
            PartitionChildren const children = partition_children(partition, rect.size);
            for (size_t i = children.size(); i-- > 0;) {
                stack.push_back({
                    .rect =
                        {
                            .mi_row = rect.mi_row + children[i].row_offset_mi,
                            .mi_col = rect.mi_col + children[i].col_offset_mi,
                            .size = children[i].size,
                        },
                    .partition = partition,
                });
            }
        }
        return digest;
    }

    [[nodiscard]] PartitionType choose_partition(
        BlockRect const& rect,
        PictureFeatures const& features,
        uint64_t choice
    ) const {
        bool const fits = rect.mi_row + rect.height_mi() <= sequence_.mi_rows
                          && rect.mi_col + rect.width_mi() <= sequence_.mi_cols;
        bool const large = rect.width_mi() > 8 || rect.height_mi() > 8;
        if (fits && !large && choice % 3 != 0) {
            return PartitionType::None;
        }
        std::inplace_vector<PartitionType, partition_type_count> candidates;
        for (size_t i = 1; i < partition_type_count; ++i) {
            auto const partition = static_cast<PartitionType>(i);
            if (allowed(partition, features) && !partition_children(partition, rect.size).empty()) {
                candidates.push_back(partition);
            }
        }
        if (candidates.empty()) {
            return PartitionType::None;
        }
        return candidates[(choice >> 8U) % candidates.size()];
    }

    // A leaf's mode depends on the blocks above, left and above right of it, as a real mode's
    // context does. The block above right may lie in the superblock above and to the right:
    // the wavefront order guarantees that one is finished.
    [[nodiscard]] static uint64_t place_leaf(
        PictureControl& picture,
        Node const& node,
        uint64_t choice
    ) {
        ModeInfoGrid& grid = picture.coding->mode_info;
        BlockRect const& rect = node.rect;
        uint64_t context = choice;
        for (BlockModeInfo const* const neighbour : {
                 grid.find(PlaneGroup::Luma, rect.mi_row - 1, rect.mi_col),
                 grid.find(PlaneGroup::Luma, rect.mi_row, rect.mi_col - 1),
                 grid.find(PlaneGroup::Luma, rect.mi_row - 1, rect.mi_col + rect.width_mi()),
             }) {
            context = digest_mix(context, neighbour != nullptr ? neighbour->mode : 0x100U);
        }
        BlockModeInfo& info = grid.place(PlaneGroup::Luma, rect);
        info.partition = node.partition;
        info.mode = static_cast<uint8_t>(context);
        return context;
    }

    SequenceControl const& sequence_;
};

// One in-loop filter, one superblock row per unit. A real filter reads a few rows of its
// neighbours; the stub stays inside its row. It measures the first block of each superblock
// with a kernel and changes one sample, so the next filter sees its effect.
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
            PlaneView const reconstruction = picture.reconstruction->coded_plane(0)
                                                 .subview(rect.x, rect.y, probe_size, probe_size);
            auto const index = static_cast<size_t>(sequence_.superblock_index(row, col));
            SuperblockState& superblock = picture.coding->superblocks[index];
            superblock.digest = digest_mix(superblock.digest, measure(source, reconstruction));
            std::span<Sample> const first_row = reconstruction.row(0);
            first_row[0] = static_cast<Sample>(
                (first_row[0] + static_cast<unsigned>(id_)) & max_sample(sequence_.bit_depth)
            );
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
        TileInfo const& tile = sequence_.tiles[static_cast<size_t>(row)];
        ModeInfoGrid const& grid = picture.coding->mode_info;
        auto digest = static_cast<uint64_t>(row);
        int const size = sequence_.superblock_size_mi;
        int const row_end = std::min(tile.sb_row_end * size, sequence_.mi_rows);
        int const col_end = std::min(tile.sb_col_end * size, sequence_.mi_cols);
        for (int mi_row = tile.sb_row_begin * size; mi_row < row_end; ++mi_row) {
            for (int mi_col = tile.sb_col_begin * size; mi_col < col_end; ++mi_col) {
                BlockModeInfo const* const info = grid.find(PlaneGroup::Luma, mi_row, mi_col);
                if (info != nullptr && std::cmp_equal(info->mi_row, mi_row)
                    && std::cmp_equal(info->mi_col, mi_col)) {
                    digest = digest_mix(
                        digest,
                        (to_index(info->size) << 16U) | (to_index(info->partition) << 8U)
                            | info->mode
                    );
                }
            }
        }
        picture.coding->tile_digests[static_cast<size_t>(row)] = digest;
    }

    // The picture is coded: it gives back the coding state and lets go of its references.
    void finish(PictureControl& picture) const override {
        for (uint64_t const tile_digest : picture.coding->tile_digests) {
            picture.digest = digest_mix(picture.digest, tile_digest);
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
            .data = {},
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
        std::make_unique<ModeDecisionConfiguration>()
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
