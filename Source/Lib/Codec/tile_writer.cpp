#include "Codec/tile_writer.hpp"

#include "Codec/block_walk.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/tx_writer.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace nyav2 {

namespace {

class TileWriter {
  public:
    TileWriter(SequenceControl const& sequence, PictureControl& picture, int tile_index)
        : sequence_(sequence)
        , picture_(picture)
        , tile_(sequence.tiles[static_cast<size_t>(tile_index)])
        , bounds_(tile_mi_bounds(sequence, tile_))
        , partition_picture_(partition_picture(sequence))
        , fc_(std::make_unique<FrameContext>())
        , tools_(intra_tools(sequence))
        , above_sizes_(frame_units(sequence))
        , left_sizes_(static_cast<size_t>(sequence.superblock_size_mi)) {
        for (int plane = 0; plane < plane_count(sequence.format); ++plane) {
            above_contexts_[static_cast<size_t>(plane)].resize(frame_units(sequence));
            left_contexts_[static_cast<size_t>(plane)].resize(left_sizes_.size());
        }
    }

    [[nodiscard]] std::vector<uint8_t> run() {
        init_default(*fc_, picture_.qindex, false);
        // clear_above_context
        std::ranges::fill(above_sizes_, cleared_partition_context);
        for (std::vector<uint8_t>& contexts : above_contexts_) {
            std::ranges::fill(contexts, uint8_t{0});
        }
        for (int sb_row = tile_.sb_row_begin; sb_row < tile_.sb_row_end; ++sb_row) {
            // clear_left_context
            std::ranges::fill(left_sizes_, cleared_partition_context);
            for (std::vector<uint8_t>& contexts : left_contexts_) {
                std::ranges::fill(contexts, uint8_t{0});
            }
            for (int sb_col = tile_.sb_col_begin; sb_col < tile_.sb_col_end; ++sb_col) {
                write_superblock(sb_row, sb_col);
            }
        }
        return encoder_.finish();
    }

  private:
    // Entries of an above array: one per 4x4 column of the superblocks of the frame.
    [[nodiscard]] static size_t frame_units(SequenceControl const& sequence) {
        return static_cast<size_t>(sequence.sb_cols)
               * static_cast<size_t>(sequence.superblock_size_mi);
    }

    [[nodiscard]] static IntraFrameTools intra_tools(SequenceControl const& sequence) {
        return {
            .sb_size = sequence.superblock_size,
            .bit_depth = sequence.bit_depth,
            .monochrome = sequence.format == ChromaFormat::Yuv400,
            .ss_x = subsampling_x(sequence.format),
            .ss_y = subsampling_y(sequence.format),
        };
    }

    void write_superblock(int sb_row, int sb_col) {
        SuperblockState const& superblock =
            picture_.coding
                ->superblocks[static_cast<size_t>(sequence_.superblock_index(sb_row, sb_col))];
        sb_top_mi_ = sb_row * sequence_.superblock_size_mi;
        size_t next_partition = 0;
        coefficients_ = superblock.coefficients;
        auto choose = [&](PartitionBlock const& block) {
            PartitionType const partition = superblock.partitions[next_partition++];
            PartitionNeighbours const neighbours = partition_neighbours(
                std::span{above_sizes_}.subspan(static_cast<size_t>(block.mi_col)),
                std::span{left_sizes_}.subspan(static_cast<size_t>(block.mi_row - sb_top_mi_)),
                block.size
            );
            write_partition(
                encoder_,
                *fc_,
                {
                    .picture = partition_picture_,
                    .block = block,
                    .neighbours = neighbours,
                    .partition = partition,
                }
            );
            return partition;
        };
        auto leaf = [&](PartitionBlock const& block) {
            write_block(block);
        };
        walk_partition(
            partition_picture_,
            superblock_root(sequence_, sb_row, sb_col),
            choose,
            leaf
        );
        NY_ASSERT(next_partition == superblock.partitions.size() && coefficients_.empty());
    }

    // IntraJointModes at (mi_row, mi_col), DC_PRED outside the tile (spec get_joint_mode).
    [[nodiscard]] int joint_mode(int mi_row, int mi_col) const {
        if (!bounds_.contains(mi_row, mi_col)) {
            return luma_joint_mode(PredictionMode::Dc, 0);
        }
        BlockModeInfo const* const info =
            picture_.coding->mode_info.find(PlaneGroup::Luma, mi_row, mi_col);
        NY_ASSERT(info != nullptr);
        auto const mode = static_cast<PredictionMode>(info->mode);
        // Every block is coded without an angle delta.
        NY_ASSERT(!is_directional_mode(mode));
        return luma_joint_mode(mode, 0);
    }

    // AV2 spec 5.20.4.1, decode_block, for a block of an intra frame.
    void write_block(PartitionBlock const& block) {
        NY_ASSERT(is_coded_block(partition_picture_, block));
        int const r = block.mi_row;
        int const c = block.mi_col;
        // DC_PRED for luma and chroma. No block uses forward skip coding, MRL, DIP, intra block
        // copy, CfL or a palette, so the neighbour values the contexts read are all zero.
        IntraBlockSyntax syntax;
        syntax.tools = tools_;
        syntax.size = block.size;
        syntax.mi_row = r;
        syntax.mi_col = c;
        syntax.chroma_size = block.size;
        syntax.left_joint_mode = joint_mode(r + block_height_mi(block.size) - 1, c - 1);
        syntax.above_joint_mode = joint_mode(r - 1, c + block_width_mi(block.size) - 1);
        write_intra_frame_mode_info(encoder_, *fc_, syntax);
        write_block_tx_size(encoder_, *fc_, {.block_size = block.size});
        update_partition_context(
            std::span{above_sizes_}.subspan(static_cast<size_t>(c)),
            std::span{left_sizes_}.subspan(static_cast<size_t>(r - sb_top_mi_)),
            block.size
        );
        int eob_u = 0;
        for_each_tx_block(partition_picture_, block, [&](TxBlockPlace const& place) {
            eob_u = write_tx_block(block, place, eob_u);
        });
    }

    // AV2 spec 5.20.7.27, coeffs, and the context arrays it updates. Returns the coded end of
    // block of a U block, else `eob_u`.
    int write_tx_block(PartitionBlock const& block, TxBlockPlace const& place, int eob_u) {
        auto const plane = static_cast<size_t>(place.plane);
        int const ss_x = place.plane == 0 ? 0 : partition_picture_.ss_x;
        int const ss_y = place.plane == 0 ? 0 : partition_picture_.ss_y;
        auto const count = static_cast<size_t>(coded_tx_width(place.size))
                           * static_cast<size_t>(coded_tx_height(place.size));
        std::span<Coeff const> const coeffs = coefficients_.first(count);
        coefficients_ = coefficients_.subspan(count);
        auto const x4 = static_cast<size_t>(place.x / 4);
        auto const y4 = static_cast<size_t>((place.y - ((sb_top_mi_ * 4) / (1 + ss_y))) / 4);
        auto const w4 = static_cast<size_t>(tx_width_unit(place.size));
        auto const h4 = static_cast<size_t>(tx_height_unit(place.size));
        std::span<uint8_t> const above = std::span{above_contexts_[plane]}.subspan(x4, w4);
        std::span<uint8_t> const left = std::span{left_contexts_[plane]}.subspan(y4, h4);
        CoeffBlock const coeff_block{
            .coeffs = coeffs,
            .tx_size = place.size,
            .tx_type = TxType::DctDct,
            .plane = place.plane,
            .plane_bsize = subsampled_size(block.size, ss_x, ss_y),
            .neighbours = {.above = above, .left = left},
            .eob_u_nonzero = place.plane == 2 && eob_u != 0,
            .flags = {},
        };
        uint8_t const context = write_coefficients(encoder_, *fc_, coeff_block, [&](int eob) {
            if (place.plane == 0) {
                TxTypeSyntax const type{
                    .context = {.tx_size = place.size, .intra_mode = PredictionMode::Dc},
                    .tx_type = TxType::DctDct,
                };
                write_transform_type(encoder_, *fc_, type, eob);
            }
            // Plane 1 codes cctx_type only when cross-chroma transforms are on; they are off.
        });
        std::ranges::fill(above, context);
        std::ranges::fill(left, context);
        return place.plane == 1 ? coded_eob(coeff_block) : eob_u;
    }

    SequenceControl const& sequence_;
    PictureControl& picture_;
    TileRect const& tile_;
    TileMiBounds bounds_;
    PartitionPicture partition_picture_;
    std::unique_ptr<FrameContext> fc_;
    IntraFrameTools tools_;
    RangeEncoder encoder_;
    // AboveMiSizes[0] by 4x4 column of the frame and LeftMiSizes[0] by 4x4 row of the
    // superblock row (spec 5.20.4.1).
    std::vector<BlockSize> above_sizes_;
    std::vector<BlockSize> left_sizes_;
    // The coefficient context bytes (AboveLevelContext and AboveDcContext, LeftLevelContext
    // and LeftDcContext, as AVM packs them) per plane, by 4x4 column of the frame and by 4x4
    // row of the superblock row, in units of the plane.
    std::array<std::vector<uint8_t>, 3> above_contexts_;
    std::array<std::vector<uint8_t>, 3> left_contexts_;
    int sb_top_mi_ = 0;
    // The coefficients of the current superblock not written yet.
    std::span<Coeff const> coefficients_;
};

} // namespace

void write_intra_tile(SequenceControl const& sequence, PictureControl& picture, int tile_index) {
    picture.coding->tiles[static_cast<size_t>(tile_index)] =
        TileWriter(sequence, picture, tile_index).run();
}

} // namespace nyav2
