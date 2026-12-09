#include "Codec/intra_coder.hpp"

#include "Codec/block_walk.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "Intra/intra_block.hpp"
#include "Quant/quantize.hpp"
#include "Transform/forward_2d.hpp"
#include "Transform/inverse_2d.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

// 4x4 units on a side of the largest superblock.
constexpr int max_superblock_mi = 64;
constexpr size_t max_tx_samples = size_t{64} * 64;
// Coded coefficients of the largest transform: a 64 sample side codes 32.
constexpr size_t max_coded_coeffs = size_t{32} * 32;

// One superblock of mode decision and reconstruction.
class SuperblockCoder {
  public:
    SuperblockCoder(
        SequenceControl const& sequence,
        PictureControl& picture,
        int sb_row,
        int sb_col
    )
        : sequence_(sequence)
        , picture_(picture)
        , superblock_(
              picture.coding
                  ->superblocks[static_cast<size_t>(sequence.superblock_index(sb_row, sb_col))]
          )
        , partition_picture_(partition_picture(sequence))
        , tile_(tile_mi_bounds(sequence, tile_of(sequence, sb_row, sb_col)))
        , root_(superblock_root(sequence, sb_row, sb_col)) {}

    void run() {
        auto choose = [this](PartitionBlock const& block) {
            PartitionType const partition = choose_intra_partition(partition_picture_, block);
            superblock_.partitions.push_back(partition);
            return partition;
        };
        auto leaf = [this](PartitionBlock const& block) {
            code_block(block);
        };
        walk_partition(partition_picture_, root_, choose, leaf);
    }

  private:
    void code_block(PartitionBlock const& block) {
        NY_ASSERT(is_coded_block(partition_picture_, block));
        BlockModeInfo& info = picture_.coding->mode_info.place(
            PlaneGroup::Luma,
            {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
        );
        info.mode = static_cast<uint8_t>(PredictionMode::Dc);
        info.uv_mode = static_cast<uint8_t>(UvPredictionMode::Dc);
        record_filter_block(
            sequence_,
            picture_.coding->filters.facts,
            block.mi_row,
            block.mi_col,
            block.size,
            picture_.qindex
        );
        for_each_tx_block(partition_picture_, block, [&](TxBlockPlace const& place) {
            code_tx_block(block, place);
        });
        mark_coded(block);
    }

    // AV2 spec 5.20.7.24 (transform_block) from the encoder's side: predict, code the
    // residual, and reconstruct as the decoder will (7.13.2, 7.14.4, 7.15).
    void code_tx_block(PartitionBlock const& block, TxBlockPlace const& place) {
        int const ss_x = place.plane == 0 ? 0 : partition_picture_.ss_x;
        int const ss_y = place.plane == 0 ? 0 : partition_picture_.ss_y;
        int const width = tx_width(place.size);
        int const height = tx_height(place.size);
        BitDepth const depth = sequence_.bit_depth;
        IntraBlockContext const context{
            .superblock_size = sequence_.superblock_size,
            .block_size = block.size,
            .mi_row = block.mi_row,
            .mi_col = block.mi_col,
            .ss_x = ss_x,
            .ss_y = ss_y,
            .tile_mi_row_end = tile_.row_end,
            .tile_mi_col_end = tile_.col_end,
            .up_available = tile_.contains(block.mi_row - 1, block.mi_col),
            .left_available = tile_.contains(block.mi_row, block.mi_col - 1),
            .above_smooth = false,
            .left_smooth = false,
            .allow_corners = true,
            .coded = coded_,
            .coded_stride = max_superblock_mi,
        };
        IntraNeighbours const neighbours =
            intra_neighbours(context, place.size, place.row_off, place.col_off, place.plane);
        PlaneView const recon = picture_.reconstruction->coded_plane(place.plane);
        PlaneView const prediction = recon.subview(place.x, place.y, width, height);
        predict_intra_block(
            prediction,
            recon,
            place.x,
            place.y,
            {
                .mode = PredictionMode::Dc,
                .plane = place.plane,
                .enable_ibp = false,
                .enable_edge_filter = false,
                .depth = depth,
            },
            neighbours
        );

        std::array<Residual, max_tx_samples> residual{};
        ConstPlaneView const source = std::as_const(picture_.source)
                                          .coded_plane(place.plane)
                                          .subview(place.x, place.y, width, height);
        for (int y = 0; y < height; ++y) {
            std::span<Sample const> const from = source.row(y);
            std::span<Sample const> const predicted = std::as_const(prediction).row(y);
            for (int x = 0; x < width; ++x) {
                auto const i = static_cast<size_t>(x);
                residual[(static_cast<size_t>(y) * static_cast<size_t>(width)) + i] =
                    static_cast<Residual>(from[i] - predicted[i]);
            }
        }

        auto const coded = static_cast<size_t>(coded_tx_width(place.size))
                           * static_cast<size_t>(coded_tx_height(place.size));
        std::array<Coeff, max_coded_coeffs> transformed{};
        std::array<Coeff, max_coded_coeffs> levels{};
        std::array<Coeff, max_coded_coeffs> dequantized{};
        std::span<Coeff> const coeffs = std::span{transformed}.first(coded);
        std::span<Coeff> const qcoeff = std::span{levels}.first(coded);
        std::span<Coeff> const dqcoeff = std::span{dequantized}.first(coded);
        sequence_.kernels->forward_transform_2d(
            ConstResidualView(residual.data(), width, width, height),
            coeffs,
            {
                .tx_size = place.size,
                .tx_type = TxType::DctDct,
                .bit_depth = depth,
                .lossless = false,
                .use_ddt = false,
            }
        );
        PlaneQuantizer const& quantizer =
            picture_.quantizer.planes[static_cast<size_t>(place.plane)];
        int const shift = tx_scale(place.size);
        int const eob = quantize_b(
            coeffs,
            {.quantizer = quantizer, .log_scale = shift, .matrices = {}},
            scan_order(place.size, TxType::DctDct).scan,
            {.qcoeff = qcoeff, .dqcoeff = dqcoeff}
        );
        superblock_.coefficients
            .insert(superblock_.coefficients.end(), qcoeff.begin(), qcoeff.end());
        record_filter_tx(
            sequence_,
            picture_.coding->filters.facts,
            place.plane,
            place.size,
            place.x,
            place.y,
            eob
        );
        if (eob == 0) {
            return;
        }
        // The decoder's dequantization, not the quantizer's own estimate of it.
        dequantize_block(qcoeff, quantizer.dequant, {}, shift, depth, dqcoeff);
        sequence_.kernels->inverse_transform_2d_add(
            dqcoeff,
            prediction,
            {
                .tx_size = place.size,
                .tx_type = TxType::DctDct,
                .bit_depth = depth,
                .eob = eob,
                .lossless = false,
                .use_ddt = false,
            }
        );
    }

    // AVM av2_mark_block_as_coded: the 4x4 units of the block are decoded.
    void mark_coded(PartitionBlock const& block) {
        int const row = block.mi_row % sequence_.superblock_size_mi;
        int const col = block.mi_col % sequence_.superblock_size_mi;
        for (int r = 0; r < block_height_mi(block.size); ++r) {
            auto const start =
                (static_cast<size_t>(row + r) * max_superblock_mi) + static_cast<size_t>(col);
            std::fill_n(
                coded_.begin() + static_cast<ptrdiff_t>(start),
                block_width_mi(block.size),
                uint8_t{1}
            );
        }
    }

    SequenceControl const& sequence_;
    PictureControl& picture_;
    SuperblockState& superblock_;
    PartitionPicture partition_picture_;
    TileMiBounds tile_;
    PartitionBlock root_;
    // AVM is_mi_coded of this superblock, max_superblock_mi units per row.
    std::array<uint8_t, size_t{max_superblock_mi} * max_superblock_mi> coded_{};
};

} // namespace

PartitionType choose_intra_partition(PartitionPicture const& picture, PartitionBlock const& block) {
    using enum PartitionType;
    PartitionType const inferred = inferred_partition(picture, block);
    if (inferred != Invalid) {
        return inferred;
    }
    int const width = block_width(block.size);
    int const height = block_height(block.size);
    bool const inside = block.mi_row + block_height_mi(block.size) <= picture.mi_rows
                        && block.mi_col + block_width_mi(block.size) <= picture.mi_cols;
    if (inside && width <= intra_leaf_size && height <= intra_leaf_size
        && is_codable({.picture = picture, .block = block, .neighbours = {}, .partition = None})) {
        return None;
    }
    std::array<PartitionType, 3> order{Split, Horz, Vert};
    if (width > height) {
        order = {Vert, Horz, Split};
    } else if (height > width) {
        order = {Horz, Vert, Split};
    }
    PartitionSet const allowed = partition_allowed(picture, block);
    for (PartitionType const partition : order) {
        if (allowed.contains(partition)) {
            return partition;
        }
    }
    return None;
}

void prepare_intra_picture(SequenceControl const& sequence, PictureControl& picture) {
    picture.quantizer = build_quantizer(picture.qindex, sequence.bit_depth, {});
}

void code_intra_superblock(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row,
    int sb_col
) {
    SuperblockCoder(sequence, picture, sb_row, sb_col).run();
}

void fill_coded_area(Picture& picture) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        ConstPlaneView const visible = std::as_const(picture).plane(plane);
        PlaneView const coded = picture.coded_plane(plane);
        for (int y = 0; y < coded.height; ++y) {
            std::span<Sample> const row = coded.row(y);
            if (y >= visible.height) {
                std::ranges::copy(coded.row(visible.height - 1), row.begin());
                continue;
            }
            std::fill(
                row.begin() + visible.width,
                row.end(),
                row[static_cast<size_t>(visible.width) - 1]
            );
        }
    }
}

} // namespace nyav2
