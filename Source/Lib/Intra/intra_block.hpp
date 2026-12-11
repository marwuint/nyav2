#pragma once

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Intra/dip.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_edge.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace nyav2 {

// Intra prediction of one transform block: the prediction angle, which neighbouring samples
// exist, the reference edges built from them and the predictor that uses them.

// AVM: ANGLE_STEP and MAX_ANGLE_DELTA. angle_delta counts steps of intra_angle_step degrees.
inline constexpr int intra_angle_step = 3;
inline constexpr int max_intra_angle_delta = 3;

// AV2 spec 9.2 Mode_To_Angle. AVM: mode_to_angle_map. 0 for the modes that are not
// directional.
inline constexpr std::array<int, intra_mode_count> mode_to_angle_table = {
    0,
    90,
    180,
    45,
    135,
    113,
    157,
    203,
    67,
    0,
    0,
    0,
    0,
};

[[nodiscard]] constexpr int mode_to_angle(PredictionMode mode) NY_PRE(is_intra_mode(mode)) {
    return mode_to_angle_table[to_index(mode)];
}

// A directional prediction after wide angle mapping: the angle actually predicted and the
// mode it corresponds to (D203 or D45 when mapped, the input mode otherwise).
struct IntraDirection {
    PredictionMode mode = PredictionMode::V;
    int angle = 90;
};

// AV2 spec 5.20.7.29, wide_angle_mapping. AVM: wide_angle_mapping. For a block twice or
// more as tall as wide, angles below a threshold become 180 + angle; for a block twice or
// more as wide as tall, angles above 270 minus the threshold become angle - 180.
[[nodiscard]] IntraDirection
wide_angle_mapping(PredictionMode mode, int width, int height, int angle) NY_PRE(
    is_directional_mode(mode)
) NY_PRE(is_intra_block_size(width, height)) NY_PRE(angle > 0 && angle < 270);

// AV2 spec 7.13.2.7, the variable pAngle of an intra block. AVM: the p_angle of
// av2_predict_intra_block. Mode angle plus angle_delta steps plus the reference line's
// offset, then wide angle mapping for the transform size.
[[nodiscard]] IntraDirection
intra_direction(PredictionMode mode, int angle_delta, int mrl_index, int width, int height) NY_PRE(is_directional_mode(mode)) NY_PRE(
    angle_delta >= -max_intra_angle_delta && angle_delta <= max_intra_angle_delta
) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(is_intra_block_size(width, height));

// The coding block state the availability rules read. AVM: the fields of AV2_COMMON,
// MACROBLOCKD and MB_MODE_INFO used by av2_predict_intra_block, has_top_right and
// has_bottom_left. Positions and sizes are in units of luma 4x4 blocks.
struct IntraBlockContext {
    BlockSize superblock_size = BlockSize::Block128x128;
    // The block this plane predicts for: for chroma the chroma reference block (AVM:
    // chroma_ref_info.bsize_base, mi_row_chroma_base and mi_col_chroma_base when subsampled).
    BlockSize block_size = BlockSize::Invalid;
    int mi_row = 0;
    int mi_col = 0;
    // Subsampling of the plane, 0 or 1 per axis.
    int ss_x = 0;
    int ss_y = 0;
    // One past the last row and column of the tile.
    int tile_mi_row_end = 0;
    int tile_mi_col_end = 0;
    // The block has decoded neighbours above and to the left in this plane (AVM:
    // up_available and left_available, or their chroma forms).
    bool up_available = false;
    bool left_available = false;
    // The neighbour above and the neighbour to the left use a smooth intra mode in this
    // plane (AV2 spec 7.13.2.15 and 7.13.2.16).
    bool above_smooth = false;
    bool left_smooth = false;
    // False for a luma transform block after the first of a HORZ5 or VERT5 transform
    // partition: its corners are never available (the spec's LumaTxMiddle).
    bool allow_corners = true;
    // AVM: is_mi_coded of the tree being predicted. One entry per luma 4x4 of the
    // superblock, row by row with `coded_stride`; 1 marks a decoded 4x4, anything else one
    // that is not decoded or lies outside the frame.
    std::span<uint8_t const> coded;
    int coded_stride = 0;
};

[[nodiscard]] constexpr bool is_valid(IntraBlockContext const& context) {
    int const sb_mi = block_width_mi(context.superblock_size);
    return is_valid(context.block_size) && (context.ss_x == 0 || context.ss_x == 1)
           && (context.ss_y == 0 || context.ss_y == 1) && context.coded_stride >= sb_mi
           && context.coded.size()
                  >= static_cast<size_t>(context.coded_stride) * static_cast<size_t>(sb_mi);
}

// The neighbouring samples of a transform block that exist: the inputs of the edge
// builders av2_predict_intra_block calls.
struct IntraNeighbours {
    // Samples above and to the left: 0 when there is no neighbour, fewer than the
    // transform width or height where the tile ends inside the block.
    int above = 0;
    int left = 0;
    // Samples above-right and below-left, 0 to the transform width and height. Used only
    // when `above` and `left` are complete.
    int above_right = 0;
    int below_left = 0;
    bool above_smooth = false;
    bool left_smooth = false;
    // The row above the block is the last row of the superblock above, the only one kept
    // across that boundary, so every reference line takes its above row from it (AVM:
    // is_sb_boundary, the spec's sbBoundary).
    bool superblock_top = false;
};

// The corner rules follow AVM, not the spec's count over BlockDecoded (5.20.7.24); see
// Docs/avm-spec-divergences.md.

// AVM: has_top_right. The number of samples above-right of the transform block at
// (row_off, col_off), in 4x4 units of the plane, that are decoded; 0 when none are.
[[nodiscard]] int
available_above_right(IntraBlockContext const& context, TxSize tx_size, int row_off, int col_off, int plane) NY_PRE(
    is_valid(context)
) NY_PRE(is_valid(tx_size)) NY_PRE(row_off >= 0 && col_off >= 0) NY_PRE(plane >= 0 && plane <= 2);

// AVM: has_bottom_left. As available_above_right for the samples below-left.
[[nodiscard]] int
available_below_left(IntraBlockContext const& context, TxSize tx_size, int row_off, int col_off, int plane) NY_PRE(
    is_valid(context)
) NY_PRE(is_valid(tx_size)) NY_PRE(row_off >= 0 && col_off >= 0) NY_PRE(plane >= 0 && plane <= 2);

// AVM: the edge arguments of av2_predict_intra_block. All neighbours of the transform
// block at (row_off, col_off); the block must start inside the tile.
[[nodiscard]] IntraNeighbours
intra_neighbours(IntraBlockContext const& context, TxSize tx_size, int row_off, int col_off, int plane) NY_PRE(
    is_valid(context)
) NY_PRE(is_valid(tx_size)) NY_PRE(row_off >= 0 && col_off >= 0) NY_PRE(plane >= 0 && plane <= 2);

// What to predict and the sequence tools that shape it.
struct IntraPredictionParams {
    // An intra mode; chroma passes to_prediction_mode of its mode (DC_PRED for chroma from
    // luma, with `cfl_dc`).
    PredictionMode mode = PredictionMode::Dc;
    // Steps of intra_angle_step degrees; directional modes only.
    int angle_delta = 0;
    // Reference line, 0 to max_mrl_index; luma directional modes only.
    int mrl_index = 0;
    // Average with the line 0 prediction (the spec's mrl_sec_index, AVM's multi_line_mrl);
    // only with mrl_index > 0.
    bool mrl_second_line = false;
    uint8_t dip = 0; // Luma DC only, as in predict_dip.
    int plane = 0;
    // The DC base of chroma from luma (UVMode is UV_CFL_PRED; `mode` is DC_PRED, chroma only):
    // a chroma block wider or taller than 32 averages every second edge sample (spec 7.13.2.11),
    // and the IBP DC blend is skipped.
    bool cfl_dc = false;
    // Sequence flags enable_ibp and enable_intra_edge_filter.
    bool enable_ibp = false;
    bool enable_edge_filter = false;
    BitDepth depth = BitDepth::Eight;
};

[[nodiscard]] constexpr bool is_valid(IntraPredictionParams const& params) {
    bool const directional = is_directional_mode(params.mode);
    bool const delta_ok = params.angle_delta >= -max_intra_angle_delta
                          && params.angle_delta <= max_intra_angle_delta
                          && (directional || params.angle_delta == 0);
    bool const mrl_ok = params.mrl_index >= 0 && params.mrl_index <= max_mrl_index
                        && (params.mrl_index == 0 || (directional && params.plane == 0))
                        && (!params.mrl_second_line || params.mrl_index > 0);
    bool const cfl_ok = !params.cfl_dc || (params.mode == PredictionMode::Dc && params.plane > 0);
    bool const dip_ok =
        params.dip == 0
        || (params.dip <= dip_choices && params.mode == PredictionMode::Dc && params.plane == 0);
    return is_intra_mode(params.mode) && dip_ok && delta_ok && mrl_ok && cfl_ok && params.plane >= 0
           && params.plane <= 2;
}

// The kernels `predict_intra_block` runs: the scalar ones by default, the dispatch table's when
// the encoder passes them (`intra_kernels` in Kernel/kernel_table.hpp; Intra cannot include
// Kernel).
struct IntraKernels {
    std::array<IntraPredictFn, intra_predictor_count> predict = scalar_intra_predictors;
    DirectionalKernels directional;
    IbpBlendFn blend_ibp_z1 = nyav2::blend_ibp_z1;
    IbpBlendFn blend_ibp_z3 = nyav2::blend_ibp_z3;
    FilterIntraEdgeFn filter_edge = filter_intra_edge;
    DipMatrixFn dip_matrix = nyav2::dip_matrix;
};

// AV2 spec 7.13.2.1 to 7.13.2.18 without palette; for chroma from luma the DC base only
// (7.13.5 adds the luma part, Intra/cfl.hpp). AVM:
// av2_predict_intra_block after the availability, with av2_build_intra_predictors_high
// (mrl_index > 0) and av2_build_intra_predictors_high_default (mrl_index 0).
//
// Predicts the transform block whose top-left sample is (x, y) of `recon` into `dst`, which
// has the transform's size. `recon` holds the reconstructed plane; only the neighbours
// `neighbours` lists are read: rows from y - 1 - mrl_index (y - 1 at a superblock top) and
// columns from x - 1 - mrl_index. `dst` may be the block's own area of `recon`.
void predict_intra_block(PlaneView dst, ConstPlaneView recon, int x, int y, IntraPredictionParams const& params, IntraNeighbours const& neighbours, IntraKernels const& kernels = {}) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(is_valid(params)) NY_PRE(neighbours.above >= 0 && neighbours.above <= dst.width) NY_PRE(neighbours.left >= 0 && neighbours.left <= dst.height) NY_PRE(neighbours.above_right >= 0 && neighbours.above_right <= dst.width) NY_PRE(neighbours.below_left >= 0 && neighbours.below_left <= dst.height) NY_PRE(
    neighbours.above_right == 0 || neighbours.above == dst.width
) NY_PRE(neighbours.below_left == 0 || neighbours.left == dst.height);

} // namespace nyav2
