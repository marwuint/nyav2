#pragma once

#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

// Decoder-side refinement of a compound inter prediction, and block adaptive weighted
// prediction:
// - optical flow (AV2 spec 7.13.3.8 to 7.13.3.12): a bilinear prediction from each reference,
//   their gradients, a least squares solve per 4x4 or 8x8 sub-block for a vector offset in
//   1/16 of a sample, then the prediction of each sub-block with the refined vectors;
// - refine-MV (7.13.3.3 to 7.13.3.6): per 16x16 luma tile, a search of integer offsets in
//   [-2, 2] that moves the two vectors in opposite directions, scored by the SAD of the two
//   bilinear predictions;
// - BAWP (7.13.3.25 and 7.13.3.26): a linear model fitted to the row above and the column
//   left of the block in the current and the reference picture, applied to the prediction.
//
// What a caller provides:
// - Both tools of a compound block: the block's position and size in the plane, its two
//   vectors (Mvs[ candRow ][ candCol ], 1/8 luma), the coded planes of both references
//   (RefMiCols * MI_SIZE >> subX by RefMiRows * MI_SIZE >> subY, as `predict_inter` takes
//   them), the order hint distances to both references (relative_dist( OrderHint,
//   OrderHints[ refFrames[ i ] ] )) and whether the search may keep the centre
//   (!is_switchable_refinemv()). Luma before chroma: chroma reads the vectors luma stored in
//   `RefinedMvs`. The result is the spec's Preds[ 0 ] and Preds[ 1 ]; the caller combines them
//   (COMPOUND_AVERAGE with `compound_average`).
// - BAWP: the reconstructed current plane around the block (the row above and the column
//   left, CurrFrame before loop filtering), the reference plane (or the current plane for
//   intra block copy), the block's prediction, whether the above and left neighbours are
//   available, and for chroma the luma alpha (BawpAlpha).
//
// Not here: TIP (7.13.3.2 and the build TIP paths), reference scaling (every reference has the
// current frame's size), and the imp_msk_bld border-aware blend.

// Shifts of signed sums and positions are the spec's arithmetic shifts (floor).
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// MV_REFINE_PREC_BITS: refined vectors are in 1/16 of a luma sample.
inline constexpr int mv_refine_prec_bits = 4;

// OPFL_MV_DELTA_LIMIT: the largest optical flow offset, one sample.
inline constexpr int opfl_mv_delta_limit = 1 << mv_refine_prec_bits;

// Bounds of a refined vector component (7.13.3.12).
inline constexpr int opfl_mv_min = -(1 << 17);
inline constexpr int opfl_mv_max = (1 << 17) - 1;

// OPFL_GRAD_UNIT: the gradient stencil does not reach across these squares of the block.
inline constexpr int opfl_grad_unit = 16;

// MAX_LS_BITS.
inline constexpr int max_ls_bits = 26;

// The luma tile of refine-MV (16 >> subX by 16 >> subY in a chroma plane), and its search
// range in whole samples.
inline constexpr int refinemv_tile_side = 16;
inline constexpr int refinemv_search_range = 2;

// One vector per reference list (the spec's mvs[ 2 ], candMvs, offsetMvs).
using MvPair = std::array<Mv, 2>;

// ---------------------------------------------------------------------------------------
// Optical flow kernels.

// The order hint distances of 7.13.3.9, reduced to 1 or 2 with their ratio's sign and order.
struct OpflDistances {
    int d0 = 0;
    int d1 = 0;

    friend constexpr bool operator==(OpflDistances, OpflDistances) = default;
};

// 7.13.3.9: no refinement (nullopt) when either distance is 0; otherwise equal magnitudes
// become 1 and 1, and unequal ones 2 for the larger and 1 for the smaller, signs kept.
[[nodiscard]] constexpr std::optional<OpflDistances> opfl_distances(int dist0, int dist1) {
    if (dist0 == 0 || dist1 == 0) {
        return std::nullopt;
    }
    int const mag0 = dist0 < 0 ? -dist0 : dist0;
    int const mag1 = dist1 < 0 ? -dist1 : dist1;
    int const reduced0 = mag0 > mag1 ? 2 : 1;
    int const reduced1 = mag1 > mag0 ? 2 : 1;
    return OpflDistances{
        .d0 = dist0 < 0 ? -reduced0 : reduced0,
        .d1 = dist1 < 0 ? -reduced1 : reduced1,
    };
}

[[nodiscard]] constexpr bool opfl_distances_valid(OpflDistances dist) {
    auto const ok = [](int d) {
        return d == 1 || d == 2 || d == -1 || d == -2;
    };
    return ok(dist.d0) && ok(dist.d1) && (std::abs(dist.d0) != 2 || std::abs(dist.d1) != 2);
}

// The tmp, pDiff, xGrad and yGrad values of 7.13.3.10 and 7.13.3.11. With reduced distances
// (|d0| + |d1| <= 3) and samples scaled to 8 bits, tmp spans at most 768 values and
// |tmp| <= 768, |pDiff| <= 256, and a gradient, whose positive stencil weights sum to at most
// 2 * 42, satisfies |gradient| <= 84 * 768 / 128 = 504 (`refinement_oracle` checks it), so
// 16 bits hold them.
using OpflValue = int16_t;
using OpflView = BasicPlaneView<OpflValue>;
using ConstOpflView = BasicPlaneView<OpflValue const>;

// The largest side `opfl_difference` and `opfl_gradients` take.
inline constexpr int max_opfl_side = max_inter_block_size;

[[nodiscard]] constexpr bool opfl_difference_args_valid(
    ConstPlaneView pred0,
    ConstPlaneView pred1,
    OpflDistances dist,
    OpflView tmp,
    OpflView pdiff
) {
    return tmp.width >= 1 && tmp.width <= max_opfl_side && tmp.height >= 1
           && tmp.height <= max_opfl_side && pred0.width == tmp.width && pred0.height == tmp.height
           && pred1.width == tmp.width && pred1.height == tmp.height && pdiff.width == tmp.width
           && pdiff.height == tmp.height && opfl_distances_valid(dist);
}

// 7.13.3.10 on the two single predictions after Clip1 (the bilinear predictions of
// 7.13.3.13, as `predict_inter` gives them; samples in [0, max_sample(depth)]):
// tmp = Round2Signed(d0 * p0 - d1 * p1, BitDepth - 8), pdiff = Round2Signed(p0 - p1,
// BitDepth - 8). Every variant takes the samples of a depth up to 12 bits.
void opfl_difference(
    ConstPlaneView pred0,
    ConstPlaneView pred1,
    OpflDistances dist,
    OpflView tmp,
    OpflView pdiff,
    BitDepth depth
) NY_PRE(opfl_difference_args_valid(pred0, pred1, dist, tmp, pdiff));

[[nodiscard]] constexpr bool opfl_gradients_args_valid(
    ConstOpflView tmp,
    OpflView x_grad,
    OpflView y_grad
) {
    return tmp.width >= 1 && tmp.width <= max_opfl_side && tmp.height >= 1
           && tmp.height <= max_opfl_side && x_grad.width == tmp.width
           && x_grad.height == tmp.height && y_grad.width == tmp.width
           && y_grad.height == tmp.height;
}

// 7.13.3.11: the gradients of `tmp`, whose top-left sample is the block's. The stencil stays
// inside each `opfl_grad_unit` square counted from that sample. The variants take the values
// `opfl_difference` makes: |tmp| <= 768.
void opfl_gradients(ConstOpflView tmp, OpflView x_grad, OpflView y_grad) NY_PRE(
    opfl_gradients_args_valid(tmp, x_grad, y_grad)
);

// Optical flow blocks are 4x4 or 8x8 luma samples.
[[nodiscard]] constexpr bool opfl_solve_args_valid(
    ConstOpflView x_grad,
    ConstOpflView y_grad,
    ConstOpflView pdiff,
    OpflDistances dist
) {
    int const n = x_grad.width;
    return (n == 4 || n == 8) && x_grad.height == n && y_grad.width == n && y_grad.height == n
           && pdiff.width == n && pdiff.height == n && opfl_distances_valid(dist);
}

// 7.13.3.12 for one n x n block: the offsets mvDelta[ list ] (1/16 of a luma sample, each
// component clipped to +-OPFL_MV_DELTA_LIMIT), or nullopt when the determinant is not
// positive and the block keeps its vectors.
[[nodiscard]] std::optional<MvPair> opfl_solve(
    ConstOpflView x_grad,
    ConstOpflView y_grad,
    ConstOpflView pdiff,
    OpflDistances dist
) NY_PRE(opfl_solve_args_valid(x_grad, y_grad, pdiff, dist));

// ---------------------------------------------------------------------------------------
// Refine-MV kernel.

// The search scores blocks of 12 or 20 samples a side (an 8 or 16 tile and 2 on each side).
[[nodiscard]] constexpr bool refinemv_sad_args_valid(ConstPlaneView pred0, ConstPlaneView pred1) {
    return pred0.width >= 1 && pred0.width <= refinemv_tile_side + (2 * refinemv_search_range)
           && pred0.height >= 1 && pred0.height <= refinemv_tile_side + (2 * refinemv_search_range)
           && pred1.width == pred0.width && pred1.height == pred0.height;
}

// 7.13.3.6, get_sad( w, h, 1 ) >> (BitDepth - 8) on two predictions after Clip1: the sum of
// absolute differences over the even rows. Every variant takes samples up to 12 bits.
[[nodiscard]] int refinemv_sad(ConstPlaneView pred0, ConstPlaneView pred1, BitDepth depth) NY_PRE(
    refinemv_sad_args_valid(pred0, pred1)
);

// ---------------------------------------------------------------------------------------
// Reference areas.

// RefFirstX, RefFirstY, RefLastX and RefLastY of 7.13.3.5: the samples a prediction may read.
struct InterReferenceArea {
    int first_x = 0;
    int first_y = 0;
    int last_x = 0;
    int last_y = 0;

    friend constexpr bool operator==(InterReferenceArea, InterReferenceArea) = default;
};

// 7.13.3.5 for a block of `width` x `height` at `start` (from `inter_position`, unscaled) in a
// plane of `plane_width` x `plane_height` samples: 3 samples before and 4 after the block, or
// 1 and 2 for a side of 4, clipped to the plane.
[[nodiscard]] constexpr InterReferenceArea
inter_reference_area(InterPosition start, int width, int height, int plane_width, int plane_height) NY_PRE(
    is_inter_block_side(width) && is_inter_block_side(height)
) NY_PRE(plane_width >= 1 && plane_height >= 1) {
    auto const span = [](int start_q10, int side, int last) {
        int const first = start_q10 >> scale_subpel_bits;
        int const end = first + side - 1;
        int const before = side == 4 ? 1 : 3;
        int const after = side == 4 ? 2 : 4;
        return std::array{
            std::clamp(first - before, 0, last),
            std::clamp(end + after, 0, last),
        };
    };
    auto const x = span(start.x, width, plane_width - 1);
    auto const y = span(start.y, height, plane_height - 1);
    return {.first_x = x[0], .first_y = y[0], .last_x = x[1], .last_y = y[1]};
}

// The kernels a refined compound block runs, as `ConvolveKernels` is for the sub-pixel filters:
// the table's entries (`refinement_kernels(table)`), and the scalar ones by default.
using OpflDifferenceFn =
    void (*)(ConstPlaneView, ConstPlaneView, OpflDistances, OpflView, OpflView, BitDepth);
using OpflGradientsFn = void (*)(ConstOpflView, OpflView, OpflView);
using RefinemvSadFn = int (*)(ConstPlaneView, ConstPlaneView, BitDepth);

struct RefinementKernels {
    OpflDifferenceFn opfl_difference = nyav2::opfl_difference;
    OpflGradientsFn opfl_gradients = nyav2::opfl_gradients;
    RefinemvSadFn refinemv_sad = nyav2::refinemv_sad;
};

// ---------------------------------------------------------------------------------------
// Refinement of a compound block.

// The vectors the refinement leaves for each 4x4 luma unit of the block, counted from the
// block's top-left unit (the spec's RefineMvs, OpflMvs and MvDeltas):
// - `refine`: refine-MV's vectors (offsetMvs, 1/8 luma), written for every unit of a block
//   predicted with refine-MV;
// - `opfl` and `delta`: the optical flow vectors (1/16 luma) and their offsets from the
//   signalled ones. Every unit starts at mvs * 2 and 0; the solve then writes the top-left
//   unit of each 4x4 or 8x8 optical flow block, so the other units of an 8x8 block keep the
//   start values, as in the spec. Written for a block predicted with optical flow.
// Motion field storage and deblocking read them; chroma prediction reads them from luma.
struct RefinedMvs {
    static constexpr int max_units = max_inter_block_size / 4;

    std::array<MvPair, static_cast<size_t>(max_units* max_units)> refine{};
    std::array<MvPair, static_cast<size_t>(max_units* max_units)> opfl{};
    std::array<MvPair, static_cast<size_t>(max_units* max_units)> delta{};

    [[nodiscard]] static constexpr size_t index(int row, int col) NY_PRE(
        row >= 0 && row < max_units && col >= 0 && col < max_units
    ) {
        return (static_cast<size_t>(row) * max_units) + static_cast<size_t>(col);
    }
};

struct RefinedCompoundBlock {
    int x = 0; // top-left sample of the block in the plane
    int y = 0;
    int width = 0; // the plane's samples (the spec's w and h)
    int height = 0;
    bool chroma = false; // plane > 0
    PlaneSubsampling sub; // the plane's
    MvPair mvs{}; // Mvs[ candRow ][ candCol ], 1/8 of a luma sample
    std::array<ConstPlaneView, 2> references{};
    std::array<int, 2> distances{}; // relative_dist( OrderHint, OrderHints[ ref ] )
    bool optflow = false; // useOptflowRefinement (LumaUseOptflowRefinement outside TIP)
    bool refinemv = false; // useRefinemv (use_refinemv outside TIP)
    bool keep_centre = true; // the search may keep the signalled vectors: !is_switchable_refinemv()
    BitDepth depth = BitDepth::Eight;
    RefinementKernels kernels{};
};

[[nodiscard]] constexpr bool refined_compound_block_valid(RefinedCompoundBlock const& block) {
    auto const mv_ok = [](Mv mv) {
        return mv.row > mv_low && mv.row < mv_upp && mv.col > mv_low && mv.col < mv_upp;
    };
    int const luma_w = block.width << block.sub.x;
    int const luma_h = block.height << block.sub.y;
    return plane_subsampling_valid(block.sub) && (block.chroma || block.sub == PlaneSubsampling{})
           && is_inter_block_side(luma_w) && is_inter_block_side(luma_h) && luma_w >= 8
           && luma_h >= 8 && luma_w % 8 == 0 && luma_h % 8 == 0 && block.x >= 0 && block.y >= 0
           && block.x <= max_inter_coordinate && block.y <= max_inter_coordinate
           && (block.optflow || block.refinemv) && (!block.refinemv || luma_w >= 16 || luma_h >= 16)
           && mv_ok(block.mvs[0]) && mv_ok(block.mvs[1]) && block.references[0].width >= 1
           && block.references[0].height >= 1 && block.references[1].width >= 1
           && block.references[1].height >= 1;
}

// The size predict_subblock (7.13.3.14) is invoked with in a block refined this way: the
// optical flow sub-block, or refine-MV's tile. When it differs from the block, 7.13.3.15
// saves it for deblocking (SubPuSize).
struct SubblockSize {
    int width = 0;
    int height = 0;

    friend constexpr bool operator==(SubblockSize, SubblockSize) = default;
};

[[nodiscard]] constexpr SubblockSize refined_subblock_size(
    int width,
    int height,
    PlaneSubsampling sub,
    bool optflow,
    bool refinemv
) {
    int const tile_w = refinemv ? std::min(width, refinemv_tile_side >> sub.x) : width;
    int const tile_h = refinemv ? std::min(height, refinemv_tile_side >> sub.y) : height;
    if (!optflow) {
        return {.width = tile_w, .height = tile_h};
    }
    int const luma_n = (tile_h << sub.y) <= 8 && (tile_w << sub.x) <= 8 ? 4 : 8;
    return {.width = std::max(4, luma_n >> sub.x), .height = std::max(4, luma_n >> sub.y)};
}

// 7.13.3.1 to 7.13.3.14 for a compound block outside TIP with refine-MV, optical flow or both:
// the spec's Preds[ 0 ] and Preds[ 1 ] (compound rounding, `pred0` and `pred1` the block's
// size), and for luma the vectors in `mvs` (written for the block's units). A chroma block
// reads the vectors its luma block left in `mvs`.
void predict_refined_compound(RefinedCompoundBlock const& block, RefinedMvs& mvs, InterPredView pred0, InterPredView pred1) NY_PRE(refined_compound_block_valid(block)) NY_PRE(
    pred0.width == block.width && pred0.height == block.height
) NY_PRE(pred1.width == block.width && pred1.height == block.height);

// ---------------------------------------------------------------------------------------
// Block adaptive weighted prediction.

// The fixed point of alpha: alpha 1 << bawp_shift keeps the prediction's scale.
inline constexpr int bawp_shift = 8;

struct BawpParams {
    int alpha = 1 << bawp_shift;
    int beta = -(1 << (bawp_shift - 1));

    friend constexpr bool operator==(BawpParams, BawpParams) = default;
};

// How alpha is found (7.13.3.25).
enum class BawpAlpha : uint8_t {
    Derived, // luma: fitted to the templates (implicit BAWP, and the morphological prediction)
    Explicit, // luma: `alpha` from `bawp_explicit_alpha`
    Chroma, // chroma: the luma alpha (BawpAlpha), or 1 << bawp_shift when no template exists
};

// 7.13.3.25 explicit alpha: 256 + 16 * scale, with scale list_index + 1 (0 for NEARMV, 1 for
// NEWMV with use_amvd, 2 otherwise), one more when the first reference is more than 4 away
// (Abs( relative_dist(...) )), and negative unless explicit_bawp_scale.
[[nodiscard]] constexpr int bawp_explicit_alpha(
    int list_index,
    int first_ref_dist,
    bool positive
) NY_PRE(list_index >= 0 && list_index <= 2 && first_ref_dist >= 0) {
    int const scale = list_index + 1 + (first_ref_dist > 4 ? 1 : 0);
    return (1 << bawp_shift) + (16 * (positive ? scale : -scale));
}

// to_fullmv: a 1/8 component rounded to whole samples, ties away from zero.
[[nodiscard]] constexpr int to_fullmv(int component) {
    return (component + 3 + (component >= 0 ? 1 : 0)) >> 3;
}

// Where the block's templates lie. `x`, `y`, `width` and `height` are the block in the plane,
// `ref_x` and `ref_y` its full-sample position in the reference: ((MiCol * MI_SIZE +
// to_fullmv( mv[ 1 ] )) >> subX, the same for rows; `bawp_reference_position`). The plane is
// `plane_width` x `plane_height` (MiCols * MI_SIZE >> subX by MiRows * MI_SIZE >> subY).
struct BawpBlock {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    int ref_x = 0;
    int ref_y = 0;
    int plane_width = 0;
    int plane_height = 0;
    bool chroma = false;
    bool above = false; // AvailU
    bool left = false; // AvailL
};

struct BawpPosition {
    int x = 0;
    int y = 0;
};

[[nodiscard]] constexpr BawpPosition bawp_reference_position(
    int mi_row,
    int mi_col,
    Mv mv,
    PlaneSubsampling sub
) {
    return {
        .x = ((mi_col * 4) + to_fullmv(mv.col)) >> sub.x,
        .y = ((mi_row * 4) + to_fullmv(mv.row)) >> sub.y,
    };
}

// The conformance requirements of 7.13.3.25 (the reference templates lie in the picture), the
// current templates inside `current`, and the planes' sizes. The block clipped to the plane
// has even sides, as planes of MiCols * MI_SIZE >> subX samples give.
[[nodiscard]] constexpr bool bawp_args_valid(
    ConstPlaneView current,
    ConstPlaneView reference,
    BawpBlock const& block,
    BawpAlpha mode,
    int alpha
) {
    int const bw = std::min(block.plane_width - block.x, block.width);
    int const bh = std::min(block.plane_height - block.y, block.height);
    bool const alpha_ok =
        mode == BawpAlpha::Derived || (alpha > -(2 << bawp_shift) && alpha < (2 << bawp_shift));
    return is_inter_block_side(block.width) && is_inter_block_side(block.height) && bw >= 2
           && bh >= 2 && bw % 2 == 0 && bh % 2 == 0 && block.ref_x >= 1 && block.ref_y >= 1
           && block.ref_x + bw <= block.plane_width && block.ref_y + bh <= block.plane_height
           && (!block.above || block.y >= 1) && (!block.left || block.x >= 1)
           && current.width >= block.plane_width && current.height >= block.plane_height
           && reference.width >= block.plane_width && reference.height >= block.plane_height
           && (mode != BawpAlpha::Chroma || block.chroma)
           && (mode == BawpAlpha::Chroma || !block.chroma) && alpha_ok;
}

// 7.13.3.25: alpha and beta from the templates. `current` is CurrFrame's plane (reconstructed
// above and left of the block), `reference` the reference's plane (the current one for the
// morphological prediction), both with the picture's top-left sample first. `alpha` is the
// explicit or the luma alpha (ignored for `Derived`).
[[nodiscard]] BawpParams bawp_params(
    ConstPlaneView current,
    ConstPlaneView reference,
    BawpBlock const& block,
    BawpAlpha mode,
    int alpha
) NY_PRE(bawp_args_valid(current, reference, block, mode, alpha));

// The largest beta `apply_bawp` takes. `bawp_params` gives |alpha| < 2 << bawp_shift and a beta
// that is the templates' mean reconstruction times 1 << bawp_shift minus alpha times their
// mean reference (below 2^22 in magnitude for 12-bit samples), so a 12-bit sample times alpha
// plus beta fits 32 bits, which the variants compute in.
inline constexpr int max_bawp_beta = 1 << 24;

[[nodiscard]] constexpr bool bawp_apply_args_valid(PlaneView prediction, BawpParams params) {
    return is_inter_block_side(prediction.width) && is_inter_block_side(prediction.height)
           && params.alpha > -(2 << bawp_shift) && params.alpha < (2 << bawp_shift)
           && params.beta >= -max_bawp_beta && params.beta <= max_bawp_beta;
}

// 7.13.3.25, last step: Clip1((prediction * alpha + beta) >> bawp_shift) for every sample.
void apply_bawp(PlaneView prediction, BawpParams params, BitDepth depth) NY_PRE(
    bawp_apply_args_valid(prediction, params)
);

using ApplyBawpFn = void (*)(PlaneView, BawpParams, BitDepth);

// The AVX2 variants (refinement_avx2.cpp): the same contracts and results, for the inputs
// the notes name.
namespace avx2 {

void opfl_difference(
    ConstPlaneView pred0,
    ConstPlaneView pred1,
    OpflDistances dist,
    OpflView tmp,
    OpflView pdiff,
    BitDepth depth
) NY_PRE(opfl_difference_args_valid(pred0, pred1, dist, tmp, pdiff));

void opfl_gradients(ConstOpflView tmp, OpflView x_grad, OpflView y_grad) NY_PRE(
    opfl_gradients_args_valid(tmp, x_grad, y_grad)
);

[[nodiscard]] int refinemv_sad(ConstPlaneView pred0, ConstPlaneView pred1, BitDepth depth) NY_PRE(
    refinemv_sad_args_valid(pred0, pred1)
);

void apply_bawp(PlaneView prediction, BawpParams params, BitDepth depth) NY_PRE(
    bawp_apply_args_valid(prediction, params)
);

} // namespace avx2

// The AVX-512 variant (refinement_avx512.cpp).
namespace avx512 {

void apply_bawp(PlaneView prediction, BawpParams params, BitDepth depth) NY_PRE(
    bawp_apply_args_valid(prediction, params)
);

} // namespace avx512

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
