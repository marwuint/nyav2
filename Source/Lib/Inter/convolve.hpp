#pragma once

#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

// Positions and offsets are signed; their shifts are arithmetic (floor), as in the spec.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// Translational inter prediction without scaling: motion-vector scaling (AV2 spec 7.13.3.17)
// at equal frame sizes, block inter prediction (7.13.3.18) with rounding (7.13.3.16), and
// COMPOUND_AVERAGE (7.13.3.14).

// The largest block side the prediction kernels take (MAX_SB_SIZE).
inline constexpr int max_inter_block_size = 256;

// Rows of `intermediate` beyond the block height: the taps above and below a row.
inline constexpr int inter_extra_rows = subpel_taps - 1;

// The spec's `intermediate` sample: the horizontal pass rounded by InterRound0. It lies in
// [-7166, 23546] at every bit depth (sharp kernels at the sample extremes), so 16 bits hold it.
using InterIntermediate = int16_t;
using InterIntermediateView = BasicPlaneView<InterIntermediate>;
using ConstInterIntermediateView = BasicPlaneView<InterIntermediate const>;

// Weight of the first prediction in COMPOUND_AVERAGE (CwpIdx, or a Tip_Weighting_Factor):
// the second gets (1 << cwp_weight_bits) - weight. CWP_EQUAL (cwp_equal, Common/inter_mode.hpp)
// is 8. The tables reach -4 and 20.
inline constexpr int cwp_weight_bits = 4;
inline constexpr int cwp_weight_min = -4;
inline constexpr int cwp_weight_max = 20;

[[nodiscard]] constexpr bool is_inter_block_side(int size) {
    return size >= 1 && size <= max_inter_block_size;
}

// Samples lie in [0, max_sample(depth)]. A kernel reads only its source view.

// `src` holds the reference samples from 3 columns left of the block to 4 columns right of
// it, so it is `dst.width + 7` wide; `dst` may be up to `max_inter_block_size + 7` rows.
[[nodiscard]] constexpr bool convolve_horizontal_args_valid(
    ConstPlaneView src,
    InterIntermediateView dst
) {
    return is_inter_block_side(dst.width) && dst.height >= 1
           && dst.height <= max_inter_block_size + inter_extra_rows
           && src.width == dst.width + subpel_taps - 1 && src.height == dst.height;
}

// `src` is the intermediate array of a `width` x `height` block: `height + 7` rows.
[[nodiscard]] constexpr bool convolve_vertical_args_valid(
    ConstInterIntermediateView src,
    int width,
    int height
) {
    return is_inter_block_side(width) && is_inter_block_side(height) && src.width == width
           && src.height == height + inter_extra_rows;
}

[[nodiscard]] constexpr bool compound_average_args_valid(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst
) {
    return is_inter_block_side(dst.width) && is_inter_block_side(dst.height)
           && pred0.width == dst.width && pred0.height == dst.height && pred1.width == dst.width
           && pred1.height == dst.height && weight >= cwp_weight_min && weight <= cwp_weight_max;
}

// dst(r, c) = Round2(sum over t of kernel[t] * src(r, c + t), InterRound0).
void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) NY_PRE(convolve_horizontal_args_valid(src, dst));

// dst(r, c) = Clip1(Round2(sum over t of kernel[t] * src(r + t, c), InterRound1)), with the
// rounding of a single prediction.
void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

enum class SubpelMetric : uint8_t {
    Sad,
    Sse,
};

// SAD or SSE against the clipped single prediction, without storing that prediction.
[[nodiscard]] uint64_t convolve_vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) NY_PRE(convolve_vertical_args_valid(src, original.width, original.height));

// dst(r, c) = Round2(sum over t of kernel[t] * src(r + t, c), InterRound1), with the rounding
// of a compound prediction: the spec's Preds[ refList ], in `compound_pred_range(depth)`.
void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

// COMPOUND_AVERAGE of 7.13.3.14, for predictions in `compound_pred_range(depth)`:
// dst = Clip1(Round2(weight * pred0 + (16 - weight) * pred1, 4 + InterPostRound)).
void compound_average(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) NY_PRE(compound_average_args_valid(pred0, pred1, weight, dst));

// Same contracts and output at every bit depth.
namespace avx2 {

void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) NY_PRE(convolve_horizontal_args_valid(src, dst));

void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

[[nodiscard]] uint64_t convolve_vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) NY_PRE(convolve_vertical_args_valid(src, original.width, original.height));

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

void compound_average(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) NY_PRE(compound_average_args_valid(pred0, pred1, weight, dst));

} // namespace avx2

// Same contracts and output at every bit depth.
namespace avx512 {

void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) NY_PRE(convolve_horizontal_args_valid(src, dst));

void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

[[nodiscard]] uint64_t convolve_vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) NY_PRE(convolve_vertical_args_valid(src, original.width, original.height));

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

void compound_average(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) NY_PRE(compound_average_args_valid(pred0, pred1, weight, dst));

} // namespace avx512

// Units of the `Mv` given to `inter_position`: the spec's `prescaled` 0 (1/8 of a luma
// sample, every coded vector) or 1 (1/16 of a luma sample, the refined vectors of optical
// flow and TIP).
enum class MvUnit : uint8_t {
    EighthLuma,
    SixteenthLuma,
};

// Where a block reads the reference: the spec's startX and startY, in 1/1024 of a sample of
// the plane. Without scaling the step between samples is one sample, 1 << scale_subpel_bits.
struct InterPosition {
    int x = 0;
    int y = 0;
};

// Positions, block sides and vectors are bounded far beyond any stream so that the
// arithmetic below cannot overflow.
inline constexpr int max_inter_coordinate = 1 << 16;
inline constexpr int max_reference_offset = 1 << 20;

// The largest vector component in `unit`: MV_UPP (2^16) in 1/8 of a luma sample, and 2^17 in
// 1/16, the bound of the refined vectors (Clip3(-(1 << 17), (1 << 17) - 1, ...) of 7.13.3.12).
[[nodiscard]] constexpr int max_mv_component(MvUnit unit) {
    return unit == MvUnit::SixteenthLuma ? 1 << 17 : 1 << 16;
}

[[nodiscard]] constexpr bool inter_position_args_valid(
    int x,
    int y,
    Mv mv,
    MvUnit unit,
    PlaneSubsampling sub
) {
    auto const coordinate_ok = [](int v) {
        return v >= 0 && v <= max_inter_coordinate;
    };
    int const limit = max_mv_component(unit);
    auto const mv_ok = [&](int v) {
        return v >= -limit && v <= limit;
    };
    return coordinate_ok(x) && coordinate_ok(y) && mv_ok(mv.row) && mv_ok(mv.col)
           && plane_subsampling_valid(sub);
}

// AV2 spec 7.13.3.17 for a reference of the current frame's size: the position of the
// block whose top-left sample is (x, y) in the plane, moved by `mv`, whose components are in
// the luma units `unit` names (a coded vector is in 1/8 samples, as `Mv` is). `sub` is the
// plane's. An 1/8 vector is doubled and shifted down by the subsampling (floor); an 1/16
// vector is divided with Round2Signed.
[[nodiscard]] InterPosition inter_position(
    int x,
    int y,
    Mv mv,
    MvUnit unit,
    PlaneSubsampling sub
) NY_PRE(inter_position_args_valid(x, y, mv, unit, sub));

// `reference` is the area a prediction may read, the spec's ref[ plane ] restricted to
// firstX..lastX and firstY..lastY, and positions count from its top-left sample. For an
// ordinary block it is the reference's coded plane, ((RefMiCols * MI_SIZE) >> subX) by
// ((RefMiRows * MI_SIZE) >> subY) samples (Picture::coded_plane); for intra block copy the
// current frame's; with useRefArea the subview RefFirstX..RefLastX, RefFirstY..RefLastY,
// with the position moved by the subview's offset.
[[nodiscard]] constexpr bool inter_prediction_args_valid(
    ConstPlaneView reference,
    InterPosition position,
    int width,
    int height
) {
    auto const offset_ok = [](int v) {
        return (v >> scale_subpel_bits) >= -max_reference_offset
               && (v >> scale_subpel_bits) <= max_reference_offset;
    };
    return reference.width >= 1 && reference.height >= 1 && is_inter_block_side(width)
           && is_inter_block_side(height) && offset_ok(position.x) && offset_ok(position.y);
}

// The buffers `predict_inter` and `predict_inter_compound` work in, one tile of at most
// `tile_side` square at a time: the reference samples of a tile at a picture edge (inside the
// picture the passes read the reference itself) and the tile's intermediate array. A worker
// owns one and passes it in `ConvolveKernels`; nothing in it carries over between calls, so it
// is never cleared.
struct InterWorkspace {
    static constexpr int tile_side = 64;
    static constexpr int tile_source_side = tile_side + subpel_taps - 1;
    alignas(32) std::array<Sample, size_t{tile_source_side} * tile_source_side> source;
    alignas(32) std::array<InterIntermediate, size_t{tile_source_side} * tile_side> intermediate;
};

struct ConvolveKernels {
    void (*horizontal)(ConstPlaneView, SubpelKernel, InterIntermediateView, BitDepth) =
        convolve_horizontal;
    void (*vertical)(ConstInterIntermediateView, SubpelKernel, PlaneView, BitDepth) =
        convolve_vertical;
    void (*vertical_compound)(ConstInterIntermediateView, SubpelKernel, InterPredView, BitDepth) =
        convolve_vertical_compound;
    // The caller's buffers; without them a call puts its own on the stack.
    InterWorkspace* workspace = nullptr;
};

// AV2 spec 7.13.3.18 with xStep = yStep = 1 << scale_subpel_bits: the single prediction of
// the block `dst` with `filter`, clipped to the sample range (the CurrFrame value of
// 7.13.3.14 for isCompound 0). Reference samples outside `reference` take the value of the
// nearest sample inside (Clip3 of the coordinates), so no border is read.
void predict_inter(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    PlaneView dst,
    BitDepth depth,
    ConvolveKernels const& kernels = {}
) NY_PRE(inter_prediction_args_valid(reference, position, dst.width, dst.height)) NY_PRE(is_valid(filter));

// The same with the rounding of a compound prediction (isCompound 1): the spec's Preds[ refList ]
// that `compound_average` or a mask blend combines.
void predict_inter_compound(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    InterPredView dst,
    BitDepth depth,
    ConvolveKernels const& kernels = {}
) NY_PRE(inter_prediction_args_valid(reference, position, dst.width, dst.height)) NY_PRE(is_valid(filter));

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
