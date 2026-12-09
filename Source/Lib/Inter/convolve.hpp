#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/interp_filters.hpp"

#include <cstdint>

// Positions and offsets are signed; their shifts are arithmetic (floor), as in the spec.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// Translational inter prediction from one reference without scaling: the motion vector
// scaling process (AV2 spec 7.13.3.17) at equal frame sizes, the block inter prediction
// process (7.13.3.18) with its rounding variables (7.13.3.16), and the COMPOUND_AVERAGE
// combination of two predictions (7.13.3.14).
//
// The block process is two separable passes, each a kernel the dispatch table can hold:
// `convolve_horizontal` builds the spec's `intermediate` array, and `convolve_vertical`
// (single prediction) or `convolve_vertical_compound` (one of two predictions) filters it.

// AV2 spec 7.13.3.16: the shifts after the horizontal pass (InterRound0) and the vertical
// pass (InterRound1), and the shift left for the end (InterPostRound).
//
// The spec gives 3 and 11 (single) or 7 (compound) at every bit depth. At 12 bits the
// horizontal output would not fit 16 bits; 12-bit streams are reserved (6.4.1), and these
// are AVM's values there (`get_conv_params_no_round`): InterRound0 5, and InterRound1 9 for
// a single prediction. See Docs/avm-spec-divergences.md.
struct InterRounding {
    int round0 = 0;
    int round1 = 0;
    int post_round = 0;
};

[[nodiscard]] constexpr InterRounding inter_rounding(BitDepth depth, bool compound) {
    int const extra = depth == BitDepth::Twelve ? 2 : 0;
    int const round0 = 3 + extra;
    int const round1 = compound ? 7 : 11 - extra;
    return {.round0 = round0, .round1 = round1, .post_round = (2 * filter_bits) - round0 - round1};
}

// The largest block side the prediction kernels take (MAX_SB_SIZE).
inline constexpr int max_inter_block_size = 256;

// Rows of `intermediate` beyond the block height: the taps above and below a row.
inline constexpr int inter_extra_rows = subpel_taps - 1;

// The spec's `intermediate` sample: the horizontal pass rounded by InterRound0. It lies in
// [-7166, 23546] at every bit depth (sharp kernels at the sample extremes), so 16 bits hold it.
using InterIntermediate = int16_t;
using InterIntermediateView = BasicPlaneView<InterIntermediate>;
using ConstInterIntermediateView = BasicPlaneView<InterIntermediate const>;

// One of the two predictions of a compound block: the spec's Preds[ refList ] for
// isCompound 1 plus `compound_offset`. Preds alone spans about 57600 values around zero;
// the offset makes it a 16-bit unsigned number. This is AVM's CONV_BUF_TYPE layout, so the
// blend kernels can be checked against AVM's d16 functions.
using CompoundSample = uint16_t;
using CompoundView = BasicPlaneView<CompoundSample>;
using ConstCompoundView = BasicPlaneView<CompoundSample const>;

// AVM's round offset: (1 << (offset_bits - round1)) + (1 << (offset_bits - round1 - 1)),
// where offset_bits = BitDepth + 2 * FILTER_BITS - InterRound0.
[[nodiscard]] constexpr int compound_offset(BitDepth depth) {
    InterRounding const rounding = inter_rounding(depth, true);
    int const shift = bit_count(depth) + (2 * filter_bits) - rounding.round0 - rounding.round1;
    return (1 << shift) + (1 << (shift - 1));
}

// Weight of the first prediction in COMPOUND_AVERAGE (CwpIdx, or a Tip_Weighting_Factor):
// the second gets (1 << cwp_weight_bits) - weight. CWP_EQUAL is 8. The tables reach -4 and 20.
inline constexpr int cwp_weight_bits = 4;
inline constexpr int cwp_equal = 8;
inline constexpr int cwp_weight_min = -4;
inline constexpr int cwp_weight_max = 20;

[[nodiscard]] constexpr bool is_inter_block_side(int size) {
    return size >= 1 && size <= max_inter_block_size;
}

// Kernels. Samples lie in [0, max_sample(depth)]. A kernel reads only its source view.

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
    ConstCompoundView pred0,
    ConstCompoundView pred1,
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

// dst(r, c) = Round2(sum over t of kernel[t] * src(r + t, c), InterRound1) +
// compound_offset(depth), with the rounding of a compound prediction.
void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    CompoundView dst,
    BitDepth depth
) NY_PRE(convolve_vertical_args_valid(src, dst.width, dst.height));

// COMPOUND_AVERAGE of 7.13.3.14: with P0 and P1 the two predictions less compound_offset,
// dst = Clip1(Round2(weight * P0 + (16 - weight) * P1, 4 + InterPostRound)).
void compound_average(
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) NY_PRE(compound_average_args_valid(pred0, pred1, weight, dst));

using ConvolveHorizontalFn =
    void (*)(ConstPlaneView src, SubpelKernel kernel, InterIntermediateView dst, BitDepth depth);
using ConvolveVerticalFn =
    void (*)(ConstInterIntermediateView src, SubpelKernel kernel, PlaneView dst, BitDepth depth);
using ConvolveVerticalCompoundFn =
    void (*)(ConstInterIntermediateView src, SubpelKernel kernel, CompoundView dst, BitDepth depth);
using CompoundAverageFn = void (*)(
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
);

// Positions.

// A motion vector as the spec's mv: mv[0] is the row, mv[1] the column.
struct MotionVector {
    int row = 0;
    int col = 0;
};

// Units of a motion vector given to the prediction: the spec's `prescaled` 0 (1/8 of a luma
// sample, every coded vector) or 1 (1/16 of a luma sample, the refined vectors of optical
// flow and TIP).
enum class MvUnit : uint8_t {
    EighthLuma,
    SixteenthLuma,
};

// Bits below the sample in a position (SCALE_SUBPEL_BITS).
inline constexpr int scale_subpel_bits = 10;

// Where a block reads the reference: the spec's startX and startY, in 1/1024 of a sample of
// the plane. Without scaling the step between samples is one sample, 1 << scale_subpel_bits.
struct InterPosition {
    int x = 0;
    int y = 0;
};

// Positions, block sides and vectors are bounded far beyond any stream so that the
// arithmetic below cannot overflow.
inline constexpr int max_inter_coordinate = 1 << 16;
inline constexpr int max_mv_component = 1 << 16;
inline constexpr int max_reference_offset = 1 << 20;

[[nodiscard]] constexpr bool inter_position_args_valid(
    int x,
    int y,
    MotionVector mv,
    int subsampling_x,
    int subsampling_y
) {
    auto const coordinate_ok = [](int v) {
        return v >= 0 && v <= max_inter_coordinate;
    };
    auto const mv_ok = [](int v) {
        return v >= -max_mv_component && v <= max_mv_component;
    };
    auto const subsampling_ok = [](int v) {
        return v == 0 || v == 1;
    };
    return coordinate_ok(x) && coordinate_ok(y) && mv_ok(mv.row) && mv_ok(mv.col)
           && subsampling_ok(subsampling_x) && subsampling_ok(subsampling_y);
}

// AV2 spec 7.13.3.17 for a reference of the current frame's size: the position of the
// block whose top-left sample is (x, y) in the plane, moved by `mv`. Subsampling is the
// plane's (0 for luma). An 1/8 vector is doubled and shifted down by the subsampling
// (floor); an 1/16 vector is divided with Round2Signed.
[[nodiscard]] InterPosition inter_position(
    int x,
    int y,
    MotionVector mv,
    MvUnit unit,
    int subsampling_x,
    int subsampling_y
) NY_PRE(inter_position_args_valid(x, y, mv, subsampling_x, subsampling_y));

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

// AV2 spec 7.13.3.18 with xStep = yStep = 1 << scale_subpel_bits: the single prediction of
// the block `dst` with `filter`, clipped to the sample range (the CurrFrame value of
// 7.13.3.14 for isCompound 0). Reference samples outside `reference` take the value of the
// nearest sample inside (Clip3 of the coordinates), so no border is read.
void predict_inter(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    PlaneView dst,
    BitDepth depth
) NY_PRE(inter_prediction_args_valid(reference, position, dst.width, dst.height)) NY_PRE(is_valid(filter));

// The same with the rounding of a compound prediction (isCompound 1), into one of the two
// prediction buffers that `compound_average` or a mask blend combines.
void predict_inter_compound(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    CompoundView dst,
    BitDepth depth
) NY_PRE(inter_prediction_args_valid(reference, position, dst.width, dst.height)) NY_PRE(is_valid(filter));

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
