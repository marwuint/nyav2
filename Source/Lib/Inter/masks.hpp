#pragma once

#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Blend masks of inter prediction, from AV2 spec 7.13.3.27 (wedge mask), 7.13.3.28
// (difference weight mask) and 7.13.3.29 (intra mode variant mask). 7.13.3.30 applies them;
// that is `blend.hpp`.
//
// A mask holds blend weights in [0, mask_weight_max]. Weight `m` takes `m / 64` of the first
// prediction and the rest of the second.

inline constexpr int mask_weight_bits = 6;
inline constexpr int mask_weight_max = 64; // 2^mask_weight_bits

using MaskWeight = uint8_t;
using MaskView = BasicPlaneView<MaskWeight>;
using ConstMaskView = BasicPlaneView<MaskWeight const>;

// A prediction before its final rounding: what the spec calls `Preds[]` when the block is
// compound. It is the output of the sub-pixel filters at the precision the spec's rounding
// variables leave (InterRound0 = 3, InterRound1 = 7), so it lies a few bits above the sample
// range and can be negative. The data must have magnitude below 2^20; the blend and mask
// kernels compute in 32 bits.
using CompoundPred = int32_t;
using CompoundView = BasicPlaneView<CompoundPred>;
using ConstCompoundView = BasicPlaneView<CompoundPred const>;

// The spec's InterPostRound of a compound block: 2 * FILTER_BITS - (InterRound0 +
// InterRound1) with the rounding variables of 7.13.3.16. The compound kernels take it as an
// argument, so the one constant lives with the caller of the filters. A 12-bit AVM stream
// uses 2 here, because AVM widens the first filter pass by two bits.
inline constexpr int compound_post_round = 4;
inline constexpr int max_post_round = 14;

// ----- Wedge masks -----

inline constexpr int wedge_count = 68; // WEDGE_TYPES
inline constexpr int wedge_angle_count = 20; // WEDGE_ANGLES
inline constexpr int wedge_master_size = 128; // MASK_MASTER_SIZE

// Which block sizes carry a wedge (Wedge_Bits[bsize] > 0). The spec takes `Wedge_Bits` from an
// attachment that our copy lacks; the set is AVM's `av2_is_wedge_used`: the ten sizes from 8x8
// to 64x64 with a side ratio of at most 2, the 1:4 shapes 8x32, 32x8, 16x64 and 64x16, and the
// 1:8 shapes 8x64 and 64x8.
[[nodiscard]] constexpr bool wedge_allowed(BlockSize size) {
    switch (size) {
    case BlockSize::Block8x8:
    case BlockSize::Block8x16:
    case BlockSize::Block16x8:
    case BlockSize::Block16x16:
    case BlockSize::Block16x32:
    case BlockSize::Block32x16:
    case BlockSize::Block32x32:
    case BlockSize::Block32x64:
    case BlockSize::Block64x32:
    case BlockSize::Block64x64:
    case BlockSize::Block8x32:
    case BlockSize::Block32x8:
    case BlockSize::Block16x64:
    case BlockSize::Block64x16:
    case BlockSize::Block8x64:
    case BlockSize::Block64x8:
        return true;
    default:
        return false;
    }
}

enum class WedgeBoundary : uint8_t {
    Sharp, // WEDGE_BOUNDARY_SHARP
    Smooth, // WEDGE_BOUNDARY_SMOOTH
};

// A block no larger than 16x16 in the order of the BlockSize enum uses the sharp boundary
// (the spec compares `bsize <= BLOCK_16X16`), so 8x32 and the other tall shapes are smooth.
[[nodiscard]] constexpr WedgeBoundary wedge_boundary(BlockSize size) {
    return to_index(size) <= to_index(BlockSize::Block16x16) ? WedgeBoundary::Sharp
                                                             : WedgeBoundary::Smooth;
}

// True when `wedge_mask` accepts these arguments: a block size that carries a wedge, a wedge
// index below `wedge_count`, a sign of 0 or 1, and an output that fits inside the block. O(1).
[[nodiscard]] constexpr bool wedge_mask_args_valid(
    BlockSize size,
    int wedge_index,
    int sign,
    MaskView out
) {
    return is_valid(size) && wedge_allowed(size) && wedge_index >= 0 && wedge_index < wedge_count
           && (sign == 0 || sign == 1) && out.width >= 1 && out.height >= 1
           && out.width <= block_width(size) && out.height <= block_height(size)
           && out.stride >= out.width;
}

// WedgeMasks[size][sign][wedge_index] (7.13.3.27): the top left `out.width` x `out.height`
// weights of the block's wedge mask. A sign of 1 gives 64 minus the weights of sign 0.
// The spec builds a table of every mask once; each weight depends only on its own position,
// so this computes them directly and keeps no table.
void wedge_mask(BlockSize size, int wedge_index, int sign, MaskView out) NY_PRE(
    wedge_mask_args_valid(size, wedge_index, sign, out)
);

// ----- Difference weight mask -----

// True when `diff_weight_mask` accepts these arguments: three views of one size, and a
// post-round the intermediate precision can have. O(1).
[[nodiscard]] constexpr bool diff_weight_mask_args_valid(
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    int post_round,
    MaskView out
) {
    return out.width >= 1 && out.height >= 1 && out.stride >= out.width && pred0.width == out.width
           && pred0.height == out.height && pred1.width == out.width && pred1.height == out.height
           && post_round >= 0 && post_round <= max_post_round;
}

// Difference weight mask (7.13.3.28): the weight grows with the difference of the two
// predictions. `inverted` is `mask_type` (UNIFORM_45_INV), which gives 64 minus the weight.
// `depth` and `post_round` bring the difference back to 8-bit units.
void diff_weight_mask(
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    BitDepth depth,
    int post_round,
    bool inverted,
    MaskView out
) NY_PRE(diff_weight_mask_args_valid(pred0, pred1, post_round, out));

// ----- Smooth inter-intra masks -----

// `interintra_mode` (Table 6.24).
enum class InterIntraMode : uint8_t {
    Dc, // II_DC_PRED: weight 32 everywhere
    V, // II_V_PRED: weight falls with the row
    H, // II_H_PRED: weight falls with the column
    Smooth, // II_SMOOTH_PRED: weight falls with the smaller of row and column
};

inline constexpr size_t inter_intra_mode_count = 4;

[[nodiscard]] constexpr bool is_valid(InterIntraMode mode) {
    return static_cast<size_t>(mode) < inter_intra_mode_count;
}

// True when `smooth_inter_intra_mask` accepts these arguments: a mode, and a mask whose
// sides are powers of two of at most 128. O(1).
[[nodiscard]] constexpr bool smooth_inter_intra_mask_args_valid(InterIntraMode mode, MaskView out) {
    auto const side_ok = [](int side) {
        return side >= 1 && side <= 128 && std::has_single_bit(static_cast<unsigned>(side));
    };
    return is_valid(mode) && side_ok(out.width) && side_ok(out.height) && out.stride >= out.width;
}

// Intra mode variant mask (7.13.3.29) of the size of `out`, which is the block of the plane
// that is predicted (chroma blocks use their own size, the mask is not subsampled).
void smooth_inter_intra_mask(InterIntraMode mode, MaskView out) NY_PRE(
    smooth_inter_intra_mask_args_valid(mode, out)
);

} // namespace nyav2
