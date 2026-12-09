#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/masks.hpp"

namespace nyav2 {

// The mask blend process of AV2 spec 7.13.3.30: two predictions combined with a mask.
//
// A mask has one weight per luma sample of the block, except the smooth inter-intra mask,
// which has one per sample of the plane it is built for. `MaskSubsampling` says how many mask
// weights cover one sample of the plane: a plane of `w` x `h` samples reads a mask of at least
// `w << x` x `h << y` weights, and a sample takes the rounded average of the weights it
// covers. The caller passes the subsampling of the plane for a mask built from luma (wedge or
// difference weight mask, a chroma plane) and {0, 0} for luma or a smooth inter-intra mask.
struct MaskSubsampling {
    int x = 0; // 0 or 1
    int y = 0; // 0 or 1, and 1 only with x == 1 (there is no 4:4:0 stream)
};

// How a compound blend rounds: the plane's subsampling, the bit depth, and the spec's
// InterPostRound of the compound block (`compound_post_round`).
struct CompoundBlend {
    MaskSubsampling subsampling;
    BitDepth depth = BitDepth::Ten;
    int post_round = compound_post_round;
};

// The number of mask weights that cover `size` samples of a plane subsampled by `shift`.
[[nodiscard]] constexpr int mask_extent(int size, int shift) {
    return shift == 0 ? size : size * 2;
}

// True when `blend_compound` accepts these arguments: the two predictions have the size of
// `dst`, the mask covers it at the given subsampling, and the post-round is one the compound
// intermediate precision can have. O(1).
[[nodiscard]] constexpr bool blend_compound_args_valid(
    PlaneView dst,
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    ConstMaskView mask,
    CompoundBlend params
) {
    MaskSubsampling const subsampling = params.subsampling;
    bool const subsampling_ok =
        (subsampling.x == 0 || subsampling.x == 1)
        && (subsampling.y == 0 || (subsampling.y == 1 && subsampling.x == 1));
    return subsampling_ok && dst.width >= 1 && dst.height >= 1 && pred0.width == dst.width
           && pred0.height == dst.height && pred1.width == dst.width && pred1.height == dst.height
           && mask.width >= mask_extent(dst.width, subsampling.x)
           && mask.height >= mask_extent(dst.height, subsampling.y) && params.post_round >= 0
           && params.post_round <= max_post_round;
}

// Blends two compound predictions into `dst` (7.13.3.30 with `inter_intra` equal to 0):
//   dst = Clip1(Round2(m * pred0 + (64 - m) * pred1, 6 + post_round))
// The predictions must have magnitude below 2^20 (see `CompoundPred`).
void blend_compound(
    PlaneView dst,
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    ConstMaskView mask,
    CompoundBlend params
) NY_PRE(blend_compound_args_valid(dst, pred0, pred1, mask, params));

// True when `blend_inter_intra` accepts these arguments: the intra prediction has the size of
// `dst`, and the mask covers it at the given subsampling. O(1).
[[nodiscard]] constexpr bool blend_inter_intra_args_valid(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    MaskSubsampling subsampling
) {
    bool const subsampling_ok =
        (subsampling.x == 0 || subsampling.x == 1)
        && (subsampling.y == 0 || (subsampling.y == 1 && subsampling.x == 1));
    return subsampling_ok && dst.width >= 1 && dst.height >= 1 && intra.width == dst.width
           && intra.height == dst.height && mask.width >= mask_extent(dst.width, subsampling.x)
           && mask.height >= mask_extent(dst.height, subsampling.y);
}

// Blends an intra prediction into the inter prediction held in `dst` (7.13.3.30 with
// `inter_intra` equal to 1):
//   dst = Round2(m * intra + (64 - m) * dst, 6)
// The result needs no clipping, it lies between the two predictions. Use {0, 0} for a smooth
// inter-intra mask and the plane's subsampling for a wedge mask.
void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    MaskSubsampling subsampling
) NY_PRE(blend_inter_intra_args_valid(dst, intra, mask, subsampling));

} // namespace nyav2
