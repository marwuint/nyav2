#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/masks.hpp"

namespace nyav2 {

// The mask blend process of AV2 spec 7.13.3.30: two predictions combined with a mask.
//
// A mask has one weight per luma sample of the block, except the smooth inter-intra mask,
// which has one per sample of the plane it is built for. The mask's subsampling says how many
// mask weights cover one sample of the plane: a plane of `w` x `h` samples reads a mask of at
// least `w << x` x `h << y` weights, and a sample takes the rounded average of the weights it
// covers. The caller passes the subsampling of the plane for a mask built from luma (wedge or
// difference weight mask, a chroma plane) and {0, 0} for luma or a smooth inter-intra mask.
// A mask subsampled vertically only does not occur (there is no 4:4:0 stream).
[[nodiscard]] constexpr bool mask_subsampling_valid(PlaneSubsampling sub) {
    return plane_subsampling_valid(sub) && (sub.y == 0 || sub.x == 1);
}

// The number of mask weights that cover `size` samples of a plane subsampled by `shift`.
[[nodiscard]] constexpr int mask_extent(int size, int shift) {
    return shift == 0 ? size : size * 2;
}

// True when `blend_compound` accepts these arguments: the two predictions have the size of
// `dst`, and the mask covers it at the given subsampling. O(1).
[[nodiscard]] constexpr bool blend_compound_args_valid(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling
) {
    return mask_subsampling_valid(mask_subsampling) && dst.width >= 1 && dst.height >= 1
           && pred0.width == dst.width && pred0.height == dst.height && pred1.width == dst.width
           && pred1.height == dst.height && mask.width >= mask_extent(dst.width, mask_subsampling.x)
           && mask.height >= mask_extent(dst.height, mask_subsampling.y);
}

// Blends two compound predictions in `compound_pred_range(depth)` into `dst` (7.13.3.30 with
// `inter_intra` equal to 0), with the compound InterPostRound of `depth`:
//   dst = Clip1(Round2(m * pred0 + (64 - m) * pred1, 6 + InterPostRound))
void blend_compound(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) NY_PRE(blend_compound_args_valid(dst, pred0, pred1, mask, mask_subsampling));

// True when `blend_inter_intra` accepts these arguments: the intra prediction has the size of
// `dst`, and the mask covers it at the given subsampling. O(1).
[[nodiscard]] constexpr bool blend_inter_intra_args_valid(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) {
    return mask_subsampling_valid(subsampling) && dst.width >= 1 && dst.height >= 1
           && intra.width == dst.width && intra.height == dst.height
           && mask.width >= mask_extent(dst.width, subsampling.x)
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
    PlaneSubsampling subsampling
) NY_PRE(blend_inter_intra_args_valid(dst, intra, mask, subsampling));

// The AVX2 variants (blend_avx2.cpp): the same contracts and output at every bit depth. Samples
// lie in [0, max_sample(depth)], at most 12 bits.
namespace avx2 {

void blend_compound(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) NY_PRE(blend_compound_args_valid(dst, pred0, pred1, mask, mask_subsampling));

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) NY_PRE(blend_inter_intra_args_valid(dst, intra, mask, subsampling));

} // namespace avx2

// The AVX-512 variants (blend_avx512.cpp): the same contracts and output; blocks narrower than
// 16 samples run the AVX2 ones.
namespace avx512 {

void blend_compound(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) NY_PRE(blend_compound_args_valid(dst, pred0, pred1, mask, mask_subsampling));

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) NY_PRE(blend_inter_intra_args_valid(dst, intra, mask, subsampling));

} // namespace avx512

} // namespace nyav2
