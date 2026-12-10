// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/restoration.c, av2/common/restoration.h,
// av2/common/convolve.c, av2/common/convolve.h, av2/common/pc_wiener_filters.h
#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// The block kernels of loop restoration: the non-separable Wiener filter and the pixel
// classified Wiener filter (AV2 spec 7.20.3 and 7.20.4). They filter one block that already
// sits inside a padded plane. Stripe and unit handling, the sample fetch at stripe edges
// (7.20.2), lossless blocks and the luma fetch for chroma belong to the caller.

using ConstByteView = BasicPlaneView<uint8_t const>;
using ByteView = BasicPlaneView<uint8_t>;

// ---------------------------------------------------------------------------------------
// Non-separable Wiener filter (spec 7.20.3, AVM av2_convolve_nonsep_*).

// One tap of a filter: the sample at offset (row, col) from the pixel is multiplied by the
// coefficient at index `pos` of the filter. Taps that share `pos` are the +/- pair of a
// symmetric filter.
struct NonsepTap {
    int row = 0;
    int col = 0;
    int pos = 0;

    constexpr NonsepTap() = default;

    constexpr NonsepTap(int row_in, int col_in, int pos_in)
        : row(row_in)
        , col(col_in)
        , pos(pos_in) {}

    friend constexpr bool operator==(NonsepTap const&, NonsepTap const&) = default;
};

// What AVM's `NonsepFilterConfig` carries that the kernels read. AVM also stores how many
// taps are asymmetric and a `strict_bounds` flag, and picks a faster kernel from them. Those
// kernels produce the sums of the general loop for every filter AVM builds, and no
// configuration sets `strict_bounds`, so we run the general loop only.
//
// A tap list may end with the tap at (0, 0). With `subtract_center` that tap is a constant
// offset, and every other tap multiplies the difference from the pixel. Without it the tap
// multiplies the pixel like any other.
struct NonsepFilterConfig {
    int prec_bits = 0;
    std::span<NonsepTap const> taps;
    // Taps on the second plane (the luma samples of a chroma filter). Empty for a
    // single-plane filter.
    std::span<NonsepTap const> taps2;
    bool subtract_center = false;
};

// Largest offset from the pixel that `config` reads, in rows and in columns.
struct NonsepReach {
    int rows = 0;
    int cols = 0;
};

[[nodiscard]] NonsepReach nonsep_reach(std::span<NonsepTap const> taps);

[[nodiscard]] constexpr bool nonsep_block_valid(PlaneView dst, ConstPlaneView src) {
    return dst.width == src.width && dst.height == src.height && src.width >= 1 && src.width <= 8
           && src.height >= 1 && src.height <= 8;
}

[[nodiscard]] constexpr bool convolve_nonsep_args_valid(
    PlaneView dst,
    ConstPlaneView src,
    NonsepFilterConfig const& config
) {
    return config.taps2.empty() && nonsep_block_valid(dst, src);
}

[[nodiscard]] constexpr bool convolve_nonsep_dual_args_valid(
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2
) {
    return nonsep_block_valid(dst, src) && src2.width == src.width && src2.height == src.height;
}

// Filters `src` into `dst` (same width and height, 1..8 samples each way). `src` points at
// the block's top left sample inside a plane whose samples within `nonsep_reach` of the block
// are readable. `filter` holds the coefficients, indexed by `pos`; the sums are in 32 bits and
// the coefficients are 16 bits wide.
// (av2_convolve_nonsep_blk4x4_highbd and av2_convolve_nonsep_blk8x8_highbd)
void convolve_nonsep(
    PlaneView dst,
    ConstPlaneView src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_args_valid(dst, src, config));

// The same with a second plane, for the cross-component filter of chroma: `taps2` index
// `src2`, which has the geometry of `src`. (av2_convolve_nonsep_dual_highbd)
void convolve_nonsep_dual(
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_dual_args_valid(dst, src, src2));

// Luma samples at chroma resolution for the cross-component taps (the filters of spec
// get_luma_sample, without the clamping at the frame edge). `dst` is the chroma block and `src`
// the luma block it covers. With 4:2:0, `ds_type` 1 averages the two samples of a column, 2 takes
// the top left sample, and 0 and 3 average four. Without both subsamplings it takes the top
// left sample for every `ds_type`. (calc_wienerns_ds_luma_420_c and make_wienerns_ds_luma)
void wienerns_downsample_luma(PlaneView dst, ConstPlaneView src, int ds_type, int ss_x, int ss_y) NY_PRE(
    ss_x >= 0 && ss_x <= 1 && ss_y >= 0 && ss_y <= 1
) NY_PRE(ds_type >= 0 && ds_type <= 3) NY_PRE(src.width >= (dst.width << ss_x) && src.height >= (dst.height << ss_y));

// Tap geometry. The luma and chroma tables each list every tap of the filter (spec
// Wiener_Ns_Config_Y and Wiener_Ns_Config_Uv) and then the (0, 0) tap that the filter without
// `subtract_center` needs.
inline constexpr int wienerns_prec_bits = 7;
inline constexpr int wienerns_taps_y_count = 32;
inline constexpr int wienerns_taps_uv_count = 12;
inline constexpr int wienerns_coeffs_luma = 16;
inline constexpr int wienerns_coeffs_chroma = 18;
inline constexpr int wienerns_subsets = 4;

// AVM wienerns_simd_large_config_y [33]: the luma filter and its center tap (pos 16).
extern std::array<NonsepTap, 33> const wienerns_taps_y;
// AVM wienerns_simd_config_y [25]: the 24 taps and center (pos 12) of the pixel classified
// filter (spec Pc_Wiener_Config).
extern std::array<NonsepTap, 25> const wienerns_taps_pc;
// AVM wienerns_simd_config_uv_from_uv [13]: the chroma taps on chroma, center at pos 18.
extern std::array<NonsepTap, 13> const wienerns_taps_uv_from_uv;
// AVM wienerns_simd_config_uv_from_uvonly [13]: the same taps, center at pos 6.
extern std::array<NonsepTap, 13> const wienerns_taps_uv_from_uvonly;
// AVM wienerns_simd_config_uv_from_y [13]: the chroma taps on luma (pos 6 to 17), center
// at pos 19.
extern std::array<NonsepTap, 13> const wienerns_taps_uv_from_y;

// AVM wienerns_filter_y and wienerns_filter_uv: the filters as they are signalled, with
// `subtract_center`. The chroma filter reads luma through `taps2`.
[[nodiscard]] NonsepFilterConfig wienerns_filter_config(bool is_uv);
// The same filters without `subtract_center`, which add the center tap after the taps
// (AVM adjust_filter_to_non_subtract_center). Their coefficient at the center is the negated
// sum of the others.
[[nodiscard]] NonsepFilterConfig wienerns_filter_config_with_center(bool is_uv);
// The filter of the pixel classified Wiener process (spec 7.20.4).
[[nodiscard]] NonsepFilterConfig pc_wiener_filter_config();

// Range of one signalled coefficient (AVM coefficient configuration, spec
// Wiener_Ns_Taps_K and Wiener_Ns_Taps_Min): it takes the values min to min + 2^bits - 1.
struct WienerNsCoeffRange {
    int bits = 0;
    int min = 0;
    // AVM's third column. It is 0 in every row.
    int par = 0;

    friend constexpr bool operator==(WienerNsCoeffRange const&, WienerNsCoeffRange const&) =
        default;
};

// Ranges of the 16 luma coefficients (AVM wienerns_coeff_large_y) and 18 chroma coefficients
// (wienerns_coeff_uv).
[[nodiscard]] std::span<WienerNsCoeffRange const> wienerns_coeff_ranges(bool is_uv);
// Which coefficients each of the four subsets signals (AVM wienerns_subsetcfg_large_y and
// wienerns_subsetcfg_uv, spec Wiener_Ns_Taps_Present). Luma rows have 16 entries and chroma
// rows 18; AVM has 4 luma subsets and 3 chroma ones, and the spec adds an empty fourth chroma
// row.
[[nodiscard]] std::span<uint8_t const, wienerns_coeffs_chroma> wienerns_subset(
    bool is_uv,
    int subset
) NY_PRE(subset >= 0 && subset < wienerns_subsets);

// ---------------------------------------------------------------------------------------
// Pixel classified Wiener filter (spec 7.20.4).

inline constexpr int pc_wiener_block_size = 4;
inline constexpr int pc_wiener_num_features = 4;
inline constexpr int pc_wiener_coeffs = 13;
inline constexpr int pc_wiener_taps = 25;
inline constexpr int pc_wiener_prec_bits = 7;
inline constexpr int pc_wiener_prec_feature = 14;
inline constexpr int pc_wiener_lead = 1;
inline constexpr int pc_wiener_lag = 4;
inline constexpr int pc_wiener_num_filters = 64;
inline constexpr int pc_wiener_lut_classes = 256;
inline constexpr int pc_wiener_lut_size = 4096;
// Entries of the generated tables: 64 filters of 13 coefficients, and 256 classes, in each of the
// 4 sets (and for each of the 8 class counts of the sub-classifier).
inline constexpr size_t pc_wiener_filters_per_set = 832;
inline constexpr size_t pc_wiener_filters_size = 3328;
inline constexpr size_t pc_wiener_sub_classify_size = 1024;
inline constexpr size_t pc_wiener_sub_classify2_size = 8192;
inline constexpr int pc_wiener_filter_sets = 4;
// Widest region the classifier handles: AVM's `RESTORATION_PROC_UNIT_SIZE`, and the 64x64 area
// that spec BlockStartX and BlockEndX delimit.
inline constexpr int pc_wiener_max_width = 64;
// Samples the classifier reads beyond a region, on every side: the 6x6 window of a block starts
// one sample before it and ends four after it, and each feature reads its neighbours.
inline constexpr int pc_wiener_border = 2;

// Spec Pc_Wiener_Normalizer: the four feature weights and the one for the transform-skip count.
inline constexpr std::array<int32_t, 5> pc_wiener_normalizer{0, 3739, 3273, 3074, 7};
// Spec Mode_Weights and Mode_Offsets.
inline constexpr auto pc_wiener_mode_weights = std::to_array<std::array<int32_t, 3>>({
    {-527, 15325, 321},
    {26436, -17705, 17905},
    {366, -147, -194},
    {202, -267, -179},
});
inline constexpr std::array<int32_t, 4> pc_wiener_mode_offsets{-547, -21565, -573, -680};

// Tables from av2/common/pc_wiener_filters.h, generated by tools/gen_pc_wiener_tables.py.
// [4][64][13]: the filters of each set (spec Pc_Wiener_Filters).
extern std::array<int16_t, pc_wiener_filters_size> const pc_wiener_filters;
// [4][256]: class to filter number (spec Pc_Wiener_Sub_Classify).
extern std::array<uint8_t, pc_wiener_sub_classify_size> const pc_wiener_sub_classify;
// [4][8][256]: class to sub-class, for 1, 2, 3, 4, 6, 8, 12 and 16 classes (spec
// Pc_Wiener_Sub_Classify2).
extern std::array<uint8_t, pc_wiener_sub_classify2_size> const pc_wiener_sub_classify2;
// [4096]: feature thresholds to class (spec Pc_Wiener_Lut_To_Class).
extern std::array<uint8_t, 4096> const pc_wiener_lut_to_class;

// Filter set for a quantizer index (spec get_filter_set_index; AVM adds the unit's qindex
// offset first).
[[nodiscard]] constexpr int pc_wiener_filter_set_index(int qindex) NY_PRE(qindex >= 0) {
    if (qindex < 130) {
        return 0;
    }
    if (qindex < 190) {
        return 1;
    }
    return qindex < 220 ? 2 : 3;
}

// The 64 filters of a set, 13 coefficients each.
[[nodiscard]] std::span<int16_t const, pc_wiener_filters_per_set> pc_wiener_filter_set(
    int set_index
) NY_PRE(set_index >= 0 && set_index < pc_wiener_filter_sets);
// Class to filter number in a set (AVM get_filter_selector).
[[nodiscard]] std::span<uint8_t const, pc_wiener_lut_classes> pc_wiener_filter_selector(
    int set_index
) NY_PRE(set_index >= 0 && set_index < pc_wiener_filter_sets);
// Class to sub-class when a unit signals `num_classes` filters: one of 1, 2, 3, 4, 6, 8, 12
// or 16 (AVM get_pc_wiener_sub_classifier).
[[nodiscard]] std::span<uint8_t const, pc_wiener_lut_classes> pc_wiener_sub_classifier(
    int num_classes,
    int set_index
) NY_PRE(set_index >= 0 && set_index < pc_wiener_filter_sets);

// The 3-bit code of a class count and back (spec Encode_Num_Filter_Classes and
// Decode_Num_Filter_Classes; AVM encode_num_filter_classes and decode_num_filter_classes).
[[nodiscard]] int encode_num_filter_classes(int num_classes) NY_PRE(
    num_classes == 1 || num_classes == 2 || num_classes == 3 || num_classes == 4 || num_classes == 6
    || num_classes == 8 || num_classes == 12 || num_classes == 16
);
[[nodiscard]] int decode_num_filter_classes(int code) NY_PRE(code >= 0 && code <= 7);

// The part of the class decision that depends on the quantizer, per transform-skip count and
// feature (spec get_qval_given_tskip; AVM qval_given_tskip_lut).
struct PcWienerQvalLut {
    std::array<std::array<int32_t, pc_wiener_num_features>, 256> value{};
};

// `qstep` is the AC quantizer step of the frame (spec get_q(qindex, 0), AVM av2_ac_quant_QTX).
[[nodiscard]] PcWienerQvalLut make_pc_wiener_qval_lut(int qstep, BitDepth depth) NY_PRE(qstep > 0);

[[nodiscard]] constexpr bool pc_wiener_classify_args_valid(
    ByteView classes,
    ConstPlaneView src,
    ConstByteView tskip
) {
    return src.width >= 4 && src.width <= pc_wiener_max_width && src.width % 4 == 0
           && src.height >= 4 && src.height % 4 == 0 && classes.width == src.width / 4
           && classes.height == src.height / 4 && tskip.width == classes.width
           && tskip.height == classes.height;
}

[[nodiscard]] constexpr bool pc_wiener_filter_args_valid(
    PlaneView dst,
    ConstPlaneView src,
    ConstByteView classes,
    int set_index
) {
    return set_index >= 0 && set_index < pc_wiener_filter_sets && dst.width == src.width
           && dst.height == src.height && src.width % 4 == 0 && src.height % 4 == 0
           && classes.width == src.width / 4 && classes.height == src.height / 4;
}

// Classifies every 4x4 block of a region and stores the class in `classes`, one byte per block
// (spec 7.20.4 with skipFilter equal to 1; AVM apply_pc_wiener_highbd with classify_only).
//
// `src` is the region, at most 64 samples wide, with a width and height that are multiples of
// 4. The samples within the `pc_wiener_border` of it must be readable: the caller has already
// applied spec get_source_sample, so the rows beyond the stripe are the saved ones. `tskip`
// holds the transform-skip flag of every 4x4 block of the region; reads of it clamp to the
// region, as the spec clamps to the stripe and the 64x64 area.
void pc_wiener_classify(
    ByteView classes,
    ConstPlaneView src,
    ConstByteView tskip,
    PcWienerQvalLut const& lut,
    BitDepth depth
) NY_PRE(pc_wiener_classify_args_valid(classes, src, tskip));

// Filters a region with the filter its classes select (spec 7.20.4 with skipFilter equal to
// 0). `src` and `dst` have the geometry of `classify`'s region and `classes` is its output.
// `set_index` is `pc_wiener_filter_set_index` of the frame's quantizer index.
void pc_wiener_filter(
    PlaneView dst,
    ConstPlaneView src,
    ConstByteView classes,
    int set_index,
    BitDepth depth
) NY_PRE(pc_wiener_filter_args_valid(dst, src, classes, set_index));

// The AVX2 variants (restoration_kernels_avx2.cpp): the same contracts and output.
namespace avx2 {

void convolve_nonsep(
    PlaneView dst,
    ConstPlaneView src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_args_valid(dst, src, config));

void convolve_nonsep_dual(
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_dual_args_valid(dst, src, src2));

void pc_wiener_classify(
    ByteView classes,
    ConstPlaneView src,
    ConstByteView tskip,
    PcWienerQvalLut const& lut,
    BitDepth depth
) NY_PRE(pc_wiener_classify_args_valid(classes, src, tskip));

void pc_wiener_filter(
    PlaneView dst,
    ConstPlaneView src,
    ConstByteView classes,
    int set_index,
    BitDepth depth
) NY_PRE(pc_wiener_filter_args_valid(dst, src, classes, set_index));

} // namespace avx2

// The AVX-512 variants (restoration_kernels_avx512.cpp): the same contracts and output. There
// are none of `pc_wiener_classify` and `pc_wiener_filter`.
namespace avx512 {

void convolve_nonsep(
    PlaneView dst,
    ConstPlaneView src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_args_valid(dst, src, config));

void convolve_nonsep_dual(
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) NY_PRE(convolve_nonsep_dual_args_valid(dst, src, src2));

} // namespace avx512

// The kernels `loop_restore_sb_rows` runs: the scalar ones by default, the encoder's dispatch
// table's when it passes them (`restoration_kernels` in Kernel/kernel_table.hpp; Filter cannot
// include Kernel).
struct RestorationKernels {
    void (*convolve)(
        PlaneView,
        ConstPlaneView,
        NonsepFilterConfig const&,
        std::span<int16_t const>,
        BitDepth
    ) = nyav2::convolve_nonsep;
    void (*convolve_dual)(
        PlaneView,
        ConstPlaneView,
        ConstPlaneView,
        NonsepFilterConfig const&,
        std::span<int16_t const>,
        BitDepth
    ) = nyav2::convolve_nonsep_dual;
    void (*classify)(ByteView, ConstPlaneView, ConstByteView, PcWienerQvalLut const&, BitDepth) =
        nyav2::pc_wiener_classify;
    void (*pc_filter)(PlaneView, ConstPlaneView, ConstByteView, int, BitDepth) =
        nyav2::pc_wiener_filter;
};

} // namespace nyav2
