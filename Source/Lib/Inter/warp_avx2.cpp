// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2017, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from avm: av2/common/x86/highbd_warp_affine_avx2.c (av2_highbd_warp_affine_avx2 and
// its helpers prepare_8tap_filter_coeffs_alpha0_gamma0_avx2, prepare_8tap_filter_coeffs_avx2,
// prepare_8tap_horiz_src_avx2, filter_src_pixels_horiz_avx2, prepare_8tap_vert_src_avx2,
// filter_src_pixels_vertical_avx2)
// Derived from avm: av2/common/x86/highbd_warp_plane_sse4.c (av2_ext_highbd_warp_affine_sse4_1
// and its helpers ext_highbd_filter_coeff, ext_highbd_filter_src_pixels)
// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_warp_affine_avx2.c
// (svt_av1_highbd_warp_affine_avx2: the same routine, the one AVM's file descends from)
//
// AVX2 variants of the two warp filters (AV2 spec 7.13.3.19 and 7.13.3.20); the scalar kernels
// in warp.cpp are their specification. What the port changes:
// - The spec's values carry no offset, so the unsigned offsets upstream adds to keep its
//   16-bit intermediate positive (`offset_bits_horiz`, `res_add_const`, the `res_sub_const`
//   undone at the end) are gone; the intermediate is signed 16 bits and the packs are signed
//   (`packs_epi32`). It lies in [-6015, 22395] for the block warp and [-3455, 19835] for the
//   extended one at every bit depth, so 16 bits hold it. The result is the 32-bit `InterPred`
//   of the spec: the single and the compound rounding differ only in the shifts and neither
//   clips, so upstream's compound / average / single stores are one store of the rounded sum.
// - Upstream reads past the block's reference rows (16 samples at ix4 - 7, shuffled with
//   `warp_pad_left` and `warp_pad_right` where the window crosses the plane). A unit whose
//   window lies inside the plane takes the same loads; any other unit copies the clamped
//   window into a small stack array, which the same code then reads. The two shuffle tables
//   are not needed. The window is the 17 samples the two shifted loads touch, so the inside
//   test is stricter than upstream's by two columns.
// - The four horizontal and four vertical branches on alpha, beta, gamma and delta of upstream
//   (each a copy of the loop) are one loop that prepares the coefficients once or per row
//   according to beta and delta. The coefficients of equal filters (`alpha == 0`,
//   `gamma == 0`) use the one-filter preparation as upstream's do, with
//   `_mm256_shuffle_epi32` in place of its four byte-shuffle masks.
// - A unit narrower than 8 stores its four columns only (the block's width is a multiple of 4).
// - The extended warp has an AVX2 file in neither SVT-AV1 nor AVM: AVM's SSE4.1 routine, whose
//   intrinsics are VEX encoded here. It reads 16 bytes of an extended filter, which has 6
//   taps (12 bytes) here, so the filter is loaded in two parts. A scaled block runs the scalar
//   kernel, as AVM's does (it has no SIMD version of the scaled filter).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/warp.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX2 file.
// Register arrays are C arrays as upstream's: std::array drops __m256i's alignment attribute.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int64_t fraction_mask = (int64_t{1} << warpedmodel_prec_bits) - 1;

[[nodiscard]] constexpr size_t at(int index) {
    return static_cast<size_t>(index);
}

// The model's projection of luma position (src_x, src_y), then back to the plane's units.
struct Projection {
    int64_t x4 = 0;
    int64_t y4 = 0;
};

[[nodiscard]] Projection project(
    WarpModel const& model,
    int64_t src_x,
    int64_t src_y,
    PlaneSubsampling sub
) {
    auto const& p = model.params;
    int64_t const dst_x = (int64_t{p[2]} * src_x) + (int64_t{p[3]} * src_y) + p[0];
    int64_t const dst_y = (int64_t{p[4]} * src_x) + (int64_t{p[5]} * src_y) + p[1];
    return Projection{.x4 = dst_x >> sub.x, .y4 = dst_y >> sub.y};
}

// Pairs of 16-bit values of two rows, column by column: [a0 b0 a1 b1 a2 b2 a3 b3] per lane.
alignas(32) constexpr std::array<uint8_t, 32> shuffle_input_mask{
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
};

// --- Block warp ----------------------------------------------------------------------------

// The filter of every column is the one at `s >> warpeddiff_prec_bits`:
// c0 c1 c0 c1 ... | c2 c3 c2 c3 ... | c4 c5 ... | c6 c7 ..., each in both lanes.
void prepare_8tap_filter_coeffs_alpha0_gamma0_avx2(int32_t s, __m256i* const coeffs /* [4] */) {
    // c0 c1 c2 c3 c4 c5 c6 c7 | c0 c1 c2 c3 c4 c5 c6 c7
    __m256i const v_coeff = _mm256_broadcastsi128_si256(
        xx_loadu_128(warped_filters[at(s >> warpeddiff_prec_bits)].data())
    );
    coeffs[0] = _mm256_shuffle_epi32(v_coeff, 0x00);
    coeffs[1] = _mm256_shuffle_epi32(v_coeff, 0x55);
    coeffs[2] = _mm256_shuffle_epi32(v_coeff, 0xaa);
    coeffs[3] = _mm256_shuffle_epi32(v_coeff, 0xff);
}

// The filter of column j is the one at `(s + j * offset) >> warpeddiff_prec_bits`. The columns
// come in the order 0 2 4 6 | 1 3 5 7.
void prepare_8tap_filter_coeffs_avx2(int32_t s, int offset, __m256i* const coeffs /* [4] */) {
    auto const filter = [&](int j) {
        return xx_loadu_128(warped_filters[at((s + (j * offset)) >> warpeddiff_prec_bits)].data());
    };
    // c00 c01 c02 c03 c04 c05 c06 c07 | c10 c11 c12 c13 c14 c15 c16 c17
    __m256i const v_coeff01 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(filter(0)), filter(1), 1);
    // c20 c21 c22 c23 c24 c25 c26 c27 | c30 c31 c32 c33 c34 c35 c36 c37
    __m256i const v_coeff23 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(filter(2)), filter(3), 1);
    // c40 c41 c42 c43 c44 c45 c46 c47 | c50 c51 c52 c53 c54 c55 c56 c57
    __m256i const v_coeff45 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(filter(4)), filter(5), 1);
    // c60 c61 c62 c63 c64 c65 c66 c67 | c70 c71 c72 c73 c74 c75 c76 c77
    __m256i const v_coeff67 =
        _mm256_inserti128_si256(_mm256_castsi128_si256(filter(6)), filter(7), 1);

    __m256i const v_c0123 = _mm256_unpacklo_epi32(v_coeff01, v_coeff23);
    __m256i const v_c0123u = _mm256_unpackhi_epi32(v_coeff01, v_coeff23);
    __m256i const v_c4567 = _mm256_unpacklo_epi32(v_coeff45, v_coeff67);
    __m256i const v_c4567u = _mm256_unpackhi_epi32(v_coeff45, v_coeff67);

    // c00 c01 c20 c21 c40 c41 c60 c61 | c10 c11 c30 c31 c50 c51 c70 c71
    coeffs[0] = _mm256_unpacklo_epi64(v_c0123, v_c4567);
    // c02 c03 c22 c23 c42 c43 c62 c63 | c12 c13 c32 c33 c52 c53 c72 c73
    coeffs[1] = _mm256_unpackhi_epi64(v_c0123, v_c4567);
    // c04 c05 c24 c25 c44 c45 c64 c65 | c14 c15 c34 c35 c54 c55 c74 c75
    coeffs[2] = _mm256_unpacklo_epi64(v_c0123u, v_c4567u);
    // c06 c07 c26 c27 c46 c47 c66 c67 | c16 c17 c36 c37 c56 c57 c76 c77
    coeffs[3] = _mm256_unpackhi_epi64(v_c0123u, v_c4567u);
}

void prepare_coeffs(int32_t s, int offset, __m256i* const coeffs /* [4] */) {
    if (offset == 0) {
        prepare_8tap_filter_coeffs_alpha0_gamma0_avx2(s, coeffs);
    } else {
        prepare_8tap_filter_coeffs_avx2(s, offset, coeffs);
    }
}

// The 15 samples r0..r14 of a row from ix4 - 7, in the four registers the horizontal filter
// multiplies: r0 r1 | r1 r2 ..., read from the two loads at r0 and r1 (16 samples each).
void prepare_8tap_horiz_src_avx2(Sample const* ref, __m256i* const src /* [4] */) {
    __m256i const input0 = yy_loadu_256(ref);
    __m256i const input1 = yy_loadu_256(ref + 1);
    // r0 r1 r2 r3 r4 r5 r6 r7 | r1 r2 r3 r4 r5 r6 r7 r8
    __m256i const r_low = _mm256_permute2x128_si256(input0, input1, 0x20);
    // r8 r9 r10 r11 r12 r13 r14 r15 | r9 r10 r11 r12 r13 r14 r15 r16
    __m256i const r_high = _mm256_permute2x128_si256(input0, input1, 0x31);

    src[0] = r_low;
    // r2 r3 r4 r5 r6 r7 r8 r9 | r3 r4 r5 r6 r7 r8 r9 r10
    src[1] = _mm256_alignr_epi8(r_high, r_low, 4);
    // r4 r5 r6 r7 r8 r9 r10 r11 | r5 r6 r7 r8 r9 r10 r11 r12
    src[2] = _mm256_alignr_epi8(r_high, r_low, 8);
    // r6 r7 r8 r9 r10 r11 r12 r13 | r7 r8 r9 r10 r11 r12 r13 r14
    src[3] = _mm256_alignr_epi8(r_high, r_low, 12);
}

[[nodiscard]] __m256i filter_src_pixels_horiz_avx2(
    __m256i const* in,
    __m256i const* coeffs,
    __m256i round,
    int shift
) {
    __m256i const res_0 = _mm256_madd_epi16(in[0], coeffs[0]);
    __m256i const res_1 = _mm256_madd_epi16(in[1], coeffs[1]);
    __m256i const res_2 = _mm256_madd_epi16(in[2], coeffs[2]);
    __m256i const res_3 = _mm256_madd_epi16(in[3], coeffs[3]);

    __m256i const res_4 =
        _mm256_add_epi32(res_0, _mm256_add_epi32(_mm256_add_epi32(res_2, res_3), res_1));
    return _mm256_srai_epi32(_mm256_add_epi32(res_4, round), shift);
}

// Rows k, k + 1 of the intermediate array as pairs of 16-bit values.
[[nodiscard]] __m256i pack_row_pair(__m256i row0, __m256i row1) {
    return _mm256_shuffle_epi8(
        _mm256_packs_epi32(row0, row1),
        yy_loadu_256(shuffle_input_mask.data())
    );
}

void filter_src_pixels_vertical_avx2(
    __m256i const* tmp,
    __m256i* src,
    __m256i const* coeffs,
    __m256i* v_sum_r0,
    __m256i* v_sum_r1,
    int k
) {
    src[3] = pack_row_pair(tmp[k + 10], tmp[k + 11]);
    src[7] = pack_row_pair(tmp[k + 11], tmp[k + 12]);

    __m256i sum_r0 = _mm256_madd_epi16(src[0], coeffs[0]);
    sum_r0 = _mm256_add_epi32(sum_r0, _mm256_madd_epi16(src[1], coeffs[1]));
    sum_r0 = _mm256_add_epi32(sum_r0, _mm256_madd_epi16(src[2], coeffs[2]));
    sum_r0 = _mm256_add_epi32(sum_r0, _mm256_madd_epi16(src[3], coeffs[3]));
    *v_sum_r0 = sum_r0;

    __m256i sum_r1 = _mm256_madd_epi16(src[4], coeffs[4]);
    sum_r1 = _mm256_add_epi32(sum_r1, _mm256_madd_epi16(src[5], coeffs[5]));
    sum_r1 = _mm256_add_epi32(sum_r1, _mm256_madd_epi16(src[6], coeffs[6]));
    sum_r1 = _mm256_add_epi32(sum_r1, _mm256_madd_epi16(src[7], coeffs[7]));
    *v_sum_r1 = sum_r1;

    src[0] = src[1];
    src[1] = src[2];
    src[2] = src[3];

    src[4] = src[5];
    src[5] = src[6];
    src[6] = src[7];
}

// The 8 sums of a row, in the order 0 2 4 6 | 1 3 5 7, rounded and in column order.
[[nodiscard]] __m256i round_vertical_row(__m256i sum, __m256i round, int shift) {
    __m256i const rounded = _mm256_srai_epi32(_mm256_add_epi32(sum, round), shift);
    return _mm256_shuffle_epi32(_mm256_permute4x64_epi64(rounded, 0xD8), 0xD8);
}

void store_row(InterPred* dst, __m256i row, int width) {
    if (width >= 8) {
        yy_storeu_256(dst, row);
    } else {
        xx_storeu_128(dst, _mm256_castsi256_si128(row));
    }
}

// The window of samples the horizontal filter of a unit reads: 17 samples from `first`, the
// columns outside [0, last_x] taking the edge value.
constexpr int affine_window = 17;

void clamp_window(Sample const* row, int first, int last_x, Sample* window, int count) {
    for (int t = 0; t < count; ++t) {
        window[t] = row[std::clamp(first + t, 0, last_x)];
    }
}

// The 8x8 (or 8x4, 4x8, 4x4 at the block's edge) unit `unit` of a block warp, centred at `pos`.
void affine_unit(
    ConstPlaneView ref,
    Projection pos,
    ShearParams shear,
    InterPredView unit,
    InterRounding rounding
) {
    int const right_limit = ref.width - 1;
    int const bottom_limit = ref.height - 1;
    int const alpha = shear.alpha;
    int const beta = shear.beta;
    int const gamma = shear.gamma;
    int const delta = shear.delta;
    int const reduce_bits_horiz = rounding.round0;
    int const reduce_bits_vert = rounding.round1;
    __m256i const round_horiz = _mm256_set1_epi32((1 << reduce_bits_horiz) >> 1);
    __m256i const round_vert = _mm256_set1_epi32((1 << reduce_bits_vert) >> 1);
    // The row of a window that lies in a single edge column: its filter sums to 128.
    int const edge_shift = filter_bits - reduce_bits_horiz;

    auto const ix4 = static_cast<int>(pos.x4 >> warpedmodel_prec_bits);
    auto sx4 = static_cast<int32_t>(pos.x4 & fraction_mask);
    auto const iy4 = static_cast<int>(pos.y4 >> warpedmodel_prec_bits);
    auto sy4 = static_cast<int32_t>(pos.y4 & fraction_mask);

    sx4 += (alpha * (-4)) + (beta * (-4)) + (1 << (warpeddiff_prec_bits - 1))
           + ((warpedpixel_prec_shifts * 3) << warpeddiff_prec_bits);
    sy4 += (gamma * (-4)) + (delta * (-4)) + (1 << (warpeddiff_prec_bits - 1))
           + ((warpedpixel_prec_shifts * 3) << warpeddiff_prec_bits);

    sx4 &= ~((1 << warp_param_reduce_bits) - 1);
    sy4 &= ~((1 << warp_param_reduce_bits) - 1);

    __m256i tmp[15];
    __m256i coeffs[8];
    __m256i src[8];

    // Horizontal filter, rows -7 to the last row the unit's vertical filter reads.
    bool const inside = ix4 - 7 >= 0 && ix4 - 7 + affine_window <= ref.width;
    bool coeffs_ready = false;
    for (int k = -7; k < unit.height; ++k) {
        Sample const* const row = ref.data + (std::clamp(iy4 + k, 0, bottom_limit) * ref.stride);
        if (ix4 <= -7) {
            tmp[k + 7] = _mm256_set1_epi32(row[0] << edge_shift);
            continue;
        }
        if (ix4 >= right_limit + 7) {
            tmp[k + 7] = _mm256_set1_epi32(row[right_limit] << edge_shift);
            continue;
        }
        if (beta != 0 || !coeffs_ready) {
            prepare_coeffs(sx4 + (beta * (k + 4)), alpha, coeffs);
            coeffs_ready = true;
        }
        if (inside) {
            prepare_8tap_horiz_src_avx2(row + ix4 - 7, src);
        } else {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
            [[gnu::uninitialized]] std::array<Sample, 32> window;
            clamp_window(row, ix4 - 7, right_limit, window.data(), affine_window);
            prepare_8tap_horiz_src_avx2(window.data(), src);
        }
        tmp[k + 7] = filter_src_pixels_horiz_avx2(src, coeffs, round_horiz, reduce_bits_horiz);
    }

    // Vertical filter.
    bool const same_rows = delta == 0;
    if (same_rows) {
        prepare_coeffs(sy4, gamma, coeffs);
        coeffs[4] = coeffs[0];
        coeffs[5] = coeffs[1];
        coeffs[6] = coeffs[2];
        coeffs[7] = coeffs[3];
    }
    src[0] = pack_row_pair(tmp[0], tmp[1]);
    src[1] = pack_row_pair(tmp[2], tmp[3]);
    src[2] = pack_row_pair(tmp[4], tmp[5]);
    src[4] = pack_row_pair(tmp[1], tmp[2]);
    src[5] = pack_row_pair(tmp[3], tmp[4]);
    src[6] = pack_row_pair(tmp[5], tmp[6]);
    for (int k = -4; k < unit.height - 4; k += 2) {
        if (!same_rows) {
            prepare_coeffs(sy4 + (delta * (k + 4)), gamma, coeffs);
            prepare_coeffs(sy4 + (delta * (k + 5)), gamma, coeffs + 4);
        }
        __m256i v_sum_r0;
        __m256i v_sum_r1;
        filter_src_pixels_vertical_avx2(tmp, src, coeffs, &v_sum_r0, &v_sum_r1, k);
        store_row(
            unit.row(k + 4).data(),
            round_vertical_row(v_sum_r0, round_vert, reduce_bits_vert),
            unit.width
        );
        store_row(
            unit.row(k + 5).data(),
            round_vertical_row(v_sum_r1, round_vert, reduce_bits_vert),
            unit.width
        );
    }
}

// --- Extended warp -------------------------------------------------------------------------

// The 6 taps of an extended filter as 8 values, the last two zero, from the 12 bytes of a
// filter without reading past it.
[[nodiscard]] __m128i load_ext_filter(int phase) {
    int16_t const* const taps = ext_warped_filters[at(phase)].data();
    return _mm_unpacklo_epi64(xx_loadl_64(taps), xx_loadl_32(taps + 4));
}

// c0 c1 | c2 c3 | c4 c5, each repeated four times.
void ext_highbd_filter_coeff(int phase, __m128i* const coeff /* [3] */) {
    __m128i const filt = load_ext_filter(phase);
    coeff[0] = _mm_shuffle_epi32(filt, 0x00);
    coeff[1] = _mm_shuffle_epi32(filt, 0x55);
    coeff[2] = _mm_shuffle_epi32(filt, 0xaa);
}

alignas(16) constexpr std::array<uint8_t, 16> shuffle_pattern_0{
    0,
    1,
    2,
    3,
    2,
    3,
    4,
    5,
    4,
    5,
    6,
    7,
    6,
    7,
    8,
    9,
};
alignas(16) constexpr std::array<uint8_t, 16> shuffle_pattern_1{
    4,
    5,
    6,
    7,
    6,
    7,
    8,
    9,
    8,
    9,
    10,
    11,
    10,
    11,
    12,
    13,
};
alignas(16) constexpr std::array<uint8_t, 16> shuffle_pattern_2{
    6,
    7,
    8,
    9,
    8,
    9,
    10,
    11,
    10,
    11,
    12,
    13,
    12,
    13,
    14,
    15,
};
alignas(16) constexpr std::array<uint8_t, 16> shuffle_pattern{
    0,
    1,
    8,
    9,
    2,
    3,
    10,
    11,
    4,
    5,
    12,
    13,
    6,
    7,
    14,
    15,
};

// Four outputs of one row from the samples s0..s8 at `ref`, which are the nine a unit's six
// taps reach (ix4 - 4 .. ix4 + 4).
[[nodiscard]] __m128i ext_highbd_filter_src_pixels(
    Sample const* ref,
    __m128i const* coeff,
    __m128i round,
    int shift
) {
    __m128i const src_1 = xx_loadu_128(ref);
    __m128i const src2_1 = xx_loadu_128(ref + 1);

    // s00 s01 s01 s02 s02 s03 s03 s04
    __m128i const src_01 = _mm_shuffle_epi8(src_1, xx_loadu_128(shuffle_pattern_0.data()));
    __m128i const src_23 = _mm_shuffle_epi8(src_1, xx_loadu_128(shuffle_pattern_1.data()));
    __m128i const src_45 = _mm_shuffle_epi8(src2_1, xx_loadu_128(shuffle_pattern_2.data()));

    __m128i const res_0 = _mm_madd_epi16(src_01, coeff[0]);
    __m128i const res_2 = _mm_madd_epi16(src_23, coeff[1]);
    __m128i const res_4 = _mm_madd_epi16(src_45, coeff[2]);

    __m128i const res = _mm_add_epi32(_mm_add_epi32(res_0, res_4), res_2);
    return _mm_srai_epi32(_mm_add_epi32(res, round), shift);
}

constexpr int ext_window = 9;

// The unscaled branch of spec 7.13.3.20 for one 4x4 unit, `unit`.
void ext_unit(
    ConstPlaneView ref,
    Projection pos,
    WarpBox const& box,
    InterPredView unit,
    InterRounding rounding
) {
    int const reduce_bits_horiz = rounding.round0;
    int const reduce_bits_vert = rounding.round1;
    int const edge_shift = filter_bits - reduce_bits_horiz;
    __m128i const round_horiz = _mm_set1_epi32((1 << reduce_bits_horiz) >> 1);
    __m128i const round_vert = _mm_set1_epi32((1 << reduce_bits_vert) >> 1);

    auto const ix4 = static_cast<int>(pos.x4 >> warpedmodel_prec_bits);
    auto const iy4 = static_cast<int>(pos.y4 >> warpedmodel_prec_bits);
    int const offs_x = static_cast<int>(round2(pos.x4 & fraction_mask, ext_warp_round_bits));
    int const offs_y = static_cast<int>(round2(pos.y4 & fraction_mask, ext_warp_round_bits));

    __m128i tmp[9];
    __m128i coeff[3];
    ext_highbd_filter_coeff(offs_x, coeff);

    // Horizontal filter. If every sample of a row, once clamped, comes from one column, the
    // filter is skipped: the taps sum to 128.
    bool const inside = ix4 - 4 >= box.first_x && ix4 + 4 <= box.last_x;
    for (int k = -4; k < 5; ++k) {
        Sample const* const row =
            ref.data + (std::clamp(iy4 + k, box.first_y, box.last_y) * ref.stride);
        if (ix4 <= box.first_x - 4) {
            tmp[k + 4] = _mm_set1_epi32(row[box.first_x] << edge_shift);
        } else if (ix4 >= box.last_x + 4) {
            tmp[k + 4] = _mm_set1_epi32(row[box.last_x] << edge_shift);
        } else if (inside) {
            tmp[k + 4] =
                ext_highbd_filter_src_pixels(row + ix4 - 4, coeff, round_horiz, reduce_bits_horiz);
        } else {
            // Sixteen samples are loaded and nine are read.
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
            [[gnu::uninitialized]] std::array<Sample, 16> window;
            for (int t = 0; t < ext_window; ++t) {
                window[at(t)] = row[std::clamp(ix4 - 4 + t, box.first_x, box.last_x)];
            }
            tmp[k + 4] =
                ext_highbd_filter_src_pixels(window.data(), coeff, round_horiz, reduce_bits_horiz);
        }
    }
    for (int k = -4; k < 4; ++k) {
        // s00 s01 s02 s03 | s10 s11 s12 s13
        tmp[k + 4] = _mm_packs_epi32(tmp[k + 4], tmp[k + 5]);
    }

    // Vertical filter.
    ext_highbd_filter_coeff(offs_y, coeff);
    __m128i const shuffle_mask = xx_loadu_128(shuffle_pattern.data());
    // s00 s10 s01 s11 s02 s12 s03 s13
    __m128i src_01 = _mm_shuffle_epi8(tmp[0], shuffle_mask);
    // s20 s30 s21 s31 s22 s32 s23 s33
    __m128i src_23 = _mm_shuffle_epi8(tmp[2], shuffle_mask);
    // s10 s20 s11 s21 s12 s22 s13 s23
    __m128i src_12 = _mm_shuffle_epi8(tmp[1], shuffle_mask);
    // s30 s40 s31 s41 s32 s42 s33 s43
    __m128i src_34 = _mm_shuffle_epi8(tmp[3], shuffle_mask);

    for (int k = -2; k < 2; k += 2) {
        // s40 s50 s41 s51 s42 s52 s43 s53
        __m128i const src_45 = _mm_shuffle_epi8(tmp[k + 6], shuffle_mask);
        // s50 s60 s51 s61 s52 s62 s53 s63
        __m128i const src_56 = _mm_shuffle_epi8(tmp[k + 7], shuffle_mask);

        __m128i const res_01 = _mm_madd_epi16(src_01, coeff[0]);
        __m128i const res_23 = _mm_madd_epi16(src_23, coeff[1]);
        __m128i const res_45 = _mm_madd_epi16(src_45, coeff[2]);
        __m128i const res_r0 = _mm_add_epi32(_mm_add_epi32(res_01, res_23), res_45);

        __m128i const res_12 = _mm_madd_epi16(src_12, coeff[0]);
        __m128i const res_34 = _mm_madd_epi16(src_34, coeff[1]);
        __m128i const res_56 = _mm_madd_epi16(src_56, coeff[2]);
        __m128i const res_r1 = _mm_add_epi32(_mm_add_epi32(res_12, res_34), res_56);

        src_01 = src_23;
        src_23 = src_45;
        src_12 = src_34;
        src_34 = src_56;

        xx_storeu_128(
            unit.row(k + 2).data(),
            _mm_srai_epi32(_mm_add_epi32(res_r0, round_vert), reduce_bits_vert)
        );
        xx_storeu_128(
            unit.row(k + 3).data(),
            _mm_srai_epi32(_mm_add_epi32(res_r1, round_vert), reduce_bits_vert)
        );
    }
}

} // namespace

void warp_affine(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    InterRounding rounding
) {
    ShearParams const shear = setup_shear(model);
    InterPredView const pred = target.pred;
    for (int i8 = 0; i8 * 8 < pred.height; ++i8) {
        for (int j8 = 0; j8 * 8 < pred.width; ++j8) {
            // The centre of the unit, projected to luma coordinates (in a subsampled plane),
            // moved by the model, and back to the plane's.
            int64_t const src_x = int64_t{target.x + (j8 * 8) + 4} << target.sub.x;
            int64_t const src_y = int64_t{target.y + (i8 * 8) + 4} << target.sub.y;
            InterPredView const unit = pred.subview(
                j8 * 8,
                i8 * 8,
                std::min(8, pred.width - (j8 * 8)),
                std::min(8, pred.height - (i8 * 8))
            );
            affine_unit(ref, project(model, src_x, src_y, target.sub), shear, unit, rounding);
        }
    }
}

void warp_extended(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) {
    if (is_scaled(scale)) {
        nyav2::warp_extended(ref, model, target, scale, boxes, rounding);
        return;
    }
    InterPredView const pred = target.pred;
    int const boxes_per_row = (pred.width + 7) / 8;
    for (int i4 = 0; i4 < pred.height / 4; ++i4) {
        for (int j4 = 0; j4 < pred.width / 4; ++j4) {
            WarpBox const& box = boxes[at(((i4 >> 1) * boxes_per_row) + (j4 >> 1))];
            int64_t const src_x = int64_t{target.x + (j4 * 4) + 2} << target.sub.x;
            int64_t const src_y = int64_t{target.y + (i4 * 4) + 2} << target.sub.y;
            ext_unit(
                ref,
                project(model, src_x, src_y, target.sub),
                box,
                pred.subview(j4 * 4, i4 * 4, 4, 4),
                rounding
            );
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
