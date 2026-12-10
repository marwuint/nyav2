// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// Copyright (c) 2018, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause

// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (svt_aom_sad_16bit_kernel_avx2, sad_kernel_16xm_16bit_avx2, sad_kernel_8xm_16bit_avx2, sad_kernel_4xm_16bit_avx2, sad_final_8_val_avx2)
// Derived from svt-av1: Source/Lib/ASM_AVX2/sse_avx2.c (svt_aom_highbd_sse_avx2, highbd_sse_w16_avx2, highbd_sse_w8x2_avx2, highbd_sse_w4x4_avx2, summary_all_avx2, summary_32_avx2, summary_4x64_avx2)
// Derived from avm: avm_dsp/x86/highbd_variance_avx2.c (highbd_variance_avx2, avm_highbd_calc16xNvar_avx2, avm_highbd_calc8xNvar_avx2, avm_highbd_calc4xNvar_avx2), avm_dsp/x86/highbd_variance_sse4.c (variance4x4_64_sse4_1)
// clang-format on
//
// The tile functions' names are lower case (AVM's `calc8xNvar` is `calc8xnvar`: the naming check).
// SVT-AV1's aom_highbd_calc8x8var_avx2 and aom_highbd_calc16x16var_avx2
// (ASM_AVX2/highbd_variance_avx2.c) are the cases n = 8 and n = 16 of AVM's
// avm_highbd_calc8xnvar_avx2 and avm_highbd_calc16xnvar_avx2, whose bodies are the same; the AVM
// versions take the row count, which blocks of height 4 need.
//
// What the ports change:
// - Types: `Sample const*` and `ptrdiff_t` strides for upstream's pointers and `uint32_t`/`int`
//   strides, `int` for sizes, `static_cast` for casts, and the `xx_` and `yy_` shorthands for
//   the casts around loads and the high-half moves.
// - `variance` returns a tile's totals in a `TileSums` instead of through two pointers (the
//   six-parameter limit), and the block's totals go to `variance_from_sums`: upstream's
//   rounding to 8-bit range is the scalar kernel's job.
// - `svt_aom_highbd_sse_avx2`, case 16: the 32-bit sums are folded into 64-bit ones every 128
//   rows, as the cases 32 to 128 do, because 256 rows of squares at 12 bits overflow 32 bits.
// - `highbd_variance_avx2`'s tiles: AVM runs 4-wide blocks through `calc4xnvar` and the other
// widths
//   through one tile width; here a row of tiles takes 16 columns, then 8, then 4, and a 4-wide
//   column of 4 rows (`variance4x4_64_sse4_1`) finishes what `calc4xnvar` (8 rows a step)
//   leaves. A tile is at most 16 rows, so the 16-bit sums of its lanes hold 10-bit samples
//   (16 * 1023 < 2^15). At 12 bits `variance` calls the scalar kernel.
// - Widths and heights the upstream routines do not take: all three variants need both sides
//   to be multiples of 4 (SVT-AV1's paths take 4, 8, 16 or multiples of them, and rows in
//   groups of 2 or 4) and call the scalar kernel for any other block. AV2 has no such block.
// - No code is from scratch except that dispatch.

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// ---- sad: compute_sad_intrin_avx2.c ----

uint32_t sad_final_8_val_avx2(__m256i const sad) {
    __m128i const sad_lo = _mm256_castsi256_si128(sad);
    __m128i const sad_hi = _mm256_extracti128_si256(sad, 1);
    __m128i const sum = _mm_add_epi32(sad_lo, sad_hi);
    __m128i const sum_hi = _mm_srli_si128(sum, 8);
    __m128i const d = _mm_add_epi32(sum, sum_hi);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(d))
           + static_cast<uint32_t>(_mm_extract_epi32(d, 1));
}

// Requirement: height % 4 = 0 and width == 4 (`width` is there as upstream has it).
uint32_t sad_kernel_4xm_16bit_avx2(
    Sample const* src, // input parameter, source samples Ptr
    ptrdiff_t src_stride, // input parameter, source stride
    Sample const* ref, // input parameter, reference samples Ptr
    ptrdiff_t ref_stride, // input parameter, reference stride
    int height, // input parameter, block height (M)
    [[maybe_unused]] int width
) {
    __m256i sad_acc = _mm256_setzero_si256();
    __m256i const zero = _mm256_setzero_si256();

    for (int y = 0; y < height; y += 4) {
        __m128i src01 = xx_loadl_64(src);
        src01 = xx_loadh_64(src + src_stride, src01);
        __m128i src23 = xx_loadl_64(src + (2 * src_stride));
        src23 = xx_loadh_64(src + (3 * src_stride), src23);
        __m256i const src0 = _mm256_setr_m128i(src01, src23);

        __m128i ref01 = xx_loadl_64(ref);
        ref01 = xx_loadh_64(ref + ref_stride, ref01);
        __m128i ref23 = xx_loadl_64(ref + (2 * ref_stride));
        ref23 = xx_loadh_64(ref + (3 * ref_stride), ref23);
        __m256i const ref0 = _mm256_setr_m128i(ref01, ref23);

        __m256i const min = _mm256_min_epu16(src0, ref0);
        __m256i const max = _mm256_max_epu16(src0, ref0);
        __m256i const sad_tmp = _mm256_subs_epu16(max, min);

        __m256i const diff_l = _mm256_unpacklo_epi16(sad_tmp, zero);
        __m256i const diff_h = _mm256_unpackhi_epi16(sad_tmp, zero);

        __m256i const diff = _mm256_add_epi32(diff_l, diff_h);
        sad_acc = _mm256_add_epi32(sad_acc, diff);

        src += 4 * src_stride;
        ref += 4 * ref_stride;
    }

    return sad_final_8_val_avx2(sad_acc);
}

// Requirement: height % 2 = 0 and width == 8.
uint32_t sad_kernel_8xm_16bit_avx2(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int height,
    [[maybe_unused]] int width
) {
    __m256i sad_acc = _mm256_setzero_si256();
    __m256i const zero = _mm256_setzero_si256();

    for (int y = 0; y < height; y += 2) {
        __m256i const src0 = _mm256_set_m128i(xx_loadu_128(src + src_stride), xx_loadu_128(src));
        __m256i const ref0 = _mm256_set_m128i(xx_loadu_128(ref + ref_stride), xx_loadu_128(ref));

        __m256i const min = _mm256_min_epu16(src0, ref0);
        __m256i const max = _mm256_max_epu16(src0, ref0);
        __m256i const sad_tmp = _mm256_subs_epu16(max, min);

        __m256i const diff_l = _mm256_unpacklo_epi16(sad_tmp, zero);
        __m256i const diff_h = _mm256_unpackhi_epi16(sad_tmp, zero);

        __m256i const diff = _mm256_add_epi32(diff_l, diff_h);
        sad_acc = _mm256_add_epi32(sad_acc, diff);

        src += 2 * src_stride;
        ref += 2 * ref_stride;
    }

    return sad_final_8_val_avx2(sad_acc);
}

// Requirement: width % 16 = 0.
uint32_t sad_kernel_16xm_16bit_avx2(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int height,
    int width
) {
    __m256i sad_acc = _mm256_setzero_si256();
    __m256i const zero = _mm256_setzero_si256();
    ptrdiff_t const mul_16 = width / 16;

    for (int y = 0; y < height; y++) {
        for (ptrdiff_t x = 0; x < mul_16; ++x) {
            __m256i const src0 = yy_loadu_256(src + (x * 16));
            __m256i const ref0 = yy_loadu_256(ref + (x * 16));
            __m256i const min = _mm256_min_epu16(src0, ref0);
            __m256i const max = _mm256_max_epu16(src0, ref0);
            __m256i const sad_tmp = _mm256_subs_epu16(max, min);
            __m256i const diff_l = _mm256_unpacklo_epi16(sad_tmp, zero);
            __m256i const diff_h = _mm256_unpackhi_epi16(sad_tmp, zero);
            __m256i const diff = _mm256_add_epi32(diff_l, diff_h);
            sad_acc = _mm256_add_epi32(sad_acc, diff);
        }
        src += src_stride;
        ref += ref_stride;
    }

    return sad_final_8_val_avx2(sad_acc);
}

// Requirement: width % 4 = 0 and height % 4 = 0.
uint32_t svt_aom_sad_16bit_kernel_avx2(
    Sample const* src, // input parameter, source samples Ptr
    ptrdiff_t src_stride, // input parameter, source stride
    Sample const* ref, // input parameter, reference samples Ptr
    ptrdiff_t ref_stride, // input parameter, reference stride
    int height, // input parameter, block height (M)
    int width // input parameter, block width (N))
) {
    uint32_t sad = 0;
    int width_offset = (width / 16) * 16;

    if (width_offset != 0) {
        sad += sad_kernel_16xm_16bit_avx2(src, src_stride, ref, ref_stride, height, width);
    }
    if ((width - width_offset) > 4) {
        sad += sad_kernel_8xm_16bit_avx2(
            src + width_offset,
            src_stride,
            ref + width_offset,
            ref_stride,
            height,
            8
        );
        width_offset += 8;
    }
    if ((width - width_offset) != 0) {
        sad += sad_kernel_4xm_16bit_avx2(
            src + width_offset,
            src_stride,
            ref + width_offset,
            ref_stride,
            height,
            4
        );
    }
    return sad;
}

// ---- sse: sse_avx2.c ----

int64_t summary_all_avx2(__m256i const* sum_all) {
    int64_t sum = 0;
    __m256i const zero = _mm256_setzero_si256();
    __m256i const sum0_4x64 = _mm256_unpacklo_epi32(*sum_all, zero);
    __m256i const sum1_4x64 = _mm256_unpackhi_epi32(*sum_all, zero);
    __m256i const sum_4x64 = _mm256_add_epi64(sum0_4x64, sum1_4x64);
    __m128i const sum_2x64 =
        _mm_add_epi64(_mm256_castsi256_si128(sum_4x64), _mm256_extracti128_si256(sum_4x64, 1));
    __m128i const sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
    xx_storel_64(&sum, sum_1x64);
    return sum;
}

void summary_32_avx2(__m256i const* sum32, __m256i* sum) {
    __m256i const sum0_4x64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(*sum32));
    __m256i const sum1_4x64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(*sum32, 1));
    __m256i const sum_4x64 = _mm256_add_epi64(sum0_4x64, sum1_4x64);
    *sum = _mm256_add_epi64(*sum, sum_4x64);
}

int64_t summary_4x64_avx2(__m256i const sum_4x64) {
    int64_t sum = 0;
    __m128i const sum_2x64 =
        _mm_add_epi64(_mm256_castsi256_si128(sum_4x64), _mm256_extracti128_si256(sum_4x64, 1));
    __m128i const sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));

    xx_storel_64(&sum, sum_1x64);
    return sum;
}

void highbd_sse_w16_avx2(__m256i* sum, Sample const* a, Sample const* b) {
    __m256i const v_a_w = yy_loadu_256(a);
    __m256i const v_b_w = yy_loadu_256(b);
    __m256i const v_d_w = _mm256_sub_epi16(v_a_w, v_b_w);
    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(v_d_w, v_d_w));
}

void highbd_sse_w4x4_avx2(
    __m256i* sum,
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride
) {
    __m128i const v_a0 = xx_loadl_64(a);
    __m128i const v_a1 = xx_loadl_64(a + a_stride);
    __m128i const v_a2 = xx_loadl_64(a + (a_stride * 2));
    __m128i const v_a3 = xx_loadl_64(a + (a_stride * 3));
    __m128i const v_b0 = xx_loadl_64(b);
    __m128i const v_b1 = xx_loadl_64(b + b_stride);
    __m128i const v_b2 = xx_loadl_64(b + (b_stride * 2));
    __m128i const v_b3 = xx_loadl_64(b + (b_stride * 3));
    __m256i const v_a_w =
        yy_set_m128i(_mm_unpacklo_epi64(v_a0, v_a1), _mm_unpacklo_epi64(v_a2, v_a3));
    __m256i const v_b_w =
        yy_set_m128i(_mm_unpacklo_epi64(v_b0, v_b1), _mm_unpacklo_epi64(v_b2, v_b3));
    __m256i const v_d_w = _mm256_sub_epi16(v_a_w, v_b_w);
    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(v_d_w, v_d_w));
}

void highbd_sse_w8x2_avx2(
    __m256i* sum,
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride
) {
    __m256i const v_a_w = yy_loadu2_128(a + a_stride, a);
    __m256i const v_b_w = yy_loadu2_128(b + b_stride, b);
    __m256i const v_d_w = _mm256_sub_epi16(v_a_w, v_b_w);
    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(v_d_w, v_d_w));
}

// The `default` case of `svt_aom_highbd_sse_avx2` (moved out of it for the line limit): the
// widths that are 4 more than a multiple of 8, and the multiples of 8 not named by a case.
int64_t highbd_sse_default_avx2(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    int width,
    int height
) {
    int32_t y = 0;
    __m256i sum = _mm256_setzero_si256();
    if ((width % 8) != 0) {
        do {
            ptrdiff_t i = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                highbd_sse_w8x2_avx2(&sum32, a + i, a_stride, b + i, b_stride);
                Sample const* a2 = a + i + (a_stride * 2);
                Sample const* b2 = b + i + (b_stride * 2);
                highbd_sse_w8x2_avx2(&sum32, a2, a_stride, b2, b_stride);
                i += 8;
            } while (i + 4 < width);
            highbd_sse_w4x4_avx2(&sum32, a + i, a_stride, b + i, b_stride);
            summary_32_avx2(&sum32, &sum);
            a += a_stride * 4;
            b += b_stride * 4;
            y += 4;
        } while (y < height);
    } else {
        do {
            int l = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                ptrdiff_t i = 0;
                do {
                    highbd_sse_w8x2_avx2(&sum32, a + i, a_stride, b + i, b_stride);
                    i += 8;
                } while (i < width);
                a += a_stride * 2;
                b += b_stride * 2;
                l += 2;
            } while (l < 8 && l < (height - y));
            summary_32_avx2(&sum32, &sum);
            y += 8;
        } while (y < height);
    }
    return summary_4x64_avx2(sum);
}

// Requirement: width % 4 = 0 and height % 4 = 0. A 32-bit lane holds at most 128 sums of two
// squares of 12-bit differences (128 * 2 * 4095^2 < 2^32), which sets the rows per chunk.
int64_t svt_aom_highbd_sse_avx2(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    int width,
    int height
) {
    int32_t y = 0;
    int64_t sse = 0;
    __m256i sum = _mm256_setzero_si256();
    switch (width) {
    case 4:
        do {
            highbd_sse_w4x4_avx2(&sum, a, a_stride, b, b_stride);
            a += a_stride * 4;
            b += b_stride * 4;
            y += 4;
        } while (y < height);
        sse = summary_all_avx2(&sum);
        break;
    case 8:
        do {
            highbd_sse_w8x2_avx2(&sum, a, a_stride, b, b_stride);
            a += a_stride * 2;
            b += b_stride * 2;
            y += 2;
        } while (y < height);
        sse = summary_all_avx2(&sum);
        break;
    case 16:
        do {
            int l = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                highbd_sse_w16_avx2(&sum32, a, b);
                a += a_stride;
                b += b_stride;
                l += 1;
            } while (l < 128 && l < (height - y));
            summary_32_avx2(&sum32, &sum);
            y += 128;
        } while (y < height);
        sse = summary_4x64_avx2(sum);
        break;
    case 32:
        do {
            int l = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                highbd_sse_w16_avx2(&sum32, a, b);
                highbd_sse_w16_avx2(&sum32, a + 16, b + 16);
                a += a_stride;
                b += b_stride;
                l += 1;
            } while (l < 64 && l < (height - y));
            summary_32_avx2(&sum32, &sum);
            y += 64;
        } while (y < height);
        sse = summary_4x64_avx2(sum);
        break;
    case 64:
        do {
            int l = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                highbd_sse_w16_avx2(&sum32, a, b);
                highbd_sse_w16_avx2(&sum32, a + 16, b + 16);
                highbd_sse_w16_avx2(&sum32, a + 32, b + 32);
                highbd_sse_w16_avx2(&sum32, a + 48, b + 48);
                a += a_stride;
                b += b_stride;
                l += 1;
            } while (l < 32 && l < (height - y));
            summary_32_avx2(&sum32, &sum);
            y += 32;
        } while (y < height);
        sse = summary_4x64_avx2(sum);
        break;
    case 128:
        do {
            int l = 0;
            __m256i sum32 = _mm256_setzero_si256();
            do {
                highbd_sse_w16_avx2(&sum32, a, b);
                highbd_sse_w16_avx2(&sum32, a + 16, b + 16);
                highbd_sse_w16_avx2(&sum32, a + 32, b + 32);
                highbd_sse_w16_avx2(&sum32, a + 48, b + 48);
                highbd_sse_w16_avx2(&sum32, a + 64, b + 64);
                highbd_sse_w16_avx2(&sum32, a + 80, b + 80);
                highbd_sse_w16_avx2(&sum32, a + 96, b + 96);
                highbd_sse_w16_avx2(&sum32, a + 112, b + 112);
                a += a_stride;
                b += b_stride;
                l += 1;
            } while (l < 16 && l < (height - y));
            summary_32_avx2(&sum32, &sum);
            y += 16;
        } while (y < height);
        sse = summary_4x64_avx2(sum);
        break;
    default:
        sse = highbd_sse_default_avx2(a, a_stride, b, b_stride, width, height);
        break;
    }
    return sse;
}

// ---- variance: highbd_variance_avx2.c and highbd_variance_sse4.c of AVM ----

// The sum of the differences and the sum of their squares over a tile.
struct TileSums {
    uint32_t sse = 0;
    int sum = 0;
};

// A tile of 16 columns and `n` rows.
TileSums avm_highbd_calc16xnvar_avx2(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int n
) {
    __m256i v_sum_d = _mm256_setzero_si256();
    __m256i v_sse_d = _mm256_setzero_si256();
    __m256i const one = _mm256_set1_epi16(1);
    for (int i = 0; i < n; ++i) {
        __m256i const v_p_a = yy_loadu_256(src);
        __m256i const v_p_b = yy_loadu_256(ref);
        __m256i const v_diff = _mm256_sub_epi16(v_p_a, v_p_b);
        __m256i const v_sqrdiff = _mm256_madd_epi16(v_diff, v_diff);
        v_sum_d = _mm256_add_epi16(v_sum_d, v_diff);
        v_sse_d = _mm256_add_epi32(v_sse_d, v_sqrdiff);
        src += src_stride;
        ref += ref_stride;
    }
    __m256i const v_sum0 = _mm256_madd_epi16(v_sum_d, one);
    __m256i const v_d_l = _mm256_unpacklo_epi32(v_sum0, v_sse_d);
    __m256i const v_d_h = _mm256_unpackhi_epi32(v_sum0, v_sse_d);
    __m256i const v_d_lh = _mm256_add_epi32(v_d_l, v_d_h);
    __m128i const v_d0_d = _mm256_castsi256_si128(v_d_lh);
    __m128i const v_d1_d = _mm256_extracti128_si256(v_d_lh, 1);
    __m128i v_d = _mm_add_epi32(v_d0_d, v_d1_d);
    v_d = _mm_add_epi32(v_d, _mm_srli_si128(v_d, 8));
    return {
        .sse = static_cast<uint32_t>(_mm_extract_epi32(v_d, 1)),
        .sum = _mm_extract_epi32(v_d, 0),
    };
}

// A tile of 8 columns and `n` rows, n even.
TileSums avm_highbd_calc8xnvar_avx2(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int n
) {
    __m256i v_sum_d = _mm256_setzero_si256();
    __m256i v_sse_d = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 2) {
        __m128i const v_p_a0 = xx_loadu_128(src);
        __m128i const v_p_a1 = xx_loadu_128(src + src_stride);
        __m128i const v_p_b0 = xx_loadu_128(ref);
        __m128i const v_p_b1 = xx_loadu_128(ref + ref_stride);
        __m256i v_p_a = _mm256_castsi128_si256(v_p_a0);
        __m256i v_p_b = _mm256_castsi128_si256(v_p_b0);
        v_p_a = _mm256_inserti128_si256(v_p_a, v_p_a1, 1);
        v_p_b = _mm256_inserti128_si256(v_p_b, v_p_b1, 1);
        __m256i const v_diff = _mm256_sub_epi16(v_p_a, v_p_b);
        __m256i const v_sqrdiff = _mm256_madd_epi16(v_diff, v_diff);
        v_sum_d = _mm256_add_epi16(v_sum_d, v_diff);
        v_sse_d = _mm256_add_epi32(v_sse_d, v_sqrdiff);
        src += src_stride * 2;
        ref += ref_stride * 2;
    }
    __m256i const v_sum00 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_sum_d));
    __m256i const v_sum01 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_sum_d, 1));
    __m256i const v_sum0 = _mm256_add_epi32(v_sum00, v_sum01);
    __m256i const v_d_l = _mm256_unpacklo_epi32(v_sum0, v_sse_d);
    __m256i const v_d_h = _mm256_unpackhi_epi32(v_sum0, v_sse_d);
    __m256i const v_d_lh = _mm256_add_epi32(v_d_l, v_d_h);
    __m128i const v_d0_d = _mm256_castsi256_si128(v_d_lh);
    __m128i const v_d1_d = _mm256_extracti128_si256(v_d_lh, 1);
    __m128i v_d = _mm_add_epi32(v_d0_d, v_d1_d);
    v_d = _mm_add_epi32(v_d, _mm_srli_si128(v_d, 8));
    return {
        .sse = static_cast<uint32_t>(_mm_extract_epi32(v_d, 1)),
        .sum = _mm_extract_epi32(v_d, 0),
    };
}

// A tile of 4 columns and `h` rows, h a multiple of 8.
TileSums avm_highbd_calc4xnvar_avx2(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int h
) {
    __m256i v_sum_d = _mm256_setzero_si256();
    __m256i v_sse_d = _mm256_setzero_si256();
    __m256i const one = _mm256_set1_epi16(1);
    for (int j = 0; j < h; j += 8) {
        __m128i const a0 = xx_loadl_64(src + (0 * src_stride));
        __m128i const a1 = xx_loadl_64(src + (1 * src_stride));
        __m128i const a2 = xx_loadl_64(src + (2 * src_stride));
        __m128i const a3 = xx_loadl_64(src + (3 * src_stride));
        __m128i const a4 = xx_loadl_64(src + (4 * src_stride));
        __m128i const a5 = xx_loadl_64(src + (5 * src_stride));
        __m128i const a6 = xx_loadl_64(src + (6 * src_stride));
        __m128i const a7 = xx_loadl_64(src + (7 * src_stride));

        __m128i const b0 = xx_loadl_64(ref + (0 * ref_stride));
        __m128i const b1 = xx_loadl_64(ref + (1 * ref_stride));
        __m128i const b2 = xx_loadl_64(ref + (2 * ref_stride));
        __m128i const b3 = xx_loadl_64(ref + (3 * ref_stride));
        __m128i const b4 = xx_loadl_64(ref + (4 * ref_stride));
        __m128i const b5 = xx_loadl_64(ref + (5 * ref_stride));
        __m128i const b6 = xx_loadl_64(ref + (6 * ref_stride));
        __m128i const b7 = xx_loadl_64(ref + (7 * ref_stride));

        // a00 a10 a01 a11 a02 a12 a03 a13
        __m128i const u0 = _mm_unpacklo_epi16(a0, a1);
        // a20 a30 a21 a31 a22 a32 a23 a33
        __m128i const u1 = _mm_unpacklo_epi16(a2, a3);
        // a00 a10 a01 a11 a02 a12 a03 a13
        __m128i const u2 = _mm_unpacklo_epi16(a4, a5);
        // a20 a30 a21 a31 a22 a32 a23 a33
        __m128i const u3 = _mm_unpacklo_epi16(a6, a7);

        // b00 b10 b01 b11 b02 b12 b03 b13
        __m128i const u4 = _mm_unpacklo_epi16(b0, b1);
        // b20 b30 b21 b31 b22 b32 b23 b33
        __m128i const u5 = _mm_unpacklo_epi16(b2, b3);
        // b00 b10 b01 b11 b02 b12 b03 b13
        __m128i const u6 = _mm_unpacklo_epi16(b4, b5);
        // b20 b30 b21 b31 b22 b32 b23 b33
        __m128i const u7 = _mm_unpacklo_epi16(b6, b7);

        __m256i const x1 = _mm256_insertf128_si256(_mm256_castsi128_si256(u0), u1, 0x1);
        __m256i const x2 = _mm256_insertf128_si256(_mm256_castsi128_si256(u2), u3, 0x1);
        __m256i const y1 = _mm256_insertf128_si256(_mm256_castsi128_si256(u4), u5, 0x1);
        __m256i const y2 = _mm256_insertf128_si256(_mm256_castsi128_si256(u6), u7, 0x1);

        __m256i const v_diff1 = _mm256_sub_epi16(x1, y1);
        __m256i const v_diff2 = _mm256_sub_epi16(x2, y2);

        __m256i const v_sqrdiff1 = _mm256_madd_epi16(v_diff1, v_diff1);
        __m256i const v_sqrdiff2 = _mm256_madd_epi16(v_diff2, v_diff2);

        v_sum_d = _mm256_add_epi16(v_sum_d, _mm256_add_epi16(v_diff1, v_diff2));

        v_sse_d = _mm256_add_epi32(v_sse_d, _mm256_add_epi32(v_sqrdiff1, v_sqrdiff2));

        src += 8 * src_stride;
        ref += 8 * ref_stride;
    }
    __m256i const v_sum0 = _mm256_madd_epi16(v_sum_d, one);
    __m256i const v_d_l = _mm256_unpacklo_epi32(v_sum0, v_sse_d);
    __m256i const v_d_h = _mm256_unpackhi_epi32(v_sum0, v_sse_d);
    __m256i const v_d_lh = _mm256_add_epi32(v_d_l, v_d_h);
    __m128i const v_d0_d = _mm256_castsi256_si128(v_d_lh);
    __m128i const v_d1_d = _mm256_extracti128_si256(v_d_lh, 1);
    __m128i v_d = _mm_add_epi32(v_d0_d, v_d1_d);
    v_d = _mm_add_epi32(v_d, _mm_srli_si128(v_d, 8));
    return {
        .sse = static_cast<uint32_t>(_mm_extract_epi32(v_d, 1)),
        .sum = _mm_extract_epi32(v_d, 0),
    };
}

// A tile of 4 columns and 4 rows (the SSE4.1 routine of AVM, whose results are 64-bit).
void variance4x4_64_sse4_1(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    uint64_t* sse,
    int64_t* sum
) {
    __m128i const k_one_epi16 = _mm_set1_epi16(1);

    __m128i const a0 = xx_loadl_64(a + (0 * a_stride));
    __m128i const a1 = xx_loadl_64(a + (1 * a_stride));
    __m128i const a2 = xx_loadl_64(a + (2 * a_stride));
    __m128i const a3 = xx_loadl_64(a + (3 * a_stride));

    __m128i const b0 = xx_loadl_64(b + (0 * b_stride));
    __m128i const b1 = xx_loadl_64(b + (1 * b_stride));
    __m128i const b2 = xx_loadl_64(b + (2 * b_stride));
    __m128i const b3 = xx_loadl_64(b + (3 * b_stride));

    __m128i const u0 = _mm_unpacklo_epi16(a0, a1);
    __m128i const u1 = _mm_unpacklo_epi16(a2, a3);
    __m128i const u2 = _mm_unpacklo_epi16(b0, b1);
    __m128i const u3 = _mm_unpacklo_epi16(b2, b3);

    __m128i const s0 = _mm_sub_epi16(u0, u2);
    __m128i const s1 = _mm_sub_epi16(u1, u3);

    __m128i t0 = _mm_madd_epi16(s0, k_one_epi16);
    __m128i t1 = _mm_madd_epi16(s1, k_one_epi16);

    __m128i s2 = _mm_hadd_epi32(t0, t1);
    __m128i s3 = _mm_hadd_epi32(s2, s2);
    __m128i const y0 = _mm_hadd_epi32(s3, s3);

    t0 = _mm_madd_epi16(s0, s0);
    t1 = _mm_madd_epi16(s1, s1);

    s2 = _mm_hadd_epi32(t0, t1);
    s3 = _mm_hadd_epi32(s2, s2);
    __m128i const x0 = _mm_hadd_epi32(s3, s3);

    *sse = static_cast<uint32_t>(_mm_extract_epi32(x0, 0));
    *sum = _mm_extract_epi32(y0, 0);
}

// The totals over a block whose sides are multiples of 4, at most 10 bits a sample. AVM's
// `highbd_variance_avx2` steps over the block in tiles of one width; this steps over rows in
// chunks of at most 16 and covers a row with 16-column tiles, then an 8-column one, then a
// 4-column one (see the header for why).
struct BlockTotals {
    int64_t sum = 0;
    uint64_t sse = 0;
};

void add_tile(BlockTotals& totals, TileSums const tile) {
    totals.sum += tile.sum;
    totals.sse += tile.sse;
}

BlockTotals highbd_variance_avx2(ConstPlaneView const a, ConstPlaneView const b) {
    BlockTotals totals;
    for (int i = 0; i < a.height; i += 16) {
        int const n = std::min(16, a.height - i);
        Sample const* src = a.data + (i * a.stride);
        Sample const* ref = b.data + (i * b.stride);
        int j = 0;
        for (; j + 16 <= a.width; j += 16) {
            add_tile(totals, avm_highbd_calc16xnvar_avx2(src + j, a.stride, ref + j, b.stride, n));
        }
        if (j + 8 <= a.width) {
            add_tile(totals, avm_highbd_calc8xnvar_avx2(src + j, a.stride, ref + j, b.stride, n));
            j += 8;
        }
        if (j + 4 <= a.width) {
            // `calc4xnvar` takes 8 rows a step; the 4 rows that remain are a 4x4 tile.
            int const rows8 = (n / 8) * 8;
            if (rows8 != 0) {
                add_tile(
                    totals,
                    avm_highbd_calc4xnvar_avx2(src + j, a.stride, ref + j, b.stride, rows8)
                );
            }
            if (n != rows8) {
                uint64_t sse = 0;
                int64_t sum = 0;
                variance4x4_64_sse4_1(
                    src + j + (rows8 * a.stride),
                    a.stride,
                    ref + j + (rows8 * b.stride),
                    b.stride,
                    &sse,
                    &sum
                );
                totals.sum += sum;
                totals.sse += sse;
            }
        }
    }
    return totals;
}

// The scalar kernel takes every block that the routines above do not: sides that are not
// multiples of 4 (no AV2 block is one) and empty blocks.
bool takes_simd(ConstPlaneView const a) {
    return a.width % 4 == 0 && a.height % 4 == 0 && a.width > 0 && a.height > 0;
}

} // namespace

uint32_t sad(ConstPlaneView const a, ConstPlaneView const b) {
    if (!takes_simd(a)) {
        return nyav2::sad(a, b);
    }
    return svt_aom_sad_16bit_kernel_avx2(a.data, a.stride, b.data, b.stride, a.height, a.width);
}

int64_t sse(ConstPlaneView const a, ConstPlaneView const b) {
    if (!takes_simd(a)) {
        return nyav2::sse(a, b);
    }
    return svt_aom_highbd_sse_avx2(a.data, a.stride, b.data, b.stride, a.width, a.height);
}

VarianceResult variance(ConstPlaneView const a, ConstPlaneView const b, BitDepth const depth) {
    // The 16-bit sums of a tile hold 16 rows of samples below 2^10, not of 2^12.
    if (depth == BitDepth::Twelve || !takes_simd(a)) {
        return nyav2::variance(a, b, depth);
    }
    BlockTotals const totals = highbd_variance_avx2(a, b);
    return variance_from_sums(totals.sum, totals.sse, int64_t{a.width} * a.height, depth);
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
