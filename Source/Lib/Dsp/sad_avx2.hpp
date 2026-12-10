// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (sad_final_8_val_avx2,
// sad_kernel_4xm_16bit_avx2, sad_kernel_8xm_16bit_avx2, sad_kernel_16xm_16bit_avx2)
//
// SVT-AV1's 16-bit SAD kernels, which `sad` (distortion_avx2.cpp) and `sad_grid`
// (block_match_avx2.cpp) both run. Strides are `ptrdiff_t`, sizes `int` and pointers `const`;
// `min`, `max` and a saturating subtract give |a - b| exactly for samples below 2^12, and the
// unpacks against zero widen it to 32 bits. Include it only from a file built with the AVX2
// flags (Source/Lib/meson.build).

#pragma once

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

inline uint32_t sad_final_8_val_avx2(__m256i const sad) {
    __m128i const sad_lo = _mm256_castsi256_si128(sad);
    __m128i const sad_hi = _mm256_extracti128_si256(sad, 1);
    __m128i const sum = _mm_add_epi32(sad_lo, sad_hi);
    __m128i const sum_hi = _mm_srli_si128(sum, 8);
    __m128i const d = _mm_add_epi32(sum, sum_hi);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(d))
           + static_cast<uint32_t>(_mm_extract_epi32(d, 1));
}

// Requirement: height % 4 = 0 and width == 4 (`width` is there as upstream has it).
inline uint32_t sad_kernel_4xm_16bit_avx2(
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
inline uint32_t sad_kernel_8xm_16bit_avx2(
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
inline uint32_t sad_kernel_16xm_16bit_avx2(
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

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
