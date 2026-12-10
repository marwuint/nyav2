// Copyright (c) 2018, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_SSE2/synonyms.h, Source/Lib/ASM_AVX2/synonyms_avx2.h

// SVT-AV1's shorthands for loads, stores and lane moves, under their upstream names, so that a
// routine ported from SVT-AV1 keeps its body. `xx_` works on 128-bit registers and `yy_` on
// 256-bit ones. Include it only from a file built with the AVX2 flags (Source/Lib/meson.build).

#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

[[nodiscard]] inline __m128i xx_loadl_32(void const* a) {
    int32_t val = 0;
    std::memcpy(&val, a, sizeof(val));
    return _mm_cvtsi32_si128(val);
}

[[nodiscard]] inline __m128i xx_loadl_64(void const* a) {
    return _mm_loadl_epi64(static_cast<__m128i const*>(a));
}

[[nodiscard]] inline __m128i xx_loadu_128(void const* a) {
    return _mm_loadu_si128(static_cast<__m128i const*>(a));
}

inline void xx_storel_32(void* a, __m128i v) {
    int32_t const val = _mm_cvtsi128_si32(v);
    std::memcpy(a, &val, sizeof(val));
}

inline void xx_storel_64(void* a, __m128i v) {
    _mm_storel_epi64(static_cast<__m128i*>(a), v);
}

inline void xx_storeu_128(void* a, __m128i v) {
    _mm_storeu_si128(static_cast<__m128i*>(a), v);
}

// Upstream `_mm_loadh_epi64` and `_mm_storeh_epi64`: the high 64 bits of a register.
[[nodiscard]] inline __m128i xx_loadh_64(void const* p, __m128i s) {
    return _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(s), static_cast<double const*>(p)));
}

inline void xx_storeh_64(void* p, __m128i x) {
    _mm_storeh_pd(static_cast<double*>(p), _mm_castsi128_pd(x));
}

// Four 16-bit samples from each of two rows `stride` samples apart.
[[nodiscard]] inline __m128i load_u16_4x2_sse2(uint16_t const* src, ptrdiff_t stride) {
    return xx_loadh_64(src + stride, xx_loadl_64(src));
}

inline void store_u16_4x2_sse2(__m128i src, uint16_t* dst, ptrdiff_t stride) {
    xx_storel_64(dst, src);
    xx_storeh_64(dst + stride, src);
}

inline void store_s16_4x2_sse2(__m128i src, int16_t* dst, ptrdiff_t stride) {
    xx_storel_64(dst, src);
    xx_storeh_64(dst + stride, src);
}

[[nodiscard]] inline __m128i xx_roundn_epu32(__m128i v_val_d, int bits) {
    __m128i const v_bias_d =
        _mm_set1_epi32(static_cast<int>((1U << static_cast<unsigned>(bits)) >> 1U));
    return _mm_srli_epi32(_mm_add_epi32(v_val_d, v_bias_d), bits);
}

[[nodiscard]] inline __m256i yy_loadu_256(void const* a) {
    return _mm256_loadu_si256(static_cast<__m256i const*>(a));
}

inline void yy_storeu_256(void* a, __m256i v) {
    _mm256_storeu_si256(static_cast<__m256i*>(a), v);
}

// ([ hi ], [ lo ]) -> [ hi ][ lo ]
[[nodiscard]] inline __m256i yy_set_m128i(__m128i hi, __m128i lo) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// ([ lo ], [ hi ]) -> [ hi ][ lo ]
[[nodiscard]] inline __m256i yy_setr_m128i(__m128i lo, __m128i hi) {
    return yy_set_m128i(hi, lo);
}

[[nodiscard]] inline __m256i yy_loadu2_128(void const* hi, void const* lo) {
    return yy_set_m128i(xx_loadu_128(hi), xx_loadu_128(lo));
}

inline void yy_storeu2_128(void* hi, void* lo, __m256i a) {
    xx_storeu_128(hi, _mm256_extracti128_si256(a, 1));
    xx_storeu_128(lo, _mm256_castsi256_si128(a));
}

// The low halves of two registers: [ in1.lo ][ in0.lo ].
[[nodiscard]] inline __m256i yy_unpacklo_epi128(__m256i in0, __m256i in1) {
    return _mm256_inserti128_si256(in0, _mm256_castsi256_si128(in1), 1);
}

// The high halves of two registers: [ in1.hi ][ in0.hi ].
[[nodiscard]] inline __m256i yy_unpackhi_epi128(__m256i in0, __m256i in1) {
    return _mm256_permute2x128_si256(in0, in1, 0x31);
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
