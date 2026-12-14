// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_hadamard_avx2.c
// (highbd_hadamard_col8_avx2, svt_aom_highbd_hadamard_8x8_avx2),
// Source/Lib/ASM_SSE2/pic_operators_intrin_sse2.c (hadamard_col8_sse2),
// Source/Lib/ASM_AVX2/transpose_avx2.h (transpose_32bit_8x8_avx2),
// Source/Lib/ASM_AVX2/convolve_avx2.c (svt_aom_satd_avx2)
//
// AVX2 variants of `hadamard_8x8` and `satd` (hadamard.cpp is their specification).
//
// What the port changes:
// - The scalar kernel runs the first pass in 16 bits, wrapping as an int16_t does, and the
//   second in 32. svt_aom_highbd_hadamard_8x8_avx2 runs both in 32 bits, which differs on
//   residuals past +-4096, so its first pass is SVT-AV1's hadamard_col8_sse2 (16-bit lanes,
//   the same butterfly and output order, with the transpose between the passes) and its
//   second pass is highbd_hadamard_col8_avx2 (iter 1) on the 16-bit results widened to 32.
// - The scalar kernel's output order is a transpose of upstream's ("the order of the output
//   coeff of the hadamard is not important"), so the result goes through
//   transpose_32bit_8x8_avx2 before the stores.
// - The loads are unaligned (`xx_loadu_128`), and the casts are the `xx_`/`yy_` shorthands.
// - svt_aom_satd_avx2 reads whole vectors of eight past a length that is not a multiple of
//   eight; here the last partial vector is a masked load (which touches no byte it masks
//   off), as `satd` takes any length.
// - The joint DC, V and H score has no upstream counterpart. It shares the tile butterfly.

#include "Common/sample.hpp"
#include "Dsp/hadamard.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// The eight vectors of a pass are plain arrays, as upstream's: a vector type as a class
// template argument (std::array) loses its attributes.
// NOLINTBEGIN(modernize-avoid-c-arrays)

inline void hadamard_col8_sse2(__m128i (&in)[8], int iter) {
    __m128i a0 = in[0];
    __m128i a1 = in[1];
    __m128i a2 = in[2];
    __m128i a3 = in[3];
    __m128i a4 = in[4];
    __m128i a5 = in[5];
    __m128i a6 = in[6];
    __m128i a7 = in[7];

    __m128i b0 = _mm_add_epi16(a0, a1);
    __m128i b1 = _mm_sub_epi16(a0, a1);
    __m128i b2 = _mm_add_epi16(a2, a3);
    __m128i b3 = _mm_sub_epi16(a2, a3);
    __m128i b4 = _mm_add_epi16(a4, a5);
    __m128i b5 = _mm_sub_epi16(a4, a5);
    __m128i b6 = _mm_add_epi16(a6, a7);
    __m128i b7 = _mm_sub_epi16(a6, a7);

    a0 = _mm_add_epi16(b0, b2);
    a1 = _mm_add_epi16(b1, b3);
    a2 = _mm_sub_epi16(b0, b2);
    a3 = _mm_sub_epi16(b1, b3);
    a4 = _mm_add_epi16(b4, b6);
    a5 = _mm_add_epi16(b5, b7);
    a6 = _mm_sub_epi16(b4, b6);
    a7 = _mm_sub_epi16(b5, b7);

    if (iter == 0) {
        b0 = _mm_add_epi16(a0, a4);
        b7 = _mm_add_epi16(a1, a5);
        b3 = _mm_add_epi16(a2, a6);
        b4 = _mm_add_epi16(a3, a7);
        b2 = _mm_sub_epi16(a0, a4);
        b6 = _mm_sub_epi16(a1, a5);
        b1 = _mm_sub_epi16(a2, a6);
        b5 = _mm_sub_epi16(a3, a7);

        a0 = _mm_unpacklo_epi16(b0, b1);
        a1 = _mm_unpacklo_epi16(b2, b3);
        a2 = _mm_unpackhi_epi16(b0, b1);
        a3 = _mm_unpackhi_epi16(b2, b3);
        a4 = _mm_unpacklo_epi16(b4, b5);
        a5 = _mm_unpacklo_epi16(b6, b7);
        a6 = _mm_unpackhi_epi16(b4, b5);
        a7 = _mm_unpackhi_epi16(b6, b7);

        b0 = _mm_unpacklo_epi32(a0, a1);
        b1 = _mm_unpacklo_epi32(a4, a5);
        b2 = _mm_unpackhi_epi32(a0, a1);
        b3 = _mm_unpackhi_epi32(a4, a5);
        b4 = _mm_unpacklo_epi32(a2, a3);
        b5 = _mm_unpacklo_epi32(a6, a7);
        b6 = _mm_unpackhi_epi32(a2, a3);
        b7 = _mm_unpackhi_epi32(a6, a7);

        in[0] = _mm_unpacklo_epi64(b0, b1);
        in[1] = _mm_unpackhi_epi64(b0, b1);
        in[2] = _mm_unpacklo_epi64(b2, b3);
        in[3] = _mm_unpackhi_epi64(b2, b3);
        in[4] = _mm_unpacklo_epi64(b4, b5);
        in[5] = _mm_unpackhi_epi64(b4, b5);
        in[6] = _mm_unpacklo_epi64(b6, b7);
        in[7] = _mm_unpackhi_epi64(b6, b7);
    } else {
        in[0] = _mm_add_epi16(a0, a4);
        in[7] = _mm_add_epi16(a1, a5);
        in[3] = _mm_add_epi16(a2, a6);
        in[4] = _mm_add_epi16(a3, a7);
        in[2] = _mm_sub_epi16(a0, a4);
        in[6] = _mm_sub_epi16(a1, a5);
        in[1] = _mm_sub_epi16(a2, a6);
        in[5] = _mm_sub_epi16(a3, a7);
    }
}

inline void highbd_hadamard_col8_avx2(__m256i (&in)[8], int iter) {
    __m256i a0 = in[0];
    __m256i a1 = in[1];
    __m256i a2 = in[2];
    __m256i a3 = in[3];
    __m256i a4 = in[4];
    __m256i a5 = in[5];
    __m256i a6 = in[6];
    __m256i a7 = in[7];

    __m256i b0 = _mm256_add_epi32(a0, a1);
    __m256i b1 = _mm256_sub_epi32(a0, a1);
    __m256i b2 = _mm256_add_epi32(a2, a3);
    __m256i b3 = _mm256_sub_epi32(a2, a3);
    __m256i b4 = _mm256_add_epi32(a4, a5);
    __m256i b5 = _mm256_sub_epi32(a4, a5);
    __m256i b6 = _mm256_add_epi32(a6, a7);
    __m256i b7 = _mm256_sub_epi32(a6, a7);

    a0 = _mm256_add_epi32(b0, b2);
    a1 = _mm256_add_epi32(b1, b3);
    a2 = _mm256_sub_epi32(b0, b2);
    a3 = _mm256_sub_epi32(b1, b3);
    a4 = _mm256_add_epi32(b4, b6);
    a5 = _mm256_add_epi32(b5, b7);
    a6 = _mm256_sub_epi32(b4, b6);
    a7 = _mm256_sub_epi32(b5, b7);

    if (iter == 0) {
        b0 = _mm256_add_epi32(a0, a4);
        b7 = _mm256_add_epi32(a1, a5);
        b3 = _mm256_add_epi32(a2, a6);
        b4 = _mm256_add_epi32(a3, a7);
        b2 = _mm256_sub_epi32(a0, a4);
        b6 = _mm256_sub_epi32(a1, a5);
        b1 = _mm256_sub_epi32(a2, a6);
        b5 = _mm256_sub_epi32(a3, a7);

        a0 = _mm256_unpacklo_epi32(b0, b1);
        a1 = _mm256_unpacklo_epi32(b2, b3);
        a2 = _mm256_unpackhi_epi32(b0, b1);
        a3 = _mm256_unpackhi_epi32(b2, b3);
        a4 = _mm256_unpacklo_epi32(b4, b5);
        a5 = _mm256_unpacklo_epi32(b6, b7);
        a6 = _mm256_unpackhi_epi32(b4, b5);
        a7 = _mm256_unpackhi_epi32(b6, b7);

        b0 = _mm256_unpacklo_epi64(a0, a1);
        b1 = _mm256_unpacklo_epi64(a4, a5);
        b2 = _mm256_unpackhi_epi64(a0, a1);
        b3 = _mm256_unpackhi_epi64(a4, a5);
        b4 = _mm256_unpacklo_epi64(a2, a3);
        b5 = _mm256_unpacklo_epi64(a6, a7);
        b6 = _mm256_unpackhi_epi64(a2, a3);
        b7 = _mm256_unpackhi_epi64(a6, a7);

        in[0] = _mm256_permute2x128_si256(b0, b1, 0x20);
        in[1] = _mm256_permute2x128_si256(b0, b1, 0x31);
        in[2] = _mm256_permute2x128_si256(b2, b3, 0x20);
        in[3] = _mm256_permute2x128_si256(b2, b3, 0x31);
        in[4] = _mm256_permute2x128_si256(b4, b5, 0x20);
        in[5] = _mm256_permute2x128_si256(b4, b5, 0x31);
        in[6] = _mm256_permute2x128_si256(b6, b7, 0x20);
        in[7] = _mm256_permute2x128_si256(b6, b7, 0x31);
    } else {
        in[0] = _mm256_add_epi32(a0, a4);
        in[7] = _mm256_add_epi32(a1, a5);
        in[3] = _mm256_add_epi32(a2, a6);
        in[4] = _mm256_add_epi32(a3, a7);
        in[2] = _mm256_sub_epi32(a0, a4);
        in[6] = _mm256_sub_epi32(a1, a5);
        in[1] = _mm256_sub_epi32(a2, a6);
        in[5] = _mm256_sub_epi32(a3, a7);
    }
}

inline void transpose_32bit_8x8_avx2(__m256i const (&in)[8], __m256i (&out)[8]) {
    // Unpack 32 bit elements. Goes from:
    // in[0]: 00 01 02 03  04 05 06 07
    // in[1]: 10 11 12 13  14 15 16 17
    // in[2]: 20 21 22 23  24 25 26 27
    // in[3]: 30 31 32 33  34 35 36 37
    // in[4]: 40 41 42 43  44 45 46 47
    // in[5]: 50 51 52 53  54 55 56 57
    // in[6]: 60 61 62 63  64 65 66 67
    // in[7]: 70 71 72 73  74 75 76 77
    // to:
    // a0:    00 10 01 11  04 14 05 15
    // a1:    20 30 21 31  24 34 25 35
    // a2:    40 50 41 51  44 54 45 55
    // a3:    60 70 61 71  64 74 65 75
    // a4:    02 12 03 13  06 16 07 17
    // a5:    22 32 23 33  26 36 27 37
    // a6:    42 52 43 53  46 56 47 57
    // a7:    62 72 63 73  66 76 67 77
    __m256i const a0 = _mm256_unpacklo_epi32(in[0], in[1]);
    __m256i const a1 = _mm256_unpacklo_epi32(in[2], in[3]);
    __m256i const a2 = _mm256_unpacklo_epi32(in[4], in[5]);
    __m256i const a3 = _mm256_unpacklo_epi32(in[6], in[7]);
    __m256i const a4 = _mm256_unpackhi_epi32(in[0], in[1]);
    __m256i const a5 = _mm256_unpackhi_epi32(in[2], in[3]);
    __m256i const a6 = _mm256_unpackhi_epi32(in[4], in[5]);
    __m256i const a7 = _mm256_unpackhi_epi32(in[6], in[7]);

    // Unpack 64 bit elements resulting in:
    // b0: 00 10 20 30  04 14 24 34
    // b1: 40 50 60 70  44 54 64 74
    // b2: 01 11 21 31  05 15 25 35
    // b3: 41 51 61 71  45 55 65 75
    // b4: 02 12 22 32  06 16 26 36
    // b5: 42 52 62 72  46 56 66 76
    // b6: 03 13 23 33  07 17 27 37
    // b7: 43 53 63 73  47 57 67 77
    __m256i const b0 = _mm256_unpacklo_epi64(a0, a1);
    __m256i const b1 = _mm256_unpacklo_epi64(a2, a3);
    __m256i const b2 = _mm256_unpackhi_epi64(a0, a1);
    __m256i const b3 = _mm256_unpackhi_epi64(a2, a3);
    __m256i const b4 = _mm256_unpacklo_epi64(a4, a5);
    __m256i const b5 = _mm256_unpacklo_epi64(a6, a7);
    __m256i const b6 = _mm256_unpackhi_epi64(a4, a5);
    __m256i const b7 = _mm256_unpackhi_epi64(a6, a7);

    // Unpack 128 bit elements resulting in:
    // out[0]: 00 10 20 30  40 50 60 70
    // out[1]: 01 11 21 31  41 51 61 71
    // out[2]: 02 12 22 32  42 52 62 72
    // out[3]: 03 13 23 33  43 53 63 73
    // out[4]: 04 14 24 34  44 54 64 74
    // out[5]: 05 15 25 35  45 55 65 75
    // out[6]: 06 16 26 36  46 56 66 76
    // out[7]: 07 17 27 37  47 57 67 77
    out[0] = yy_unpacklo_epi128(b0, b1);
    out[1] = yy_unpacklo_epi128(b2, b3);
    out[2] = yy_unpacklo_epi128(b4, b5);
    out[3] = yy_unpacklo_epi128(b6, b7);
    out[4] = yy_unpackhi_epi128(b0, b1);
    out[5] = yy_unpackhi_epi128(b2, b3);
    out[6] = yy_unpackhi_epi128(b4, b5);
    out[7] = yy_unpackhi_epi128(b6, b7);
}

void svt_aom_highbd_hadamard_8x8_avx2(
    int16_t const* src_diff,
    ptrdiff_t src_stride,
    int32_t* coeff
) {
    __m128i src16[8];
    __m256i src32[8];

    src16[0] = xx_loadu_128(src_diff);
    src16[1] = xx_loadu_128(src_diff += src_stride);
    src16[2] = xx_loadu_128(src_diff += src_stride);
    src16[3] = xx_loadu_128(src_diff += src_stride);
    src16[4] = xx_loadu_128(src_diff += src_stride);
    src16[5] = xx_loadu_128(src_diff += src_stride);
    src16[6] = xx_loadu_128(src_diff += src_stride);
    src16[7] = xx_loadu_128(src_diff + src_stride);

    // The first pass wraps at 16 bits as the scalar kernel's does.
    hadamard_col8_sse2(src16, 0);

    src32[0] = _mm256_cvtepi16_epi32(src16[0]);
    src32[1] = _mm256_cvtepi16_epi32(src16[1]);
    src32[2] = _mm256_cvtepi16_epi32(src16[2]);
    src32[3] = _mm256_cvtepi16_epi32(src16[3]);
    src32[4] = _mm256_cvtepi16_epi32(src16[4]);
    src32[5] = _mm256_cvtepi16_epi32(src16[5]);
    src32[6] = _mm256_cvtepi16_epi32(src16[6]);
    src32[7] = _mm256_cvtepi16_epi32(src16[7]);

    highbd_hadamard_col8_avx2(src32, 1);
    // The vectors are the transpose of the scalar order (upstream leaves the order as it is).
    transpose_32bit_8x8_avx2(src32, src32);

    yy_storeu_256(coeff, src32[0]);
    coeff += 8;
    yy_storeu_256(coeff, src32[1]);
    coeff += 8;
    yy_storeu_256(coeff, src32[2]);
    coeff += 8;
    yy_storeu_256(coeff, src32[3]);
    coeff += 8;
    yy_storeu_256(coeff, src32[4]);
    coeff += 8;
    yy_storeu_256(coeff, src32[5]);
    coeff += 8;
    yy_storeu_256(coeff, src32[6]);
    coeff += 8;
    yy_storeu_256(coeff, src32[7]);
}

// The sum of the absolute values of the eight vectors of a tile's coefficients, as 32-bit
// lanes (the order of the vectors does not matter).
inline __m256i hadamard_abs_sum_8x8_avx2(__m256i const (&in)[8]) {
    __m256i const a0 = _mm256_add_epi32(_mm256_abs_epi32(in[0]), _mm256_abs_epi32(in[1]));
    __m256i const a1 = _mm256_add_epi32(_mm256_abs_epi32(in[2]), _mm256_abs_epi32(in[3]));
    __m256i const a2 = _mm256_add_epi32(_mm256_abs_epi32(in[4]), _mm256_abs_epi32(in[5]));
    __m256i const a3 = _mm256_add_epi32(_mm256_abs_epi32(in[6]), _mm256_abs_epi32(in[7]));
    return _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
}

// svt_aom_highbd_hadamard_8x8_avx2 without the transpose and the stores of its result.
template<typename T>
inline void hadamard_tile(T const* src, ptrdiff_t const stride, __m256i (&coeff)[8]) {
    __m128i src16[8];
    for (ptrdiff_t r = 0; r < 8; ++r) {
        src16[r] = xx_loadu_128(src + (r * stride));
    }
    hadamard_col8_sse2(src16, 0);
    for (size_t r = 0; r < 8; ++r) {
        coeff[r] = _mm256_cvtepi16_epi32(src16[r]);
    }
    highbd_hadamard_col8_avx2(coeff, 1);
}

inline __m256i hadamard_satd_8x8_avx2(int16_t const* src_diff, ptrdiff_t const src_stride) {
    __m256i coeff[8];
    hadamard_tile(src_diff, src_stride, coeff);
    return hadamard_abs_sum_8x8_avx2(coeff);
}

// The first column is coeff[0]. Gather the first row from the low lane of each column.
inline __m256i hadamard_first_row(__m256i const (&coeff)[8]) {
    auto const four = [&](int i) {
        __m128i const a = _mm_unpacklo_epi32(
            _mm256_castsi256_si128(coeff[i]),
            _mm256_castsi256_si128(coeff[i + 1])
        );
        __m128i const b = _mm_unpacklo_epi32(
            _mm256_castsi256_si128(coeff[i + 2]),
            _mm256_castsi256_si128(coeff[i + 3])
        );
        return _mm_unpacklo_epi64(a, b);
    };
    return yy_setr_m128i(four(0), four(4));
}

// NOLINTEND(modernize-avoid-c-arrays)

// Three rounds of pairwise sums then differences produce the edge transform in the
// order 0,7,3,4,2,6,1,5. Widen before multiplying by the eight repetitions of the edge.
inline __m256i hadamard_edge(Sample const* edge) {
    __m128i const signs = _mm_setr_epi16(1, -1, 1, -1, 1, -1, 1, -1);
    __m128i v = xx_loadu_128(edge);
    for (int i = 0; i < 3; ++i) {
        v = _mm_hadd_epi16(v, _mm_sign_epi16(v, signs));
    }
    __m128i const order = _mm_setr_epi8(0, 1, 12, 13, 8, 9, 4, 5, 6, 7, 14, 15, 10, 11, 2, 3);
    return _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_shuffle_epi8(v, order)), 3);
}

inline int hadamard_sum_lanes(__m256i v) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
}

int svt_aom_satd_avx2(int32_t const* coeff, int length) {
    __m256i accum = _mm256_setzero_si256();
    int i = 0;

    for (; i + 8 <= length; i += 8, coeff += 8) {
        __m256i const src_line = yy_loadu_256(coeff);
        __m256i const abs = _mm256_abs_epi32(src_line);
        accum = _mm256_add_epi32(accum, abs);
    }
    if (i < length) {
        // The last 1 to 7 values: lanes below `length - i` are loaded, the rest read as zero.
        __m256i const lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i const mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(length - i), lane);
        __m256i const src_line = _mm256_maskload_epi32(coeff, mask);
        accum = _mm256_add_epi32(accum, _mm256_abs_epi32(src_line));
    }

    {
        __m256i const a = _mm256_srli_si256(accum, 8);
        __m256i const b = _mm256_add_epi32(accum, a);
        __m256i const c = _mm256_srli_epi64(b, 32);
        __m256i const d = _mm256_add_epi32(b, c);
        __m128i const accum_128 =
            _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extractf128_si256(d, 1));
        return _mm_cvtsi128_si32(accum_128);
    }
}

} // namespace

void hadamard_8x8(ConstResidualView diff, std::span<Coeff> coeff) {
    svt_aom_highbd_hadamard_8x8_avx2(diff.data, diff.stride, coeff.data());
}

int satd(std::span<Coeff const> coeff) {
    return svt_aom_satd_avx2(coeff.data(), static_cast<int>(coeff.size()));
}

uint32_t min_dc_v_h_satd(
    ConstPlaneView const source,
    Sample const dc,
    std::span<Sample const> const above,
    std::span<Sample const> const left
) {
    auto const change = [](__m256i src, __m256i prediction) {
        return _mm256_sub_epi32(
            _mm256_abs_epi32(_mm256_sub_epi32(src, prediction)),
            _mm256_abs_epi32(src)
        );
    };
    __m256i total = _mm256_setzero_si256();
    __m256i vertical = _mm256_setzero_si256();
    __m256i horizontal = _mm256_setzero_si256();
    int constant = 0;
    for (int y = 0; y < source.height; y += 8) {
        __m256i const column = hadamard_edge(left.data() + y);
        for (int x = 0; x < source.width; x += 8) {
            __m256i const row = hadamard_edge(above.data() + x);
            __m256i coeff[8]; // NOLINT(modernize-avoid-c-arrays)
            hadamard_tile(source.data + (y * source.stride) + x, source.stride, coeff);
            total = _mm256_add_epi32(total, hadamard_abs_sum_8x8_avx2(coeff));
            int const sum = _mm256_cvtsi256_si32(coeff[0]);
            constant += std::abs(sum - (64 * dc)) - sum;
            vertical = _mm256_add_epi32(vertical, change(hadamard_first_row(coeff), row));
            horizontal = _mm256_add_epi32(horizontal, change(coeff[0], column));
        }
    }
    int const best =
        std::min({constant, hadamard_sum_lanes(vertical), hadamard_sum_lanes(horizontal)});
    return static_cast<uint32_t>(hadamard_sum_lanes(total) + best);
}

int64_t hadamard_satd(ConstResidualView const diff) {
    __m256i total = _mm256_setzero_si256();
    for (int y = 0; y < diff.height; y += 8) {
        // A lane of a tile's sum holds at most 2^21, so a row of 32 tiles fits 32 bits.
        __m256i row = _mm256_setzero_si256();
        for (int x = 0; x < diff.width; x += 8) {
            row = _mm256_add_epi32(
                row,
                hadamard_satd_8x8_avx2(diff.data + (y * diff.stride) + x, diff.stride)
            );
        }
        total = _mm256_add_epi64(
            total,
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(row)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256(row, 1))
            )
        );
    }
    __m128i const sum2 =
        _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    return _mm_cvtsi128_si64(_mm_add_epi64(sum2, _mm_srli_si128(sum2, 8)));
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
