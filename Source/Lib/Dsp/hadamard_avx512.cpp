// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_hadamard_avx2.c
// (highbd_hadamard_col8_avx2, svt_aom_highbd_hadamard_8x8_avx2),
// Source/Lib/ASM_SSE2/pic_operators_intrin_sse2.c (hadamard_col8_sse2),
// Source/Lib/ASM_AVX2/convolve_avx2.c (svt_aom_satd_avx2)

// AVX-512 variants of `satd` and `hadamard_satd` (hadamard.cpp is their specification).
//
// SVT-AV1 has no AVX-512 Hadamard. The AVX2 variants (hadamard_avx2.cpp) run
// `hadamard_col8_sse2`, the 16-bit column pass with its 8x8 transpose, on one tile in 128-bit
// registers, and `highbd_hadamard_col8_avx2` on the 32-bit results. Here the same two
// routines run on 512-bit registers: the unpacks of the transpose work on each 128-bit lane,
// so a register holds one row of four tiles side by side, and `hadamard_satd` takes four
// tiles of a row of tiles a step (the last step's lanes past the block are masked loads, and
// zero in, zero out). The second pass widens the two halves of each register to 32 bits.
//
// What the port changes from the AVX2 routines:
// - 512-bit registers (`_mm512_*`) in place of the 128-bit first pass and the 256-bit second;
// - no stores and no transpose of the result: the SATD adds the absolute values of the 32-bit
//   coefficients of every vector, in whichever order the vectors are;
// - `satd` takes the last, partial vector of 16 as a masked load, as `satd` takes any length
//   (the AVX2 variant masks with `maskload`).

#include "Common/sample.hpp"
#include "Dsp/hadamard.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

// The eight vectors of a pass are plain arrays, as upstream's: a vector type as a class
// template argument (std::array) loses its attributes.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// `hadamard_col8_sse2` (iteration 0, with its transpose), on a row of four tiles a register.
inline void hadamard512_col8_16bit(__m512i (&in)[8]) {
    __m512i a0 = in[0];
    __m512i a1 = in[1];
    __m512i a2 = in[2];
    __m512i a3 = in[3];
    __m512i a4 = in[4];
    __m512i a5 = in[5];
    __m512i a6 = in[6];
    __m512i a7 = in[7];

    __m512i b0 = _mm512_add_epi16(a0, a1);
    __m512i b1 = _mm512_sub_epi16(a0, a1);
    __m512i b2 = _mm512_add_epi16(a2, a3);
    __m512i b3 = _mm512_sub_epi16(a2, a3);
    __m512i b4 = _mm512_add_epi16(a4, a5);
    __m512i b5 = _mm512_sub_epi16(a4, a5);
    __m512i b6 = _mm512_add_epi16(a6, a7);
    __m512i b7 = _mm512_sub_epi16(a6, a7);

    a0 = _mm512_add_epi16(b0, b2);
    a1 = _mm512_add_epi16(b1, b3);
    a2 = _mm512_sub_epi16(b0, b2);
    a3 = _mm512_sub_epi16(b1, b3);
    a4 = _mm512_add_epi16(b4, b6);
    a5 = _mm512_add_epi16(b5, b7);
    a6 = _mm512_sub_epi16(b4, b6);
    a7 = _mm512_sub_epi16(b5, b7);

    b0 = _mm512_add_epi16(a0, a4);
    b7 = _mm512_add_epi16(a1, a5);
    b3 = _mm512_add_epi16(a2, a6);
    b4 = _mm512_add_epi16(a3, a7);
    b2 = _mm512_sub_epi16(a0, a4);
    b6 = _mm512_sub_epi16(a1, a5);
    b1 = _mm512_sub_epi16(a2, a6);
    b5 = _mm512_sub_epi16(a3, a7);

    a0 = _mm512_unpacklo_epi16(b0, b1);
    a1 = _mm512_unpacklo_epi16(b2, b3);
    a2 = _mm512_unpackhi_epi16(b0, b1);
    a3 = _mm512_unpackhi_epi16(b2, b3);
    a4 = _mm512_unpacklo_epi16(b4, b5);
    a5 = _mm512_unpacklo_epi16(b6, b7);
    a6 = _mm512_unpackhi_epi16(b4, b5);
    a7 = _mm512_unpackhi_epi16(b6, b7);

    b0 = _mm512_unpacklo_epi32(a0, a1);
    b1 = _mm512_unpacklo_epi32(a4, a5);
    b2 = _mm512_unpackhi_epi32(a0, a1);
    b3 = _mm512_unpackhi_epi32(a4, a5);
    b4 = _mm512_unpacklo_epi32(a2, a3);
    b5 = _mm512_unpacklo_epi32(a6, a7);
    b6 = _mm512_unpackhi_epi32(a2, a3);
    b7 = _mm512_unpackhi_epi32(a6, a7);

    in[0] = _mm512_unpacklo_epi64(b0, b1);
    in[1] = _mm512_unpackhi_epi64(b0, b1);
    in[2] = _mm512_unpacklo_epi64(b2, b3);
    in[3] = _mm512_unpackhi_epi64(b2, b3);
    in[4] = _mm512_unpacklo_epi64(b4, b5);
    in[5] = _mm512_unpackhi_epi64(b4, b5);
    in[6] = _mm512_unpacklo_epi64(b6, b7);
    in[7] = _mm512_unpackhi_epi64(b6, b7);
}

// `highbd_hadamard_col8_avx2` (iteration 1), on 16 lanes of 32 bits.
inline void hadamard512_col8_32bit(__m512i (&in)[8]) {
    __m512i a0 = in[0];
    __m512i a1 = in[1];
    __m512i a2 = in[2];
    __m512i a3 = in[3];
    __m512i a4 = in[4];
    __m512i a5 = in[5];
    __m512i a6 = in[6];
    __m512i a7 = in[7];

    __m512i b0 = _mm512_add_epi32(a0, a1);
    __m512i b1 = _mm512_sub_epi32(a0, a1);
    __m512i b2 = _mm512_add_epi32(a2, a3);
    __m512i b3 = _mm512_sub_epi32(a2, a3);
    __m512i b4 = _mm512_add_epi32(a4, a5);
    __m512i b5 = _mm512_sub_epi32(a4, a5);
    __m512i b6 = _mm512_add_epi32(a6, a7);
    __m512i b7 = _mm512_sub_epi32(a6, a7);

    a0 = _mm512_add_epi32(b0, b2);
    a1 = _mm512_add_epi32(b1, b3);
    a2 = _mm512_sub_epi32(b0, b2);
    a3 = _mm512_sub_epi32(b1, b3);
    a4 = _mm512_add_epi32(b4, b6);
    a5 = _mm512_add_epi32(b5, b7);
    a6 = _mm512_sub_epi32(b4, b6);
    a7 = _mm512_sub_epi32(b5, b7);

    in[0] = _mm512_add_epi32(a0, a4);
    in[7] = _mm512_add_epi32(a1, a5);
    in[3] = _mm512_add_epi32(a2, a6);
    in[4] = _mm512_add_epi32(a3, a7);
    in[2] = _mm512_sub_epi32(a0, a4);
    in[6] = _mm512_sub_epi32(a1, a5);
    in[1] = _mm512_sub_epi32(a2, a6);
    in[5] = _mm512_sub_epi32(a3, a7);
}

// The sum of the absolute values of the eight vectors, as 32-bit lanes.
inline __m512i hadamard512_abs_sum(__m512i const (&in)[8]) {
    __m512i const a0 = _mm512_add_epi32(_mm512_abs_epi32(in[0]), _mm512_abs_epi32(in[1]));
    __m512i const a1 = _mm512_add_epi32(_mm512_abs_epi32(in[2]), _mm512_abs_epi32(in[3]));
    __m512i const a2 = _mm512_add_epi32(_mm512_abs_epi32(in[4]), _mm512_abs_epi32(in[5]));
    __m512i const a3 = _mm512_add_epi32(_mm512_abs_epi32(in[6]), _mm512_abs_epi32(in[7]));
    return _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
}

// The SATD of the tiles of up to four, as 32-bit lanes: `tiles` of them (1 to 4) start at
// `src_diff`, one after the other, and the lanes of the tiles past them are zero.
inline __m512i hadamard512_satd_tiles(
    int16_t const* const src_diff,
    ptrdiff_t const src_stride,
    int const tiles
) {
    __m512i src16[8];
    for (ptrdiff_t r = 0; r < 8; ++r) {
        src16[r] = zz_loadu_mask_16(src_diff + (r * src_stride), static_cast<size_t>(tiles) * 8);
    }
    hadamard512_col8_16bit(src16);
    // Tiles 0 and 1 are the low 256 bits of a register, tiles 2 and 3 the high.
    __m512i low[8];
    for (size_t r = 0; r < 8; ++r) {
        low[r] = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(src16[r]));
    }
    hadamard512_col8_32bit(low);
    __m512i sum = hadamard512_abs_sum(low);
    if (tiles > 2) {
        __m512i high[8];
        for (size_t r = 0; r < 8; ++r) {
            high[r] = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(src16[r], 1));
        }
        hadamard512_col8_32bit(high);
        sum = _mm512_add_epi32(sum, hadamard512_abs_sum(high));
    }
    return sum;
}

// NOLINTEND(modernize-avoid-c-arrays)

} // namespace

int satd(std::span<Coeff const> const coeff) {
    auto const length = static_cast<ptrdiff_t>(coeff.size());
    __m512i accum = _mm512_setzero_si512();
    ptrdiff_t i = 0;
    for (; i + 16 <= length; i += 16) {
        accum = _mm512_add_epi32(accum, _mm512_abs_epi32(zz_loadu_512(coeff.data() + i)));
    }
    if (i < length) {
        // The last 1 to 15 values: the lanes below `length - i` are loaded, the rest are zero.
        __m512i const tail = _mm512_maskz_loadu_epi32(
            lanes_mask_32(static_cast<size_t>(length - i)),
            coeff.data() + i
        );
        accum = _mm512_add_epi32(accum, _mm512_abs_epi32(tail));
    }
    return _mm512_reduce_add_epi32(accum);
}

int64_t hadamard_satd(ConstResidualView const diff) {
    __m512i total = _mm512_setzero_si512();
    for (int y = 0; y < diff.height; y += 8) {
        // A lane of a tile's sum holds at most 2^21 and a lane takes at most 8 steps of a row
        // of 32 tiles, so a row fits 32 bits.
        __m512i row = _mm512_setzero_si512();
        for (int x = 0; x < diff.width; x += 32) {
            int const tiles = std::min(4, (diff.width - x) / 8);
            row = _mm512_add_epi32(
                row,
                hadamard512_satd_tiles(diff.data + (y * diff.stride) + x, diff.stride, tiles)
            );
        }
        total = _mm512_add_epi64(
            total,
            _mm512_add_epi64(
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(row)),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(row, 1))
            )
        );
    }
    return _mm512_reduce_add_epi64(total);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
