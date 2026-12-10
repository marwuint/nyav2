// Copyright (c) 2019, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX2/transpose_avx2.h (transpose_32bit_8x8_avx2)
// Derived from avm: av2/encoder/x86/highbd_fwd_txfm_avx2.c (transpose_store_8x4_avx2),
// av2/common/x86/highbd_inv_txfm_avx2.c (transpose_load_4x8_avx2, transpose_load_8x4_sse4)
//
// What the AVX2 transforms (`forward_avx2.cpp`, `inverse_avx2.cpp`) share: 32-bit lane
// arithmetic on one register type (`__m256i`, eight lines at a time, or `__m128i`, four lines
// for the 4-wide and 4-high blocks), and the transposes between the passes. Include it only
// from a file built with the AVX2 flags (Source/Lib/meson.build).
//
// The transforms here are exact integer matrix products, so the order of the sums is free: the
// variants use the even/odd split of the scalar kernels but every sum is the scalar's value.
// What changes from upstream: the transposes are templates over the register type and the
// number of vectors, where upstream has one function per shape.

#pragma once

#include "Common/tx_size.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2::txfm {

// The geometry of a transform size and the 1D kernels of a transform type, in tables of the
// including file. The tables of Common/tx_size.hpp are `inline` variables: indexing them at
// run time would emit a copy of them into the AVX2 library, outside `nyav2::avx2` (see
// `simd_symbols_avx2`), so a variant reads these, which are built at compile time.
struct BlockShape {
    int width;
    int height;
    int coded_width;
    int coded_height;
    // 2:1 rectangles: an odd log2 area.
    bool odd_log2_area;
};

constexpr std::array<BlockShape, tx_size_count> block_shapes = [] {
    std::array<BlockShape, tx_size_count> shapes{};
    for (size_t i = 0; i < tx_size_count; ++i) {
        auto const size = static_cast<TxSize>(i);
        shapes[i] = {
            .width = tx_width(size),
            .height = tx_height(size),
            .coded_width = coded_tx_width(size),
            .coded_height = coded_tx_height(size),
            .odd_log2_area = (tx_width_log2(size) + tx_height_log2(size)) % 2 != 0,
        };
    }
    return shapes;
}();

constexpr std::array<TxType1d, tx_type_count> vertical_kernels = [] {
    std::array<TxType1d, tx_type_count> kernels{};
    for (size_t i = 0; i < tx_type_count; ++i) {
        kernels[i] = vertical_kernel(static_cast<TxType>(i));
    }
    return kernels;
}();

constexpr std::array<TxType1d, tx_type_count> horizontal_kernels = [] {
    std::array<TxType1d, tx_type_count> kernels{};
    for (size_t i = 0; i < tx_type_count; ++i) {
        kernels[i] = horizontal_kernel(static_cast<TxType>(i));
    }
    return kernels;
}();

template<class R>
inline constexpr bool is_wide = sizeof(R) == sizeof(__m256i);

// Number of 32-bit lanes of a register type.
template<class R>
inline constexpr int lane_count = is_wide<R> ? 8 : 4;

template<class R>
[[nodiscard]] inline R splat(int const value) {
    if constexpr (is_wide<R>) {
        return _mm256_set1_epi32(value);
    } else {
        return _mm_set1_epi32(value);
    }
}

[[nodiscard]] inline __m256i add(__m256i const a, __m256i const b) {
    return _mm256_add_epi32(a, b);
}

[[nodiscard]] inline __m128i add(__m128i const a, __m128i const b) {
    return _mm_add_epi32(a, b);
}

[[nodiscard]] inline __m256i sub(__m256i const a, __m256i const b) {
    return _mm256_sub_epi32(a, b);
}

[[nodiscard]] inline __m128i sub(__m128i const a, __m128i const b) {
    return _mm_sub_epi32(a, b);
}

// Low 32 bits of each product.
[[nodiscard]] inline __m256i mul(__m256i const a, __m256i const b) {
    return _mm256_mullo_epi32(a, b);
}

[[nodiscard]] inline __m128i mul(__m128i const a, __m128i const b) {
    return _mm_mullo_epi32(a, b);
}

template<class R>
[[nodiscard]] inline R mul_by(R const a, int const constant) {
    return mul(a, splat<R>(constant));
}

[[nodiscard]] inline __m256i shift_left(__m256i const a, int const count) {
    return _mm256_slli_epi32(a, count);
}

[[nodiscard]] inline __m128i shift_left(__m128i const a, int const count) {
    return _mm_slli_epi32(a, count);
}

// Arithmetic shift.
[[nodiscard]] inline __m256i shift_right(__m256i const a, int const count) {
    return _mm256_srai_epi32(a, count);
}

[[nodiscard]] inline __m128i shift_right(__m128i const a, int const count) {
    return _mm_srai_epi32(a, count);
}

[[nodiscard]] inline __m256i min(__m256i const a, __m256i const b) {
    return _mm256_min_epi32(a, b);
}

[[nodiscard]] inline __m128i min(__m128i const a, __m128i const b) {
    return _mm_min_epi32(a, b);
}

[[nodiscard]] inline __m256i max(__m256i const a, __m256i const b) {
    return _mm256_max_epi32(a, b);
}

[[nodiscard]] inline __m128i max(__m128i const a, __m128i const b) {
    return _mm_max_epi32(a, b);
}

// (value * scale + rounding) >> bits with a 64-bit product, as the scalar kernels' scaling of
// 2:1 rectangles: a value near the limit of `int` times a 13-bit scale overflows 32 bits. The
// result is what the scalar kernel stores as an `int`, so it fits 32 bits and the low half of
// each logical 64-bit shift is the arithmetic result.
[[nodiscard]] inline __m256i scale_round_shift(
    __m256i const value,
    int const scale,
    int const rounding,
    int const bits
) {
    __m256i const factor = _mm256_set1_epi64x(scale);
    __m256i const offset = _mm256_set1_epi64x(rounding);
    __m256i const even =
        _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(value, factor), offset), bits);
    __m256i const odd = _mm256_srli_epi64(
        _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(value, 32), factor), offset),
        bits
    );
    return _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA);
}

[[nodiscard]] inline __m128i scale_round_shift(
    __m128i const value,
    int const scale,
    int const rounding,
    int const bits
) {
    __m128i const factor = _mm_set1_epi64x(scale);
    __m128i const offset = _mm_set1_epi64x(rounding);
    __m128i const even = _mm_srli_epi64(_mm_add_epi64(_mm_mul_epi32(value, factor), offset), bits);
    __m128i const odd = _mm_srli_epi64(
        _mm_add_epi64(_mm_mul_epi32(_mm_srli_epi64(value, 32), factor), offset),
        bits
    );
    return _mm_blend_epi16(even, _mm_slli_epi64(odd, 32), 0xCC);
}

// Upstream `transpose_32bit_8x8_avx2`: out[c] lane r = in[r] lane c.
inline void transpose_8x8(__m256i const* const in, __m256i* const out) {
    __m256i const a0 = _mm256_unpacklo_epi32(in[0], in[1]);
    __m256i const a1 = _mm256_unpacklo_epi32(in[2], in[3]);
    __m256i const a2 = _mm256_unpacklo_epi32(in[4], in[5]);
    __m256i const a3 = _mm256_unpacklo_epi32(in[6], in[7]);
    __m256i const a4 = _mm256_unpackhi_epi32(in[0], in[1]);
    __m256i const a5 = _mm256_unpackhi_epi32(in[2], in[3]);
    __m256i const a6 = _mm256_unpackhi_epi32(in[4], in[5]);
    __m256i const a7 = _mm256_unpackhi_epi32(in[6], in[7]);

    __m256i const b0 = _mm256_unpacklo_epi64(a0, a1);
    __m256i const b1 = _mm256_unpacklo_epi64(a2, a3);
    __m256i const b2 = _mm256_unpackhi_epi64(a0, a1);
    __m256i const b3 = _mm256_unpackhi_epi64(a2, a3);
    __m256i const b4 = _mm256_unpacklo_epi64(a4, a5);
    __m256i const b5 = _mm256_unpacklo_epi64(a6, a7);
    __m256i const b6 = _mm256_unpackhi_epi64(a4, a5);
    __m256i const b7 = _mm256_unpackhi_epi64(a6, a7);

    out[0] = yy_unpacklo_epi128(b0, b1);
    out[1] = yy_unpacklo_epi128(b2, b3);
    out[2] = yy_unpacklo_epi128(b4, b5);
    out[3] = yy_unpacklo_epi128(b6, b7);
    out[4] = yy_unpackhi_epi128(b0, b1);
    out[5] = yy_unpackhi_epi128(b2, b3);
    out[6] = yy_unpackhi_epi128(b4, b5);
    out[7] = yy_unpackhi_epi128(b6, b7);
}

// out[c] lane r = in[r] lane c for four registers of four lanes.
inline void transpose_4x4(__m128i const* const in, __m128i* const out) {
    __m128i const t0 = _mm_unpacklo_epi32(in[0], in[1]);
    __m128i const t1 = _mm_unpackhi_epi32(in[0], in[1]);
    __m128i const t2 = _mm_unpacklo_epi32(in[2], in[3]);
    __m128i const t3 = _mm_unpackhi_epi32(in[2], in[3]);
    out[0] = _mm_unpacklo_epi64(t0, t2);
    out[1] = _mm_unpackhi_epi64(t0, t2);
    out[2] = _mm_unpacklo_epi64(t1, t3);
    out[3] = _mm_unpackhi_epi64(t1, t3);
}

// Loads `lane_count<R>` vectors of `count` consecutive values, `stride` values apart, so that
// out[k] holds value k of each vector, one per lane. `count` is a multiple of 4, and of 8 for
// eight lanes unless it is 4.
template<class R, size_t count>
inline void load_transposed(int const* const src, ptrdiff_t const stride, R* const out) {
    if constexpr (is_wide<R>) {
        if constexpr (count == 4) {
            // Upstream `transpose_load_4x8_avx2`.
            __m128i a[8];
            for (ptrdiff_t r = 0; r < 8; ++r) {
                a[r] = xx_loadu_128(src + (r * stride));
            }
            __m128i low[4];
            __m128i high[4];
            transpose_4x4(a, low);
            transpose_4x4(a + 4, high);
            for (size_t k = 0; k < 4; ++k) {
                out[k] = yy_set_m128i(high[k], low[k]);
            }
        } else {
            static_assert(count % 8 == 0);
            for (size_t k = 0; k < count; k += 8) {
                __m256i a[8];
                for (ptrdiff_t r = 0; r < 8; ++r) {
                    a[r] = yy_loadu_256(src + (r * stride) + k);
                }
                transpose_8x8(a, out + k);
            }
        }
    } else {
        static_assert(count % 4 == 0);
        for (size_t k = 0; k < count; k += 4) {
            __m128i a[4];
            for (ptrdiff_t r = 0; r < 4; ++r) {
                a[r] = xx_loadu_128(src + (r * stride) + k);
            }
            transpose_4x4(a, out + k);
        }
    }
}

// The reverse: lane r of in[k] goes to dst[r * stride + k].
template<class R, size_t count>
inline void store_transposed(R const* const in, int* const dst, ptrdiff_t const stride) {
    if constexpr (is_wide<R>) {
        if constexpr (count == 4) {
            // Upstream `transpose_store_8x4_avx2`.
            __m256i const t0 = _mm256_unpacklo_epi32(in[0], in[1]);
            __m256i const t1 = _mm256_unpackhi_epi32(in[0], in[1]);
            __m256i const t2 = _mm256_unpacklo_epi32(in[2], in[3]);
            __m256i const t3 = _mm256_unpackhi_epi32(in[2], in[3]);
            __m256i const u0 = _mm256_unpacklo_epi64(t0, t2);
            __m256i const u1 = _mm256_unpackhi_epi64(t0, t2);
            __m256i const u2 = _mm256_unpacklo_epi64(t1, t3);
            __m256i const u3 = _mm256_unpackhi_epi64(t1, t3);
            xx_storeu_128(dst + (0 * stride), _mm256_castsi256_si128(u0));
            xx_storeu_128(dst + (1 * stride), _mm256_castsi256_si128(u1));
            xx_storeu_128(dst + (2 * stride), _mm256_castsi256_si128(u2));
            xx_storeu_128(dst + (3 * stride), _mm256_castsi256_si128(u3));
            xx_storeu_128(dst + (4 * stride), _mm256_extracti128_si256(u0, 1));
            xx_storeu_128(dst + (5 * stride), _mm256_extracti128_si256(u1, 1));
            xx_storeu_128(dst + (6 * stride), _mm256_extracti128_si256(u2, 1));
            xx_storeu_128(dst + (7 * stride), _mm256_extracti128_si256(u3, 1));
        } else {
            static_assert(count % 8 == 0);
            for (size_t k = 0; k < count; k += 8) {
                __m256i t[8];
                transpose_8x8(in + k, t);
                for (ptrdiff_t r = 0; r < 8; ++r) {
                    yy_storeu_256(dst + (r * stride) + k, t[r]);
                }
            }
        }
    } else {
        static_assert(count % 4 == 0);
        for (size_t k = 0; k < count; k += 4) {
            __m128i t[4];
            transpose_4x4(in + k, t);
            for (ptrdiff_t r = 0; r < 4; ++r) {
                xx_storeu_128(dst + (r * stride) + k, t[r]);
            }
        }
    }
}

} // namespace nyav2::avx2::txfm

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
