// Copyright (c) 2019, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX2/transpose_avx2.h (transpose_32bit_8x8_avx2)
// Derived from avm: av2/encoder/x86/highbd_fwd_txfm_avx2.c (transpose_store_8x4_avx2),
// av2/common/x86/highbd_inv_txfm_avx2.c (transpose_load_4x8_avx2, transpose_load_8x4_sse4)
//
// What the AVX-512 transforms (`forward_avx512.cpp`, `inverse_avx512.cpp`) share: the 32-bit
// lane arithmetic of `transform_avx2.hpp` on two register types, `__m512i` (sixteen lines of a
// pass) and `__m256i` (eight lines, for a block side of 8), and the transposes between the
// passes. A pass whose side is 4 is not here: those blocks run the AVX2 variant. Include it
// only from a file built with the AVX-512 flags (Source/Lib/meson.build); it repeats the
// helpers of the AVX2 header in this level's namespace, because that header included here
// would emit its inline functions, compiled for AVX-512, under the AVX2 level's names.
//
// What changes from the AVX2 header: the 512-bit overloads, the 16x16 transpose (four stages
// of unpacks and 128-bit shuffles), the 64-bit scaling of 2:1 rectangles with one masked
// shuffle in place of the shift and the blend, and the 8-value transposes of a 512-bit
// register, which run on its two 256-bit halves.

#pragma once

#include "Common/tx_size.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512::txfm {

// The geometry of a transform size and the 1D kernels of a transform type, in tables of the
// including file (see `avx2::txfm::block_shapes`).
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
inline constexpr bool is_zmm = sizeof(R) == sizeof(__m512i);

// Number of 32-bit lanes of a register type.
template<class R>
inline constexpr int lane_count = is_zmm<R> ? 16 : 8;

template<class R>
[[nodiscard]] inline R splat(int const value) {
    if constexpr (is_zmm<R>) {
        return _mm512_set1_epi32(value);
    } else {
        return _mm256_set1_epi32(value);
    }
}

[[nodiscard]] inline __m512i add(__m512i const a, __m512i const b) {
    return _mm512_add_epi32(a, b);
}

[[nodiscard]] inline __m256i add(__m256i const a, __m256i const b) {
    return _mm256_add_epi32(a, b);
}

[[nodiscard]] inline __m512i sub(__m512i const a, __m512i const b) {
    return _mm512_sub_epi32(a, b);
}

[[nodiscard]] inline __m256i sub(__m256i const a, __m256i const b) {
    return _mm256_sub_epi32(a, b);
}

// Low 32 bits of each product.
[[nodiscard]] inline __m512i mul(__m512i const a, __m512i const b) {
    return _mm512_mullo_epi32(a, b);
}

[[nodiscard]] inline __m256i mul(__m256i const a, __m256i const b) {
    return _mm256_mullo_epi32(a, b);
}

template<class R>
[[nodiscard]] inline R mul_by(R const a, int const constant) {
    return mul(a, splat<R>(constant));
}

[[nodiscard]] inline __m512i shift_left(__m512i const a, int const count) {
    return _mm512_slli_epi32(a, static_cast<unsigned>(count));
}

[[nodiscard]] inline __m256i shift_left(__m256i const a, int const count) {
    return _mm256_slli_epi32(a, count);
}

// Arithmetic shift.
[[nodiscard]] inline __m512i shift_right(__m512i const a, int const count) {
    return _mm512_srai_epi32(a, static_cast<unsigned>(count));
}

[[nodiscard]] inline __m256i shift_right(__m256i const a, int const count) {
    return _mm256_srai_epi32(a, count);
}

[[nodiscard]] inline __m512i min(__m512i const a, __m512i const b) {
    return _mm512_min_epi32(a, b);
}

[[nodiscard]] inline __m256i min(__m256i const a, __m256i const b) {
    return _mm256_min_epi32(a, b);
}

[[nodiscard]] inline __m512i max(__m512i const a, __m512i const b) {
    return _mm512_max_epi32(a, b);
}

[[nodiscard]] inline __m256i max(__m256i const a, __m256i const b) {
    return _mm256_max_epi32(a, b);
}

// Two 16-bit values in each 32-bit lane, `low` below and `high` above: the operand of
// `madd_pair`. Both must fit 16 bits (the high half of `low` is dropped).
[[nodiscard]] inline __m512i pack_pair(__m512i const low, __m512i const high) {
    return _mm512_mask_blend_epi16(0xAAAAAAAAU, low, _mm512_slli_epi32(high, 16));
}

[[nodiscard]] inline __m256i pack_pair(__m256i const low, __m256i const high) {
    return _mm256_mask_blend_epi16(0xAAAAU, low, _mm256_slli_epi32(high, 16));
}

// The two 16-bit constants of a `madd_pair` as one 32-bit lane.
[[nodiscard]] constexpr int pair_constant(int const low, int const high) {
    return static_cast<int>(
        (static_cast<uint32_t>(high) << 16) | (static_cast<uint32_t>(low) & 0xFFFFU)
    );
}

// `pair.low * low + pair.high * high` in each lane, exactly (`vpmaddwd`).
[[nodiscard]] inline __m512i madd_pair(__m512i const pair, int const low, int const high) {
    return _mm512_madd_epi16(pair, _mm512_set1_epi32(pair_constant(low, high)));
}

[[nodiscard]] inline __m256i madd_pair(__m256i const pair, int const low, int const high) {
    return _mm256_madd_epi16(pair, _mm256_set1_epi32(pair_constant(low, high)));
}

// (value * scale + rounding) >> bits with a 64-bit product, as the scalar kernels' scaling of
// 2:1 rectangles: a value near the limit of `int` times a 13-bit scale overflows 32 bits. The
// result is what the scalar kernel stores as an `int`, so it fits 32 bits and the low half of
// each logical 64-bit shift is the arithmetic result. The odd lanes' results move to their
// place with the masked shuffle that also merges the even lanes (`vpshufd` under a mask).
[[nodiscard]] inline __m512i scale_round_shift(
    __m512i const value,
    int const scale,
    int const rounding,
    int const bits
) {
    __m512i const factor = _mm512_set1_epi64(scale);
    __m512i const offset = _mm512_set1_epi64(rounding);
    auto const shift = static_cast<unsigned>(bits);
    __m512i const even =
        _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(value, factor), offset), shift);
    __m512i const odd = _mm512_srli_epi64(
        _mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64(value, 32), factor), offset),
        shift
    );
    return _mm512_mask_shuffle_epi32(even, static_cast<__mmask16>(0xAAAA), odd, _MM_PERM_CCAA);
}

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
    return _mm256_mask_shuffle_epi32(even, static_cast<__mmask8>(0xAA), odd, _MM_PERM_CCAA);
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

    out[0] = _mm256_permute2x128_si256(b0, b1, 0x20);
    out[1] = _mm256_permute2x128_si256(b2, b3, 0x20);
    out[2] = _mm256_permute2x128_si256(b4, b5, 0x20);
    out[3] = _mm256_permute2x128_si256(b6, b7, 0x20);
    out[4] = _mm256_permute2x128_si256(b0, b1, 0x31);
    out[5] = _mm256_permute2x128_si256(b2, b3, 0x31);
    out[6] = _mm256_permute2x128_si256(b4, b5, 0x31);
    out[7] = _mm256_permute2x128_si256(b6, b7, 0x31);
}

// out[c] lane r = in[r] lane c for sixteen registers of sixteen lanes: the 8x8 transpose's
// unpacks of 32 and 64 bits inside each 128-bit lane (a 4x4 transpose of every lane), then two
// stages of 128-bit shuffles that gather the four lanes of a column.
inline void transpose_16x16(__m512i const* const in, __m512i* const out) {
    __m512i a[16];
    for (size_t i = 0; i < 16; i += 2) {
        a[i] = _mm512_unpacklo_epi32(in[i], in[i + 1]);
        a[i + 1] = _mm512_unpackhi_epi32(in[i], in[i + 1]);
    }
    // b[4 g + c] holds, in each 128-bit lane j, column 4 j + c of rows 4 g to 4 g + 3.
    __m512i b[16];
    for (size_t g = 0; g < 16; g += 4) {
        b[g] = _mm512_unpacklo_epi64(a[g], a[g + 2]);
        b[g + 1] = _mm512_unpackhi_epi64(a[g], a[g + 2]);
        b[g + 2] = _mm512_unpacklo_epi64(a[g + 1], a[g + 3]);
        b[g + 3] = _mm512_unpackhi_epi64(a[g + 1], a[g + 3]);
    }
    for (size_t c = 0; c < 4; ++c) {
        // Lanes 0 and 2 (0x88) or 1 and 3 (0xDD) of each of two registers.
        __m512i const u0 = _mm512_shuffle_i32x4(b[c], b[4 + c], 0x88);
        __m512i const v0 = _mm512_shuffle_i32x4(b[c], b[4 + c], 0xDD);
        __m512i const u1 = _mm512_shuffle_i32x4(b[8 + c], b[12 + c], 0x88);
        __m512i const v1 = _mm512_shuffle_i32x4(b[8 + c], b[12 + c], 0xDD);
        out[c] = _mm512_shuffle_i32x4(u0, u1, 0x88);
        out[8 + c] = _mm512_shuffle_i32x4(u0, u1, 0xDD);
        out[4 + c] = _mm512_shuffle_i32x4(v0, v1, 0x88);
        out[12 + c] = _mm512_shuffle_i32x4(v0, v1, 0xDD);
    }
}

// Loads `lane_count<R>` vectors of `count` consecutive values, `stride` values apart, so that
// out[k] holds value k of each vector, one per lane. `count` is a multiple of 8, and of 16 for
// sixteen lanes unless it is 8.
template<class R, size_t count>
inline void load_transposed(int const* const src, ptrdiff_t const stride, R* const out) {
    if constexpr (is_zmm<R>) {
        if constexpr (count == 8) {
            // Two blocks of eight vectors of eight values.
            __m256i low[8];
            __m256i high[8];
            for (ptrdiff_t r = 0; r < 8; ++r) {
                low[r] = yy_loadu_256(src + (r * stride));
                high[r] = yy_loadu_256(src + ((r + 8) * stride));
            }
            __m256i low_t[8];
            __m256i high_t[8];
            transpose_8x8(low, low_t);
            transpose_8x8(high, high_t);
            for (size_t k = 0; k < 8; ++k) {
                out[k] = _mm512_inserti64x4(_mm512_castsi256_si512(low_t[k]), high_t[k], 1);
            }
        } else {
            static_assert(count % 16 == 0);
            for (size_t k = 0; k < count; k += 16) {
                __m512i a[16];
                for (ptrdiff_t r = 0; r < 16; ++r) {
                    a[r] = zz_loadu_512(src + (r * stride) + k);
                }
                transpose_16x16(a, out + k);
            }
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
}

// The reverse: lane r of in[k] goes to dst[r * stride + k].
template<class R, size_t count>
inline void store_transposed(R const* const in, int* const dst, ptrdiff_t const stride) {
    if constexpr (is_zmm<R>) {
        if constexpr (count == 8) {
            __m256i low[8];
            __m256i high[8];
            for (size_t k = 0; k < 8; ++k) {
                low[k] = _mm512_castsi512_si256(in[k]);
                high[k] = _mm512_extracti64x4_epi64(in[k], 1);
            }
            __m256i low_t[8];
            __m256i high_t[8];
            transpose_8x8(low, low_t);
            transpose_8x8(high, high_t);
            for (ptrdiff_t r = 0; r < 8; ++r) {
                yy_storeu_256(dst + (r * stride), low_t[r]);
                yy_storeu_256(dst + ((r + 8) * stride), high_t[r]);
            }
        } else {
            static_assert(count % 16 == 0);
            for (size_t k = 0; k < count; k += 16) {
                __m512i t[16];
                transpose_16x16(in + k, t);
                for (ptrdiff_t r = 0; r < 16; ++r) {
                    zz_storeu_512(dst + (r * stride) + k, t[r]);
                }
            }
        }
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
}

} // namespace nyav2::avx512::txfm

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
