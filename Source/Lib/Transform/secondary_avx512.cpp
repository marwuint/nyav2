// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/x86/highbd_fwd_txfm_avx2.c (fwd_stxfm_avx2,
// fwd_stxfm_transpose_8x8_avx2, round_power_of_two_signed_avx2), av2/common/x86/
// highbd_inv_txfm_avx2.c (inv_stxfm_avx2)
//
// AVX-512 variants of the secondary transform kernels (secondary.cpp is their specification):
// secondary_avx2.cpp on 512-bit registers, which has the changes from AVM that both share (the
// kernels as one table of 16-bit entries widened on load, the forward kernel in groups of eight
// outputs, the inverse as a loop over the inputs with the accumulators in registers). SVT-AV1
// has no such transform. What the widening changes:
// - A row of the forward kernel is 16 or 48 entries, which is one or three registers of sixteen
//   lanes: the products and sums of a row take half the instructions, and the sixteen lanes of
//   its sum fold to eight (two halves added) before the transposes of the AVX2 variant, which
//   run on 256-bit registers.
// - The inverse keeps 16 or 48 output lanes in one or three registers.

#include "Common/sample.hpp"
#include "Transform/secondary.hpp"
#include "Transform/transform_avx512.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

// The implementation sits in the family namespace of `transform_avx512.hpp`, in its anonymous
// namespace: a name here cannot meet one of another variant file (the lint builds them as one
// translation unit).
namespace nyav2::avx512::txfm {

namespace {

namespace stx {

constexpr int kernel_shift = 7;

// Sixteen 16-bit kernel entries as 32-bit lanes.
[[nodiscard]] __m512i load_kernel(int16_t const* const entries) {
    return _mm512_cvtepi16_epi32(yy_loadu_256(entries));
}

// Upstream `round_power_of_two_signed_avx2` (round half away from zero) and the clamp to a
// signed range of bd + 8 bits.
[[nodiscard]] __m256i round_signed_clamp(
    __m256i const value,
    __m256i const low,
    __m256i const high
) {
    __m256i const bias = _mm256_set1_epi32((1 << kernel_shift) >> 1);
    __m256i const sign = _mm256_srai_epi32(value, 31);
    __m256i const rounded =
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(value, bias), sign), kernel_shift);
    return min(max(rounded, low), high);
}

[[nodiscard]] __m512i round_signed_clamp(
    __m512i const value,
    __m512i const low,
    __m512i const high
) {
    __m512i const bias = _mm512_set1_epi32((1 << kernel_shift) >> 1);
    __m512i const sign = _mm512_srai_epi32(value, 31);
    __m512i const rounded =
        _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(value, bias), sign), kernel_shift);
    return min(max(rounded, low), high);
}

// Output `j` is the input dotted with row `j` of the kernel: eight rows at a time, each
// accumulating sixteen inputs per step, then the sixteen lanes of each sum folded to eight, the
// eight sums transposed and added so that lane `r` holds the sum of row `r`.
template<int width>
void forward(
    int16_t const* const kernel,
    int const* const src,
    int* const dst,
    int const outputs,
    __m512i const low,
    __m512i const high
) {
    constexpr auto vectors = static_cast<size_t>(width / 16);
    [[gnu::uninitialized]] __m512i in[vectors];
    for (size_t v = 0; v < vectors; ++v) {
        in[v] = zz_loadu_512(src + (v * 16));
    }
    __m256i const low_8 = _mm512_castsi512_si256(low);
    __m256i const high_8 = _mm512_castsi512_si256(high);
    for (int j = 0; j < outputs; j += 8) {
        [[gnu::uninitialized]] __m256i rows[8];
        for (int r = 0; r < 8; ++r) {
            int16_t const* const row = kernel + (static_cast<ptrdiff_t>(j + r) * width);
            __m512i sum = mul(in[0], load_kernel(row));
            for (size_t v = 1; v < vectors; ++v) {
                sum = add(sum, mul(in[v], load_kernel(row + (v * 16))));
            }
            rows[r] = add(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
        }
        [[gnu::uninitialized]] __m256i columns[8];
        transpose_8x8(rows, columns);
        __m256i total = columns[0];
        for (int r = 1; r < 8; ++r) {
            total = add(total, columns[r]);
        }
        total = round_signed_clamp(total, low_8, high_8);
        if (outputs - j >= 8) {
            yy_storeu_256(dst + j, total);
        } else {
            xx_storeu_128(dst + j, _mm256_castsi256_si128(total));
        }
    }
}

// Output `j` is the sum of the inputs against column `j` of the kernel.
template<int width>
void inverse(
    int16_t const* const kernel,
    int const* const src,
    int* const dst,
    int const inputs,
    __m512i const low,
    __m512i const high
) {
    constexpr auto vectors = static_cast<size_t>(width / 16);
    [[gnu::uninitialized]] __m512i sums[vectors];
    for (size_t v = 0; v < vectors; ++v) {
        sums[v] = _mm512_setzero_si512();
    }
    for (int i = 0; i < inputs; ++i) {
        __m512i const coefficient = _mm512_set1_epi32(src[i]);
        int16_t const* const row = kernel + (static_cast<ptrdiff_t>(i) * width);
        for (size_t v = 0; v < vectors; ++v) {
            sums[v] = add(sums[v], mul(coefficient, load_kernel(row + (v * 16))));
        }
    }
    for (size_t v = 0; v < vectors; ++v) {
        zz_storeu_512(dst + (v * 16), round_signed_clamp(sums[v], low, high));
    }
}

// The signed range of bd + 8 bits that every output is clamped to.
struct Range {
    __m512i low;
    __m512i high;
};

[[nodiscard]] Range coefficient_range(BitDepth const bit_depth) {
    int const bound = 1 << (7 + bit_count(bit_depth));
    return {.low = _mm512_set1_epi32(-bound), .high = _mm512_set1_epi32(bound - 1)};
}

} // namespace stx

} // namespace

} // namespace nyav2::avx512::txfm

namespace nyav2::avx512 {

void forward_secondary_transform(
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    int const set,
    int const stx_idx,
    int const size_class,
    BitDepth const bit_depth
) {
    int16_t const* const kernel = ist_kernel(set, stx_idx, size_class).data();
    int const outputs = stx_output_count(size_class);
    txfm::stx::Range const range = txfm::stx::coefficient_range(bit_depth);
    if (size_class == stx_size_4x4) {
        txfm::stx::forward<ist_4x4_width>(
            kernel,
            src.data(),
            dst.data(),
            outputs,
            range.low,
            range.high
        );
    } else {
        txfm::stx::forward<ist_8x8_width>(
            kernel,
            src.data(),
            dst.data(),
            outputs,
            range.low,
            range.high
        );
    }
}

void inverse_secondary_transform(
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    int const set,
    int const stx_idx,
    int const size_class,
    BitDepth const bit_depth
) {
    int16_t const* const kernel = ist_kernel(set, stx_idx, size_class).data();
    int const inputs = stx_output_count(size_class);
    txfm::stx::Range const range = txfm::stx::coefficient_range(bit_depth);
    if (size_class == stx_size_4x4) {
        txfm::stx::inverse<ist_4x4_width>(
            kernel,
            src.data(),
            dst.data(),
            inputs,
            range.low,
            range.high
        );
    } else {
        txfm::stx::inverse<ist_8x8_width>(
            kernel,
            src.data(),
            dst.data(),
            inputs,
            range.low,
            range.high
        );
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
