// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/x86/highbd_fwd_txfm_avx2.c (fwd_stxfm_avx2,
// fwd_stxfm_transpose_8x8_avx2, round_power_of_two_signed_avx2), av2/common/x86/
// highbd_inv_txfm_avx2.c (inv_stxfm_avx2)
//
// AVX2 variants of the secondary transform kernels (secondary.cpp is their specification).
// SVT-AV1 has no such transform. What the port changes:
// - AVM keeps a second copy of every kernel as 32-bit integers so that the loads need no
//   widening. Here the kernels are the one table of 16-bit entries (secondary_kernels.cpp) and
//   each load widens eight of them (`vpmovsxwd`), which costs no more than the load and
//   saves the second copy of the tables.
// - AVM has three forward paths by the number of outputs (8, a multiple of 4 and a multiple of
//   8) and a 4x8 transpose for the 4; here one path takes the outputs in groups of eight and
//   the 20 outputs of the 8x8 classes end in a group of which the first four are stored (the
//   table holds 32 rows of each kernel, so the extra rows are read, and ignored). Both the
//   input width (16 or 48) and the accumulation are as upstream's.
// - The inverse is upstream's loop over the inputs, broadcasting each one against a row of
//   the kernel; the accumulators stay in registers and are rounded and clamped on the way
//   out, where upstream accumulates in `dst` and makes a second pass over it.

#include "Common/sample.hpp"
#include "Transform/secondary.hpp"
#include "Transform/transform_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

using namespace txfm;

namespace stx {

constexpr int kernel_shift = 7;

// Eight 16-bit kernel entries as 32-bit lanes.
[[nodiscard]] __m256i load_kernel(int16_t const* const entries) {
    return _mm256_cvtepi16_epi32(xx_loadu_128(entries));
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

// Output `j` is the input dotted with row `j` of the kernel: eight rows at a time, each
// accumulating eight inputs per step, then the eight accumulators transposed and summed so
// that lane `r` holds the sum of row `r`.
template<int width>
void forward(
    int16_t const* const kernel,
    int const* const src,
    int* const dst,
    int const outputs,
    __m256i const low,
    __m256i const high
) {
    constexpr auto vectors = static_cast<size_t>(width / 8);
    [[gnu::uninitialized]] __m256i in[vectors];
    for (size_t v = 0; v < vectors; ++v) {
        in[v] = yy_loadu_256(src + (v * 8));
    }
    for (int j = 0; j < outputs; j += 8) {
        [[gnu::uninitialized]] __m256i rows[8];
        for (int r = 0; r < 8; ++r) {
            int16_t const* const row = kernel + (static_cast<ptrdiff_t>(j + r) * width);
            __m256i sum = mul(in[0], load_kernel(row));
            for (size_t v = 1; v < vectors; ++v) {
                sum = add(sum, mul(in[v], load_kernel(row + (v * 8))));
            }
            rows[r] = sum;
        }
        [[gnu::uninitialized]] __m256i columns[8];
        transpose_8x8(rows, columns);
        __m256i total = columns[0];
        for (int r = 1; r < 8; ++r) {
            total = add(total, columns[r]);
        }
        total = round_signed_clamp(total, low, high);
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
    __m256i const low,
    __m256i const high
) {
    constexpr auto vectors = static_cast<size_t>(width / 8);
    [[gnu::uninitialized]] __m256i sums[vectors];
    for (size_t v = 0; v < vectors; ++v) {
        sums[v] = _mm256_setzero_si256();
    }
    for (int i = 0; i < inputs; ++i) {
        __m256i const coefficient = _mm256_set1_epi32(src[i]);
        int16_t const* const row = kernel + (static_cast<ptrdiff_t>(i) * width);
        for (size_t v = 0; v < vectors; ++v) {
            sums[v] = add(sums[v], mul(coefficient, load_kernel(row + (v * 8))));
        }
    }
    for (size_t v = 0; v < vectors; ++v) {
        yy_storeu_256(dst + (v * 8), round_signed_clamp(sums[v], low, high));
    }
}

// The signed range of bd + 8 bits that every output is clamped to.
struct Range {
    __m256i low;
    __m256i high;
};

[[nodiscard]] Range coefficient_range(BitDepth const bit_depth) {
    int const bound = 1 << (7 + bit_count(bit_depth));
    return {.low = _mm256_set1_epi32(-bound), .high = _mm256_set1_epi32(bound - 1)};
}

} // namespace stx

} // namespace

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
    stx::Range const range = stx::coefficient_range(bit_depth);
    if (size_class == stx_size_4x4) {
        stx::forward<ist_4x4_width>(kernel, src.data(), dst.data(), outputs, range.low, range.high);
    } else {
        stx::forward<ist_8x8_width>(kernel, src.data(), dst.data(), outputs, range.low, range.high);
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
    stx::Range const range = stx::coefficient_range(bit_depth);
    if (size_class == stx_size_4x4) {
        stx::inverse<ist_4x4_width>(kernel, src.data(), dst.data(), inputs, range.low, range.high);
    } else {
        stx::inverse<ist_8x8_width>(kernel, src.data(), dst.data(), inputs, range.low, range.high);
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
