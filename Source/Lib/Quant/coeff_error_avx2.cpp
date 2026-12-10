// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/x86/highbd_block_error_intrin_avx2.c
// (av2_highbd_block_error_avx2).
//
// The AVX2 variant of `coeff_error` (quantize.cpp, its specification): differences in 32 bits,
// squared into 64 bits by the signed multiply of the even lanes and of the odd ones shifted
// down, as upstream. Here the sums stay in registers to the end instead of passing through
// memory every sixteen coefficients, a step takes eight coefficients and the last one is
// loaded under a mask instead of requiring a multiple of sixteen, and there is no bit-depth
// rounding (the caller scales).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Quant/quantize.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

CoeffError coeff_error(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff) {
    size_t const n = coeff.size();
    __m256i error = _mm256_setzero_si256();
    __m256i energy = _mm256_setzero_si256();
    // The squares of eight 32-bit values summed into four 64-bit lanes: the even values, and the
    // odd ones moved down to the low halves the multiply reads.
    auto const squares = [](__m256i const v) {
        __m256i const odd = _mm256_srli_epi64(v, 32);
        return _mm256_add_epi64(_mm256_mul_epi32(v, v), _mm256_mul_epi32(odd, odd));
    };
    auto const add = [&](__m256i const values, __m256i const reconstructed) {
        error = _mm256_add_epi64(error, squares(_mm256_sub_epi32(values, reconstructed)));
        energy = _mm256_add_epi64(energy, squares(values));
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        add(yy_loadu_256(coeff.data() + i), yy_loadu_256(dqcoeff.data() + i));
    }
    if (i < n) {
        // Zero in the lanes past the end: they add nothing.
        __m256i const mask = _mm256_cmpgt_epi32(
            _mm256_set1_epi32(static_cast<int>(n - i)),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)
        );
        add(_mm256_maskload_epi32(coeff.data() + i, mask),
            _mm256_maskload_epi32(dqcoeff.data() + i, mask));
    }
    auto const total = [](__m256i const v) {
        __m128i const pair =
            _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        return static_cast<int64_t>(
            _mm_cvtsi128_si64(_mm_add_epi64(pair, _mm_unpackhi_epi64(pair, pair)))
        );
    };
    return {.error = total(error), .energy = total(energy)};
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
