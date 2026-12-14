// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/x86/highbd_block_error_intrin_avx2.c
// (av2_highbd_block_error_avx2).
//
// Widen the AVX2 variant to sixteen coefficients and mask the last load.
// There is no AVX-512 counterpart in SVT-AV1.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Quant/quantize.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

CoeffError coeff_error(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff) {
    size_t const n = coeff.size();
    __m512i error = _mm512_setzero_si512();
    __m512i energy = _mm512_setzero_si512();
    // The squares of sixteen 32-bit values summed into eight 64-bit lanes: the even values, and the
    // odd ones moved down to the low halves the multiply reads.
    auto const squares = [](__m512i const v) {
        __m512i const odd = _mm512_srli_epi64(v, 32);
        return _mm512_add_epi64(_mm512_mul_epi32(v, v), _mm512_mul_epi32(odd, odd));
    };
    auto const add = [&](__m512i const values, __m512i const reconstructed) {
        error = _mm512_add_epi64(error, squares(_mm512_sub_epi32(values, reconstructed)));
        energy = _mm512_add_epi64(energy, squares(values));
    };
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        add(zz_loadu_512(coeff.data() + i), zz_loadu_512(dqcoeff.data() + i));
    }
    if (i < n) {
        auto const live = lanes_mask_32(n - i);
        add(_mm512_maskz_loadu_epi32(live, coeff.data() + i),
            _mm512_maskz_loadu_epi32(live, dqcoeff.data() + i));
    }
    return {.error = _mm512_reduce_add_epi64(error), .energy = _mm512_reduce_add_epi64(energy)};
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
