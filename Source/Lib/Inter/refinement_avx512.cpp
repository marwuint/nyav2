// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// clang-format off
// Derived from avm: av2/common/x86/bawp_avx2.c (av2_make_bawp_block_avx2)
// clang-format on
//
// The AVX-512 variant of `apply_bawp` (refinement.cpp is its specification), for blocks at
// least 16 samples wide; narrower blocks run the AVX2 variant (refinement_avx2.cpp). AVM has
// no AVX-512 routine, so this is the AVX2 one on 16 samples a register: the 32-bit lanes
// are 16 wide, the clamp to the sample range is `max` with 0 and `min` with the largest
// sample (replacing the AVX2 variant's saturating pack, `min_epu16` and the permute that puts
// the lanes back), and the narrowing is a truncating `cvtepi32_epi16`, which keeps the order
// of the lanes. The last, partial chunk of a row is a masked load and store.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Inter/refinement.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

constexpr int refine_chunk = 16;

// In a function of its own so that `apply_bawp` below is a compare and a tail jump: a narrow
// block then pays for none of the wide path's prologue.
[[gnu::noinline]] void refine_bawp_wide(
    PlaneView const prediction,
    BawpParams const params,
    BitDepth const depth
) {
    __m512i const alpha = _mm512_set1_epi32(params.alpha);
    __m512i const beta = _mm512_set1_epi32(params.beta);
    __m512i const zero = _mm512_setzero_si512();
    __m512i const largest = _mm512_set1_epi32(max_sample(depth));
    // Clip1((alpha * s + beta) >> bawp_shift) of 16 samples held as 32-bit lanes, narrowed.
    auto const model = [&](__m256i const s) {
        __m512i const value = _mm512_srai_epi32(
            _mm512_add_epi32(beta, _mm512_mullo_epi32(_mm512_cvtepu16_epi32(s), alpha)),
            bawp_shift
        );
        return _mm512_cvtepi32_epi16(_mm512_min_epi32(_mm512_max_epi32(value, zero), largest));
    };
    for (int r = 0; r < prediction.height; ++r) {
        Sample* const row = prediction.data + (r * prediction.stride);
        int x = 0;
        for (; x + refine_chunk <= prediction.width; x += refine_chunk) {
            yy_storeu_256(row + x, model(yy_loadu_256(row + x)));
        }
        if (x < prediction.width) {
            auto const mask =
                static_cast<__mmask16>(lanes_mask_16(static_cast<size_t>(prediction.width - x)));
            _mm256_mask_storeu_epi16(row + x, mask, model(_mm256_maskz_loadu_epi16(mask, row + x)));
        }
    }
}

} // namespace

void apply_bawp(PlaneView const prediction, BawpParams const params, BitDepth const depth) {
    if (prediction.width < refine_chunk || prediction.width % 4 != 0) {
        avx2::apply_bawp(prediction, params, depth);
        return;
    }
    refine_bawp_wide(prediction, params, depth);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
