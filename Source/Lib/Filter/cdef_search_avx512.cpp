// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX512/cdef_avx512.c (svt_search_one_dual_avx512)
//
// AVX-512 variant of `cdef_pair_totals`; the scalar kernel in cdef_search.cpp is its
// specification, and cdef_search_avx2.cpp has the changes from SVT-AV1 that both share (the
// caller finds the best cost and the least total, the tables have the caller's sizes). What
// this file changes:
// - Eight chroma candidates per register, with the unsigned minimum AVX-512 has.
// - The candidates past the last full register are loaded and stored under a mask, so nothing
//   outside the spans is read or written.

#include "Filter/cdef_search.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(portability-simd-intrinsics)

namespace nyav2::avx512 {

void cdef_pair_totals(
    std::span<uint64_t const> const luma,
    std::span<uint64_t const> const chroma,
    std::span<uint64_t const> const best,
    size_t const luma_count,
    size_t const chroma_count,
    std::span<uint64_t> const totals
) {
    size_t const full = chroma_count & ~size_t{7};
    auto const rest = static_cast<__mmask8>((1U << (chroma_count - full)) - 1U);
    for (size_t unit = 0; unit < best.size(); ++unit) {
        uint64_t const* const unit_luma = luma.data() + (unit * luma_count);
        uint64_t const* const unit_chroma = chroma.data() + (unit * chroma_count);
        __m512i const limits = _mm512_set1_epi64(static_cast<int64_t>(best[unit]));
        for (size_t j = 0; j < luma_count; ++j) {
            uint64_t* const row = totals.data() + (j * chroma_count);
            __m512i const first = _mm512_set1_epi64(static_cast<int64_t>(unit_luma[j]));
            for (size_t k = 0; k < full; k += 8) {
                __m512i const cost = _mm512_add_epi64(first, _mm512_loadu_si512(unit_chroma + k));
                __m512i const lesser = _mm512_min_epu64(limits, cost);
                _mm512_storeu_si512(row + k, _mm512_add_epi64(_mm512_loadu_si512(row + k), lesser));
            }
            if (rest != 0) {
                __m512i const cost =
                    _mm512_add_epi64(first, _mm512_maskz_loadu_epi64(rest, unit_chroma + full));
                __m512i const lesser = _mm512_min_epu64(limits, cost);
                _mm512_mask_storeu_epi64(
                    row + full,
                    rest,
                    _mm512_add_epi64(_mm512_maskz_loadu_epi64(rest, row + full), lesser)
                );
            }
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
