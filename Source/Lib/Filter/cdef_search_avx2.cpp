// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX2/cdef_avx2.c (svt_search_one_dual_avx2)
//
// AVX2 variant of `cdef_pair_totals`; the scalar kernel in cdef_search.cpp is its
// specification. What the port changes:
// - Upstream's function also finds each unit's best cost among the strengths already chosen
//   and the least total; here the caller does both (`best` comes in, the totals go out), so
//   the kernel is the loop over units and pairs only.
// - The tables have the caller's numbers of candidates, not rows of TOTAL_STRENGTHS padded to
//   a multiple of four: the chroma candidates past the last full register are added one by
//   one, and nothing outside the spans is read or written.
// - The lesser of two costs is a blend on a signed comparison, as upstream: the contract
//   keeps every cost below 2^62.

#include "Filter/cdef_search.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(portability-simd-intrinsics)

namespace nyav2::avx2 {

void cdef_pair_totals(
    std::span<uint64_t const> const luma,
    std::span<uint64_t const> const chroma,
    std::span<uint64_t const> const best,
    size_t const luma_count,
    size_t const chroma_count,
    std::span<uint64_t> const totals
) {
    size_t const full = chroma_count & ~size_t{3};
    for (size_t unit = 0; unit < best.size(); ++unit) {
        uint64_t const* const unit_luma = luma.data() + (unit * luma_count);
        uint64_t const* const unit_chroma = chroma.data() + (unit * chroma_count);
        uint64_t const limit = best[unit];
        __m256i const limits = _mm256_set1_epi64x(static_cast<int64_t>(limit));
        for (size_t j = 0; j < luma_count; ++j) {
            uint64_t* const row = totals.data() + (j * chroma_count);
            __m256i const first = _mm256_set1_epi64x(static_cast<int64_t>(unit_luma[j]));
            for (size_t k = 0; k < full; k += 4) {
                auto* const total = reinterpret_cast<__m256i*>(row + k);
                __m256i const second =
                    _mm256_loadu_si256(reinterpret_cast<__m256i const*>(unit_chroma + k));
                __m256i const cost = _mm256_add_epi64(first, second);
                __m256i const lesser =
                    _mm256_blendv_epi8(cost, limits, _mm256_cmpgt_epi64(cost, limits));
                _mm256_storeu_si256(total, _mm256_add_epi64(_mm256_loadu_si256(total), lesser));
            }
            for (size_t k = full; k < chroma_count; ++k) {
                row[k] += std::min(limit, unit_luma[j] + unit_chroma[k]);
            }
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
