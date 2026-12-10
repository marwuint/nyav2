// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/intra_edge_sse4.c (av2_filter_intra_edge_high_sse4_1)
//
// AVX-512 variant of the intra edge filter, widening intra_edge_avx2.cpp (the changes from AVM
// are listed there); the scalar kernel in intra_edge.cpp is its specification. AVM has no
// AVX-512 form of it. What the widening changes:
// - 32 samples a step. The taps are loads at offsets of the edge itself: the lanes of a load
//   that lie before the first sample or after the last (the first chunk's two taps below it,
//   the last chunk's two above it) are loaded under a mask and take the end sample from a
//   broadcast, so the AVX2 copy of the edge with its ends repeated is gone (it was 177
//   samples on the stack and a `memcpy`).
// - The filter works in place: the outputs of a chunk are written after the next chunk has
//   loaded its taps, which overlap the last two samples of the chunk, and the last chunk is
//   stored under a mask.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/intra_edge.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int lanes = 32;

// The edge to filter: its samples, and the first and last as the registers that fill the lanes
// before and after them.
struct Edge {
    Sample const* data;
    int size;
    __m512i first;
    __m512i last;
};

// The 32 samples from index `i` of the edge extended with its end samples. An index below 0 or
// from `size` on takes the sample at the end: those lanes are not read.
[[nodiscard]] __m512i load_extended(Edge const& e, int i) {
    if (i >= 0 && i + lanes <= e.size) {
        return zz_loadu_512(e.data + i);
    }
    // The lanes of indices [0, size) are read; those below come from `first`, those above from
    // `last`.
    int const below = std::clamp(-i, 0, lanes);
    int const valid_end = std::clamp(e.size - i, 0, lanes);
    __mmask32 const valid =
        lanes_mask_16(static_cast<size_t>(valid_end)) & ~lanes_mask_16(static_cast<size_t>(below));
    __m512i const v = _mm512_maskz_loadu_epi16(valid, e.data + i);
    __m512i const filled =
        _mm512_mask_blend_epi16(lanes_mask_16(static_cast<size_t>(below)), v, e.first);
    return _mm512_mask_blend_epi16(~lanes_mask_16(static_cast<size_t>(valid_end)), filled, e.last);
}

// The filtered samples of the 32 positions from `i`.
template<int Strength>
[[nodiscard]] __m512i filter_32(Edge const& e, int i) {
    __m512i const eight = _mm512_set1_epi16(8);
    __m512i sum = _mm512_setzero_si512();
    __m512i const here = load_extended(e, i);
    __m512i const outer = _mm512_add_epi16(load_extended(e, i - 1), load_extended(e, i + 1));
    if constexpr (Strength == 1) {
        sum = _mm512_slli_epi16(_mm512_add_epi16(outer, _mm512_slli_epi16(here, 1)), 2);
    } else if constexpr (Strength == 2) {
        sum = _mm512_add_epi16(
            _mm512_mullo_epi16(outer, _mm512_set1_epi16(5)),
            _mm512_mullo_epi16(here, _mm512_set1_epi16(6))
        );
    } else {
        __m512i const ends = _mm512_add_epi16(load_extended(e, i - 2), load_extended(e, i + 2));
        sum = _mm512_add_epi16(
            _mm512_slli_epi16(ends, 1),
            _mm512_slli_epi16(_mm512_add_epi16(outer, here), 2)
        );
    }
    return _mm512_srli_epi16(_mm512_add_epi16(sum, eight), 4);
}

template<int Strength>
void filter(std::span<Sample> edge) {
    int const size = static_cast<int>(edge.size());
    Sample* const out = edge.data();
    Edge const e{
        .data = out,
        .size = size,
        .first = _mm512_set1_epi16(static_cast<int16_t>(out[0])),
        .last = _mm512_set1_epi16(static_cast<int16_t>(out[size - 1])),
    };
    // The first sample stays; the outputs are positions 1 to size - 1. A chunk is stored after
    // the next one has loaded.
    __m512i pending = filter_32<Strength>(e, 1);
    int pending_at = 1;
    for (int i = 1 + lanes; i < size; i += lanes) {
        __m512i const next = filter_32<Strength>(e, i);
        zz_storeu_512(out + pending_at, pending);
        pending = next;
        pending_at = i;
    }
    zz_storeu_mask_16(out + pending_at, pending, static_cast<size_t>(size - pending_at));
}

} // namespace

void filter_intra_edge(std::span<Sample> edge, int strength) {
    if (strength == 0 || edge.size() < 2) {
        return;
    }
    if (strength == 1) {
        filter<1>(edge);
    } else if (strength == 2) {
        filter<2>(edge);
    } else {
        filter<3>(edge);
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
