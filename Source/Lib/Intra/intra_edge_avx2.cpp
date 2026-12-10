// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/intra_edge_sse4.c (av2_filter_intra_edge_high_sse4_1)
//
// AVX2 variant of the intra edge filter; the scalar kernel in intra_edge.cpp is its
// specification. What the port changes:
// - 16 samples a step in 256-bit registers, where AVM takes 8 in 128-bit ones, and the shifted
//   taps are loads at offsets of the input, not `alignr` of two registers.
// - The kernels are sums of the symmetric taps: ((a + c) + 2b) * 4 for strength 1, 5 (a + c) +
//   6b for 2 and 2 (a + e) + 4 (b + c + d) for 3, in 16-bit lanes, which hold the largest sum
//   of a 12-bit sample, 16 * 4095 + 8, in an unsigned lane: the shift by 4 is logical.
// - AVM extends the edge in place (it writes the sample before the first and 8 samples after
//   the last) and stores whole vectors over the end of the edge. This port filters from a copy
//   of the edge with the end samples repeated, 16 + 129 + 32 samples on the stack, and writes
//   exactly the samples of the edge: the last full vector of outputs overlaps the one before
//   it, and an edge of fewer than 17 samples goes through a temporary vector.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/intra_edge.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int lead = 16;
constexpr int trail = 32;

// The filtered samples of the 16 positions from `i` on, from the copy `in` of the edge.
template<int Strength>
[[nodiscard]] __m256i filter_16(Sample const* in, int i) {
    __m256i const eight = _mm256_set1_epi16(8);
    Sample const* const p = in + i;
    __m256i sum = _mm256_setzero_si256();
    if constexpr (Strength == 1) {
        __m256i const outer = _mm256_add_epi16(yy_loadu_256(p - 1), yy_loadu_256(p + 1));
        sum = _mm256_slli_epi16(_mm256_add_epi16(outer, _mm256_slli_epi16(yy_loadu_256(p), 1)), 2);
    } else if constexpr (Strength == 2) {
        __m256i const outer = _mm256_add_epi16(yy_loadu_256(p - 1), yy_loadu_256(p + 1));
        sum = _mm256_add_epi16(
            _mm256_mullo_epi16(outer, _mm256_set1_epi16(5)),
            _mm256_mullo_epi16(yy_loadu_256(p), _mm256_set1_epi16(6))
        );
    } else {
        __m256i const ends = _mm256_add_epi16(yy_loadu_256(p - 2), yy_loadu_256(p + 2));
        __m256i const middle = _mm256_add_epi16(
            _mm256_add_epi16(yy_loadu_256(p - 1), yy_loadu_256(p)),
            yy_loadu_256(p + 1)
        );
        sum = _mm256_add_epi16(_mm256_slli_epi16(ends, 1), _mm256_slli_epi16(middle, 2));
    }
    return _mm256_srli_epi16(_mm256_add_epi16(sum, eight), 4);
}

template<int Strength>
void filter(std::span<Sample> edge) {
    int const size = static_cast<int>(edge.size());
    [[gnu::uninitialized]] Sample copy[lead + intra_edge_max_samples + trail];
    __m256i const before = _mm256_set1_epi16(static_cast<int16_t>(edge[0]));
    yy_storeu_256(copy, before);
    std::memcpy(copy + lead, edge.data(), edge.size() * sizeof(Sample));
    __m256i const after = _mm256_set1_epi16(static_cast<int16_t>(edge[edge.size() - 1]));
    yy_storeu_256(copy + lead + size, after);
    yy_storeu_256(copy + lead + size + 16, after);
    Sample const* const in = copy + lead;
    Sample* const out = edge.data();
    // The first sample stays; the outputs are positions 1 to size - 1.
    int i = 1;
    for (; i + 16 <= size; i += 16) {
        yy_storeu_256(out + i, filter_16<Strength>(in, i));
    }
    if (i >= size) {
        return;
    }
    if (size - 1 >= 16) {
        // The last vector overlaps the one before it; both come from the copy.
        yy_storeu_256(out + size - 16, filter_16<Strength>(in, size - 16));
        return;
    }
    alignas(32) Sample tail[16];
    yy_storeu_256(tail, filter_16<Strength>(in, i));
    std::memcpy(out + i, tail, static_cast<size_t>(size - i) * sizeof(Sample));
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

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
