// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/loopfilter.c (filt_generic_asym_highbd, which the filter below
// runs for four lines at once)
//
// AVX2 variant of `deblock_edge`; the scalar kernel in deblock_kernels.cpp is its specification.
// Neither AVM nor SVT-AV1 has an AVX2 routine for AV2's deblocking filter (AVM's x86 loop
// filter is the AV1 one), so the vector code here is written for this encoder:
// - The filter choice is the scalar `deblock_filter_choice`: it reads two of the four lines.
// - A vertical edge's line holds the samples across the edge in a row. They are loaded as 32-bit
//   lanes, each lane's adjustment is the line's clamped delta times a per-lane factor from a
//   table (`deblock_w_mult` times the distance weight, zero past the filter's length), and
//   only the lanes inside the filter's length are stored back.
// - A horizontal edge's four lines are four adjacent columns, so one register holds a row of
//   them and the adjustment of a row is the delta of the four columns times one factor.
// - No access outside what the scalar kernel reads: a side whose filter is at most 8 samples
//   long reads and writes four samples, and a longer one eight. The edges of a picture lie on
//   the 4-sample grid inside the plane, so four samples are always there.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/deblock_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int adjust_shift = 3 + 8; // 3 plus the scalar filter's DF shift of 8
constexpr int adjust_half = 1 << (adjust_shift - 1);

// Copies of the scalar kernel's tables (inline variables in a header would be weak symbols here).
constexpr std::array<int, 8> w_mult{85, 51, 37, 28, 23, 20, 17, 15};
constexpr std::array<int, 8> q_thresh_mults{32, 25, 19, 19, 18, 18, 17, 17};

using DeblockTaps = std::array<std::array<int32_t, 8>, 9>;

// The factor of every lane for a filter `w` samples long: `w_mult[w - 1]` times the
// distance weight `w - i` for the sample i from the edge, in the lane the sample loads to. The
// samples before the edge load in order, so the sample next to the edge is the last lane. Lanes
// past the filter's length hold zero.
constexpr DeblockTaps make_taps(int lanes, bool before_edge) {
    DeblockTaps taps{};
    for (int w = 1; w <= 8; ++w) {
        for (int i = 0; i < w && i < lanes; ++i) {
            auto const lane = static_cast<size_t>(before_edge ? lanes - 1 - i : i);
            taps[static_cast<size_t>(w)][lane] = w_mult[static_cast<size_t>(w - 1)] * (w - i);
        }
    }
    return taps;
}

constexpr DeblockTaps taps_before_4 = make_taps(4, true);
constexpr DeblockTaps taps_before_8 = make_taps(8, true);
constexpr DeblockTaps taps_after = make_taps(8, false);

// Stores `lanes` samples, 4 or 8.
void store_lanes(Sample* dst, __m128i value, int lanes) {
    if (lanes == 8) {
        xx_storeu_128(dst, value);
    } else {
        xx_storel_64(dst, value);
    }
}

// Eight lanes of 32 bits as samples, clipped to [0, max_value].
[[nodiscard]] __m128i to_samples(__m256i value, __m256i max_value) {
    __m256i const clipped =
        _mm256_min_epi32(_mm256_max_epi32(value, _mm256_setzero_si256()), max_value);
    return _mm_packus_epi32(_mm256_castsi256_si128(clipped), _mm256_extracti128_si256(clipped, 1));
}

struct Widths {
    int before = 0; // samples changed before the edge
    int after = 0; // samples changed after it
};

// One side of a vertical edge's line: the samples it reads and writes back (`lanes` of them, 4
// or 8) and the factors of its lanes. The lanes past the filter's length have a factor of zero,
// so they are written back as they were. The line's own samples are the only ones written, and
// a row of the picture is filtered by one thread at a time.
struct Side {
    int lanes = 4;
    bool write = false;
    __m256i taps = _mm256_setzero_si256();
};

// The side `width` samples are changed on, with `lanes` read; before the edge the changed
// samples are the last ones of the load.
[[nodiscard]] Side make_side(int lanes, int width, bool before_edge, bool lossless) {
    DeblockTaps const& before_taps = lanes == 8 ? taps_before_8 : taps_before_4;
    DeblockTaps const& taps = before_edge ? before_taps : taps_after;
    return {
        .lanes = lanes,
        .write = !lossless,
        .taps = yy_loadu_256(taps[static_cast<size_t>(width)].data()),
    };
}

[[nodiscard]] __m256i load_edge_lanes(Sample const* p, int lanes) {
    return _mm256_cvtepu16_epi32(lanes == 8 ? xx_loadu_128(p) : xx_loadl_64(p));
}

// The adjustment of the lanes for the line's delta: Round2(delta * factor, 11).
[[nodiscard]] __m256i adjustment(__m256i delta, __m256i taps) {
    return _mm256_srai_epi32(
        _mm256_add_epi32(_mm256_mullo_epi32(delta, taps), _mm256_set1_epi32(adjust_half)),
        adjust_shift
    );
}

// What the lines of a vertical edge share.
struct LineSetup {
    Side before;
    Side after;
    int limit = 0; // the delta's bound
    __m256i max_value = _mm256_setzero_si256();
};

// The delta of a line: the second difference across the edge, clamped. `p` is the first sample
// after the edge and `pitch` steps across it.
[[nodiscard]] int line_delta(Sample const* p, ptrdiff_t pitch, int limit) {
    int const delta = ((3 * (p[0] - p[-pitch])) - (p[pitch] - p[-2 * pitch])) * 4;
    return std::clamp(delta, -limit, limit);
}

void filter_vertical_line(Sample* p, LineSetup const& line) {
    __m256i const delta = _mm256_set1_epi32(line_delta(p, 1, line.limit));
    if (line.before.write) {
        Sample* const start = p - line.before.lanes;
        __m256i const moved = _mm256_add_epi32(
            load_edge_lanes(start, line.before.lanes),
            adjustment(delta, line.before.taps)
        );
        store_lanes(start, to_samples(moved, line.max_value), line.before.lanes);
    }
    if (line.after.write) {
        __m256i const moved = _mm256_sub_epi32(
            load_edge_lanes(p, line.after.lanes),
            adjustment(delta, line.after.taps)
        );
        store_lanes(p, to_samples(moved, line.max_value), line.after.lanes);
    }
}

// Four adjacent columns of a row as 32-bit lanes.
[[nodiscard]] __m128i load_columns(Sample const* row) {
    return _mm_cvtepu16_epi32(xx_loadl_64(row));
}

// Row `row` of a horizontal edge moved by `sign` times the adjustment for `factor`, in place.
void move_row(Sample* row, __m128i delta, int factor, bool subtract, __m128i max_value) {
    __m128i const adjusted = _mm_srai_epi32(
        _mm_add_epi32(_mm_mullo_epi32(delta, _mm_set1_epi32(factor)), _mm_set1_epi32(adjust_half)),
        adjust_shift
    );
    __m128i const value = load_columns(row);
    __m128i const moved =
        subtract ? _mm_sub_epi32(value, adjusted) : _mm_add_epi32(value, adjusted);
    __m128i const clipped = _mm_min_epi32(_mm_max_epi32(moved, _mm_setzero_si128()), max_value);
    xx_storel_64(row, _mm_packus_epi32(clipped, clipped));
}

// A horizontal edge: its four lines are four adjacent columns, so a register holds a row of
// them and a row of taps is one factor times the register's delta.
void filter_horizontal(
    Sample* first,
    ptrdiff_t stride,
    DeblockEdgeParams const& params,
    Widths widths,
    int limit
) {
    __m128i const outer =
        _mm_sub_epi32(load_columns(first + stride), load_columns(first - (2 * stride)));
    __m128i const inner = _mm_sub_epi32(load_columns(first), load_columns(first - stride));
    __m128i const raw =
        _mm_slli_epi32(_mm_sub_epi32(_mm_add_epi32(_mm_add_epi32(inner, inner), inner), outer), 2);
    __m128i const delta =
        _mm_min_epi32(_mm_max_epi32(raw, _mm_set1_epi32(-limit)), _mm_set1_epi32(limit));
    __m128i const max_value = _mm_set1_epi32(max_sample(params.depth));
    if (!params.is_lossless_neg) {
        int const mult = w_mult[static_cast<size_t>(widths.before - 1)];
        for (int i = 0; i < widths.before; ++i) {
            move_row(
                first - ((i + 1) * stride),
                delta,
                mult * (widths.before - i),
                false,
                max_value
            );
        }
    }
    if (!params.is_lossless_pos) {
        int const mult = w_mult[static_cast<size_t>(widths.after - 1)];
        for (int i = 0; i < widths.after; ++i) {
            move_row(first + (i * stride), delta, mult * (widths.after - i), true, max_value);
        }
    }
}

} // namespace

void deblock_edge(EdgeDirection const dir, PlaneView const edge, DeblockEdgeParams const& params) {
    int const filter = deblock_filter_choice(dir, edge, params);
    Widths const widths{
        .before = std::min(filter, (params.filt_width_neg / 2) - 1),
        .after = filter,
    };
    if (widths.before < 1 || widths.after < 1) {
        return;
    }
    int const limit =
        params.q_thresh
        * q_thresh_mults[static_cast<size_t>(std::max(widths.before, widths.after) - 1)];
    if (dir == EdgeDirection::Horizontal) {
        filter_horizontal(edge.data, edge.stride, params, widths, limit);
        return;
    }
    // A side with a filter of up to eight samples changes at most three and reads four.
    LineSetup const line{
        .before = make_side(
            params.filt_width_neg > 8 ? 8 : 4,
            widths.before,
            true,
            params.is_lossless_neg
        ),
        .after = make_side(
            params.filt_width_pos > 8 ? 8 : 4,
            widths.after,
            false,
            params.is_lossless_pos
        ),
        .limit = limit,
        .max_value = _mm256_set1_epi32(max_sample(params.depth)),
    };
    for (int i = 0; i < 4; ++i) {
        filter_vertical_line(edge.data + (i * edge.stride), line);
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
