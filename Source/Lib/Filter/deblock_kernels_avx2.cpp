// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/loopfilter.c (filt_choice_highbd and filt_generic_asym_highbd, which
// the code below runs for the four lines of a segment at once)
//
// AVX2 variant of `deblock_edge`; the scalar kernel in deblock_kernels.cpp is its specification.
// Neither AVM nor SVT-AV1 has an AVX2 routine for AV2's deblocking filter (AVM's x86 loop
// filter is the AV1 one), so the vector code here is written for this encoder:
// - The filter choice reads two of the four lines (the first and the last) and is computed for
//   both at once: the second differences and the end deviations of every distance are lanes of
//   a few registers, averaged over the two lines, and each of the choice's twelve comparisons
//   is a lane of one compare against a threshold register built from the edge's two
//   thresholds. The first lane that trips, in the order the scalar choice tests them, is the
//   result (see `deblock_filter_choice`).
// - The filter itself is 16-bit arithmetic: a line's delta, clamped by the edge's bound, is
//   multiplied by a per-sample factor (`deblock_w_mult` times the distance weight, zero past
//   the filter's length) and rounded with one `mulhrs`, which is the scalar kernel's
//   `Round2(delta * factor, 11)` for a delta that fits 16 bits. A delta that does not (12-bit
//   samples at an extreme edge) runs the scalar kernel instead.
// - A vertical edge's line holds the samples across the edge in a row: sixteen lanes, eight on
//   each side, of which only the lanes inside the filter's length change and only the lanes
//   the filter may touch are loaded and stored. The four deltas are one `madd` and one `hadd`.
// - A horizontal edge's four lines are four adjacent columns, so a row of them is 64 bits and
//   four rows are one register, each with its own factor.
// - No access outside what the scalar kernel reads: a side whose filter is at most 8 samples
//   long reads and writes four samples, and a longer one eight. The edges of a picture lie on
//   the 4-sample grid inside the plane, so four samples are always there.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/deblock_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

// Copies of the scalar kernel's tables (inline variables in a header would be weak symbols here).
constexpr std::array<int, 8> deblock_factor_mult{85, 51, 37, 28, 23, 20, 17, 15};
constexpr std::array<int, 8> deblock_limit_mult{32, 25, 19, 19, 18, 18, 17, 17};

// ---- The filter choice ----------------------------------------------------------------------

// Lanes of the choice's compare, in the order the scalar choice tests them. Lane j compares one
// measure with one threshold, and the first lane that trips decides: `deblock_choice_result[j]`.
//   j  stage  measure                                         threshold
//   0  A      max(sd_m2, sd_p1)                               side
//   1  B      max(sd_m2, sd_p1)                               side / 4
//   2  B      sd_m1 + sd_0                                    q * 4
//   3  C      max(sd_m2, sd_p1)                               side / 8
//   4  C      sd_m1 + sd_0                                    q * 3
//   5  C      max of the end deviations at 3                  side * 3 / 16
//   6  D      sd_m1 + sd_0                                    q * 45 / 16
//   7  D      max of the end deviations at 4                  side * 4 / 16
//   8  E      sd_m1 + sd_0                                    q * 40 / 16
//   9  E      max of the end deviations at 6                  side * 6 / 16
//  10  F      sd_m1 + sd_0                                    q * 32 / 16
//  11  F      max of the end deviations at 7                  side * 8 / 16
// (the scalar `transition` test, (sd_m1 + sd_0) * 16 > q * m, is sum > q * m / 16 for integers).
// A lane of a stage the positive side's filter is too short for is switched off (threshold 65535).
constexpr size_t deblock_choice_lanes = 12;
constexpr std::array<int, deblock_choice_lanes>
    deblock_choice_result{0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 6, 6};
constexpr std::array<int, deblock_choice_lanes>
    deblock_choice_stage{0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5};
// A positive side's longest filter (`max_samples_pos`): the last stage that applies to it and
// what the choice is when none of its lanes trips.
constexpr std::array<int, 9> deblock_cap_of_max_pos{-1, 0, -1, 1, 2, -1, 3, -1, 4};
constexpr std::array<int, 5> deblock_cap_stage{0, 2, 3, 4, 5};
constexpr std::array<int, 5> deblock_cap_result{1, 3, 4, 6, 8};

// The lanes' constants: the measure of a lane is q-based or side-based; a threshold is
// `value * a + floor(value * f / 16)` for the lane's `a` and `f` (`value` is the lane's own
// threshold input, q clamped to 16383 where a q-based lane would overflow; all of its sums
// beyond that are above any measure, the largest of which is 32760).
struct DeblockThresholdLane {
    bool uses_q;
    int a; // whole part of the multiplier
    int f; // sixteenths of it
};

constexpr std::array<DeblockThresholdLane, deblock_choice_lanes> deblock_threshold_lanes{
    DeblockThresholdLane{.uses_q = false, .a = 1, .f = 0}, // side
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 4}, // side / 4
    DeblockThresholdLane{.uses_q = true, .a = 4, .f = 0}, // q * 4
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 2}, // side / 8
    DeblockThresholdLane{.uses_q = true, .a = 3, .f = 0}, // q * 3
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 3}, // side * 3 / 16
    DeblockThresholdLane{.uses_q = true, .a = 2, .f = 13}, // q * 45 / 16
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 4}, // side * 4 / 16
    DeblockThresholdLane{.uses_q = true, .a = 2, .f = 8}, // q * 40 / 16
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 6}, // side * 6 / 16
    DeblockThresholdLane{.uses_q = true, .a = 2, .f = 0}, // q * 32 / 16
    DeblockThresholdLane{.uses_q = false, .a = 0, .f = 8}, // side * 8 / 16
};

template<typename T, size_t N>
struct alignas(32) DeblockLanes {
    std::array<T, N> v;
};

template<typename F>
constexpr DeblockLanes<uint16_t, 16> deblock_lane_constants(F&& value) {
    DeblockLanes<uint16_t, 16> out{};
    for (size_t j = 0; j < 16; ++j) {
        out.v[j] = static_cast<uint16_t>(value(j));
    }
    return out;
}

constexpr auto deblock_tl_a = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes ? deblock_threshold_lanes[j].a : 0;
});
constexpr auto deblock_tl_f = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes ? deblock_threshold_lanes[j].f << 12 : 0;
});
constexpr auto deblock_tl_is_q = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes && deblock_threshold_lanes[j].uses_q ? 0xFFFF : 0;
});
// The cap of the value a q-based lane starts from.
constexpr int deblock_q_cap = 16383;
constexpr auto deblock_tl_value_cap = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes && deblock_threshold_lanes[j].uses_q ? deblock_q_cap : 0xFFFF;
});

constexpr std::array<DeblockLanes<uint16_t, 16>, 5> deblock_switched_off = [] {
    std::array<DeblockLanes<uint16_t, 16>, 5> out{};
    for (size_t cap = 0; cap < 5; ++cap) {
        for (size_t j = 0; j < 16; ++j) {
            bool const off =
                j >= deblock_choice_lanes || deblock_choice_stage[j] > deblock_cap_stage[cap];
            out[cap].v[j] = off ? 0xFFFF : 0;
        }
    }
    return out;
}();

// Which pool lane (below) each compare lane reads.
// The pool, 8 lanes: 0: the end deviations at 7, 1: at 6, 3: at 4, 4: at 3, 5: max(sd_m2,
// sd_p1), 6: sd_m1 + sd_0.
constexpr std::array<int, 16> deblock_pool_of_lane{5, 5, 6, 5, 6, 4, 6, 3, 6, 1, 6, 0, 5, 5, 5, 5};

constexpr DeblockLanes<uint8_t, 32> deblock_shuffle_bytes(std::array<int, 16> const& lane_source) {
    // Per 128-bit half, for eight 16-bit lanes of 8 entries: used by the 256-bit shuffles.
    DeblockLanes<uint8_t, 32> out{};
    for (size_t i = 0; i < 16; ++i) {
        int const src = lane_source[i];
        out.v[2 * i] = src < 0 ? 0x80 : static_cast<uint8_t>(2 * src);
        out.v[(2 * i) + 1] = src < 0 ? 0x80 : static_cast<uint8_t>((2 * src) + 1);
    }
    return out;
}

// pshufb controls (per 128-bit half). `broadcast(l)`: every lane takes lane l.
constexpr DeblockLanes<uint8_t, 32> deblock_broadcast_lane(int lane) {
    std::array<int, 16> src{};
    src.fill(lane);
    return deblock_shuffle_bytes(src);
}

constexpr auto deblock_bc_0 = deblock_broadcast_lane(0);
constexpr auto deblock_bc_1 = deblock_broadcast_lane(1);
constexpr auto deblock_bc_2 = deblock_broadcast_lane(2);
constexpr auto deblock_bc_3 = deblock_broadcast_lane(3);
constexpr auto deblock_bc_4 = deblock_broadcast_lane(4);
constexpr auto deblock_bc_5 = deblock_broadcast_lane(5);
// The 8 lanes of a half in reverse order.
constexpr auto deblock_reverse_lanes =
    deblock_shuffle_bytes({7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0});
// The two operands of the max and of the sum of the second differences: lane 5 holds sd_p1 and
// sd_m2 (their max), lane 6 holds sd_m1 and sd_0 (their sum). The second differences of the
// samples -4 to 3 sit in lanes 2 to 5 (sd_m2, sd_m1, sd_0, sd_p1).
constexpr auto deblock_second_a =
    deblock_shuffle_bytes({-1, -1, -1, -1, -1, 5, 3, -1, -1, -1, -1, -1, -1, 5, 3, -1});
constexpr auto deblock_second_b =
    deblock_shuffle_bytes({-1, -1, -1, -1, -1, 2, 4, -1, -1, -1, -1, -1, -1, 2, 4, -1});
constexpr auto deblock_pool_shuffle = [] {
    std::array<int, 16> src{};
    for (size_t i = 0; i < 16; ++i) {
        src[i] = deblock_pool_of_lane[i];
    }
    return deblock_shuffle_bytes(src);
}();

constexpr DeblockLanes<int16_t, 16> deblock_kk_neg{
    {7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0},
};
constexpr DeblockLanes<int16_t, 16> deblock_kk_pos{
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
};

// The end deviation at distance k is gated on the negative side by `max_samples_neg` (the
// scalar choice's `max_samples_neg > 2` for 3 and `>= reach` for the others).
constexpr std::array<DeblockLanes<uint16_t, 8>, 9> deblock_neg_gate = [] {
    std::array<DeblockLanes<uint16_t, 8>, 9> out{};
    for (size_t m = 0; m < 9; ++m) {
        for (size_t n = 0; n < 8; ++n) {
            size_t const k = 7 - n;
            bool const on = (k == 3 && m >= 3) || (k == 4 && m >= 4) || (k == 6 && m >= 6)
                            || (k == 7 && m >= 7);
            out[m].v[n] = on ? 0xFFFF : 0;
        }
    }
    return out;
}();

template<typename T, size_t N>
[[nodiscard]] __m256i deblock_load_lanes_256(DeblockLanes<T, N> const& lanes) {
    return yy_loadu_256(lanes.v.data());
}

// The mean of the two lines' measures (rounded up, as the scalar `(a + b + 1) / 2`): the low
// half of a register holds the first line's eight lanes and the high half the last line's.
[[nodiscard]] __m128i deblock_mean_of_lines(__m256i v) {
    return _mm_avg_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

// The samples across the edge of the first and the last line of a segment: the eight before the
// edge (lanes 4 to 7 hold the four next to it when only those are read) and the eight after
// it (lanes 0 to 3 when only four are read), for the first line in the low 128 bits and for
// the last in the high ones.
struct DeblockWindows {
    __m256i before;
    __m256i after;
};

[[nodiscard]] __m128i deblock_load_before(Sample const* p, bool wide) {
    return wide ? xx_loadu_128(p - 8) : _mm_slli_si128(xx_loadl_64(p - 4), 8);
}

[[nodiscard]] __m128i deblock_load_after(Sample const* p, bool wide) {
    return wide ? xx_loadu_128(p) : xx_loadl_64(p);
}

[[nodiscard]] DeblockWindows deblock_vertical_windows(
    Sample const* first,
    ptrdiff_t stride,
    bool wide_neg,
    bool wide_pos
) {
    Sample const* const last = first + (3 * stride);
    return {
        .before =
            yy_set_m128i(deblock_load_before(last, wide_neg), deblock_load_before(first, wide_neg)),
        .after =
            yy_set_m128i(deblock_load_after(last, wide_pos), deblock_load_after(first, wide_pos)),
    };
}

// Four rows of four columns as two registers: [c0 of the rows | c1] and [c2 | c3].
struct DeblockColumns {
    __m128i c01;
    __m128i c23;
};

[[nodiscard]] DeblockColumns deblock_columns_of_rows(Sample const* first, ptrdiff_t stride) {
    __m128i const r0 = xx_loadl_64(first);
    __m128i const r1 = xx_loadl_64(first + stride);
    __m128i const r2 = xx_loadl_64(first + (2 * stride));
    __m128i const r3 = xx_loadl_64(first + (3 * stride));
    __m128i const u01 = _mm_unpacklo_epi16(r0, r1);
    __m128i const u23 = _mm_unpacklo_epi16(r2, r3);
    return {.c01 = _mm_unpacklo_epi32(u01, u23), .c23 = _mm_unpackhi_epi32(u01, u23)};
}

// A horizontal edge's lines are its first and its fourth column: the rows are transposed.
[[nodiscard]] DeblockWindows deblock_horizontal_windows(
    Sample const* first,
    ptrdiff_t stride,
    bool wide_neg,
    bool wide_pos
) {
    __m128i const zero = _mm_setzero_si128();
    DeblockColumns const near_before = deblock_columns_of_rows(first - (4 * stride), stride);
    DeblockColumns const near_after = deblock_columns_of_rows(first, stride);
    __m128i first_before = _mm_slli_si128(near_before.c01, 8);
    __m128i last_before = _mm_unpackhi_epi64(zero, near_before.c23);
    if (wide_neg) {
        DeblockColumns const far = deblock_columns_of_rows(first - (8 * stride), stride);
        first_before = _mm_unpacklo_epi64(far.c01, near_before.c01);
        last_before = _mm_unpackhi_epi64(far.c23, near_before.c23);
    }
    __m128i first_after = _mm_move_epi64(near_after.c01);
    __m128i last_after = _mm_unpackhi_epi64(near_after.c23, zero);
    if (wide_pos) {
        DeblockColumns const far = deblock_columns_of_rows(first + (4 * stride), stride);
        first_after = _mm_unpacklo_epi64(near_after.c01, far.c01);
        last_after = _mm_unpackhi_epi64(near_after.c23, far.c23);
    }
    return {
        .before = yy_set_m128i(last_before, first_before),
        .after = yy_set_m128i(last_after, first_after),
    };
}

// The filter's thresholds of every compare lane for the edge's `q_thresh` and `side_thresh`.
[[nodiscard]] __m256i deblock_choice_thresholds(DeblockEdgeParams const& params, int cap) {
    __m256i const side = _mm256_set1_epi16(static_cast<int16_t>(params.side_thresh));
    __m256i const q = _mm256_set1_epi16(static_cast<int16_t>(params.q_thresh));
    __m256i const value = _mm256_min_epu16(
        _mm256_blendv_epi8(side, q, deblock_load_lanes_256(deblock_tl_is_q)),
        deblock_load_lanes_256(deblock_tl_value_cap)
    );
    __m256i const thresholds = _mm256_adds_epu16(
        _mm256_mullo_epi16(value, deblock_load_lanes_256(deblock_tl_a)),
        _mm256_mulhi_epu16(value, deblock_load_lanes_256(deblock_tl_f))
    );
    return _mm256_or_si256(
        thresholds,
        deblock_load_lanes_256(deblock_switched_off[static_cast<size_t>(cap)])
    );
}

// AVM's filt_choice_highbd, for the preconditions `deblock_filter_choice` documents and the
// checks that come before its measures (neither threshold zero, the positive side at least as
// long as the negative one). `max_neg` and `max_pos` are the filters' longest lengths.
[[nodiscard]] int deblock_filter_choice(
    DeblockWindows const& w,
    DeblockEdgeParams const& params,
    int max_neg,
    int max_pos
) {
    // Samples -4 to 3 of both lines, and their second differences in lanes 2 to 5.
    __m256i const c = _mm256_castpd_si256(
        _mm256_shuffle_pd(_mm256_castsi256_pd(w.before), _mm256_castsi256_pd(w.after), 0x5)
    );
    __m256i const second = _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_add_epi16(_mm256_slli_si256(c, 2), _mm256_srli_si256(c, 2)),
        _mm256_add_epi16(c, c)
    ));
    // End deviation at distance k: |(s[ref] - s[ref -+ k]) - k * (s[ref] - s[ref -+ 1])| with
    // the reference sample next to the edge on its side.
    __m256i const before_ref = _mm256_shuffle_epi8(c, deblock_load_lanes_256(deblock_bc_3));
    __m256i const before_step =
        _mm256_sub_epi16(before_ref, _mm256_shuffle_epi8(c, deblock_load_lanes_256(deblock_bc_2)));
    __m256i const before_dev = _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_sub_epi16(before_ref, w.before),
        _mm256_mullo_epi16(before_step, deblock_load_lanes_256(deblock_kk_neg))
    ));
    __m256i const after_ref = _mm256_shuffle_epi8(c, deblock_load_lanes_256(deblock_bc_4));
    __m256i const after_step =
        _mm256_sub_epi16(after_ref, _mm256_shuffle_epi8(c, deblock_load_lanes_256(deblock_bc_5)));
    __m256i const after_dev = _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_sub_epi16(after_ref, w.after),
        _mm256_mullo_epi16(after_step, deblock_load_lanes_256(deblock_kk_pos))
    ));

    // The pool: the deviations of both sides at one distance meet in one lane, the second
    // differences' max and sum in two more.
    __m128i const gate = _mm_loadu_si128(
        reinterpret_cast<__m128i const*>(deblock_neg_gate[static_cast<size_t>(max_neg)].v.data())
    );
    __m128i const deviations = _mm_max_epu16(
        _mm_and_si128(deblock_mean_of_lines(before_dev), gate),
        _mm_shuffle_epi8(
            deblock_mean_of_lines(after_dev),
            _mm256_castsi256_si128(deblock_load_lanes_256(deblock_reverse_lanes))
        )
    );
    __m128i const sd = deblock_mean_of_lines(second);
    __m128i const sd_a =
        _mm_shuffle_epi8(sd, _mm256_castsi256_si128(deblock_load_lanes_256(deblock_second_a)));
    __m128i const sd_b =
        _mm_shuffle_epi8(sd, _mm256_castsi256_si128(deblock_load_lanes_256(deblock_second_b)));
    __m128i const pool = _mm_blend_epi16(
        _mm_blend_epi16(deviations, _mm_max_epu16(sd_a, sd_b), 0x20),
        _mm_add_epi16(sd_a, sd_b),
        0x40
    );
    __m256i const measures = _mm256_shuffle_epi8(
        _mm256_broadcastsi128_si256(pool),
        deblock_load_lanes_256(deblock_pool_shuffle)
    );

    int const cap = deblock_cap_of_max_pos[static_cast<size_t>(max_pos)];
    __m256i const thresholds = deblock_choice_thresholds(params, cap);
    // A lane trips when its measure is above its threshold (unsigned): the saturating
    // difference is not zero.
    __m256i const quiet =
        _mm256_cmpeq_epi16(_mm256_subs_epu16(measures, thresholds), _mm256_setzero_si256());
    uint32_t const tripped = ~static_cast<uint32_t>(_mm256_movemask_epi8(quiet));
    auto const lane = static_cast<size_t>(
        std::countr_zero(tripped | (uint32_t{1} << (2 * deblock_choice_lanes))) / 2
    );
    return lane < deblock_choice_lanes ? deblock_choice_result[lane]
                                       : deblock_cap_result[static_cast<size_t>(cap)];
}

struct DeblockWidths {
    int before = 0; // samples changed before the edge
    int after = 0; // samples changed after it
};

// The 16-bit factor of the sample at distance `i` from the edge, for a filter `w` samples long:
// `deblock_w_mult[w - 1] * (w - i)`, as `mulhrs` takes it (`<< 4`: its rounding is by 15 bits, the
// scalar one's by 11), and zero past the filter's length (and for a side that is not changed).
constexpr int deblock_distance_factor(int w, int i) {
    return i < w ? (deblock_factor_mult[static_cast<size_t>(w - 1)] * (w - i)) << 4 : 0;
}

// The factors of the eight samples before the edge (the sample next to it is the last lane) and
// of the eight after it, for each filter length 0 to 8.
constexpr std::array<DeblockLanes<int16_t, 8>, 9> deblock_factors_before = [] {
    std::array<DeblockLanes<int16_t, 8>, 9> out{};
    for (int w = 1; w <= 8; ++w) {
        for (int n = 0; n < 8; ++n) {
            out[static_cast<size_t>(w)].v[static_cast<size_t>(n)] =
                static_cast<int16_t>(deblock_distance_factor(w, 7 - n));
        }
    }
    return out;
}();
constexpr std::array<DeblockLanes<int16_t, 8>, 9> deblock_factors_after = [] {
    std::array<DeblockLanes<int16_t, 8>, 9> out{};
    for (int w = 1; w <= 8; ++w) {
        for (int n = 0; n < 8; ++n) {
            out[static_cast<size_t>(w)].v[static_cast<size_t>(n)] =
                static_cast<int16_t>(deblock_distance_factor(w, n));
        }
    }
    return out;
}();
// The factors of four rows (four lanes each) of a horizontal edge's side: group 0 is the rows
// 0 to 3 away from the edge, group 1 the rows 4 to 7.
constexpr std::array<std::array<DeblockLanes<int16_t, 16>, 2>, 9> deblock_factors_rows = [] {
    std::array<std::array<DeblockLanes<int16_t, 16>, 2>, 9> out{};
    for (int w = 1; w <= 8; ++w) {
        for (int g = 0; g < 2; ++g) {
            for (size_t j = 0; j < 4; ++j) {
                for (size_t col = 0; col < 4; ++col) {
                    out[static_cast<size_t>(w)][static_cast<size_t>(g)].v[(4 * j) + col] =
                        static_cast<int16_t>(
                            deblock_distance_factor(w, (4 * g) + static_cast<int>(j))
                        );
                }
            }
        }
    }
    return out;
}();
// +1 for a lane before the edge (the filter adds), -1 after it (it subtracts).
constexpr DeblockLanes<int16_t, 16> deblock_add_before_sub_after{
    {1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1},
};

[[nodiscard]] __m128i deblock_load_factors(DeblockLanes<int16_t, 8> const& lanes) {
    return xx_loadu_128(lanes.v.data());
}

// The four lines' bounded deltas, `Clip3(4 * (3 * (s[0] - s[-1]) - (s[1] - s[-2])), -limit,
// limit)`, as 32-bit lanes.
[[nodiscard]] __m128i deblock_clamp_deltas(__m128i delta4, int limit) {
    __m128i const bound = _mm_set1_epi32(limit);
    return _mm_min_epi32(_mm_max_epi32(delta4, _mm_sub_epi32(_mm_setzero_si128(), bound)), bound);
}

// Whether four 32-bit deltas fit 16 bits.
[[nodiscard]] bool deblock_fit_16_bits(__m128i delta) {
    __m128i const over = _mm_cmpgt_epi32(_mm_abs_epi32(delta), _mm_set1_epi32(0x7FFF));
    return _mm_testz_si128(over, over) != 0;
}

[[nodiscard]] __m256i deblock_line_samples(Sample const* p, bool wide_neg, bool wide_pos) {
    return yy_set_m128i(deblock_load_after(p, wide_pos), deblock_load_before(p, wide_neg));
}

// Writes the changed halves of a line: the eight samples before the edge when `write_neg`
// (the last four when the filter before the edge reads only those) and the ones after it.
void deblock_store_line(
    Sample* p,
    __m256i v,
    bool write_neg,
    bool write_pos,
    bool wide_neg,
    bool wide_pos
) {
    if (write_neg) {
        __m128i const half = _mm256_castsi256_si128(v);
        if (wide_neg) {
            xx_storeu_128(p - 8, half);
        } else {
            xx_storeh_64(p - 4, half);
        }
    }
    if (write_pos) {
        __m128i const half = _mm256_extracti128_si256(v, 1);
        if (wide_pos) {
            xx_storeu_128(p, half);
        } else {
            xx_storel_64(p, half);
        }
    }
}

// A vertical edge: `first` is the first sample after the edge on the segment's first line.
// Returns false when a delta does not fit 16 bits.
[[nodiscard]] bool deblock_filter_vertical(
    Sample* first,
    ptrdiff_t stride,
    DeblockEdgeParams const& params,
    DeblockWidths widths,
    int limit
) {
    Sample* const line[4] = {first, first + stride, first + (2 * stride), first + (3 * stride)};
    // Samples -2 to 1 of each line against the weights of the delta, two lines to a register.
    __m128i const coefficients = _mm_setr_epi16(4, -12, 12, -4, 4, -12, 12, -4);
    __m128i const lines01 = _mm_unpacklo_epi64(xx_loadl_64(line[0] - 2), xx_loadl_64(line[1] - 2));
    __m128i const lines23 = _mm_unpacklo_epi64(xx_loadl_64(line[2] - 2), xx_loadl_64(line[3] - 2));
    __m128i const delta = deblock_clamp_deltas(
        _mm_hadd_epi32(
            _mm_madd_epi16(lines01, coefficients),
            _mm_madd_epi16(lines23, coefficients)
        ),
        limit
    );
    if (!deblock_fit_16_bits(delta)) {
        return false;
    }
    __m256i const deltas = _mm256_broadcastsi128_si256(_mm_packs_epi32(delta, delta));
    bool const wide_neg = params.filt_width_neg > 8;
    bool const wide_pos = params.filt_width_pos > 8;
    bool const write_neg = !params.is_lossless_neg;
    bool const write_pos = !params.is_lossless_pos;
    __m256i const factors = yy_set_m128i(
        deblock_load_factors(
            deblock_factors_after[static_cast<size_t>(write_pos ? widths.after : 0)]
        ),
        deblock_load_factors(
            deblock_factors_before[static_cast<size_t>(write_neg ? widths.before : 0)]
        )
    );
    __m256i const direction = yy_loadu_256(deblock_add_before_sub_after.v.data());
    __m256i const max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(params.depth)));
    constexpr std::array<DeblockLanes<uint8_t, 32> const*, 4>
        pick{&deblock_bc_0, &deblock_bc_1, &deblock_bc_2, &deblock_bc_3};
    for (size_t i = 0; i < 4; ++i) {
        __m256i const adjust = _mm256_sign_epi16(
            _mm256_mulhrs_epi16(
                _mm256_shuffle_epi8(deltas, deblock_load_lanes_256(*pick[i])),
                factors
            ),
            direction
        );
        __m256i const moved =
            _mm256_adds_epi16(deblock_line_samples(line[i], wide_neg, wide_pos), adjust);
        __m256i const clipped =
            _mm256_min_epi16(_mm256_max_epi16(moved, _mm256_setzero_si256()), max_value);
        deblock_store_line(line[i], clipped, write_neg, write_pos, wide_neg, wide_pos);
    }
    return true;
}

// The first `count` of four rows of a horizontal edge side, `step` apart, as one register of
// four columns each; the lanes of the other rows are zero. Only the rows the filter changes are
// read and written: the rows past them belong to the edges of another superblock row, which
// another thread may be filtering.
[[nodiscard]] __m256i deblock_load_rows(Sample const* row, ptrdiff_t step, int count) {
    __m128i const zero = _mm_setzero_si128();
    __m128i const r1 = count > 1 ? xx_loadl_64(row + step) : zero;
    __m128i const r2 = count > 2 ? xx_loadl_64(row + (2 * step)) : zero;
    __m128i const r3 = count > 3 ? xx_loadl_64(row + (3 * step)) : zero;
    return yy_set_m128i(_mm_unpacklo_epi64(r2, r3), _mm_unpacklo_epi64(xx_loadl_64(row), r1));
}

void deblock_store_rows(Sample* row, ptrdiff_t step, __m256i v, int count) {
    __m128i const lo = _mm256_castsi256_si128(v);
    __m128i const hi = _mm256_extracti128_si256(v, 1);
    xx_storel_64(row, lo);
    if (count > 1) {
        xx_storeh_64(row + step, lo);
    }
    if (count > 2) {
        xx_storel_64(row + (2 * step), hi);
    }
    if (count > 3) {
        xx_storeh_64(row + (3 * step), hi);
    }
}

// One side of a horizontal edge: `width` rows moved by the deltas (`subtract` after the edge).
void deblock_move_side(
    Sample* first_row,
    ptrdiff_t step,
    int width,
    bool subtract,
    __m256i delta,
    __m256i max_value
) {
    for (int group = 0; group * 4 < width; ++group) {
        Sample* const row = first_row + (static_cast<ptrdiff_t>(group) * 4 * step);
        __m256i const factors = yy_loadu_256(
            deblock_factors_rows[static_cast<size_t>(width)][static_cast<size_t>(group)].v.data()
        );
        __m256i const adjust = _mm256_mulhrs_epi16(delta, factors);
        int const count = std::min(4, width - (group * 4));
        __m256i const samples = deblock_load_rows(row, step, count);
        __m256i const moved =
            subtract ? _mm256_subs_epi16(samples, adjust) : _mm256_adds_epi16(samples, adjust);
        deblock_store_rows(
            row,
            step,
            _mm256_min_epi16(_mm256_max_epi16(moved, _mm256_setzero_si256()), max_value),
            count
        );
    }
}

// A horizontal edge: its four lines are four adjacent columns, so the deltas are four lanes and
// a row of the samples one factor times them. Returns false when a delta does not fit 16 bits.
[[nodiscard]] bool deblock_filter_horizontal(
    Sample* first,
    ptrdiff_t stride,
    DeblockEdgeParams const& params,
    DeblockWidths widths,
    int limit
) {
    __m128i const outer =
        _mm_sub_epi16(xx_loadl_64(first + stride), xx_loadl_64(first - (2 * stride)));
    __m128i const inner = _mm_sub_epi16(xx_loadl_64(first), xx_loadl_64(first - stride));
    // 3 * inner - outer, at most 4 * 4095 in magnitude; four times it can exceed 16 bits.
    __m128i const raw = _mm_slli_epi32(
        _mm_cvtepi16_epi32(_mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(inner, inner), inner), outer)),
        2
    );
    __m128i const delta = deblock_clamp_deltas(raw, limit);
    if (!deblock_fit_16_bits(delta)) {
        return false;
    }
    __m256i const deltas = _mm256_broadcastq_epi64(_mm_packs_epi32(delta, delta));
    __m256i const max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(params.depth)));
    if (!params.is_lossless_neg) {
        deblock_move_side(first - stride, -stride, widths.before, false, deltas, max_value);
    }
    if (!params.is_lossless_pos) {
        deblock_move_side(first, stride, widths.after, true, deltas, max_value);
    }
    return true;
}

} // namespace

void deblock_edge(EdgeDirection const dir, PlaneView const edge, DeblockEdgeParams const& params) {
    int const max_neg = params.filt_width_neg == 0 ? 0 : (params.filt_width_neg / 2) - 1;
    int const max_pos = (params.filt_width_pos / 2) - 1;
    if (params.q_thresh == 0 || params.side_thresh == 0 || max_pos < max_neg) {
        return;
    }
    bool const wide_neg = params.filt_width_neg > 8;
    bool const wide_pos = params.filt_width_pos > 8;
    bool const horizontal = dir == EdgeDirection::Horizontal;
    DeblockWindows const windows =
        horizontal ? deblock_horizontal_windows(edge.data, edge.stride, wide_neg, wide_pos)
                   : deblock_vertical_windows(edge.data, edge.stride, wide_neg, wide_pos);
    int const filter = deblock_filter_choice(windows, params, max_neg, max_pos);
    DeblockWidths const widths{
        .before = std::min(filter, (params.filt_width_neg / 2) - 1),
        .after = filter,
    };
    if (widths.before < 1 || widths.after < 1) {
        return;
    }
    int const limit =
        params.q_thresh
        * deblock_limit_mult[static_cast<size_t>(std::max(widths.before, widths.after) - 1)];
    bool const done = horizontal
                          ? deblock_filter_horizontal(edge.data, edge.stride, params, widths, limit)
                          : deblock_filter_vertical(edge.data, edge.stride, params, widths, limit);
    if (!done) {
        // A delta of a 12-bit extreme edge is beyond 16 bits: the scalar kernel does the edge.
        nyav2::deblock_edge(dir, edge, params);
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
