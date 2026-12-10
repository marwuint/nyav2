// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/loopfilter.c (filt_choice_highbd and filt_generic_asym_highbd, which
// the code below runs for the four lines of a segment at once)
//
// AVX-512 variant of `deblock_edge`; the scalar kernel in deblock_kernels.cpp is its
// specification and deblock_kernels_avx2.cpp, which this file follows, explains the design
// (neither AVM nor SVT-AV1 has an x86 routine for AV2's deblocking filter, so both are written
// for this encoder). What AVX-512 changes:
// - Masked loads and stores replace the AVX2 variant's choice of a 128-bit or a 64-bit half per
//   side: a vertical edge's line is one 256-bit masked load of the sixteen samples across the
//   edge and one masked store of the samples the filter changes (and only those), so no width
//   has a path of its own.
// - The filter choice reads the first and the last line in one 512-bit register. A full-width
//   16-bit permute (`vpermw`) puts the reference samples next to the edge, the second
//   differences' neighbours and the reversed lanes where the arithmetic wants them, a two
//   source permute (`vpermt2w`) lays out the twelve measures of the choice's compare, and the
//   compare writes a mask register: the first lane that trips is a `tzcnt` of it.
// - The filter's thresholds are a mask-blend of the two inputs and a mask-move to switch a
//   stage off.
// - Two lines go through the filter in one 512-bit register, with 16-bit saturating adds and
//   subtracts under a mask for the two sides.
// A horizontal edge's lines are columns: its rows are transposed for the choice as in the AVX2
// variant and its filter is the AVX2 variant's (four rows of four columns to a register).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/deblock_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

// Copies of the scalar kernel's tables (inline variables in a header would be weak symbols here).
constexpr std::array<int, 8> deblock_factor_mult{85, 51, 37, 28, 23, 20, 17, 15};
constexpr std::array<int, 8> deblock_limit_mult{32, 25, 19, 19, 18, 18, 17, 17};

template<typename T, size_t N>
struct alignas(64) DeblockLanes {
    std::array<T, N> v;
};

template<typename T, size_t N>
[[nodiscard]] __m256i deblock_load_256(DeblockLanes<T, N> const& lanes) {
    return yy_loadu_256(lanes.v.data());
}

template<typename T, size_t N>
[[nodiscard]] __m512i deblock_load_512(DeblockLanes<T, N> const& lanes) {
    return zz_loadu_512(lanes.v.data());
}

// ---- The filter choice ----------------------------------------------------------------------

// DeblockLanes of the choice's compare, in the order the scalar choice tests them. Lane j compares
// one measure with one threshold, and the first lane that trips decides:
// `deblock_choice_result[j]`.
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
// A lane of a stage the positive side's filter is too short for is switched off.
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

// A lane's threshold is `value * a + floor(value * f / 16)`, with `value` the edge's side
// threshold or its q threshold (clamped to 16383 so that the 16-bit products do not wrap: every
// threshold of a clamped q is above any measure, the largest of which is 32760).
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
constexpr int deblock_q_cap = 16383;

template<typename F>
constexpr DeblockLanes<uint16_t, 16> deblock_lane_constants(F&& value) {
    DeblockLanes<uint16_t, 16> out{};
    for (size_t j = 0; j < 16; ++j) {
        out.v[j] = static_cast<uint16_t>(value(j));
    }
    return out;
}

constexpr auto deblock_threshold_a = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes ? deblock_threshold_lanes[j].a : 0;
});
constexpr auto deblock_threshold_f = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes ? deblock_threshold_lanes[j].f << 12 : 0;
});
constexpr auto deblock_value_cap = deblock_lane_constants([](size_t j) {
    return j < deblock_choice_lanes && deblock_threshold_lanes[j].uses_q ? deblock_q_cap : 0xFFFF;
});

constexpr __mmask16 deblock_q_lanes = [] {
    unsigned mask = 0;
    for (size_t j = 0; j < deblock_choice_lanes; ++j) {
        mask |= deblock_threshold_lanes[j].uses_q ? 1U << j : 0U;
    }
    return static_cast<__mmask16>(mask);
}();

// The lanes switched off for each cap: those of a later stage, and the four past the twelve.
constexpr std::array<__mmask16, 5> deblock_switched_off = [] {
    std::array<__mmask16, 5> out{};
    for (size_t cap = 0; cap < 5; ++cap) {
        unsigned mask = 0xF000;
        for (size_t j = 0; j < deblock_choice_lanes; ++j) {
            mask |= deblock_choice_stage[j] > deblock_cap_stage[cap] ? 1U << j : 0U;
        }
        out[cap] = static_cast<__mmask16>(mask);
    }
    return out;
}();

// The lanes of a line's sixteen samples across the edge are the samples -8 to 7 (lane 8 is the
// first one past the edge). The choice's registers hold two lines, the first in lanes 0 to 15
// and the last in lanes 16 to 31.
template<typename F>
constexpr DeblockLanes<uint16_t, 32> deblock_lane_table(F&& source) {
    DeblockLanes<uint16_t, 32> out{};
    for (size_t i = 0; i < 32; ++i) {
        out.v[i] = static_cast<uint16_t>(source(i % 16) + (i / 16 * 16));
    }
    return out;
}

// The reference sample next to the edge on a lane's side, and the one after it.
constexpr auto deblock_reference_lane = deblock_lane_table([](size_t i) {
    return i < 8 ? 7U : 8U;
});
constexpr auto deblock_step_lane = deblock_lane_table([](size_t i) {
    return i < 8 ? 6U : 9U;
});
// The neighbours of a lane for the second differences (the end lanes are never used).
constexpr auto deblock_left_lane = deblock_lane_table([](size_t i) {
    return i == 0 ? 0U : i - 1;
});
constexpr auto deblock_right_lane = deblock_lane_table([](size_t i) {
    return i == 15 ? 15U : i + 1;
});
// The distance of a lane's sample from the one next to the edge, `k` of the end deviations.
constexpr DeblockLanes<int16_t, 32> deblock_distance_lane = [] {
    DeblockLanes<int16_t, 32> out{};
    for (size_t i = 0; i < 32; ++i) {
        size_t const n = i % 16;
        out.v[i] = static_cast<int16_t>(n < 8 ? 7 - n : n - 8);
    }
    return out;
}();
// The second differences take lanes 6 to 9 (samples -2 to 1), where no end deviation is used.
constexpr __mmask32 deblock_second_lanes = 0x03C003C0;

constexpr DeblockLanes<uint16_t, 16> deblock_reversed_lane = deblock_lane_constants([](size_t j) {
    return 15 - j;
});
// The end deviations of the negative side's lanes 0 (distance 7), 1 (6), 3 (4) and 4 (3) are
// used when the side's longest filter allows it.
constexpr std::array<__mmask16, 9> deblock_neg_gate = [] {
    std::array<__mmask16, 9> out{};
    for (size_t m = 0; m < 9; ++m) {
        unsigned mask = 0xFFFF & ~0x1BU;
        mask |= m >= 7 ? 1U : 0U;
        mask |= m >= 6 ? 2U : 0U;
        mask |= m >= 4 ? 8U : 0U;
        mask |= m >= 3 ? 16U : 0U;
        out[m] = static_cast<__mmask16>(mask);
    }
    return out;
}();
// Compare lane j reads lane `deblock_measure_lane[j]` of the max (below 16) or of the sum (16 and
// up) of the line's mean lane and its mirror: the second differences' max in 6, their sum in 7 and
// the end deviations of both sides at distance 3, 4, 6 and 7 in 4, 3, 1 and 0.
constexpr DeblockLanes<uint16_t, 16> deblock_measure_lane{
    {6, 6, 16 + 7, 6, 16 + 7, 4, 16 + 7, 3, 16 + 7, 1, 16 + 7, 0, 6, 6, 6, 6},
};

// ---- The windows of a segment's two end lines ----------------------------------------------

// The samples across the edge that a line's filter reads: eight on a side whose filter is longer
// than 8, otherwise the four next to the edge.
[[nodiscard]] __mmask16 deblock_read_lanes(bool wide_neg, bool wide_pos) {
    return static_cast<__mmask16>((wide_neg ? 0x00FFU : 0x00F0U) | (wide_pos ? 0xFF00U : 0x0F00U));
}

// A vertical edge's line, `first` its first sample after the edge.
[[nodiscard]] __m256i deblock_load_line(Sample const* first, __mmask16 lanes) {
    return _mm256_maskz_loadu_epi16(lanes, first - 8);
}

[[nodiscard]] __m512i deblock_two_lines(__m256i first, __m256i second) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(first), second, 1);
}

[[nodiscard]] __m128i deblock_load_rows_64(Sample const* row, ptrdiff_t stride) {
    return _mm_castpd_si128(_mm_loadh_pd(
        _mm_castsi128_pd(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(row))),
        reinterpret_cast<double const*>(row + stride)
    ));
}

// Four rows of four columns as two registers: [c0 of the rows | c1] and [c2 | c3].
struct DeblockColumns {
    __m128i c01;
    __m128i c23;
};

[[nodiscard]] DeblockColumns deblock_columns_of_rows(Sample const* first, ptrdiff_t stride) {
    __m128i const r01 = deblock_load_rows_64(first, stride);
    __m128i const r23 = deblock_load_rows_64(first + (2 * stride), stride);
    // [r0 c0 r1 c0 r0 c1 r1 c1 ...] by row pair, then by column pair.
    __m128i const u0 = _mm_unpacklo_epi16(r01, _mm_srli_si128(r01, 8));
    __m128i const u1 = _mm_unpacklo_epi16(r23, _mm_srli_si128(r23, 8));
    return {.c01 = _mm_unpacklo_epi32(u0, u1), .c23 = _mm_unpackhi_epi32(u0, u1)};
}

// A horizontal edge's lines are its first and its fourth column, in the layout of two lines of a
// vertical one: the sixteen rows across the edge, the first line in lanes 0 to 15.
[[nodiscard]] __m512i deblock_horizontal_lines(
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
    return deblock_two_lines(
        _mm256_inserti128_si256(_mm256_castsi128_si256(first_before), first_after, 1),
        _mm256_inserti128_si256(_mm256_castsi128_si256(last_before), last_after, 1)
    );
}

// The filter's thresholds of every compare lane for the edge's `q_thresh` and `side_thresh`.
[[nodiscard]] __m256i deblock_choice_thresholds(DeblockEdgeParams const& params, int cap) {
    __m256i const side = _mm256_set1_epi16(static_cast<int16_t>(params.side_thresh));
    __m256i const q = _mm256_set1_epi16(static_cast<int16_t>(params.q_thresh));
    __m256i const value = _mm256_min_epu16(
        _mm256_mask_blend_epi16(deblock_q_lanes, side, q),
        deblock_load_256(deblock_value_cap)
    );
    __m256i const thresholds = _mm256_adds_epu16(
        _mm256_mullo_epi16(value, deblock_load_256(deblock_threshold_a)),
        _mm256_mulhi_epu16(value, deblock_load_256(deblock_threshold_f))
    );
    return _mm256_mask_mov_epi16(
        thresholds,
        deblock_switched_off[static_cast<size_t>(cap)],
        _mm256_set1_epi16(-1)
    );
}

// AVM's filt_choice_highbd, for the preconditions `deblock_filter_choice` documents and the
// checks that come before its measures (neither threshold zero, the positive side at least as
// long as the negative one). `lines` holds the first and the last line of the segment;
// `max_neg` and `max_pos` are the filters' longest lengths.
[[nodiscard]] int deblock_filter_choice(
    __m512i lines,
    DeblockEdgeParams const& params,
    int max_neg,
    int max_pos
) {
    // The end deviation at distance k on a lane's side is
    // |(s[ref] - s[ref -+ k]) - k * (s[ref] - s[ref -+ 1])|, the reference sample the one next
    // to the edge; the lanes of the second differences hold those instead.
    __m512i const reference =
        _mm512_permutexvar_epi16(deblock_load_512(deblock_reference_lane), lines);
    __m512i const step = _mm512_sub_epi16(
        reference,
        _mm512_permutexvar_epi16(deblock_load_512(deblock_step_lane), lines)
    );
    __m512i const deviation = _mm512_abs_epi16(_mm512_sub_epi16(
        _mm512_sub_epi16(reference, lines),
        _mm512_mullo_epi16(step, deblock_load_512(deblock_distance_lane))
    ));
    __m512i const second = _mm512_abs_epi16(_mm512_sub_epi16(
        _mm512_add_epi16(
            _mm512_permutexvar_epi16(deblock_load_512(deblock_left_lane), lines),
            _mm512_permutexvar_epi16(deblock_load_512(deblock_right_lane), lines)
        ),
        _mm512_add_epi16(lines, lines)
    ));
    __m512i const measures = _mm512_mask_blend_epi16(deblock_second_lanes, deviation, second);
    // The mean of the two lines' lanes (rounded up, as the scalar `(a + b + 1) / 2`), the
    // negative side's deviations that the filter's length does not allow set to zero, and the
    // lanes of both sides at the same distance (a lane and its mirror) met by max and by sum.
    __m256i const mean = _mm256_maskz_mov_epi16(
        deblock_neg_gate[static_cast<size_t>(max_neg)],
        _mm256_avg_epu16(_mm512_castsi512_si256(measures), _mm512_extracti64x4_epi64(measures, 1))
    );
    __m256i const mirrored =
        _mm256_permutexvar_epi16(deblock_load_256(deblock_reversed_lane), mean);
    __m256i const values = _mm256_permutex2var_epi16(
        _mm256_max_epu16(mean, mirrored),
        deblock_load_256(deblock_measure_lane),
        _mm256_add_epi16(mean, mirrored)
    );
    int const cap = deblock_cap_of_max_pos[static_cast<size_t>(max_pos)];
    __mmask16 const tripped =
        _mm256_cmpgt_epu16_mask(values, deblock_choice_thresholds(params, cap));
    auto const lane = static_cast<size_t>(
        std::countr_zero(static_cast<uint32_t>(tripped) | (1U << deblock_choice_lanes))
    );
    return lane < deblock_choice_lanes ? deblock_choice_result[lane]
                                       : deblock_cap_result[static_cast<size_t>(cap)];
}

// ---- The filter ------------------------------------------------------------------------------

struct DeblockWidths {
    int before = 0; // samples changed before the edge
    int after = 0; // samples changed after it
};

// The 16-bit factor of the sample at distance `i` from the edge, for a filter `w` samples long:
// `deblock_w_mult[w - 1] * (w - i)`, as `mulhrs` takes it (`<< 4`: its rounding is by 15 bits, the
// scalar one's by 11), and zero past the filter's length.
constexpr int deblock_distance_factor(int w, int i) {
    return i < w ? (deblock_factor_mult[static_cast<size_t>(w - 1)] * (w - i)) << 4 : 0;
}

// The factors of a vertical edge's sixteen lanes for the filter lengths before and after the
// edge (0 for a side that is not changed): the sample next to the edge is lane 7.
constexpr std::array<std::array<DeblockLanes<int16_t, 16>, 9>, 9> deblock_factors = [] {
    std::array<std::array<DeblockLanes<int16_t, 16>, 9>, 9> out{};
    for (int before = 0; before < 9; ++before) {
        for (int after = 0; after < 9; ++after) {
            for (int n = 0; n < 8; ++n) {
                auto& lanes = out[static_cast<size_t>(before)][static_cast<size_t>(after)].v;
                lanes[static_cast<size_t>(n)] =
                    static_cast<int16_t>(before > 0 ? deblock_distance_factor(before, 7 - n) : 0);
                lanes[static_cast<size_t>(n) + 8] =
                    static_cast<int16_t>(after > 0 ? deblock_distance_factor(after, n) : 0);
            }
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

// The lane of the delta of the line a lane of a register belongs to, for the registers that
// hold the lines 0 and 3 and the lines 1 and 2 (the deltas are lanes 0 to 3 of one register).
constexpr DeblockLanes<uint16_t, 32> deblock_delta_lanes_0_3 = [] {
    DeblockLanes<uint16_t, 32> out{};
    for (size_t i = 0; i < 32; ++i) {
        out.v[i] = i < 16 ? 0 : 3;
    }
    return out;
}();
constexpr DeblockLanes<uint16_t, 32> deblock_delta_lanes_1_2 = [] {
    DeblockLanes<uint16_t, 32> out{};
    for (size_t i = 0; i < 32; ++i) {
        out.v[i] = i < 16 ? 1 : 2;
    }
    return out;
}();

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

// Two lines through the filter: `samples` holds them (lanes 0 to 15 and 16 to 31) and `delta`
// their deltas in the same lanes.
[[nodiscard]] __m512i deblock_move_two_lines(
    __m512i samples,
    __m512i delta,
    __m512i factor,
    __m512i max_value
) {
    __m512i const adjust = _mm512_mulhrs_epi16(delta, factor);
    // Before the edge the filter adds, after it it subtracts.
    __m512i const moved =
        _mm512_mask_subs_epi16(_mm512_adds_epi16(samples, adjust), 0xFF00FF00, samples, adjust);
    return _mm512_min_epi16(_mm512_max_epi16(moved, _mm512_setzero_si512()), max_value);
}

[[nodiscard]] __m128i deblock_load_64(Sample const* p) {
    return _mm_loadl_epi64(reinterpret_cast<__m128i const*>(p));
}

// A vertical edge: `first` is the first sample after the edge on the segment's first line and
// `lines_0_3` the sixteen samples across the edge of its first and last line, loaded for the
// choice. Returns false when a delta does not fit 16 bits.
[[nodiscard]] bool deblock_filter_vertical(
    Sample* first,
    ptrdiff_t stride,
    __m512i lines_0_3,
    DeblockEdgeParams const& params,
    DeblockWidths widths,
    int limit
) {
    Sample* const line[4] = {first, first + stride, first + (2 * stride), first + (3 * stride)};
    // Samples -2 to 1 of each line against the weights of the delta, two lines to a register.
    __m128i const coefficients = _mm_setr_epi16(4, -12, 12, -4, 4, -12, 12, -4);
    __m128i const delta = deblock_clamp_deltas(
        _mm_hadd_epi32(
            _mm_madd_epi16(
                _mm_unpacklo_epi64(deblock_load_64(line[0] - 2), deblock_load_64(line[1] - 2)),
                coefficients
            ),
            _mm_madd_epi16(
                _mm_unpacklo_epi64(deblock_load_64(line[2] - 2), deblock_load_64(line[3] - 2)),
                coefficients
            )
        ),
        limit
    );
    if (!deblock_fit_16_bits(delta)) {
        return false;
    }
    __m512i const deltas = _mm512_castsi128_si512(_mm_packs_epi32(delta, delta));
    // A side that is not changed (lossless) has a length of 0 and no factors; a lane is written
    // when its factor is not zero.
    __m256i const lane_factors = deblock_load_256(
        deblock_factors[static_cast<size_t>(params.is_lossless_neg ? 0 : widths.before)]
                       [static_cast<size_t>(params.is_lossless_pos ? 0 : widths.after)]
    );
    __m512i const factor = _mm512_broadcast_i64x4(lane_factors);
    __m512i const max_value = _mm512_set1_epi16(static_cast<int16_t>(max_sample(params.depth)));
    __mmask16 const read = deblock_read_lanes(params.filt_width_neg > 8, params.filt_width_pos > 8);
    __mmask16 const write = _mm256_test_epi16_mask(lane_factors, lane_factors);
    __m512i const moved_0_3 = deblock_move_two_lines(
        lines_0_3,
        _mm512_permutexvar_epi16(deblock_load_512(deblock_delta_lanes_0_3), deltas),
        factor,
        max_value
    );
    __m512i const moved_1_2 = deblock_move_two_lines(
        deblock_two_lines(deblock_load_line(line[1], read), deblock_load_line(line[2], read)),
        _mm512_permutexvar_epi16(deblock_load_512(deblock_delta_lanes_1_2), deltas),
        factor,
        max_value
    );
    _mm256_mask_storeu_epi16(line[0] - 8, write, _mm512_castsi512_si256(moved_0_3));
    _mm256_mask_storeu_epi16(line[3] - 8, write, _mm512_extracti64x4_epi64(moved_0_3, 1));
    _mm256_mask_storeu_epi16(line[1] - 8, write, _mm512_castsi512_si256(moved_1_2));
    _mm256_mask_storeu_epi16(line[2] - 8, write, _mm512_extracti64x4_epi64(moved_1_2, 1));
    return true;
}

// The first `count` of four rows of a horizontal edge side, `step` apart, as one register of
// four columns each, with zero lanes for the other rows. Only the rows the filter
// changes are read and written: the rows past them belong to the edges of another superblock
// row, which another thread may be filtering.
[[nodiscard]] __m256i deblock_load_rows(Sample const* row, ptrdiff_t step, int count) {
    auto const load = [](Sample const* p) {
        return _mm_loadl_epi64(reinterpret_cast<__m128i const*>(p));
    };
    __m128i const zero = _mm_setzero_si128();
    __m128i const r1 = count > 1 ? load(row + step) : zero;
    __m128i const r2 = count > 2 ? load(row + (2 * step)) : zero;
    __m128i const r3 = count > 3 ? load(row + (3 * step)) : zero;
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi64(load(row), r1)),
        _mm_unpacklo_epi64(r2, r3),
        1
    );
}

void deblock_store_rows(Sample* row, ptrdiff_t step, __m256i v, int count) {
    __m128i const lo = _mm256_castsi256_si128(v);
    __m128i const hi = _mm256_extracti128_si256(v, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(row), lo);
    if (count > 1) {
        _mm_storeh_pd(reinterpret_cast<double*>(row + step), _mm_castsi128_pd(lo));
    }
    if (count > 2) {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(row + (2 * step)), hi);
    }
    if (count > 3) {
        _mm_storeh_pd(reinterpret_cast<double*>(row + (3 * step)), _mm_castsi128_pd(hi));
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
        __m256i const adjust = _mm256_mulhrs_epi16(
            delta,
            deblock_load_256(
                deblock_factors_rows[static_cast<size_t>(width)][static_cast<size_t>(group)]
            )
        );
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
        _mm_sub_epi16(deblock_load_64(first + stride), deblock_load_64(first - (2 * stride)));
    __m128i const inner = _mm_sub_epi16(deblock_load_64(first), deblock_load_64(first - stride));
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
    __m512i const lines =
        horizontal ? deblock_horizontal_lines(edge.data, edge.stride, wide_neg, wide_pos)
                   : deblock_two_lines(
                         deblock_load_line(edge.data, deblock_read_lanes(wide_neg, wide_pos)),
                         deblock_load_line(
                             edge.data + (3 * edge.stride),
                             deblock_read_lanes(wide_neg, wide_pos)
                         )
                     );
    int const filter = deblock_filter_choice(lines, params, max_neg, max_pos);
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
    bool const done =
        horizontal ? deblock_filter_horizontal(edge.data, edge.stride, params, widths, limit)
                   : deblock_filter_vertical(edge.data, edge.stride, lines, params, widths, limit);
    if (!done) {
        // A delta of a 12-bit extreme edge is beyond 16 bits: the scalar kernel does the edge.
        nyav2::deblock_edge(dir, edge, params);
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
