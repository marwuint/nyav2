// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/x86/highbd_wiener_convolve_avx2.c
// (round_power_of_two_signed_avx2, highbd_clamp_epi16, and the pairing of symmetric taps of
// convolve_symmetric_highbd_13tap_avx2, apply_6tap_filtering and
// av2_convolve_symmetric_dual_highbd_7plus13tap_avx2); SVT-AV1's
// Source/Lib/ASM_AVX512/wiener_convolve_avx512.c takes 8-bit samples and the Wiener filter of
// AV1, so nothing of it carries to these loops.
//
// AVX-512 variants of `convolve_nonsep` and `convolve_nonsep_dual` (AV2 spec 7.20.3); the scalar
// kernels in restoration_kernels.cpp are their specification and restoration_kernels_avx2.cpp,
// which this file widens, has the changes from AVM that all share (the tap list of the config for
// any filter, runs of taps of one coefficient position as one term, two terms through one `madd` on
// interleaved samples, the rounding of `round_power_of_two_signed_avx2`). What 512 bits change:
// - A pass takes four rows of an 8 wide block, a row in each 128-bit lane: the pairs of
//   samples are two registers (the low and high unpacks, one lane per row) where AVX2 builds
//   one register of pairs from the unpacks of a single row. A block of 8 rows is two passes
//   instead of eight, and 1.4 times faster for it (423 against 587 cycles for an 8x8 luma
//   block). The loads of a tap are still one 128-bit load per row, so the ops saved are the
//   unpacks, the madds and the adds of the extra rows.
// - Blocks of another width, or of a height that is not a multiple of four, run the AVX2
//   variants. A 4 wide block was tried (four rows in 256 bits, all 16 samples in one
//   accumulator) and took as many cycles as AVX2's two passes (315 against 303): the loads of
//   a tap, 64 bits from each row, are what the time goes on, and four rows hold as many
//   loads as two passes of two. `pc_wiener_filter` is such blocks too (1975 cycles against
//   1741), and `pc_wiener_classify` is mostly the scalar sums and lookups of each block, so
//   the table keeps the AVX2 variants of both.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/restoration_kernels.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr size_t restoration512_max_terms = 48;
constexpr int restoration512_rows_per_pass = 4;

// One coefficient position and the offsets of up to two samples that share it (AVM's
// `pixel_offset_diffs` of a symmetric tap and its mirror). `second` is the plane of the tap:
// the samples are read from `src2` when set.
struct Restoration512Term {
    int pos = 0;
    int count = 0;
    bool second = false;
    std::array<ptrdiff_t, 2> offset{};
};

struct Restoration512Terms {
    std::array<Restoration512Term, restoration512_max_terms> term{};
    size_t count = 0;
    // The taps of (0, 0) that add their coefficient when the centre is subtracted.
    std::array<int, 4> dc_pos{};
    size_t dc_count = 0;
};

// Groups the consecutive taps of one position into terms of at most two samples.
void restoration512_add_terms(
    Restoration512Terms& terms,
    std::span<NonsepTap const> taps,
    ptrdiff_t stride,
    bool subtract_center,
    bool second
) {
    for (NonsepTap const& tap : taps) {
        if (subtract_center && tap.row == 0 && tap.col == 0) {
            terms.dc_pos[terms.dc_count++] = tap.pos;
            continue;
        }
        ptrdiff_t const offset = (static_cast<ptrdiff_t>(tap.row) * stride) + tap.col;
        if (terms.count > 0) {
            Restoration512Term& last = terms.term[terms.count - 1];
            if (last.second == second && last.pos == tap.pos && last.count == 1) {
                last.count = 2;
                last.offset[1] = offset;
                continue;
            }
        }
        terms.term[terms.count++] = {
            .pos = tap.pos,
            .count = 1,
            .second = second,
            .offset = {offset, 0},
        };
    }
}

// AVM's ROUND_POWER_OF_TWO_SIGNED.
[[nodiscard]] __m512i restoration512_round_signed(__m512i v_val_d, int bits) {
    __m512i const v_bias_d = _mm512_set1_epi32((1 << bits) >> 1);
    __m512i const v_sign_d = _mm512_srai_epi32(v_val_d, 31);
    __m512i const v_tmp_d = _mm512_add_epi32(_mm512_add_epi32(v_val_d, v_bias_d), v_sign_d);
    return _mm512_srai_epi32(v_tmp_d, static_cast<unsigned>(bits));
}

// Four rows of 8 samples, one in each 128-bit lane of a register.
[[nodiscard]] __m512i restoration512_load_rows(Sample const* src, ptrdiff_t stride) {
    __m256i const top = _mm256_inserti128_si256(
        _mm256_castsi128_si256(xx_loadu_128(src)),
        xx_loadu_128(src + stride),
        1
    );
    __m256i const bottom = _mm256_inserti128_si256(
        _mm256_castsi128_si256(xx_loadu_128(src + (2 * stride))),
        xx_loadu_128(src + (3 * stride)),
        1
    );
    return _mm512_inserti64x4(_mm512_castsi256_si512(top), bottom, 1);
}

// The pairs of two registers' samples for `madd`: the interleaves of the low halves and of the
// high halves of each row.
struct Restoration512Pairs {
    __m512i low;
    __m512i high;
};

[[nodiscard]] Restoration512Pairs restoration512_interleave(__m512i first, __m512i second) {
    return {
        .low = _mm512_unpacklo_epi16(first, second),
        .high = _mm512_unpackhi_epi16(first, second),
    };
}

struct Restoration512Plan {
    Restoration512Terms terms;
    // Two terms' coefficients, as the 16-bit pair `_mm512_madd_epi16` multiplies.
    std::array<int32_t, restoration512_max_terms / 2> pairs{};
    int32_t dc = 0;
    int prec_bits = 0;
    bool subtract_center = false;
    bool dual = false;
};

// The coefficient of every term, from `filter`.
void restoration512_set_coefficients(Restoration512Plan& plan, std::span<int16_t const> filter) {
    auto const coefficient = [&](size_t i) -> uint32_t {
        if (i >= plan.terms.count) {
            return 0;
        }
        return static_cast<uint16_t>(filter[static_cast<size_t>(plan.terms.term[i].pos)]);
    };
    for (size_t p = 0; (2 * p) < plan.terms.count; ++p) {
        plan.pairs[p] = static_cast<int32_t>(coefficient(2 * p) | (coefficient((2 * p) + 1) << 16));
    }
    plan.dc = 0;
    for (size_t i = 0; i < plan.terms.dc_count; ++i) {
        plan.dc += filter[static_cast<size_t>(plan.terms.dc_pos[i])];
    }
}

[[nodiscard]] Restoration512Plan restoration512_make_plan(
    NonsepFilterConfig const& config,
    ptrdiff_t stride,
    ptrdiff_t stride2,
    bool dual
) {
    Restoration512Plan plan;
    plan.prec_bits = config.prec_bits;
    plan.subtract_center = config.subtract_center;
    plan.dual = dual && !config.taps2.empty();
    restoration512_add_terms(plan.terms, config.taps, stride, config.subtract_center, false);
    if (plan.dual) {
        restoration512_add_terms(plan.terms, config.taps2, stride2, config.subtract_center, true);
    }
    return plan;
}

// One term of the lanes of pixels at `at`: the sum of its samples, less the centre once for
// each when the centre is subtracted.
[[nodiscard]] __m512i restoration512_term_value(
    Restoration512Term const& term,
    Sample const* at,
    ptrdiff_t stride,
    __m512i center,
    bool subtract_center
) {
    __m512i value = restoration512_load_rows(at + term.offset[0], stride);
    if (term.count == 2) {
        value = _mm512_add_epi16(value, restoration512_load_rows(at + term.offset[1], stride));
        if (subtract_center) {
            center = _mm512_add_epi16(center, center);
        }
    }
    return subtract_center ? _mm512_sub_epi16(value, center) : value;
}

// The samples a pass reads: the rows at `at` (and `at2` for the second plane), and the rows'
// centre samples.
struct Restoration512Source {
    Sample const* at;
    ptrdiff_t stride;
    Sample const* at2;
    ptrdiff_t stride2;
    __m512i center;
    __m512i center2;
};

// Calls `pass` with the coefficients of each pair of terms and the values of the two terms.
template<typename Pass>
void restoration512_for_each_pair(
    Restoration512Plan const& plan,
    Restoration512Source const& source,
    Pass&& pass
) {
    auto const value = [&](size_t i) {
        Restoration512Term const& term = plan.terms.term[i];
        if (term.second) {
            return restoration512_term_value(
                term,
                source.at2,
                source.stride2,
                source.center2,
                plan.subtract_center
            );
        }
        return restoration512_term_value(
            term,
            source.at,
            source.stride,
            source.center,
            plan.subtract_center
        );
    };
    for (size_t p = 0; (2 * p) < plan.terms.count; ++p) {
        pass(
            _mm512_set1_epi32(plan.pairs[p]),
            value(2 * p),
            (2 * p) + 1 < plan.terms.count ? value((2 * p) + 1) : _mm512_setzero_si512()
        );
    }
}

// Filters a block of 8 columns and a multiple of four rows: a row in each lane, the low and
// high halves of each row in two accumulators.
void restoration512_filter_block8(
    Restoration512Plan const& plan,
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    BitDepth depth
) {
    __m512i const dc = _mm512_set1_epi32(plan.dc);
    __m512i const zero = _mm512_setzero_si512();
    __m512i const max = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    auto const prec = static_cast<unsigned>(plan.prec_bits);
    for (int r = 0; r < src.height; r += restoration512_rows_per_pass) {
        Sample const* const at = src.data + (r * src.stride);
        Sample const* const at2 = src2.data + (r * src2.stride);
        __m512i const center = restoration512_load_rows(at, src.stride);
        __m512i const center2 = plan.dual ? restoration512_load_rows(at2, src2.stride) : zero;

        // The centre sample at 2^prec_bits, and the constant of the taps at the centre.
        Restoration512Pairs const start = restoration512_interleave(center, zero);
        __m512i acc_low = _mm512_add_epi32(_mm512_slli_epi32(start.low, prec), dc);
        __m512i acc_high = _mm512_add_epi32(_mm512_slli_epi32(start.high, prec), dc);
        restoration512_for_each_pair(
            plan,
            Restoration512Source{
                .at = at,
                .stride = src.stride,
                .at2 = at2,
                .stride2 = src2.stride,
                .center = center,
                .center2 = center2,
            },
            [&](__m512i coefficients, __m512i first, __m512i second) {
                Restoration512Pairs const pairs = restoration512_interleave(first, second);
                acc_low = _mm512_add_epi32(acc_low, _mm512_madd_epi16(pairs.low, coefficients));
                acc_high = _mm512_add_epi32(acc_high, _mm512_madd_epi16(pairs.high, coefficients));
            }
        );

        // Round, and clip to the sample range.
        acc_low = restoration512_round_signed(acc_low, plan.prec_bits);
        acc_high = restoration512_round_signed(acc_high, plan.prec_bits);
        __m512i const rows = _mm512_min_epu16(_mm512_packus_epi32(acc_low, acc_high), max);
        Sample* const out = dst.data + (r * dst.stride);
        xx_storeu_128(out, _mm512_castsi512_si128(rows));
        xx_storeu_128(out + dst.stride, _mm512_extracti32x4_epi32(rows, 1));
        xx_storeu_128(out + (2 * dst.stride), _mm512_extracti32x4_epi32(rows, 2));
        xx_storeu_128(out + (3 * dst.stride), _mm512_extracti32x4_epi32(rows, 3));
    }
}

[[nodiscard]] bool restoration512_handles(ConstPlaneView src) {
    return src.width == 8 && src.height % restoration512_rows_per_pass == 0;
}

} // namespace

void convolve_nonsep(
    PlaneView const dst,
    ConstPlaneView const src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> const filter,
    BitDepth const depth
) {
    if (!restoration512_handles(src)) {
        avx2::convolve_nonsep(dst, src, config, filter, depth);
        return;
    }
    Restoration512Plan plan = restoration512_make_plan(config, src.stride, src.stride, false);
    restoration512_set_coefficients(plan, filter);
    restoration512_filter_block8(plan, dst, src, src, depth);
}

void convolve_nonsep_dual(
    PlaneView const dst,
    ConstPlaneView const src,
    ConstPlaneView const src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> const filter,
    BitDepth const depth
) {
    if (!restoration512_handles(src)) {
        avx2::convolve_nonsep_dual(dst, src, src2, config, filter, depth);
        return;
    }
    Restoration512Plan plan = restoration512_make_plan(config, src.stride, src2.stride, true);
    restoration512_set_coefficients(plan, filter);
    restoration512_filter_block8(plan, dst, src, src2, depth);
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
