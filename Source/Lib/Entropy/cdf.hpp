// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/prob.h, avm_dsp/entcode.c

#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// An adaptive CDF is stored inverted (`icdf`, see AVM_ICDF) in 16-bit slots:
//   [0, n)        inverse cumulative probabilities; slot n - 1 is always 0
//   [n]           adaptation counter, saturating at 32
//   [n + 1, n + 4) the three adaptation rate offsets, picked by the counter
// where n is the alphabet size, 2 to 16.
using CdfProb = uint16_t;

inline constexpr int cdf_prob_bits = 15;
inline constexpr int cdf_prob_top = 32768;
inline constexpr int min_alphabet_size = 2;
inline constexpr int max_alphabet_size = 16;

// CDF_SIZE(n): slots needed for an alphabet of n symbols.
[[nodiscard]] constexpr size_t cdf_size(int const nsymbs) {
    return static_cast<size_t>(nsymbs) + 4;
}

template<size_t N>
using Cdf = std::array<CdfProb, N + 4>;

// AVM_ICDF(x): converts between a cumulative probability and its inverse.
[[nodiscard]] constexpr CdfProb icdf(int const x) NY_PRE(x >= 0 && x <= cdf_prob_top) {
    return static_cast<CdfProb>(cdf_prob_top - x);
}

// AVM_PARAn(a, b, c): the three rate offsets for alphabet size `nsymbs`, from the raw trained
// triplet (each in -2 to 1).
[[nodiscard]] constexpr std::array<CdfProb, 3> para_rates(
    int const nsymbs,
    int const a,
    int const b,
    int const c
) NY_PRE(nsymbs >= 2 && nsymbs <= 8) {
    int const base = nsymbs <= 3 ? 2 : 3;
    return {
        static_cast<CdfProb>(a + base),
        static_cast<CdfProb>(b + base + 1),
        static_cast<CdfProb>(c + base + 2),
    };
}

// AVM_CDFn(a0, ..., a(n-2)) followed by the three rate slots (AVM_PARAn): declares an adaptive
// CDF from its strictly increasing cumulative counts in (0, 32768), with the counter at zero.
template<size_t N>
[[nodiscard]] constexpr Cdf<N> make_cdf(
    std::array<int, N - 1> const& cumulative,
    std::array<CdfProb, 3> const& rates
) {
    static_assert(N >= min_alphabet_size && N <= max_alphabet_size);
    Cdf<N> cdf{};
    for (size_t i = 0; i < N - 1; ++i) {
        cdf[i] = icdf(cumulative[i]);
    }
    cdf[N - 1] = icdf(cdf_prob_top);
    cdf[N] = 0;
    for (size_t i = 0; i < rates.size(); ++i) {
        cdf[N + 1 + i] = rates[i];
    }
    return cdf;
}

// av2_prob_inc_tbl[nsym - 2][n]; slots at or past nsym are never read and stay zero.
inline constexpr std::array<std::array<uint16_t, 16>, 15> prob_inc_tbl{
    {
        {8, 0},
        {10, 5, 0},
        {12, 8, 4, 0},
        {12, 9, 6, 3, 0},
        {13, 10, 8, 5, 2, 0},
        {13, 11, 9, 6, 4, 2, 0},
        {14, 12, 10, 8, 6, 4, 2, 0},
        {14, 12, 10, 8, 7, 5, 3, 1, 0},
        {14, 12, 11, 9, 8, 6, 4, 3, 1, 0},
        {14, 13, 11, 10, 8, 7, 5, 4, 2, 1, 0},
        {14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0},
        {14, 13, 12, 11, 9, 8, 7, 6, 4, 3, 2, 1, 0},
        {14, 13, 12, 11, 10, 9, 8, 6, 5, 4, 3, 2, 1, 0},
        {14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0},
        {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0},
    },
};

// od_ec_prob_scale(): scales an inverse CDF value to the coder's range `r`. `n` is the symbol
// index (or the index one past it) and `nsym` the alphabet size.
[[nodiscard]] constexpr unsigned prob_scale(
    uint16_t const p,
    unsigned const r,
    int const n,
    int const nsym
) NY_PRE(nsym >= 2 && nsym <= 16) NY_PRE(n >= 0 && n < nsym) {
    constexpr unsigned ec_prob_shift = 7;
    unsigned const rr = r >> 8U;
    unsigned pp = static_cast<unsigned>(p) >> ec_prob_shift;
    pp <<= 4U;
    pp += prob_inc_tbl[static_cast<size_t>(nsym - 2)][static_cast<size_t>(n)];
    return ((rr * pp) >> (7U - ec_prob_shift + 1U + 6U)) << 3U;
}

// update_cdf(): adapts `cdf` towards `val` after it was coded. The rate comes from the counter
// slot (three age classes) and the counter then saturates at 32.
constexpr void update_cdf(std::span<CdfProb> const cdf, int const val, int const nsymbs) NY_PRE(
    nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size
) NY_PRE(cdf.size() >= cdf_size(nsymbs)) NY_PRE(val >= 0 && val < nsymbs) {
    auto const n = static_cast<size_t>(nsymbs);
    unsigned const counter = cdf[n];
    size_t time_interval = 0;
    if (counter > 31) {
        time_interval = 2;
    } else if (counter > 15) {
        time_interval = 1;
    }
    unsigned const rate = 2U + cdf[n + 1 + time_interval];
    unsigned tmp = icdf(0);
    for (int i = 0; i < nsymbs - 1; ++i) {
        if (i == val) {
            tmp = 0;
        }
        CdfProb& slot = cdf[static_cast<size_t>(i)];
        unsigned const current = slot;
        if (tmp < current) {
            slot = static_cast<CdfProb>(current - ((current - tmp) >> rate));
        } else {
            slot = static_cast<CdfProb>(current + ((tmp - current) >> rate));
        }
    }
    if (counter < 32) {
        cdf[n] = static_cast<CdfProb>(counter + 1);
    }
}

} // namespace nyav2
