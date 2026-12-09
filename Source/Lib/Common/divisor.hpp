// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.h (div_lut, resolve_divisor_32,
// resolve_divisor_32_CfL)

#pragma once

#include "Common/bit_math.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace nyav2::detail {

// AVM: DIV_LUT_BITS, DIV_LUT_PREC_BITS, DIV_LUT_NUM.
inline constexpr int div_lut_bits = 7;
inline constexpr int div_lut_prec_bits = 9;
inline constexpr int div_lut_num = 128;

// AVM: div_lut, which is 2^16 / (128 + i) rounded to nearest. The directional intra oracle
// compares every entry with AVM's table.
inline constexpr std::array<uint16_t, div_lut_num + 1> div_lut = [] {
    std::array<uint16_t, div_lut_num + 1> lut{};
    uint32_t const numerator = 1U << static_cast<unsigned>(div_lut_bits + div_lut_prec_bits);
    for (size_t i = 0; i < lut.size(); ++i) {
        auto const d = static_cast<uint32_t>(div_lut_num + i);
        lut[i] = static_cast<uint16_t>((numerator + (d / 2)) / d);
    }
    return lut;
}();

// AVM: resolve_divisor_32. Returns y with 1 / d ~= y / 2^shift.
[[nodiscard]] constexpr int resolve_divisor_32(uint32_t d, int& shift) {
    shift = std::bit_width(d) - 1;
    uint32_t const e = d - std::bit_floor(d);
    uint32_t f = 0;
    if (shift > div_lut_bits) {
        auto const n = static_cast<unsigned>(shift - div_lut_bits);
        f = (e + (1U << (n - 1))) >> n;
    } else {
        f = e << static_cast<unsigned>(div_lut_bits - shift);
    }
    shift += div_lut_prec_bits;
    return div_lut[f];
}

} // namespace nyav2::detail

namespace nyav2 {

// AVM: resolve_divisor_32_CfL. Spec 7.13.3.25, resolve_division. Approximates (n << shift) / d
// with a table of reciprocals, and limits the magnitude to (2 << shift) - 1. Returns 0 if
// either `n` or `d` is zero.
[[nodiscard]] constexpr int resolve_division(int32_t n, int32_t d, int shift) NY_PRE(
    n != std::numeric_limits<int32_t>::min() && d >= 0 && shift >= 0 && shift <= 14
) {
    if (n == 0 || d == 0) {
        return 0;
    }
    bool const negative = n < 0;
    auto const magnitude_n = static_cast<uint32_t>(negative ? -n : n);
    auto const magnitude_d = static_cast<uint32_t>(d);
    int const shift_n = std::bit_width(magnitude_n) - 1;
    int const shift_d = std::bit_width(magnitude_d) - 1;

    // `value` scaled to `div_lut_bits` bits after its leading one, rounded when it has more.
    // The denominator drops its leading one first, the numerator keeps it.
    auto const to_table_bits = [](uint32_t value, int msb) {
        if (msb > detail::div_lut_bits) {
            auto const drop = static_cast<unsigned>(msb - detail::div_lut_bits);
            return static_cast<int>((value + (1U << (drop - 1))) >> drop);
        }
        return static_cast<int>(value << static_cast<unsigned>(detail::div_lut_bits - msb));
    };
    int const f_d = to_table_bits(magnitude_d - (1U << static_cast<unsigned>(shift_d)), shift_d);
    int const f_n = to_table_bits(magnitude_n, shift_n);

    int const limit = (2 * pow2(shift)) - 1;
    int const shift_add = shift_d - shift_n - shift;
    int result = 0;
    // The product div_lut[f_d] * f_n is at most 2^(div_lut_prec_bits + div_lut_bits + 1), so a
    // shift_add above 1 would shift it away entirely.
    if (shift_add <= 1) {
        int const total_shift = detail::div_lut_prec_bits + detail::div_lut_bits + shift_add;
        result = total_shift >= 0
                     ? (detail::div_lut[static_cast<size_t>(f_d)] * f_n) / pow2(total_shift)
                     : limit;
    }
    result = std::min(result, limit);
    return negative ? -result : result;
}

} // namespace nyav2
