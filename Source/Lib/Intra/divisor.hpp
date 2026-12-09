// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.h (div_lut, resolve_divisor_32)

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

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
