// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.h (resolve_divisor_32)

#pragma once

#include "Common/div_lut.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace nyav2::detail {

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
