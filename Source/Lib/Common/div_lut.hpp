// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.h (div_lut)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// Div_Lut, shared by the intra divisors, CfL and the global motion prediction of the frame
// header (AV2 spec 7.13.3.22).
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

} // namespace nyav2::detail
