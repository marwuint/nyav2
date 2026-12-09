// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/quant_common.c

#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace nyav2 {
namespace {

// Q for qindex 0 to 24. Above that the table repeats every 24 steps, doubling each time.
constexpr std::array<uint16_t, 25> ac_qlookup = {
    64, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54, 55,
    57, 59, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78,
};

int32_t qlookup(int q_clamped) {
    if (q_clamped < 25) {
        return ac_qlookup[static_cast<size_t>(q_clamped)];
    }
    uint32_t const base = ac_qlookup[static_cast<size_t>(((q_clamped - 1) % 24) + 1)];
    auto const doublings = static_cast<uint32_t>((q_clamped - 1) / 24);
    return static_cast<int32_t>(base << doublings);
}

int32_t get_q(int qindex, int delta, BitDepth depth) {
    if (qindex == 0 && delta <= 0) {
        return ac_qlookup[0];
    }
    int const q_clamped = std::clamp(qindex + delta, 1, max_qindex(depth));
    return qlookup(q_clamped);
}

} // namespace

int32_t dc_quant(int qindex, int delta, int base_dc_delta_q, BitDepth depth) {
    return get_q(qindex, delta + base_dc_delta_q, depth);
}

int32_t ac_quant(int qindex, int delta, int base_ac_delta_q, BitDepth depth) {
    return get_q(qindex, delta + base_ac_delta_q, depth);
}

} // namespace nyav2
