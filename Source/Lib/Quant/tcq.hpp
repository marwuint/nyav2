// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/quant_common.c, av2/common/quant_common.h

#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>

namespace nyav2 {

// Which trellis the quantizer runs; numeric values equal AVM's TCQ mode enum. Only the 8-state
// scheme exists. The sequence header's TcqMode (enable_tcq) is a separate type.
enum class TcqScheme : uint8_t {
    Disable, // tcq off
    EightState, // tcq on for every frame
    EightStateKeyAltref, // tcq on for key/altref frames
};

// AVM: TCQ_MAX_STATES.
inline constexpr int tcq_max_states = 8;

// A trellis state packs the mode in bits 8 and up and the state index in the low byte.
inline constexpr int tcq_mode_shift = 8;
inline constexpr int tcq_state_mask = 0xFF;

// Parity of a quantized absolute level.
[[nodiscard]] constexpr int tcq_parity(int abs_level) NY_PRE(abs_level >= 0) {
    return abs_level & 1;
}

[[nodiscard]] constexpr int tcq_init_state(TcqScheme mode) {
    return static_cast<int>(mode) << tcq_mode_shift;
}

// State after coding a level of `abs_level` from `cur_state`. Only the 8-state scheme moves;
// other modes stay in their initial state. A state index outside the table restarts at 0.
[[nodiscard]] constexpr int tcq_next_state(int cur_state, int abs_level) NY_PRE(
    cur_state >= 0
) NY_PRE(abs_level >= 0) {
    int const mode = cur_state >> tcq_mode_shift;
    int state = cur_state & tcq_state_mask;
    int const next_mode = mode << tcq_mode_shift;

    if (mode != static_cast<int>(TcqScheme::EightState)) {
        return next_mode;
    }

    constexpr std::array<std::array<uint8_t, 2>, tcq_max_states> next_state_lut_8st{{
        {0, 4},
        {4, 0},
        {1, 5},
        {5, 1},
        {6, 2},
        {2, 6},
        {7, 3},
        {3, 7},
    }};

    if (state >= tcq_max_states) {
        state = 0;
    }
    return next_mode
           | next_state_lut_8st[static_cast<size_t>(state)]
                               [static_cast<size_t>(tcq_parity(abs_level))];
}

} // namespace nyav2
