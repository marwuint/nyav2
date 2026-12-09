// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/avg.c

#pragma once

#include "Common/sample.hpp"

#include <cstdint>
#include <span>

namespace nyav2 {

// Signed prediction residuals (AVM's int16_t src_diff). Same view as ConstPlaneView, different
// element type.
using ResidualView = BasicPlaneView<int16_t const>;

// Coefficients are tran_low_t in AVM, which is int32_t in every build.
struct MinMax {
    int min = 0;
    int max = 0;
};

// Unnormalised 2D Hadamard transforms (avm_highbd_hadamard_{8x8,16x16,32x32}_c). Outputs are
// written in AVM's order.
void hadamard_8x8(ResidualView diff, std::span<int32_t> coeff) NY_PRE(
    diff.width == 8 && diff.height == 8
) NY_PRE(coeff.size() == 64);

void hadamard_16x16(ResidualView diff, std::span<int32_t> coeff) NY_PRE(
    diff.width == 16 && diff.height == 16
) NY_PRE(coeff.size() == 256);

void hadamard_32x32(ResidualView diff, std::span<int32_t> coeff) NY_PRE(
    diff.width == 32 && diff.height == 32
) NY_PRE(coeff.size() == 1024);

// Sum of absolute transformed differences (avm_satd_c). Any length.
[[nodiscard]] int satd(std::span<int32_t const> coeff);

// Rounded mean of a block (avm_highbd_avg_{4x4,8x8}_c).
[[nodiscard]] uint32_t avg_4x4(ConstPlaneView block) NY_PRE(block.width == 4 && block.height == 4);

[[nodiscard]] uint32_t avg_8x8(ConstPlaneView block) NY_PRE(block.width == 8 && block.height == 8);

// Smallest and largest absolute difference of two 8x8 blocks (avm_highbd_minmax_8x8_c).
[[nodiscard]] MinMax minmax_8x8(ConstPlaneView a, ConstPlaneView b) NY_PRE(
    a.width == 8 && a.height == 8
) NY_PRE(b.width == 8 && b.height == 8);

} // namespace nyav2
