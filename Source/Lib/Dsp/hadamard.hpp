// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/avg.c

#pragma once

#include "Common/sample.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Coefficients are tran_low_t in AVM, which is int32_t in every build.
struct MinMax {
    int min = 0;
    int max = 0;
};

// True when a `size` x `size` Hadamard transform (8, 16 or 32) accepts these arguments: a
// difference block of that size and an output of exactly size * size coefficients.
[[nodiscard]] constexpr bool hadamard_args_valid(
    int size,
    ConstResidualView diff,
    size_t coeff_length
) {
    return diff.width == size && diff.height == size
           && coeff_length == static_cast<size_t>(size) * static_cast<size_t>(size);
}

// Unnormalised 2D Hadamard transforms (avm_highbd_hadamard_{8x8,16x16,32x32}_c). Outputs are
// written in AVM's order.
void hadamard_8x8(ConstResidualView diff, std::span<Coeff> coeff) NY_PRE(
    hadamard_args_valid(8, diff, coeff.size())
);

void hadamard_16x16(ConstResidualView diff, std::span<Coeff> coeff) NY_PRE(
    hadamard_args_valid(16, diff, coeff.size())
);

void hadamard_32x32(ConstResidualView diff, std::span<Coeff> coeff) NY_PRE(
    hadamard_args_valid(32, diff, coeff.size())
);

// Sum of absolute transformed differences (avm_satd_c). Any length.
[[nodiscard]] int satd(std::span<Coeff const> coeff);

// A block of whole 8x8 tiles, at most `max_hadamard_satd_side` on a side.
inline constexpr int max_hadamard_satd_side = 256;

[[nodiscard]] constexpr bool hadamard_satd_args_valid(ConstResidualView diff) {
    return diff.width >= 0 && diff.height >= 0 && diff.width % 8 == 0 && diff.height % 8 == 0
           && diff.width <= max_hadamard_satd_side && diff.height <= max_hadamard_satd_side;
}

// The sum, over the 8x8 tiles of `diff`, of `satd` of the tile's `hadamard_8x8`: what the
// searches' SATD of a residual block is, without the coefficients leaving the registers.
[[nodiscard]] int64_t hadamard_satd(ConstResidualView diff) NY_PRE(hadamard_satd_args_valid(diff));

[[nodiscard]] constexpr bool dc_v_h_satd_args_valid(
    ConstPlaneView source,
    std::span<Sample const> above,
    std::span<Sample const> left
) {
    return (source.width == 8 || source.width == 16) && (source.height == 8 || source.height == 16)
           && above.size() >= static_cast<size_t>(source.width)
           && left.size() >= static_cast<size_t>(source.height);
}

// The least whole-block SATD of the constant `dc`, the repeated row `above` and the repeated
// column `left`. Samples, edges and the DC predictor are at most 12 bits.
[[nodiscard]] uint32_t min_dc_v_h_satd(
    ConstPlaneView source,
    Sample dc,
    std::span<Sample const> above,
    std::span<Sample const> left
) NY_PRE(dc_v_h_satd_args_valid(source, above, left));

// The AVX2 variants (hadamard_avx2.cpp): the same contracts and results.
namespace avx2 {

[[nodiscard]] int64_t hadamard_satd(ConstResidualView diff) NY_PRE(hadamard_satd_args_valid(diff));

[[nodiscard]] uint32_t min_dc_v_h_satd(
    ConstPlaneView source,
    Sample dc,
    std::span<Sample const> above,
    std::span<Sample const> left
) NY_PRE(dc_v_h_satd_args_valid(source, above, left));

void hadamard_8x8(ConstResidualView diff, std::span<Coeff> coeff) NY_PRE(
    hadamard_args_valid(8, diff, coeff.size())
);

[[nodiscard]] int satd(std::span<Coeff const> coeff);

} // namespace avx2

// The AVX-512 variants (hadamard_avx512.cpp): the same contracts and results.
namespace avx512 {

[[nodiscard]] int64_t hadamard_satd(ConstResidualView diff) NY_PRE(hadamard_satd_args_valid(diff));

} // namespace avx512

// Rounded mean of a block (avm_highbd_avg_{4x4,8x8}_c).
[[nodiscard]] uint32_t avg_4x4(ConstPlaneView block) NY_PRE(block.width == 4 && block.height == 4);

[[nodiscard]] uint32_t avg_8x8(ConstPlaneView block) NY_PRE(block.width == 8 && block.height == 8);

// Smallest and largest absolute difference of two 8x8 blocks (avm_highbd_minmax_8x8_c).
[[nodiscard]] MinMax minmax_8x8(ConstPlaneView a, ConstPlaneView b) NY_PRE(
    a.width == 8 && a.height == 8
) NY_PRE(b.width == 8 && b.height == 8);

} // namespace nyav2
