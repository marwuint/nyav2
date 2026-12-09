// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/av2_fwd_txfm2d.c (fwd_stxfm_c), av2/common/idct.c
// (inv_stxfm_c) and av2/common/av2_txfm.h (clamp_value)

#include "Transform/secondary.hpp"

#include "Common/sample.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

constexpr unsigned shift = 7;
constexpr unsigned half = (1U << shift) >> 1U;

// ROUND_POWER_OF_TWO_SIGNED: rounds the magnitude, so ties go away from zero.
[[nodiscard]] int round_shift_signed(int const value) {
    if (value < 0) {
        return -static_cast<int>((static_cast<unsigned>(-value) + half) >> shift);
    }
    return static_cast<int>((static_cast<unsigned>(value) + half) >> shift);
}

// clamp_value(value, 8 + bd): a signed range of bd + 8 bits.
[[nodiscard]] int clamp_to_coefficient_range(int const value, BitDepth const bit_depth) {
    auto const bits = static_cast<unsigned>(8 + bit_count(bit_depth));
    auto const limit = static_cast<int>(1U << (bits - 1U));
    return std::clamp(value, -limit, limit - 1);
}

} // namespace

std::span<int16_t const> ist_kernel(int const set, int const stx_idx, int const size_class) {
    size_t const index = extent(set, stx_kernels_per_set) + static_cast<size_t>(stx_idx);
    if (size_class == stx_size_4x4) {
        constexpr size_t matrix = extent(ist_4x4_rows, ist_4x4_width);
        return std::span<int16_t const>(ist_4x4_kernel).subspan(index * matrix, matrix);
    }
    constexpr size_t matrix = extent(ist_8x8_rows, ist_8x8_width);
    return std::span<int16_t const>(ist_8x8_kernel).subspan(index * matrix, matrix);
}

void forward_secondary_transform(
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    int const set,
    int const stx_idx,
    int const size_class,
    BitDepth const bit_depth
) {
    std::span<int16_t const> const kernel = ist_kernel(set, stx_idx, size_class);
    int const reduced_width = stx_input_count(size_class);
    int const reduced_height = stx_output_count(size_class);
    for (int j = 0; j < reduced_height; ++j) {
        int coef = 0;
        for (int i = 0; i < reduced_width; ++i) {
            coef += src[static_cast<size_t>(i)]
                    * kernel[extent(j, reduced_width) + static_cast<size_t>(i)];
        }
        dst[static_cast<size_t>(j)] =
            clamp_to_coefficient_range(round_shift_signed(coef), bit_depth);
    }
}

void inverse_secondary_transform(
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    int const set,
    int const stx_idx,
    int const size_class,
    BitDepth const bit_depth
) {
    std::span<int16_t const> const kernel = ist_kernel(set, stx_idx, size_class);
    int const reduced_width = stx_input_count(size_class);
    int const reduced_height = stx_output_count(size_class);
    for (int j = 0; j < reduced_width; ++j) {
        int resi = 0;
        for (int i = 0; i < reduced_height; ++i) {
            resi += src[static_cast<size_t>(i)]
                    * kernel[extent(i, reduced_width) + static_cast<size_t>(j)];
        }
        dst[static_cast<size_t>(j)] =
            clamp_to_coefficient_range(round_shift_signed(resi), bit_depth);
    }
}

} // namespace nyav2
