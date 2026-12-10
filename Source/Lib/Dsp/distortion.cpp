// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/sad.c, avm_dsp/sse.c, avm_dsp/variance.c

#include "Dsp/distortion.hpp"

#include <cstdlib>

namespace nyav2 {

namespace {

// 2^(bd - 8): AVM's ROUND_POWER_OF_TWO(sum, bd - 8) divisor.
constexpr int64_t sum_scale(BitDepth const depth) {
    switch (depth) {
    case BitDepth::Eight:
        return 1;
    case BitDepth::Ten:
        return 4;
    case BitDepth::Twelve:
        return 16;
    }
    return 1;
}

} // namespace

uint32_t sad(ConstPlaneView const a, ConstPlaneView const b) {
    uint32_t total = 0;
    for (int y = 0; y < a.height; ++y) {
        Sample const* const row_a = a.data + (y * a.stride);
        Sample const* const row_b = b.data + (y * b.stride);
        for (int x = 0; x < a.width; ++x) {
            total += static_cast<uint32_t>(std::abs(row_a[x] - row_b[x]));
        }
    }
    return total;
}

int64_t sse(ConstPlaneView const a, ConstPlaneView const b) {
    int64_t total = 0;
    for (int y = 0; y < a.height; ++y) {
        Sample const* const row_a = a.data + (y * a.stride);
        Sample const* const row_b = b.data + (y * b.stride);
        for (int x = 0; x < a.width; ++x) {
            int32_t const diff = static_cast<int32_t>(row_a[x]) - static_cast<int32_t>(row_b[x]);
            total += static_cast<int64_t>(diff * diff);
        }
    }
    return total;
}

VarianceResult variance(ConstPlaneView const a, ConstPlaneView const b, BitDepth const depth) {
    int64_t total_sum = 0;
    uint64_t total_sse = 0;
    for (int y = 0; y < a.height; ++y) {
        Sample const* const row_a = a.data + (y * a.stride);
        Sample const* const row_b = b.data + (y * b.stride);
        int32_t row_sum = 0;
        for (int x = 0; x < a.width; ++x) {
            int const diff = row_a[x] - row_b[x];
            row_sum += diff;
            total_sse += static_cast<uint32_t>(diff * diff);
        }
        total_sum += row_sum;
    }
    return variance_from_sums(total_sum, total_sse, int64_t{a.width} * a.height, depth);
}

VarianceResult variance_from_sums(
    int64_t const total_sum,
    uint64_t const total_sse,
    int64_t const area,
    BitDepth const depth
) {
    // AVM scales by ROUND_POWER_OF_TWO(sum, bd - 8) and ROUND_POWER_OF_TWO(sse, 2 * (bd - 8)).
    // Written as division by a power of two; a negative sum floors like an arithmetic shift.
    int64_t const sum_divisor = sum_scale(depth);
    auto const sse_divisor = static_cast<uint64_t>(sum_divisor * sum_divisor);
    auto const scaled_sse = static_cast<uint32_t>((total_sse + (sse_divisor / 2)) / sse_divisor);
    int64_t const rounded_sum = total_sum + (sum_divisor / 2);
    int64_t sum_quotient = rounded_sum / sum_divisor;
    if (rounded_sum % sum_divisor < 0) {
        --sum_quotient;
    }
    auto const scaled_sum = static_cast<int>(sum_quotient);

    int64_t const mean_term = (int64_t{scaled_sum} * scaled_sum) / area;
    if (depth == BitDepth::Eight) {
        // AVM does not clamp at 8 bits.
        return {.variance = scaled_sse - static_cast<uint32_t>(mean_term), .sse = scaled_sse};
    }
    int64_t const var = static_cast<int64_t>(scaled_sse) - mean_term;
    return {.variance = var >= 0 ? static_cast<uint32_t>(var) : 0, .sse = scaled_sse};
}

} // namespace nyav2
