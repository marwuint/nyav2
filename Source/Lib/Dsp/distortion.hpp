// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/sad.c, avm_dsp/sse.c, avm_dsp/variance.c

#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

struct VarianceResult {
    uint32_t variance = 0;
    uint32_t sse = 0;
};

// Samples lie in [0, max_sample(depth)] for any depth up to 12 bits. A block has at most
// 256 x 256 samples, so a SAD fits 32 bits.
inline constexpr int max_distortion_side = 256;

// Two blocks of the same size, at most `max_distortion_side` on each side (`sad`, `sse`).
[[nodiscard]] constexpr bool block_pair_args_valid(ConstPlaneView a, ConstPlaneView b) {
    return a.width == b.width && a.height == b.height && a.width >= 0 && a.height >= 0
           && a.width <= max_distortion_side && a.height <= max_distortion_side;
}

// The same, and not empty (`variance`).
[[nodiscard]] constexpr bool variance_args_valid(ConstPlaneView a, ConstPlaneView b) {
    return block_pair_args_valid(a, b) && a.width > 0 && a.height > 0;
}

// Sum of absolute differences (avm_highbd_sadWxH_c for any W and H).
[[nodiscard]] uint32_t sad(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

// Sum of squared differences (avm_highbd_sse_c).
[[nodiscard]] int64_t sse(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

// Variance and SSE of the difference, scaled down to 8-bit range the way
// avm_highbd_{8,10,12}_varianceWxH_c does.
[[nodiscard]] VarianceResult variance(ConstPlaneView a, ConstPlaneView b, BitDepth depth) NY_PRE(
    variance_args_valid(a, b)
);

// The scaling of `variance`, from the sum of the differences and of their squares over
// `area` samples. Every variant of `variance` ends with it.
[[nodiscard]] VarianceResult variance_from_sums(
    int64_t sum,
    uint64_t sse,
    int64_t area,
    BitDepth depth
);

// The AVX2 variants (distortion_avx2.cpp): the same contracts and results.
namespace avx2 {

[[nodiscard]] uint32_t sad(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

[[nodiscard]] int64_t sse(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

[[nodiscard]] VarianceResult variance(ConstPlaneView a, ConstPlaneView b, BitDepth depth) NY_PRE(
    variance_args_valid(a, b)
);

} // namespace avx2

// The AVX-512 variants (distortion_avx512.cpp): the same contracts and results.
namespace avx512 {

[[nodiscard]] uint32_t sad(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

[[nodiscard]] int64_t sse(ConstPlaneView a, ConstPlaneView b) NY_PRE(block_pair_args_valid(a, b));

} // namespace avx512

} // namespace nyav2
