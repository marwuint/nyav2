// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/enums.h, av2/common/common_data.h

#include "Common/block_size.hpp"

#include <bit>

namespace nyav2 {

namespace {

// True when `value` is exactly two to the power `log2`.
constexpr bool is_power_of_two(int value, int log2) {
    return value > 0 && std::has_single_bit(static_cast<unsigned>(value))
           && std::countr_zero(static_cast<unsigned>(value)) == log2;
}

// The tables are independent copies of AVM data. These checks tie them to each other, so a
// transcription slip in one of them fails the build before the oracle test runs.
constexpr bool tables_are_consistent() {
    for (size_t i = 0; i < block_size_count; ++i) {
        BlockSize const size{static_cast<uint8_t>(i)};
        int const wide = block_width_mi(size);
        int const high = block_height_mi(size);
        int const wide_log2 = block_width_mi_log2(size);
        int const high_log2 = block_height_mi_log2(size);
        int const pels_log2 = block_pels_log2(size);
        int const wide_px = block_width(size);
        int const high_px = block_height(size);
        if (!is_power_of_two(wide, wide_log2) || !is_power_of_two(high, high_log2)) {
            return false;
        }
        if (wide_px != wide * 4 || high_px != high * 4) {
            return false;
        }
        if (!is_power_of_two(wide_px * high_px, pels_log2)) {
            return false;
        }
        if (subsize(PartitionType::None, size) != size) {
            return false;
        }
    }
    return true;
}

static_assert(tables_are_consistent());

} // namespace

} // namespace nyav2
