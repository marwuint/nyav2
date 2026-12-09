// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/enums.h, av2/common/common_data.h

#include "Common/tx_size.hpp"

#include "Common/block_size.hpp"

#include <algorithm>
#include <bit>

namespace nyav2 {

namespace {

// True when `value` is exactly two to the power `log2`.
constexpr bool is_power_of_two(int value, int log2) {
    return value > 0 && std::has_single_bit(static_cast<unsigned>(value))
           && std::countr_zero(static_cast<unsigned>(value)) == log2;
}

// The tables are independent copies of AVM data. These checks tie them to each other and to
// the block size tables, so a transcription slip fails the build before the oracle test runs.
constexpr bool tables_are_consistent() {
    for (size_t i = 0; i < tx_size_count; ++i) {
        TxSize const size{static_cast<uint8_t>(i)};
        int const wide = tx_width(size);
        int const high = tx_height(size);
        if (!is_power_of_two(wide, tx_width_log2(size))
            || !is_power_of_two(high, tx_height_log2(size))) {
            return false;
        }
        if (tx_width_unit(size) * 4 != wide || tx_height_unit(size) * 4 != high) {
            return false;
        }
        if (tx_area(size) != wide * high) {
            return false;
        }
        if (tx_width(square_tx_size(size)) != std::min(wide, high)
            || tx_width(square_up_tx_size(size)) != std::max(wide, high)) {
            return false;
        }
        // Coefficients beyond 32 in either direction are zeroed, so they do not count.
        int const coded_pels = std::min(wide, 32) * std::min(high, 32);
        if (!is_power_of_two(coded_pels, tx_log2_minus4(size) + 4)) {
            return false;
        }
        if (tx_width(tx_size_horz(size)) != wide || tx_height(tx_size_vert(size)) != high) {
            return false;
        }
    }
    for (size_t i = 0; i < block_size_count; ++i) {
        BlockSize const size{static_cast<uint8_t>(i)};
        TxSize const rect = max_rect_tx_size(size);
        if (tx_width(rect) != std::min(block_width(size), 64)
            || tx_height(rect) != std::min(block_height(size), 64)) {
            return false;
        }
        TxSize const lossless = lossless_max_tx_size(size);
        if (tx_width(lossless) != std::min(block_width(size), 32)
            || tx_height(lossless) != std::min(block_height(size), 32)) {
            return false;
        }
        if (tx_width(max_tx_size(size)) != tx_height(max_tx_size(size))) {
            return false;
        }
    }
    return true;
}

static_assert(tables_are_consistent());

} // namespace

} // namespace nyav2
