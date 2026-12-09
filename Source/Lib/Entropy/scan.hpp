// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/scan.h, av2/common/scan.c

#pragma once

#include "Common/tx_size.hpp"

#include <cstdint>
#include <span>

namespace nyav2 {

// AVM: SCAN_ORDER. `scan[i]` is the raster position (row * width + column) of the i-th
// coefficient in coding order; `iscan` is its inverse. Both hold width * height entries,
// where a 64-sample side counts as 32 because only the low 32x32 coefficients are coded.
struct ScanOrder {
    std::span<int16_t const> scan;
    std::span<int16_t const> iscan;
};

// AVM: get_scan. The table is valid for the whole run of the program.
[[nodiscard]] ScanOrder scan_order(TxSize size, TxType type) NY_PRE(
    is_valid(size) && is_valid(type)
);

} // namespace nyav2
