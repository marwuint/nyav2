// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/scan.h, av2/common/scan.c

#include "Entropy/scan.hpp"

#include <array>
#include <cstddef>
#include <utility>

namespace nyav2 {

namespace {

// AVM spells out 2300 lines of tables; three rules reproduce every one of them exactly (the
// oracle test compares each entry). A scan is a list of raster positions of a width x height
// block.
enum class ScanMode : uint8_t {
    Diagonal, // anti-diagonals, each walked from its bottom-left end to its top-right end
    Column, // column by column, top to bottom
    Row, // raster order
};

inline constexpr size_t scan_mode_count = 3;

template<int Width, int Height>
struct ShapeTables {
    static constexpr size_t count = static_cast<size_t>(Width) * Height;
    using Table = std::array<int16_t, count>;

    std::array<Table, scan_mode_count> scan{};
    std::array<Table, scan_mode_count> iscan{};
};

template<int Width, int Height>
constexpr ShapeTables<Width, Height> make_tables() {
    ShapeTables<Width, Height> tables;
    auto& scan = tables.scan;

    size_t next = 0;
    for (int diagonal = 0; diagonal < Width + Height - 1; ++diagonal) {
        for (int row = Height - 1; row >= 0; --row) {
            int const column = diagonal - row;
            if (column >= 0 && column < Width) {
                scan[static_cast<size_t>(ScanMode::Diagonal)][next++] =
                    static_cast<int16_t>((row * Width) + column);
            }
        }
    }

    next = 0;
    for (int column = 0; column < Width; ++column) {
        for (int row = 0; row < Height; ++row) {
            scan[static_cast<size_t>(ScanMode::Column)][next++] =
                static_cast<int16_t>((row * Width) + column);
        }
    }

    for (size_t i = 0; i < ShapeTables<Width, Height>::count; ++i) {
        scan[static_cast<size_t>(ScanMode::Row)][i] = static_cast<int16_t>(i);
    }

    for (size_t mode = 0; mode < scan_mode_count; ++mode) {
        for (size_t i = 0; i < ShapeTables<Width, Height>::count; ++i) {
            tables.iscan[mode][static_cast<size_t>(scan[mode][i])] = static_cast<int16_t>(i);
        }
    }
    return tables;
}

template<int Width, int Height>
inline constexpr ShapeTables<Width, Height> shape_tables = make_tables<Width, Height>();

template<int Width, int Height>
ScanOrder shape_order(ScanMode const mode) {
    auto const index = static_cast<size_t>(mode);
    return {
        .scan = shape_tables<Width, Height>.scan[index],
        .iscan = shape_tables<Width, Height>.iscan[index],
    };
}

// One-dimensional transforms code the identity direction first: the vertical kernels
// (`VDct`...) scan row by row, the horizontal ones column by column. Every other type scans
// along the diagonals.
constexpr ScanMode scan_mode(TxType const type) {
    switch (type) {
    case TxType::VDct:
    case TxType::VAdst:
    case TxType::VFlipadst:
        return ScanMode::Row;
    case TxType::HDct:
    case TxType::HAdst:
    case TxType::HFlipadst:
        return ScanMode::Column;
    default:
        return ScanMode::Diagonal;
    }
}

} // namespace

ScanOrder scan_order(TxSize const size, TxType const type) {
    ScanMode const mode = scan_mode(type);
    // A 64-sample side is scanned as 32, so those sizes share the 32-sample tables.
    switch (size) {
    case TxSize::Tx4x4:
        return shape_order<4, 4>(mode);
    case TxSize::Tx8x8:
        return shape_order<8, 8>(mode);
    case TxSize::Tx16x16:
        return shape_order<16, 16>(mode);
    case TxSize::Tx32x32:
    case TxSize::Tx64x64:
        return shape_order<32, 32>(mode);
    case TxSize::Tx4x8:
        return shape_order<4, 8>(mode);
    case TxSize::Tx8x4:
        return shape_order<8, 4>(mode);
    case TxSize::Tx8x16:
        return shape_order<8, 16>(mode);
    case TxSize::Tx16x8:
        return shape_order<16, 8>(mode);
    case TxSize::Tx16x32:
    case TxSize::Tx16x64:
        return shape_order<16, 32>(mode);
    case TxSize::Tx32x16:
    case TxSize::Tx64x16:
        return shape_order<32, 16>(mode);
    case TxSize::Tx32x64:
    case TxSize::Tx64x32:
        return shape_order<32, 32>(mode);
    case TxSize::Tx4x16:
        return shape_order<4, 16>(mode);
    case TxSize::Tx16x4:
        return shape_order<16, 4>(mode);
    case TxSize::Tx8x32:
    case TxSize::Tx8x64:
        return shape_order<8, 32>(mode);
    case TxSize::Tx32x8:
    case TxSize::Tx64x8:
        return shape_order<32, 8>(mode);
    case TxSize::Tx4x32:
    case TxSize::Tx4x64:
        return shape_order<4, 32>(mode);
    case TxSize::Tx32x4:
    case TxSize::Tx64x4:
        return shape_order<32, 4>(mode);
    case TxSize::Invalid:
        break;
    }
    std::unreachable();
}

} // namespace nyav2
