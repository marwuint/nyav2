// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/enums.h, av2/common/common_data.h

#pragma once

#include "Common/block_size.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Numeric values equal AVM's TX_SIZE. The first five are square, the rest rectangular.
// NOLINTNEXTLINE(readability-enum-initial-value,cert-int09-c): Invalid keeps AVM's value 255.
enum class TxSize : uint8_t {
    Tx4x4,
    Tx8x8,
    Tx16x16,
    Tx32x32,
    Tx64x64,
    Tx4x8,
    Tx8x4,
    Tx8x16,
    Tx16x8,
    Tx16x32,
    Tx32x16,
    Tx32x64,
    Tx64x32,
    Tx4x16,
    Tx16x4,
    Tx8x32,
    Tx32x8,
    Tx16x64,
    Tx64x16,
    Tx4x32,
    Tx32x4,
    Tx8x64,
    Tx64x8,
    Tx4x64,
    Tx64x4,
    Invalid = 255,
};

// Numeric values equal AVM's TX_TYPE. The name gives the vertical kernel first, then the
// horizontal one; `V`/`H` types are identity in the other direction.
enum class TxType : uint8_t {
    DctDct, // DCT in both directions
    AdstDct, // ADST vertical, DCT horizontal
    DctAdst, // DCT vertical, ADST horizontal
    AdstAdst,
    FlipadstDct, // FLIPADST vertical, DCT horizontal
    DctFlipadst, // DCT vertical, FLIPADST horizontal
    FlipadstFlipadst,
    AdstFlipadst, // ADST vertical, FLIPADST horizontal
    FlipadstAdst, // FLIPADST vertical, ADST horizontal
    Idtx, // identity in both directions
    VDct, // DCT vertical, identity horizontal
    HDct, // identity vertical, DCT horizontal
    VAdst, // ADST vertical, identity horizontal
    HAdst, // identity vertical, ADST horizontal
    VFlipadst, // FLIPADST vertical, identity horizontal
    HFlipadst, // identity vertical, FLIPADST horizontal
};

// Numeric values equal AVM's TX_TYPE_1D.
enum class TxType1d : uint8_t {
    Dct1d,
    Adst1d,
    Flipadst1d,
    Idtx1d,
    Ddt1d,
};

// Numeric values equal AVM's TX_MODE.
enum class TxMode : uint8_t {
    Only4x4, // use only 4x4 transforms
    Largest, // the largest transform that fits the prediction unit
    Select, // transform size signalled per block
};

// AVM: TX_SIZES_ALL.
inline constexpr size_t tx_size_count = 25;
// AVM: TX_TYPES.
inline constexpr size_t tx_type_count = 16;
// AVM: TX_TYPES_1D.
inline constexpr size_t tx_type_1d_count = 5;
// AVM: TX_MODES.
inline constexpr size_t tx_mode_count = 3;

[[nodiscard]] constexpr size_t to_index(TxSize size) {
    return static_cast<size_t>(size);
}

[[nodiscard]] constexpr size_t to_index(TxType type) {
    return static_cast<size_t>(type);
}

[[nodiscard]] constexpr size_t to_index(TxMode mode) {
    return static_cast<size_t>(mode);
}

[[nodiscard]] constexpr bool is_valid(TxSize size) {
    return to_index(size) < tx_size_count;
}

[[nodiscard]] constexpr bool is_valid(TxType type) {
    return to_index(type) < tx_type_count;
}

[[nodiscard]] constexpr bool is_valid(TxMode mode) {
    return to_index(mode) < tx_mode_count;
}

namespace detail::tx_tables {

using enum TxSize;
using enum TxType1d;

// Tables keep AVM's row layout; clang-format would turn every entry into its own line.
// clang-format off

// Width and height in samples.
inline constexpr std::array<uint8_t, tx_size_count> wide{
    4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64, 4, 32, 8, 64, 4, 64,
};

inline constexpr std::array<uint8_t, tx_size_count> high{
    4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16, 32, 4, 64, 8, 64, 4,
};

// Width and height in units of 4 samples.
inline constexpr std::array<uint8_t, tx_size_count> wide_unit{
    1, 2, 4, 8, 16, 1, 2, 2, 4, 4, 8, 8, 16, 1, 4, 2, 8, 4, 16, 1, 8, 2, 16, 1, 16,
};

inline constexpr std::array<uint8_t, tx_size_count> high_unit{
    1, 2, 4, 8, 16, 2, 1, 4, 2, 8, 4, 16, 8, 4, 1, 8, 2, 16, 4, 8, 1, 16, 2, 16, 1,
};

inline constexpr std::array<uint8_t, tx_size_count> wide_log2{
    2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6, 2, 5, 3, 6, 2, 6,
};

inline constexpr std::array<uint8_t, tx_size_count> high_log2{
    2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4, 5, 2, 6, 3, 6, 2,
};

// Width times height.
inline constexpr std::array<uint16_t, tx_size_count> area{
    16, 64, 256, 1024, 4096, 32, 32, 128, 128, 512, 512, 2048, 2048, 64, 64, 256, 256, 1024,
    1024, 128, 128, 512, 512, 256, 256,
};

// Largest square transform that fits in a block.
inline constexpr std::array<TxSize, block_size_count> max_square{
    Tx4x4, Tx4x4, Tx4x4, Tx8x8, Tx8x8, Tx8x8, Tx16x16, Tx16x16, Tx16x16, Tx32x32, Tx32x32,
    Tx32x32, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx4x4, Tx4x4,
    Tx8x8, Tx8x8, Tx16x16, Tx16x16, Tx4x4, Tx4x4, Tx8x8, Tx8x8,
};

// Largest transform that fits in a block, rectangular allowed.
inline constexpr std::array<TxSize, block_size_count> max_rect{
    Tx4x4, Tx4x8, Tx8x4, Tx8x8, Tx8x16, Tx16x8, Tx16x16, Tx16x32, Tx32x16, Tx32x32, Tx32x64,
    Tx64x32, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx64x64, Tx4x16, Tx16x4,
    Tx8x32, Tx32x8, Tx16x64, Tx64x16, Tx4x32, Tx32x4, Tx8x64, Tx64x8,
};

// Same as max_rect, but capped at 32 for lossless coding.
inline constexpr std::array<TxSize, block_size_count> lossless_max{
    Tx4x4, Tx4x8, Tx8x4, Tx8x8, Tx8x16, Tx16x8, Tx16x16, Tx16x32, Tx32x16, Tx32x32, Tx32x32,
    Tx32x32, Tx32x32, Tx32x32, Tx32x32, Tx32x32, Tx32x32, Tx32x32, Tx32x32, Tx4x16, Tx16x4,
    Tx8x32, Tx32x8, Tx16x32, Tx32x16, Tx4x32, Tx32x4, Tx8x32, Tx32x8,
};

// Transform size left after splitting only the horizontal or only the vertical direction.
inline constexpr std::array<TxSize, tx_size_count> horz_map{
    Tx4x4, Tx8x8, Tx16x16, Tx32x32, Tx64x64, Tx4x4, Tx8x8, Tx8x8, Tx16x16, Tx16x16, Tx32x32,
    Tx32x32, Tx64x64, Tx4x4, Tx16x16, Tx8x8, Tx32x32, Tx16x16, Tx64x64, Tx4x4, Tx32x32, Tx8x8,
    Tx64x64, Tx4x4, Tx64x64,
};

inline constexpr std::array<TxSize, tx_size_count> vert_map{
    Tx4x4, Tx8x8, Tx16x16, Tx32x32, Tx64x64, Tx8x8, Tx4x4, Tx16x16, Tx8x8, Tx32x32, Tx16x16,
    Tx64x64, Tx32x32, Tx16x16, Tx4x4, Tx32x32, Tx8x8, Tx64x64, Tx16x16, Tx32x32, Tx4x4,
    Tx64x64, Tx8x8, Tx64x64, Tx4x4,
};

// Square transform with the shorter side, and with the longer side.
inline constexpr std::array<TxSize, tx_size_count> sqr_map{
    Tx4x4, Tx8x8, Tx16x16, Tx32x32, Tx64x64, Tx4x4, Tx4x4, Tx8x8, Tx8x8, Tx16x16, Tx16x16,
    Tx32x32, Tx32x32, Tx4x4, Tx4x4, Tx8x8, Tx8x8, Tx16x16, Tx16x16, Tx4x4, Tx4x4, Tx8x8, Tx8x8,
    Tx4x4, Tx4x4,
};

inline constexpr std::array<TxSize, tx_size_count> sqr_up_map{
    Tx4x4, Tx8x8, Tx16x16, Tx32x32, Tx64x64, Tx8x8, Tx8x8, Tx16x16, Tx16x16, Tx32x32, Tx32x32,
    Tx64x64, Tx64x64, Tx16x16, Tx16x16, Tx32x32, Tx32x32, Tx64x64, Tx64x64, Tx32x32, Tx32x32,
    Tx64x64, Tx64x64, Tx64x64, Tx64x64,
};

inline constexpr std::array<uint8_t, tx_size_count> log2_minus4{
    0, 2, 4, 6, 6, 1, 1, 3, 3, 5, 5, 6, 6, 2, 2, 4, 4, 5, 5, 3, 3, 4, 4, 3, 3,
};

inline constexpr std::array<TxSize, tx_mode_count> biggest_by_mode{
    Tx4x4, Tx64x64, Tx64x64,
};

// 1D kernel used in the vertical and horizontal direction of each TxType.
inline constexpr std::array<TxType1d, tx_type_count> vertical_1d{
    Dct1d, Adst1d, Dct1d, Adst1d, Flipadst1d, Dct1d, Flipadst1d, Adst1d, Flipadst1d, Idtx1d,
    Dct1d, Idtx1d, Adst1d, Idtx1d, Flipadst1d, Idtx1d,
};

inline constexpr std::array<TxType1d, tx_type_count> horizontal_1d{
    Dct1d, Dct1d, Adst1d, Adst1d, Dct1d, Flipadst1d, Flipadst1d, Flipadst1d, Adst1d, Idtx1d,
    Idtx1d, Dct1d, Idtx1d, Adst1d, Idtx1d, Flipadst1d,
};

// clang-format on

} // namespace detail::tx_tables

// Transform width and height in samples.
[[nodiscard]] constexpr int tx_width(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::wide[to_index(size)];
}

[[nodiscard]] constexpr int tx_height(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::high[to_index(size)];
}

// Transform width and height in units of 4 samples.
[[nodiscard]] constexpr int tx_width_unit(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::wide_unit[to_index(size)];
}

[[nodiscard]] constexpr int tx_height_unit(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::high_unit[to_index(size)];
}

[[nodiscard]] constexpr int tx_width_log2(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::wide_log2[to_index(size)];
}

[[nodiscard]] constexpr int tx_height_log2(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::high_log2[to_index(size)];
}

// Number of samples in the transform block.
[[nodiscard]] constexpr int tx_area(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::area[to_index(size)];
}

// log2 of the (capped at 32x32) coefficient count minus 4.
[[nodiscard]] constexpr int tx_log2_minus4(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::log2_minus4[to_index(size)];
}

// Largest square transform that fits in the block.
[[nodiscard]] constexpr TxSize max_tx_size(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::max_square[to_index(size)];
}

// Largest transform that fits in the block; may be rectangular.
[[nodiscard]] constexpr TxSize max_rect_tx_size(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::max_rect[to_index(size)];
}

// Largest transform for a block in lossless coding (at most 32 on either side).
[[nodiscard]] constexpr TxSize lossless_max_tx_size(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::lossless_max[to_index(size)];
}

// Transform left after splitting the horizontal direction (`tx_size_horz`) or the vertical
// direction (`tx_size_vert`) only.
[[nodiscard]] constexpr TxSize tx_size_horz(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::horz_map[to_index(size)];
}

[[nodiscard]] constexpr TxSize tx_size_vert(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::vert_map[to_index(size)];
}

// Square transform whose side is the shorter side of `size`.
[[nodiscard]] constexpr TxSize square_tx_size(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::sqr_map[to_index(size)];
}

// Square transform whose side is the longer side of `size`.
[[nodiscard]] constexpr TxSize square_up_tx_size(TxSize size) NY_PRE(is_valid(size)) {
    return detail::tx_tables::sqr_up_map[to_index(size)];
}

// Largest transform the frame transform mode allows.
[[nodiscard]] constexpr TxSize biggest_tx_size(TxMode mode) NY_PRE(is_valid(mode)) {
    return detail::tx_tables::biggest_by_mode[to_index(mode)];
}

// 1D kernel the transform type uses on the vertical and horizontal axis.
[[nodiscard]] constexpr TxType1d vertical_kernel(TxType type) NY_PRE(is_valid(type)) {
    return detail::tx_tables::vertical_1d[to_index(type)];
}

[[nodiscard]] constexpr TxType1d horizontal_kernel(TxType type) NY_PRE(is_valid(type)) {
    return detail::tx_tables::horizontal_1d[to_index(type)];
}

// The transform size that is actually coded for `size`: a 64-sample side is coded as 32.
// Only the top-left 32x32 coefficients of such a block exist, and its scan order and
// quantization matrix are those of the coded size. AVM: av2_get_adjusted_tx_size.
[[nodiscard]] constexpr TxSize coded_tx_size(TxSize size) NY_PRE(is_valid(size)) {
    using enum TxSize;
    switch (size) {
    case Tx64x64:
    case Tx64x32:
    case Tx32x64:
        return Tx32x32;
    case Tx64x16:
        return Tx32x16;
    case Tx16x64:
        return Tx16x32;
    case Tx64x8:
        return Tx32x8;
    case Tx8x64:
        return Tx8x32;
    case Tx64x4:
        return Tx32x4;
    case Tx4x64:
        return Tx4x32;
    default:
        return size;
    }
}

[[nodiscard]] constexpr int coded_tx_width(TxSize size) NY_PRE(is_valid(size)) {
    return tx_width(size) < 32 ? tx_width(size) : 32;
}

[[nodiscard]] constexpr int coded_tx_height(TxSize size) NY_PRE(is_valid(size)) {
    return tx_height(size) < 32 ? tx_height(size) : 32;
}

// Shift that scales the coefficients of a transform: 0 up to 256 samples, 1 up to 1024 and 2
// above. AVM: av2_get_tx_scale. AV2 spec 7.14.4 (`shift`).
[[nodiscard]] constexpr int tx_scale(TxSize size) NY_PRE(is_valid(size)) {
    int const area = tx_area(size);
    return static_cast<int>(area > 256) + static_cast<int>(area > 1024);
}

} // namespace nyav2
