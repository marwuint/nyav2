// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/enums.h, av2/common/common_data.h

#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Numeric values equal AVM's BLOCK_SIZE; the oracle test checks every one.
// NOLINTNEXTLINE(readability-enum-initial-value,cert-int09-c): Invalid keeps AVM's value 255.
enum class BlockSize : uint8_t {
    Block4x4,
    Block4x8,
    Block8x4,
    Block8x8,
    Block8x16,
    Block16x8,
    Block16x16,
    Block16x32,
    Block32x16,
    Block32x32,
    Block32x64,
    Block64x32,
    Block64x64,
    Block64x128,
    Block128x64,
    Block128x128,
    Block128x256,
    Block256x128,
    Block256x256,
    Block4x16,
    Block16x4,
    Block8x32,
    Block32x8,
    Block16x64,
    Block64x16,
    Block4x32,
    Block32x4,
    Block8x64,
    Block64x8,
    Invalid = 255,
};

// AVM: TREE_TYPE, same values. The spec's TreeType: which planes a block of the partition
// tree carries.
enum class TreeType : uint8_t {
    Shared, // luma and chroma share one partition tree
    Luma, // the luma tree of a semi-decoupled block
    Chroma, // the chroma tree of a semi-decoupled block
};

// Numeric values equal AVM's PARTITION_TYPE.
// NOLINTNEXTLINE(readability-enum-initial-value,cert-int09-c): Invalid keeps AVM's value 255.
enum class PartitionType : uint8_t {
    None,
    Horz,
    Vert,
    Horz3, // three horizontal parts with ratios 4:1, 2:1 and 4:1
    Vert3, // three vertical parts with ratios 4:1, 2:1 and 4:1
    Horz4A, // four horizontal parts, 1:2:4:1
    Horz4B, // four horizontal parts, 1:4:2:1
    Vert4A, // four vertical parts, 1:2:4:1
    Vert4B, // four vertical parts, 1:4:2:1
    Split,
    Invalid = 255,
};

// AVM: BLOCK_SIZES_ALL.
inline constexpr size_t block_size_count = 29;
// AVM: PARTITION_TYPES (None, Horz, Vert).
inline constexpr size_t basic_partition_type_count = 3;
// AVM: EXT_PARTITION_TYPES (every type but Split).
inline constexpr size_t ext_partition_type_count = 9;
// AVM: ALL_PARTITION_TYPES.
inline constexpr size_t partition_type_count = 10;

[[nodiscard]] constexpr size_t to_index(BlockSize size) {
    return static_cast<size_t>(size);
}

[[nodiscard]] constexpr size_t to_index(PartitionType partition) {
    return static_cast<size_t>(partition);
}

[[nodiscard]] constexpr bool is_valid(BlockSize size) {
    return to_index(size) < block_size_count;
}

[[nodiscard]] constexpr bool is_valid(PartitionType partition) {
    return to_index(partition) < partition_type_count;
}

namespace detail::block_tables {

using enum BlockSize;

// Tables keep AVM's row layout; clang-format would turn every entry into its own line.
// clang-format off

// Width and height in units of 4x4 blocks, as log2.
inline constexpr std::array<uint8_t, block_size_count> mi_wide_log2{
    0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 0, 2, 1, 3, 2, 4, 0, 3, 1, 4,
};

inline constexpr std::array<uint8_t, block_size_count> mi_high_log2{
    0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 2, 0, 3, 1, 4, 2, 3, 0, 4, 1,
};

// Width and height in units of 4x4 blocks.
inline constexpr std::array<uint8_t, block_size_count> mi_wide{
    1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 1, 4, 2, 8, 4, 16, 1, 8,
    2, 16,
};

inline constexpr std::array<uint8_t, block_size_count> mi_high{
    1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 4, 1, 8, 2, 16, 4, 8, 1,
    16, 2,
};

// Width and height in samples.
inline constexpr std::array<uint16_t, block_size_count> wide{
    4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64, 128, 128, 128, 256, 256, 4, 16, 8, 32,
    16, 64, 4, 32, 8, 64,
};

inline constexpr std::array<uint16_t, block_size_count> high{
    4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 128, 64, 128, 256, 128, 256, 16, 4, 32, 8,
    64, 16, 32, 4, 64, 8,
};

// log2 of the sample count.
inline constexpr std::array<uint8_t, block_size_count> pels_log2{
    4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 15, 15, 16, 6, 6, 8, 8, 10, 10, 7,
    7, 9, 9,
};

// Indexed [partition * block_size_count + block size]; Invalid where the partition does not
// apply.
inline constexpr std::array<BlockSize, partition_type_count * block_size_count> subsize{
    // None
    Block4x4, Block4x8, Block8x4, Block8x8, Block8x16, Block16x8, Block16x16, Block16x32,
    Block32x16, Block32x32, Block32x64, Block64x32, Block64x64, Block64x128, Block128x64,
    Block128x128, Block128x256, Block256x128, Block256x256, Block4x16, Block16x4, Block8x32,
    Block32x8, Block16x64, Block64x16, Block4x32, Block32x4, Block8x64, Block64x8,
    // Horz
    Invalid, Block4x4, Invalid, Block8x4, Block8x8, Block16x4, Block16x8, Block16x16,
    Block32x8, Block32x16, Block32x32, Block64x16, Block64x32, Block64x64, Invalid,
    Block128x64, Block128x128, Invalid, Block256x128, Block4x8, Invalid, Block8x16, Block32x4,
    Block16x32, Block64x8, Block4x16, Invalid, Block8x32, Invalid,
    // Vert
    Invalid, Invalid, Block4x4, Block4x8, Block4x16, Block8x8, Block8x16, Block8x32,
    Block16x16, Block16x32, Block16x64, Block32x32, Block32x64, Invalid, Block64x64,
    Block64x128, Invalid, Block128x128, Block128x256, Invalid, Block8x4, Block4x32, Block16x8,
    Block8x64, Block32x16, Invalid, Block16x4, Invalid, Block32x8,
    // Horz3
    Invalid, Invalid, Invalid, Invalid, Block8x4, Invalid, Block16x4, Block16x8, Block32x4,
    Block32x8, Block32x16, Block64x8, Block64x16, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Block8x8, Invalid, Block16x16, Invalid, Invalid, Invalid,
    Invalid, Invalid,
    // Vert3
    Invalid, Invalid, Invalid, Invalid, Invalid, Block4x8, Block4x16, Block4x32, Block8x16,
    Block8x32, Block8x64, Block16x32, Block16x64, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Invalid, Block8x8, Invalid, Block16x16, Invalid, Invalid,
    Invalid, Invalid,
    // Horz4A
    Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Block16x4, Invalid,
    Block32x4, Block32x8, Invalid, Block64x8, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Block8x4, Invalid, Block16x8, Invalid, Invalid, Invalid,
    Invalid, Invalid,
    // Horz4B
    Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Block16x4, Invalid,
    Block32x4, Block32x8, Invalid, Block64x8, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Block8x4, Invalid, Block16x8, Invalid, Invalid, Invalid,
    Invalid, Invalid,
    // Vert4A
    Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Block4x16,
    Block4x32, Invalid, Block8x32, Block8x64, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Invalid, Block4x8, Invalid, Block8x16, Invalid, Invalid,
    Invalid, Invalid,
    // Vert4B
    Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Block4x16,
    Block4x32, Invalid, Block8x32, Block8x64, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid, Invalid, Invalid, Block4x8, Invalid, Block8x16, Invalid, Invalid,
    Invalid, Invalid,
    // Split
    Invalid, Invalid, Invalid, Block4x4, Invalid, Invalid, Block8x8, Invalid, Invalid,
    Block16x16, Invalid, Invalid, Block32x32, Invalid, Invalid, Block64x64, Invalid, Invalid,
    Block128x128, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid,
    Invalid, Invalid,
};

// Indexed [block size * 4 + ss_x * 2 + ss_y].
inline constexpr std::array<BlockSize, block_size_count * 4> ss_size{
    Block4x4, Block4x4, Block4x4, Block4x4,
    Block4x8, Block4x4, Invalid, Block4x4,
    Block8x4, Invalid, Block4x4, Block4x4,
    Block8x8, Block8x4, Block4x8, Block4x4,
    Block8x16, Block8x8, Block4x16, Block4x8,
    Block16x8, Block16x4, Block8x8, Block8x4,
    Block16x16, Block16x8, Block8x16, Block8x8,
    Block16x32, Block16x16, Block8x32, Block8x16,
    Block32x16, Block32x8, Block16x16, Block16x8,
    Block32x32, Block32x16, Block16x32, Block16x16,
    Block32x64, Block32x32, Block16x64, Block16x32,
    Block64x32, Block64x16, Block32x32, Block32x16,
    Block64x64, Block64x32, Block32x64, Block32x32,
    Block64x128, Block64x64, Invalid, Block32x64,
    Block128x64, Invalid, Block64x64, Block64x32,
    Block128x128, Block128x64, Block64x128, Block64x64,
    Block128x256, Block128x128, Invalid, Block64x128,
    Block256x128, Invalid, Block128x128, Block128x64,
    Block256x256, Block256x128, Block128x256, Block128x128,
    Block4x16, Block4x8, Invalid, Block4x8,
    Block16x4, Invalid, Block8x4, Block8x4,
    Block8x32, Block8x16, Block4x32, Block4x16,
    Block32x8, Block32x4, Block16x8, Block16x4,
    Block16x64, Block16x32, Block8x64, Block8x32,
    Block64x16, Block64x8, Block32x16, Block32x8,
    Block4x32, Block4x16, Invalid, Block4x16,
    Block32x4, Invalid, Block16x4, Block16x4,
    Block8x64, Block8x32, Invalid, Block4x32,
    Block64x8, Invalid, Block32x8, Block32x4,
};

// clang-format on

} // namespace detail::block_tables

// Width and height of a block in units of 4x4 mode-info blocks, and their log2.
[[nodiscard]] constexpr int block_width_mi(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::mi_wide[to_index(size)];
}

[[nodiscard]] constexpr int block_height_mi(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::mi_high[to_index(size)];
}

[[nodiscard]] constexpr int block_width_mi_log2(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::mi_wide_log2[to_index(size)];
}

[[nodiscard]] constexpr int block_height_mi_log2(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::mi_high_log2[to_index(size)];
}

// Width and height of a block in samples.
[[nodiscard]] constexpr int block_width(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::wide[to_index(size)];
}

[[nodiscard]] constexpr int block_height(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::high[to_index(size)];
}

// log2 of the number of samples in a block.
[[nodiscard]] constexpr int block_pels_log2(BlockSize size) NY_PRE(is_valid(size)) {
    return detail::block_tables::pels_log2[to_index(size)];
}

// Size of one part when `size` is divided by `partition`. Invalid when the partition does not
// apply to that size.
[[nodiscard]] constexpr BlockSize subsize(PartitionType partition, BlockSize size) NY_PRE(
    is_valid(partition)
) NY_PRE(is_valid(size)) {
    return detail::block_tables::subsize[(to_index(partition) * block_size_count) + to_index(size)];
}

// Size of the chroma block that covers `size` for the given subsampling, 0 or 1 per axis.
// Invalid when no block size has that shape.
[[nodiscard]] constexpr BlockSize subsampled_size(BlockSize size, int ss_x, int ss_y) NY_PRE(
    is_valid(size)
) NY_PRE(ss_x == 0 || ss_x == 1) NY_PRE(ss_y == 0 || ss_y == 1) {
    return detail::block_tables::ss_size
        [(to_index(size) * 4) + (static_cast<size_t>(ss_x) * 2) + static_cast<size_t>(ss_y)];
}

// True when `a` is at least as wide and at least as tall as `b`. False if either is Invalid.
[[nodiscard]] constexpr bool is_block_geq(BlockSize a, BlockSize b) {
    if (!is_valid(a) || !is_valid(b)) {
        return false;
    }
    return block_width(a) >= block_width(b) && block_height(a) >= block_height(b);
}

// True when `a` is wider and taller than `b`. False if either is Invalid.
[[nodiscard]] constexpr bool is_block_gt(BlockSize a, BlockSize b) {
    if (!is_valid(a) || !is_valid(b)) {
        return false;
    }
    return block_width(a) > block_width(b) && block_height(a) > block_height(b);
}

} // namespace nyav2
