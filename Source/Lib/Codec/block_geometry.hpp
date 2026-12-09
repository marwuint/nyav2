#pragma once

#include "Common/block_size.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <inplace_vector>

namespace nyav2 {

// A block of the partition tree: its top left corner in 4x4 mode-info units and its size.
// AV2's partition tree splits any block again in any allowed type, so the blocks of a
// superblock do not form a fixed list. A block is named by this value, not by an index into a
// table of all blocks (SVT-AV1's `blk_geom_mds`).
struct BlockRect {
    int mi_row = 0;
    int mi_col = 0;
    BlockSize size = BlockSize::Invalid;

    // No contract of their own: `block_width_mi` checks the size. GCC 17 rejects a const
    // local initialised from a constexpr function whose contract reads a data member.
    [[nodiscard]] constexpr int width_mi() const {
        return block_width_mi(size);
    }

    [[nodiscard]] constexpr int height_mi() const {
        return block_height_mi(size);
    }

    friend constexpr bool operator==(BlockRect const&, BlockRect const&) = default;
};

// One part of a partitioned block, relative to the parent's top left corner. The members have
// no default values: `std::inplace_vector` is usable in constant expressions only for trivial
// element types.
struct PartitionChild {
    int row_offset_mi;
    int col_offset_mi;
    BlockSize size;
};

using PartitionChildren = std::inplace_vector<PartitionChild, 4>;

// The parts of `size` under `partition`, in coding order. Empty when the partition does not
// apply to that size. This is geometry only: which partitions the syntax allows for a block
// (tree type, picture edge, chroma) is decided elsewhere.
//
// AV2 spec 5.11.4 (decode_partition); AVM decode_partition and get_h_partition_subsize.
// The 3-way types have four parts: the middle band is two blocks side by side.
[[nodiscard]] constexpr PartitionChildren partition_children(
    PartitionType partition,
    BlockSize size
) NY_PRE(is_valid(partition)) NY_PRE(is_valid(size)) {
    using enum PartitionType;
    BlockSize const first = subsize(partition, size);
    if (!is_valid(first)) {
        return {};
    }
    int const h = block_height_mi(size);
    int const w = block_width_mi(size);
    // Each part is {row offset, column offset, size}.
    // NOLINTBEGIN(modernize-use-designated-initializers)
    switch (partition) {
    case None:
        return {{0, 0, first}};
    case Horz:
        return {{0, 0, first}, {h / 2, 0, first}};
    case Vert:
        return {{0, 0, first}, {0, w / 2, first}};
    case Split:
        return {{0, 0, first}, {0, w / 2, first}, {h / 2, 0, first}, {h / 2, w / 2, first}};
    case Horz3: {
        BlockSize const middle = subsize(Vert, subsize(Horz, size));
        return {{0, 0, first}, {h / 4, 0, middle}, {h / 4, w / 2, middle}, {3 * h / 4, 0, first}};
    }
    case Vert3: {
        BlockSize const middle = subsize(Horz, subsize(Vert, size));
        return {{0, 0, first}, {0, w / 4, middle}, {h / 2, w / 4, middle}, {0, 3 * w / 4, first}};
    }
    case Horz4A:
    case Horz4B: {
        BlockSize const big = subsize(Horz, size);
        BlockSize const medium = subsize(Horz, big);
        if (partition == Horz4A) {
            return {{0, 0, first}, {h / 8, 0, medium}, {3 * h / 8, 0, big}, {7 * h / 8, 0, first}};
        }
        return {{0, 0, first}, {h / 8, 0, big}, {5 * h / 8, 0, medium}, {7 * h / 8, 0, first}};
    }
    case Vert4A:
    case Vert4B: {
        BlockSize const big = subsize(Vert, size);
        BlockSize const medium = subsize(Vert, big);
        if (partition == Vert4A) {
            return {{0, 0, first}, {0, w / 8, medium}, {0, 3 * w / 8, big}, {0, 7 * w / 8, first}};
        }
        return {{0, 0, first}, {0, w / 8, big}, {0, 5 * w / 8, medium}, {0, 7 * w / 8, first}};
    }
    case Invalid:
        break;
    }
    // NOLINTEND(modernize-use-designated-initializers)
    return {};
}

// Superblock sizes AV2 allows.
[[nodiscard]] constexpr bool is_superblock_size(BlockSize size) {
    return size == BlockSize::Block64x64 || size == BlockSize::Block128x128
           || size == BlockSize::Block256x256;
}

} // namespace nyav2
