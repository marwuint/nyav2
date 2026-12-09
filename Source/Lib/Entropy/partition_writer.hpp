// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/av2_common_int.h, av2/common/blockd.h,
// av2/common/common_data.h

#pragma once

#include "Common/block_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// Partition syntax: AV2 spec 5.20.3.2 (read_partition and the functions it uses), the chroma
// state of 5.20.3.1 (decode_partition), and the CDF selection of 8.3.2 (do_split,
// do_square_split, rect_type, do_ext_partition, do_uneven_4way_partition).
//
// The neighbour context is the spec's: `AboveMiSizes` and `LeftMiSizes` hold, for each 4x4
// column and row, the size of the last block coded there, one pair of arrays per partition
// tree (index 0 for the shared and luma trees, 1 for the chroma tree). AVM keeps a bit mask
// per 4x4 unit instead (`partition_context_lookup`); both give the same contexts.

namespace nyav2 {

// AVM: TREE_TYPE, same values. The spec's TreeType.
enum class TreeType : uint8_t {
    Shared, // luma and chroma share one partition tree
    Luma, // the luma tree of a semi-decoupled block
    Chroma, // the chroma tree of a semi-decoupled block
};

// AVM: RECT_PART_TYPE, same values. The spec's RECT_HORZ and RECT_VERT.
enum class RectType : uint8_t {
    Horz,
    Vert,
};

// A set of partition types.
class PartitionSet {
  public:
    [[nodiscard]] constexpr bool contains(PartitionType const p) const {
        return is_valid(p) && (bits_ & bit(p)) != 0;
    }

    constexpr void insert(PartitionType const p) {
        bits_ = static_cast<uint16_t>(bits_ | bit(p));
    }

    [[nodiscard]] constexpr int size() const {
        int n = 0;
        for (uint16_t b = bits_; b != 0; b = static_cast<uint16_t>(b & (b - 1U))) {
            ++n;
        }
        return n;
    }

    [[nodiscard]] constexpr bool operator==(PartitionSet const&) const = default;

  private:
    [[nodiscard]] static constexpr uint16_t bit(PartitionType const p) {
        return static_cast<uint16_t>(1U << to_index(p));
    }

    uint16_t bits_ = 0;
};

// The sequence and picture facts the partition syntax reads.
struct PartitionPicture {
    // MiRows and MiCols.
    int mi_rows = 0;
    int mi_cols = 0;
    // SubsamplingX and SubsamplingY; 1 and 1 for a monochrome sequence.
    int ss_x = 1;
    int ss_y = 1;
    // NumPlanes is 1.
    bool monochrome = false;
    // MaxPbAspectRatio: 2, 4 or 8.
    int max_pb_aspect_ratio = 8;
    bool enable_ext_partitions = true;
    // Only with enable_ext_partitions.
    bool enable_uneven_4way_partitions = true;
};

// The spec's chromaOffset and hasChroma of decode_partition for one block. A superblock root,
// and the root of each semi-decoupled tree, start with {false, true}.
struct ChromaState {
    // An ancestor's chroma block already covers this block (the chroma block stopped
    // splitting because it reached the minimum size).
    bool chroma_offset = false;
    // The block is, or contains, the block that carries the chroma information.
    bool has_chroma = true;
};

// The block whose partition is coded, and the tree walk state around it.
struct PartitionBlock {
    BlockSize size = BlockSize::Invalid;
    int mi_row = 0;
    int mi_col = 0;
    TreeType tree_type = TreeType::Shared;
    ChromaState chroma;
    // !FrameIsIntra && RegionType == MIXED_REGION: no part may be 4x4.
    bool mixed_region = false;
    // For the 64x64 root of a chroma tree whose partition follows luma
    // (ChromaPartitionKnown): the luma partition (LumaPartitions). Invalid otherwise.
    PartitionType followed_luma_partition = PartitionType::Invalid;
    // bru_mode == BRU_ACTIVE. False in an inactive superblock and in a bridge frame.
    bool bru_active = true;
};

// The neighbour sizes the CDF selection reads (spec 8.3.2), for the block's tree:
// AboveMiSizes at columns c and c + width / 2, LeftMiSizes at rows r and r + height / 2.
struct PartitionNeighbours {
    BlockSize above = BlockSize::Block256x256;
    BlockSize above_mid = BlockSize::Block256x256;
    BlockSize left = BlockSize::Block256x256;
    BlockSize left_mid = BlockSize::Block256x256;
};

// Everything write_partition reads.
struct PartitionSyntax {
    PartitionPicture picture;
    PartitionBlock block;
    PartitionNeighbours neighbours;
    PartitionType partition = PartitionType::Invalid;
};

// The value clear_above_context and clear_left_context store (spec 6.19.2.1): no neighbour is
// smaller than any block.
inline constexpr BlockSize cleared_partition_context = BlockSize::Block256x256;

// True for the sizes that code a partition. The others (4x4, 4x32, 32x4, 8x64, 64x8) are
// always PARTITION_NONE. AVM: is_partition_point.
[[nodiscard]] constexpr bool is_partition_point(BlockSize const size) {
    return size != BlockSize::Block4x4 && to_index(size) < to_index(BlockSize::Block4x32);
}

// Partition_Subsize: the size of the first part, Invalid where the partition does not apply.
// PARTITION_SPLIT applies only to 128x128 and 256x256 (AVM is_square_split_eligible).
[[nodiscard]] BlockSize partition_subsize(PartitionType partition, BlockSize size) NY_PRE(
    is_valid(partition)
) NY_PRE(is_valid(size));

// init_allowed_partitions: the partitions the syntax can code for the block. Never empty:
// PARTITION_NONE is allowed when nothing else is. As in AVM, this includes PARTITION_NONE for a
// block whose chroma block has no size (4:2:2 64x128 and 128x256), which the spec excludes;
// is_codable rejects that choice. See Docs/avm-spec-divergences.md.
[[nodiscard]] PartitionSet
partition_allowed(PartitionPicture const& picture, PartitionBlock const& block) NY_PRE(
    is_valid(block.size)
) NY_PRE(block.mi_row < picture.mi_rows) NY_PRE(block.mi_col < picture.mi_cols);

// partition_implied: the partition the picture edge, the block size or the luma tree forces,
// Invalid when none is. It takes effect only when it is also allowed.
[[nodiscard]] PartitionType
partition_implied(PartitionPicture const& picture, PartitionBlock const& block) NY_PRE(
    is_valid(block.size)
) NY_PRE(block.mi_row < picture.mi_rows) NY_PRE(block.mi_col < picture.mi_cols);

// The partition the decoder infers without reading a symbol (an implied partition that is
// allowed, the only allowed partition, or PARTITION_NONE outside an active BRU superblock),
// Invalid when at least one symbol is coded.
[[nodiscard]] PartitionType
inferred_partition(PartitionPicture const& picture, PartitionBlock const& block) NY_PRE(
    is_valid(block.size)
) NY_PRE(block.mi_row < picture.mi_rows) NY_PRE(block.mi_col < picture.mi_cols);

// True when write_partition can code `syntax.partition` and the choice is legal: the inferred
// partition if there is one, else an allowed partition (and PARTITION_NONE only where the
// block has a chroma block size).
[[nodiscard]] bool is_codable(PartitionSyntax const& syntax);

// The neighbour sizes for a block at (r, c): `above` starts at AboveMiSizes[tree][c] and
// `left` at LeftMiSizes[tree][r].
[[nodiscard]] PartitionNeighbours
partition_neighbours(std::span<BlockSize const> above, std::span<BlockSize const> left, BlockSize size) NY_PRE(is_valid(size)) NY_PRE(
    above.size() >= static_cast<size_t>(block_width_mi(size))
) NY_PRE(left.size() >= static_cast<size_t>(block_height_mi(size)));

// Records a coded block of `size` (spec decode_block): `above` starts at the block's column and
// `left` at its row in the arrays of the block's tree.
void update_partition_context(std::span<BlockSize> above, std::span<BlockSize> left, BlockSize size) NY_PRE(is_valid(size)) NY_PRE(
    above.size() >= static_cast<size_t>(block_width_mi(size))
) NY_PRE(left.size() >= static_cast<size_t>(block_height_mi(size)));

// CDF contexts of spec 8.3.2, each below PARTITION_CONTEXTS (64), or SQUARE_SPLIT_CONTEXTS (8)
// for do_square_split.
[[nodiscard]] int do_split_context(BlockSize size, PartitionNeighbours const& neighbours) NY_PRE(
    is_partition_point(size)
);
[[nodiscard]] int square_split_context(
    BlockSize size,
    PartitionNeighbours const& neighbours
) NY_PRE(size == BlockSize::Block128x128 || size == BlockSize::Block256x256);
[[nodiscard]] int rect_type_context(BlockSize size, PartitionNeighbours const& neighbours) NY_PRE(
    is_partition_point(size)
);
// do_ext_partition and do_uneven_4way_partition.
[[nodiscard]] int ext_partition_context(
    BlockSize size,
    RectType rect_type,
    PartitionNeighbours const& neighbours
) NY_PRE(is_partition_point(size));

// Writes every symbol of the partition decision (none when it is inferred) and adapts the
// CDFs it codes with.
void write_partition(
    RangeEncoder& encoder,
    FrameContext& fc,
    PartitionSyntax const& syntax
) NY_PRE(is_codable(syntax));

// decode_partition (spec 5.20.3.1): the chroma state of part `index` (in partition_children
// order) of a block of `size` and state `parent`, split by `partition`.
[[nodiscard]] ChromaState
child_chroma_state(ChromaState parent, PartitionType partition, BlockSize size, int index, int ss_x, int ss_y) NY_PRE(
    is_valid(size)
) NY_PRE(partition != PartitionType::None && is_valid(partition)) NY_PRE(index >= 0 && index < 4);

// decode_partition (spec 5.20.3.1), ChromaFollowsLuma: whether the chroma tree of a 64x64
// block in an intra frame copies the luma partition. `luma` is the partition of the luma
// 64x64 block and `children` the partitions of its parts inside the picture, in coding order.
[[nodiscard]] bool chroma_follows_luma(
    PartitionType luma,
    std::span<PartitionType const> children
) NY_PRE(is_valid(luma));

} // namespace nyav2
