#pragma once

#include "Codec/block_geometry.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/tx_writer.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <inplace_vector>
#include <utility>

// The order in which a superblock's blocks and transform blocks are coded. Mode decision
// (EncDec) and the tile writer (EntropyCoding) both walk a superblock with these functions,
// so the decisions one stage records are the ones the other replays.
//
// The shared tree uses walk_partition. For SDP the search saves the interleaved
// nodes of both trees in their coding order.

namespace nyav2 {

// The partition syntax's facts about the pictures of `sequence`.
[[nodiscard]] inline PartitionPicture partition_picture(SequenceControl const& sequence) {
    bool const monochrome = sequence.format == ChromaFormat::Yuv400;
    return {
        .mi_rows = sequence.mi_rows,
        .mi_cols = sequence.mi_cols,
        .ss_x = subsampling_x(sequence.format),
        .ss_y = subsampling_y(sequence.format),
        .monochrome = monochrome,
        .max_pb_aspect_ratio = 8,
        .enable_ext_partitions = sequence.ext_partitions,
        .enable_uneven_4way_partitions = sequence.uneven_4way_partitions,
    };
}

// A tile in 4x4 units: MiRowStart, MiRowEnd, MiColStart and MiColEnd of AV2 spec 5.20.1.
struct TileMiBounds {
    int row_begin = 0;
    int row_end = 0;
    int col_begin = 0;
    int col_end = 0;

    // AV2 spec is_inside: the position lies in the tile.
    [[nodiscard]] constexpr bool contains(int mi_row, int mi_col) const {
        return mi_row >= row_begin && mi_row < row_end && mi_col >= col_begin && mi_col < col_end;
    }
};

[[nodiscard]] inline TileMiBounds tile_mi_bounds(
    SequenceControl const& sequence,
    TileRect const& tile
) {
    int const sb = sequence.superblock_size_mi;
    return {
        .row_begin = tile.sb_row_begin * sb,
        .row_end = std::min(tile.sb_row_end * sb, sequence.mi_rows),
        .col_begin = tile.sb_col_begin * sb,
        .col_end = std::min(tile.sb_col_end * sb, sequence.mi_cols),
    };
}

// The tile that holds superblock (sb_row, sb_col).
[[nodiscard]] inline TileRect const& tile_of(
    SequenceControl const& sequence,
    int sb_row,
    int sb_col
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows && sb_col >= 0 && sb_col < sequence.sb_cols) {
    for (TileRect const& tile : sequence.tiles) {
        if (sb_row >= tile.sb_row_begin && sb_row < tile.sb_row_end && sb_col >= tile.sb_col_begin
            && sb_col < tile.sb_col_end) {
            return tile;
        }
    }
    std::unreachable();
}

// The root of the partition tree of superblock (sb_row, sb_col) in a frame that is intra
// (FrameIsIntra) or not. An inter picture starts in MIXED_REGION, which
// excludes partitions with 4x4 parts.
[[nodiscard]] inline PartitionBlock superblock_root(
    SequenceControl const& sequence,
    bool frame_is_intra,
    int sb_row,
    int sb_col
) {
    PartitionBlock root;
    root.size = sequence.superblock_size;
    root.mi_row = sb_row * sequence.superblock_size_mi;
    root.mi_col = sb_col * sequence.superblock_size_mi;
    root.mixed_region = !frame_is_intra;
    return root;
}

// The root of superblock (sb_row, sb_col) in an intra frame.
[[nodiscard]] inline PartitionBlock superblock_root(
    SequenceControl const& sequence,
    int sb_row,
    int sb_col
) {
    return superblock_root(sequence, true, sb_row, sb_col);
}

// AV2 spec 5.20.3.1, decode_partition with semi-decoupled partitioning off: visits the blocks
// of the tree under `root` in coding order. `choose(block)` gives the partition of each block
// whose top-left lies in the picture and `leaf(block)` is called for each PARTITION_NONE block.
template<typename Choose, typename Leaf>
void walk_partition(
    PartitionPicture const& picture,
    PartitionBlock const& root,
    Choose& choose,
    Leaf& leaf
) {
    // decode_partition's recursion, depth first: the children of a block go on the stack in
    // reverse, so they come off in coding order. A level adds at most four blocks and the
    // tree has at most seven levels below a 256x256 root.
    std::inplace_vector<PartitionBlock, 32> pending{root};
    while (!pending.empty()) {
        PartitionBlock const block = pending.back();
        pending.pop_back();
        if (block.mi_row >= picture.mi_rows || block.mi_col >= picture.mi_cols) {
            continue;
        }
        PartitionType const partition = choose(block);
        if (partition == PartitionType::None) {
            leaf(block);
            continue;
        }
        PartitionChildren const children = partition_children(partition, block.size);
        for (size_t i = children.size(); i-- > 0;) {
            PartitionBlock child = block;
            child.size = children[i].size;
            child.mi_row = block.mi_row + children[i].row_offset_mi;
            child.mi_col = block.mi_col + children[i].col_offset_mi;
            child.chroma = child_chroma_state(
                block.chroma,
                partition,
                block.size,
                static_cast<int>(i),
                picture.ss_x,
                picture.ss_y
            );
            pending.push_back(child);
        }
    }
}

// One transform block of a coding block.
struct TxBlockPlace {
    int plane = 0;
    TxSize size = TxSize::Tx4x4;
    // Top-left sample in the plane.
    int x = 0;
    int y = 0;
    // Offset from the top-left of the block's plane area, in 4x4 units of the plane.
    int row_off = 0;
    int col_off = 0;
    // Place in the plane's coding order within the block.
    int index = 0;
    // False for a luma transform block after the first of a HORZ5 or VERT5 partition, whose
    // corners are never available (spec LumaTxMiddle).
    bool allow_corners = true;
};

// AV2 spec 5.20.6.3, the sizes above a single transform chunk that fit in 128x128.
[[nodiscard]] constexpr bool large_block(BlockSize size) {
    return size >= BlockSize::Block64x128 && size <= BlockSize::Block128x128;
}

// True for the blocks the encoder codes: at most 128x128, carrying their
// own chroma, and inside the 4x4 grid of the picture.
[[nodiscard]] inline bool is_coded_block(
    PartitionPicture const& picture,
    PartitionBlock const& block
) {
    return is_valid(block.size) && block_width(block.size) <= 128 && block_height(block.size) <= 128
           && (!large_block(block.size) || picture.monochrome
               || is_valid(subsampled_size(block.size, picture.ss_x, picture.ss_y)))
           && block.chroma.has_chroma && !block.chroma.chroma_offset
           && block.mi_row + block_height_mi(block.size) <= picture.mi_rows
           && block.mi_col + block_width_mi(block.size) <= picture.mi_cols;
}

// AV2 spec 5.20.7.23, residual, for one plane of an intra block: calls `visit` with each
// transform block of the plane in coding order. Luma splits the block's largest transform by
// `luma_partition` (read_tx_partition); chroma uses the largest transform of its plane block
// (get_tx_size).
template<typename Visit>
void for_each_plane_tx_block(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    int plane,
    TxPartition luma_partition,
    Visit&& visit
) NY_PRE(is_coded_block(picture, block)) NY_PRE(plane >= 0 && plane < (picture.monochrome ? 1 : 3)) {
    int const ss_x = plane == 0 ? 0 : picture.ss_x;
    int const ss_y = plane == 0 ? 0 : picture.ss_y;
    int const x0 = (block.mi_col * 4) / (1 + ss_x);
    int const y0 = (block.mi_row * 4) / (1 + ss_y);
    if (plane == 0 && !large_block(block.size)) {
        TxPartitionBlocks const blocks =
            tx_partition_blocks(luma_partition, max_rect_tx_size(block.size));
        bool const middle =
            luma_partition == TxPartition::Horz5 || luma_partition == TxPartition::Vert5;
        int index = 0;
        for (TxBlock const& tx : blocks.view()) {
            visit(
                TxBlockPlace{
                    .plane = 0,
                    .size = tx.size,
                    .x = x0 + (tx.col4 * 4),
                    .y = y0 + (tx.row4 * 4),
                    .row_off = tx.row4,
                    .col_off = tx.col4,
                    .index = index,
                    .allow_corners = !middle || index == 0,
                }
            );
            ++index;
        }
        return;
    }
    BlockSize const plane_size = subsampled_size(block.size, ss_x, ss_y);
    TxSize const tx = max_rect_tx_size(plane_size);
    int index = 0;
    for (int y = 0; y < block_height(plane_size); y += tx_height(tx)) {
        for (int x = 0; x < block_width(plane_size); x += tx_width(tx)) {
            visit(
                TxBlockPlace{
                    .plane = plane,
                    .size = tx,
                    .x = x0 + x,
                    .y = y0 + y,
                    .row_off = y / 4,
                    .col_off = x / 4,
                    .index = index++,
                    .allow_corners = true,
                }
            );
        }
    }
}

// AV2 spec 5.20.7.23. Above 64, tx_do_partition is inferred to be zero. Each
// 64x64 chunk carries Y then U and V. Along a subsampled axis a chroma transform
// covers two chunks and is parsed with the first.
template<typename Visit>
void for_each_large_tx_block(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    Visit&& visit
) NY_PRE(large_block(block.size)) {
    std::array<int, 3> index{};
    for (int y = 0; y < block_height(block.size); y += 64) {
        for (int x = 0; x < block_width(block.size); x += 64) {
            for (int plane = 0; plane < (picture.monochrome ? 1 : 3); ++plane) {
                int const sx = plane == 0 ? 0 : picture.ss_x;
                int const sy = plane == 0 ? 0 : picture.ss_y;
                if ((sx && x != 0) || (sy && y != 0)) {
                    continue;
                }
                visit(
                    TxBlockPlace{
                        .plane = plane,
                        .size = max_rect_tx_size(subsampled_size(block.size, sx, sy)),
                        .x = ((block.mi_col * 4) + x) / (1 + sx),
                        .y = ((block.mi_row * 4) + y) / (1 + sy),
                        .row_off = y / (4 * (1 + sy)),
                        .col_off = x / (4 * (1 + sx)),
                        .index = index[static_cast<size_t>(plane)]++,
                    }
                );
            }
        }
    }
}

// Every transform block in coding order. AV2 5.20.7.24 interleaves U and V when
// the block allows cross-chroma transforms, including where the angle is zero.
template<typename Visit>
void for_each_tx_block(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    TxPartition luma_partition,
    Visit&& visit,
    bool paired = false
) NY_PRE(is_coded_block(picture, block)) {
    if (large_block(block.size)) {
        NY_ASSERT(luma_partition == TxPartition::None);
        for_each_large_tx_block(picture, block, visit);
        return;
    }
    if (block.tree_type != TreeType::Chroma) {
        for_each_plane_tx_block(picture, block, 0, luma_partition, visit);
    }
    if (picture.monochrome || block.tree_type == TreeType::Luma) {
        return;
    }
    if (paired) {
        for_each_plane_tx_block(picture, block, 1, luma_partition, [&](TxBlockPlace place) {
            visit(place);
            place.plane = 2;
            visit(place);
        });
        return;
    }
    for (int plane = 1; plane < 3; ++plane) {
        for_each_plane_tx_block(picture, block, plane, luma_partition, visit);
    }
}

// The tile columns of the sequence, and the column of `tile` among them.
[[nodiscard]] inline size_t tile_column_count(SequenceControl const& sequence) {
    return static_cast<size_t>(std::ranges::count_if(sequence.tiles, [](TileRect const& tile) {
        return tile.sb_row_begin == 0;
    }));
}

[[nodiscard]] inline size_t tile_column(SequenceControl const& sequence, TileRect const& tile) {
    return static_cast<size_t>(std::ranges::count_if(sequence.tiles, [&](TileRect const& other) {
        return other.sb_row_begin == 0 && other.sb_col_begin < tile.sb_col_begin;
    }));
}

} // namespace nyav2
