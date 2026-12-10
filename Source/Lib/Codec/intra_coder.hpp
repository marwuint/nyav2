#pragma once

#include "Codec/block_walk.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"

#include <array>
#include <bit>

// The fixed partition rule mode decision falls back to where no candidate it searched can be
// coded, the per-picture quantizer setup, and the coded area's padding.

namespace nyav2 {

// Blocks of at most this many samples on a side, inside the picture, are not split further.
inline constexpr int intra_leaf_size = 16;

// The partition of `block`: the one the syntax infers, if it infers one; PARTITION_NONE for a
// block of at most `intra_leaf_size` on each side that lies inside the 4x4 grid of the
// picture; else the first allowed of the splits that halve the longer side, then the shorter
// one, then the quad split (the quad split first for a square block).
[[nodiscard]] PartitionType choose_intra_partition(
    PartitionPicture const& picture,
    PartitionBlock const& block
) NY_PRE(block.mi_row < picture.mi_rows && block.mi_col < picture.mi_cols);

// Per-picture setup: the quantizer tables of `picture.qindex` into `picture.quantizer`.
void prepare_intra_picture(SequenceControl const& sequence, PictureControl& picture) NY_PRE(
    picture.qindex > 0
);

// What the intra syntax of every picture of the sequence reads of the sequence header (the
// superblock, the format and the intra tools), with `frame_is_intra`. The loop filter values
// are left to the caller.
[[nodiscard]] IntraFrameTools intra_frame_tools(
    SequenceControl const& sequence,
    bool frame_is_intra
);

// Copies the visible samples of each plane of `picture` into the rest of its coded area, the
// last column to the right and the last row downward, so the coded area holds no stale data.
void fill_coded_area(Picture& picture);

// The intra mode syntax's NPos neighbours of the block at (mi_row, mi_col) of `size`
// (add_neighbor, AV2 spec 5.20.4.1): at most two of the cells left-bottom, above-right, left
// and above, inside the tile and in the block's superblock row. `value(row, col)` gives the
// IntraNeighbour of the decoded cell there.
template<typename Value>
[[nodiscard]] std::array<IntraNeighbour, 2> intra_mode_neighbours(
    int mi_row,
    int mi_col,
    BlockSize size,
    BlockSize sb_size,
    TileMiBounds const& tile,
    Value const& value
) {
    int const bh4 = block_height_mi(size);
    int const bw4 = block_width_mi(size);
    auto const sb_log2 =
        static_cast<unsigned>(std::countr_zero(static_cast<unsigned>(block_width_mi(sb_size))));
    auto const positions = std::to_array<std::array<int, 2>>({
        {mi_row + bh4 - 1, mi_col - 1},
        {mi_row - 1, mi_col + bw4 - 1},
        {mi_row, mi_col - 1},
        {mi_row - 1, mi_col},
    });
    std::array<IntraNeighbour, 2> out{};
    size_t count = 0;
    for (auto const [row, col] : positions) {
        // Inside the tile, so neither is negative.
        if (count < out.size() && tile.contains(row, col)
            && (static_cast<unsigned>(mi_row) >> sb_log2)
                   == (static_cast<unsigned>(row) >> sb_log2)) {
            out[count++] = value(row, col);
        }
    }
    return out;
}

} // namespace nyav2
