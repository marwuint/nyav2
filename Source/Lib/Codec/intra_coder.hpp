#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"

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

} // namespace nyav2
