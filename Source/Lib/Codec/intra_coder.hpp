#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Entropy/partition_writer.hpp"

// Mode decision and reconstruction of an all-intra picture, without a search: a fixed
// partition rule, DC_PRED for luma and chroma, and the largest transform of each block.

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

// Codes superblock (sb_row, sb_col) of `picture`: walks its partition tree with
// `choose_intra_partition`, predicts every block with DC_PRED, transforms, quantizes with
// `picture.quantizer` and reconstructs it into `picture.reconstruction`, block after block in
// coding order. Records the partitions and the quantized coefficients in the superblock's
// `SuperblockState` and places each block in the mode info grid.
//
// Reads the reconstruction of the superblocks to the left, above and above right in the same
// tile, which the wavefront order has finished.
void code_intra_superblock(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row,
    int sb_col
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows && sb_col >= 0 && sb_col < sequence.sb_cols);

// Copies the visible samples of each plane of `picture` into the rest of its coded area, the
// last column to the right and the last row downward, so the coded area holds no stale data.
void fill_coded_area(Picture& picture);

} // namespace nyav2
