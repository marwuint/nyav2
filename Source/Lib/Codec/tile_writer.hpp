#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

// The tile data of an all-intra picture: AV2 spec 5.20.2 (decode_tile) from the encoder's
// side, for the decisions `code_intra_superblock` records.

namespace nyav2 {

// Writes tile `tile_index` of `picture` into `picture.coding->tiles[tile_index]`: starts the
// symbol coder with the default CDFs of `picture.qindex`, codes every superblock of the tile in
// raster order (partitions, mode info, transform size and coefficients, replaying what mode
// decision recorded), and ends with the symbol coder's padding (8.2.4, exit_symbol).
//
// The context arrays are cleared as the spec clears them: the above arrays at the start of the
// tile, the left arrays at the start of each superblock row.
void write_intra_tile(
    SequenceControl const& sequence,
    PictureControl& picture,
    int tile_index
) NY_PRE(tile_index >= 0 && std::cmp_less(tile_index, sequence.tiles.size()));

} // namespace nyav2
