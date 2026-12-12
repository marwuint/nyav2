#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// The tile data of a picture whose blocks are all intra: AV2 spec 5.20.2 (decode_tile) from the
// encoder's side, for the decisions `decide_superblock` records.

namespace nyav2 {

// Writes tile `tile_index` of `picture` into `picture.coding->tiles[tile_index]`: starts the
// symbol coder with the CDFs of `picture.coding->initial_cdfs`, codes every superblock of the
// tile in raster order (partitions, mode info, transform size and coefficients, replaying what
// mode decision recorded), and ends with the symbol coder's padding (8.2.4, exit_symbol). A tile
// the frame's saved CDFs come from leaves its final CDFs in `picture.coding->tile_cdfs`.
//
// In an inter frame each block is coded as an intra block of an inter frame (inter_frame_mode_
// info with is_inter 0).
//
// The context arrays are cleared as the spec clears them: the above arrays at the start of the
// tile, the left arrays at the start of each superblock row.
void write_tile(SequenceControl const& sequence, PictureControl& picture, int tile_index) NY_PRE(
    tile_index >= 0 && std::cmp_less(tile_index, sequence.tiles.size())
);

// The bytes `write_tile` would give tile `tile_index` if the frame started from the CDF sources
// `cdf_sources` (`load_cdfs`) instead of its own. Writes nothing in the picture.
[[nodiscard]] size_t tile_bytes(
    SequenceControl const& sequence,
    PictureControl& picture,
    int tile_index,
    std::span<uint8_t const> cdf_sources
) NY_PRE(tile_index >= 0 && std::cmp_less(tile_index, sequence.tiles.size()));

} // namespace nyav2
