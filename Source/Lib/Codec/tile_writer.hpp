#pragma once

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace nyav2 {

// Tile data (AV2 spec 5.20.2, decode_tile, and 8.2.4 exit_symbol). An inter frame codes each
// block as an intra block of an inter frame (is_inter 0). Above contexts are cleared at the
// start of the tile and left contexts at the start of each superblock row. A tile the saved
// CDFs come from stores its final CDFs in `picture.coding->tile_cdfs`.
void write_tile(SequenceControl const& sequence, PictureControl& picture, int tile_index) NY_PRE(
    tile_index >= 0 && std::cmp_less(tile_index, sequence.tiles.size())
);

// Byte length of tile `tile_index` if the frame started from `cdf_sources`. Writes nothing in
// the picture.
[[nodiscard]] size_t tile_bytes(
    SequenceControl const& sequence,
    PictureControl& picture,
    int tile_index,
    std::span<uint8_t const> cdf_sources
) NY_PRE(tile_index >= 0 && std::cmp_less(tile_index, sequence.tiles.size()));

} // namespace nyav2
