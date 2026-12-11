#pragma once

#include "Bitstream/sequence_header.hpp"
#include "Codec/block_walk.hpp"
#include "Entropy/inter_mode_writer.hpp"

namespace nyav2 {

struct PictureControl;

// The five ALT_Q values of variance AQ. The sequence carries the table once.
[[nodiscard]] SegmentationInfo aq_segment_table();

// After the last mode decisions, choose the map syntax and settle the quantizers
// of skipped blocks before the in-loop filters run.
void choose_aq_segments(SequenceControl const& sequence, PictureControl& picture);

// The segment syntax the tile writer codes from the settled map.
[[nodiscard]] InterSegmentSyntax segment_syntax(
    SequenceControl const& sequence,
    PictureControl const& picture,
    TileMiBounds bounds,
    IntraBlockSyntax& block
);

} // namespace nyav2
