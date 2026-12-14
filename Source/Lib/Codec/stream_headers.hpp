#pragma once

#include "Bitstream/frame_header.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

// Film grain, BRU, frame-size changes, bridge frames and RAS frames stay off. Inter frames name
// references explicitly in eight slots. Automatic CfL, IBP and edge-filter choices come from the
// first picture. A closed key sets `screen_sequence`.
[[nodiscard]] SequenceHeader make_sequence_header(
    SequenceControl const& sequence,
    bool screen_sequence,
    CflFilter selected,
    IntraEdges selected_edges
);

// Shown closed-loop key: one tile per tile of `sequence`, TX_MODE_SELECT, and frame matrix
// levels when enabled. Segmentation and delta q are added in `make_frame_header`.
[[nodiscard]] FrameHeader make_key_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    int qindex,
    int64_t display_order,
    LoopFilterParams const& filters
) NY_PRE(qindex > 0) NY_PRE(display_order >= 0);

// Closed key, an open-loop key that refreshes the plan's slot and is output implicitly, or an
// inter frame with the plan's references. TIP output carries no tiles.
[[nodiscard]] FrameHeader make_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    PictureControl const& picture,
    LoopFilterParams const& filters
) NY_PRE(picture.qindex > 0);

// Appends one temporal unit: a temporal delimiter, the sequence header and optional content
// interpretation for a key frame, then the frame's OBU, read with `context`. The coded tiles
// follow in tile order, each but the last preceded by its size.
void write_frame_temporal_unit(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    std::span<std::vector<uint8_t> const> tiles,
    ContentInterpretation const& content
) NY_PRE(!tiles.empty());

// Appends the temporal unit of `picture`, whose tiles are written, to `picture.temporal_unit`.
void write_temporal_unit(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
