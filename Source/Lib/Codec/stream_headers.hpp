#pragma once

#include "Bitstream/frame_header.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <cstdint>
#include <span>
#include <vector>

// The headers and OBUs of a stream: key frames and inter frames, with every coding tool off
// that the encoder does not use yet.

namespace nyav2 {

// The sequence header of `sequence`: its size, format, bit depth and superblock size, one
// layer, the in-loop filters of `sequence.filters`, and the partitions and intra tools of
// `sequence`. The first picture supplies the CfL filter and the IBP and edge filter
// switches when set to automatic. CfL, MHCCP, DIP, MRL and intra IST follow
// `sequence.intra_tools`. The closed key sets `screen_sequence`, allowing per-picture
// screen tools and enabling FSC with intra IDTX when configured. TCQ or parity
// hiding follows `sequence.decisions.coefficient_tool`. Inter secondary transforms,
// inter DDT, chroma transform types and CCTX follow their sequence switches.
// The SDP level enables separate chroma trees and their extension to inter
// pictures. Film grain stays off.
// Inter frames name their references explicitly in 8 slots. Inter-intra and TIP
// follow the inter tools. BRU and frame size changes with reference scaling are
// off. No frame is a bridge or RAS frame.
[[nodiscard]] SequenceHeader make_sequence_header(
    SequenceControl const& sequence,
    bool screen_sequence,
    CflFilter selected,
    IntraEdges selected_edges
);

// The header of a shown closed loop key frame of `sequence` at quantizer index `qindex` with
// the in-loop filter parameters of `filters`: one tile per tile of `sequence`,
// TX_MODE_SELECT and the frame matrix levels when enabled. The picture's
// segmentation or delta q is added in make_frame_header.
[[nodiscard]] FrameHeader make_key_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    int qindex,
    int64_t display_order,
    LoopFilterParams const& filters
) NY_PRE(qindex > 0) NY_PRE(display_order >= 0);

// The header of `picture` with `filters`, from its plan at its quantizer index and OrderHint:
// `make_key_frame_header` for a closed key, an open loop key that refreshes the plan's slot and
// is output implicitly, or an inter frame (a leading one in a leading tile group) with the
// plan's references in ref_frame_idx, the primary reference derived (PRIMARY_REF_CHOOSE), the
// regular 8-tap filter for every block, and the vector precision, compound references, skip
// mode and motion vectors from the references `picture.frame.inter` names.
[[nodiscard]] FrameHeader make_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    PictureControl const& picture,
    LoopFilterParams const& filters
) NY_PRE(picture.qindex > 0);

// Appends one temporal unit: a temporal delimiter, the sequence header for a key frame, then
// the frame's OBU, read with `context`, with the coded tiles of `tiles` in tile order, each but
// the last preceded by its size.
void write_frame_temporal_unit(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    std::span<std::vector<uint8_t> const> tiles
) NY_PRE(!tiles.empty());

// Appends the temporal unit of `picture`, whose tiles are written, to `picture.temporal_unit`.
void write_temporal_unit(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
