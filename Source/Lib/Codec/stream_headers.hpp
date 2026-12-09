#pragma once

#include "Bitstream/frame_header.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <cstdint>
#include <span>
#include <vector>

// The headers and OBUs of an all-intra stream (milestone (a) of Docs/architecture.md): every
// picture is a shown closed loop key frame with every coding tool and in-loop filter off that
// the encoder does not use yet.

namespace nyav2 {

// The sequence header of `sequence`: its size, format, bit depth and superblock size, one
// layer, and these tools off: semi-decoupled and extended partitions, DIP, the intra edge
// filter, MRL, CfL, MHCCP, IBP, screen content tools, forward skip coding, IDTX for intra,
// secondary and cross-chroma transforms, TCQ, parity hiding, CDF averaging, CDEF, GDF, loop
// restoration, CCSO and film grain.
[[nodiscard]] SequenceHeader make_sequence_header(SequenceControl const& sequence);

// The header of a shown closed loop key frame of `sequence` at quantizer index `qindex`: one
// tile per tile of `sequence`, deblocking off, TX_MODE_LARGEST, and no segmentation,
// quantizer matrices or delta q.
[[nodiscard]] FrameHeader make_key_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    int qindex,
    int64_t display_order
) NY_PRE(qindex > 0) NY_PRE(display_order >= 0);

// Appends one temporal unit: a temporal delimiter, the sequence header, then the frame's OBU
// with the coded tiles of `tiles` in tile order, each but the last preceded by its size.
void write_key_frame_temporal_unit(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    FrameHeader const& frame,
    std::span<std::vector<uint8_t> const> tiles
) NY_PRE(!tiles.empty());

// Appends the temporal unit of `picture`, whose tiles are written, to
// `picture.temporal_unit`: the picture as a key frame at `picture.qindex`.
void write_temporal_unit(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
