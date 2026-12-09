#include "Codec/picture_control.hpp"

#include <algorithm>
#include <utility>

namespace nyav2 {

CodingState::CodingState(SequenceControl const& sequence)
    : mode_info(sequence.mi_rows, sequence.mi_cols)
    , superblocks(static_cast<size_t>(sequence.superblock_count()))
    , tile_digests(sequence.tiles.size()) {}

void CodingState::recycle() {
    mode_info.reset();
    std::ranges::fill(superblocks, SuperblockState{});
    std::ranges::fill(tile_digests, 0);
}

PictureControl::PictureControl(SequenceControl const& sequence, Picture source_in, int slot_in)
    : slot(slot_in)
    , source(std::move(source_in))
    , sb_activity(static_cast<size_t>(sequence.superblock_count()))
    , sb_motion(static_cast<size_t>(sequence.superblock_count())) {}

void PictureControl::recycle() {
    display_order = -1;
    std::ranges::fill(sb_activity, 0);
    std::ranges::fill(sb_motion, 0);
    decode_order = -1;
    type = FrameType::Key;
    temporal_layer = 0;
    is_reference = true;
    refresh_slot = -1;
    reference_display_orders.clear();
    features = {};
    coding.reset();
    reconstruction.reset();
    reference.reset();
    references.clear();
    qindex = 0;
    digest = 0;
}

} // namespace nyav2
