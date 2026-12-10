#pragma once

#include "Bitstream/frame_header.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Runtime/object_pool.hpp"

#include <array>
#include <cstdint>

// The decoded picture buffer as a decoder of the stream holds it, kept by the encoder in decode
// order: the reference slots with the header values each one saved (AV2 spec 7.23) and the
// entry of the picture in it, the open loop key state, and the OrderHint of each picture.

namespace nyav2 {

class ReferenceManager {
  public:
    explicit ReferenceManager(SequenceControl const& sequence);

    // Sets up `picture`, whose plan is filled, as the next picture in decode order: its
    // quantizer, its frame header setup (the slots it is read with, OrderHint and, for an inter
    // frame, the derived references and CDF sources), the entries of its references, and
    // `entry` as its own. Then stores the entry in the slots the picture refreshes.
    void start(PictureControl& picture, PoolPtr<ReferenceEntry> entry) NY_PRE(
        static_cast<bool>(entry)
    );

    // No picture follows: lets go of every slot.
    void finish();

  private:
    SequenceControl const& sequence_;
    SequenceHeader header_;
    // Slot i holds `entries_[i]` with `context_.slots[i]`; both are empty together.
    std::array<PoolRef<ReferenceEntry>, num_ref_frames> entries_;
    FrameHeaderContext context_;
    // OlkEncountered: an open loop key was the last key, and no regular frame followed yet.
    bool open_key_ = false;
    uint32_t counter_ = 0;
    // The last closed loop key: OrderHint counts display order from it.
    int64_t key_display_order_ = 0;
    uint32_t key_order_hint_ = 0;
};

// The CDFs every tile of `picture` starts from (set_primary_ref_frame_and_ctx, init_coeff_cdfs),
// into `picture.coding->initial_cdfs`: the defaults of its quantizer, or its primary
// reference's saved CDFs, blended with another reference's (blend_cdfs).
void load_frame_cdfs(SequenceControl const& sequence, PictureControl& picture);

// The CDFs `picture` saves for later frames (8.2.4 exit process and 7.5), from the final CDFs of
// its tiles in `picture.coding->tile_cdfs`, into its entry.
void save_frame_cdfs(SequenceControl const& sequence, PictureControl& picture);

// The motion field (7.22) `picture` saves for later frames into its entry. Every block is intra,
// so it holds no motion.
void save_motion_field(SequenceControl const& sequence, PictureControl const& picture);

} // namespace nyav2
