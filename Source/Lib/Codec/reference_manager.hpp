#pragma once

#include "Bitstream/frame_header.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Inter/motion_field.hpp"
#include "Runtime/object_pool.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
#include <span>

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
    // The references whose saved CDFs a frame with `derived` starts from
    // (`FrameSetup::cdf_sources`).
    [[nodiscard]] std::inplace_vector<uint8_t, 2> cdf_sources(
        DerivedReferences const& derived
    ) const;

    // Fills `picture.frame.primary_alternatives` for the picture's `primary_ref_search`: the
    // inter references other than the derived primary that `header` may signal instead, each
    // with what the decoder derives from it. The picture's references are set.
    void find_primary_alternatives(PictureControl& picture, FrameHeader header) const;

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

// The CDFs a tile of `picture` starts from with the CDF sources `sources` (set_primary_ref_
// frame_and_ctx, init_coeff_cdfs), into `fc`: the defaults of the picture's quantizer, or the
// first source's saved CDFs, blended with the second's (blend_cdfs).
void load_cdfs(FrameContext& fc, PictureControl const& picture, std::span<uint8_t const> sources);

// `load_cdfs` with the picture's CDF sources, into `picture.coding->initial_cdfs`.
void load_frame_cdfs(SequenceControl const& sequence, PictureControl& picture);

// Makes `choice`, one of the picture's primary alternatives, the primary reference its header
// signals: the frame's choice, what the decoder derives from it, and the CDF sources.
void signal_primary_reference(PictureControl& picture, PrimaryAlternative const& choice);

// The CDFs `picture` saves for later frames (8.2.4 exit process and 7.5), from the final CDFs of
// its tiles in `picture.coding->tile_cdfs`, into its entry.
void save_frame_cdfs(SequenceControl const& sequence, PictureControl& picture);

// The motion field (7.22) `picture` saves for later frames into its entry.
void save_motion_field(SequenceControl const& sequence, PictureControl const& picture);

// The 8x8 positions of `field` (its width8 by height8 already sized) as the luma blocks of an
// inter frame save them (7.22), the frame's order hint and its references' ordering a pair.
// A TIP frame also needs its reference pair and the scaled motion field.
void save_block_motion(ModeInfoGrid const& grid, FrameSetup const& frame, SavedMotionField& field, MvPredFrame const* prediction = nullptr, MotionField const* projected = nullptr) NY_PRE(
    !frame.inter.tip || (prediction != nullptr && projected != nullptr)
) NY_PRE(field.mvs.size() == static_cast<size_t>(field.width8) * static_cast<size_t>(field.height8)) NY_PRE(2 * field.width8 <= grid.mi_cols() && 2 * field.height8 <= grid.mi_rows());

} // namespace nyav2
