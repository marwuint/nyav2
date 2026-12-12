#pragma once

#include "Codec/decision_log.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <memory>

// Mode decision of one picture: a recursive partition search over the blocks the syntax
// allows, a staged luma mode search with transform partitions and types, a chroma mode
// search and, in an inter picture, an inter mode search, all costed as D + lambda * R
// (Codec/rd_cost.hpp, Codec/rate_model.hpp). Every list of candidates comes from the
// sequence's `CandidatePolicy` (Codec/candidate_policy.hpp).
//
// One superblock is one unit of work. The search reads only what the superblocks to the left,
// above and above right have finished (reconstruction, mode info, the partition and
// coefficient contexts at the superblock's edges, and the entropy state of its row), so the
// result is the same in any wavefront order, at any thread count.

namespace nyav2 {

// The buffers of one worker's searches. A search writes every buffer before it reads it, so
// nothing carries from one superblock to the next.
class ModeDecisionScratch {
  public:
    explicit ModeDecisionScratch(SequenceControl const& sequence);
    ModeDecisionScratch(ModeDecisionScratch&&) noexcept;
    ModeDecisionScratch& operator=(ModeDecisionScratch&&) noexcept;
    ModeDecisionScratch(ModeDecisionScratch const&) = delete;
    ModeDecisionScratch& operator=(ModeDecisionScratch const&) = delete;
    ~ModeDecisionScratch();

    struct Buffers;

    [[nodiscard]] Buffers& buffers() {
        return *buffers_;
    }

  private:
    std::unique_ptr<Buffers> buffers_;
};

// Per-picture setup: the quantizer and lambda of `picture.qindex`, the picture's decision map,
// room for the decisions the configuration collects and, in an inter picture, the projected
// motion field in the coding state, worked out in `scratch`.
void prepare_mode_decision(
    SequenceControl const& sequence,
    PictureControl& picture,
    MotionFieldScratch& scratch
) NY_PRE(picture.qindex > 0);

// Searches superblock (sb_row, sb_col) and codes what it finds: reconstructs it into
// `picture.reconstruction`, records its partitions, coefficients and transform types in its
// `SuperblockState`, places its blocks in the mode info grid, records the facts the in-loop
// filters need, and moves the entropy state of its superblock row on.
void decide_superblock(
    SequenceControl const& sequence,
    PictureControl& picture,
    ModeDecisionScratch& scratch,
    int sb_row,
    int sb_col
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows && sb_col >= 0 && sb_col < sequence.sb_cols);

// Whether superblock `sb_index` of the picture shown at `display_order` is one of the
// configuration's sampled full searches.
[[nodiscard]] bool full_search_sampled(
    DecisionConfig const& config,
    int64_t display_order,
    int sb_index
);

// Keeps what mode decision and the tile writer measured of each superblock for
// `collect_decisions`, when the configuration has a sink. Call it while the picture has its
// coding state.
void keep_superblock_rates(SequenceControl const& sequence, PictureControl& picture) NY_PRE(
    static_cast<bool>(picture.coding)
);

// The decisions the picture's superblocks collected, in superblock raster order, for the sink.
// Empties the picture's buffers.
[[nodiscard]] PictureDecisions collect_decisions(
    SequenceControl const& sequence,
    PictureControl& picture
);

} // namespace nyav2
