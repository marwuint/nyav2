#pragma once

#include "Common/mv.hpp"
#include "Globals/contracts.hpp"
#include "Inter/mv_prediction.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

// Motion field estimation (AV2 spec 7.9): projects the motion saved with the reference frames
// onto the 8x8 grid of the current frame, and follows motion trajectories through them. The
// result feeds the temporal candidates of find_mv_stack (7.12.2.7) and, after the TIP setup of
// 7.10 (not here), TIP prediction.
namespace nyav2 {

// The spec shifts signed magnitudes of at most 11 bits; C++20 defines it.
// NOLINTBEGIN(bugprone-signed-bitwise)
// AV2 spec 7.22 compression_mv and uncompression_mv: a saved component keeps 4 bits of
// mantissa above its leading one.
[[nodiscard]] constexpr int32_t compress_mv_component(int32_t const v) {
    int32_t const a = v < 0 ? -v : v;
    int msb = -1;
    for (int32_t x = a; x != 0; x >>= 1) {
        ++msb;
    }
    int const step_log2 = msb - 4 > 0 ? msb - 4 : 0;
    int32_t const c = (a >> step_log2) + (step_log2 << 4);
    return v < 0 ? -c : c;
}

[[nodiscard]] constexpr int32_t uncompress_mv_component(int32_t const v) {
    int32_t const c = v < 0 ? -v : v;
    int const step_log2 = (c >> 4) - 1 > 0 ? (c >> 4) - 1 : 0;
    int32_t const a = (c - (step_log2 << 4)) << step_log2;
    return v < 0 ? -a : a;
}

// NOLINTEND(bugprone-signed-bitwise)

// RefFrameType of a saved frame as the projection reads it: a key or intra-only frame has no
// motion; a switch frame has motion but takes no part in the topological sort.
enum class SavedFrameKind : uint8_t {
    Intra,
    Switch,
    Inter,
};

// One 8x8 position of a saved field (SavedRefFrames, SavedMvs): per list a frame reference of
// the saved frame (an index into its own references) or None, and the compressed vector.
struct SavedMv {
    std::array<RefFrame, 2> ref_frame{RefFrame::None, RefFrame::None};
    std::array<Mv, 2> mv{};
};

// What the current frame reads from one of its references, through ref_frame_idx.
struct SavedMotionField {
    SavedFrameKind kind = SavedFrameKind::Intra; // RefFrameType
    int frame_width = 0; // RefFrameWidth
    int frame_height = 0; // RefFrameHeight
    int order_hint = 0; // RefOrderHint, RESTRICTED_OH for a restricted frame
    int num_total_refs = 0; // RefNumTotalRefs
    std::array<int, refs_per_frame> saved_order_hints{}; // SavedOrderHints
    // The saved frame's MiCols >> 1 by MiRows >> 1 positions, row by row.
    int width8 = 0;
    int height8 = 0;
    std::vector<SavedMv> mvs;

    [[nodiscard]] SavedMv const& at(int const y8, int const x8) const {
        return mvs
            [(static_cast<size_t>(y8) * static_cast<size_t>(width8)) + static_cast<size_t>(x8)];
    }
};

[[nodiscard]] bool saved_motion_field_valid(SavedMotionField const& saved);

// The inputs of 7.9 that find_mv_stack does not read.
struct MotionFieldParams {
    int frame_width = 0; // FrameWidth
    int frame_height = 0; // FrameHeight
    int num_total_refs = 0; // NumTotalRefs
    int proj_step = 1; // ProjStep
    bool enable_tip = false;
    bool reduced_ref_frame_mvs_mode = false;
    RefFrame bru_ref = RefFrame::None; // bru_ref when use_bru, else None
};

// One projection 7.9.1 recorded: MotionFieldRef, MotionFieldBwd and MotionFieldTargetFrame.
struct RecordedProjection {
    int ref = 0;
    bool bwd = false;
    int target = -1;
};

// What the process did, for the tests: the projections it ran and how often each branch an
// oracle has to reach was taken. No decoder output depends on it.
struct MotionFieldTrace {
    static constexpr int max_projections = 4; // MFMV_STACK_SIZE
    std::array<RecordedProjection, max_projections> projections{};
    int projection_count = 0; // after reduced_ref_frame_mvs_mode
    int recorded_count = 0; // before it
    bool tip_projection = false; // the first projection is the TIP pair's
    int terminated_early = 0; // MotionFieldStackCount < 2
    int overlay_skips = 0; // topo_sort_refs passed over an overlay reference
    int ineligible_type_skips = 0; // record_projection_with_type: an intra or key frame
    int ineligible_size_skips = 0; // record_projection_with_type: a frame of another size
    int stack_records = 0; // projections recorded from the topological stack
    int distance_skips = 0; // record_projection_with_type: more than MAX_FRAME_DISTANCE away
    int bru_skips = 0; // record_projection_with_type: the bru reference
    int saved_restricted = 0; // a saved vector that points at a restricted reference
    int position_rejects = 0; // check_block_position said no for a valid position
    int target_replacements = 0; // a projection replaced a position of another offset
    int start_extensions = 0; // check_traj_intersect, first loop
    int end_extensions = 0; // check_traj_intersect, second loop
    int gap_fills = 0; // fill_traj_mv
};

// MfTrajPos and TrajPosValid at one position.
struct MfTrajPos {
    bool valid = false;
    int y8 = 0;
    int x8 = 0;
};

inline constexpr int mf_phases = 3;

// The positions the trajectory search of 7.9 works in, per phase and reference. Kept from
// frame to frame, so the projection allocates them once.
struct MotionFieldScratch {
    std::array<std::array<std::vector<MfTrajPos>, refs_per_frame>, mf_phases> traj_pos;
};

// The references 7.9 leaves in ClosestPast and ClosestFuture: the TIP pair, or None when the
// frame cannot use TIP.
struct ProjectedMotionField {
    RefFrame closest_past = RefFrame::None;
    RefFrame closest_future = RefFrame::None;
    MotionFieldTrace trace;
};

[[nodiscard]] bool motion_field_params_valid(
    MvPredFrame const& frame,
    MotionFieldParams const& params
);

// AV2 spec 7.9. `refs[ i ]` is the saved field of reference i of the current frame
// (ref_frame_idx[ i ]); `frame` supplies MiRows, MiCols, SbSize, OrderHint, OrderHints,
// NumPastRefs, NumFutureRefs, OrigClosestPast, OrigClosestFuture and enable_mv_traj. The
// projected field is written to `field`, whatever it held, reusing its buffers and those of
// `scratch`.
[[nodiscard]] ProjectedMotionField project_motion_field(
    MvPredFrame const& frame,
    MotionFieldParams const& params,
    std::span<SavedMotionField const* const> refs,
    MotionFieldScratch& scratch,
    MotionField& field
) NY_PRE(motion_field_params_valid(frame, params)) NY_PRE(std::cmp_equal(refs.size(), params.num_total_refs));

} // namespace nyav2
