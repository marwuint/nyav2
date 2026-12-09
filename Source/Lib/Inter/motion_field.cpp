#include "Inter/motion_field.hpp"

#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Globals/contracts.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/mv_prediction.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

// The spec shifts and masks signed positions; C++20 defines both.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

namespace {

// AV2 spec constants (section 3).
constexpr int mf_refmvs_limit = (1 << 11) - 1; // REFMVS_LIMIT
constexpr int mf_stack_size = 4; // MFMV_STACK_SIZE
constexpr int mf_tip_stack_size = 3; // TIP_MFMV_STACK_SIZE
constexpr int mf_phases = 3;
constexpr int no_ref = -1; // NONE as a reference index

constexpr size_t mf_index(int const value) {
    return static_cast<size_t>(value);
}

constexpr int mf_abs(int const value) {
    return value < 0 ? -value : value;
}

constexpr int32_t mf_clip(int32_t const value) {
    return std::clamp(value, -mf_refmvs_limit, mf_refmvs_limit);
}

[[nodiscard]] Mv mf_clip(Mv const mv) {
    return {.row = mf_clip(mv.row), .col = mf_clip(mv.col)};
}

[[nodiscard]] Mv mf_negate(Mv const mv) {
    return {.row = -mv.row, .col = -mv.col};
}

// The result of the get sampled position process.
struct MfPosition {
    bool valid = false;
    int y8 = 0;
    int x8 = 0;
};

// MfTrajPos and TrajPosValid at one position.
struct MfTrajPos {
    bool valid = false;
    int y8 = 0;
    int x8 = 0;
};

// The saved vector at one position, as the projection reads it: `mv` uncompressed, `end_frame`
// startRefMap[ srcRef ] and `ref_offset` refOffset.
struct MfCandidate {
    Mv mv{};
    int end_frame = no_ref;
    int ref_offset = 0;
};

// The per-source values of the projection process (7.9.3).
struct MfSource {
    SavedMotionField const* saved = nullptr;
    RecordedProjection projection{};
    int dst_sign = 1;
    int ref_to_cur = 0;
    std::array<int, refs_per_frame> start_ref_map{};
};

class MotionFieldEstimator {
  public:
    MotionFieldEstimator(
        MvPredFrame const& frame,
        MotionFieldParams const& params,
        std::span<SavedMotionField const* const> refs
    )
        : frame_(frame)
        , params_(params)
        , refs_(refs)
        , w8_(frame.mi_cols >> 1)
        , h8_(frame.mi_rows >> 1)
        , field_(make_motion_field(frame.mi_rows, frame.mi_cols)) {
        for (auto& phase : traj_pos_) {
            for (auto& plane : phase) {
                plane.assign(field_.samples.size(), MfTrajPos{});
            }
        }
    }

    [[nodiscard]] ProjectedMotionField run();

  private:
    // 7.9.1
    [[nodiscard]] int num_total() const {
        return params_.num_total_refs;
    }

    [[nodiscard]] int order_hint_of(int const rf) const {
        return frame_.order_hints[mf_index(rf)];
    }

    [[nodiscard]] SavedMotionField const& saved_of(int const rf) const {
        return *refs_[mf_index(rf)];
    }

    void sort_refs();
    void topo_sort_refs(int rf);
    void topo_sort_all();
    [[nodiscard]] bool is_ref_overlay(int ref) const;
    [[nodiscard]] bool has_future_ref(int ref) const;
    [[nodiscard]] bool has_past_ref(int ref) const;
    [[nodiscard]] int dist_to_closest_interp_ref(int start_frame, bool find_forward) const;
    [[nodiscard]] bool is_eligible(SavedMotionField const& saved) const;
    void record_projection_with_type(bool doing_tip, int ref, bool bwd, int target, int max_check);
    void record_projection(int ref, bool bwd);
    void record_tip_projection(int ref, bool bwd, int target);
    void record_tip_pair();
    void record_groups();
    void record_all();

    // 7.9.2
    [[nodiscard]] int tmvp_shift() const;
    [[nodiscard]] int tmvp_phase(int x8) const;
    [[nodiscard]] bool tmvp_avail(int base8, int loc8, int max8) const;
    void fill_traj_gap();
    void fill_traj_mv(int rf, int y8, int x8, int dy, int dx);

    // 7.9.3
    void project(RecordedProjection const& projection);
    void project_position(MfSource const& state, int y8, int x8);
    void store_trajectory(
        MfSource const& state,
        MfCandidate const& cand,
        MfPosition const& pos,
        int y8,
        int x8
    );
    void check_traj_intersect(int src, int x8, int y8, int end_frame, Mv mv);
    void extend_traj(int k, int to, int from, MfTrajPos cell, Mv delta);

    // 7.9.6 to 7.9.8
    [[nodiscard]] MfPosition get_sampled_position(int x8, int y8, int dst_sign, Mv proj) const;
    [[nodiscard]] bool check_block_position(
        bool valid,
        int pos_x8,
        int pos_y8,
        int base_x8,
        int base_y8
    );

    [[nodiscard]] size_t at(int const y8, int const x8) const {
        return (mf_index(y8) * mf_index(w8_)) + mf_index(x8);
    }

    [[nodiscard]] TrajSample& traj(int const rf, int const y8, int const x8) {
        return field_.traj[mf_index(rf)][at(y8, x8)];
    }

    [[nodiscard]] MfTrajPos& traj_pos(int const k, int const rf, int const y8, int const x8) {
        return traj_pos_[mf_index(k)][mf_index(rf)][at(y8, x8)];
    }

    MvPredFrame const& frame_;
    MotionFieldParams const& params_;
    std::span<SavedMotionField const* const> refs_;
    int w8_;
    int h8_;
    MotionField field_;
    std::array<std::array<std::vector<MfTrajPos>, refs_per_frame>, mf_phases> traj_pos_;

    std::array<int, refs_per_frame> sort_ref_{};
    int cur_idx_ = no_ref;
    std::array<bool, refs_per_frame> visited_{};
    std::array<int, refs_per_frame> depth_{};
    std::array<std::array<bool, 2>, refs_per_frame> checked_{};
    std::array<int, refs_per_frame> stack_{};
    int stack_count_ = 0;
    MotionFieldTrace trace_;
    int process_count_ = 0;
    RefFrame closest_past_ = RefFrame::None;
    RefFrame closest_future_ = RefFrame::None;
};

// AV2 spec 7.9.1: the references in order of order hint, the index of the last one before the
// current frame, and the topological sort of the references by what they were projected from.
void MotionFieldEstimator::sort_refs() {
    for (int i = 0; i < num_total(); ++i) {
        sort_ref_[mf_index(i)] = i;
    }
    for (int i = 0; i < num_total(); ++i) {
        for (int j = i + 1; j < num_total(); ++j) {
            if (relative_dist(
                    order_hint_of(sort_ref_[mf_index(j)]),
                    order_hint_of(sort_ref_[mf_index(i)])
                )
                < 0) {
                std::swap(sort_ref_[mf_index(i)], sort_ref_[mf_index(j)]);
            }
        }
    }
    cur_idx_ = no_ref;
    for (int i = 0; i < num_total(); ++i) {
        if (relative_dist(order_hint_of(sort_ref_[mf_index(i)]), frame_.order_hint) < 0) {
            cur_idx_ = i;
        } else {
            break;
        }
    }
}

bool MotionFieldEstimator::is_ref_overlay(int const ref) const {
    SavedMotionField const& saved = saved_of(ref);
    for (int i = 0; i < saved.num_total_refs; ++i) {
        if (saved.saved_order_hints[mf_index(i)] == saved.order_hint) {
            return true;
        }
    }
    return false;
}

// The spec's recursion: each reference is visited once, so it is at most seven deep.
// NOLINTNEXTLINE(misc-no-recursion)
void MotionFieldEstimator::topo_sort_refs(int const rf) {
    if (visited_[mf_index(rf)]) {
        return;
    }
    visited_[mf_index(rf)] = true;
    SavedMotionField const& saved = saved_of(rf);
    if (saved.kind == SavedFrameKind::Inter) {
        for (int i = 0; i < saved.num_total_refs; ++i) {
            int const hint = saved.saved_order_hints[mf_index(i)];
            if (hint == restricted_order_hint) {
                continue;
            }
            for (int j = 0; j < num_total(); ++j) {
                if (order_hint_of(j) != hint) {
                    continue;
                }
                if (is_ref_overlay(j)) {
                    ++trace_.overlay_skips;
                    continue;
                }
                topo_sort_refs(j);
                break;
            }
        }
    }
    depth_[mf_index(rf)] = stack_count_;
    stack_[mf_index(stack_count_)] = rf;
    ++stack_count_;
}

void MotionFieldEstimator::topo_sort_all() {
    visited_.fill(false);
    depth_.fill(no_ref);
    for (auto& checked : checked_) {
        checked.fill(false);
    }
    stack_count_ = 0;
    for (int rf = 0; rf < num_total(); ++rf) {
        if (order_hint_of(rf) != restricted_order_hint) {
            topo_sort_refs(rf);
        }
    }
}

bool MotionFieldEstimator::has_future_ref(int const ref) const {
    if (order_hint_of(ref) == restricted_order_hint) {
        return false;
    }
    SavedMotionField const& saved = saved_of(ref);
    for (int i = 0; i < saved.num_total_refs; ++i) {
        int const hint = saved.saved_order_hints[mf_index(i)];
        if (hint != restricted_order_hint && hint > saved.order_hint) {
            return true;
        }
    }
    return false;
}

bool MotionFieldEstimator::has_past_ref(int const ref) const {
    if (order_hint_of(ref) == restricted_order_hint) {
        return false;
    }
    SavedMotionField const& saved = saved_of(ref);
    for (int i = 0; i < saved.num_total_refs; ++i) {
        int const hint = saved.saved_order_hints[mf_index(i)];
        if (hint != restricted_order_hint && hint < saved.order_hint) {
            return true;
        }
    }
    return false;
}

bool MotionFieldEstimator::is_eligible(SavedMotionField const& saved) const {
    return saved.kind != SavedFrameKind::Intra && saved.frame_width == params_.frame_width
           && saved.frame_height == params_.frame_height;
}

int MotionFieldEstimator::dist_to_closest_interp_ref(
    int const start_frame,
    bool const find_forward
) const {
    constexpr int far = 0x7fffffff;
    SavedMotionField const& saved = saved_of(start_frame);
    if (!is_eligible(saved)) {
        return far;
    }
    int closest = far;
    for (int ref = 0; ref < saved.num_total_refs; ++ref) {
        int const offset = saved.saved_order_hints[mf_index(ref)];
        if (offset == restricted_order_hint) {
            continue;
        }
        int const start_to_ref = relative_dist(order_hint_of(start_frame), offset);
        int const cur_to_ref = relative_dist(frame_.order_hint, offset);
        bool const two_sides = find_forward ? (start_to_ref > 0 && cur_to_ref > 0)
                                            : (start_to_ref < 0 && cur_to_ref < 0);
        if (two_sides) {
            closest = std::min(closest, mf_abs(start_to_ref));
        }
    }
    return closest;
}

void MotionFieldEstimator::record_projection_with_type(
    bool const doing_tip,
    int const ref,
    bool bwd,
    int const target,
    int const max_check
) {
    SavedMotionField const& saved = saved_of(ref);
    if (!is_eligible(saved)) {
        ++(saved.kind == SavedFrameKind::Intra ? trace_.ineligible_type_skips
                                               : trace_.ineligible_size_skips);
        return;
    }
    if (mf_abs(relative_dist(order_hint_of(ref), frame_.order_hint)) > max_frame_distance) {
        ++trace_.distance_skips;
        return;
    }
    if (params_.bru_ref != RefFrame::None) {
        int const bru = static_cast<int>(params_.bru_ref);
        if (bru == ref || (doing_tip && bru == target)) {
            ++trace_.bru_skips;
            return;
        }
    }
    if (doing_tip) {
        bwd = order_hint_of(ref) < order_hint_of(target);
    }
    if (process_count_ >= max_check || checked_[mf_index(ref)][bwd ? 1 : 0]) {
        return;
    }
    checked_[mf_index(ref)][bwd ? 1 : 0] = true;
    trace_.projections[mf_index(process_count_)] = {.ref = ref, .bwd = bwd, .target = target};
    ++process_count_;
}

void MotionFieldEstimator::record_projection(int const ref, bool const bwd) {
    record_projection_with_type(false, ref, bwd, no_ref, mf_tip_stack_size);
}

void MotionFieldEstimator::record_tip_projection(int const ref, bool const bwd, int const target) {
    record_projection_with_type(true, ref, bwd, target, mf_tip_stack_size);
}

// The TIP pair of the current frame and its projection, when the frame can use TIP.
void MotionFieldEstimator::record_tip_pair() {
    bool const both_sides = frame_.num_future_refs > 0 && frame_.num_past_refs > 0;
    bool const can_use_tip = params_.enable_tip && (both_sides || frame_.num_past_refs >= 2);
    if (!can_use_tip) {
        closest_past_ = RefFrame::None;
        closest_future_ = RefFrame::None;
        return;
    }
    int const past = sort_ref_[mf_index(cur_idx_)];
    int const future = sort_ref_[mf_index(both_sides ? cur_idx_ + 1 : cur_idx_ - 1)];
    if (depth_[mf_index(past)] > depth_[mf_index(future)]) {
        record_tip_projection(past, true, future);
    } else {
        record_tip_projection(future, false, past);
    }
    trace_.tip_projection = process_count_ > 0;
    closest_past_ = inter_ref(past);
    closest_future_ = inter_ref(future);
}

// The two groups of a past and a future reference around the current frame.
void MotionFieldEstimator::record_groups() {
    for (int group = 0; group < 2; ++group) {
        int past_idx = cur_idx_ >= group ? cur_idx_ - group : no_ref;
        if (past_idx >= 0 && !has_future_ref(sort_ref_[mf_index(past_idx)])) {
            past_idx = no_ref;
        }
        int const past_dist =
            past_idx >= 0 ? dist_to_closest_interp_ref(sort_ref_[mf_index(past_idx)], false) : -1;
        int future_idx = cur_idx_ < num_total() - group - 1 ? cur_idx_ + 1 + group : no_ref;
        if (future_idx >= 0 && !has_past_ref(sort_ref_[mf_index(future_idx)])) {
            future_idx = no_ref;
        }
        int const future_dist =
            future_idx >= 0 ? dist_to_closest_interp_ref(sort_ref_[mf_index(future_idx)], true)
                            : -1;
        bool const future_first = future_dist < past_dist;
        for (int step = 0; step < 2; ++step) {
            bool const do_future = (step == 0) == future_first;
            if (do_future && future_idx >= 0) {
                record_projection(sort_ref_[mf_index(future_idx)], false);
            }
            if (!do_future && past_idx >= 0) {
                record_projection(sort_ref_[mf_index(past_idx)], true);
            }
        }
    }
}

void MotionFieldEstimator::record_all() {
    process_count_ = 0;
    record_tip_pair();
    record_groups();
    if (cur_idx_ >= 0) {
        record_projection(sort_ref_[mf_index(cur_idx_)], false);
    }
    if (cur_idx_ >= 1) {
        record_projection(sort_ref_[mf_index(cur_idx_ - 1)], false);
    }
    for (int ri = stack_count_ - 1; ri > 0; --ri) {
        int const ref = stack_[mf_index(ri)];
        bool bwd = order_hint_of(ref) < frame_.order_hint;
        for (int j = 0; j < 2; ++j) {
            if (!checked_[mf_index(ref)][bwd ? 1 : 0]) {
                int const before = process_count_;
                record_projection_with_type(false, ref, bwd, no_ref, mf_stack_size);
                trace_.stack_records += process_count_ - before;
            }
            bwd = !bwd;
        }
    }
}

// AV2 spec 7.9.2.
int MotionFieldEstimator::tmvp_shift() const {
    return frame_.sb_size == BlockSize::Block64x64 || params_.proj_step == 1 ? 3 : 4;
}

int MotionFieldEstimator::tmvp_phase(int const x8) const {
    return (x8 >> tmvp_shift()) % mf_phases;
}

bool MotionFieldEstimator::tmvp_avail(int const base8, int const loc8, int const max8) const {
    if (loc8 >= max8) {
        return false;
    }
    return (base8 >> tmvp_shift()) == (loc8 >> tmvp_shift());
}

// The mf_calc_avg function of spec 7.10.5.
int mf_calc_avg(int const sum, int const count) {
    if (count == 1) {
        return sum;
    }
    if (count == 2) {
        return static_cast<int>(round2_signed(sum, 1));
    }
    if (count == 3) {
        return static_cast<int>(round2_signed(int64_t{sum} * 85, 8));
    }
    return static_cast<int>(round2_signed(sum, 2));
}

void MotionFieldEstimator::fill_traj_mv(
    int const rf,
    int const y8,
    int const x8,
    int const dy,
    int const dx
) {
    if (!traj(rf, y8, x8).valid || y8 + dy == h8_ || x8 + dx == w8_) {
        return;
    }
    int count = 1;
    Mv sum = traj(rf, y8, x8).mv;
    auto const add = [&](int const y, int const x) {
        ++count;
        sum.row += traj(rf, y, x).mv.row;
        sum.col += traj(rf, y, x).mv.col;
    };
    bool const right = dx > 0 && tmvp_avail(x8, x8 + 2, w8_) && traj(rf, y8, x8 + 2).valid;
    bool const below = dy > 0 && tmvp_avail(y8, y8 + 2, h8_) && traj(rf, y8 + 2, x8).valid;
    bool const diagonal = dy > 0 && dx > 0 && tmvp_avail(x8, x8 + 2, w8_)
                          && tmvp_avail(y8, y8 + 2, h8_) && traj(rf, y8 + 2, x8 + 2).valid;
    if (right) {
        add(y8, x8 + 2);
    }
    if (below) {
        add(y8 + 2, x8);
    }
    if (diagonal) {
        add(y8 + 2, x8 + 2);
    }
    ++trace_.gap_fills;
    TrajSample& out = traj(rf, y8 + dy, x8 + dx);
    out.mv = {.row = mf_calc_avg(sum.row, count), .col = mf_calc_avg(sum.col, count)};
    out.valid = true;
}

void MotionFieldEstimator::fill_traj_gap() {
    if (params_.proj_step != 2) {
        return;
    }
    for (int rf = 0; rf < num_total(); ++rf) {
        for (int y8 = 0; y8 < h8_; y8 += 2) {
            for (int x8 = 0; x8 < w8_; x8 += 2) {
                fill_traj_mv(rf, y8, x8, 0, 1);
                fill_traj_mv(rf, y8, x8, 1, 0);
                fill_traj_mv(rf, y8, x8, 1, 1);
            }
        }
    }
}

// AV2 spec 7.9.7 (get block position no constraint) and 7.9.6.
MfPosition MotionFieldEstimator::get_sampled_position(
    int const x8,
    int const y8,
    int const dst_sign,
    Mv const proj
) const {
    MfPosition pos{.valid = true, .y8 = y8, .x8 = x8};
    auto const project = [&](int const v8, int const delta, int const max8) {
        int const offset8 = delta >= 0 ? delta >> (3 + 1 + 2) : -((-delta) >> (3 + 1 + 2));
        int const result = v8 + (dst_sign * offset8);
        if (result < 0 || result >= max8) {
            pos.valid = false;
        }
        return result;
    };
    pos.y8 = project(y8, proj.row, h8_);
    pos.x8 = project(x8, proj.col, w8_);
    if (params_.proj_step == 2) {
        pos.x8 -= pos.x8 & 1;
        pos.y8 -= pos.y8 & 1;
    }
    return pos;
}

// AV2 spec 7.9.8.
bool MotionFieldEstimator::check_block_position(
    bool const valid,
    int const pos_x8,
    int const pos_y8,
    int const base_x8,
    int const base_y8
) {
    if (!valid) {
        return false;
    }
    int const shift = tmvp_shift();
    for (int ord = 0; ord < 2; ++ord) {
        int const v8 = ord != 0 ? base_x8 : base_y8;
        int const sb_off8 = 1 << shift;
        int max_off8 = 0;
        if (ord != 0) {
            max_off8 = params_.proj_step > 1 ? sb_off8 : sb_off8 >> 1;
        }
        int const base8 = (v8 >> shift) << shift;
        int const pos8 = ord != 0 ? pos_x8 : pos_y8;
        if (pos8 < base8 - max_off8 || pos8 >= base8 + sb_off8 + max_off8) {
            ++trace_.position_rejects;
            return false;
        }
    }
    return true;
}

// AV2 spec 7.9.3: the part of check_traj_intersect that carries a trajectory from `from` to
// `to` over the position `cell` and records where `to` ends up.
void MotionFieldEstimator::extend_traj(
    int const k,
    int const to,
    int const from,
    MfTrajPos const cell,
    Mv const delta
) {
    Mv const base = traj(from, cell.y8, cell.x8).mv;
    TrajSample& out = traj(to, cell.y8, cell.x8);
    out.mv = mf_clip(Mv{.row = base.row + delta.row, .col = base.col + delta.col});
    out.valid = true;
    MfPosition const pos = get_sampled_position(cell.x8, cell.y8, 1, out.mv);
    if (check_block_position(pos.valid, pos.x8, pos.y8, cell.x8, cell.y8)) {
        traj_pos(k, to, pos.y8, pos.x8) = {.valid = true, .y8 = cell.y8, .x8 = cell.x8};
    }
}

void MotionFieldEstimator::check_traj_intersect(
    int const src,
    int const x8,
    int const y8,
    int const end_frame,
    Mv const mv
) {
    if (end_frame == no_ref) {
        return;
    }
    for (int k = 0; k < mf_phases; ++k) {
        MfTrajPos const cell = traj_pos(k, src, y8, x8);
        if (cell.valid && !traj(end_frame, cell.y8, cell.x8).valid) {
            ++trace_.start_extensions;
            extend_traj(k, end_frame, src, cell, mv);
        }
    }
    MfPosition const end = get_sampled_position(x8, y8, 1, mv);
    if (!end.valid) {
        return;
    }
    for (int k = 0; k < mf_phases; ++k) {
        MfTrajPos const cell = traj_pos(k, end_frame, end.y8, end.x8);
        if (cell.valid && check_block_position(true, x8, y8, cell.x8, cell.y8)
            && !traj(src, cell.y8, cell.x8).valid) {
            ++trace_.end_extensions;
            extend_traj(k, src, end_frame, cell, mf_negate(mv));
        }
    }
}

// The trajectory part of a stored projection of the position (`y8`, `x8`) to `pos`: the source
// and the end frame get a vector there.
void MotionFieldEstimator::store_trajectory(
    MfSource const& state,
    MfCandidate const& cand,
    MfPosition const& pos,
    int const y8,
    int const x8
) {
    int const src = state.projection.ref;
    int const k = tmvp_phase(pos.x8);
    traj_pos(k, src, y8, x8) = {.valid = true, .y8 = pos.y8, .x8 = pos.x8};
    Mv const proj = get_mv_projection(cand.mv, state.ref_to_cur * state.dst_sign, cand.ref_offset);
    traj(src, pos.y8, pos.x8) = {.valid = true, .mv = mf_clip(mf_negate(proj))};
    if (cand.end_frame == no_ref) {
        return;
    }
    Mv const end_mv = get_mv_projection(
        cand.mv,
        cand.ref_offset - (state.ref_to_cur * state.dst_sign),
        cand.ref_offset
    );
    traj(cand.end_frame, pos.y8, pos.x8) = {.valid = true, .mv = mf_clip(end_mv)};
    MfPosition const target = get_sampled_position(x8, y8, 1, cand.mv);
    if (check_block_position(target.valid, target.x8, target.y8, pos.x8, pos.y8)) {
        traj_pos(k, cand.end_frame, target.y8, target.x8) = {
            .valid = true,
            .y8 = pos.y8,
            .x8 = pos.x8,
        };
    }
}

// One position of the projection loop of 7.9.3.
void MotionFieldEstimator::project_position(MfSource const& state, int const y8, int const x8) {
    RecordedProjection const& projection = state.projection;
    SavedMotionField const& saved = *state.saved;
    size_t const list = projection.bwd ? 1 : 0;
    SavedMv const& saved_mv = saved.at(y8, x8);
    RefFrame const src_ref = saved_mv.ref_frame[list];
    if (!is_inter_ref_frame(src_ref)) {
        return;
    }
    NY_ASSERT(is_frame_ref(src_ref));
    MfCandidate cand;
    cand.mv = {
        .row = uncompress_mv_component(saved_mv.mv[list].row),
        .col = uncompress_mv_component(saved_mv.mv[list].col),
    };
    cand.end_frame = state.start_ref_map[ref_index(src_ref)];
    if (frame_.enable_mv_traj) {
        check_traj_intersect(projection.ref, x8, y8, cand.end_frame, cand.mv);
    }
    int const saved_hint = saved.saved_order_hints[ref_index(src_ref)];
    cand.ref_offset = relative_dist(order_hint_of(projection.ref), saved_hint);
    if (saved_hint == restricted_order_hint) {
        cand.ref_offset = 0;
        ++trace_.saved_restricted;
    }
    bool const pos_valid = mf_abs(cand.ref_offset) <= max_frame_distance;
    if (projection.bwd) {
        cand.ref_offset = -cand.ref_offset;
    }
    if (!pos_valid || cand.ref_offset < 0) {
        return;
    }
    Mv const proj = get_mv_projection(cand.mv, state.ref_to_cur * state.dst_sign, cand.ref_offset);
    MfPosition pos = get_sampled_position(x8, y8, projection.bwd ? 1 : state.dst_sign, proj);
    pos.valid = check_block_position(pos.valid, x8, y8, pos.x8, pos.y8);
    if (!pos.valid) {
        return;
    }
    MotionFieldSample& sample = field_.samples[at(pos.y8, pos.x8)];
    bool const replace = projection.target != no_ref && projection.target == cand.end_frame
                         && sample.offset != cand.ref_offset;
    if (sample.valid && !replace) {
        return;
    }
    trace_.target_replacements += sample.valid ? 1 : 0;
    if (frame_.enable_mv_traj) {
        store_trajectory(state, cand, pos, y8, x8);
    }
    sample.valid = true;
    sample.mv = projection.bwd ? mf_negate(cand.mv) : cand.mv;
    sample.offset = static_cast<int8_t>(cand.ref_offset);
}

void MotionFieldEstimator::project(RecordedProjection const& projection) {
    SavedMotionField const& saved = saved_of(projection.ref);
    NY_ASSERT(saved_motion_field_valid(saved) && saved.width8 == w8_ && saved.height8 == h8_);
    MfSource state;
    state.saved = &saved;
    state.projection = projection;
    state.dst_sign = projection.bwd ? -1 : 1;
    state.ref_to_cur = relative_dist(order_hint_of(projection.ref), frame_.order_hint);
    state.start_ref_map.fill(no_ref);
    for (int k = 0; k < saved.num_total_refs; ++k) {
        int const hint = saved.saved_order_hints[mf_index(k)];
        for (int rf = 0; rf < num_total(); ++rf) {
            if (hint == order_hint_of(rf) && order_hint_of(rf) != order_hint_of(projection.ref)
                && hint != restricted_order_hint && order_hint_of(rf) != restricted_order_hint) {
                state.start_ref_map[mf_index(k)] = rf;
                break;
            }
        }
    }
    for (int y8 = 0; y8 < h8_; y8 += params_.proj_step) {
        for (int x8 = 0; x8 < w8_; x8 += params_.proj_step) {
            project_position(state, y8, x8);
        }
    }
}

ProjectedMotionField MotionFieldEstimator::run() {
    sort_refs();
    topo_sort_all();
    if (stack_count_ < 2) {
        trace_.terminated_early = 1;
        // ClosestPast and ClosestFuture keep their 7.8 values, which OrigClosest* copied.
        return {
            .field = std::move(field_),
            .closest_past = frame_.orig_closest_past,
            .closest_future = frame_.orig_closest_future,
            .trace = trace_,
        };
    }
    record_all();
    trace_.recorded_count = process_count_;
    if (params_.reduced_ref_frame_mvs_mode) {
        process_count_ = std::min(1, process_count_);
    }
    trace_.projection_count = process_count_;
    for (int i = 0; i < process_count_; ++i) {
        project(trace_.projections[mf_index(i)]);
    }
    if (frame_.enable_mv_traj) {
        fill_traj_gap();
    }
    return {
        .field = std::move(field_),
        .closest_past = closest_past_,
        .closest_future = closest_future_,
        .trace = trace_,
    };
}

} // namespace

bool saved_motion_field_valid(SavedMotionField const& saved) {
    return saved.width8 >= 0 && saved.height8 >= 0 && saved.num_total_refs >= 0
           && saved.num_total_refs <= refs_per_frame
           && saved.mvs.size()
                  == static_cast<size_t>(saved.width8) * static_cast<size_t>(saved.height8);
}

bool motion_field_params_valid(MvPredFrame const& frame, MotionFieldParams const& params) {
    bool const bru_ok = params.bru_ref == RefFrame::None
                        || (is_frame_ref(params.bru_ref)
                            && static_cast<int>(params.bru_ref) < params.num_total_refs);
    return frame.mi_rows > 0 && frame.mi_cols > 0 && frame.mi_rows % 2 == 0
           && frame.mi_cols % 2 == 0 && sb_size_valid(frame.sb_size) && params.num_total_refs >= 0
           && params.num_total_refs <= refs_per_frame
           && (params.proj_step == 1 || params.proj_step == 2) && frame.num_past_refs >= 0
           && frame.num_future_refs >= 0
           && frame.num_past_refs + frame.num_future_refs <= params.num_total_refs && bru_ok;
}

ProjectedMotionField project_motion_field(
    MvPredFrame const& frame,
    MotionFieldParams const& params,
    std::span<SavedMotionField const* const> refs
) {
    return MotionFieldEstimator(frame, params, refs).run();
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
