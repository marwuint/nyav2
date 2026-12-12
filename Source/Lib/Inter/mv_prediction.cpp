#include "Inter/mv_prediction.hpp"

#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Globals/contracts.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/warp.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

// The spec aligns columns with arithmetic shifts and masks of signed positions; C++20 defines
// both.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

namespace {

// AV2 spec constants (section 3).
constexpr int mi_size = 4;
constexpr int mv_border = 128;
constexpr int max_pr_num = 16;
constexpr int max_dr_stack_size = 4;
constexpr int max_dr_pr_num = 2;
constexpr int gm_trans_only_prec_diff = 13;

// AV2 spec 7.9.4, Div_Mult.
constexpr std::array<int32_t, 32> div_mult{
    // clang-format off
    0,    16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638,
    1489, 1365,  1260, 1170, 1092, 1024, 963,  910,  862,  819,  780,
    744,  712,   682,  655,  630,  606,  585,  564,  546,  528,
    // clang-format on
};

constexpr int32_t clip_mv(int64_t const value) {
    return static_cast<int32_t>(std::clamp<int64_t>(value, mv_low + 1, mv_upp - 1));
}

constexpr int abs_int(int const value) {
    return value < 0 ? -value : value;
}

constexpr size_t at_index(int const value) {
    return static_cast<size_t>(value);
}

// AV2 spec 5.20.9.4 and 5.20.9.5, clamp_mv_row and clamp_mv_col for the current block.
struct MvClamp {
    int mi_row = 0;
    int mi_col = 0;
    int bh4 = 0;
    int bw4 = 0;
    int mi_rows = 0;
    int mi_cols = 0;

    [[nodiscard]] Mv operator()(Mv const mv) const {
        int const row_low = (-(mi_row + bh4) * mi_size * 8) - mv_border;
        int const row_high = ((mi_rows - mi_row) * mi_size * 8) + mv_border;
        int const col_low = (-(mi_col + bw4) * mi_size * 8) - mv_border;
        int const col_high = ((mi_cols - mi_col) * mi_size * 8) + mv_border;
        return {
            .row = std::clamp(mv.row, row_low, row_high),
            .col = std::clamp(mv.col, col_low, col_high),
        };
    }
};

// The get_warp_motion_vector_xy_pos function of spec 7.12.2.4.
Mv warp_mv_at(WarpModel const& mat, int const pos_row, int const pos_col, MvClamp const& clamp) {
    int64_t const y = int64_t{pos_row} * mi_size;
    int64_t const x = int64_t{pos_col} * mi_size;
    auto const& p = mat.params;
    int64_t const xc = ((p[2] * x) + (p[3] * y) + p[0]) - (x * warpedmodel_one);
    int64_t const yc = ((p[4] * x) + (p[5] * y) + p[1]) - (y * warpedmodel_one);
    Mv const mv{
        .row = clip_mv(round2_signed(yc, warpedmodel_prec_bits - 3)),
        .col = clip_mv(round2_signed(xc, warpedmodel_prec_bits - 3)),
    };
    return clamp(mv);
}

// AV2 spec 7.12.2.2, get warp motion vector process.
Mv global_warp_mv(
    WarpModel const& params,
    MvPrecision const precision,
    MvPredBlock const& block,
    MvClamp const& clamp
) {
    int64_t const x = (int64_t{block.mi_col} * mi_size) + (block_width(block.size) / 2) - 1;
    int64_t const y = (int64_t{block.mi_row} * mi_size) + (block_height(block.size) / 2) - 1;
    auto const& p = params.params;
    int64_t const xc = ((p[2] - int64_t{warpedmodel_one}) * x) + (p[3] * y) + p[0];
    int64_t const yc = (p[4] * x) + ((p[5] - int64_t{warpedmodel_one}) * y) + p[1];
    Mv mv;
    if (precision == MvPrecision::EighthPel) {
        mv = {
            .row = clip_mv(round2_signed(yc, warpedmodel_prec_bits - 3)),
            .col = clip_mv(round2_signed(xc, warpedmodel_prec_bits - 3)),
        };
    } else {
        mv = {
            .row = clip_mv(round2_signed(yc, warpedmodel_prec_bits - 2) * 2),
            .col = clip_mv(round2_signed(xc, warpedmodel_prec_bits - 2) * 2),
        };
    }
    mv = clamp(mv);
    if (precision < MvPrecision::HalfPel) {
        mv = lower_mv_precision(mv, precision);
    }
    return mv;
}

// get_tip_offsets (spec 7.13.3): (refOffset, pastOffset, futureOffset).
struct TipOffsets {
    int ref = 0;
    int past = 0;
    int future = 0;
};

TipOffsets tip_offsets(MvPredFrame const& frame) {
    int const past_hint = frame.order_hints[ref_index(frame.closest_past)];
    int const future_hint = frame.order_hints[ref_index(frame.closest_future)];
    int const ref = frame.num_future_refs > 0 && frame.num_past_refs > 0
                        ? relative_dist(future_hint, past_hint)
                        : relative_dist(past_hint, future_hint);
    return {
        .ref = std::min(ref, max_frame_distance),
        .past = relative_dist(frame.order_hint, past_hint),
        .future = relative_dist(frame.order_hint, future_hint),
    };
}

// The decoded block at a position the spec reads without checking: a neighbour the scan
// found decoded, or one above or left of the current block inside the tile.
MvRefBlock const& neighbour(MvRefGrid const& grid, int const row, int const col) {
    int32_t const index = grid.unit(row, col).block;
    NY_ASSERT(index >= 0);
    return grid.blocks[static_cast<size_t>(index)];
}

using MvPair = std::array<Mv, 2>;
using SpatialPoint = MvSpatialScan::Point;

// The state of one find_mv_stack call: the spec's stacks and counters.
class StackBuilder {
  public:
    StackBuilder(
        MvPredBlock const& block,
        MvPredFrame const& frame,
        MvRefGrid const& grid,
        MotionField const& field,
        MvBanks const& banks,
        MvStack& out
    )
        : block_(block)
        , frame_(frame)
        , grid_(grid)
        , field_(field)
        , banks_(banks)
        , ref0_(block.ref_frame[0])
        , ref1_(block.ref_frame[1])
        , is_compound_(is_inter_ref_frame(block.ref_frame[1]))
        , bw4_(block_width_mi(block.size))
        , bh4_(block_height_mi(block.size))
        , is_sb_border_((block.mi_row & (block_height_mi(frame.sb_size) - 1)) == 0)
        , clamp_{
              .mi_row = block.mi_row,
              .mi_col = block.mi_col,
              .bh4 = block_height_mi(block.size),
              .bw4 = block_width_mi(block.size),
              .mi_rows = frame.mi_rows,
              .mi_cols = frame.mi_cols,
          }
        , out_(out) {}

    void run();

  private:
    [[nodiscard]] bool is_inside(int row, int col) const;
    [[nodiscard]] MvRefBlock const* decoded(int row, int col) const;
    [[nodiscard]] MvPair const& sub_mvs(int row, int col) const;
    [[nodiscard]] Mv get_mv(SpatialPoint const& point, int ref_list, int cand_list) const;
    [[nodiscard]] MvPair get_tip_cand(SpatialPoint const& point) const;
    [[nodiscard]] Mv motion_field_mv(RefFrame dst, int y8, int x8) const;
    [[nodiscard]] TrajSample const& traj(RefFrame ref) const;
    [[nodiscard]] int max_ref_mv_count() const;

    void generate_points_from_corners(int iter);
    void warp_corner(int delta_row, int delta_col, int adjust_col);
    void gather(MvSpatialScan& scan) const;
    void scan_points(std::span<SpatialPoint const> points);
    void temporal_scan();
    void temporal_sample(int delta_row, int delta_col);
    void add_warp_mv(MvRefBlock const& cand);
    void add_ref_mv(SpatialPoint const& point);
    void insert_warp_candidate(WarpModel const& params, WarpSource source);
    void search_stack(SpatialPoint const& point, int cand_list);
    void compound_search_stack(SpatialPoint const& point);
    void compound_add_derived(SpatialPoint const& point);
    [[nodiscard]] bool comp_mv_in_stack(Mv list0, Mv list1);
    void push_derived(MvPair const& mvs, MvSource source);
    void derive_from_tip(SpatialPoint const& point);
    void single_add_derived(SpatialPoint const& point, int cand_list);
    void derive_single_from_tip(SpatialPoint const& point, int cand_list);
    void tip_add_derived(SpatialPoint const& point);
    void sort(int end);
    void extra_search();
    void insert_mvp_candidate(int y_cand, int x_cand);
    void fill_from_bank();
    void check_rmb_cand(MvPair const& cand, uint8_t cwp_idx);
    void fill_from_derived();

    [[nodiscard]] MvCandidate& top() {
        return out_.candidates[at_index(out_.count)];
    }

    MvPredBlock const& block_;
    MvPredFrame const& frame_;
    MvRefGrid const& grid_;
    MotionField const& field_;
    MvBanks const& banks_;
    RefFrame ref0_;
    RefFrame ref1_;
    bool is_compound_;
    int bw4_;
    int bh4_;
    bool is_sb_border_;
    MvClamp clamp_;

    MvStack& out_;
    std::array<int, max_ref_mv_stack_size> weight_{}; // WeightStack
    int prune_count_ = 0; // PruneCount
    std::array<MvPair, max_dr_stack_size> derived_{}; // DerivedStackMv
    std::array<MvSource, max_dr_stack_size> derived_source_{};
    int derived_count_ = 0; // DerivedMvCount
    int derived_prune_count_ = 0; // DerivedPruneCount
    std::array<RefFrame, max_dr_stack_size> single_ref_{
        RefFrame::None,
        RefFrame::None,
        RefFrame::None,
        RefFrame::None,
    }; // SingleRefFrame
    std::array<Mv, max_dr_stack_size> single_mv_{}; // SingleMv
    int single_count_ = 0; // SingleMvCount
    int single_prune_count_ = 0; // SinglePruneCount
    std::array<std::array<int64_t, 2>, 3> corner_pts_{}; // CornerPts
    std::array<Mv, 3> corner_mvs_{}; // CornerMvs
    int corners_found_ = 0; // CornersFound
};

bool StackBuilder::is_inside(int const row, int const col) const {
    return col >= block_.tile.col_start && col < block_.tile.col_end && row >= block_.tile.row_start
           && row < block_.tile.row_end;
}

MvRefBlock const* StackBuilder::decoded(int const row, int const col) const {
    return grid_.block_at(row, col);
}

MvPair const& StackBuilder::sub_mvs(int const row, int const col) const {
    return grid_.unit(row, col).sub_mv;
}

int StackBuilder::max_ref_mv_count() const {
    return block_.use_intrabc ? frame_.max_bvp_drl_bits_minus_1 + 2
                              : frame_.max_drl_bits_minus_1 + 2;
}

// The get_mv function of spec 7.12.2.14.
Mv StackBuilder::get_mv(SpatialPoint const& point, int const ref_list, int const cand_list) const {
    MvRefBlock const& cand = *point.block;
    RefFrame const cand_ref = cand.ref_frame[at_index(cand_list)];
    bool const large = std::min(block_width(cand.size), block_height(cand.size)) >= 8;
    if (ref_list >= 0
        && (cand.mode == PredictionMode::GlobalMv || cand.mode == PredictionMode::GlobalGlobalMv)
        && is_frame_ref(cand_ref) && frame_.gm_type[ref_index(cand_ref)] > WarpModelType::Identity
        && large) {
        return out_.global_mvs[at_index(ref_list)];
    }
    return (*point.sub_mv)[at_index(cand_list)];
}

// The get_tip_cand function of spec 7.13.3.
MvPair StackBuilder::get_tip_cand(SpatialPoint const& point) const {
    MvRefBlock const& cand = *point.block;
    int const shift = cand.tip_16x16 ? 2 : 1;
    int const cand_row = cand.mi_row + (((point.row - cand.mi_row) >> shift) << shift);
    int const cand_col = cand.mi_col + (((point.col - cand.mi_col) >> shift) << shift);
    int const ref_x8 = std::clamp(cand_col >> 1, 0, (frame_.mi_cols >> 1) - 1);
    int const ref_y8 = std::clamp(cand_row >> 1, 0, (frame_.mi_rows >> 1) - 1);
    MvPair mvs{};
    MotionFieldSample const& sample = field_.at(ref_y8, ref_x8);
    if (sample.valid) {
        TipOffsets const offsets = tip_offsets(frame_);
        mvs[0] = get_mv_projection(sample.mv, offsets.past, offsets.ref);
        mvs[1] = get_mv_projection(sample.mv, offsets.future, offsets.ref);
    }
    // Mvs[ candRow ][ candCol ] lies in the same block.
    Mv const base = cand.mv[0];
    for (Mv& mv : mvs) {
        mv = {
            .row = clip_mv(int64_t{mv.row} + base.row),
            .col = clip_mv(int64_t{mv.col} + base.col),
        };
    }
    return mvs;
}

TrajSample const& StackBuilder::traj(RefFrame const ref) const {
    return field_.traj_at(ref, block_.mi_row >> 1, block_.mi_col >> 1);
}

// The get_motion_field_mv function of spec 7.12.2.8.
Mv StackBuilder::motion_field_mv(RefFrame const dst, int const y8, int const x8) const {
    TrajSample const& trajectory = field_.traj_at(dst, y8, x8);
    if (trajectory.valid) {
        return trajectory.mv;
    }
    MotionFieldSample const& sample = field_.at(y8, x8);
    int const ref_to_dst = relative_dist(frame_.order_hint, frame_.order_hints[ref_index(dst)]);
    return get_mv_projection(sample.mv, ref_to_dst, sample.offset);
}

// AV2 spec 7.12.2.3, generate points from corners process.
void StackBuilder::generate_points_from_corners(int const iter) {
    corners_found_ = 0;
    warp_corner(-1, -1, iter);
    warp_corner(-1, bw4_ - 1, iter);
    warp_corner(bh4_ - 1, -1, 0);
    if (corners_found_ != 3) {
        return;
    }
    std::array<std::array<int64_t, 2>, 3> ref_pts{};
    bool all_mvs_same = true;
    bool negative = false;
    for (size_t n = 0; n < 3; ++n) {
        std::array<int64_t, 2> const mv{corner_mvs_[n].row, corner_mvs_[n].col};
        for (size_t c = 0; c < 2; ++c) {
            ref_pts[n][c] = (corner_pts_[n][c] * warpedmodel_one)
                            + (mv[c] * (int64_t{1} << gm_trans_only_prec_diff));
            negative = negative || ref_pts[n][c] < 0;
        }
        all_mvs_same = all_mvs_same && corner_mvs_[n] == corner_mvs_[0];
    }
    if (all_mvs_same || negative) {
        return;
    }
    int const width_log2 = block_width_mi_log2(block_.size) + 2;
    int const height_log2 = block_height_mi_log2(block_.size) + 2;
    int64_t const y0 = corner_pts_[0][0];
    int64_t const x0 = corner_pts_[0][1];
    std::array<int64_t, 6> wm{};
    wm[2] = (ref_pts[1][1] - ref_pts[0][1]) >> width_log2;
    wm[4] = (ref_pts[1][0] - ref_pts[0][0]) >> width_log2;
    wm[3] = (ref_pts[2][1] - ref_pts[0][1]) >> height_log2;
    wm[5] = (ref_pts[2][0] - ref_pts[0][0]) >> height_log2;
    int64_t const wmmat0 = ref_pts[0][1] - (wm[2] * x0) - (wm[3] * y0);
    int64_t const wmmat1 = ref_pts[0][0] - (wm[4] * x0) - (wm[5] * y0);
    WarpModel model{};
    model.params[0] = 0;
    model.params[1] = 0;
    for (size_t i = 2; i < 6; ++i) {
        model.params[i] = static_cast<int32_t>(wm[i]);
    }
    model = reduce_warp_model(model);
    int64_t const high = warpedmodel_trans_clamp - (int64_t{1} << warp_param_reduce_bits);
    model.params[0] =
        static_cast<int32_t>(std::clamp<int64_t>(wmmat0, -warpedmodel_trans_clamp, high));
    model.params[1] =
        static_cast<int32_t>(std::clamp<int64_t>(wmmat1, -warpedmodel_trans_clamp, high));
    insert_warp_candidate(model, WarpSource::Corner);
}

// AV2 spec 7.12.2.4, warp corner process.
void StackBuilder::warp_corner(int const delta_row, int delta_col, int const adjust_col) {
    int const mv_row = block_.mi_row + delta_row;
    int const mv_col = block_.mi_col + delta_col;
    delta_col += adjust_col;
    int const mv_col2 = delta_row < 0 && is_sb_border_
                            ? (block_.mi_col - (block_.mi_col & 1)) + (delta_col - (delta_col & 1))
                            : block_.mi_col + delta_col;
    if (is_sb_border_ && delta_col == 0 && bw4_ <= 2) {
        return;
    }
    if (!is_inside(mv_row, mv_col2)) {
        return;
    }
    MvRefBlock const* cand = decoded(mv_row, mv_col2);
    if (cand == nullptr || !cand->is_inter) {
        return;
    }
    for (int ref = 0; ref < 2; ++ref) {
        if (cand->ref_frame[at_index(ref)] != ref0_) {
            continue;
        }
        auto const n = at_index(corners_found_);
        corner_pts_[n] = {int64_t{mv_row + 1} * mi_size, int64_t{mv_col + 1} * mi_size};
        if (cand->is_warp) {
            if (ref > 0) {
                return;
            }
            corner_mvs_[n] = warp_mv_at(cand->warp, mv_row + 1, mv_col + 1, clamp_);
        } else {
            corner_mvs_[n] = sub_mvs(mv_row, mv_col2)[at_index(ref)];
        }
        ++corners_found_;
        return;
    }
}

// AV2 spec 7.12.2.5 and 7.12.2.6. Keep repeated positions in scan order:
// a second visit can increase a candidate's weight.
void StackBuilder::gather(MvSpatialScan& scan) const {
    auto const scan_point = [&](int delta_row, int delta_col) {
        int const row = block_.mi_row + delta_row;
        int col = block_.mi_col + delta_col;
        if (delta_row < 0 && is_sb_border_) {
            col = (col >> 1) << 1;
            delta_col = col - block_.mi_col;
        }
        if (!is_inside(row, col)) {
            return;
        }
        MvRefBlock const* const cand = decoded(row, col);
        if (cand == nullptr || !cand->is_inter) {
            return;
        }
        int const weight = (delta_row == -1 && delta_col == -1) || delta_col < -1 ? 0 : 1;
        scan.points.push_back({
            .block = cand,
            .sub_mv = &sub_mvs(row, col),
            .row = row,
            .col = col,
            .weight = weight,
        });
    };
    int const sb_border = is_sb_border_ ? 1 : 0;
    scan_point(bh4_ - 1, -1);
    scan_point(-1, std::max(0, bw4_ - 1 - sb_border));
    if (bh4_ >= 2) {
        scan_point(0, -1);
    }
    if (bw4_ >= (is_sb_border_ ? 4 : 2)) {
        scan_point(-1, 0);
    }
    if (bh4_ <= 16) {
        scan_point(bh4_, -1);
    }
    if (bw4_ <= 16) {
        scan_point(-1, is_sb_border_ ? std::max(2, bw4_) : bw4_);
    }
    scan.before_temporal = scan.points.size();
    scan_point(-1, -1 - sb_border);
    scan.before_column = scan.points.size();
    auto const scan_col = [&](int delta_row) {
        int const delta_col = -3 + (bw4_ == 1 ? block_.mi_col & 1 : 0);
        int const row = block_.mi_row + delta_row;
        int const col = block_.mi_col + delta_col;
        if (!is_inside(row, col)) {
            return;
        }
        MvRefBlock const* cand = decoded(row, col);
        MvRefBlock const* other = decoded(row, block_.mi_col - 1);
        if (cand != nullptr && other != nullptr && cand->mi_col == other->mi_col) {
            return;
        }
        scan_point(delta_row, delta_col);
    };
    scan_col(bh4_ - 1);
    if (bh4_ > 1) {
        scan_col(0);
    }
}

void StackBuilder::scan_points(std::span<SpatialPoint const> const points) {
    for (SpatialPoint const& point : points) {
        add_warp_mv(*point.block);
        if (out_.count < max_ref_mv_stack_size) {
            add_ref_mv(point);
        }
    }
}

// AV2 spec 7.12.2.7, temporal scan process.
void StackBuilder::temporal_scan() {
    int const step_w4 = bw4_ >= 16 ? 4 : 2;
    int const step_h4 = bh4_ >= 16 ? 4 : 2;
    int const start_mv_found = out_.count;
    int const row_end = std::min(bh4_, 16);
    int const col_end = std::min(bw4_, 16);
    int const delta_row = row_end - step_h4;
    int const delta_col = col_end - step_w4;
    if (delta_row >= 0 && delta_col >= 0) {
        temporal_sample(delta_row, delta_col);
    }
    if ((row_end >= 3 * step_h4 || col_end >= 3 * step_w4) && start_mv_found == out_.count) {
        temporal_sample(row_end >> 1, col_end >> 1);
    }
}

// AV2 spec 7.12.2.8, temporal sample process.
void StackBuilder::temporal_sample(int const delta_row, int const delta_col) {
    if (out_.count >= max_ref_mv_stack_size) {
        return;
    }
    int const mv_row = block_.mi_row + delta_row;
    int const mv_col = block_.mi_col + delta_col;
    if (!is_inside(mv_row, mv_col)) {
        return;
    }
    int const x8 = mv_col >> 1;
    int const y8 = mv_row >> 1;
    // The spec stops where MotionFieldValid is 0. AVM also uses a position whose trajectories
    // reach every reference of the block, which 7.9.2 fills between sampled positions; a stream
    // made the spec's way decodes differently there.
    bool const trajectory = field_.traj_at(ref0_, y8, x8).valid
                            && (!is_compound_ || field_.traj_at(ref1_, y8, x8).valid);
    if (!field_.at(y8, x8).valid && !trajectory) {
        return;
    }
    if (!is_compound_) {
        Mv const cand = motion_field_mv(ref0_, y8, x8);
        int idx = out_.count;
        if (prune_count_ < max_pr_num) {
            for (idx = 0; idx < out_.count; ++idx) {
                ++prune_count_;
                if (cand == out_.candidates[at_index(idx)].mv[0]) {
                    break;
                }
            }
        }
        int const dist = relative_dist(frame_.order_hint, frame_.order_hints[ref_index(ref0_)]);
        int const weight = abs_int(dist) <= 2 ? 2 : 1;
        if (idx < out_.count) {
            weight_[at_index(idx)] += weight;
        } else {
            top().mv[0] = cand;
            top().source = field_.traj_at(ref0_, y8, x8).valid ? MvSource::TemporalTrajectory
                                                               : MvSource::Temporal;
            weight_[at_index(out_.count)] = weight;
            ++out_.count;
        }
        return;
    }
    MvPair const cand{motion_field_mv(ref0_, y8, x8), motion_field_mv(ref1_, y8, x8)};
    int idx = out_.count;
    if (prune_count_ < max_pr_num) {
        for (idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            if (cand == out_.candidates[at_index(idx)].mv) {
                break;
            }
        }
    }
    if (idx < out_.count) {
        weight_[at_index(idx)] += 1;
    } else {
        top().mv = cand;
        top().cwp_idx = cwp_equal;
        bool const either_trajectory =
            field_.traj_at(ref0_, y8, x8).valid || field_.traj_at(ref1_, y8, x8).valid;
        top().source = either_trajectory ? MvSource::TemporalTrajectory : MvSource::Temporal;
        weight_[at_index(out_.count)] = 1;
        ++out_.count;
    }
}

// AV2 spec 7.12.2.9, add warp motion vector process.
void StackBuilder::add_warp_mv(MvRefBlock const& cand) {
    if (block_.derive_wrl && cand.is_warp && cand.ref_frame[0] == ref0_) {
        insert_warp_candidate(cand.warp, WarpSource::Neighbour);
    }
}

// AV2 spec 7.12.2.10, add reference motion vector process.
void StackBuilder::add_ref_mv(SpatialPoint const& point) {
    MvRefBlock const& cand = *point.block;
    if (is_compound_) {
        if (cand.ref_frame[0] == RefFrame::Tip && ref0_ == frame_.closest_past
            && ref1_ == frame_.closest_future) {
            derive_from_tip(point);
        } else if (cand.ref_frame[0] == ref0_ && cand.ref_frame[1] == ref1_) {
            compound_search_stack(point);
        } else {
            compound_add_derived(point);
        }
        return;
    }
    int const last_list = block_.use_intrabc ? 0 : 1;
    for (int cand_list = 0; cand_list <= last_list; ++cand_list) {
        RefFrame const cand_ref = cand.ref_frame[at_index(cand_list)];
        bool const derivable = cand.ref_frame[0] == RefFrame::Tip || is_inter_ref_frame(cand_ref);
        if (cand_ref == ref0_) {
            search_stack(point, cand_list);
        } else if (
            cand.ref_frame[0] == RefFrame::Tip
            && ref0_ == (cand_list != 0 ? frame_.closest_future : frame_.closest_past)
        ) {
            derive_single_from_tip(point, cand_list);
        } else if (
            cand_list == 0 && ref0_ == RefFrame::Tip && frame_.closest_past == cand.ref_frame[0]
            && frame_.closest_future == cand.ref_frame[1]
        ) {
            tip_add_derived(point);
        } else if (!block_.use_intrabc && derivable && ref0_ != RefFrame::Tip) {
            single_add_derived(point, cand_list);
        }
    }
}

// AV2 spec 7.12.2.11, insert warp candidate process.
void StackBuilder::insert_warp_candidate(WarpModel const& params, WarpSource const source) {
    if (out_.warp_count >= max_warp_ref_candidates) {
        return;
    }
    out_.warp_params[at_index(out_.warp_count)] = params;
    out_.warp_sources[at_index(out_.warp_count)] = source;
    ++out_.warp_count;
}

// AV2 spec 7.12.2.12, search stack process.
void StackBuilder::search_stack(SpatialPoint const& point, int const cand_list) {
    Mv const cand = get_mv(point, 0, cand_list);
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            if (cand == out_.candidates[at_index(idx)].mv[0]) {
                weight_[at_index(idx)] += point.weight;
                return;
            }
        }
    }
    if (out_.count < max_ref_mv_stack_size) {
        top().mv[0] = cand;
        top().row_offset = point.row - block_.mi_row;
        top().col_offset = point.col - block_.mi_col;
        top().source = MvSource::Spatial;
        weight_[at_index(out_.count)] = point.weight;
        ++out_.count;
    }
}

// AV2 spec 7.12.2.13, compound search stack process.
void StackBuilder::compound_search_stack(SpatialPoint const& point) {
    MvRefBlock const& cand = *point.block;
    MvPair cand_mvs = *point.sub_mv;
    bool const large = std::min(block_width(cand.size), block_height(cand.size)) >= 8;
    if (large && cand.mode == PredictionMode::GlobalGlobalMv) {
        for (size_t list = 0; list < 2; ++list) {
            RefFrame const ref = block_.ref_frame[list];
            if (is_frame_ref(ref) && frame_.gm_type[ref_index(ref)] > WarpModelType::Identity) {
                cand_mvs[list] = out_.global_mvs[list];
            }
        }
    }
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            if (cand_mvs == out_.candidates[at_index(idx)].mv) {
                weight_[at_index(idx)] += point.weight;
                return;
            }
        }
    }
    if (out_.count < max_ref_mv_stack_size) {
        top().mv = cand_mvs;
        top().cwp_idx = cand.cwp_idx;
        top().row_offset = point.row - block_.mi_row;
        top().col_offset = point.col - block_.mi_col;
        top().source = MvSource::Spatial;
        weight_[at_index(out_.count)] = point.weight;
        ++out_.count;
    }
}

// The comp_mv_in_stack function of spec 7.12.2.14, over DerivedStackMv.
bool StackBuilder::comp_mv_in_stack(Mv const list0, Mv const list1) {
    if (derived_prune_count_ < max_dr_pr_num) {
        for (int i = 0; i < derived_count_; ++i) {
            ++derived_prune_count_;
            if (derived_[at_index(i)][0] == list0 && derived_[at_index(i)][1] == list1) {
                return true;
            }
        }
    }
    return false;
}

void StackBuilder::push_derived(MvPair const& mvs, MvSource const source) {
    derived_[at_index(derived_count_)] = mvs;
    derived_source_[at_index(derived_count_)] = source;
    ++derived_count_;
}

// AV2 spec 7.12.2.14, compound add derived process.
void StackBuilder::compound_add_derived(SpatialPoint const& point) {
    MvRefBlock const& cand = *point.block;
    if (frame_.enable_mv_traj && frame_.use_ref_frame_mvs && ref0_ != ref1_) {
        for (int list = 0; list < 2; ++list) {
            RefFrame const cand_ref = cand.ref_frame[at_index(list)];
            if (!is_inter_ref_frame(cand_ref) || cand_ref == RefFrame::Tip) {
                continue;
            }
            Mv const cand_mv = get_mv(point, -1, list);
            TrajSample const& traj_cand = traj(cand_ref);
            TrajSample const& traj_ref0 = traj(ref0_);
            TrajSample const& traj_ref1 = traj(ref1_);
            if (!traj_cand.valid || !traj_ref0.valid || !traj_ref1.valid) {
                continue;
            }
            auto const project = [&](Mv const target) {
                return Mv{
                    .row = clip_mv(int64_t{cand_mv.row} + target.row - traj_cand.mv.row),
                    .col = clip_mv(int64_t{cand_mv.col} + target.col - traj_cand.mv.col),
                };
            };
            MvPair const cand_mvs{project(traj_ref0.mv), project(traj_ref1.mv)};
            if (derived_count_ < max_dr_stack_size && !comp_mv_in_stack(cand_mvs[0], cand_mvs[1])) {
                push_derived(cand_mvs, MvSource::DerivedTrajectory);
            }
        }
    }
    int cand_ref_idx0 = 0;
    if (cand.ref_frame[0] == ref0_ || cand.ref_frame[1] == ref0_) {
        cand_ref_idx0 = 0;
    } else if (cand.ref_frame[0] == ref1_ || cand.ref_frame[1] == ref1_) {
        cand_ref_idx0 = 1;
    } else {
        return;
    }
    int const cand_ref_idx1 = 1 - cand_ref_idx0;
    RefFrame const ref_a = block_.ref_frame[at_index(cand_ref_idx0)];
    RefFrame const ref_b = block_.ref_frame[at_index(cand_ref_idx1)];
    int const cand_list = cand.ref_frame[0] == ref_a ? 0 : 1;
    Mv const cand_mv = get_mv(point, cand_ref_idx0, cand_list);
    for (int i = 0; i < single_count_ && derived_count_ < max_dr_stack_size; ++i) {
        if (single_ref_[at_index(i)] == ref_b) {
            Mv const l0 = cand_ref_idx0 == 0 ? cand_mv : single_mv_[at_index(i)];
            Mv const l1 = cand_ref_idx0 == 1 ? cand_mv : single_mv_[at_index(i)];
            if (!comp_mv_in_stack(l0, l1)) {
                push_derived({l0, l1}, MvSource::DerivedPair);
            }
            break;
        }
    }
    if (single_prune_count_ < max_dr_pr_num) {
        for (int i = 0; i < single_count_; ++i) {
            ++single_prune_count_;
            if (single_ref_[at_index(i)] == ref_a && single_mv_[at_index(i)] == cand_mv) {
                return;
            }
        }
    }
    if (single_count_ < max_dr_stack_size) {
        single_ref_[at_index(single_count_)] = ref_a;
        single_mv_[at_index(single_count_)] = cand_mv;
        ++single_count_;
    }
}

// AV2 spec 7.12.2.15, derive ref mv candidate from tip mode process.
void StackBuilder::derive_from_tip(SpatialPoint const& point) {
    MvPair const cand = get_tip_cand(point);
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            if (cand == out_.candidates[at_index(idx)].mv) {
                weight_[at_index(idx)] += point.weight;
                return;
            }
        }
    }
    if (out_.count < max_ref_mv_stack_size) {
        top().mv = cand;
        top().cwp_idx = cwp_equal;
        top().source = MvSource::TipNeighbour;
        weight_[at_index(out_.count)] = point.weight;
        ++out_.count;
    }
}

// AV2 spec 7.12.2.16, single add derived process.
void StackBuilder::single_add_derived(SpatialPoint const& point, int const cand_list) {
    MvRefBlock const& cand = *point.block;
    Mv cand_mv;
    RefFrame cand_ref = RefFrame::None;
    if (cand.ref_frame[0] == RefFrame::Tip) {
        cand_mv = get_tip_cand(point)[at_index(cand_list)];
        cand_ref = cand_list != 0 ? frame_.closest_future : frame_.closest_past;
    } else {
        cand_mv = get_mv(point, -1, cand_list);
        cand_ref = cand.ref_frame[at_index(cand_list)];
    }
    int const cur_dist = frame_.frame_distance[ref_index(ref0_)];
    int const cand_dist = frame_.frame_distance[ref_index(cand_ref)];
    bool have_proj = false;
    Mv proj{};
    MvSource source = MvSource::DerivedProjected;
    if (frame_.use_ref_frame_mvs && frame_.enable_mv_traj) {
        TrajSample const& traj_cur = traj(ref0_);
        TrajSample const& traj_cand = traj(cand_ref);
        if (traj_cur.valid && traj_cand.valid) {
            have_proj = true;
            source = MvSource::DerivedTrajectory;
            proj = {
                .row = clip_mv(int64_t{cand_mv.row} + traj_cur.mv.row - traj_cand.mv.row),
                .col = clip_mv(int64_t{cand_mv.col} + traj_cur.mv.col - traj_cand.mv.col),
            };
        }
    }
    if (!have_proj && ((cur_dist > 0 && cand_dist > 0) || (cur_dist < 0 && cand_dist < 0))) {
        proj = get_mv_projection(cand_mv, abs_int(cur_dist), abs_int(cand_dist));
        have_proj = true;
    }
    if (!have_proj) {
        return;
    }
    if (derived_prune_count_ < max_dr_pr_num) {
        for (int i = 0; i < derived_count_; ++i) {
            ++derived_prune_count_;
            if (derived_[at_index(i)][0] == proj) {
                return;
            }
        }
    }
    if (derived_count_ < max_dr_stack_size) {
        push_derived({proj, Mv{}}, source);
    }
}

// AV2 spec 7.12.2.17, derive single ref mv candidate from TIP mode process.
void StackBuilder::derive_single_from_tip(SpatialPoint const& point, int const cand_list) {
    Mv const cand = get_tip_cand(point)[at_index(cand_list)];
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            if (cand == out_.candidates[at_index(idx)].mv[0]) {
                weight_[at_index(idx)] += point.weight;
                return;
            }
        }
    }
    if (out_.count < max_ref_mv_stack_size) {
        top().mv[0] = cand;
        top().source = MvSource::TipNeighbour;
        weight_[at_index(out_.count)] = point.weight;
        ++out_.count;
    }
}

// AV2 spec 7.12.2.18, TIP add derived process.
void StackBuilder::tip_add_derived(SpatialPoint const& point) {
    MvPair const& mvs = *point.sub_mv;
    Mv const linear{.row = mvs[0].row - mvs[1].row, .col = mvs[0].col - mvs[1].col};
    TipOffsets const offsets = tip_offsets(frame_);
    Mv const proj = get_mv_projection(linear, offsets.past, offsets.ref);
    Mv const derived{
        .row = clip_mv(int64_t{mvs[0].row} - proj.row),
        .col = clip_mv(int64_t{mvs[0].col} - proj.col),
    };
    if (derived_prune_count_ < max_dr_pr_num) {
        for (int i = 0; i < derived_count_; ++i) {
            ++derived_prune_count_;
            if (derived_[at_index(i)][0] == derived) {
                return;
            }
        }
    }
    if (derived_count_ < max_dr_stack_size) {
        push_derived({derived, Mv{}}, MvSource::DerivedTip);
    }
}

// AV2 spec 7.12.2.19, sorting process from 0. List 1 of a single reference stack is all zero,
// so swapping whole entries is the spec's swap_stack.
void StackBuilder::sort(int const end) {
    if (end <= 0) {
        return;
    }
    int max_weight = weight_[0];
    int max_idx = 0;
    for (int idx = 1; idx < end; ++idx) {
        if (max_weight < weight_[at_index(idx)]) {
            max_weight = weight_[at_index(idx)];
            max_idx = idx;
        }
    }
    if (max_idx != 0) {
        std::swap(weight_[0], weight_[at_index(max_idx)]);
        std::swap(out_.candidates[0], out_.candidates[at_index(max_idx)]);
    }
}

// The insert_mvp_candidate function of spec 7.12.2.20.
void StackBuilder::insert_mvp_candidate(int const y_cand, int const x_cand) {
    auto const& y = out_.candidates[at_index(y_cand)].mv;
    auto const& x = out_.candidates[at_index(x_cand)].mv;
    MvPair const cand{Mv{.row = y[0].row, .col = x[0].col}, Mv{.row = y[1].row, .col = x[1].col}};
    if (out_.count >= max_ref_mv_stack_size) {
        return;
    }
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            auto const& stacked = out_.candidates[at_index(idx)].mv;
            bool const match = cand[0] == stacked[0];
            if (match && (!is_compound_ || cand[1] == stacked[1])) {
                return;
            }
        }
    }
    top().mv = cand;
    top().source = MvSource::Mixed;
    ++out_.count;
}

// AV2 spec 7.12.2.20, extra search process.
void StackBuilder::extra_search() {
    int const lists = is_compound_ ? 2 : 1;
    for (int idx = 0; idx < out_.count; ++idx) {
        for (int list = 0; list < lists; ++list) {
            Mv& mv = out_.candidates[at_index(idx)].mv[at_index(list)];
            mv = clamp_(mv);
        }
    }
    if (out_.count < max_ref_mv_stack_size && !block_.use_intrabc) {
        bool found = false;
        if (prune_count_ < max_pr_num) {
            for (int idx = 0; idx < out_.count; ++idx) {
                ++prune_count_;
                auto const& stacked = out_.candidates[at_index(idx)].mv;
                if (out_.global_mvs[0] == stacked[0]
                    && (!is_compound_ || out_.global_mvs[1] == stacked[1])) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            for (int list = 0; list < lists; ++list) {
                top().mv[at_index(list)] = out_.global_mvs[at_index(list)];
            }
            top().cwp_idx = cwp_equal;
            top().source = MvSource::Global;
            ++out_.count;
        }
    }
    // The spec adds the mixed candidates for intra block copy too; AVM does not, and a stream
    // made the spec's way decodes differently there.
    if (!block_.use_intrabc && block_width(block_.size) > 32 && block_height(block_.size) > 32) {
        int const num = out_.count;
        if (num > 1) {
            insert_mvp_candidate(0, 1);
            insert_mvp_candidate(1, 0);
        }
        if (num > 2) {
            insert_mvp_candidate(0, 2);
            insert_mvp_candidate(2, 0);
            insert_mvp_candidate(1, 2);
            insert_mvp_candidate(2, 1);
        }
    }
    if (block_.derive_wrl) {
        size_t const ref = ref_index(ref0_);
        int const count = banks_.warp_size[ref];
        int const start = banks_.warp_start[ref];
        for (int i = count - 1; i >= 0; --i) {
            insert_warp_candidate(
                banks_.warp[ref][at_index((start + i) % warp_param_bank_size)],
                WarpSource::Bank
            );
        }
        insert_warp_candidate(frame_.gm_params[ref], WarpSource::Global);
        insert_warp_candidate(default_warp_model, WarpSource::Default);
        insert_warp_candidate(default_warp_model, WarpSource::Default);
    }
    if (block_.use_intrabc) {
        auto const add_to_ref_bv = [&](int const dx, int const dy) {
            if (out_.count < frame_.max_bvp_drl_bits_minus_1 + 2) {
                top().mv[0] = {.row = dy * 8, .col = dx * 8};
                top().source = MvSource::BlockVector;
                ++out_.count;
            }
        };
        add_to_ref_bv(0, -block_height(frame_.sb_size));
        add_to_ref_bv(-block_width(frame_.sb_size) - intrabc_delay_pixels, 0);
        add_to_ref_bv(0, -block_height(block_.size));
        add_to_ref_bv(-block_width(block_.size), 0);
    }
}

// The get_rmb_list_index function of spec 7.12.2.21.
size_t rmb_list_index(RefFrame const ref0, RefFrame const ref1) {
    int const r0 = static_cast<int>(ref0);
    int const r1 = static_cast<int>(ref1);
    if (!is_inter_ref_frame(ref1) && r0 <= 5) {
        return at_index(r0);
    }
    if (r0 == 0 && r1 == 0) {
        return 6;
    }
    if (r0 == 0 && r1 == 1) {
        return 7;
    }
    return 8;
}

int16_t rmb_key(RefFrame const ref0, RefFrame const ref1) {
    int const r0 = static_cast<int>(ref0);
    int const r1 = static_cast<int>(ref1);
    return static_cast<int16_t>(
        is_inter_ref_frame(ref1) ? r0 + ((r1 + 1) * bank_refs_per_frame) : r0
    );
}

// AV2 spec 7.12.2.21, fill mvp from ref mv bank process.
void StackBuilder::fill_from_bank() {
    size_t const ref = rmb_list_index(ref0_, ref1_);
    int16_t const key = rmb_key(ref0_, ref1_);
    int const max_count = max_ref_mv_count();
    int const count = banks_.ref_mv_size[ref];
    int const start = banks_.ref_mv_start[ref];
    for (int i = count - 1; i >= 0 && out_.count < max_count; --i) {
        RefMvBankEntry const& entry = banks_.ref_mv[ref][at_index((start + i) % ref_mv_bank_size)];
        if (entry.key == key) {
            check_rmb_cand(entry.mv, entry.cwp_idx);
        }
    }
}

// The check_rmb_cand function of spec 7.12.2.21.
void StackBuilder::check_rmb_cand(MvPair const& cand, uint8_t const cwp_idx) {
    if (prune_count_ < max_pr_num) {
        for (int idx = 0; idx < out_.count; ++idx) {
            ++prune_count_;
            auto const& stacked = out_.candidates[at_index(idx)].mv;
            if (cand[0] == stacked[0] && (!is_compound_ || cand[1] == stacked[1])) {
                return;
            }
        }
    }
    int const lists = is_compound_ ? 2 : 1;
    int const bw = block_width(block_.size);
    int const bh = block_height(block_.size);
    for (int i = 0; i < lists; ++i) {
        // The spec's division truncates toward zero.
        int const ref_y = (block_.mi_row * mi_size) + (cand[at_index(i)].row / 8);
        int const ref_x = (block_.mi_col * mi_size) + (cand[at_index(i)].col / 8);
        if (ref_x <= -bw || ref_y <= -bh || ref_x >= frame_.mi_cols * mi_size
            || ref_y >= frame_.mi_rows * mi_size) {
            return;
        }
    }
    for (int i = 0; i < lists; ++i) {
        top().mv[at_index(i)] = cand[at_index(i)];
    }
    top().cwp_idx = cwp_idx;
    top().source = MvSource::Bank;
    ++out_.count;
}

// AV2 spec 7.12.2.22, fill mvp from derived smvp process.
void StackBuilder::fill_from_derived() {
    int const max_count = max_ref_mv_count();
    if (out_.count >= max_count) {
        return;
    }
    int const lists = is_compound_ ? 2 : 1;
    for (int d = 0; d < derived_count_; ++d) {
        auto const& derived = derived_[at_index(d)];
        bool found = false;
        if (prune_count_ < max_pr_num) {
            for (int idx = 0; idx < out_.count; ++idx) {
                ++prune_count_;
                auto const& stacked = out_.candidates[at_index(idx)].mv;
                if (derived[0] == stacked[0] && (lists == 1 || derived[1] == stacked[1])) {
                    found = true;
                    break;
                }
            }
        }
        if (!found && out_.count < max_count) {
            for (int i = 0; i < lists; ++i) {
                top().mv[at_index(i)] = derived[at_index(i)];
            }
            top().cwp_idx = cwp_equal;
            top().source = derived_source_[at_index(d)];
            ++out_.count;
        }
    }
}

// AV2 spec 7.12.2, find MV stack process, from "The following ordered steps apply".
void StackBuilder::run() {
    bool const use_temporal = frame_.use_ref_frame_mvs && !block_.use_intrabc
                              && ref0_ != RefFrame::Tip && (block_.skip_mode || ref0_ != ref1_);
    bool const use_temporal_first =
        frame_.drl_reorder != DrlReorder::Always && frame_.use_ref_frame_mvs
        && ref1_ == RefFrame::None && is_frame_ref(ref0_)
        && (frame_.orig_closest_future == RefFrame::None
            || frame_.orig_closest_past == RefFrame::None)
        && abs_int(relative_dist(frame_.order_hint, frame_.order_hints[ref_index(ref0_)])) <= 2;

    for (int list = 0; list < (is_compound_ ? 2 : 1); ++list) {
        // AV2 spec 7.12.2.1, setup global MV process.
        RefFrame const ref = block_.ref_frame[at_index(list)];
        if (is_frame_ref(ref) && frame_.gm_type[ref_index(ref)] != WarpModelType::Identity) {
            out_.global_mvs[at_index(list)] = global_warp_mv(
                frame_.gm_params[ref_index(ref)],
                frame_.frame_mv_precision,
                block_,
                clamp_
            );
        }
    }
    if (block_.derive_wrl) {
        generate_points_from_corners(0);
        if (out_.warp_count == 0 && bw4_ <= 16) {
            generate_points_from_corners(1);
        }
    }
    if (use_temporal && use_temporal_first) {
        temporal_scan();
    }
    std::optional<MvSpatialScan> local;
    auto& scan = grid_.scan != nullptr ? *grid_.scan : local;
    if (!scan) {
        gather(scan.emplace());
    }
    std::span<SpatialPoint const> const points = scan->points;
    scan_points(points.first(scan->before_temporal));
    if (use_temporal && !use_temporal_first) {
        temporal_scan();
    }
    scan_points(points.subspan(scan->before_temporal, scan->before_column - scan->before_temporal));
    int const num_nearest = out_.count;
    scan_points(points.subspan(scan->before_column));
    bool const use_sort = frame_.drl_reorder == DrlReorder::Always
                          || (frame_.drl_reorder == DrlReorder::Constrained && !use_temporal_first
                              && num_nearest >= 4);
    if (use_sort) {
        sort(num_nearest);
    }
    if (is_compound_) {
        fill_from_derived();
    }
    if (frame_.enable_refmvbank) {
        fill_from_bank();
    }
    if (!is_compound_) {
        fill_from_derived();
    }
    // extra_search clamps the stack before mixing. Global vectors are
    // already clamped, and mixing only copies clamped components (7.12.2.23).
    extra_search();
}

// AV2 spec 7.12.3.2, add sample process.
void add_sample(
    WarpSamples& out,
    MvRefGrid const& grid,
    MvPredBlock const& block,
    int const ref_list,
    int const delta_row,
    int const delta_col
) {
    if (out.count >= least_squares_samples_max) {
        return;
    }
    MvRefBlock const* cand = grid.block_at(block.mi_row + delta_row, block.mi_col + delta_col);
    if (cand == nullptr) {
        return;
    }
    for (size_t list = 0; list < 2; ++list) {
        if (cand->ref_frame[list] != block.ref_frame[at_index(ref_list)]) {
            continue;
        }
        int32_t const mid_y = (cand->mi_row * 4) + (block_height_mi(cand->size) * 2) - 1;
        int32_t const mid_x = (cand->mi_col * 4) + (block_width_mi(cand->size) * 2) - 1;
        out.samples[at_index(out.count)] = WarpSample{
            .src_row = mid_y * 8,
            .src_col = mid_x * 8,
            .dst_row = (mid_y * 8) + cand->mv[list].row,
            .dst_col = (mid_x * 8) + cand->mv[list].col,
        };
        ++out.count;
        if (out.count >= least_squares_samples_max) {
            return;
        }
    }
}

} // namespace

Mv get_mv_projection(Mv const mv, int const numerator, int const denominator) {
    int const den = std::min(max_frame_distance, denominator);
    int const num = std::clamp(numerator, -max_frame_distance, max_frame_distance);
    auto const scale = [&](int32_t const v) {
        return clip_mv(round2_signed(int64_t{v} * num * div_mult[at_index(den)], 14));
    };
    return {.row = scale(mv.row), .col = scale(mv.col)};
}

MotionField make_motion_field(int const mi_rows, int const mi_cols) {
    MotionField field;
    reset_motion_field(field, mi_rows, mi_cols);
    return field;
}

void reset_motion_field(MotionField& field, int const mi_rows, int const mi_cols) {
    field.width8 = mi_cols >> 1;
    field.height8 = mi_rows >> 1;
    auto const size = static_cast<size_t>(field.width8) * static_cast<size_t>(field.height8);
    field.samples.assign(size, MotionFieldSample{});
    for (auto& traj : field.traj) {
        traj.assign(size, TrajSample{});
    }
}

void clear_mv_banks(MvBanks& banks) {
    banks.ref_mv_size.fill(0);
    banks.ref_mv_start.fill(0);
    banks.warp_size.fill(0);
    banks.warp_start.fill(0);
}

void reset_refmv_bank(
    MvBanks& banks,
    MvRefGrid const& grid,
    MvPredFrame const& frame,
    int const mi_row,
    int const mi_col,
    bool const top_row
) {
    banks.warp_hits = 0;
    banks.ref_mv_hits = 0;
    banks.ref_mv_remain_hits = 0;
    banks.ref_mv_unit_hits = 0;
    if (frame.frame_is_intra || top_row) {
        return;
    }
    int const sb_size4 = block_width_mi(frame.sb_size);
    int row_hits = 0;
    int const cand_row = mi_row - 1;
    int cand_col = mi_col;
    while (cand_col < frame.mi_cols && cand_col < mi_col + sb_size4 && row_hits < 4) {
        int const cand_col2 = (cand_col >> 1) << 1;
        MvRefBlock const& cand = neighbour(grid, cand_row, cand_col2);
        if (cand.is_inter) {
            ++row_hits;
            update_ref_mv_bank(banks, cand.ref_frame, cand.mv, cand.cwp_idx, false, BankBlock{});
            if (cand.is_warp) {
                update_warp_param_bank(banks, cand.ref_frame, {cand.warp, cand.warp}, true);
            }
        }
        cand_col += block_width_mi(cand.size);
    }
}

void update_ref_mv_count(
    MvBanks& banks,
    BlockSize const sb_size,
    int const mi_row,
    int const mi_col,
    BlockSize const size
) {
    int const sb_size4 = block_width_mi(sb_size);
    int const unit_size4 = sb_size4 >> 3;
    int const unit_count = std::max(block_width_mi(size) / unit_size4, 1)
                           * std::max(block_height_mi(size) / unit_size4, 1);
    if (mi_row % sb_size4 == 0 && mi_col % sb_size4 == 0) {
        banks.ref_mv_remain_hits = std::max(unit_count, 4);
        banks.ref_mv_unit_hits = 0;
    } else if (mi_row % unit_size4 == 0 && mi_col % unit_size4 == 0) {
        banks.ref_mv_remain_hits += unit_count;
        banks.ref_mv_unit_hits = 0;
    }
}

void update_ref_mv_bank(
    MvBanks& banks,
    std::array<RefFrame, 2> const ref_frame,
    std::array<Mv, 2> const mvs,
    uint8_t const cwp_idx,
    bool const from_within_sb,
    BankBlock const& block
) {
    if (from_within_sb) {
        update_ref_mv_count(banks, block.sb_size, block.mi_row, block.mi_col, block.size);
        if (banks.ref_mv_remain_hits == 0 || banks.ref_mv_unit_hits >= 16) {
            return;
        }
        --banks.ref_mv_remain_hits;
        ++banks.ref_mv_unit_hits;
    }
    ++banks.ref_mv_hits;
    bool const is_compound = is_inter_ref_frame(ref_frame[1]);
    size_t const ref = rmb_list_index(ref_frame[0], ref_frame[1]);
    RefMvBankEntry const entry{
        .cwp_idx = cwp_idx,
        .key = rmb_key(ref_frame[0], ref_frame[1]),
        .mv = {mvs[0], is_compound ? mvs[1] : Mv{}},
    };
    auto& bank = banks.ref_mv[ref];
    int const count = banks.ref_mv_size[ref];
    int const start = banks.ref_mv_start[ref];
    auto const slot = [&](int const i) {
        return at_index((start + i) % ref_mv_bank_size);
    };
    for (int found = 0; found < count; ++found) {
        // rmb_params_equal compares all but the cwp index.
        if (bank[slot(found)].key == entry.key && bank[slot(found)].mv == entry.mv) {
            RefMvBankEntry const kept = bank[slot(found)];
            for (int i = found; i < count - 1; ++i) {
                bank[slot(i)] = bank[slot(i + 1)];
            }
            bank[slot(count - 1)] = kept;
            return;
        }
    }
    bank[slot(count)] = entry;
    if (count < ref_mv_bank_size) {
        banks.ref_mv_size[ref] = static_cast<uint8_t>(count + 1);
    } else {
        banks.ref_mv_start[ref] = static_cast<uint8_t>((start + 1) % ref_mv_bank_size);
    }
}

void record_block_in_banks(MvBanks& banks, BlockSize const sb_size, MvRefBlock const& block) {
    if (banks.ref_mv_hits >= max_rmb_sb_hits) {
        return;
    }
    if (block.is_inter) {
        update_ref_mv_bank(
            banks,
            block.ref_frame,
            block.mv,
            block.cwp_idx,
            true,
            {.sb_size = sb_size, .mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
        );
    } else {
        update_ref_mv_count(banks, sb_size, block.mi_row, block.mi_col, block.size);
    }
}

void update_warp_param_bank(
    MvBanks& banks,
    std::array<RefFrame, 2> const ref_frame,
    std::array<WarpModel, 2> const& params,
    bool const cand_from_sb_above
) {
    bool const is_compound = is_inter_ref_frame(ref_frame[1]) && !cand_from_sb_above;
    for (size_t list = 0; list < (is_compound ? 2U : 1U); ++list) {
        if (banks.warp_hits >= max_warp_sb_hits) {
            return;
        }
        ++banks.warp_hits;
        size_t const ref = ref_index(ref_frame[list]);
        auto& bank = banks.warp[ref];
        int const count = banks.warp_size[ref];
        int const start = banks.warp_start[ref];
        auto const slot = [&](int const i) {
            return at_index((start + i) % warp_param_bank_size);
        };
        // params_equal compares the non-translational parameters.
        auto const equal = [&](WarpModel const& a) {
            return std::equal(
                a.params.begin() + 2,
                a.params.end(),
                params[list].params.begin() + 2
            );
        };
        int found = -1;
        for (int i = 0; i < count; ++i) {
            if (equal(bank[slot(i)])) {
                found = i;
                break;
            }
        }
        if (found >= 0) {
            WarpModel const kept = bank[slot(found)];
            for (int i = found; i < count - 1; ++i) {
                bank[slot(i)] = bank[slot(i + 1)];
            }
            bank[slot(count - 1)] = kept;
        } else {
            bank[slot(count)] = params[list];
            if (count < warp_param_bank_size) {
                banks.warp_size[ref] = static_cast<uint8_t>(count + 1);
            } else {
                banks.warp_start[ref] = static_cast<uint8_t>((start + 1) % warp_param_bank_size);
            }
        }
    }
}

Mv warp_predictor_mv(WarpModel const& model, MvPredBlock const& block, MvPredFrame const& frame) {
    return global_warp_mv(
        model,
        MvPrecision::EighthPel,
        block,
        {
            .mi_row = block.mi_row,
            .mi_col = block.mi_col,
            .bh4 = block_height_mi(block.size),
            .bw4 = block_width_mi(block.size),
            .mi_rows = frame.mi_rows,
            .mi_cols = frame.mi_cols,
        }
    );
}

MvStack find_mv_stack(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    MotionField const& field,
    MvBanks const& banks
) {
    MvStack out(block.derive_wrl);
    StackBuilder(block, frame, grid, field, banks, out).run();
    return out;
}

WarpSamples find_warp_samples(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    int const ref_list
) {
    WarpSamples out;
    int const mi_row = block.mi_row;
    int const mi_col = block.mi_col;
    int const w4 = block_width_mi(block.size);
    int const h4 = block_height_mi(block.size);
    auto const is_inside = [&](int const row, int const col) {
        return col >= block.tile.col_start && col < block.tile.col_end
               && row >= block.tile.row_start && row < block.tile.row_end;
    };
    bool const is_sb_border = (mi_row & (block_height_mi(frame.sb_size) - 1)) == 0;
    auto const above_sample_stored = [&](int const delta_col) {
        int const col = mi_col + delta_col;
        if (!is_inside(mi_row - 1, col)) {
            return false;
        }
        if (!is_sb_border || col % 2 == 0) {
            return true;
        }
        if (block_width_mi(neighbour(grid, mi_row - 1, col).size) == 1) {
            return false;
        }
        return col + 1 < frame.mi_cols;
    };
    bool do_top_left = true;
    bool do_top_right = true;
    if (is_inside(mi_row - 1, mi_col)) {
        int const col_offset = neighbour(grid, mi_row - 1, mi_col).mi_col - mi_col;
        if (col_offset < 0) {
            do_top_left = false;
        }
        int i = col_offset;
        int const end = std::min(w4, frame.mi_cols - mi_col);
        while (i < end) {
            int const src_w = block_width_mi(neighbour(grid, mi_row - 1, mi_col + i).size);
            if (above_sample_stored(i)) {
                add_sample(out, grid, block, ref_list, -1, i);
            }
            i += src_w;
        }
        do_top_right = i == w4 && i < frame.mi_cols - mi_col;
    }
    if (is_inside(mi_row, mi_col - 1)) {
        int const row_offset = neighbour(grid, mi_row, mi_col - 1).mi_row - mi_row;
        if (row_offset < 0) {
            do_top_left = false;
        }
        int const end = std::min(h4, frame.mi_rows - mi_row);
        for (int i = row_offset; i < end;) {
            int const src_h = block_height_mi(neighbour(grid, mi_row + i, mi_col - 1).size);
            add_sample(out, grid, block, ref_list, i, -1);
            i += src_h;
        }
    }
    if (do_top_left && above_sample_stored(-1)) {
        add_sample(out, grid, block, ref_list, -1, -1);
    }
    if (do_top_right && w4 <= 16 && above_sample_stored(w4)) {
        add_sample(out, grid, block, ref_list, -1, w4);
    }
    return out;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
