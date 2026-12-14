// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/av2_loopfilter.c
#include "Filter/deblock_frame.hpp"

#include "Common/bit_math.hpp"
#include "Common/qindex.hpp"
#include "Common/syntax_limits.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

namespace {

inline constexpr int df_delta_scale = 8; // DF_DELTA_SCALE
inline constexpr int sub_pu_threshold_divisor = 8; // 1 << SUB_PU_THR_SHIFT

// Side_Thresholds (MAX_SIDE_TABLE entries). The spec takes it from side_thresholds.h, which is
// not part of our copy of the specification; this is AVM's `side_thresholds`.
// clang-format off
inline constexpr std::array<int, 296> side_thresholds{
  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,
  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,
  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,
  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,  -16,
  -16,  -16,  -16,  -16,  -16,  -14,  -13,  -11,  -10,  -9,   -7,   -6,   -4,
  -3,   -2,   0,    0,    2,    3,    5,    6,    7,    9,    10,   12,   13,
  15,   16,   17,   19,   20,   22,   23,   24,   26,   27,   29,   30,   32,
  33,   34,   36,   37,   39,   40,   42,   43,   44,   46,   47,   49,   50,
  51,   53,   54,   56,   57,   59,   60,   61,   63,   64,   66,   67,   69,
  70,   71,   73,   74,   76,   77,   78,   80,   81,   83,   84,   86,   87,
  88,   90,   91,   93,   94,   96,   101,  111,  120,  130,  140,  150,  160,
  170,  180,  190,  200,  210,  220,  230,  240,  249,  259,  269,  279,  289,
  299,  309,  319,  329,  339,  349,  359,  368,  378,  388,  398,  408,  418,
  428,  438,  448,  458,  468,  478,  488,  497,  507,  517,  527,  537,  547,
  557,  567,  577,  587,  597,  607,  616,  626,  636,  646,  656,  666,  676,
  686,  696,  706,  716,  726,  736,  745,  755,  765,  775,  785,  795,  805,
  815,  825,  835,  845,  855,  864,  874,  884,  894,  904,  914,  924,  934,
  944,  954,  964,  974,  984,  993,  1003, 1013, 1023, 1033, 1043, 1053, 1063,
  1073, 1083, 1093, 1103, 1112, 1122, 1132, 1142, 1152, 1162, 1172, 1182, 1192,
  1202, 1212, 1222, 1232, 1241, 1251, 1261, 1271, 1281, 1291, 1301, 1311, 1321,
  1331, 1341, 1351, 1360, 1370, 1380, 1390, 1400, 1410, 1420, 1430, 1440, 1450,
  1460, 1470, 1480, 1489, 1499, 1509, 1519, 1529, 1539, 1549, 1559, 1569, 1579,
  1589, 1599, 1608, 1618, 1628, 1638, 1648, 1658, 1668, 1678,
};
// clang-format on

// q_clamped of spec 7.17.6.
int q_clamped(int const qindex, int const delta, BitDepth const depth) {
    if (qindex == 0 && delta <= 0) {
        return 0;
    }
    return std::clamp(qindex + delta, 1, max_qindex(depth));
}

int pass_dim(TxSize const size, int const pass) {
    return pass == 0 ? tx_width(size) : tx_height(size);
}

// filt_max_size of spec 7.17.2: the transform size to use at a subblock edge, and whether the
// edge stays a subblock edge.
struct SubPuSize {
    TxSize size;
    bool sub_pu_edge;
};

SubPuSize filt_max_size(int const pass, bool const tx_edge, TxSize const tx, TxSize const sub_pu) {
    int const tx_dim = pass_dim(tx, pass);
    int const sub_pu_dim = pass_dim(sub_pu, pass);
    if (tx_dim < sub_pu_dim) {
        return {.size = tx, .sub_pu_edge = false};
    }
    if (!tx_edge && tx_dim == 8) {
        return {.size = TxSize::Tx4x4, .sub_pu_edge = true};
    }
    if (!tx_edge && tx_dim == 16 && sub_pu_dim == 16) {
        return {.size = TxSize::Tx8x8, .sub_pu_edge = true};
    }
    return {.size = sub_pu, .sub_pu_edge = true};
}

// Filter maximum width process, spec 7.17.3.
struct MaxWidths {
    int pos;
    int neg;
};

MaxWidths max_widths(int const plane, int const filter_size, bool const sb_edge) {
    int pos = 0;
    if (filter_size <= 4) {
        pos = 1;
    } else if (filter_size == 8) {
        pos = 3;
    } else if (filter_size == 16) {
        pos = plane != 0 ? 4 : 6;
    } else {
        pos = plane != 0 ? 4 : 8;
    }
    int const neg = sb_edge ? std::min(pos, plane != 0 ? 2 : 6) : pos;
    return {.pos = pos, .neg = neg};
}

// qThr and side of an edge from the two sides' values (spec 7.17.2): the rounded average when
// both are nonzero, otherwise the nonzero one.
int combined(int const curr, int const prev) {
    if (curr != 0 && prev != 0) {
        return (curr + prev + 1) / 2;
    }
    return std::max(curr, prev);
}

size_t index(int const row, int const stride, int const col) {
    return (static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col);
}

bool contains(std::span<uint16_t const> const starts, int const value) {
    return std::ranges::find(starts, static_cast<uint16_t>(value)) != starts.end();
}

// Whether the filter choice, which reads Clip3( 3, 8, width + 1 ) samples on each side of the
// edge (spec 7.17.7.2), stays inside the plane. The edges are on the 4-sample grid inside the
// plane, so there are four samples on each side, which the AVX2 kernel reads.
[[maybe_unused]] bool reads_inside(
    PlaneView const& view,
    int const pass,
    int const x_p,
    int const y_p,
    DeblockEdgeParams const& edge
) {
    int const before = pass == 0 ? x_p : y_p;
    int const after = pass == 0 ? view.width - x_p : view.height - y_p;
    return before >= std::clamp(edge.filt_width_neg / 2, 4, 8)
           && after >= std::clamp(edge.filt_width_pos / 2, 4, 8);
}

// Spec 7.17.2 for one plane and direction.
class EdgeRules {
  public:
    EdgeRules(
        DeblockFrameParams const& params,
        DeblockLayout const& layout,
        int const plane,
        int const pass
    )
        : params_(params)
        , layout_(layout)
        , plane_(plane)
        , pass_(pass)
        , tree_(plane > 0 ? 1 : 0)
        , sub_x_(plane > 0 ? params.ss_x : 0)
        , sub_y_(plane > 0 ? params.ss_y : 0)
        , tx_(layout.tx[static_cast<size_t>(plane)])
        , tx_stride_(deblock_subsampled(params.mi_cols, sub_x_)) {}

    // Edge deblocking filter process, spec 7.17.2, up to the filter choice.
    [[nodiscard]] DeblockEdgeDecision decide(int const row, int const col) const {
        Layout const layout = decide_layout(row, col);
        DeblockEdgeDecision d;
        d.outcome = layout.outcome;
        d.tx_edge = layout.tx_edge;
        d.sub_pu_edge = layout.sub_pu_edge;
        d.block_edge = layout.block_edge;
        if (layout.outcome != DeblockOutcome::Filtered) {
            return d;
        }
        int const delta = df_delta_scale * params_.delta_q[static_cast<size_t>(delta_index())];
        EdgeThresholds const thresholds = edge_thresholds(
            deblock_thresholds(layout.record.level_curr + delta, params_.depth),
            deblock_thresholds(layout.record.level_prev + delta, params_.depth),
            layout.record.sub_pu_only
        );
        if (!thresholds.on) {
            d.outcome = DeblockOutcome::ZeroStrength;
            return d;
        }
        if (layout.skipped) {
            d.outcome = DeblockOutcome::Skipped;
            return d;
        }
        d.filter_size = layout.filter_size;
        d.clipped = layout.clipped;
        if (layout.record.lossless_neg && layout.record.lossless_pos) {
            d.outcome = DeblockOutcome::Lossless;
            return d;
        }
        d.edge = edge_params(layout.record, thresholds, params_.depth);
        return d;
    }

    // Spec 7.17.1 for the luma 4x4 rows [row_begin, row_end).
    void filter(PlaneView const& view, int const row_begin, int const row_end) const {
        EdgeDirection const dir = pass_ == 0 ? EdgeDirection::Vertical : EdgeDirection::Horizontal;
        DeblockLevelThresholds const table = deblock_level_thresholds(
            params_.delta_q[static_cast<size_t>(delta_index())],
            params_.depth
        );
        for_each_edge(row_begin, row_end, [&](DeblockEdgeRecord const& record) {
            filter_record(record, {.view = view}, dir, table, params_.depth, params_.kernels);
        });
    }

    // The segments of luma 4x4 rows [row_begin, row_end) whose filtering only the thresholds
    // still decide, in the order `filter` takes them. Returns how many it wrote to `out`.
    [[nodiscard]] size_t collect(
        int const row_begin,
        int const row_end,
        std::span<DeblockEdgeRecord> const out
    ) const {
        size_t count = 0;
        for_each_edge(row_begin, row_end, [&](DeblockEdgeRecord const& record) {
            NY_ASSERT(count < out.size());
            out[count++] = record;
        });
        return count;
    }

    // One segment: the kernel's input from the thresholds of the two sides (spec 7.17.2), or
    // nothing when both sides have a zero threshold.
    static void filter_record(
        DeblockEdgeRecord const& record,
        DeblockRows const& rows,
        EdgeDirection const dir,
        DeblockLevelThresholds const& table,
        BitDepth const depth,
        DeblockKernels const& kernels
    ) {
        EdgeThresholds const thresholds =
            edge_thresholds(table[record.level_curr], table[record.level_prev], record.sub_pu_only);
        if (!thresholds.on) {
            return;
        }
        bool const vertical = dir == EdgeDirection::Vertical;
        DeblockEdgeParams const edge = edge_params(record, thresholds, depth);
        PlaneView const& view = rows.view;
        int const y = record.y - rows.top;
        NY_ASSERT(reads_inside(view, vertical ? 0 : 1, record.x, y, edge));
        // Spec 7.17.7 on the four samples along the edge.
        Sample* const first = view.data + (static_cast<ptrdiff_t>(y) * view.stride) + record.x;
        PlaneView const segment{first, view.stride, vertical ? 1 : 4, vertical ? 4 : 1};
        kernels.edge(dir, segment, edge);
    }

  private:
    // What spec 7.17.2 decides for an edge before it reads the thresholds.
    struct Layout {
        // Filtered: the thresholds decide. Otherwise why the edge is left alone, except the
        // two reasons the spec tests after the thresholds, which are `skipped` and the
        // record's lossless flags.
        DeblockOutcome outcome = DeblockOutcome::Filtered;
        bool tx_edge = false;
        bool sub_pu_edge = false;
        bool block_edge = false;
        bool skipped = false;
        bool clipped = false;
        int filter_size = 0;
        DeblockEdgeRecord record;
    };

    // qThr and side of an edge, and whether either side filters.
    struct EdgeThresholds {
        int q = 0;
        int side = 0;
        bool on = false;
    };

    [[nodiscard]] static EdgeThresholds edge_thresholds(
        DeblockThresholds const& curr,
        DeblockThresholds const& prev,
        bool const sub_pu_only
    ) {
        bool const curr_on = curr.q != 0 && curr.side != 0;
        bool const prev_on = prev.q != 0 && prev.side != 0;
        int q_thr = combined(curr.q, prev.q);
        int side = combined(curr.side, prev.side);
        if (sub_pu_only) {
            q_thr /= sub_pu_threshold_divisor;
            side /= sub_pu_threshold_divisor;
        }
        return {.q = q_thr, .side = side, .on = curr_on || prev_on};
    }

    [[nodiscard]] static DeblockEdgeParams edge_params(
        DeblockEdgeRecord const& record,
        EdgeThresholds const& thresholds,
        BitDepth const depth
    ) {
        return {
            .filt_width_neg = record.filt_width_neg,
            .filt_width_pos = record.filt_width_pos,
            .q_thresh = thresholds.q,
            .side_thresh = thresholds.side,
            .depth = depth,
            .is_lossless_neg = record.lossless_neg,
            .is_lossless_pos = record.lossless_pos,
        };
    }

    // The index of the plane and direction in apply_deblocking_filter and DfDeltaQ.
    [[nodiscard]] int delta_index() const {
        return plane_ == 0 ? pass_ : plane_ + 1;
    }

    // Calls `visit` with the record of every edge of luma 4x4 rows [row_begin, row_end) that
    // the thresholds may still filter, in the order of spec 7.17.1.
    template<typename Visit>
    void for_each_edge(int const row_begin, int const row_end, Visit const& visit) const {
        int const row_step = deblock_upsampled(1, sub_y_);
        int const col_step = deblock_upsampled(1, sub_x_);
        for (int row = row_begin; row < row_end; row += row_step) {
            for (int col = 0; col < params_.mi_cols; col += col_step) {
                if (!may_be_edge(row, col)) {
                    continue;
                }
                Layout const layout = decide_layout(row, col);
                if (layout.outcome != DeblockOutcome::Filtered || layout.skipped
                    || (layout.record.lossless_neg && layout.record.lossless_pos)) {
                    continue;
                }
                visit(layout.record);
            }
        }
    }

    // False where `decide_layout` cannot answer Filtered: at the picture edge, and where the
    // units on the two sides share their transform block and their prediction subblock. Most
    // positions are inside a transform block, and this is all they cost.
    [[nodiscard]] bool may_be_edge(int const row, int const col) const {
        int const prev_row = pass_ == 0 ? row : row - deblock_upsampled(1, sub_y_);
        int const prev_col = pass_ == 0 ? col - deblock_upsampled(1, sub_x_) : col;
        if (prev_row < 0 || prev_col < 0) {
            return false;
        }
        DeblockTx const& curr_tx = tx(row, col);
        DeblockTx const& prev_tx = tx(prev_row, prev_col);
        if (curr_tx.mi_col != prev_tx.mi_col || curr_tx.mi_row != prev_tx.mi_row) {
            return true;
        }
        if (!params_.sub_pu_edges) {
            return false;
        }
        auto const tree = static_cast<size_t>(tree_);
        DeblockBlock const& curr = unit(row, col).trees[tree];
        DeblockBlock const& prev = unit(prev_row, prev_col).trees[tree];
        return curr.sub_pu_col != prev.sub_pu_col || curr.sub_pu_row != prev.sub_pu_row;
    }

    [[nodiscard]] Layout decide_layout(int const row, int const col) const {
        Layout d;
        if (!superblock_active(row, col)) {
            d.outcome = DeblockOutcome::InactiveSuperblock;
            return d;
        }
        int const dx = pass_ == 0 ? 1 : 0;
        int const dy = pass_ == 0 ? 0 : 1;
        int const x = col * mi_size;
        int const y = row * mi_size;
        bool const tile_vert_edge = pass_ == 0 && contains(params_.tile_col_starts, col);
        bool const tile_horz_edge = pass_ == 1 && contains(params_.tile_row_starts, row);
        bool const horz64_edge = pass_ == 1 && y % 64 == 0;
        bool const sb_edge = horz64_edge || tile_vert_edge;
        if (params_.tiles_independent && (tile_vert_edge || tile_horz_edge)) {
            d.outcome = DeblockOutcome::TileEdge;
            return d;
        }
        if ((pass_ == 0 && x == 0) || (pass_ == 1 && y == 0)) {
            d.outcome = DeblockOutcome::PictureEdge;
            return d;
        }
        int const x_p = deblock_subsampled(x, sub_x_);
        int const y_p = deblock_subsampled(y, sub_y_);
        int const prev_row = row - deblock_upsampled(dy, sub_y_);
        int const prev_col = col - deblock_upsampled(dx, sub_x_);
        auto const tree = static_cast<size_t>(tree_);
        DeblockBlock const& curr = unit(row, col).trees[tree];
        DeblockBlock const& prev = unit(prev_row, prev_col).trees[tree];
        DeblockTx const& curr_tx = tx(row, col);
        DeblockTx const& prev_tx = tx(prev_row, prev_col);
        TxSize tx_size = curr_tx.size;
        TxSize prev_tx_size = prev_tx.size;
        int const base_x = deblock_subsampled(curr.mi_col * mi_size, sub_x_);
        int const base_y = deblock_subsampled(curr.mi_row * mi_size, sub_y_);
        d.block_edge = pass_ == 0 ? x_p == base_x : y_p == base_y;
        d.tx_edge = curr_tx.mi_col != prev_tx.mi_col || curr_tx.mi_row != prev_tx.mi_row;
        bool sub_pu_edge =
            params_.sub_pu_edges
            && (curr.sub_pu_col != prev.sub_pu_col || curr.sub_pu_row != prev.sub_pu_row);
        if (sub_pu_edge) {
            SubPuSize const curr_size = filt_max_size(pass_, d.tx_edge, tx_size, curr.sub_pu_size);
            tx_size = curr_size.size;
            sub_pu_edge = curr_size.sub_pu_edge && !d.block_edge;
            prev_tx_size = filt_max_size(pass_, d.tx_edge, prev_tx_size, prev.sub_pu_size).size;
        }
        d.sub_pu_edge = sub_pu_edge;
        if (!d.tx_edge && !sub_pu_edge) {
            d.outcome = DeblockOutcome::NotAnEdge;
            return d;
        }
        d.skipped = !d.block_edge && skipped(row, col, curr) && !sub_pu_edge;
        // Filter size process, spec 7.17.4, clipped at the edge of the picture.
        int filter_size = std::min(pass_dim(prev_tx_size, pass_), pass_dim(tx_size, pass_));
        int const clip = plane_ == 0 ? 16 : 8;
        int const plane_width = deblock_subsampled(params_.mi_cols * mi_size, sub_x_);
        int const plane_height = deblock_subsampled(params_.mi_rows * mi_size, sub_y_);
        if ((x_p + (dx * clip) > plane_width || y_p + (dy * clip) > plane_height)
            && filter_size > clip) {
            filter_size = clip;
            d.clipped = true;
        }
        d.filter_size = filter_size;
        // The kernel takes AVM's filter lengths, 2 * (width + 1).
        MaxWidths const widths = max_widths(plane_, filter_size, sb_edge);
        d.record = {
            .x = static_cast<uint16_t>(x_p),
            .y = static_cast<uint16_t>(y_p),
            .level_curr = static_cast<uint16_t>(level(curr)),
            .level_prev = static_cast<uint16_t>(level(prev)),
            .filt_width_neg = static_cast<uint8_t>(2 * (widths.neg + 1)),
            .filt_width_pos = static_cast<uint8_t>(2 * (widths.pos + 1)),
            .sub_pu_only = sub_pu_edge && !d.tx_edge,
            .lossless_neg = prev.lossless,
            .lossless_pos = curr.lossless,
        };
        return d;
    }

    [[nodiscard]] DeblockUnit const& unit(int const row, int const col) const {
        return layout_.units[index(row, params_.mi_cols, col)];
    }

    [[nodiscard]] DeblockTx const& tx(int const row, int const col) const {
        int const r = deblock_subsampled(row, sub_y_);
        int const c = deblock_subsampled(col, sub_x_);
        return tx_[index(r, tx_stride_, c)];
    }

    // The skip of spec 7.17.2. The chroma information is held in the bottom right mode info
    // unit of the chroma block. A block may reach past the picture; the unit is then taken
    // inside it, as AVM does (the spec does not say).
    [[nodiscard]] bool skipped(int const row, int const col, DeblockBlock const& curr) const {
        if (plane_ == 0) {
            return unit(row, col).skip;
        }
        int const r = std::min(curr.mi_row + block_height_mi(curr.size) - 1, params_.mi_rows - 1);
        int const c = std::min(curr.mi_col + block_width_mi(curr.size) - 1, params_.mi_cols - 1);
        DeblockUnit const& bottom_right = unit(r, c);
        return bottom_right.skip && !bottom_right.intra_region && !params_.intra_sdp;
    }

    // qc of the adaptive filter strength selection process, spec 7.17.6: lvlSeg before
    // DF_DELTA_SCALE * DfDeltaQ is added.
    [[nodiscard]] int level(DeblockBlock const& block) const {
        int const delta =
            plane_ == 0 ? 0 : params_.chroma_ac_delta[static_cast<size_t>(plane_ - 1)];
        return q_clamped(block.qindex, delta, params_.depth);
    }

    [[nodiscard]] bool superblock_active(int const row, int const col) const {
        if (params_.active_superblocks.empty()) {
            return true;
        }
        int const sb_mi = block_width_mi(params_.sb_size);
        int const sb_cols = (params_.mi_cols + sb_mi - 1) / sb_mi;
        return params_.active_superblocks[index(row / sb_mi, sb_cols, col / sb_mi)];
    }

    DeblockFrameParams const& params_;
    DeblockLayout const& layout_;
    int plane_;
    int pass_;
    int tree_;
    int sub_x_;
    int sub_y_;
    std::span<DeblockTx const> tx_;
    int tx_stride_;
};

} // namespace

DeblockThresholds deblock_thresholds(int const lvl, BitDepth const depth) {
    int const bits = bit_count(depth);
    // Round2( get_q( lvl, 0 ), QUANT_TABLE_BITS ) >> 6, of a positive value. get_q clamps a
    // non-zero index to [1, MaxQ].
    int const qindex = lvl == 0 ? 0 : std::clamp(lvl, 1, max_qindex(depth));
    int const q = round_shift(ac_quant(qindex, 0, 0, depth), quant_table_bits) / 64;
    int const index =
        std::clamp(lvl - (24 * (bits - 8)), 0, static_cast<int>(side_thresholds.size()) - 1);
    // Max( Side_Thresholds[ index ] + ( 1 << ( 12 - BitDepth ) ), 0 ) >> ( 13 - BitDepth ).
    int const side = std::max(side_thresholds[static_cast<size_t>(index)] + pow2(12 - bits), 0)
                     / pow2(13 - bits);
    return {.q = q, .side = side};
}

DeblockLevelThresholds deblock_level_thresholds(int const delta_q, BitDepth const depth) {
    DeblockLevelThresholds table{};
    for (int level = 0; level <= max_qindex(depth); ++level) {
        table[static_cast<size_t>(level)] =
            deblock_thresholds(level + (df_delta_scale * delta_q), depth);
    }
    return table;
}

size_t deblock_collect_edges(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    DeblockEdgeRange const& range,
    std::span<DeblockEdgeRecord> const out
) {
    int const pass = range.edges == EdgeDirection::Vertical ? 0 : 1;
    return EdgeRules(params, layout, range.plane, pass)
        .collect(range.mi_row_begin, range.mi_row_end, out);
}

void deblock_filter_edges(
    std::span<DeblockEdgeRecord const> const records,
    DeblockRows const& rows,
    EdgeDirection const edges,
    DeblockLevelThresholds const& thresholds,
    BitDepth const depth,
    DeblockKernels const& kernels
) {
    for (DeblockEdgeRecord const& record : records) {
        EdgeRules::filter_record(record, rows, edges, thresholds, depth, kernels);
    }
}

DeblockEdgeDecision deblock_edge_decision(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    int const plane,
    EdgeDirection const edges,
    int const row,
    int const col
) {
    int const pass = edges == EdgeDirection::Vertical ? 0 : 1;
    return EdgeRules(params, layout, plane, pass).decide(row, col);
}

void deblock_superblock_rows(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> const planes,
    EdgeDirection const edges,
    int const first_sb_row,
    int const end_sb_row
) {
    int const pass = edges == EdgeDirection::Vertical ? 0 : 1;
    int const sb_mi = block_height_mi(params.sb_size);
    int const row_begin = first_sb_row * sb_mi;
    int const row_end = std::min(end_sb_row * sb_mi, params.mi_rows);
    for (int plane = 0; plane < params.plane_count; ++plane) {
        if (!params.apply[static_cast<size_t>(plane == 0 ? pass : plane + 1)]) {
            continue;
        }
        EdgeRules(params, layout, plane, pass)
            .filter(planes[static_cast<size_t>(plane)], row_begin, row_end);
    }
}

void deblock_frame(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> const planes
) {
    int const rows = deblock_superblock_rows_in(params);
    deblock_superblock_rows(params, layout, planes, EdgeDirection::Vertical, 0, rows);
    deblock_superblock_rows(params, layout, planes, EdgeDirection::Horizontal, 0, rows);
}

} // namespace nyav2
