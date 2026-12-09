// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/av2_loopfilter.c
#include "Filter/deblock_frame.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

namespace {

inline constexpr int mi_size = 4;
inline constexpr int df_delta_scale = 8; // DF_DELTA_SCALE
inline constexpr int sub_pu_threshold_divisor = 8; // 1 << SUB_PU_THR_SHIFT
inline constexpr int quant_table_bits = 3; // QUANT_TABLE_BITS

// Ac_Qlookup (spec 7.14.2).
inline constexpr std::array<int, 25> ac_qlookup{
    64, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54, 55,
    57, 59, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78,
};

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

// MaxQ (spec Table 6.3; 12 bits is reserved there, AVM's MAXQ).
constexpr int max_q(BitDepth depth) {
    return 255 + (24 * (bit_count(depth) - 8));
}

constexpr int pow2(int n) {
    return static_cast<int>(1U << static_cast<unsigned>(n));
}

// Round2 of the spec for a non-negative value.
constexpr int round2(int value, int shift) {
    return (value + pow2(shift - 1)) / pow2(shift);
}

// qlookup and get_q( qindex, 0 ) of spec 7.14.2.
int get_q(int const qindex, BitDepth const depth) {
    if (qindex == 0) {
        return ac_qlookup[0];
    }
    int const q = std::clamp(qindex, 1, max_q(depth));
    if (q < 25) {
        return ac_qlookup[static_cast<size_t>(q)];
    }
    auto const index = static_cast<size_t>(((q - 1) % 24) + 1);
    return ac_qlookup[index] * pow2((q - 1) / 24);
}

// q_clamped of spec 7.17.6.
int q_clamped(int const qindex, int const delta, BitDepth const depth) {
    if (qindex == 0 && delta <= 0) {
        return 0;
    }
    return std::clamp(qindex + delta, 1, max_q(depth));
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

// The raster index of (row, col) in an array `stride` entries wide.
size_t index(int const row, int const stride, int const col) {
    return (static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col);
}

bool contains(std::span<uint16_t const> const starts, int const value) {
    return std::ranges::find(starts, static_cast<uint16_t>(value)) != starts.end();
}

// Whether the filter choice, which reads Clip3( 3, 8, width + 1 ) samples on each side of the
// edge (spec 7.17.7.2), stays inside the plane.
bool reads_inside(
    PlaneView const& view,
    int const pass,
    int const x_p,
    int const y_p,
    DeblockEdgeParams const& edge
) {
    int const before = pass == 0 ? x_p : y_p;
    int const after = pass == 0 ? view.width - x_p : view.height - y_p;
    return before >= std::clamp(edge.filt_width_neg / 2, 3, 8)
           && after >= std::clamp(edge.filt_width_pos / 2, 3, 8);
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
        DeblockEdgeDecision d;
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

        DeblockThresholds const curr_strength = strength(curr);
        DeblockThresholds const prev_strength = strength(prev);
        if (!d.tx_edge && !sub_pu_edge) {
            d.outcome = DeblockOutcome::NotAnEdge;
            return d;
        }
        bool const curr_on = curr_strength.q != 0 && curr_strength.side != 0;
        bool const prev_on = prev_strength.q != 0 && prev_strength.side != 0;
        if (!curr_on && !prev_on) {
            d.outcome = DeblockOutcome::ZeroStrength;
            return d;
        }
        if (!d.block_edge && skipped(row, col, curr) && !sub_pu_edge) {
            d.outcome = DeblockOutcome::Skipped;
            return d;
        }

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

        int q_thr = combined(curr_strength.q, prev_strength.q);
        int side = combined(curr_strength.side, prev_strength.side);
        if (sub_pu_edge && !d.tx_edge) {
            q_thr /= sub_pu_threshold_divisor;
            side /= sub_pu_threshold_divisor;
        }
        if (prev.lossless && curr.lossless) {
            d.outcome = DeblockOutcome::Lossless;
            return d;
        }

        // The kernel takes AVM's filter lengths, 2 * (width + 1).
        MaxWidths const widths = max_widths(plane_, filter_size, sb_edge);
        d.outcome = DeblockOutcome::Filtered;
        d.edge = {
            .filt_width_neg = 2 * (widths.neg + 1),
            .filt_width_pos = 2 * (widths.pos + 1),
            .q_thresh = q_thr,
            .side_thresh = side,
            .depth = params_.depth,
            .is_lossless_neg = prev.lossless,
            .is_lossless_pos = curr.lossless,
        };
        return d;
    }

    // Spec 7.17.1 for the luma 4x4 rows [row_begin, row_end).
    void filter(PlaneView const& view, int const row_begin, int const row_end) const {
        EdgeDirection const dir = pass_ == 0 ? EdgeDirection::Vertical : EdgeDirection::Horizontal;
        int const row_step = deblock_upsampled(1, sub_y_);
        int const col_step = deblock_upsampled(1, sub_x_);
        for (int row = row_begin; row < row_end; row += row_step) {
            for (int col = 0; col < params_.mi_cols; col += col_step) {
                DeblockEdgeDecision const d = decide(row, col);
                if (d.outcome != DeblockOutcome::Filtered) {
                    continue;
                }
                int const x_p = deblock_subsampled(col * mi_size, sub_x_);
                int const y_p = deblock_subsampled(row * mi_size, sub_y_);
                NY_ASSERT(reads_inside(view, pass_, x_p, y_p, d.edge));
                // Spec 7.17.7 on the four samples along the edge.
                Sample* const first = view.data + (static_cast<ptrdiff_t>(y_p) * view.stride) + x_p;
                PlaneView const segment{
                    first,
                    view.stride,
                    pass_ == 0 ? 1 : 4,
                    pass_ == 0 ? 4 : 1,
                };
                deblock_edge(dir, segment, d.edge);
            }
        }
    }

  private:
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

    // Adaptive filter strength process, spec 7.17.5 and 7.17.6.
    [[nodiscard]] DeblockThresholds strength(DeblockBlock const& block) const {
        int const i = plane_ == 0 ? pass_ : plane_ + 1;
        int const delta =
            plane_ == 0 ? 0 : params_.chroma_ac_delta[static_cast<size_t>(plane_ - 1)];
        int const lvl = q_clamped(block.qindex, delta, params_.depth)
                        + (df_delta_scale * params_.delta_q[static_cast<size_t>(i)]);
        return deblock_thresholds(lvl, params_.depth);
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
    // Round2( get_q( lvl, 0 ), QUANT_TABLE_BITS ) >> 6, of a positive value.
    int const q = round2(get_q(lvl, depth), quant_table_bits) / 64;
    int const index =
        std::clamp(lvl - (24 * (bits - 8)), 0, static_cast<int>(side_thresholds.size()) - 1);
    // Max( Side_Thresholds[ index ] + ( 1 << ( 12 - BitDepth ) ), 0 ) >> ( 13 - BitDepth ).
    int const side = std::max(side_thresholds[static_cast<size_t>(index)] + pow2(12 - bits), 0)
                     / pow2(13 - bits);
    return {.q = q, .side = side};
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
