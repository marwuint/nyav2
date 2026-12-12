// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/reconintra.c (has_top_right, has_bottom_left,
// av2_predict_intra_block, av2_build_intra_predictors_high,
// av2_build_intra_predictors_high_default, extend_modes), av2/common/reconintra.h
// (wide_angle_mapping), avm_dsp/intrapred.c (highbd_ibp_dc*_predictor, ibp_weights).

#include "Intra/intra_block.hpp"

#include "Common/divisor.hpp"
#include "Common/syntax_limits.hpp"
#include "Intra/intra_edge.hpp"
#include "Intra/intra_predictors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <span>

namespace nyav2 {

namespace {

// AV2 spec 5.20.7.29. AVM: WAIP_WH_RATIO_{2,4,8,16}_THRES.
struct WideAngleThreshold {
    int ratio;
    int angle;
};

constexpr std::array<WideAngleThreshold, 4> wide_angle_thresholds = {
    WideAngleThreshold{.ratio = 2, .angle = 61},
    WideAngleThreshold{.ratio = 4, .angle = 73},
    WideAngleThreshold{.ratio = 8, .angle = 82},
    WideAngleThreshold{.ratio = 16, .angle = 86},
};

// AV2 spec Mrl_Index_To_Delta. AVM: mrl_index_to_delta.
constexpr std::array<int, max_mrl_index + 1> mrl_index_to_delta = {0, 1, -1, 0};

// Units of a 4x4 block in samples, and of the 64x64 and 128x128 blocks in 4x4 units.
constexpr int mi_64 = 16;
constexpr int mi_128 = 32;

// v >> ss and v << ss for a subsampling ss of 0 or 1.
[[nodiscard]] constexpr int subsampled(int v, int ss) {
    return ss == 0 ? v : v / 2;
}

[[nodiscard]] constexpr int upsampled(int v, int ss) {
    return ss == 0 ? v : v * 2;
}

// The plane's block size in samples (AVM: macroblockd_plane width and height).
[[nodiscard]] int plane_block_width(IntraBlockContext const& c) {
    return std::max(subsampled(block_width(c.block_size), c.ss_x), mi_size);
}

[[nodiscard]] int plane_block_height(IntraBlockContext const& c) {
    return std::max(subsampled(block_height(c.block_size), c.ss_y), mi_size);
}

// AVM: xr and yd of av2_predict_intra_block. Samples between the transform block's right
// (bottom) side and the tile's right (bottom) edge; negative when the tile ends inside it.
[[nodiscard]] int samples_to_right_edge(IntraBlockContext const& c, TxSize tx, int col_off) {
    int const mi_gap = c.tile_mi_col_end - c.mi_col - block_width_mi(c.block_size);
    return (mi_gap * subsampled(mi_size, c.ss_x)) + plane_block_width(c) - (col_off * mi_size)
           - tx_width(tx);
}

[[nodiscard]] int samples_to_bottom_edge(IntraBlockContext const& c, TxSize tx, int row_off) {
    int const mi_gap = c.tile_mi_row_end - c.mi_row - block_height_mi(c.block_size);
    return (mi_gap * subsampled(mi_size, c.ss_y)) + plane_block_height(c) - (row_off * mi_size)
           - tx_height(tx);
}

[[nodiscard]] bool is_coded(IntraBlockContext const& c, int row, int col) {
    auto const index =
        (static_cast<size_t>(row) * static_cast<size_t>(c.coded_stride)) + static_cast<size_t>(col);
    return c.coded[index] == 1;
}

// has_top_right for a transform block in the top row of its coding block, whose corner
// lies to the right of the block: decoded when the superblock above has been, or as far
// as is_mi_coded says within this superblock.
[[nodiscard]] int above_right_outside_block(IntraBlockContext const& c, TxSize tx, int px_common) {
    int const sb_mi = block_width_mi(c.superblock_size);
    int const mask_row = (c.mi_row % sb_mi) - 1;
    int const mask_col = (c.mi_col % sb_mi) + block_width_mi(c.block_size);
    if (mask_row < 0) {
        return px_common;
    }
    if (mask_col >= sb_mi || !is_coded(c, mask_row, mask_col)) {
        return 0;
    }
    int coded_mi = 0;
    for (int i = 0; i < upsampled(tx_width_unit(tx), c.ss_x); ++i) {
        if (mask_col + i >= sb_mi || !is_coded(c, mask_row, mask_col + i)) {
            break;
        }
        ++coded_mi;
    }
    return std::min(subsampled(coded_mi * mi_size, c.ss_x), px_common);
}

// has_bottom_left for a transform block in the left column of its coding block, whose
// corner lies below the block.
[[nodiscard]] int below_left_outside_block(IntraBlockContext const& c, TxSize tx, int px_common) {
    int const sb_mi = block_height_mi(c.superblock_size);
    int const row_in_sb = c.mi_row % sb_mi;
    int const mask_row = row_in_sb + block_height_mi(c.block_size);
    int const mask_col = (c.mi_col % sb_mi) - 1;
    if (mask_col < 0) {
        int const plane_sb_height = subsampled(block_height(c.superblock_size), c.ss_y);
        int const plane_bottom_row =
            subsampled((row_in_sb * mi_size) + block_height(c.block_size), c.ss_y);
        return std::max(std::min(plane_sb_height - plane_bottom_row, px_common), 0);
    }
    if (mask_row >= sb_mi || !is_coded(c, mask_row, mask_col)) {
        return 0;
    }
    int coded_mi = 0;
    for (int i = 0; i < upsampled(tx_height_unit(tx), c.ss_y); ++i) {
        if (mask_row + i >= sb_mi || !is_coded(c, mask_row + i, mask_col)) {
            break;
        }
        ++coded_mi;
    }
    return std::min(subsampled(coded_mi * mi_size, c.ss_y), px_common);
}

// The edge samples a prediction reads. AVM: extend_modes and the directional overrides of
// av2_build_intra_predictors_high{,_default} and av2_predict_intra_block.
struct EdgeNeeds {
    bool above = false;
    bool left = false;
    bool above_left = false;
    bool above_right = false;
    bool below_left = false;
    bool dip = false;
};

[[nodiscard]] EdgeNeeds non_directional_needs(PredictionMode mode) {
    using enum PredictionMode;
    switch (mode) {
    case Smooth:
        return {
            .above = true,
            .left = true,
            .above_left = true,
            .above_right = true,
            .below_left = true,
        };
    case SmoothV:
        return {.above = true, .left = true, .below_left = true};
    case SmoothH:
        return {.above = true, .left = true, .above_right = true};
    default: // Dc and Paeth
        return {.above = true, .left = true, .above_left = true};
    }
}

[[nodiscard]] EdgeNeeds directional_needs(int angle, bool apply_ibp) {
    EdgeNeeds needs{};
    if (angle < 90) {
        needs = {.above = true, .above_left = true};
    } else if (angle == 90) {
        needs = {.above = true};
    } else if (angle < 180) {
        needs = {.above = true, .left = true, .above_left = true};
    } else if (angle == 180) {
        needs = {.left = true};
    } else {
        needs = {.left = true, .above_left = true};
    }
    if (apply_ibp) {
        needs.above = true;
        needs.left = true;
        needs.above_left = true;
    }
    needs.above_right = apply_ibp ? (angle < 90 || angle > 180) : angle < 90;
    needs.below_left = apply_ibp ? (angle < 90 || angle > 180) : angle > 180;
    return needs;
}

// AVM: NUM_INTRA_NEIGHBOUR_PIXELS and the offset of above_row / left_col in their buffers.
constexpr size_t edge_capacity = 192;
constexpr int edge_lead = 32;

struct EdgeBuffers {
    std::array<Sample, edge_capacity> above_data{};
    std::array<Sample, edge_capacity> left_data{};

    [[nodiscard]] IntraEdge above() {
        return {std::span<Sample>(above_data), edge_lead};
    }

    [[nodiscard]] IntraEdge left() {
        return {std::span<Sample>(left_data), edge_lead};
    }
};

// One reference line of a transform block: the row its above edge comes from and the
// column its left edge comes from.
struct ReferenceLine {
    ConstPlaneView recon;
    int x = 0;
    int y = 0;
    int above_row = 0;
    int left_col = 0;

    [[nodiscard]] Sample at(int col, int row) const NY_PRE(col >= 0 && col < recon.width) {
        return recon.row(row)[static_cast<size_t>(col)];
    }

    [[nodiscard]] Sample above(int i) const {
        return at(x + i, above_row);
    }

    [[nodiscard]] Sample left(int i) const {
        return at(left_col, y + i);
    }
};

// What the edges of a block are built from: its size and reference line count, the
// neighbours that exist and the value of a missing edge.
struct EdgeSpec {
    int width = 0;
    int height = 0;
    int mrl_index = 0;
    EdgeNeeds needs;
    IntraNeighbours neighbours;
    int base = 0;
};

void fill_edge(IntraEdge edge, int from, int to, int value) {
    for (int i = from; i < to; ++i) {
        edge[i] = static_cast<Sample>(value);
    }
}

// AV2 spec 7.13.2.1, LeftCol. AVM: the NEED_LEFT step.
void build_left_edge(IntraEdge left, ReferenceLine const& line, EdgeSpec const& s) {
    IntraNeighbours const& n = s.neighbours;
    int const extension = s.needs.below_left ? s.width : 3;
    int const needed = s.height + (s.needs.dip ? s.height / 4 : extension) + (2 * s.mrl_index);
    if (n.left > 0) {
        int count = n.left;
        if (s.needs.below_left) {
            count = std::min(count + n.below_left, needed);
        }
        for (int i = 0; i < count; ++i) {
            left[i] = line.left(i);
        }
        fill_edge(left, count, needed, left[count - 1]);
    } else if (n.above > 0) {
        fill_edge(left, 0, needed, line.above(0));
    } else {
        fill_edge(left, 0, needed, s.base + 1);
    }
}

// AV2 spec 7.13.2.1, AboveRow. AVM: the NEED_ABOVE step.
void build_above_edge(IntraEdge above, ReferenceLine const& line, EdgeSpec const& s) {
    IntraNeighbours const& n = s.neighbours;
    int const extension = s.needs.above_right ? s.height : 0;
    int const needed = s.width + (s.needs.dip ? s.width / 4 : extension) + (2 * s.mrl_index);
    if (n.above > 0) {
        int count = n.above;
        if (s.needs.above_right) {
            count = std::min(count + n.above_right, needed);
        }
        for (int i = 0; i < count; ++i) {
            above[i] = line.above(i);
        }
        fill_edge(above, count, needed, above[count - 1]);
    } else if (n.left > 0) {
        fill_edge(above, 0, needed, line.left(0));
    } else {
        fill_edge(above, 0, needed, s.base - 1);
    }
}

// AV2 spec 7.13.2.1, AboveRow[-i] and LeftCol[-i]. AVM: the NEED_ABOVELEFT step. Across a
// superblock top the left edge's corner samples all come from the row above the block.
void build_corner(IntraEdge above, IntraEdge left, ReferenceLine const& line, EdgeSpec const& s) {
    IntraNeighbours const& n = s.neighbours;
    for (int i = 1; i <= s.mrl_index + 1; ++i) {
        if (n.above > 0 && n.left > 0) {
            above[-i] = line.at(line.x - i, line.above_row);
            left[-i] = line.at(line.left_col, n.superblock_top ? line.y - 1 : line.y - i);
        } else {
            auto value = static_cast<Sample>(s.base);
            if (n.above > 0) {
                value = line.above(0);
            } else if (n.left > 0) {
                value = line.left(0);
            }
            above[-i] = value;
            left[-i] = value;
        }
    }
}

void build_edges(EdgeBuffers& edges, ReferenceLine const& line, EdgeSpec const& s) {
    if (s.needs.left) {
        build_left_edge(edges.left(), line, s);
    }
    if (s.needs.above) {
        build_above_edge(edges.above(), line, s);
    }
    if (s.needs.above_left) {
        build_corner(edges.above(), edges.left(), line, s);
    }
}

[[nodiscard]] IntraEdgeFilterType filter_type(bool smooth) {
    return smooth ? IntraEdgeFilterType::Smooth : IntraEdgeFilterType::Normal;
}

// AV2 spec 7.13.2.7 step 1, the edge filtering of reference line 0. AVM: the
// `!disable_edge_filter` block of the builders.
void filter_edges(
    EdgeBuffers& edges,
    EdgeSpec const& s,
    int angle,
    bool apply_ibp,
    FilterIntraEdgeFn filter_edge
) {
    if (angle == 90 || angle == 180) {
        return;
    }
    IntraNeighbours const& n = s.neighbours;
    IntraEdgeFilterType type_above = filter_type(n.above_smooth || n.left_smooth);
    IntraEdgeFilterType type_left = type_above;
    int angle_above = angle - 90;
    int angle_left = angle - 180;
    if (apply_ibp) {
        type_above = filter_type(n.above_smooth);
        type_left = filter_type(n.left_smooth);
        angle_above = angle > 180 ? angle - 270 : angle_above;
        angle_left = angle < 90 ? angle : angle_left;
    }
    IntraEdge const above = edges.above();
    IntraEdge const left = edges.left();
    int const corner = s.needs.above_left ? 1 : 0;
    if (s.needs.above && s.needs.left && s.width + s.height >= 24) {
        Sample const filtered = filter_intra_edge_corner(above[-1], above[0], left[0]);
        above[-1] = filtered;
        left[-1] = filtered;
    }
    if (s.needs.above && n.above > 0) {
        int const strength = intra_edge_filter_strength(s.width, s.height, angle_above, type_above);
        int const count = n.above + corner + (s.needs.above_right ? s.height : 0);
        filter_edge(
            std::span(edges.above_data)
                .subspan(static_cast<size_t>(edge_lead - corner), static_cast<size_t>(count)),
            strength
        );
    }
    if (s.needs.left && n.left > 0) {
        int const strength = intra_edge_filter_strength(s.height, s.width, angle_left, type_left);
        int const count = n.left + corner + (s.needs.below_left ? s.width : 0);
        filter_edge(
            std::span(edges.left_data)
                .subspan(static_cast<size_t>(edge_lead - corner), static_cast<size_t>(count)),
            strength
        );
    }
}

// A prediction buffer of the largest transform size.
struct BlockBuffer {
    std::array<Sample, static_cast<size_t>(64 * 64)> data;

    [[nodiscard]] PlaneView view(int width, int height) {
        return {data.data(), width, width, height};
    }
};

void predict_line(
    PlaneView dst,
    EdgeBuffers& edges,
    int angle,
    int mrl_index,
    IntraPredictionParams const& p,
    DirectionalKernels const& kernels
) {
    if (p.plane == 0) {
        predict_directional_idif(
            dst,
            edges.above(),
            edges.left(),
            angle,
            mrl_index,
            p.depth,
            kernels
        );
    } else {
        predict_directional(dst, edges.above(), edges.left(), angle, mrl_index, p.depth);
    }
}

// AV2 spec 7.13.2.7, the blend with a second prediction from the opposite edge.
void blend_ibp(
    PlaneView dst,
    EdgeBuffers& edges,
    int angle,
    BitDepth depth,
    IntraKernels const& kernels
) {
    bool const zone1 = angle < 90;
    int const mode_index = ibp_mode_index(zone1 ? angle : 270 - angle);
    if (!ibp_mode_is_enabled(mode_index)) {
        return;
    }
    // Written before it is read: a prediction fills the view it is given.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] BlockBuffer second;
    PlaneView const second_view = second.view(dst.width, dst.height);
    predict_ibp_second_idif(
        second_view,
        edges.above(),
        edges.left(),
        angle,
        depth,
        kernels.directional
    );
    if (zone1) {
        kernels.blend_ibp_z1(ibp_weights(), mode_index, dst, second_view);
    } else {
        kernels.blend_ibp_z3(ibp_weights(), mode_index, dst, second_view);
    }
}

// AV2 spec 7.13.2.7 steps 2 and 3 and the IBP blend.
void predict_directional_block(
    PlaneView dst,
    EdgeBuffers& edges,
    EdgeBuffers& line0_edges,
    int angle,
    IntraPredictionParams const& p,
    IntraKernels const& kernels
) {
    predict_line(dst, edges, angle, p.mrl_index, p, kernels.directional);
    bool const is_4x4 = dst.width == 4 && dst.height == 4;
    if (p.mrl_second_line && !is_4x4) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] BlockBuffer line0;
        PlaneView const line0_view = line0.view(dst.width, dst.height);
        predict_line(line0_view, line0_edges, angle, 0, p, kernels.directional);
        for (int r = 0; r < dst.height; ++r) {
            std::span<Sample> const out = dst.row(r);
            std::span<Sample const> const other = line0_view.row(r);
            for (size_t c = 0; c < out.size(); ++c) {
                out[c] = static_cast<Sample>((out[c] + other[c] + 1) / 2);
            }
        }
    }
    bool const apply_ibp = p.enable_ibp && !is_4x4;
    bool const ibp_zone = angle < 90 || angle > 180;
    if (apply_ibp && p.mrl_index == 0 && p.angle_delta % 2 == 0 && p.plane == 0 && ibp_zone) {
        blend_ibp(dst, edges, angle, p.depth, kernels);
    }
}

// AV2 spec Ibp_Weights. AVM: ibp_weights of avm_dsp/intrapred.c. Weight of the DC
// prediction by log2(size) - 2 and distance from the edge.
// clang-format off
constexpr std::array<std::array<int, 16>, 5> ibp_dc_weights = {
    std::array<int, 16>{96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    std::array<int, 16>{86, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    std::array<int, 16>{77, 90, 102, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    std::array<int, 16>{71, 78, 86, 92, 100, 107, 114, 121, 0, 0, 0, 0, 0, 0, 0, 0},
    std::array<int, 16>{68, 72, 76, 79, 83, 87, 90, 94, 98, 102, 106, 109, 113, 117, 121, 124},
};
// clang-format on

[[nodiscard]] int ibp_dc_weight(int size, int distance) {
    int const row = std::countr_zero(static_cast<unsigned>(size)) - 2;
    return ibp_dc_weights[static_cast<size_t>(row)][static_cast<size_t>(distance)];
}

[[nodiscard]] Sample ibp_dc_blend(int edge, int pred, int weight) {
    return static_cast<Sample>(
        ((edge * (ibp_weight_max - weight)) + (pred * weight) + (ibp_weight_max / 2))
        / ibp_weight_max
    );
}

// AV2 spec 7.13.2.12 IBP DC process. AVM: highbd_ibp_dc_predictor, highbd_ibp_dc_top_predictor
// and highbd_ibp_dc_left_predictor.
void blend_ibp_dc(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    bool have_above,
    bool have_left
) {
    int const w = dst.width;
    int const h = dst.height;
    if (have_above) {
        int const first_col = (w < h && have_left) ? w / 4 : 0;
        for (int r = 0; r < h / 4; ++r) {
            int const weight = ibp_dc_weight(h, r);
            std::span<Sample> const row = dst.row(r);
            for (int c = first_col; c < w; ++c) {
                auto& v = row[static_cast<size_t>(c)];
                v = ibp_dc_blend(above[c], v, weight);
            }
        }
    }
    if (have_left) {
        int const first_row = (w >= h && have_above) ? h / 4 : 0;
        for (int r = first_row; r < h; ++r) {
            std::span<Sample> const row = dst.row(r);
            for (int c = 0; c < w / 4; ++c) {
                auto& v = row[static_cast<size_t>(c)];
                v = ibp_dc_blend(left[r], v, ibp_dc_weight(w, c));
            }
        }
    }
}

// AV2 spec 7.13.2.2, 7.13.2.10, 7.13.2.12 and 7.13.2.13.
// AV2 spec 7.13.2.11, the DC base of a chroma from luma block wider or taller than 32: every
// second sample of an edge longer than 32. AVM: highbd_dc_predictor_subsampled.
void predict_dc_subsampled(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    bool have_above,
    bool have_left,
    BitDepth depth
) {
    int sum = 0;
    int count = 0;
    if (have_left) {
        int const step = dst.height > 32 ? 2 : 1;
        for (int k = 0; k < dst.height; k += step) {
            sum += left[k];
            ++count;
        }
    }
    if (have_above) {
        int const step = dst.width > 32 ? 2 : 1;
        for (int k = 0; k < dst.width; k += step) {
            sum += above[k];
            ++count;
        }
    }
    int const max = max_sample(depth);
    int value = (max + 1) / 2;
    if (count > 0) {
        int shift = 0;
        int const scale = detail::resolve_divisor_32(static_cast<uint32_t>(count), shift);
        // sum and scale are not negative.
        uint64_t const scaled = (static_cast<uint64_t>(sum) * static_cast<uint64_t>(scale))
                                + ((uint64_t{1} << static_cast<unsigned>(shift)) >> 1U);
        value = std::min(static_cast<int>(scaled >> static_cast<unsigned>(shift)), max);
    }
    for (int y = 0; y < dst.height; ++y) {
        std::ranges::fill(dst.row(y), static_cast<Sample>(value));
    }
}

void predict_non_directional(
    PlaneView dst,
    EdgeBuffers& edges,
    IntraPredictionParams const& p,
    IntraNeighbours const& n,
    IntraKernels const& kernels
) {
    ConstIntraEdge const above = edges.above();
    ConstIntraEdge const left = edges.left();
    auto const predict = [&](IntraPredictor kind) {
        kernels.predict[static_cast<size_t>(kind)](dst, above, left, p.depth);
    };
    switch (p.mode) {
    case PredictionMode::Smooth:
        predict(IntraPredictor::Smooth);
        return;
    case PredictionMode::SmoothV:
        predict(IntraPredictor::SmoothV);
        return;
    case PredictionMode::SmoothH:
        predict(IntraPredictor::SmoothH);
        return;
    case PredictionMode::Paeth:
        predict(IntraPredictor::Paeth);
        return;
    default:
        break;
    }
    bool const have_above = n.above > 0;
    bool const have_left = n.left > 0;
    if (p.cfl_dc && (dst.width > 32 || dst.height > 32)) {
        predict_dc_subsampled(dst, above, left, have_above, have_left, p.depth);
        return;
    }
    if (have_above && have_left) {
        predict(IntraPredictor::Dc);
    } else if (have_above) {
        predict(IntraPredictor::DcTop);
    } else if (have_left) {
        predict(IntraPredictor::DcLeft);
    } else {
        predict(IntraPredictor::Dc128);
    }
    bool const is_4x4 = dst.width == 4 && dst.height == 4;
    if (p.enable_ibp && !is_4x4 && !p.cfl_dc) {
        blend_ibp_dc(dst, edges.above(), edges.left(), have_above, have_left);
    }
}

} // namespace

// AV2 spec 5.20.7.29.
IntraDirection wide_angle_mapping(PredictionMode mode, int width, int height, int angle) {
    for (WideAngleThreshold const t : wide_angle_thresholds) {
        if (height == t.ratio * width && angle < t.angle) {
            return {.mode = PredictionMode::D203, .angle = 180 + angle};
        }
    }
    for (WideAngleThreshold const t : wide_angle_thresholds) {
        if (width == t.ratio * height && angle > 270 - t.angle) {
            return {.mode = PredictionMode::D45, .angle = angle - 180};
        }
    }
    return {.mode = mode, .angle = angle};
}

// AV2 spec 7.13.2.7.
IntraDirection intra_direction(
    PredictionMode mode,
    int angle_delta,
    int mrl_index,
    int width,
    int height
) {
    int const angle = mode_to_angle(mode) + (angle_delta * intra_angle_step)
                      + mrl_index_to_delta[static_cast<size_t>(mrl_index)];
    return wide_angle_mapping(mode, width, height, angle);
}

int available_above_right(
    IntraBlockContext const& c,
    TxSize tx,
    int row_off,
    int col_off,
    int plane
) {
    bool const have_top = row_off > 0 || c.up_available;
    bool const right_available =
        c.mi_col + upsampled(col_off + tx_width_unit(tx), c.ss_x) < c.tile_mi_col_end;
    if (!have_top || !right_available) {
        return 0;
    }
    int const plane_bw_unit = std::max(subsampled(block_width_mi(c.block_size), c.ss_x), 1);
    int const count_unit = tx_width_unit(tx);
    int const px_common = std::min(tx_width(tx), samples_to_right_edge(c, tx, col_off));
    // At most 64 above samples for chroma.
    if (px_common <= 0 || (plane != 0 && tx_width(tx) > 32) || (plane == 0 && !c.allow_corners)) {
        return 0;
    }
    if (row_off == 0) {
        // All above-right samples are in the block above, decoded already.
        if (col_off + count_unit < plane_bw_unit) {
            return px_common;
        }
        return above_right_outside_block(c, tx, px_common);
    }
    // Within the block only the transform blocks to the right, if decoded, are there.
    if (block_width(c.block_size) <= 64) {
        return col_off + count_unit < plane_bw_unit ? px_common : 0;
    }
    // A block wider than 64 decodes its transform blocks 64x64 unit by unit, in groups of
    // 128x128.
    int const bw_unit_64 = subsampled(mi_64, c.ss_x);
    int const bh_unit_64 = subsampled(mi_64, c.ss_y);
    int const corner_col = col_off + count_unit;
    if (corner_col != plane_bw_unit && corner_col % bw_unit_64 == 0 && row_off % bh_unit_64 == 0) {
        bool const below_top_128 = row_off % subsampled(mi_128, c.ss_y) != 0;
        bool const at_right_128 = corner_col % subsampled(mi_128, c.ss_x) == 0;
        return below_top_128 && at_right_128 ? 0 : px_common;
    }
    return (col_off % bw_unit_64) + count_unit < bw_unit_64 ? px_common : 0;
}

int available_below_left(
    IntraBlockContext const& c,
    TxSize tx,
    int row_off,
    int col_off,
    int plane
) {
    int const to_bottom = samples_to_bottom_edge(c, tx, row_off);
    bool const have_left = col_off > 0 || c.left_available;
    bool const bottom_available =
        to_bottom > 0
        && c.mi_row + upsampled(row_off + tx_height_unit(tx), c.ss_y) < c.tile_mi_row_end;
    if (!bottom_available || !have_left) {
        return 0;
    }
    int const px_common = std::min(tx_height(tx), to_bottom);
    // At most 64 left samples for chroma.
    if (px_common <= 0 || (plane != 0 && tx_height(tx) > 32) || (plane == 0 && !c.allow_corners)) {
        return 0;
    }
    int const count_unit = tx_height_unit(tx);
    // Blocks wider than 64 are decoded in 64-wide columns of 128x128 units: the left
    // column of such a unit sees the decoded unit to its left.
    if (block_width(c.block_size) > 64 && col_off > 0 && col_off % subsampled(mi_64, c.ss_x) == 0) {
        if (col_off % subsampled(mi_128, c.ss_x) == 0) {
            int const bh_unit_128 = subsampled(mi_128, c.ss_y);
            return (row_off % bh_unit_128) + count_unit < bh_unit_128 ? px_common : 0;
        }
        int const bh_unit_64 = subsampled(mi_64, c.ss_y);
        int const plane_bh_unit =
            std::min(subsampled(block_height_mi(c.block_size), c.ss_y), bh_unit_64);
        return (row_off % bh_unit_64) + count_unit < plane_bh_unit ? px_common : 0;
    }
    // Below-left of an inner column is the block itself, not decoded yet.
    if (col_off > 0) {
        return 0;
    }
    int const plane_bh_unit = std::max(subsampled(block_height_mi(c.block_size), c.ss_y), 1);
    if (row_off + count_unit < plane_bh_unit) {
        return px_common;
    }
    return below_left_outside_block(c, tx, px_common);
}

IntraNeighbours intra_neighbours(
    IntraBlockContext const& c,
    TxSize tx,
    int row_off,
    int col_off,
    int plane
) {
    bool const have_top = row_off > 0 || c.up_available;
    bool const have_left = col_off > 0 || c.left_available;
    int const width = tx_width(tx);
    int const height = tx_height(tx);
    IntraNeighbours n{};
    n.above = have_top ? std::min(width, samples_to_right_edge(c, tx, col_off) + width) : 0;
    n.left = have_left ? std::min(height, samples_to_bottom_edge(c, tx, row_off) + height) : 0;
    NY_ASSERT(n.above >= 0 && n.left >= 0);
    n.above_right = available_above_right(c, tx, row_off, col_off, plane);
    n.below_left = available_below_left(c, tx, row_off, col_off, plane);
    n.above_smooth = c.above_smooth;
    n.left_smooth = c.left_smooth;
    n.superblock_top = c.mi_row % block_height_mi(c.superblock_size) == 0 && row_off == 0;
    return n;
}

// NOLINTNEXTLINE(readability-function-size): the kernels are the seventh, defaulted argument.
void predict_intra_block(
    PlaneView dst,
    ConstPlaneView recon,
    int x,
    int y,
    IntraPredictionParams const& p,
    IntraNeighbours const& n,
    IntraKernels const& kernels
) {
    int const w = dst.width;
    int const h = dst.height;
    bool const directional = is_directional_mode(p.mode);
    bool const apply_ibp = p.enable_ibp && (w != 4 || h != 4);
    int angle = 0;
    EdgeNeeds needs = non_directional_needs(p.mode);
    if (directional) {
        angle = intra_direction(p.mode, p.angle_delta, p.mrl_index, w, h).angle;
        needs = directional_needs(angle, apply_ibp);
    }
    if (p.dip != 0) {
        needs.above_right = true;
        needs.below_left = true;
        needs.dip = true;
    }
    EdgeSpec const spec{
        .width = w,
        .height = h,
        .mrl_index = p.mrl_index,
        .needs = needs,
        .neighbours = n,
        .base = (max_sample(p.depth) + 1) / 2,
    };
    int const above_line = n.superblock_top ? 0 : p.mrl_index;
    ReferenceLine const line{
        .recon = recon,
        .x = x,
        .y = y,
        .above_row = y - 1 - above_line,
        .left_col = x - 1 - p.mrl_index,
    };
    EdgeBuffers edges;
    build_edges(edges, line, spec);
    if (p.dip != 0) {
        predict_dip(dst, edges.above(), edges.left(), p.dip, p.depth, kernels.dip_matrix);
        return;
    }
    if (!directional) {
        predict_non_directional(dst, edges, p, n, kernels);
        return;
    }
    EdgeBuffers line0_edges;
    if (p.mrl_second_line) {
        ReferenceLine const
            line0{.recon = recon, .x = x, .y = y, .above_row = y - 1, .left_col = x - 1};
        build_edges(line0_edges, line0, spec);
    }
    if (p.enable_edge_filter && p.mrl_index == 0) {
        filter_edges(edges, spec, angle, apply_ibp, kernels.filter_edge);
    }
    predict_directional_block(dst, edges, line0_edges, angle, p, kernels);
}

} // namespace nyav2
