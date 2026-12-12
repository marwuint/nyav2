// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/av2_loopfilter.c
#pragma once

#include "Common/block_size.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Filter/deblock_kernels.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// The deblocking filter over a picture, AV2 spec 7.17. The edge kernel is `deblock_edge`
// (7.17.7); this file decides which edges are filtered, with which lengths and thresholds.
//
// The filter reads the block layout through the arrays the decoding process stores (spec
// 5.20.5 and 7.13.3.15 for the mode info, `store_tx_info` of 5.20.7 for the transforms). The
// caller fills them; `Filter` does not know `Codec`'s mode info.

namespace nyav2 {

// What one partition tree stores for a 4x4 unit. Tree 0 is the shared or luma tree, tree 1 the
// chroma tree (`MiSizes[ 1 ]` and the other `[ 1 ]` arrays, filled at `ChromaMiRow` and
// `ChromaMiCol` over `ChromaMiSize`). Positions are in luma 4x4 units.
struct DeblockBlock {
    BlockSize size = BlockSize::Invalid; // MiSizes; ChromaMiSize in tree 1
    uint16_t mi_row = 0; // MiRowBase: the block's top row
    uint16_t mi_col = 0; // MiColBase
    // SubPuRowBase, SubPuColBase and SubPuSize: the prediction subblock covering the unit. A
    // block predicted in one piece keeps its own position and Max_Tx_Size_Rect of its size.
    uint16_t sub_pu_row = 0;
    uint16_t sub_pu_col = 0;
    TxSize sub_pu_size = TxSize::Tx4x4; // in samples of the tree's planes
    // get_qindex( 0, segment ) with CurrentQIndex set to LumaQIndex (tree 0) or ChromaQIndex
    // (tree 1), in [0, MaxQ].
    uint16_t qindex = 0;
    bool lossless = false; // LosslessArray[ segment ]
};

// One 4x4 unit of the mode info.
struct DeblockUnit {
    std::array<DeblockBlock, 2> trees;
    bool skip = false; // Skips (skip_flag; 0 for intra blocks)
    bool intra_region = false; // RegionTypes == INTRA_REGION
};

// The transform block covering a 4x4 unit of one plane: DeblockingTxSizes, TxRowBase and
// TxColBase, as `store_tx_info` writes them. The base is in luma 4x4 units.
struct DeblockTx {
    TxSize size = TxSize::Tx4x4;
    uint16_t mi_row = 0;
    uint16_t mi_col = 0;
};

// Sequence and frame header values the filter reads.
struct DeblockFrameParams {
    int mi_rows = 0; // MiRows and MiCols: even, the coded size in 4x4 units
    int mi_cols = 0;
    BlockSize sb_size = BlockSize::Block128x128; // SbSize
    BitDepth depth = BitDepth::Ten;
    int plane_count = 3; // NumPlanes
    int ss_x = 1; // SubsamplingX and SubsamplingY
    int ss_y = 1;
    // apply_deblocking_filter: luma vertical edges, luma horizontal edges, U, V.
    std::array<bool, 4> apply{};
    // DfDeltaQ with the same indices.
    std::array<int, 4> delta_q{};
    // DeltaQUAc + BaseUVAcDeltaQ and DeltaQVAc + BaseUVAcDeltaQ.
    std::array<int, 2> chroma_ac_delta{};
    bool sub_pu_edges = false; // allow_df_sub_pu
    bool intra_sdp = false; // FrameIsIntra && enable_sdp
    bool tiles_independent = false; // disable_loopfilters_across_tiles
    // MiColStart of each tile column and MiRowStart of each tile row, increasing from 0.
    std::span<uint16_t const> tile_col_starts;
    std::span<uint16_t const> tile_row_starts;
    // BruModes[ ][ ] == BRU_ACTIVE for each superblock in raster order; empty when use_bru is 0.
    std::span<bool const> active_superblocks;
    DeblockKernels kernels = {}; // the edge kernel, the scalar one by default
};

// The block layout: `units` holds MiRows x MiCols entries in raster order, and `tx[plane]`
// holds (MiRows >> subY) x (MiCols >> subX) entries for each of the NumPlanes planes (subY and
// subX are 0 for luma).
struct DeblockLayout {
    std::span<DeblockUnit const> units;
    std::array<std::span<DeblockTx const>, 3> tx;
};

// Sample rows of a superblock row, per plane, that the horizontal edge pass reaches above the
// superblock row: it reads `deblock_rows_read_above` rows and writes `deblock_rows_written_above`
// rows of the superblock row above. Index 0 is luma, 1 chroma. The counts are in rows of the
// plane, whatever the subsampling.
inline constexpr std::array<int, 2> deblock_rows_read_above{7, 3};
inline constexpr std::array<int, 2> deblock_rows_written_above{6, 2};

// v >> ss and v << ss for a non-negative v and a subsampling ss of 0 or 1.
[[nodiscard]] constexpr int deblock_subsampled(int v, int ss) {
    return ss == 0 ? v : v / 2;
}

[[nodiscard]] constexpr int deblock_upsampled(int v, int ss) {
    return ss == 0 ? v : v * 2;
}

[[nodiscard]] constexpr int deblock_superblock_rows_in(DeblockFrameParams const& params) {
    int const sb_mi = block_height_mi(params.sb_size);
    return (params.mi_rows + sb_mi - 1) / sb_mi;
}

// O(1) checks of the frame description and the layout sizes.
[[nodiscard]] constexpr bool deblock_layout_valid(
    DeblockFrameParams const& params,
    DeblockLayout const& layout
) {
    if (params.mi_rows <= 0 || params.mi_cols <= 0 || params.mi_rows % 2 != 0
        || params.mi_cols % 2 != 0 || params.mi_rows > 65535 || params.mi_cols > 65535) {
        return false;
    }
    if (params.sb_size != BlockSize::Block64x64 && params.sb_size != BlockSize::Block128x128
        && params.sb_size != BlockSize::Block256x256) {
        return false;
    }
    if (params.plane_count != 1 && params.plane_count != 3) {
        return false;
    }
    if (params.ss_x < 0 || params.ss_x > 1 || params.ss_y < 0 || params.ss_y > params.ss_x) {
        return false;
    }
    for (int const delta : params.delta_q) {
        if (delta < -128 || delta > 127) {
            return false;
        }
    }
    for (int const delta : params.chroma_ac_delta) {
        if (delta < -1024 || delta > 1024) {
            return false;
        }
    }
    if (params.tile_col_starts.empty() || params.tile_row_starts.empty()
        || params.tile_col_starts.front() != 0 || params.tile_row_starts.front() != 0) {
        return false;
    }
    int const sb_mi = block_width_mi(params.sb_size);
    int const sb_cols = (params.mi_cols + sb_mi - 1) / sb_mi;
    if (!params.active_superblocks.empty()
        && params.active_superblocks.size()
               != static_cast<size_t>(sb_cols)
                      * static_cast<size_t>(deblock_superblock_rows_in(params))) {
        return false;
    }
    if (layout.units.size()
        != static_cast<size_t>(params.mi_rows) * static_cast<size_t>(params.mi_cols)) {
        return false;
    }
    for (int plane = 0; plane < params.plane_count; ++plane) {
        int const sub_x = plane == 0 ? 0 : params.ss_x;
        int const sub_y = plane == 0 ? 0 : params.ss_y;
        auto const count = static_cast<size_t>(deblock_subsampled(params.mi_rows, sub_y))
                           * static_cast<size_t>(deblock_subsampled(params.mi_cols, sub_x));
        if (layout.tx[static_cast<size_t>(plane)].size() != count) {
            return false;
        }
    }
    return true;
}

// `deblock_layout_valid`, and each plane view is the coded area of its plane: (MiCols * 4) >>
// subX by (MiRows * 4) >> subY samples.
[[nodiscard]] constexpr bool deblock_frame_args_valid(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> planes
) {
    if (!deblock_layout_valid(params, layout)
        || planes.size() != static_cast<size_t>(params.plane_count)) {
        return false;
    }
    for (int plane = 0; plane < params.plane_count; ++plane) {
        int const sub_x = plane == 0 ? 0 : params.ss_x;
        int const sub_y = plane == 0 ? 0 : params.ss_y;
        PlaneView const& view = planes[static_cast<size_t>(plane)];
        if (view.data == nullptr || view.width != deblock_subsampled(params.mi_cols * 4, sub_x)
            || view.height != deblock_subsampled(params.mi_rows * 4, sub_y)
            || view.stride < view.width) {
            return false;
        }
    }
    return true;
}

// `deblock_layout_valid`, and (row, col) is a unit of the picture that holds a sample of
// `plane`.
[[nodiscard]] constexpr bool deblock_edge_args_valid(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    int plane,
    int row,
    int col
) {
    return deblock_layout_valid(params, layout) && plane >= 0 && plane < params.plane_count
           && row >= 0 && row < params.mi_rows && col >= 0 && col < params.mi_cols
           && (plane == 0
               || (row % deblock_upsampled(1, params.ss_y) == 0
                   && col % deblock_upsampled(1, params.ss_x) == 0));
}

// `deblock_frame_args_valid`, and [first_sb_row, end_sb_row) is a range of superblock rows.
[[nodiscard]] constexpr bool deblock_rows_args_valid(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> planes,
    int first_sb_row,
    int end_sb_row
) {
    return deblock_frame_args_valid(params, layout, planes) && first_sb_row >= 0
           && first_sb_row <= end_sb_row && end_sb_row <= deblock_superblock_rows_in(params);
}

// Why an edge is left alone (spec 7.17.2), or `Filtered`.
enum class DeblockOutcome : uint8_t {
    Filtered, // the filter choice and sample filtering run on the edge
    InactiveSuperblock, // use_bru and the superblock is not active
    TileEdge, // a tile edge with disable_loopfilters_across_tiles
    PictureEdge, // the left or top edge of the picture
    NotAnEdge, // neither a transform edge nor a subblock edge
    ZeroStrength, // both sides have a zero threshold
    Skipped, // inside a skipped block
    Lossless, // both sides are lossless
};

// What spec 7.17.2 decides for the edge of `plane` at luma 4x4 unit (row, col), before the
// filter choice reads samples. `edge` is the kernel's input when `outcome` is Filtered.
struct DeblockEdgeDecision {
    DeblockOutcome outcome = DeblockOutcome::Filtered;
    DeblockEdgeParams edge;
    bool tx_edge = false; // isTxEdge
    bool sub_pu_edge = false; // isSubPuEdge after filt_max_size
    bool block_edge = false; // isBlockEdge
    int filter_size = 0; // filterSize after the clip at the picture edge
    bool clipped = false; // the clip reduced filterSize
};

[[nodiscard]] DeblockEdgeDecision deblock_edge_decision(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    int plane,
    EdgeDirection edges,
    int row,
    int col
) NY_PRE(deblock_edge_args_valid(params, layout, plane, row, col));

// Filters the edges of one direction (vertical edges are pass 0 of spec 7.17.1, horizontal
// edges pass 1) in superblock rows [first_sb_row, end_sb_row), every plane whose
// apply_deblocking_filter is set.
//
// Scheduling. Superblock row r covers luma 4x4 rows [r * SbMi, (r + 1) * SbMi), and the
// matching rows of each plane.
// - The vertical pass of a row reads and writes only the samples of that row, so the vertical
//   passes of all rows may run at once.
// - The horizontal pass of row r reads the plane rows of row r and the last
//   `deblock_rows_read_above` rows of row r - 1, and writes the plane rows of row r and the last
//   `deblock_rows_written_above` rows of row r - 1. It must start after the vertical passes of
//   rows r - 1 and r. The horizontal passes of different rows touch disjoint samples (an edge
//   reaches at most half of the transform block on either side, spec 7.17.1), so they may run
//   at once.
void deblock_superblock_rows(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> planes,
    EdgeDirection edges,
    int first_sb_row,
    int end_sb_row
) NY_PRE(deblock_rows_args_valid(params, layout, planes, first_sb_row, end_sb_row));

// The whole picture: every vertical edge, then every horizontal edge (spec 7.17.1).
void deblock_frame(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    std::span<PlaneView const> planes
) NY_PRE(deblock_frame_args_valid(params, layout, planes));

// The thresholds of spec 7.17.5 for a filter strength level `lvl` (7.17.6): qThr and side.
struct DeblockThresholds {
    int q = 0;
    int side = 0;
};

[[nodiscard]] DeblockThresholds deblock_thresholds(int lvl, BitDepth depth);

// --- Edge lists: the filter with the decision taken apart from the thresholds ------------------
//
// An encoder that searches DfDeltaQ filters the same edges many times. Everything spec 7.17.2
// decides about an edge is independent of DfDeltaQ except the thresholds of its two sides, so
// the edges are listed once (`deblock_collect_edges`) and each trial only looks up thresholds
// and runs the kernel (`deblock_filter_edges`). Filtering a list gives the samples
// `deblock_superblock_rows` gives for the same rows, plane and direction.

// One four-sample edge segment that some DfDeltaQ may filter.
struct DeblockEdgeRecord {
    // The segment's first sample on the q side, in samples of the plane.
    uint16_t x = 0;
    uint16_t y = 0;
    // qc of spec 7.17.6 on the two sides: lvlSeg is qc + DF_DELTA_SCALE * DfDeltaQ.
    uint16_t level_curr = 0;
    uint16_t level_prev = 0;
    // The kernel's filter lengths, 2 * (width + 1).
    uint8_t filt_width_neg = 0;
    uint8_t filt_width_pos = 0;
    // A subblock edge that is not a transform edge: its thresholds are divided by 8.
    bool sub_pu_only = false;
    bool lossless_neg = false;
    bool lossless_pos = false;
};

// deblock_thresholds( qc + DF_DELTA_SCALE * DfDeltaQ ) for every qc of the bit depth.
using DeblockLevelThresholds = std::array<DeblockThresholds, max_qindex_12bit + 1>;

[[nodiscard]] DeblockLevelThresholds deblock_level_thresholds(int delta_q, BitDepth depth) NY_PRE(
    delta_q >= -128 && delta_q <= 127
);

// The most segments `deblock_collect_edges` can write for `plane` in luma 4x4 rows
// [mi_row_begin, mi_row_end): one per 4x4 unit of the plane.
[[nodiscard]] constexpr size_t deblock_max_edges(
    DeblockFrameParams const& params,
    int plane,
    int mi_row_begin,
    int mi_row_end
) {
    int const sub_x = plane == 0 ? 0 : params.ss_x;
    int const sub_y = plane == 0 ? 0 : params.ss_y;
    return static_cast<size_t>(deblock_subsampled(params.mi_cols + sub_x, sub_x))
           * static_cast<size_t>(deblock_subsampled(mi_row_end - mi_row_begin + sub_y, sub_y));
}

// The edges of one direction of a plane in luma 4x4 rows [mi_row_begin, mi_row_end).
struct DeblockEdgeRange {
    int plane = 0;
    EdgeDirection edges = EdgeDirection::Vertical;
    int mi_row_begin = 0;
    int mi_row_end = 0;
};

[[nodiscard]] constexpr bool deblock_collect_args_valid(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    DeblockEdgeRange const& range,
    std::span<DeblockEdgeRecord const> out
) {
    return deblock_layout_valid(params, layout) && range.plane >= 0
           && range.plane < params.plane_count && range.mi_row_begin >= 0
           && range.mi_row_begin <= range.mi_row_end && range.mi_row_end <= params.mi_rows
           && range.mi_row_begin % 2 == 0
           && out.size()
                  >= deblock_max_edges(params, range.plane, range.mi_row_begin, range.mi_row_end);
}

// Writes to `out` the segments of `range` that the thresholds of some DfDeltaQ may filter, in
// filtering order, and returns their number. `params.delta_q` and `params.apply` are not read.
[[nodiscard]] size_t deblock_collect_edges(
    DeblockFrameParams const& params,
    DeblockLayout const& layout,
    DeblockEdgeRange const& range,
    std::span<DeblockEdgeRecord> out
) NY_PRE(deblock_collect_args_valid(params, layout, range, out));

// Rows [top, top + view.height) of a plane at its full width: a strip of the picture, or with
// `top` 0 the plane itself.
struct DeblockRows {
    PlaneView view;
    int top = 0;
};

// Filters `records` with the thresholds of one DfDeltaQ. Every record's reads, eight samples
// on each side of its edge at most, must lie inside `rows`.
void deblock_filter_edges(
    std::span<DeblockEdgeRecord const> records,
    DeblockRows const& rows,
    EdgeDirection edges,
    DeblockLevelThresholds const& thresholds,
    BitDepth depth,
    DeblockKernels const& kernels = {}
) NY_PRE(rows.view.data != nullptr && rows.top >= 0);

} // namespace nyav2
