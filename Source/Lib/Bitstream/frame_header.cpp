// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c (write_uncompressed_header and the encode_* and
// write_* functions it calls), av2/common/tile_common.{c,h} (tile limits and scaling factors)
#include "Bitstream/frame_header.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace nyav2 {

namespace {

using Error = std::unexpected<std::string_view>;

constexpr int mi_size = 4; // MI_SIZE
constexpr uint32_t restoration_tilesize_max = 512; // RESTORATION_TILESIZE_MAX
constexpr uint32_t gdf_min_size = 128; // GDF_MIN_SIZE
constexpr int ccso_input_interval = 3; // CCSO_INPUT_INTERVAL
constexpr int ccso_offset_idx_max = 7; // tu(7)
constexpr uint32_t max_tile_width = 4096; // MAX_TILE_WIDTH
constexpr uint32_t max_tile_area = 4096 * 2304; // MAX_TILE_AREA
constexpr int max_ref_bv_stack_size = 4; // MAX_REF_BV_STACK_SIZE
constexpr int max_long_term_refs = 7; // num_key_ref_frames is f(3)
constexpr int delta_q_bits = 7; // su(7) of read_delta_q
constexpr int8_t max_delta_q = 63;
constexpr int alt_q_bits = 9; // Segmentation_Feature_Bits[SEG_LVL_ALT_Q]

// Tile_Width_Scaling_Factor and Tile_Area_Scaling_Factor [seq_tier][seq_level_idx] for the
// defined levels 0..21 (AVM av2_tile_width_scaling_factor, av2_tile_area_scaling_factor).
constexpr auto tile_width_scaling_factor =
    std::to_array<std::array<uint32_t, defined_level_count>>({
        {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8},
        {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16},
    });
constexpr auto tile_area_scaling_factor = std::to_array<std::array<uint32_t, defined_level_count>>({
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16},
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 16, 16, 16, 16, 32, 32, 32, 32},
});

// CCSO_Quant_Sz[ccso_scale_idx][ccso_quant_idx], AV2 spec 7.19.
constexpr auto ccso_quant_size = std::to_array<std::array<uint16_t, 4>>({
    {16, 8, 32, 0},
    {56, 40, 64, 128},
    {48, 24, 96, 192},
    {80, 112, 160, 256},
});

// --- Derived values ----------------------------------------------------------------------------

bool is_key_obu(ObuType const type) {
    return type == ObuType::ClosedLoopKey || type == ObuType::OpenLoopKey;
}

bool is_tile_group_obu(ObuType const type) {
    return type == ObuType::RegularTileGroup || type == ObuType::LeadingTileGroup;
}

int num_planes(SequenceHeader const& sequence) {
    return sequence.chroma_format == ChromaFormat::Yuv400 ? 1 : 3;
}

// Max(SubsamplingX, SubsamplingY) of the chroma planes.
int max_chroma_subsampling(SequenceHeader const& sequence) {
    return sequence.chroma_format == ChromaFormat::Yuv444 ? 0 : 1;
}

int subsampling_y(SequenceHeader const& sequence) {
    ChromaFormat const format = sequence.chroma_format;
    return format == ChromaFormat::Yuv420 || format == ChromaFormat::Yuv400 ? 1 : 0;
}

// Mi_Width_Log2[get_seq_sb_size()]
int seq_sb_mi_log2(SequenceHeader const& sequence) {
    return 4 + static_cast<int>(sequence.partition.sb_size);
}

// Mi_Width_Log2[SbSize]: intra frames of a 256x256 sequence use 128x128 superblocks.
int frame_sb_mi_log2(SequenceHeader const& sequence) {
    return std::min(seq_sb_mi_log2(sequence), 5);
}

int max_q(SequenceHeader const& sequence) {
    constexpr int maxq_8_bits = 255;
    constexpr int maxq_offset = 24;
    return sequence.bit_depth == BitDepth::Eight ? maxq_8_bits : maxq_8_bits + (2 * maxq_offset);
}

uint32_t mi_count(uint32_t const samples) {
    return 2 * ((samples + 7) >> 3U);
}

bool frame_size_override(SequenceHeader const& sequence, FrameHeader const& frame) {
    return frame.frame_width != sequence.max_frame_width
           || frame.frame_height != sequence.max_frame_height;
}

int max_segment_count(SequenceHeader const& sequence) {
    return sequence.segment.enable_ext_seg ? max_segments : max_segments / 2;
}

bool same_features(SegmentFeatures const& a, SegmentFeatures const& b) {
    return a.alt_q == b.alt_q && a.skip == b.skip && a.global_mv == b.global_mv;
}

bool same_features(
    std::array<SegmentFeatures, max_segments> const& a,
    std::array<SegmentFeatures, max_segments> const& b
) {
    return std::ranges::equal(a, b, [](SegmentFeatures const& x, SegmentFeatures const& y) {
        return same_features(x, y);
    });
}

// LosslessArray[segmentId], AV2 spec 5.18.2, with get_qindex(1, segmentId) of 7.12.2.
bool segment_is_lossless(SequenceHeader const& sequence, FrameHeader const& frame, int const id) {
    QuantizationParams const& q = frame.quantization;
    int qindex = q.base_q_idx;
    if (frame.segmentation) {
        std::optional<int16_t> const alt_q =
            frame.segmentation->segments[static_cast<size_t>(id)].alt_q;
        if (alt_q) {
            qindex = std::clamp(qindex + *alt_q, 0, max_q(sequence));
        }
    }
    TransformQuantEntropyTools const& base = sequence.transform_quant_entropy;
    return qindex == 0 && !frame.delta_q_res && q.delta_q_y_dc + base.base_y_dc_delta_q <= 0
           && q.delta_q_u_dc + base.base_uv_dc_delta_q <= 0
           && q.delta_q_v_dc + base.base_uv_dc_delta_q <= 0
           && q.delta_q_u_ac + base.base_uv_ac_delta_q <= 0
           && q.delta_q_v_ac + base.base_uv_ac_delta_q <= 0;
}

// CodedLossless
bool coded_lossless(SequenceHeader const& sequence, FrameHeader const& frame) {
    for (int id = 0; id < max_segment_count(sequence); ++id) {
        if (!segment_is_lossless(sequence, frame, id)) {
            return false;
        }
    }
    return true;
}

// --- Tiles, AV2 spec 5.18.7.2 to 5.18.7.7 ------------------------------------------------------

// tile_log2(blkSize, target)
int tile_log2(uint32_t const block, uint32_t const target) {
    int k = 0;
    while ((uint64_t{block} << static_cast<unsigned>(k)) < target) {
        ++k;
    }
    return k;
}

// The limits tile_params() derives before reading any syntax.
struct TileLimits {
    uint32_t mi_cols = 0;
    uint32_t mi_rows = 0;
    uint32_t sb_cols = 0;
    uint32_t sb_rows = 0;
    uint32_t max_width_sb = 0;
    int min_log2_cols = 0;
    int max_log2_cols = 0;
    int max_log2_rows = 0;
    int min_log2_tiles = 0;
};

TileLimits tile_limits(SequenceHeader const& sequence, FrameHeader const& frame) {
    TileLimits limits;
    limits.mi_cols = mi_count(frame.frame_width);
    limits.mi_rows = mi_count(frame.frame_height);
    auto const sb_shift = static_cast<unsigned>(frame_sb_mi_log2(sequence));
    uint32_t const sb4x4 = 1U << sb_shift;
    limits.sb_cols = (limits.mi_cols + sb4x4 - 1) >> sb_shift;
    limits.sb_rows = (limits.mi_rows + sb4x4 - 1) >> sb_shift;
    uint32_t max_area_sb = limits.sb_cols * limits.sb_rows;
    limits.max_width_sb = limits.sb_cols;
    if (sequence.level_idx != max_parameters_level) {
        size_t const tier = sequence.tier == Tier::High ? 1 : 0;
        size_t const level = sequence.level_idx;
        limits.max_width_sb =
            (tile_width_scaling_factor[tier][level] * max_tile_width) >> (sb_shift + 4);
        max_area_sb =
            (tile_area_scaling_factor[tier][level] * max_tile_area) >> ((2 * (sb_shift + 2)) + 2);
    }
    limits.min_log2_cols = tile_log2(limits.max_width_sb, limits.sb_cols);
    limits.max_log2_cols = tile_log2(1, std::min<uint32_t>(limits.sb_cols, max_tile_cols));
    limits.max_log2_rows = tile_log2(1, std::min<uint32_t>(limits.sb_rows, max_tile_rows));
    limits.min_log2_tiles =
        std::max(limits.min_log2_cols, tile_log2(max_area_sb, limits.sb_rows * limits.sb_cols));
    return limits;
}

// The tile grid a decoder derives: TileCols, TileRows, their log2 and MiColStarts/MiRowStarts.
struct TileLayout {
    int cols = 0;
    int rows = 0;
    int cols_log2 = 0;
    int rows_log2 = 0;
    std::array<uint32_t, max_tile_cols + 1> mi_col_starts{};
    std::array<uint32_t, max_tile_rows + 1> mi_row_starts{};

    [[nodiscard]] int count() const {
        return cols * rows;
    }
};

// uniform_spacing(tileLog2, mis, sbSize): superblock starts, written to `starts`, and the count.
int uniform_spacing(
    int const tile_log2_count,
    uint32_t const mis,
    int const sb_mi_log2,
    auto& starts
) {
    auto const shift = static_cast<unsigned>(sb_mi_log2);
    uint32_t const sbs = (mis + (1U << shift) - 1) >> shift;
    uint32_t const full_sbs = mis >> shift;
    uint32_t const tile_sb = full_sbs >> static_cast<unsigned>(tile_log2_count);
    uint32_t const extra_sbs =
        tile_sb == 0 ? sbs : full_sbs - (tile_sb << static_cast<unsigned>(tile_log2_count));
    uint32_t start = 0;
    int i = 0;
    for (; std::cmp_less(i, 1U << static_cast<unsigned>(tile_log2_count)) && start < sbs; ++i) {
        starts[static_cast<size_t>(i)] = start;
        start += tile_sb + (std::cmp_less(i, extra_sbs) ? 1 : 0);
    }
    return i;
}

// The row log2 range of uniform spacing once the column count is known.
int min_log2_tile_rows(TileLimits const& limits, int const cols_log2) {
    return std::max(limits.min_log2_tiles - cols_log2, 0);
}

// MaxTileHeightSb of explicit spacing.
uint32_t max_tile_height_sb(TileLimits const& limits, uint32_t const widest_sb) {
    uint32_t area = limits.sb_rows * limits.sb_cols;
    if (limits.min_log2_tiles > 0) {
        area >>= static_cast<unsigned>(limits.min_log2_tiles + 1);
    }
    return std::max<uint32_t>(area / widest_sb, 1);
}

std::expected<TileLayout, std::string_view> uniform_layout(
    SequenceHeader const& sequence,
    TileLimits const& limits,
    UniformTileSpacing const& spacing
) {
    auto const in_range = [](int const value, int const min, int const max) {
        return value >= min && value <= std::max(min, max);
    };
    if (!in_range(spacing.cols_log2, limits.min_log2_cols, limits.max_log2_cols)) {
        return Error{"uniform TileColsLog2 outside [minLog2TileCols, maxLog2TileCols]"};
    }
    TileLayout layout;
    int const sb_mi_log2 = seq_sb_mi_log2(sequence);
    std::array<uint32_t, max_tile_cols> starts{};
    layout.cols = uniform_spacing(spacing.cols_log2, limits.mi_cols, sb_mi_log2, starts);
    layout.cols_log2 = tile_log2(1, static_cast<uint32_t>(layout.cols));
    for (size_t i = 0; std::cmp_less(i, layout.cols); ++i) {
        layout.mi_col_starts[i] = starts[i] << static_cast<unsigned>(sb_mi_log2);
    }
    int const min_rows = min_log2_tile_rows(limits, layout.cols_log2);
    if (!in_range(spacing.rows_log2, min_rows, limits.max_log2_rows)) {
        return Error{"uniform TileRowsLog2 outside [minLog2TileRows, maxLog2TileRows]"};
    }
    layout.rows = uniform_spacing(spacing.rows_log2, limits.mi_rows, sb_mi_log2, starts);
    layout.rows_log2 = tile_log2(1, static_cast<uint32_t>(layout.rows));
    for (size_t i = 0; std::cmp_less(i, layout.rows); ++i) {
        layout.mi_row_starts[i] = starts[i] << static_cast<unsigned>(sb_mi_log2);
    }
    return layout;
}

// Fills `mi_starts` from `sizes` and checks them against the explicit spacing limits.
std::expected<void, std::string_view> explicit_starts(
    std::span<uint32_t const> const sizes,
    uint32_t const total_sb,
    uint32_t const max_size_sb,
    int const max_count,
    int const sb_mi_log2,
    std::span<uint32_t> const mi_starts
) {
    if (sizes.empty() || std::cmp_greater(sizes.size(), max_count)) {
        return Error{"TileCols and TileRows must be in [1, MAX_TILE_COLS or MAX_TILE_ROWS]"};
    }
    uint32_t start = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (start >= total_sb || sizes[i] < 1
            || sizes[i] > std::min(total_sb - start, max_size_sb)) {
            return Error{"explicit tile size outside ns() range"};
        }
        mi_starts[i] = start << static_cast<unsigned>(sb_mi_log2);
        start += sizes[i];
    }
    if (start != total_sb) {
        return Error{"explicit tile sizes must add up to the frame in superblocks"};
    }
    return {};
}

std::expected<TileLayout, std::string_view> explicit_layout(
    SequenceHeader const& sequence,
    TileLimits const& limits,
    ExplicitTileSpacing const& spacing
) {
    TileLayout layout;
    int const sb_mi_log2 = frame_sb_mi_log2(sequence);
    std::span<uint32_t const> const widths = spacing.col_widths_sb;
    auto const cols_ok = explicit_starts(
        widths,
        limits.sb_cols,
        limits.max_width_sb,
        max_tile_cols,
        sb_mi_log2,
        layout.mi_col_starts
    );
    if (!cols_ok) {
        return Error{cols_ok.error()};
    }
    uint32_t const widest = std::ranges::max(widths);
    auto const rows_ok = explicit_starts(
        spacing.row_heights_sb,
        limits.sb_rows,
        max_tile_height_sb(limits, widest),
        max_tile_rows,
        sb_mi_log2,
        layout.mi_row_starts
    );
    if (!rows_ok) {
        return Error{rows_ok.error()};
    }
    layout.cols = static_cast<int>(widths.size());
    layout.rows = static_cast<int>(spacing.row_heights_sb.size());
    layout.cols_log2 = tile_log2(1, static_cast<uint32_t>(layout.cols));
    layout.rows_log2 = tile_log2(1, static_cast<uint32_t>(layout.rows));
    return layout;
}

std::expected<TileLayout, std::string_view> tile_layout(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TileLimits const limits = tile_limits(sequence, frame);
    auto layout = std::visit(
        [&](auto const& spacing) {
            if constexpr (std::is_same_v<std::decay_t<decltype(spacing)>, UniformTileSpacing>) {
                return uniform_layout(sequence, limits, spacing);
            } else {
                return explicit_layout(sequence, limits, spacing);
            }
        },
        frame.tile_info.spacing
    );
    if (layout) {
        layout->mi_col_starts[static_cast<size_t>(layout->cols)] = limits.mi_cols;
        layout->mi_row_starts[static_cast<size_t>(layout->rows)] = limits.mi_rows;
    }
    return layout;
}

// context_update_tile_id is read only when CDFs are not averaged across tiles.
bool context_update_tile_id_signaled(SequenceHeader const& sequence, TileLayout const& layout) {
    return layout.count() > 1
           && sequence.transform_quant_entropy.cdf_averaging != CdfAveraging::Tiles;
}

// --- Filter syntax helpers ---------------------------------------------------------------------

// Whether gdf_params() reads gdf_per_block, AV2 spec 5.18.7.9. AVM reads it when its count of
// GDF blocks over all tiles exceeds 1 (init_gdf); a second tile always makes the frame wider or
// taller than one block, so the two conditions agree.
bool gdf_per_block_signaled(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    uint32_t const sb_width = 1U << static_cast<unsigned>(frame_sb_mi_log2(sequence) + 2);
    uint32_t block = std::max(sb_width, gdf_min_size);
    if (sequence.filter.gdf_unit_matches_sb_size) {
        block = sb_width;
    } else if (sb_width == 64) {
        uint32_t starts = 0;
        for (size_t i = 0; std::cmp_less(i, layout.cols); ++i) {
            starts |= layout.mi_col_starts[i];
        }
        for (size_t i = 0; std::cmp_less(i, layout.rows); ++i) {
            starts |= layout.mi_row_starts[i];
        }
        if ((starts & 16U) != 0) {
            block = 64;
        }
    }
    return mi_count(frame.frame_width) * mi_size > block
           || mi_count(frame.frame_height) * mi_size > block
           || (sequence.filter.disable_loopfilters_across_tiles && layout.count() > 1);
}

// indexToTool of lr_params(): RESTORE_NONE, the tools lr_tools_disable leaves on, and
// RESTORE_SWITCHABLE when at least two tools are on.
struct RestorationTools {
    std::array<RestorationType, 4> tools{};
    int count = 0; // n of tool_index ns(n)
};

RestorationTools restoration_tools(LoopRestorationTools const& disable, int const plane) {
    RestorationTools result;
    result.tools[0] = RestorationType::None;
    int tools_count = 1;
    if (plane == 0 && !disable.disable_pc_wiener) {
        result.tools[static_cast<size_t>(tools_count++)] = RestorationType::PcWiener;
    }
    bool const nonsep_off =
        plane == 0 ? disable.disable_wiener_nonsep : disable.disable_chroma_wiener_nonsep;
    if (!nonsep_off) {
        result.tools[static_cast<size_t>(tools_count++)] = RestorationType::WienerNonsep;
    }
    bool const allow_switchable = tools_count > 2;
    result.tools[static_cast<size_t>(tools_count)] = RestorationType::Switchable;
    result.count = tools_count + (allow_switchable ? 1 : 0);
    return result;
}

std::span<RestorationType const> restoration_choices(RestorationTools const& tools) {
    return std::span{tools.tools}.first(static_cast<size_t>(tools.count));
}

bool restoration_allowed(RestorationTools const& tools, RestorationType const type) {
    return std::ranges::contains(restoration_choices(tools), type);
}

// tool_index of `type`: its position among the tools lr_tools_disable leaves on.
uint32_t restoration_index(RestorationTools const& tools, RestorationType const type) NY_PRE(
    restoration_allowed(tools, type)
) {
    std::span<RestorationType const> const choices = restoration_choices(tools);
    return static_cast<uint32_t>(std::ranges::find(choices, type) - choices.begin());
}

bool plane_uses_restoration(FrameHeader const& frame, int const first, int const last) {
    for (int plane = first; plane <= last; ++plane) {
        if (frame.restoration.types[static_cast<size_t>(plane)] != RestorationType::None) {
            return true;
        }
    }
    return false;
}

// The shifts lr_luma_* and lr_chroma_* can express for the frame's superblock size.
bool restoration_shift_allowed(SequenceHeader const& sequence, uint8_t const shift) {
    // Every superblock size codes use_half_size, 128x128 and smaller add use_max_size, and
    // 64x64 adds use_quarter_size (5.18.7.11).
    switch (frame_sb_mi_log2(sequence)) {
    case 4:
        return shift <= 3;
    case 5:
        return shift <= 2;
    default:
        return shift <= 1;
    }
}

int ccso_offset_count(CcsoPlaneParams const& params) {
    int const intervals = params.bo_only ? 1 : ccso_input_interval - (params.edge_clf ? 1 : 0);
    return intervals * intervals * static_cast<int>(1U << params.max_band_log2);
}

bool ccso_edge_clf_signaled(CcsoPlaneParams const& params) {
    return !params.bo_only && ccso_quant_size[params.scale_idx][params.quant_idx] != 0;
}

// --- Writer, AV2 spec 5.18 ---------------------------------------------------------------------

// Frame type, long term ids, output flags and order hint of AV2 spec 5.18.2.
void write_frame_type_and_order(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (sequence.single_picture_header) {
        return;
    }
    if (is_tile_group_obu(frame.obu_type)) {
        writer.put_bit(false); // frame_is_inter
    }
    int const lt_bits = sequence.inter.long_term_frame_id_bits;
    if (frame.frame_type == FrameType::Key) {
        writer.put_literal(frame.long_term_id ? *frame.long_term_id + 1U : 0U, lt_bits);
    }
    if (frame.obu_type == ObuType::OpenLoopKey && lt_bits != 0) {
        writer.put_literal(static_cast<uint32_t>(frame.ref_long_term_ids.size()), 3);
        for (uint8_t const id : frame.ref_long_term_ids) {
            writer.put_literal(id, lt_bits);
        }
    }
    if (frame.obu_type != ObuType::OpenLoopKey) {
        writer.put_bit(frame.immediate_output);
    }
    if (!frame.immediate_output && !sequence.layers.monotonic_output_order) {
        writer.put_bit(frame.implicit_output);
    }
    writer.put_bit(frame_size_override(sequence, frame));
    writer.put_literal(frame.order_hint, sequence.inter.order_hint_bits);
}

int lowest_set_bit(uint32_t const flags) {
    return std::countr_zero(flags);
}

// refresh_frame_flags of an intra frame.
void write_refresh_frame_flags(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    int const ref_frames = sequence.inter.num_ref_frames;
    int const short_bits = ceil_log2(static_cast<uint32_t>(ref_frames));
    bool const short_flags = sequence.inter.enable_short_refresh_frame_flags;
    if (frame.frame_type == FrameType::Key) {
        if (frame.obu_type == ObuType::ClosedLoopKey && sequence.layers.max_mlayer_id == 0) {
            return;
        }
        if (short_flags) {
            writer.put_literal(
                static_cast<uint32_t>(lowest_set_bit(frame.refresh_frame_flags)),
                short_bits
            );
        } else {
            writer.put_literal(frame.refresh_frame_flags, ref_frames);
        }
        return;
    }
    if (short_flags) {
        writer.put_bit(frame.refresh_frame_flags != 0); // has_refresh_frame_flags
        if (frame.refresh_frame_flags != 0) {
            writer.put_literal(
                static_cast<uint32_t>(lowest_set_bit(frame.refresh_frame_flags)),
                short_bits
            );
        }
    } else {
        writer.put_literal(frame.refresh_frame_flags, ref_frames);
    }
}

// AV2 spec 5.18.3.3
void write_screen_content_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (sequence.screen_content.screen_content_tools == SeqForce::PerFrame) {
        writer.put_bit(frame.allow_screen_content_tools);
    }
    if (frame.allow_screen_content_tools
        && sequence.screen_content.integer_mv == SeqForce::PerFrame) {
        writer.put_bit(frame.force_integer_mv);
    }
}

// AV2 spec 5.18.3.4 for an intra frame.
void write_intrabc_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    writer.put_bit(frame.intrabc.has_value());
    if (!frame.intrabc) {
        return;
    }
    IntraBcParams const& intrabc = *frame.intrabc;
    writer.put_bit(intrabc.allow_global);
    if (intrabc.allow_global) {
        writer.put_bit(intrabc.allow_local);
    }
    if (!sequence.inter.allow_frame_max_bvp_drl_bits) {
        return;
    }
    uint32_t const seq_minus_1 = sequence.inter.max_bvp_drl_bits - 1U;
    uint32_t const minus_1 = intrabc.max_bvp_drl_bits - 1U;
    writer.put_bit(minus_1 != seq_minus_1); // change_bvp_drl
    if (minus_1 != seq_minus_1) {
        writer.put_ns(max_ref_bv_stack_size - 2, minus_1 - (minus_1 > seq_minus_1 ? 1U : 0U));
    }
}

void write_uniform_log2(BitWriter& writer, int const value, int const min, int const max) {
    for (int log2 = min; log2 < value; ++log2) {
        writer.put_bit(true);
    }
    if (value < max) {
        writer.put_bit(false);
    }
}

void write_explicit_sizes(
    BitWriter& writer,
    std::span<uint32_t const> const sizes,
    uint32_t const total_sb,
    uint32_t const max_size_sb
) {
    uint32_t start = 0;
    for (uint32_t const size : sizes) {
        writer.put_ns(std::min(total_sb - start, max_size_sb), size - 1);
        start += size;
    }
}

// AV2 spec 5.18.7.2 and 5.18.7.3 without sequence tile info.
void write_tile_info(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    TileLimits const limits = tile_limits(sequence, frame);
    TileInfo const& info = frame.tile_info;
    if (auto const* uniform = std::get_if<UniformTileSpacing>(&info.spacing)) {
        writer.put_bit(true);
        write_uniform_log2(writer, uniform->cols_log2, limits.min_log2_cols, limits.max_log2_cols);
        write_uniform_log2(
            writer,
            uniform->rows_log2,
            min_log2_tile_rows(limits, layout.cols_log2),
            limits.max_log2_rows
        );
    } else {
        auto const& spacing = std::get<ExplicitTileSpacing>(info.spacing);
        writer.put_bit(false);
        write_explicit_sizes(writer, spacing.col_widths_sb, limits.sb_cols, limits.max_width_sb);
        uint32_t const widest = std::ranges::max(spacing.col_widths_sb);
        write_explicit_sizes(
            writer,
            spacing.row_heights_sb,
            limits.sb_rows,
            max_tile_height_sb(limits, widest)
        );
    }
    if (layout.count() > 1) {
        if (context_update_tile_id_signaled(sequence, layout)) {
            writer.put_literal(info.context_update_tile_id, layout.rows_log2 + layout.cols_log2);
        }
        writer.put_literal(info.tile_size_bytes - 1U, 2);
    }
}

// read_delta_q(), AV2 spec 5.18.6.3
void put_delta_q(BitWriter& writer, int8_t const delta_q) {
    writer.put_bit(delta_q != 0);
    if (delta_q != 0) {
        writer.put_su(delta_q, delta_q_bits);
    }
}

// AV2 spec 5.18.6.1
void write_quantization_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    QuantizationParams const& q = frame.quantization;
    writer.put_literal(q.base_q_idx, sequence.bit_depth == BitDepth::Eight ? 8 : 9);
    if (tools.y_dc_delta_q_enabled) {
        put_delta_q(writer, q.delta_q_y_dc);
    }
    if (num_planes(sequence) == 1
        || (!tools.uv_ac_delta_q_enabled && !tools.uv_dc_delta_q_enabled)) {
        return;
    }
    bool const diff_uv_delta = q.delta_q_u_dc != q.delta_q_v_dc || q.delta_q_u_ac != q.delta_q_v_ac;
    if (tools.separate_uv_delta_q) {
        writer.put_bit(diff_uv_delta);
    }
    if (tools.uv_dc_delta_q_enabled) {
        put_delta_q(writer, q.delta_q_u_dc);
    }
    if (tools.uv_ac_delta_q_enabled) {
        put_delta_q(writer, q.delta_q_u_ac);
    }
    if (diff_uv_delta) {
        if (tools.uv_dc_delta_q_enabled) {
            put_delta_q(writer, q.delta_q_v_dc);
        }
        if (tools.uv_ac_delta_q_enabled) {
            put_delta_q(writer, q.delta_q_v_ac);
        }
    }
}

// seg_info(MaxSegments), AV2 spec 5.4.9
void write_seg_info(
    BitWriter& writer,
    SequenceHeader const& sequence,
    SegmentationParams const& seg
) {
    for (int i = 0; i < max_segment_count(sequence); ++i) {
        SegmentFeatures const& features = seg.segments[static_cast<size_t>(i)];
        writer.put_bit(features.alt_q.has_value());
        if (features.alt_q) {
            writer.put_su(*features.alt_q, 1 + alt_q_bits);
        }
        writer.put_bit(features.skip);
        writer.put_bit(features.global_mv);
    }
}

// AV2 spec 5.18.7.1 for an intra frame (DerivedPrimaryRefFrame is PRIMARY_REF_NONE).
void write_segmentation_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    writer.put_bit(frame.segmentation.has_value());
    if (!frame.segmentation) {
        return;
    }
    std::optional<SegmentationInfo> const& seq_info = sequence.segment.seg_info;
    bool reuse = seq_info.has_value();
    if (seq_info && seq_info->allow_seg_info_change) {
        reuse = same_features(seq_info->segments, frame.segmentation->segments);
        writer.put_bit(reuse); // reuse_seg_info
    }
    if (!reuse) {
        write_seg_info(writer, sequence, *frame.segmentation);
    }
}

// AV2 spec 5.18.6.2
void write_qm_params(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    writer.put_bit(frame.qm.has_value());
    if (!frame.qm) {
        return;
    }
    constexpr int qm_level_bits = 4;
    QmParams const& qm = *frame.qm;
    if (frame.segmentation) {
        writer.put_literal(qm.count - 1U, 2);
    }
    for (size_t i = 0; i < qm.count; ++i) {
        QmLevels const& levels = qm.levels[i];
        writer.put_literal(levels.y, qm_level_bits);
        if (num_planes(sequence) == 1) {
            continue;
        }
        bool const same_as_y = levels.u == levels.y && levels.v == levels.y;
        writer.put_bit(same_as_y);
        if (!same_as_y) {
            writer.put_literal(levels.u, qm_level_bits);
            if (sequence.transform_quant_entropy.separate_uv_delta_q) {
                writer.put_literal(levels.v, qm_level_bits);
            }
        }
    }
}

// qm_index of each lossy segment, AV2 spec 5.18.2.
void write_qm_index(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    if (!frame.qm) {
        return;
    }
    int const bits = ceil_log2(frame.qm->count);
    for (int id = 0; id < max_segment_count(sequence); ++id) {
        if (!segment_is_lossless(sequence, frame, id)) {
            writer.put_literal(frame.qm->segment_index[static_cast<size_t>(id)], bits);
        }
    }
}

// allow_tcq and allow_parity_hiding, AV2 spec 5.18.2.
void write_tcq_and_parity_hiding(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    if (!lossless && tools.tcq == TcqMode::PerFrame) {
        writer.put_bit(frame.allow_tcq);
    }
    if (!lossless && tools.enable_parity_hiding && !frame.allow_tcq) {
        writer.put_bit(frame.allow_parity_hiding);
    }
}

// AV2 spec 5.18.5.2 for an intra frame with cur_mfh_id 0.
void write_deblocking_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    DeblockingParams const& df = frame.deblocking;
    writer.put_bit(df.apply[0]);
    writer.put_bit(df.apply[1]);
    if (num_planes(sequence) > 1 && (df.apply[0] || df.apply[1])) {
        writer.put_bit(df.apply[2]);
        writer.put_bit(df.apply[3]);
    }
    int const bits = sequence.filter.df_par_bits;
    int const offset = static_cast<int>(1U << static_cast<unsigned>(bits - 1));
    for (size_t i = 0; i < 4; ++i) {
        if (!df.apply[i]) {
            continue;
        }
        int8_t const inferred = i == 1 ? df.delta_q[0] : int8_t{0};
        writer.put_bit(df.delta_q[i] != inferred); // df_delta_q_present
        if (df.delta_q[i] != inferred) {
            writer.put_literal(static_cast<uint32_t>(df.delta_q[i] + offset), bits);
        }
    }
}

// AV2 spec 5.18.7.9
void write_gdf_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.gdf.has_value());
    }
    if (!frame.gdf) {
        return;
    }
    if (gdf_per_block_signaled(sequence, frame, layout)) {
        writer.put_bit(frame.gdf->per_block);
    }
    writer.put_literal(frame.gdf->pic_qc_idx, 2);
    writer.put_literal(frame.gdf->pic_scale_idx, 2);
}

void put_cdef_strength(BitWriter& writer, CdefStrength const& strength) {
    writer.put_bit(strength.primary == 0); // cdef_*_pri_zero
    if (strength.primary != 0) {
        writer.put_literal(strength.primary, 4);
    }
    writer.put_literal(strength.secondary == 4 ? 3U : strength.secondary, 2);
}

// AV2 spec 5.18.7.10
void write_cdef_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.cdef.has_value());
    }
    if (!frame.cdef) {
        return;
    }
    CdefParams const& cdef = *frame.cdef;
    writer.put_literal(cdef.damping - 3U, 2);
    writer.put_literal(cdef.strength_count - 1U, 3);
    if (sequence.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::Adaptive) {
        writer.put_bit(cdef.on_skip_txfm);
    }
    for (size_t i = 0; i < cdef.strength_count; ++i) {
        put_cdef_strength(writer, cdef.luma[i]);
        if (num_planes(sequence) > 1) {
            put_cdef_strength(writer, cdef.chroma[i]);
        }
    }
}

// --- Frame-level Wiener filters (AV2 spec 5.18.7.11 and 5.20.10.6) -----------------------------

constexpr int match_groups = 3; // the zero and earlier classes, reference frames, PC Wiener
constexpr int frame_filter_slots = 64; // matchIndices are below 64 with PC Wiener filters
constexpr int pc_wiener_translated_taps = 12; // get_translated_pc_wiener is 0 from tap 12 on

// get_translated_pc_wiener without the shuffle: Pc_Wiener_Filters[0][filt][j] for j < 12,
// rounded to WIENER_NS_PREC_BITS (the same precision, so unchanged) and clipped to the luma
// coefficient range. Computed from Filter/restoration_tables.cpp (Bitstream cannot include
// Filter); the frame header oracle compares it with AVM's translate_pcwiener_filters_to_wienerns.
constexpr auto translated_pc_wiener = std::to_array<std::array<int8_t, pc_wiener_translated_taps>>({
    {39, 39, -14, -14, -16, -16, 7, 7, -1, -3, 1, 7},
    {-1, 3, 1, -1, -2, -1, 0, 0, 1, 0, 0, 0},
    {12, 14, -5, -6, -6, 2, 1, -1, 2, -1, 1, 1},
    {39, 23, -7, -6, -12, -7, -2, -3, 3, 2, 2, 1},
    {5, 12, -1, -2, -4, 15, 1, -5, -1, -7, 1, 2},
    {8, 8, -3, -3, -2, -4, 0, 2, 0, 0, 0, 1},
    {5, 7, -2, -3, -2, -3, 1, 1, 0, 0, 0, 1},
    {16, 16, -7, -6, 11, -6, -3, 1, -3, 2, 2, 1},
    {18, 39, -3, -14, 3, -16, -2, 5, -4, 1, 0, 4},
    {16, 4, -6, -1, -1, -6, 0, 1, 0, 2, 1, 0},
    {-7, 11, 7, -3, -2, 11, 0, -5, 0, -3, -1, 1},
    {21, 26, -6, -8, -10, 7, 1, -4, 1, -3, 2, 2},
    {5, 7, -2, -4, -3, -1, 1, 0, 1, 0, 0, 1},
    {14, 15, -6, -5, -4, -4, 1, 1, 0, 0, 1, 1},
    {9, 10, -4, -4, -6, 0, 1, 0, 2, -1, 1, 1},
    {25, 17, -6, -4, -12, -9, 1, 0, 3, 2, 1, 0},
    {13, 13, -4, -5, 3, -7, -2, 1, -1, 2, 1, 1},
    {4, 7, -1, -3, -5, -4, 1, 1, 2, 1, 0, 0},
    {8, 33, 0, -13, -10, 1, 2, -2, 2, -1, 0, 3},
    {-2, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {11, 11, -5, -5, -4, -5, 1, 1, 1, 1, 1, 1},
    {-2, 17, 4, -3, 7, -6, -3, 2, -3, 0, -1, 1},
    {30, 15, -7, 0, -5, -13, 0, 1, -1, 2, 1, 0},
    {33, 26, -8, -4, 7, -12, -4, 0, -5, 0, 2, 2},
    {8, 10, -4, -5, -4, -4, 1, 1, 1, 1, 1, 1},
    {23, 24, -8, -8, -1, -9, -1, 1, -1, 1, 2, 2},
    {18, 39, -5, -10, -11, -9, 5, 3, -2, -1, -1, 3},
    {7, 15, -3, -6, -5, -5, 2, 2, 0, 0, 0, 2},
    {12, 9, -5, -3, -8, -5, 2, 1, 2, 1, 1, 0},
    {11, 8, -4, -1, -5, -6, 1, 1, 0, 1, 1, 0},
    {3, 3, 0, 1, -2, 13, 0, -4, -1, -4, 1, 1},
    {4, 3, 2, 2, -4, 15, 0, -6, 1, -6, 0, 0},
    {13, 16, -7, -5, 15, -3, -3, 2, -6, 1, 1, 1},
    {32, 20, 1, 9, 15, 15, -7, -7, -7, -7, -2, -2},
    {16, 18, -6, -7, -9, -9, 2, 2, 2, 2, 1, 1},
    {10, 11, -3, -3, -7, 8, 1, -3, 2, -4, 1, 1},
    {36, -1, -12, 4, 15, 15, -8, -8, -5, -6, 7, 1},
    {36, 12, -12, -3, -11, 5, 1, -1, 3, -3, 2, 1},
    {1, 1, 0, -1, -2, -3, 0, 1, 1, 1, 0, 0},
    {11, 11, -5, -5, -1, -4, 0, 1, 0, 1, 1, 1},
    {5, 7, -3, -4, -3, -1, 1, 0, 1, 0, 1, 1},
    {8, 14, -3, -4, -4, -8, 1, 3, 0, 1, 0, 1},
    {28, 39, -9, -13, -13, -16, 3, 6, 1, 2, 0, 3},
    {1, 1, 0, -1, -3, -2, 1, 0, 1, 1, 0, 0},
    {17, 17, -5, -1, 2, 5, -1, -2, -3, -4, 1, 1},
    {8, 12, -1, -4, 3, -5, -2, -1, -2, 2, 1, 1},
    {4, 8, -2, -2, -5, -3, 2, 1, 1, 0, 0, 0},
    {-3, 6, 2, -2, 1, -2, 0, 1, -1, 0, -1, 1},
    {5, 6, -1, -2, -4, 4, 0, -2, 1, -2, 1, 1},
    {14, 12, -4, -5, -8, -7, 1, 0, 3, 3, 1, 0},
    {17, 18, -7, -8, -8, -3, 1, 0, 2, 0, 2, 2},
    {39, 18, -14, -3, -5, -14, 1, 1, -1, 4, 3, 0},
    {17, 0, -4, 2, 15, -5, -5, 0, -5, 2, 1, 0},
    {16, 14, -6, -5, -2, -8, 0, 2, -1, 1, 1, 2},
    {39, 2, -10, 8, 15, 15, -8, -8, -7, -8, 6, 1},
    {18, 7, -4, 1, -10, 2, 1, -2, 2, -2, 1, 0},
    {39, 39, -13, -14, -16, -16, 6, 5, 6, 4, 1, 3},
    {24, 22, -7, -5, 15, -6, -5, -2, -6, 0, 2, 2},
    {28, 0, -9, 9, -10, 14, 2, -1, -1, -8, 2, 0},
    {2, 2, -1, -1, -2, -1, 1, 0, 1, 0, 0, 0},
    {-5, 11, 6, -3, 15, -3, -6, 1, -3, 0, -1, 1},
    {39, 32, -9, 3, -6, 12, -1, -5, -6, -8, 2, 1},
    {5, 4, -2, -1, -4, -4, 1, 1, 1, 1, 0, 0},
    {25, 25, -8, -8, -7, -5, 1, 0, 0, 0, 1, 2},
});

// Shuffled_Index (5.20.10.6).
constexpr std::array<uint8_t, frame_filter_slots> shuffled_index{
    16, 7,  58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36, 17, 44,
    32, 34, 4,  24, 52, 31, 37, 11, 33, 19, 35, 6,  22, 53, 63, 25, 41, 47, 1,  59, 0,  28,
    40, 55, 48, 8,  5,  51, 9,  46, 56, 60, 15, 2,  13, 14, 57, 29, 3,  20, 39, 10,
};

// Decode_Num_Filter_Classes; num_filter_classes_idx is the position of NumFilterClasses.
constexpr std::array<uint8_t, 8> decode_num_filter_classes{1, 2, 3, 4, 6, 8, 12, 16};

// The group counts read_wienerns_filter starts from in an intra frame (search_frame_filters
// finds no reference frame filters): NumFilterClasses, 0, and the PC Wiener filters.
std::array<int, match_groups> frame_filter_group_counts(
    SequenceHeader const& sequence,
    int const plane,
    int const num_classes
) {
    auto const& tools = sequence.filter.restoration;
    bool const nopcw = !tools || tools->disable_pc_wiener;
    return {num_classes, 0, plane > 0 || nopcw ? 0 : frame_filter_slots - num_classes};
}

// predict_group: the first group with the highest count.
int predict_group(std::array<int, match_groups> const& counts) {
    int pred = 0;
    for (int i = 1; i < match_groups; ++i) {
        if (counts[static_cast<size_t>(i)] > counts[static_cast<size_t>(pred)]) {
            pred = i;
        }
    }
    return pred;
}

// The group a match index of class c falls in, given the counts at the start
// (frame_filter_group_counts); -1 when class c cannot name it.
int match_group(std::array<int, match_groups> const& counts, int const c, int const match) {
    if (match <= c) {
        return 0;
    }
    if (match < counts[0]) {
        return -1;
    }
    if (match < counts[0] + counts[1]) {
        return 1;
    }
    return match < counts[0] + counts[1] + counts[2] ? 2 : -1;
}

// fill_first_slot_of_bank_with_filter_match: the filter class c is predicted from.
WienerNsCoeffs predicted_frame_filter(WienerNsFrameFilters const& filters, int const match) {
    WienerNsCoeffs coeffs{};
    if (match == 0) {
        return coeffs;
    }
    if (std::cmp_less(match, filters.num_classes)) {
        return filters.classes[static_cast<size_t>(match - 1)].coeffs;
    }
    auto const& pc =
        translated_pc_wiener[shuffled_index[static_cast<size_t>(match - filters.num_classes)]];
    std::ranges::copy(pc, coeffs.begin());
    return coeffs;
}

// decode_subexp (5.18.9.5): v in [0, num_syms).
void put_subexp(BitWriter& writer, int const num_syms, int const k, int const v) {
    int i = 0;
    int mk = 0;
    while (true) {
        int const b2 = i != 0 ? k + i - 1 : k;
        int const a = pow2(b2);
        if (num_syms <= mk + (3 * a)) {
            writer.put_ns(static_cast<uint32_t>(num_syms - mk), static_cast<uint32_t>(v - mk));
            return;
        }
        bool const more = v >= mk + a;
        writer.put_bit(more); // subexp_more_bits
        if (!more) {
            writer.put_literal(static_cast<uint32_t>(v - mk), b2); // subexp_bits
            return;
        }
        ++i;
        mk += a;
    }
}

// decode_signed_subexp_with_ref(low, high, r, k) (5.18.9.3): v in [low, high).
void put_signed_subexp_with_ref(
    BitWriter& writer,
    int const low,
    int const high,
    int const r,
    int const k,
    int const v
) {
    put_subexp(writer, high - low, k, recenter_finite(high - low, r - low, v - low));
}

// read_wienerns_filter(plane, 0, 0, 1): the match indices, merged_param of every class, then
// the coefficients of the classes that are not merged.
void write_frame_filters(
    BitWriter& writer,
    SequenceHeader const& sequence,
    int const plane,
    WienerNsFrameFilters const& filters
) {
    bool const chroma = plane > 0;
    int const num_classes = filters.num_classes;
    std::array<int, match_groups> counts = frame_filter_group_counts(sequence, plane, num_classes);
    std::array<int, match_groups> const base{0, counts[0], counts[0] + counts[1]};
    std::array<int, match_groups> hits{};
    for (int c = 0; c < num_classes; ++c) {
        int const match = filters.classes[static_cast<size_t>(c)].match_index;
        counts[0] = c + 1;
        int pred = predict_group(hits);
        if (c == 0) {
            pred = counts[1] > 2 ? 1 : predict_group(counts);
        }
        int const group =
            match_group(frame_filter_group_counts(sequence, plane, num_classes), c, match);
        int zeros = 0;
        for (int i = 0; i < match_groups; ++i) {
            zeros += i != pred && counts[static_cast<size_t>(i)] == 0 ? 1 : 0;
        }
        if (zeros != 2) {
            writer.put_bit(group != pred); // use_alt_group
        }
        if (group != pred && zeros == 0) {
            writer.put_bit((group > pred ? group - 1 : group) != 0); // group_bit
        }
        auto const g = static_cast<size_t>(group);
        int const n = counts[g];
        if (n > 1) {
            put_signed_subexp_with_ref(writer, base[g], base[g] + n, base[g] + (n / 2), 4, match);
        }
        ++hits[g];
    }
    std::array<bool, wiener_ns_classes> merged{};
    for (int c = 0; c < num_classes; ++c) {
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        merged[static_cast<size_t>(c)] =
            cls.coeffs == predicted_frame_filter(filters, cls.match_index);
        writer.put_bit(merged[static_cast<size_t>(c)]); // merged_param
    }
    for (int c = 0; c < num_classes; ++c) {
        if (merged[static_cast<size_t>(c)]) {
            continue;
        }
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        WienerNsCoeffs const ref = predicted_frame_filter(filters, cls.match_index);
        int const subset = wiener_ns_subset(chroma, cls.coeffs);
        for (int s = 0; s < wiener_ns_subset_count(chroma) - 1; ++s) {
            writer.put_bit(s < subset); // wiener_ns_length
            if (s >= subset) {
                break;
            }
        }
        bool const sym = chroma && subset > 0 && wiener_ns_symmetric(cls.coeffs);
        if (chroma && subset > 0) {
            writer.put_bit(sym); // wiener_ns_uv_sym
        }
        auto const& present = wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
        for (int j = 0; j < wiener_ns_coeff_count(chroma); ++j) {
            auto const at = static_cast<size_t>(j);
            if (present[at] != 0) {
                int const min = wiener_ns_min(chroma, j);
                int const k = wiener_ns_k(chroma, j);
                put_signed_subexp_with_ref(
                    writer,
                    min,
                    min + pow2(k),
                    ref[at],
                    k - 3,
                    cls.coeffs[at]
                );
            }
            if (sym && j >= wiener_ns_short_coeffs) {
                ++j;
            }
        }
    }
}

std::expected<void, std::string_view> validate_frame_filters(
    SequenceHeader const& sequence,
    int const plane,
    WienerNsFrameFilters const& filters
) {
    bool const chroma = plane > 0;
    int const num_classes = filters.num_classes;
    if (chroma ? num_classes != 1
               : !std::ranges::contains(decode_num_filter_classes, filters.num_classes)) {
        return Error{
            "NumFilterClasses is one of Decode_Num_Filter_Classes for luma and 1 for chroma"
        };
    }
    std::array<int, match_groups> const counts =
        frame_filter_group_counts(sequence, plane, num_classes);
    for (int c = 0; c < wiener_ns_classes; ++c) {
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        if (c >= num_classes) {
            if (cls != WienerNsFrameClass{}) {
                return Error{"frame filter classes from NumFilterClasses on are zero"};
            }
            continue;
        }
        if (match_group(counts, c, cls.match_index) < 0) {
            return Error{"a frame filter match index names a filter its class cannot reach"};
        }
        if (!wiener_ns_coeffs_valid(chroma, cls.coeffs)) {
            return Error{"frame filter coefficients lie outside Wiener_Ns_Taps_Min and _K"};
        }
    }
    return {};
}

// lr_luma_use_* and lr_chroma_use_*
void put_restoration_shift(BitWriter& writer, SequenceHeader const& sequence, uint8_t const shift) {
    int const sb_mi_log2 = frame_sb_mi_log2(sequence);
    writer.put_bit(shift == 1); // use_half_size
    if (shift == 1 || sb_mi_log2 == 6) {
        return;
    }
    writer.put_bit(shift == 0); // use_max_size
    if (shift == 0 || sb_mi_log2 == 5) {
        return;
    }
    writer.put_bit(shift == 2); // use_quarter_size
}

// AV2 spec 5.18.7.11 for an intra frame: numRefFrames is 0, so temporal_pred_flag is 0.
void write_lr_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    LoopRestorationTools const& disable,
    FrameHeader const& frame
) {
    RestorationParams const& lr = frame.restoration;
    for (int plane = 0; plane < num_planes(sequence); ++plane) {
        RestorationTools const tools = restoration_tools(disable, plane);
        auto const p = static_cast<size_t>(plane);
        RestorationType const type = lr.types[p];
        writer.put_ns(static_cast<uint32_t>(tools.count), restoration_index(tools, type));
        if (type == RestorationType::WienerNonsep || type == RestorationType::Switchable) {
            writer.put_bit(lr.frame_filters[p].has_value()); // frame_filters_on
        }
        if (auto const& filters = lr.frame_filters[p]; plane == 0 && filters) {
            auto const index = std::ranges::find(decode_num_filter_classes, filters->num_classes)
                               - decode_num_filter_classes.begin();
            writer.put_literal(static_cast<uint32_t>(index), 3); // num_filter_classes_idx
        }
    }
    if (plane_uses_restoration(frame, 0, 0)) {
        put_restoration_shift(writer, sequence, lr.luma_unit_shift);
    }
    if (plane_uses_restoration(frame, 1, 2)) {
        put_restoration_shift(writer, sequence, lr.chroma_unit_shift);
    }
    for (int plane = 0; plane < num_planes(sequence); ++plane) {
        if (std::optional<WienerNsFrameFilters> const& filters =
                lr.frame_filters[static_cast<size_t>(plane)]) {
            write_frame_filters(writer, sequence, plane, *filters);
        }
    }
}

void write_ccso_plane(BitWriter& writer, CcsoPlaneParams const& params) {
    writer.put_bit(params.bo_only);
    writer.put_literal(params.scale_idx, 2);
    if (!params.bo_only) {
        writer.put_literal(params.quant_idx, 2);
        writer.put_literal(params.ext_filter, 3);
        if (ccso_edge_clf_signaled(params)) {
            writer.put_bit(params.edge_clf);
        }
    }
    writer.put_literal(params.max_band_log2, params.bo_only ? 3 : 2);
    for (size_t i = 0; std::cmp_less(i, ccso_offset_count(params)); ++i) {
        // tu(7): the index in unary, without the terminating zero at the maximum.
        uint8_t const index = params.offset_idx[i];
        for (uint8_t k = 0; k < ccso_offset_idx_max; ++k) {
            writer.put_bit(index != k);
            if (index == k) {
                break;
            }
        }
    }
}

// AV2 spec 5.18.7.12 for an intra frame (no reuse).
void write_ccso_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.ccso.has_value());
    }
    if (!frame.ccso) {
        return;
    }
    for (size_t plane = 0; std::cmp_less(plane, num_planes(sequence)); ++plane) {
        std::optional<CcsoPlaneParams> const& params = frame.ccso->planes[plane];
        writer.put_bit(params.has_value());
        if (params) {
            write_ccso_plane(writer, *params);
        }
    }
}

bool film_grain_signaled(SequenceHeader const& sequence, FrameHeader const& frame) {
    return sequence.film_grain_params_present && (frame.immediate_output || frame.implicit_output);
}

// AV2 spec 5.18.10.1
void write_film_grain_config(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!film_grain_signaled(sequence, frame)) {
        return;
    }
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.film_grain.has_value());
    }
    if (frame.film_grain) {
        writer.put_literal(frame.film_grain->model_id, 3);
        writer.put_literal(frame.film_grain->grain_seed, 16);
    }
}

// The filter syntax of AV2 spec 5.18.2, from deblocking_filter_params() to ccso_params().
void write_filter_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless
) {
    if (lossless) {
        return;
    }
    FilterTools const& tools = sequence.filter;
    write_deblocking_params(writer, sequence, frame);
    if (tools.enable_gdf) {
        write_gdf_params(writer, sequence, frame, layout);
    }
    if (tools.enable_cdef) {
        write_cdef_params(writer, sequence, frame);
    }
    if (tools.restoration) {
        write_lr_params(writer, sequence, *tools.restoration, frame);
    }
    if (tools.enable_ccso) {
        write_ccso_params(writer, sequence, frame);
    }
}

// --- Validation --------------------------------------------------------------------------------

std::expected<void, std::string_view> validate_frame_type(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (is_key_obu(frame.obu_type)) {
        if (frame.frame_type != FrameType::Key) {
            return Error{"a key OBU carries a KEY_FRAME"};
        }
    } else if (is_tile_group_obu(frame.obu_type)) {
        if (frame.frame_type != FrameType::IntraOnly) {
            return Error{"only INTRA_ONLY_FRAME is ported for tile group OBUs"};
        }
    } else {
        return Error{"the OBU type does not carry a ported frame header"};
    }
    if (sequence.single_picture_header && frame.obu_type != ObuType::ClosedLoopKey) {
        return Error{"a single picture header frame is a closed loop key"};
    }
    if (sequence.layers.still_picture
        && (frame.frame_type != FrameType::Key || !frame.immediate_output)) {
        return Error{"still pictures are shown key frames"};
    }
    int const lt_bits = sequence.inter.long_term_frame_id_bits;
    uint32_t const lt_limit = (1U << static_cast<unsigned>(lt_bits)) - 1;
    if (frame.long_term_id
        && (frame.frame_type != FrameType::Key || *frame.long_term_id >= lt_limit)) {
        return Error{"LongTermId is -1 except for key frames, below 2^long_term_frame_id_bits - 1"};
    }
    bool const lists_ids = frame.obu_type == ObuType::OpenLoopKey && lt_bits != 0;
    if ((!lists_ids && !frame.ref_long_term_ids.empty())
        || std::cmp_greater(frame.ref_long_term_ids.size(), max_long_term_refs)
        || std::ranges::any_of(frame.ref_long_term_ids, [&](uint8_t const id) {
               return id >= lt_limit;
           })) {
        return Error{"ref_long_term_id is read for open loop keys, at most 7, below 2^bits - 1"};
    }
    return {};
}

std::expected<void, std::string_view> validate_output_and_refresh(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    bool const sph = sequence.single_picture_header;
    if ((sph && !frame.immediate_output)
        || (frame.obu_type == ObuType::OpenLoopKey && frame.immediate_output)) {
        return Error{
            "immediate_output_frame is inferred: 1 for single pictures, 0 for open loop keys"
        };
    }
    if (frame.implicit_output
        && (frame.immediate_output || sequence.layers.monotonic_output_order || sph)) {
        return Error{"implicit_output_frame is 0 unless read"};
    }
    if (frame.order_hint >= (uint64_t{1} << sequence.inter.order_hint_bits)) {
        return Error{"order_hint must fit OrderHintBits"};
    }
    int const ref_frames = sequence.inter.num_ref_frames;
    uint32_t const all_frames = (1U << static_cast<unsigned>(ref_frames)) - 1;
    uint32_t const flags = frame.refresh_frame_flags;
    if ((flags & ~all_frames) != 0) {
        return Error{"refresh_frame_flags beyond NumRefFrames"};
    }
    bool const refresh_all =
        frame.obu_type == ObuType::ClosedLoopKey && sequence.layers.max_mlayer_id == 0;
    if (refresh_all && flags != all_frames) {
        return Error{"a closed loop key with one embedded layer refreshes every frame"};
    }
    bool const short_flags = sequence.inter.enable_short_refresh_frame_flags && !refresh_all;
    bool const zero_allowed = frame.frame_type == FrameType::IntraOnly;
    if (short_flags && std::popcount(flags) != 1 && (!zero_allowed || flags != 0)) {
        return Error{"short refresh frame flags refresh exactly one frame (or none, intra only)"};
    }
    if (frame.frame_type == FrameType::IntraOnly && ref_frames > 1 && flags == all_frames) {
        return Error{"an intra only frame cannot refresh every frame"};
    }
    if (!frame.immediate_output && flags == 0) {
        return Error{"a frame that is not output immediately must refresh a frame"};
    }
    return {};
}

std::expected<void, std::string_view> validate_frame_size(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (frame.frame_width < 1 || frame.frame_height < 1
        || frame.frame_width > sequence.max_frame_width
        || frame.frame_height > sequence.max_frame_height) {
        return Error{"frame size must be in [1, maximum frame size]"};
    }
    if (sequence.single_picture_header && frame_size_override(sequence, frame)) {
        return Error{"a single picture header frame has the maximum size"};
    }
    if (sequence.cropping_window) {
        CroppingWindow const& crop = *sequence.cropping_window;
        uint64_t const w = frame.frame_width;
        uint64_t const h = frame.frame_height;
        uint64_t const left = (crop.left * w) / sequence.max_frame_width;
        uint64_t const right = w - ((crop.right * w) / sequence.max_frame_width);
        uint64_t const top = (crop.top * h) / sequence.max_frame_height;
        uint64_t const bottom = h - ((crop.bottom * h) / sequence.max_frame_height);
        if (right <= left || bottom <= top) {
            return Error{"CropWidth and CropHeight must be greater than 0"};
        }
        bool const mono = sequence.chroma_format == ChromaFormat::Yuv400;
        bool const odd_left = max_chroma_subsampling(sequence) == 1 && (left & 1U) != 0;
        bool const odd_top = subsampling_y(sequence) == 1 && (top & 1U) != 0;
        if (!mono && (odd_left || odd_top)) {
            return Error{"CropLeft and CropTop must be multiples of the chroma subsampling"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_screen_content_and_intrabc(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    SeqForce const scc = sequence.screen_content.screen_content_tools;
    if (scc != SeqForce::PerFrame && frame.allow_screen_content_tools != (scc == SeqForce::On)) {
        return Error{"allow_screen_content_tools is inferred from seq_force_screen_content_tools"};
    }
    SeqForce const imv = sequence.screen_content.integer_mv;
    bool const inferred_imv = frame.allow_screen_content_tools && imv == SeqForce::On;
    bool const imv_read = frame.allow_screen_content_tools && imv == SeqForce::PerFrame;
    if (!imv_read && frame.force_integer_mv != inferred_imv) {
        return Error{"force_integer_mv is inferred unless read"};
    }
    if (!frame.intrabc) {
        return {};
    }
    IntraBcParams const& intrabc = *frame.intrabc;
    if (!intrabc.allow_global && !intrabc.allow_local) {
        return Error{"allow_local_intrabc is inferred as 1 without allow_global_intrabc"};
    }
    if (intrabc.max_bvp_drl_bits < 1 || intrabc.max_bvp_drl_bits > 3) {
        return Error{"max_bvp_drl_bits_minus_1 is in [0, 2]"};
    }
    if (!sequence.inter.allow_frame_max_bvp_drl_bits
        && intrabc.max_bvp_drl_bits != sequence.inter.max_bvp_drl_bits) {
        return Error{"max_bvp_drl_bits is the sequence value without allow_frame_max_bvp_drl_bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_tile_info(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    TileInfo const& info = frame.tile_info;
    bool const id_signaled = context_update_tile_id_signaled(sequence, layout);
    if (std::cmp_greater_equal(info.context_update_tile_id, layout.count())
        || (!id_signaled && info.context_update_tile_id != 0)) {
        return Error{"context_update_tile_id must be below the tile count, 0 unless read"};
    }
    if (info.tile_size_bytes < 1 || info.tile_size_bytes > 4) {
        return Error{"tile_size_bytes_minus_1 is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_quantization(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    QuantizationParams const& q = frame.quantization;
    if (q.base_q_idx >= (sequence.bit_depth == BitDepth::Eight ? 256U : 512U)) {
        return Error{"base_q_idx is f(8) at 8 bits and f(9) at 10 bits"};
    }
    auto const in_range = [](int8_t const v) {
        return v >= -max_delta_q - 1 && v <= max_delta_q;
    };
    if (!in_range(q.delta_q_y_dc) || !in_range(q.delta_q_u_dc) || !in_range(q.delta_q_u_ac)
        || !in_range(q.delta_q_v_dc) || !in_range(q.delta_q_v_ac)) {
        return Error{"delta q is su(7)"};
    }
    if (!tools.y_dc_delta_q_enabled && q.delta_q_y_dc != 0) {
        return Error{"DeltaQYDc is 0 without y_dc_delta_q_enabled"};
    }
    bool const mono = num_planes(sequence) == 1;
    auto const dc_ok = [&](int8_t const dc, int8_t const ac) {
        if (mono) {
            return dc == 0;
        }
        if (tools.equal_ac_dc_q) {
            return dc == ac;
        }
        return tools.uv_dc_delta_q_enabled || dc == 0;
    };
    auto const ac_ok = [&](int8_t const ac) {
        return (!mono && tools.uv_ac_delta_q_enabled) || ac == 0;
    };
    if (!dc_ok(q.delta_q_u_dc, q.delta_q_u_ac) || !dc_ok(q.delta_q_v_dc, q.delta_q_v_ac)
        || !ac_ok(q.delta_q_u_ac) || !ac_ok(q.delta_q_v_ac)) {
        return Error{"chroma delta q values the syntax does not carry hold their inferred value"};
    }
    if (!tools.separate_uv_delta_q
        && (q.delta_q_v_dc != q.delta_q_u_dc || q.delta_q_v_ac != q.delta_q_u_ac)) {
        return Error{"V delta q equals U without separate_uv_delta_q"};
    }
    if (frame.delta_q_res && (q.base_q_idx == 0 || *frame.delta_q_res > 3)) {
        return Error{"delta_q_present needs base_q_idx > 0; delta_q_res is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_segmentation(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!frame.segmentation) {
        return {};
    }
    SegmentationParams const& seg = *frame.segmentation;
    if (!seg.update_map || seg.temporal_update) {
        return Error{"intra frames infer segmentation_update_map 1 and no temporal update"};
    }
    for (int i = 0; i < max_segments; ++i) {
        SegmentFeatures const& features = seg.segments[static_cast<size_t>(i)];
        if (i >= max_segment_count(sequence)
            && (features.alt_q || features.skip || features.global_mv)) {
            return Error{"segment features beyond MaxSegments"};
        }
        if (features.alt_q
            && (*features.alt_q < -max_segment_alt_q || *features.alt_q > max_segment_alt_q)) {
            return Error{"SEG_LVL_ALT_Q value beyond Segmentation_Feature_Max"};
        }
    }
    std::optional<SegmentationInfo> const& seq_info = sequence.segment.seg_info;
    if (seq_info && !seq_info->allow_seg_info_change
        && !same_features(seq_info->segments, seg.segments)) {
        return Error{
            "without seq_allow_seg_info_change the frame reuses the sequence segment info"
        };
    }
    return {};
}

std::expected<void, std::string_view> validate_qm(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!frame.qm) {
        return {};
    }
    QmParams const& qm = *frame.qm;
    if (qm.count < 1 || qm.count > max_qm_count || (!frame.segmentation && qm.count != 1)) {
        return Error{"pic_qm_num_minus_1 is 2 bits, and 0 without segmentation"};
    }
    for (size_t i = 0; i < max_qm_count; ++i) {
        QmLevels const& levels = qm.levels[i];
        if (i >= qm.count) {
            if (levels != QmLevels{}) {
                return Error{"quantizer matrix levels beyond pic_qm_num are 0"};
            }
            continue;
        }
        if (levels.y > 15 || levels.u > 15 || levels.v > 15) {
            return Error{"qm levels are 4 bits"};
        }
        if (num_planes(sequence) == 1 && (levels.u != levels.y || levels.v != levels.y)) {
            return Error{"monochrome qm_u and qm_v hold qm_y"};
        }
        bool const same_as_y = levels.u == levels.y && levels.v == levels.y;
        if (!same_as_y && !sequence.transform_quant_entropy.separate_uv_delta_q
            && levels.v != levels.u) {
            return Error{"qm_v equals qm_u without separate_uv_delta_q"};
        }
    }
    for (int id = 0; id < max_segments; ++id) {
        uint8_t const index = qm.segment_index[static_cast<size_t>(id)];
        bool const read =
            id < max_segment_count(sequence) && !segment_is_lossless(sequence, frame, id);
        if (index >= qm.count || (!read && index != 0)) {
            return Error{"qm_index must be below pic_qm_num, 0 where it is not read"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_tcq_parity_tx(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    bool const tcq_inferred = !lossless && tools.tcq == TcqMode::Enabled;
    if ((lossless || tools.tcq != TcqMode::PerFrame) && frame.allow_tcq != tcq_inferred) {
        return Error{"allow_tcq is inferred unless chosen per frame"};
    }
    if ((lossless || !tools.enable_parity_hiding || frame.allow_tcq) && frame.allow_parity_hiding) {
        return Error{"allow_parity_hiding is 0 unless read"};
    }
    if ((frame.tx_mode == TxMode::Only4x4) != lossless) {
        return Error{"TxMode is ONLY_4X4 exactly for coded lossless frames"};
    }
    if (frame.reduced_tx_set > 3) {
        return Error{"reduced_tx_set is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_deblocking(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    DeblockingParams const& df = frame.deblocking;
    bool const chroma_read = !lossless && num_planes(sequence) > 1 && (df.apply[0] || df.apply[1]);
    if ((lossless && (df.apply[0] || df.apply[1]))
        || (!chroma_read && (df.apply[2] || df.apply[3]))) {
        return Error{"apply_deblocking_filter is 0 unless read"};
    }
    int const half = static_cast<int>(1U << static_cast<unsigned>(sequence.filter.df_par_bits - 1));
    for (size_t i = 0; i < 4; ++i) {
        if (!df.apply[i] && df.delta_q[i] != 0) {
            return Error{"DfDeltaQ is 0 for a plane without deblocking"};
        }
        if (df.delta_q[i] < -half || df.delta_q[i] >= half) {
            return Error{"DfDeltaQ must fit df_par_bits"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_gdf_cdef(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless
) {
    bool const sph = sequence.single_picture_header;
    bool const gdf_read = !lossless && sequence.filter.enable_gdf;
    if ((!gdf_read && frame.gdf) || (gdf_read && sph && !frame.gdf)) {
        return Error{"gdf_frame_enable is 0 without GDF and 1 for single pictures"};
    }
    if (frame.gdf) {
        GdfParams const& gdf = *frame.gdf;
        if (gdf.pic_qc_idx > 3 || gdf.pic_scale_idx > 3) {
            return Error{"gdf_pic_qc_idx and gdf_pic_scale_idx are 2 bits"};
        }
        if (gdf.per_block && !gdf_per_block_signaled(sequence, frame, layout)) {
            return Error{"gdf_per_block is 0 unless read"};
        }
    }
    bool const cdef_read = !lossless && sequence.filter.enable_cdef;
    if ((!cdef_read && frame.cdef) || (cdef_read && sph && !frame.cdef)) {
        return Error{"cdef_frame_enable is 0 without CDEF and 1 for single pictures"};
    }
    if (!frame.cdef) {
        return {};
    }
    CdefParams const& cdef = *frame.cdef;
    if (cdef.damping < 3 || cdef.damping > 6 || cdef.strength_count < 1
        || cdef.strength_count > max_cdef_strengths) {
        return Error{"cdef_damping_minus_3 and cdef_strengths_minus_1 out of range"};
    }
    CdefOnSkipTxfm const on_skip = sequence.filter.cdef_on_skip_txfm;
    if (on_skip != CdefOnSkipTxfm::Adaptive
        && cdef.on_skip_txfm != (on_skip == CdefOnSkipTxfm::AlwaysOn)) {
        return Error{"cdef_on_skip_txfm_frame_enable is inferred unless adaptive"};
    }
    for (size_t i = 0; i < max_cdef_strengths; ++i) {
        for (CdefStrength const& s : {cdef.luma[i], cdef.chroma[i]}) {
            if (s.primary > 15 || s.secondary == 3 || s.secondary > 4) {
                return Error{"CDEF primary strength is 0..15, secondary 0, 1, 2 or 4"};
            }
        }
        bool const chroma_unused = i >= cdef.strength_count || num_planes(sequence) == 1;
        if ((i >= cdef.strength_count && cdef.luma[i] != CdefStrength{})
            || (chroma_unused && cdef.chroma[i] != CdefStrength{})) {
            return Error{"CDEF strengths that are not read are 0"};
        }
    }
    return {};
}

// check_ru_size() of 6.17.7.7: restoration units do not cross inner tile boundaries.
bool restoration_units_fit_tiles(FrameHeader const& frame, TileLayout const& layout) {
    uint32_t const luma = restoration_tilesize_max >> frame.restoration.luma_unit_shift;
    uint32_t const chroma = restoration_tilesize_max >> frame.restoration.chroma_unit_shift;
    uint32_t const ru = std::max(luma, chroma);
    for (size_t i = 0; std::cmp_less(i + 1, layout.cols); ++i) {
        if (((layout.mi_col_starts[i + 1] - layout.mi_col_starts[i]) * mi_size) % ru != 0) {
            return false;
        }
    }
    for (size_t i = 0; std::cmp_less(i + 1, layout.rows); ++i) {
        if (((layout.mi_row_starts[i + 1] - layout.mi_row_starts[i]) * mi_size) % ru != 0) {
            return false;
        }
    }
    return true;
}

std::expected<void, std::string_view> validate_restoration(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless
) {
    RestorationParams const& lr = frame.restoration;
    bool const read = !lossless && sequence.filter.restoration.has_value();
    for (int plane = 0; plane < 3; ++plane) {
        RestorationType const type = lr.types[static_cast<size_t>(plane)];
        if (!read || plane >= num_planes(sequence)) {
            if (type != RestorationType::None) {
                return Error{"FrameRestorationType is RESTORE_NONE unless read"};
            }
            continue;
        }
        if (!restoration_allowed(restoration_tools(*sequence.filter.restoration, plane), type)) {
            return Error{"FrameRestorationType is a tool lr_tools_disable leaves on"};
        }
    }
    for (int plane = 0; plane < 3; ++plane) {
        std::optional<WienerNsFrameFilters> const& filters =
            lr.frame_filters[static_cast<size_t>(plane)];
        if (!filters) {
            continue;
        }
        RestorationType const type = lr.types[static_cast<size_t>(plane)];
        if (type != RestorationType::WienerNonsep && type != RestorationType::Switchable) {
            return Error{"frame_filters_on only for a plane of type WienerNonsep or Switchable"};
        }
        if (auto const valid = validate_frame_filters(sequence, plane, *filters); !valid) {
            return valid;
        }
    }
    bool const luma = plane_uses_restoration(frame, 0, 0);
    bool const chroma = plane_uses_restoration(frame, 1, 2);
    if ((!luma && lr.luma_unit_shift != 3) || (!chroma && lr.chroma_unit_shift != 3)) {
        return Error{"a restoration size shift is 3 when no plane of its kind uses restoration"};
    }
    if ((luma && !restoration_shift_allowed(sequence, lr.luma_unit_shift))
        || (chroma && !restoration_shift_allowed(sequence, lr.chroma_unit_shift))) {
        return Error{"restoration unit size not expressible for this superblock size"};
    }
    uint32_t const chroma_size =
        (restoration_tilesize_max >> static_cast<unsigned>(max_chroma_subsampling(sequence)))
        >> lr.chroma_unit_shift;
    if (chroma && chroma_size < (64U >> static_cast<unsigned>(subsampling_y(sequence)))) {
        return Error{"chroma restoration units must be at least 64 >> SubsamplingY"};
    }
    // check_ru_size belongs to lr_params(), which a frame without restoration does not read.
    if (read && !restoration_units_fit_tiles(frame, layout)) {
        return Error{"restoration units must not cross inner tile boundaries"};
    }
    return {};
}

std::expected<void, std::string_view> validate_ccso_plane(CcsoPlaneParams const& p) {
    if (p.scale_idx > 3 || p.quant_idx > 3 || p.ext_filter > 6) {
        return Error{"ccso_scale_idx, ccso_quant_idx or ccso_ext_filter out of range"};
    }
    if (p.bo_only && (p.quant_idx != 0 || p.ext_filter != 0 || p.edge_clf)) {
        return Error{"band offset only infers ccso_quant_idx, ccso_ext_filter and ccso_edge_clf 0"};
    }
    if (p.edge_clf && !ccso_edge_clf_signaled(p)) {
        return Error{"ccso_edge_clf is 0 for a zero quantizer step"};
    }
    // ccso_max_band_log2 is f(3) with band offset only and f(2) otherwise.
    if (p.max_band_log2 > (p.bo_only ? ccso_max_band_log2 : 3)) {
        return Error{"ccso_max_band_log2 out of range"};
    }
    for (size_t i = 0; i < p.offset_idx.size(); ++i) {
        if (p.offset_idx[i] > ccso_offset_idx_max
            || (std::cmp_greater_equal(i, ccso_offset_count(p)) && p.offset_idx[i] != 0)) {
            return Error{"ccso_offset_idx is tu(7), 0 beyond the coded offsets"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_ccso_and_film_grain(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    bool const sph = sequence.single_picture_header;
    bool const ccso_read = !lossless && sequence.filter.enable_ccso;
    if ((!ccso_read && frame.ccso) || (ccso_read && sph && !frame.ccso)) {
        return Error{"ccso_frame_flag is 0 without CCSO and 1 for single pictures"};
    }
    if (frame.ccso) {
        for (int plane = 0; plane < 3; ++plane) {
            std::optional<CcsoPlaneParams> const& params =
                frame.ccso->planes[static_cast<size_t>(plane)];
            if (!params) {
                continue;
            }
            if (plane >= num_planes(sequence)) {
                return Error{"ccso_planes beyond NumPlanes"};
            }
            if (auto const ok = validate_ccso_plane(*params); !ok) {
                return ok;
            }
        }
    }
    bool const grain_read = film_grain_signaled(sequence, frame);
    if ((!grain_read && frame.film_grain) || (grain_read && sph && !frame.film_grain)) {
        return Error{"apply_grain is 0 unless read, and 1 for single pictures"};
    }
    if (frame.film_grain && frame.film_grain->model_id > 7) {
        return Error{"fgm_id is 3 bits"};
    }
    return {};
}

} // namespace

// AV2 spec 6.17 (frame header semantics)
std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    auto const layout = tile_layout(sequence, frame);
    auto const header_ok = validate_frame_type(sequence, frame)
                               .and_then([&] {
                                   return validate_output_and_refresh(sequence, frame);
                               })
                               .and_then([&] {
                                   return validate_frame_size(sequence, frame);
                               })
                               .and_then([&] {
                                   return validate_screen_content_and_intrabc(sequence, frame);
                               })
                               .and_then([&] -> std::expected<void, std::string_view> {
                                   if (!layout) {
                                       return Error{layout.error()};
                                   }
                                   return validate_tile_info(sequence, frame, *layout);
                               })
                               .and_then([&] {
                                   return validate_quantization(sequence, frame);
                               })
                               .and_then([&] {
                                   return validate_segmentation(sequence, frame);
                               });
    if (!header_ok) {
        return header_ok;
    }
    bool const lossless = coded_lossless(sequence, frame);
    return validate_qm(sequence, frame)
        .and_then([&] {
            return validate_tcq_parity_tx(sequence, frame, lossless);
        })
        .and_then([&] {
            return validate_deblocking(sequence, frame, lossless);
        })
        .and_then([&] {
            return validate_gdf_cdef(sequence, frame, *layout, lossless);
        })
        .and_then([&] {
            return validate_restoration(sequence, frame, *layout, lossless);
        })
        .and_then([&] {
            return validate_ccso_and_film_grain(sequence, frame, lossless);
        });
}

// AV2 spec 5.18.2, the intra frame path with cur_mfh_id 0.
void write_frame_header(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TileLayout const layout = *tile_layout(sequence, frame);
    bool const lossless = coded_lossless(sequence, frame);
    writer.put_uvlc(0); // cur_mfh_id
    writer.put_uvlc(sequence.seq_header_id); // seq_header_id_in_frame_header
    write_frame_type_and_order(writer, sequence, frame);
    write_refresh_frame_flags(writer, sequence, frame);
    if (frame_size_override(sequence, frame)) {
        writer.put_literal(frame.frame_width - 1, sequence.frame_width_bits);
        writer.put_literal(frame.frame_height - 1, sequence.frame_height_bits);
    }
    write_screen_content_params(writer, sequence, frame);
    write_intrabc_params(writer, sequence, frame);
    writer.put_bit(frame.disable_cdf_update);
    write_tile_info(writer, sequence, frame, layout);
    write_quantization_params(writer, sequence, frame);
    write_segmentation_params(writer, sequence, frame);
    write_qm_params(writer, sequence, frame);
    if (frame.quantization.base_q_idx > 0) {
        writer.put_bit(frame.delta_q_res.has_value()); // delta_q_present
        if (frame.delta_q_res) {
            writer.put_literal(*frame.delta_q_res, 2);
        }
    }
    write_qm_index(writer, sequence, frame);
    write_tcq_and_parity_hiding(writer, sequence, frame, lossless);
    write_filter_params(writer, sequence, frame, layout, lossless);
    if (!lossless) {
        writer.put_bit(frame.tx_mode == TxMode::Select); // tx_mode_select
    }
    writer.put_literal(frame.reduced_tx_set, 2);
    write_film_grain_config(writer, sequence, frame);
}

void write_frame_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    FrameLayerIds const layers,
    std::span<uint8_t const> const tile_group_payload
) {
    BitWriter header;
    header.put_bit(true); // is_first_tile_group
    write_frame_header(header, sequence, frame);
    if (tile_layout(sequence, frame)->count() > 1) {
        header.put_bit(false); // tile_start_and_end_present_flag
    }
    header.put_byte_alignment();
    std::vector<uint8_t> payload(header.bytes().begin(), header.bytes().end());
    payload.insert(payload.end(), tile_group_payload.begin(), tile_group_payload.end());
    ObuHeader const obu_header{
        .type = frame.obu_type,
        .tlayer_id = layers.tlayer_id,
        .mlayer_id = layers.mlayer_id,
        .xlayer_id = layers.xlayer_id,
    };
    write_obu(out, obu_header, payload);
}

} // namespace nyav2
