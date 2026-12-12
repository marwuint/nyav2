#include "Codec/stream_headers.hpp"

#include "Bitstream/obu.hpp"
#include "Codec/candidate_policy.hpp"
#include "Codec/frame_quantization.hpp"
#include "Codec/segmentation.hpp"
#include "Codec/tip_prediction.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] Profile profile_of(ChromaFormat format) {
    switch (format) {
    case ChromaFormat::Yuv422:
        return Profile::Main422Ip1;
    case ChromaFormat::Yuv444:
        return Profile::Main444Ip1;
    case ChromaFormat::Yuv400:
    case ChromaFormat::Yuv420:
        break;
    }
    return Profile::Main420Ip0;
}

[[nodiscard]] SuperblockSize superblock_size_of(BlockSize size) {
    switch (size) {
    case BlockSize::Block64x64:
        return SuperblockSize::Sb64;
    case BlockSize::Block256x256:
        return SuperblockSize::Sb256;
    default:
        break;
    }
    return SuperblockSize::Sb128;
}

// Bits of max_frame_width_minus_1 or max_frame_height_minus_1 (at least 1).
[[nodiscard]] uint8_t size_bits(int size) {
    return static_cast<uint8_t>(std::max(1, std::bit_width(static_cast<unsigned>(size - 1))));
}

// The tiles of `sequence` as explicit sizes in superblocks (AV2 spec 5.18.7.3). Tiles are
// stored row by row, so the first row gives the column widths and the first column the row
// heights.
[[nodiscard]] ExplicitTileSpacing explicit_tiles(SequenceControl const& sequence) {
    ExplicitTileSpacing spacing;
    for (TileRect const& tile : sequence.tiles) {
        if (tile.sb_row_begin == 0) {
            spacing.col_widths_sb.push_back(
                static_cast<uint32_t>(tile.sb_col_end - tile.sb_col_begin)
            );
        }
        if (tile.sb_col_begin == 0) {
            spacing.row_heights_sb.push_back(
                static_cast<uint32_t>(tile.sb_row_end - tile.sb_row_begin)
            );
        }
    }
    return spacing;
}

} // namespace

SequenceHeader make_sequence_header(
    SequenceControl const& sequence,
    bool screen_sequence,
    CflFilter selected,
    IntraEdges selected_edges
) {
    IntraEdges const edges = sequence.intra_edges.value_or(selected_edges);
    SequenceHeader header;
    header.profile = profile_of(sequence.format);
    header.chroma_format = sequence.format;
    header.bit_depth = sequence.bit_depth;
    header.frame_width_bits = size_bits(sequence.width);
    header.frame_height_bits = size_bits(sequence.height);
    header.max_frame_width = static_cast<uint32_t>(sequence.width);
    header.max_frame_height = static_cast<uint32_t>(sequence.height);
    header.partition = {
        .sb_size = superblock_size_of(sequence.sequence_superblock_size),
        .enable_sdp = sequence.sdp != 0,
        .enable_extended_sdp = sequence.sdp >= 2,
        .enable_ext_partitions = sequence.ext_partitions,
        .enable_uneven_4way_partitions = sequence.uneven_4way_partitions,
        .max_pb_aspect_ratio = MaxPbAspectRatio::Eight,
    };
    header.intra = {
        .enable_dip = sequence.intra_tools.dip,
        .enable_intra_edge_filter = edges.filter,
        .enable_mrls = sequence.intra_tools.mrls,
        .enable_cfl_intra = sequence.intra_tools.cfl,
        .cfl_ds_filter_index = std::to_underlying(sequence.cfl_filter.value_or(selected)),
        .enable_mhccp = sequence.intra_tools.mhccp,
        .enable_ibp = edges.ibp,
    };
    if (sequence.lookahead_tools.aq_segments != AqSegments::Off) {
        header.segment.seg_info = aq_segment_table();
    }
    header.screen_content = {
        .screen_content_tools = screen_sequence ? SeqForce::PerFrame : SeqForce::Off,
        .integer_mv = SeqForce::PerFrame,
    };
    TransformQuantEntropyTools& tools = header.transform_quant_entropy;
    set_offset_flags(tools, sequence.decisions.offsets);
    // AV2 spec 5.4.8: enabling FSC implies intra IDTX.
    tools.enable_fsc = screen_sequence && sequence.fsc;
    tools.enable_idtx_intra = tools.enable_fsc;
    tools.enable_intra_ist = sequence.intra_tools.ist;
    tools.enable_inter_ist = sequence.enable_inter_ist;
    // Without the tool mode decision codes chroma with DCT_DCT only. A monochrome sequence
    // infers the flag 0.
    tools.enable_chroma_dctonly =
        sequence.format != ChromaFormat::Yuv400 && !sequence.derived_tools.chroma_tx_types;
    tools.enable_inter_ddt = sequence.enable_inter_ddt;
    tools.reduced_tx_part_set = false;
    tools.enable_cctx = sequence.enable_cctx;
    CoefficientTool const coefficient_tool = sequence.decisions.coefficient_tool;
    tools.tcq = coefficient_tool == CoefficientTool::Tcq ? TcqMode::Enabled : TcqMode::Disabled;
    tools.enable_parity_hiding = coefficient_tool == CoefficientTool::ParityHiding;
    tools.cdf_averaging = sequence.cdf_averaging;
    LoopFilterConfig const& filters = sequence.filters;
    auto const intra_filters = filter_levels(sequence.picture_features({}), true);
    auto const inter_filters = filter_levels(sequence.picture_features({.is_intra = false}), true);
    header.filter = {
        .disable_loopfilters_across_tiles = filters.independent_tiles,
        .enable_cdef = filters.cdef,
        .enable_gdf = filters.gdf || intra_filters.gdf != 0 || inter_filters.gdf != 0,
        .gdf_unit_matches_sb_size = false,
        .restoration = (filters.restoration || intra_filters.restoration != 0
                        || inter_filters.restoration != 0)
                           ? std::optional(LoopRestorationTools{})
                           : std::nullopt,
        .enable_ccso = filters.ccso || intra_filters.ccso != 0 || inter_filters.ccso != 0,
        .ccso_unit_matches_sb_size = false,
        .cdef_on_skip_txfm = cdef_on_skip_mode(sequence),
        .df_par_bits = static_cast<uint8_t>(deblocking_par_bits(sequence)),
    };
    header.film_grain_params_present = false;
    // The references are the planner's slots (`ref_frame_idx`).
    // The sequence enables the inter tools the search can use. The bank of recent
    // vectors has no block syntax. The vector stacks read it.
    InterTools& inter = header.inter;
    inter.explicit_ref_frame_map = true;
    inter.num_ref_frames = reference_slot_count;
    inter.enabled_motion_modes = {
        .interintra = sequence.inter_tools.inter_intra,
        .local_warp = sequence.inter_tools.local_warp,
        // Single-reference LOCALWARP is a WARP_NEWMV, gated by DELTAWARP.
        .delta_warp = sequence.inter_tools.local_warp || sequence.inter_tools.warp_delta
                      || sequence.inter_tools.warp_mv || sequence.inter_tools.warp_extend,
        .extend_warp = sequence.inter_tools.warp_extend,
    };
    inter.enable_six_param_warp_delta = sequence.inter_tools.warp_delta;
    inter.enable_masked_compound = sequence.inter_tools.wedge;
    inter.enable_refmvbank = sequence.derived_tools.ref_mv_bank;
    inter.tip = TipMode::Disabled;
    if (sequence.inter_tools.tip) {
        inter.tip =
            sequence.inter_tools.tip_output ? TipMode::Enabled : TipMode::EnabledWithoutOutput;
    }
    inter.enable_tip_hole_fill = sequence.inter_tools.tip;
    inter.enable_tip_refinemv = false;
    inter.enable_bawp = sequence.inter_tools.bawp;
    inter.enable_cwp = sequence.inter_tools.cwp;
    inter.enable_imp_msk_bld = false;
    inter.opfl_refine = OpflRefine::None;
    inter.enable_refinemv = sequence.inter_tools.refinemv;
    inter.enable_adaptive_mvd = sequence.inter_tools.adaptive_mvd;
    inter.enable_mvd_sign_derive = sequence.inter_tools.mvd_sign_derive;
    inter.enable_flex_mvres = sequence.inter_tools.flex_mvres;
    inter.enable_global_motion = sequence.inter_tools.global_motion;
    inter.enable_bru = false;
    return header;
}

FrameHeader make_key_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    int qindex,
    int64_t display_order,
    LoopFilterParams const& filters
) {
    uint32_t const order_hint_mask = (1U << header.inter.order_hint_bits) - 1;
    FrameHeader frame;
    frame.obu_type = ObuType::ClosedLoopKey;
    frame.frame_type = FrameType::Key;
    frame.immediate_output = true;
    frame.order_hint = static_cast<uint32_t>(display_order) & order_hint_mask;
    frame.refresh_frame_flags = (1U << header.inter.num_ref_frames) - 1;
    frame.frame_width = header.max_frame_width;
    frame.frame_height = header.max_frame_height;
    frame.allow_screen_content_tools = false;
    frame.force_integer_mv = false;
    if (sequence.tiles.size() > 1) {
        frame.tile_info.spacing = explicit_tiles(sequence);
    }
    frame.quantization = frame_quantization(qindex, sequence.decisions.offsets);
    if (sequence.decisions.qm) {
        frame.qm.emplace().levels[0] = frame_qm_levels(sequence, qindex);
    }
    CoeffCodingFlags const coefficients =
        intra_coefficient_flags(sequence.decisions.coefficient_tool);
    frame.allow_tcq = coefficients.allow_tcq;
    frame.allow_parity_hiding = coefficients.allow_parity_hiding;
    frame.deblocking = filters.deblocking;
    frame.gdf = filters.gdf;
    frame.cdef = filters.cdef;
    frame.restoration = filters.restoration;
    frame.ccso = filters.ccso;
    // Mode decision chooses each block's transform partition.
    frame.tx_mode = TxMode::Select;
    frame.reduced_tx_set = 0;
    return frame;
}

FrameHeader make_frame_header(
    SequenceControl const& sequence,
    SequenceHeader const& header,
    PictureControl const& picture,
    LoopFilterParams const& filters
) {
    PicturePlan const& plan = picture.plan;
    InterFrameChoice const& choice = picture.frame.inter;
    FrameHeader frame =
        make_key_frame_header(sequence, header, picture.qindex, plan.display_order, filters);
    frame.allow_screen_content_tools = picture.screen_content;
    if (picture.frame.allow_intrabc) {
        // AV2 spec 5.18.3.4 and Annex A. Copy from the pre-filter reconstruction.
        // Global copy with filters enabled counts as two decodes.
        frame.force_integer_mv = true;
        frame.intrabc = IntraBcParams{.allow_global = true, .allow_local = true};
    }
    frame.order_hint = picture.frame.order_hint;
    frame.delta_q_res = picture.delta_q_res;
    frame.segmentation = picture.segmentation;
    uint32_t const refresh =
        plan.refresh_slot >= 0 ? 1U << static_cast<unsigned>(plan.refresh_slot) : 0;
    switch (plan.kind) {
    case PictureKind::ClosedKey:
        return frame;
    case PictureKind::OpenKey:
        frame.obu_type = ObuType::OpenLoopKey;
        frame.immediate_output = false;
        frame.implicit_output = true;
        frame.refresh_frame_flags = refresh;
        return frame;
    case PictureKind::Inter:
        break;
    }
    frame.obu_type = plan.leading ? ObuType::LeadingTileGroup : ObuType::RegularTileGroup;
    frame.frame_type = FrameType::Inter;
    frame.immediate_output = !plan.implicit_output;
    frame.implicit_output = plan.implicit_output;
    frame.refresh_frame_flags = refresh;
    InterFrameParams& inter = frame.inter.emplace();
    inter.primary_ref_frame = choice.primary_ref_frame;
    inter.ref_frame_idx.emplace(plan.reference_slots.begin(), plan.reference_slots.end());
    inter.use_ref_frame_mvs = choice.use_ref_frame_mvs;
    inter.opfl_refine = header.inter.opfl_refine;
    if (choice.tip) {
        inter.tip = TipParams{.mode = *choice.tip, .allow_hole_fill = true};
        if (*choice.tip == TipFrameMode::AsOutput) {
            set_tip_output_header(frame, picture);
            return frame;
        }
    }
    inter.mv_precision = choice.mv_precision;
    inter.interpolation_filter =
        picture.features.switchable_filter
            ? InterpolationFilter::Switchable
            : static_cast<InterpolationFilter>(picture.frame.inter.interpolation_filter);
    inter.motion_modes = header.inter.enabled_motion_modes;
    inter.allow_warpmv_mode = inter.motion_modes.delta_warp;
    inter.global_motion = choice.global_motion;
    inter.allow_bawp = choice.allow_bawp;
    inter.reference_select = choice.reference_select;
    inter.skip_mode_present = choice.skip_mode_present;
    return frame;
}

void write_frame_temporal_unit(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    std::span<std::vector<uint8_t> const> tiles
) {
    write_obu(out, {.type = ObuType::TemporalDelimiter}, {});
    if (frame.obu_type == ObuType::RegularTip || frame.obu_type == ObuType::LeadingTip) {
        write_frame_header_obu(out, header, context, frame, {});
        return;
    }
    if (frame.frame_type == FrameType::Key) {
        write_sequence_header_obu(out, header, 0);
    }
    // AV2 spec 5.20.1: every tile but the last starts with tile_size_minus_1 in TileSizeBytes
    // little-endian bytes.
    std::vector<uint8_t> payload;
    for (size_t i = 0; i < tiles.size(); ++i) {
        std::vector<uint8_t> const& tile = tiles[i];
        if (i + 1 < tiles.size()) {
            uint64_t const size_minus_1 = tile.size() - 1;
            unsigned const size_bytes = frame.tile_info.tile_size_bytes;
            NY_ASSERT(std::cmp_less_equal(std::bit_width(size_minus_1), 8 * size_bytes));
            for (unsigned byte = 0; byte < size_bytes; ++byte) {
                payload.push_back(static_cast<uint8_t>(size_minus_1 >> (8 * byte)));
            }
        }
        payload.insert(payload.end(), tile.begin(), tile.end());
    }
    write_frame_header_obu(out, header, context, frame, payload);
}

void write_temporal_unit(SequenceControl const& sequence, PictureControl& picture) {
    SequenceHeader const header = make_sequence_header(
        sequence,
        picture.frame.screen_sequence,
        picture.cfl_filter,
        picture.intra_edges
    );
    write_frame_temporal_unit(
        picture.temporal_unit,
        header,
        picture.frame.context,
        make_frame_header(sequence, header, picture, picture.coding->filters.params),
        picture.coding->tiles
    );
}

} // namespace nyav2
