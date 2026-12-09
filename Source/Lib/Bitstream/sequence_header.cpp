// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c (av2_write_sequence_header_obu and the
// write_sequence_*_tool_flags group), avm_dsp/bitwriter_buffer.c (avm_wb_write_primitive_quniform)
#include "Bitstream/sequence_header.hpp"

#include <bit>
#include <cstddef>

namespace nyav2 {

namespace {

using Error = std::unexpected<std::string_view>;

// --- Descriptors -------------------------------------------------------------------------------

// ns(n), AV2 spec 4.11.8: `value` in [0, n).
void put_ns(BitWriter& writer, uint32_t const n, uint32_t const value) {
    if (n <= 1) {
        return;
    }
    int const w = std::bit_width(n);
    uint32_t const m = (2 * std::bit_floor(n)) - n; // (1 << w) - n
    if (value < m) {
        writer.put_literal(value, w - 1);
        return;
    }
    writer.put_literal(m + ((value - m) >> 1U), w - 1);
    writer.put_bit(((value - m) & 1U) != 0);
}

// su(bits), AV2 spec 4.11.7: two's complement in `bits` bits.
void put_su(BitWriter& writer, int32_t const value, int const bits) {
    uint32_t const mask = (uint32_t{1} << static_cast<unsigned>(bits)) - 1;
    writer.put_literal(static_cast<uint32_t>(value) & mask, bits);
}

// trailing_bits(), AV2 spec 5.2.3: a one, then zeros up to the byte boundary.
void put_trailing_bits(BitWriter& writer) {
    writer.put_bit(true);
    while (!writer.byte_aligned()) {
        writer.put_bit(false);
    }
}

// CeilLog2(x), AV2 spec 4.8.
int ceil_log2(uint32_t const x) {
    return x < 2 ? 0 : std::bit_width(x - 1);
}

// --- Derived values ----------------------------------------------------------------------------

bool is_monochrome(SequenceHeader const& header) {
    return header.chroma_format == ChromaFormat::Yuv400;
}

// chroma_format_idc, Table 6.2.
uint32_t chroma_format_idc(ChromaFormat const format) {
    switch (format) {
    case ChromaFormat::Yuv420:
        return 0;
    case ChromaFormat::Yuv400:
        return 1;
    case ChromaFormat::Yuv444:
        return 2;
    case ChromaFormat::Yuv422:
        return 3;
    }
    return 0;
}

// bit_depth_idc, Table 6.3.
uint32_t bit_depth_idc(BitDepth const depth) {
    return depth == BitDepth::Eight ? 1 : 0;
}

bool tier_is_signaled(SequenceHeader const& header) {
    return header.level_idx > 3 && !header.single_picture_header;
}

int max_segment_count(SegmentTools const& segment) {
    return segment.enable_ext_seg ? max_segments : max_segments / 2;
}

bool entry(MlayerDependencyMap const& map, int const curr, int const ref) {
    return map[static_cast<size_t>(curr)][static_cast<size_t>(ref)];
}

bool entry(TlayerDependencyMap const& map, int const m, int const curr, int const ref) {
    return map[static_cast<size_t>(m)][static_cast<size_t>(curr)][static_cast<size_t>(ref)];
}

// The syntax carries MLayerDependencyMap[curr][ref] for 1 <= curr <= max_mlayer_id, ref <= curr.
bool mlayer_entry_is_signaled(int const curr, int const ref, int const max_mlayer) {
    return curr >= 1 && curr <= max_mlayer && ref <= curr;
}

// The syntax carries TLayerDependencyMap[m][curr][ref] for 1 <= curr <= max_tlayer_id,
// ref <= curr, and m = 0 or, with per_mlayer, m <= max_mlayer_id.
bool tlayer_entry_is_signaled(
    LayerConfig const& layers,
    bool const per_mlayer,
    int const m,
    int const curr,
    int const ref
) {
    int const max_mlayer = layers.max_mlayer_id;
    int const max_tlayer = layers.max_tlayer_id;
    bool const layer_carried = m == 0 || (per_mlayer && m <= max_mlayer);
    return layer_carried && curr >= 1 && curr <= max_tlayer && ref <= curr;
}

// --- Writer, AV2 spec 5.4 ----------------------------------------------------------------------

// Layer and output syntax of AV2 spec 5.4.1 that a single picture header omits.
void write_layer_config(BitWriter& writer, LayerConfig const& layers) {
    writer.put_literal(layers.lcr_id, 3);
    writer.put_bit(layers.still_picture);
    writer.put_literal(layers.max_tlayer_id, 2);
    writer.put_literal(layers.max_mlayer_id, 3);
    if (layers.max_mlayer_id > 0) {
        writer.put_literal(layers.max_mlayer_count - 1U, ceil_log2(layers.max_mlayer_id + 1U));
    }
    writer.put_bit(layers.monotonic_output_order);
}

void write_frame_size_and_timing(BitWriter& writer, SequenceHeader const& header) {
    writer.put_literal(header.frame_width_bits - 1U, 4);
    writer.put_literal(header.frame_height_bits - 1U, 4);
    writer.put_literal(header.max_frame_width - 1, header.frame_width_bits);
    writer.put_literal(header.max_frame_height - 1, header.frame_height_bits);

    writer.put_bit(header.cropping_window.has_value());
    if (header.cropping_window) {
        writer.put_uvlc(header.cropping_window->left);
        writer.put_uvlc(header.cropping_window->right);
        writer.put_uvlc(header.cropping_window->top);
        writer.put_uvlc(header.cropping_window->bottom);
    }

    if (header.single_picture_header) {
        return;
    }
    writer.put_bit(header.initial_display_delay_minus_1.has_value());
    if (header.initial_display_delay_minus_1) {
        writer.put_literal(*header.initial_display_delay_minus_1, 4);
    }
    writer.put_bit(header.decoder_model_info.has_value());
    if (!header.decoder_model_info) {
        return;
    }
    writer.put_literal(header.decoder_model_info->num_units_in_decoding_tick, 32);
    std::optional<SeqDecoderModel> const& model = header.decoder_model_info->seq_decoder_model;
    writer.put_bit(model.has_value());
    if (model) {
        writer.put_uvlc(model->decoder_buffer_delay);
        writer.put_uvlc(model->encoder_buffer_delay);
        writer.put_bit(model->low_delay_mode);
    }
}

void write_layer_dependencies(BitWriter& writer, LayerConfig const& layers) {
    int const max_mlayer = layers.max_mlayer_id;
    int const max_tlayer = layers.max_tlayer_id;
    if (max_mlayer > 0) {
        writer.put_bit(layers.mlayer_dependency.has_value());
        if (layers.mlayer_dependency) {
            for (int curr = 1; curr <= max_mlayer; ++curr) {
                for (int ref = curr; ref >= 0; --ref) {
                    writer.put_bit(entry(*layers.mlayer_dependency, curr, ref));
                }
            }
        }
    }
    if (max_tlayer == 0) {
        return;
    }
    writer.put_bit(layers.tlayer_dependency.has_value());
    if (!layers.tlayer_dependency) {
        return;
    }
    TlayerDependency const& dependency = *layers.tlayer_dependency;
    if (max_mlayer > 0) {
        writer.put_bit(dependency.per_mlayer);
    }
    for (int m = 0; m <= max_mlayer; ++m) {
        for (int curr = 1; curr <= max_tlayer; ++curr) {
            for (int ref = curr; ref >= 0; --ref) {
                if (dependency.per_mlayer || m == 0) {
                    writer.put_bit(entry(dependency.map, m, curr, ref));
                }
            }
        }
    }
}

// AV2 spec 5.4.3
void write_partition_config(BitWriter& writer, SequenceHeader const& header) {
    PartitionTools const& tools = header.partition;
    writer.put_bit(tools.sb_size == SuperblockSize::Sb256);
    if (tools.sb_size != SuperblockSize::Sb256) {
        writer.put_bit(tools.sb_size == SuperblockSize::Sb128);
    }
    if (!is_monochrome(header)) {
        writer.put_bit(tools.enable_sdp);
    }
    if (tools.enable_sdp && !header.single_picture_header) {
        writer.put_bit(tools.enable_extended_sdp);
    }
    writer.put_bit(tools.enable_ext_partitions);
    if (tools.enable_ext_partitions) {
        writer.put_bit(tools.enable_uneven_4way_partitions);
    }
    bool const reduce_pb_aspect_ratio = tools.max_pb_aspect_ratio != MaxPbAspectRatio::Eight;
    writer.put_bit(reduce_pb_aspect_ratio);
    if (reduce_pb_aspect_ratio) {
        writer.put_bit(tools.max_pb_aspect_ratio == MaxPbAspectRatio::Four);
    }
}

// AV2 spec 5.4.4 and 5.4.9
void write_segment_config(BitWriter& writer, SegmentTools const& tools) {
    constexpr int alt_q_bits = 9; // Segmentation_Feature_Bits[SEG_LVL_ALT_Q]
    writer.put_bit(tools.enable_ext_seg);
    writer.put_bit(tools.seg_info.has_value());
    if (!tools.seg_info) {
        return;
    }
    writer.put_bit(tools.seg_info->allow_seg_info_change);
    for (int i = 0; i < max_segment_count(tools); ++i) {
        SegmentFeatures const& features = tools.seg_info->segments[static_cast<size_t>(i)];
        writer.put_bit(features.alt_q.has_value());
        if (features.alt_q) {
            put_su(writer, *features.alt_q, 1 + alt_q_bits);
        }
        writer.put_bit(features.skip);
        writer.put_bit(features.global_mv);
    }
}

// AV2 spec 5.4.5
void write_intra_config(BitWriter& writer, SequenceHeader const& header) {
    IntraTools const& tools = header.intra;
    writer.put_bit(tools.enable_dip);
    writer.put_bit(tools.enable_intra_edge_filter);
    writer.put_bit(tools.enable_mrls);
    writer.put_bit(tools.enable_cfl_intra);
    if (!is_monochrome(header)) {
        writer.put_literal(tools.cfl_ds_filter_index, 2);
    }
    writer.put_bit(tools.enable_mhccp);
    writer.put_bit(tools.enable_ibp);
}

void write_drl_reorder(BitWriter& writer, DrlReorder const reorder) {
    writer.put_bit(reorder == DrlReorder::Disabled);
    if (reorder != DrlReorder::Disabled) {
        writer.put_bit(reorder == DrlReorder::Constrained);
    }
}

void write_bvp_drl_bits(BitWriter& writer, InterTools const& tools) {
    constexpr uint32_t max_ref_bv_stack_size = 4; // MAX_REF_BV_STACK_SIZE
    put_ns(writer, max_ref_bv_stack_size - 1, tools.max_bvp_drl_bits - 1U);
    writer.put_bit(tools.allow_frame_max_bvp_drl_bits);
}

// The motion vector and reference syntax of AV2 spec 5.4.6, from the motion modes to
// allow_frame_max_bvp_drl_bits, without a single picture header.
void write_motion_and_references(BitWriter& writer, InterTools const& tools) {
    constexpr uint32_t max_ref_mv_stack_size = 6; // MAX_REF_MV_STACK_SIZE
    MotionModes const& modes = tools.enabled_motion_modes;
    writer.put_bit(modes.interintra);
    writer.put_bit(modes.local_warp);
    writer.put_bit(modes.delta_warp);
    writer.put_bit(modes.extend_warp);
    if (modes.any()) {
        writer.put_bit(tools.frame_motion_modes_present);
    }
    if (modes.delta_warp) {
        writer.put_bit(tools.enable_six_param_warp_delta);
    }
    writer.put_bit(tools.enable_masked_compound);
    writer.put_bit(tools.enable_ref_frame_mvs);
    if (tools.enable_ref_frame_mvs) {
        writer.put_bit(tools.reduced_ref_frame_mvs_mode);
    }
    writer.put_literal(tools.order_hint_bits - 1U, 4);

    writer.put_bit(tools.enable_refmvbank);
    write_drl_reorder(writer, tools.drl_reorder);
    writer.put_bit(tools.explicit_ref_frame_map);
    bool const explicit_num_ref_frames = tools.num_ref_frames != 8;
    writer.put_bit(explicit_num_ref_frames);
    if (explicit_num_ref_frames) {
        writer.put_literal(tools.num_ref_frames - 1U, 4);
    }
    writer.put_literal(tools.long_term_frame_id_bits, 3);
    put_ns(writer, max_ref_mv_stack_size - 1, tools.max_drl_bits - 1U);
    writer.put_bit(tools.allow_frame_max_drl_bits);
    write_bvp_drl_bits(writer, tools);
}

// The prediction tool syntax of AV2 spec 5.4.6, from num_same_ref_compound on, without a single
// picture header.
void write_prediction_tools(BitWriter& writer, InterTools const& tools) {
    writer.put_literal(tools.num_same_ref_compound, 2);
    writer.put_bit(tools.tip != TipMode::Disabled);
    if (tools.tip != TipMode::Disabled) {
        writer.put_bit(tools.tip == TipMode::EnabledWithoutOutput);
        writer.put_bit(tools.enable_tip_hole_fill);
    }
    writer.put_bit(tools.enable_mv_traj);
    writer.put_bit(tools.enable_bawp);
    writer.put_bit(tools.enable_cwp);
    writer.put_bit(tools.enable_imp_msk_bld);
    writer.put_bit(tools.enable_df_sub_pu);
    if (tools.tip == TipMode::Enabled && tools.enable_df_sub_pu) {
        writer.put_bit(tools.enable_tip_explicit_qp);
    }
    writer.put_literal(static_cast<uint32_t>(tools.opfl_refine), 2);
    writer.put_bit(tools.enable_refinemv);
    if (tools.tip != TipMode::Disabled
        && (tools.opfl_refine != OpflRefine::None || tools.enable_refinemv)) {
        writer.put_bit(tools.enable_tip_refinemv);
    }
    writer.put_bit(tools.enable_bru);
    writer.put_bit(tools.enable_adaptive_mvd);
    writer.put_bit(tools.enable_mvd_sign_derive);
    writer.put_bit(tools.enable_flex_mvres);
    writer.put_bit(tools.enable_global_motion);
    writer.put_bit(tools.enable_short_refresh_frame_flags);
}

// AV2 spec 5.4.6
void write_inter_config(BitWriter& writer, SequenceHeader const& header) {
    InterTools const& tools = header.inter;
    if (header.single_picture_header) {
        writer.put_bit(tools.enable_refmvbank);
        write_drl_reorder(writer, tools.drl_reorder);
        write_bvp_drl_bits(writer, tools);
        writer.put_bit(tools.enable_bawp);
        return;
    }
    write_motion_and_references(writer, tools);
    write_prediction_tools(writer, tools);
}

void write_seq_force(BitWriter& writer, SeqForce const force) {
    writer.put_bit(force == SeqForce::PerFrame);
    if (force != SeqForce::PerFrame) {
        writer.put_bit(force == SeqForce::On);
    }
}

// AV2 spec 5.4.7
void write_scc_config(BitWriter& writer, SequenceHeader const& header) {
    if (header.single_picture_header) {
        return;
    }
    write_seq_force(writer, header.screen_content.screen_content_tools);
    if (header.screen_content.screen_content_tools != SeqForce::Off) {
        write_seq_force(writer, header.screen_content.integer_mv);
    }
}

void put_dc_delta_q(BitWriter& writer, int8_t const delta_q) {
    constexpr int delta_dcquant_bits = 5; // DELTA_DCQUANT_BITS
    writer.put_literal(static_cast<uint32_t>(delta_q - min_dc_delta_q), delta_dcquant_bits);
}

// The quantizer syntax at the end of AV2 spec 5.4.8.
void write_delta_q(BitWriter& writer, SequenceHeader const& header) {
    TransformQuantEntropyTools const& tools = header.transform_quant_entropy;
    writer.put_bit(tools.equal_ac_dc_q);
    if (!tools.equal_ac_dc_q) {
        put_dc_delta_q(writer, tools.base_y_dc_delta_q);
        writer.put_bit(tools.y_dc_delta_q_enabled);
    }
    if (is_monochrome(header)) {
        return;
    }
    if (!tools.equal_ac_dc_q) {
        put_dc_delta_q(writer, tools.base_uv_dc_delta_q);
        writer.put_bit(tools.uv_dc_delta_q_enabled);
    }
    put_dc_delta_q(writer, tools.base_uv_ac_delta_q);
    writer.put_bit(tools.uv_ac_delta_q_enabled);
}

// AV2 spec 5.4.8
void write_transform_quant_entropy_config(BitWriter& writer, SequenceHeader const& header) {
    TransformQuantEntropyTools const& tools = header.transform_quant_entropy;
    bool const monochrome = is_monochrome(header);
    writer.put_bit(tools.enable_fsc);
    if (!tools.enable_fsc) {
        writer.put_bit(tools.enable_idtx_intra);
    }
    writer.put_bit(tools.enable_intra_ist);
    writer.put_bit(tools.enable_inter_ist);
    if (!monochrome) {
        writer.put_bit(tools.enable_chroma_dctonly);
    }
    if (!header.single_picture_header) {
        writer.put_bit(tools.enable_inter_ddt);
    }
    writer.put_bit(tools.reduced_tx_part_set);
    if (!monochrome) {
        writer.put_bit(tools.enable_cctx);
    }
    writer.put_bit(tools.tcq != TcqMode::Disabled);
    if (tools.tcq != TcqMode::Disabled && !header.single_picture_header) {
        writer.put_bit(tools.tcq == TcqMode::PerFrame);
    }
    if (tools.tcq != TcqMode::Enabled) {
        writer.put_bit(tools.enable_parity_hiding);
    }
    if (!header.single_picture_header) {
        writer.put_bit(tools.cdf_averaging != CdfAveraging::Off);
        if (tools.cdf_averaging != CdfAveraging::Off) {
            writer.put_bit(tools.cdf_averaging == CdfAveraging::Tiles);
        }
    }
    if (!monochrome) {
        writer.put_bit(tools.separate_uv_delta_q);
    }
    write_delta_q(writer, header);
}

// AV2 spec 5.4.10
void write_filter_config(BitWriter& writer, SequenceHeader const& header) {
    FilterTools const& tools = header.filter;
    writer.put_bit(tools.disable_loopfilters_across_tiles);
    writer.put_bit(tools.enable_cdef);
    writer.put_bit(tools.enable_gdf);
    if (tools.enable_gdf && header.partition.sb_size == SuperblockSize::Sb64) {
        writer.put_bit(tools.gdf_unit_matches_sb_size);
    }
    writer.put_bit(tools.restoration.has_value());
    if (tools.restoration) {
        LoopRestorationTools const& lr = *tools.restoration;
        writer.put_bit(lr.disable_pc_wiener);
        writer.put_bit(lr.disable_wiener_nonsep);
        bool const lr_tools_uv_present =
            lr.disable_chroma_wiener_nonsep != lr.disable_wiener_nonsep;
        writer.put_bit(lr_tools_uv_present);
        if (lr_tools_uv_present) {
            writer.put_bit(lr.disable_chroma_wiener_nonsep);
        }
    }
    writer.put_bit(tools.enable_ccso);
    if (tools.enable_ccso) {
        writer.put_bit(tools.ccso_unit_matches_sb_size);
    }
    if (!header.single_picture_header) {
        writer.put_bit(tools.cdef_on_skip_txfm == CdefOnSkipTxfm::AlwaysOn);
        if (tools.cdef_on_skip_txfm != CdefOnSkipTxfm::AlwaysOn) {
            writer.put_bit(tools.cdef_on_skip_txfm == CdefOnSkipTxfm::Disabled);
        }
    }
    writer.put_literal(tools.df_par_bits - 2U, 2);
}

// --- Validation --------------------------------------------------------------------------------

// Table A.1 chroma formats, Table A.3 embedded layer counts.
std::expected<void, std::string_view> validate_profile(SequenceHeader const& header) {
    ChromaFormat const format = header.chroma_format;
    bool const basic_format = format == ChromaFormat::Yuv400 || format == ChromaFormat::Yuv420;
    int max_mlayer_count = 0;
    bool format_allowed = false;
    switch (header.profile) {
    case Profile::Main420Ip0:
        max_mlayer_count = 1;
        format_allowed = basic_format;
        break;
    case Profile::Main420Ip1:
        max_mlayer_count = 2;
        format_allowed = basic_format;
        break;
    case Profile::Main420Ip2:
        max_mlayer_count = 3;
        format_allowed = basic_format;
        break;
    case Profile::Main422Ip1:
        max_mlayer_count = 2;
        format_allowed = basic_format || format == ChromaFormat::Yuv422;
        break;
    case Profile::Main444Ip1:
        max_mlayer_count = 2;
        format_allowed = basic_format || format == ChromaFormat::Yuv444;
        break;
    case Profile::Configurable:
        max_mlayer_count = max_num_mlayers;
        format_allowed = true;
        break;
    default:
        return Error{"seq_profile_idc is reserved"};
    }
    if (!format_allowed) {
        return Error{"the profile does not allow this chroma format"};
    }
    if (int const count = header.layers.max_mlayer_count; count > max_mlayer_count) {
        return Error{"SeqMaxMlayerCnt exceeds the profile's interoperability point"};
    }
    return {};
}

std::expected<void, std::string_view> validate_general(SequenceHeader const& header) {
    if (header.seq_header_id >= max_seq_num) {
        return Error{"seq_header_id must be less than MAX_SEQ_NUM"};
    }
    if (header.level_idx >= defined_level_count && header.level_idx != max_parameters_level) {
        return Error{"seq_level_idx is reserved"};
    }
    if (header.tier != Tier::Main && !tier_is_signaled(header)) {
        return Error{"seq_tier is inferred as 0 for levels below 4.0 and single picture headers"};
    }
    if (header.bit_depth != BitDepth::Eight && header.bit_depth != BitDepth::Ten) {
        return Error{"bit_depth_idc greater than 1 is reserved"};
    }
    return validate_profile(header);
}

// MLayerDependencyMap[curr][ref] before the syntax overwrites it, AV2 spec 5.4.1.
bool default_mlayer_entry(LayerConfig const& layers, int const curr, int const ref) {
    int const max_mlayer = layers.max_mlayer_id;
    return ref <= curr && curr <= max_mlayer;
}

// TLayerDependencyMap[m][curr][ref] where the syntax does not carry it: a copy of layer 0 inside
// the signaled range (multi_tlayer_dependency_map_present_flag is 0), the default elsewhere.
bool inferred_tlayer_entry(
    LayerConfig const& layers,
    TlayerDependencyMap const& map,
    int const m,
    int const curr,
    int const ref
) {
    int const max_mlayer = layers.max_mlayer_id;
    int const max_tlayer = layers.max_tlayer_id;
    bool const copied = m <= max_mlayer && curr >= 1 && curr <= max_tlayer && ref <= curr;
    if (copied) {
        return entry(map, 0, curr, ref);
    }
    return ref <= curr && curr <= max_tlayer && m <= max_mlayer;
}

std::expected<void, std::string_view> validate_dependency_maps(LayerConfig const& layers) {
    if (layers.mlayer_dependency) {
        for (int curr = 0; curr < max_num_mlayers; ++curr) {
            for (int ref = 0; ref < max_num_mlayers; ++ref) {
                if (!mlayer_entry_is_signaled(curr, ref, layers.max_mlayer_id)
                    && entry(*layers.mlayer_dependency, curr, ref)
                           != default_mlayer_entry(layers, curr, ref)) {
                    return Error{"MLayerDependencyMap entry the syntax does not carry"};
                }
            }
        }
    }
    if (!layers.tlayer_dependency) {
        return {};
    }
    TlayerDependency const& dependency = *layers.tlayer_dependency;
    if (dependency.per_mlayer && layers.max_mlayer_id == 0) {
        return Error{"multi_tlayer_dependency_map_present_flag needs max_mlayer_id > 0"};
    }
    for (int m = 0; m < max_num_mlayers; ++m) {
        for (int curr = 0; curr < max_num_tlayers; ++curr) {
            for (int ref = 0; ref < max_num_tlayers; ++ref) {
                if (!tlayer_entry_is_signaled(layers, dependency.per_mlayer, m, curr, ref)
                    && entry(dependency.map, m, curr, ref)
                           != inferred_tlayer_entry(layers, dependency.map, m, curr, ref)) {
                    return Error{"TLayerDependencyMap entry the syntax does not carry"};
                }
            }
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_layers(SequenceHeader const& header) {
    LayerConfig const& layers = header.layers;
    if (header.single_picture_header) {
        LayerConfig const inferred{
            .lcr_id = 0,
            .still_picture = true,
            .max_tlayer_id = 0,
            .max_mlayer_id = 0,
            .max_mlayer_count = 1,
            .monotonic_output_order = true,
            .mlayer_dependency = std::nullopt,
            .tlayer_dependency = std::nullopt,
        };
        if (layers != inferred) {
            return Error{"a single picture header infers one still picture on one layer"};
        }
        return {};
    }
    if (layers.lcr_id > 7 || layers.max_tlayer_id > max_tlayer_id
        || layers.max_mlayer_id > max_mlayer_id) {
        return Error{"seq_lcr_id, max_tlayer_id or max_mlayer_id out of range"};
    }
    if (layers.max_mlayer_count < 1 || layers.max_mlayer_count > layers.max_mlayer_id + 1) {
        return Error{"seq_max_mlayer_cnt_minus_1 must not exceed max_mlayer_id"};
    }
    if (layers.mlayer_dependency && layers.max_mlayer_id == 0) {
        return Error{"mlayer_dependency_present_flag needs max_mlayer_id > 0"};
    }
    if (layers.tlayer_dependency && layers.max_tlayer_id == 0) {
        return Error{"tlayer_dependency_present_flag needs max_tlayer_id > 0"};
    }
    return validate_dependency_maps(layers);
}

std::expected<void, std::string_view> validate_frame_size_and_timing(SequenceHeader const& header) {
    if (header.frame_width_bits < 1 || header.frame_width_bits > 16 || header.frame_height_bits < 1
        || header.frame_height_bits > 16) {
        return Error{"frame_width_bits_minus_1 and frame_height_bits_minus_1 are 4 bits"};
    }
    if (header.max_frame_width < 1 || header.max_frame_width > (1U << header.frame_width_bits)
        || header.max_frame_height < 1
        || header.max_frame_height > (1U << header.frame_height_bits)) {
        return Error{"maximum frame size does not fit its bit count"};
    }
    if (header.cropping_window) {
        CroppingWindow const& window = *header.cropping_window;
        if (window.left >= header.max_frame_width || window.right >= header.max_frame_width
            || window.top >= header.max_frame_height || window.bottom >= header.max_frame_height) {
            return Error{"cropping offsets must not exceed the maximum frame size minus 1"};
        }
    }
    if (header.single_picture_header
        && (header.initial_display_delay_minus_1 || header.decoder_model_info)) {
        return Error{"a single picture header carries no display or decoder model"};
    }
    if (header.initial_display_delay_minus_1 && *header.initial_display_delay_minus_1 > 15) {
        return Error{"seq_initial_display_delay_minus_1 is 4 bits"};
    }
    if (header.decoder_model_info) {
        DecoderModelInfo const& info = *header.decoder_model_info;
        if (info.num_units_in_decoding_tick == 0) {
            return Error{"num_units_in_decoding_tick must be greater than 0"};
        }
        if (info.seq_decoder_model
            && (info.seq_decoder_model->decoder_buffer_delay == UINT32_MAX
                || info.seq_decoder_model->encoder_buffer_delay == UINT32_MAX)) {
            return Error{"buffer delays are uvlc() and cannot be UINT32_MAX"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_partition_segment_intra(
    SequenceHeader const& header
) {
    PartitionTools const& partition = header.partition;
    if (is_monochrome(header) && partition.enable_sdp) {
        return Error{"enable_sdp is inferred as 0 for monochrome"};
    }
    if (partition.enable_extended_sdp && (!partition.enable_sdp || header.single_picture_header)) {
        return Error{"enable_extended_sdp needs enable_sdp and no single picture header"};
    }
    if (partition.enable_uneven_4way_partitions && !partition.enable_ext_partitions) {
        return Error{"enable_uneven_4way_partitions needs enable_ext_partitions"};
    }
    if (header.segment.seg_info) {
        int const count = max_segment_count(header.segment);
        for (int i = 0; i < max_segments; ++i) {
            SegmentFeatures const& features =
                header.segment.seg_info->segments[static_cast<size_t>(i)];
            bool const any = features.alt_q || features.skip || features.global_mv;
            if (i >= count && any) {
                return Error{"segment features beyond MaxSegments"};
            }
            if (features.alt_q
                && (*features.alt_q < -max_segment_alt_q || *features.alt_q > max_segment_alt_q)) {
                return Error{"SEG_LVL_ALT_Q value beyond Segmentation_Feature_Max"};
            }
        }
    }
    if (header.intra.cfl_ds_filter_index > 3) {
        return Error{"cfl_ds_filter_index is 2 bits"};
    }
    if (is_monochrome(header) && header.intra.cfl_ds_filter_index != 0) {
        return Error{"cfl_ds_filter_index is inferred as 0 for monochrome"};
    }
    return {};
}

// With a single picture header only these inter fields are signaled; AV2 spec 5.4.6 and the
// AVM asserts fix the rest.
InterTools single_picture_inter_tools(InterTools const& signaled) {
    return InterTools{
        .enabled_motion_modes =
            MotionModes{
                .interintra = false,
                .local_warp = false,
                .delta_warp = false,
                .extend_warp = false,
            },
        .frame_motion_modes_present = false,
        .enable_six_param_warp_delta = false,
        .enable_masked_compound = false,
        .enable_ref_frame_mvs = false,
        .reduced_ref_frame_mvs_mode = false,
        .order_hint_bits = 0,
        .enable_refmvbank = signaled.enable_refmvbank,
        .drl_reorder = signaled.drl_reorder,
        .explicit_ref_frame_map = false,
        .num_ref_frames = 2,
        .long_term_frame_id_bits = 0,
        .max_drl_bits = 1,
        .allow_frame_max_drl_bits = false,
        .max_bvp_drl_bits = signaled.max_bvp_drl_bits,
        .allow_frame_max_bvp_drl_bits = signaled.allow_frame_max_bvp_drl_bits,
        .num_same_ref_compound = 0,
        .tip = TipMode::Disabled,
        .enable_tip_hole_fill = false,
        .enable_mv_traj = false,
        .enable_bawp = signaled.enable_bawp,
        .enable_cwp = false,
        .enable_imp_msk_bld = false,
        .enable_df_sub_pu = false,
        .enable_tip_explicit_qp = false,
        .opfl_refine = OpflRefine::None,
        .enable_refinemv = false,
        .enable_tip_refinemv = false,
        .enable_bru = false,
        .enable_adaptive_mvd = false,
        .enable_mvd_sign_derive = false,
        .enable_flex_mvres = false,
        .enable_global_motion = false,
        .enable_short_refresh_frame_flags = false,
    };
}

std::expected<void, std::string_view> validate_inter(SequenceHeader const& header) {
    InterTools const& tools = header.inter;
    if (tools.max_bvp_drl_bits < 1 || tools.max_bvp_drl_bits > 3) {
        return Error{"seq_max_bvp_drl_bits_minus_1 is ns(3)"};
    }
    if (header.single_picture_header) {
        if (tools != single_picture_inter_tools(tools)) {
            return Error{"a single picture header infers the unsignaled inter tools"};
        }
        return {};
    }
    MotionModes const& modes = tools.enabled_motion_modes;
    if (tools.frame_motion_modes_present && !modes.any()) {
        return Error{"seq_frame_motion_modes_present_flag needs an enabled motion mode"};
    }
    if (tools.enable_six_param_warp_delta && !modes.delta_warp) {
        return Error{"enable_six_param_warp_delta needs DELTAWARP"};
    }
    if (tools.reduced_ref_frame_mvs_mode && !tools.enable_ref_frame_mvs) {
        return Error{"reduced_ref_frame_mvs_mode needs enable_ref_frame_mvs"};
    }
    if (tools.order_hint_bits < 1 || tools.order_hint_bits > 16 || tools.num_ref_frames < 1
        || tools.num_ref_frames > 16 || tools.long_term_frame_id_bits > 7) {
        return Error{"OrderHintBits, NumRefFrames or long_term_frame_id_bits out of range"};
    }
    if (tools.max_drl_bits < 1 || tools.max_drl_bits > 5 || tools.num_same_ref_compound > 3) {
        return Error{"seq_max_drl_bits_minus_1 or num_same_ref_compound out of range"};
    }
    if (tools.enable_tip_hole_fill && tools.tip == TipMode::Disabled) {
        return Error{"enable_tip_hole_fill needs enable_tip"};
    }
    if (tools.enable_tip_explicit_qp
        && (tools.tip != TipMode::Enabled || !tools.enable_df_sub_pu)) {
        return Error{"enable_tip_explicit_qp needs EnableTipOutput and enable_df_sub_pu"};
    }
    bool const refinement = tools.opfl_refine != OpflRefine::None || tools.enable_refinemv;
    if (tools.enable_tip_refinemv && (tools.tip == TipMode::Disabled || !refinement)) {
        return Error{"enable_tip_refinemv needs enable_tip and a refinement tool"};
    }
    return {};
}

std::expected<void, std::string_view> validate_scc_and_transform(SequenceHeader const& header) {
    ScreenContentTools const& scc = header.screen_content;
    if (header.single_picture_header
        && (scc.screen_content_tools != SeqForce::PerFrame
            || scc.integer_mv != SeqForce::PerFrame)) {
        return Error{"a single picture header selects screen content tools per frame"};
    }
    if (scc.screen_content_tools == SeqForce::Off && scc.integer_mv != SeqForce::PerFrame) {
        return Error{"seq_force_integer_mv is SELECT_INTEGER_MV without screen content tools"};
    }
    TransformQuantEntropyTools const& tools = header.transform_quant_entropy;
    if (tools.enable_fsc && !tools.enable_idtx_intra) {
        return Error{"enable_idtx_intra is inferred as 1 with enable_fsc"};
    }
    if (is_monochrome(header) && (tools.enable_chroma_dctonly || tools.enable_cctx)) {
        return Error{"enable_chroma_dctonly and enable_cctx are inferred as 0 for monochrome"};
    }
    if (header.single_picture_header
        && (tools.enable_inter_ddt || tools.tcq == TcqMode::PerFrame
            || tools.cdf_averaging != CdfAveraging::Tiles)) {
        return Error{"a single picture header infers inter DDT, TCQ and CDF averaging"};
    }
    if (tools.tcq == TcqMode::Enabled && tools.enable_parity_hiding) {
        return Error{"enable_parity_hiding is inferred as 0 with TCQ on every frame"};
    }
    return {};
}

std::expected<void, std::string_view> validate_delta_q(SequenceHeader const& header) {
    TransformQuantEntropyTools const& tools = header.transform_quant_entropy;
    auto const in_range = [](int8_t const delta_q) {
        return delta_q >= min_dc_delta_q && delta_q <= max_dc_delta_q;
    };
    if (!in_range(tools.base_y_dc_delta_q) || !in_range(tools.base_uv_dc_delta_q)
        || !in_range(tools.base_uv_ac_delta_q)) {
        return Error{"base delta q outside [DELTA_DCQUANT_MIN, DELTA_DCQUANT_MAX]"};
    }
    if (tools.equal_ac_dc_q
        && (tools.base_y_dc_delta_q != 0 || tools.y_dc_delta_q_enabled
            || tools.base_uv_dc_delta_q != tools.base_uv_ac_delta_q
            || tools.uv_dc_delta_q_enabled)) {
        return Error{"equal_ac_dc_q infers the DC deltas from the AC deltas"};
    }
    if (is_monochrome(header)
        && (tools.separate_uv_delta_q || tools.base_uv_dc_delta_q != 0
            || tools.base_uv_ac_delta_q != 0 || tools.uv_dc_delta_q_enabled
            || tools.uv_ac_delta_q_enabled)) {
        return Error{"chroma delta q syntax is inferred as 0 for monochrome"};
    }
    return {};
}

std::expected<void, std::string_view> validate_filter(SequenceHeader const& header) {
    FilterTools const& tools = header.filter;
    if (tools.gdf_unit_matches_sb_size
        && (!tools.enable_gdf || header.partition.sb_size != SuperblockSize::Sb64)) {
        return Error{"gdf_unit_matches_sb_size needs enable_gdf and 64x64 superblocks"};
    }
    if (tools.ccso_unit_matches_sb_size && !tools.enable_ccso) {
        return Error{"ccso_unit_matches_sb_size needs enable_ccso"};
    }
    if (header.single_picture_header && tools.cdef_on_skip_txfm != CdefOnSkipTxfm::Adaptive) {
        return Error{"a single picture header infers CDEF_ON_SKIP_TXFM_ADAPTIVE"};
    }
    if (tools.df_par_bits < 2 || tools.df_par_bits > 5) {
        return Error{"df_par_bits_minus_2 is 2 bits"};
    }
    return {};
}

} // namespace

std::expected<void, std::string_view> validate(SequenceHeader const& header) {
    return validate_general(header)
        .and_then([&] {
            return validate_layers(header);
        })
        .and_then([&] {
            return validate_frame_size_and_timing(header);
        })
        .and_then([&] {
            return validate_partition_segment_intra(header);
        })
        .and_then([&] {
            return validate_inter(header);
        })
        .and_then([&] {
            return validate_scc_and_transform(header);
        })
        .and_then([&] {
            return validate_delta_q(header);
        })
        .and_then([&] {
            return validate_filter(header);
        });
}

// AV2 spec 5.4.1
void write_sequence_header(BitWriter& writer, SequenceHeader const& header) {
    constexpr int profile_bits = 5;
    constexpr int level_bits = 5;
    writer.put_uvlc(header.seq_header_id);
    writer.put_literal(static_cast<uint32_t>(header.profile), profile_bits);
    writer.put_bit(header.single_picture_header);
    writer.put_literal(header.level_idx, level_bits);
    if (tier_is_signaled(header)) {
        writer.put_bit(header.tier == Tier::High);
    }
    writer.put_uvlc(chroma_format_idc(header.chroma_format));
    writer.put_uvlc(bit_depth_idc(header.bit_depth));
    if (!header.single_picture_header) {
        write_layer_config(writer, header.layers);
    }
    write_frame_size_and_timing(writer, header);
    write_layer_dependencies(writer, header.layers);

    write_partition_config(writer, header);
    write_segment_config(writer, header.segment);
    write_intra_config(writer, header);
    write_inter_config(writer, header);
    write_scc_config(writer, header);
    write_transform_quant_entropy_config(writer, header);
    write_filter_config(writer, header);
    writer.put_bit(false); // seq_tile_info_present_flag

    writer.put_bit(header.film_grain_params_present);
    writer.put_bit(false); // obu_extension_flag
    put_trailing_bits(writer);
}

void write_sequence_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    uint8_t const xlayer_id
) {
    BitWriter payload;
    write_sequence_header(payload, header);
    ObuHeader const obu_header{
        .type = ObuType::SequenceHeader,
        .tlayer_id = 0,
        .mlayer_id = 0,
        .xlayer_id = xlayer_id,
    };
    write_obu(out, obu_header, payload.bytes());
}

} // namespace nyav2
