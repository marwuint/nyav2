// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/av2_common_int.h (SequenceHeader)

#pragma once

#include "Bitstream/bit_writer.hpp"
#include "Bitstream/obu.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>
#include <vector>

namespace nyav2 {

// AV2 spec 5.4 (syntax) and 6.4 (semantics): sequence_header_obu().
//
// Every field holds the value a decoder reconstructs, including fields the bitstream does not
// carry: with a single picture header, for monochrome, or behind a disabled tool, a field must
// hold the value the spec infers, and `validate` rejects anything else. Optional groups model a
// presence flag together with the syntax it guards.
//
// Not modelled: sequence-level tile info (seq_tile_info_present_flag is always written as 0)
// and the sequence header extension (obu_extension_flag is always 0).

inline constexpr uint8_t max_seq_num = 16; // MAX_SEQ_NUM
inline constexpr int max_num_tlayers = max_tlayer_id + 1; // MAX_NUM_TLAYERS
inline constexpr int max_num_mlayers = max_mlayer_id + 1; // MAX_NUM_MLAYERS
inline constexpr uint8_t defined_level_count = 22; // seq_level_idx 0..21, Table A.7
inline constexpr uint8_t max_parameters_level = 31; // seq_level_idx "Maximum parameters"
inline constexpr int max_segments = 16; // MAX_SEGMENTS
inline constexpr int16_t max_segment_alt_q = 351; // MAXQ_BITS
inline constexpr int8_t min_dc_delta_q = -23; // DELTA_DCQUANT_MIN
inline constexpr int8_t max_dc_delta_q = 8; // DELTA_DCQUANT_MAX

// seq_profile_idc, Table A.1. 5..30 are reserved.
enum class Profile : uint8_t {
    Main420Ip0 = 0,
    Main420Ip1 = 1,
    Main420Ip2 = 2,
    Main422Ip1 = 3,
    Main444Ip1 = 4,
    Configurable = 31,
};

// seq_tier
enum class Tier : uint8_t {
    Main,
    High,
};

// use_256x256_superblock and use_128x128_superblock
enum class SuperblockSize : uint8_t {
    Sb64,
    Sb128,
    Sb256,
};

// MaxPbAspectRatio: 2, 4 or 8 (reduce_pb_aspect_ratio, max_pb_aspect_ratio_log2_minus_1).
enum class MaxPbAspectRatio : uint8_t {
    Two,
    Four,
    Eight,
};

// DrlReorder, Table 6.4.
enum class DrlReorder : uint8_t {
    Disabled,
    Constrained,
    Always,
};

// enable_tip and disable_tip_output.
enum class TipMode : uint8_t {
    Disabled,
    Enabled,
    EnabledWithoutOutput,
};

// enable_opfl_refine, Table 6.5.
enum class OpflRefine : uint8_t {
    None,
    Switchable,
    All,
    Auto,
};

// enable_tcq and choose_tcq_per_frame.
enum class TcqMode : uint8_t {
    Disabled,
    Enabled,
    PerFrame,
};

// enable_avg_cdf and avg_cdf_type: off, blended across reference frames, or averaged across tiles.
enum class CdfAveraging : uint8_t {
    Off,
    Frames,
    Tiles,
};

// CdefOnSkipTxfm: CDEF_ON_SKIP_TXFM_DISABLED, _ALWAYS_ON, _ADAPTIVE.
enum class CdefOnSkipTxfm : uint8_t {
    Disabled,
    AlwaysOn,
    Adaptive,
};

// seq_force_screen_content_tools and seq_force_integer_mv: forced off, forced on, or chosen in
// each frame header (SELECT_SCREEN_CONTENT_TOOLS, SELECT_INTEGER_MV).
enum class SeqForce : uint8_t {
    Off,
    On,
    PerFrame,
};

// MLayerDependencyMap[currLayer][refLayer]
using MlayerDependencyMap = std::array<std::array<bool, max_num_mlayers>, max_num_mlayers>;

// TLayerDependencyMap[mLayer][currTLayer][refTLayer]
using TlayerDependencyMap =
    std::array<std::array<std::array<bool, max_num_tlayers>, max_num_tlayers>, max_num_mlayers>;

struct TlayerDependency {
    // multi_tlayer_dependency_map_present_flag: each embedded layer signals its own map;
    // otherwise every embedded layer copies the map of layer 0.
    bool per_mlayer = false;
    TlayerDependencyMap map{};

    bool operator==(TlayerDependency const&) const = default;
};

// Layer and output syntax that a single picture header omits.
struct LayerConfig {
    uint8_t lcr_id = 0; // seq_lcr_id, 0..7
    bool still_picture = false;
    uint8_t max_tlayer_id = 0;
    uint8_t max_mlayer_id = 0;
    uint8_t max_mlayer_count = 1; // SeqMaxMlayerCnt, 1..max_mlayer_id + 1
    bool monotonic_output_order = false;
    // Present when mlayer_dependency_present_flag is 1. Entries the syntax does not carry hold
    // the inferred value: MLayerDependencyMap[0][0] is 1, entries above the diagonal are 0.
    std::optional<MlayerDependencyMap> mlayer_dependency;
    // Present when tlayer_dependency_present_flag is 1, with the same rule for inferred entries.
    std::optional<TlayerDependency> tlayer_dependency;

    bool operator==(LayerConfig const&) const = default;
};

// seq_cropping_win_*_offset, in samples of a frame of the maximum size.
struct CroppingWindow {
    uint32_t left = 0;
    uint32_t right = 0;
    uint32_t top = 0;
    uint32_t bottom = 0;
};

// seq_decoder_model_info()
struct SeqDecoderModel {
    uint32_t decoder_buffer_delay = 0;
    uint32_t encoder_buffer_delay = 0;
    bool low_delay_mode = false;
};

struct DecoderModelInfo {
    uint32_t num_units_in_decoding_tick = 1;
    std::optional<SeqDecoderModel> seq_decoder_model;
};

// AV2 spec 5.4.3
struct PartitionTools {
    SuperblockSize sb_size = SuperblockSize::Sb128;
    bool enable_sdp = true;
    bool enable_extended_sdp = true;
    bool enable_ext_partitions = true;
    bool enable_uneven_4way_partitions = true;
    MaxPbAspectRatio max_pb_aspect_ratio = MaxPbAspectRatio::Eight;
};

// The SEG_LVL_ALT_Q, SEG_LVL_SKIP and SEG_LVL_GLOBALMV features of one segment.
struct SegmentFeatures {
    std::optional<int16_t> alt_q; // in [-max_segment_alt_q, max_segment_alt_q]
    bool skip = false;
    bool global_mv = false;
};

// seg_info(MaxSegments) with seq_allow_seg_info_change.
struct SegmentationInfo {
    bool allow_seg_info_change = true;
    // Segments from MaxSegments on carry no features.
    std::array<SegmentFeatures, max_segments> segments{};
};

// AV2 spec 5.4.4
struct SegmentTools {
    bool enable_ext_seg = false; // MaxSegments is 16, else 8
    std::optional<SegmentationInfo> seg_info; // seq_seg_info_present_flag
};

// AV2 spec 5.4.5
struct IntraTools {
    bool enable_dip = true;
    bool enable_intra_edge_filter = true;
    bool enable_mrls = true;
    bool enable_cfl_intra = true;
    uint8_t cfl_ds_filter_index = 0; // 0..3; 3 behaves as 0
    bool enable_mhccp = true;
    bool enable_ibp = true;
};

// seq_enabled_motion_modes; SIMPLE is always enabled.
struct MotionModes {
    bool interintra = true;
    bool local_warp = true;
    bool delta_warp = true;
    bool extend_warp = true;

    [[nodiscard]] constexpr bool any() const {
        return interintra || local_warp || delta_warp || extend_warp;
    }

    bool operator==(MotionModes const&) const = default;
};

// AV2 spec 5.4.6
struct InterTools {
    MotionModes enabled_motion_modes;
    bool frame_motion_modes_present = false; // seq_frame_motion_modes_present_flag
    bool enable_six_param_warp_delta = true;
    bool enable_masked_compound = true;
    bool enable_ref_frame_mvs = true;
    bool reduced_ref_frame_mvs_mode = false;
    uint8_t order_hint_bits = 7; // OrderHintBits, 1..16
    bool enable_refmvbank = true;
    DrlReorder drl_reorder = DrlReorder::Constrained;
    bool explicit_ref_frame_map = false;
    uint8_t num_ref_frames = 8; // NumRefFrames, 1..16
    uint8_t long_term_frame_id_bits = 0; // 0..7
    uint8_t max_drl_bits = 5; // seq_max_drl_bits_minus_1 + 1, 1..5
    bool allow_frame_max_drl_bits = false;
    uint8_t max_bvp_drl_bits = 3; // seq_max_bvp_drl_bits_minus_1 + 1, 1..3
    bool allow_frame_max_bvp_drl_bits = false;
    uint8_t num_same_ref_compound = 2; // 0..3
    TipMode tip = TipMode::Enabled;
    bool enable_tip_hole_fill = true;
    bool enable_mv_traj = true;
    bool enable_bawp = true;
    bool enable_cwp = true;
    bool enable_imp_msk_bld = true;
    bool enable_df_sub_pu = true;
    bool enable_tip_explicit_qp = false;
    OpflRefine opfl_refine = OpflRefine::Switchable;
    bool enable_refinemv = true;
    bool enable_tip_refinemv = true;
    bool enable_bru = false;
    bool enable_adaptive_mvd = true;
    bool enable_mvd_sign_derive = true;
    bool enable_flex_mvres = true;
    bool enable_global_motion = false;
    bool enable_short_refresh_frame_flags = true;

    bool operator==(InterTools const&) const = default;
};

// AV2 spec 5.4.7
struct ScreenContentTools {
    SeqForce screen_content_tools = SeqForce::PerFrame;
    SeqForce integer_mv = SeqForce::PerFrame; // PerFrame when screen_content_tools is Off
};

// AV2 spec 5.4.8. Delta q values are BaseYDcDeltaQ, BaseUVDcDeltaQ and BaseUVAcDeltaQ, in
// [min_dc_delta_q, max_dc_delta_q].
struct TransformQuantEntropyTools {
    bool enable_fsc = true;
    bool enable_idtx_intra = true;
    bool enable_intra_ist = true;
    bool enable_inter_ist = true;
    bool enable_chroma_dctonly = false;
    bool enable_inter_ddt = true;
    bool reduced_tx_part_set = false;
    bool enable_cctx = true;
    TcqMode tcq = TcqMode::PerFrame;
    bool enable_parity_hiding = true;
    CdfAveraging cdf_averaging = CdfAveraging::Tiles;
    bool separate_uv_delta_q = false;
    bool equal_ac_dc_q = true;
    int8_t base_y_dc_delta_q = 0;
    bool y_dc_delta_q_enabled = false;
    int8_t base_uv_dc_delta_q = 0;
    bool uv_dc_delta_q_enabled = false;
    int8_t base_uv_ac_delta_q = 0;
    bool uv_ac_delta_q_enabled = false;
};

// lr_tools_disable. Chroma never uses RESTORE_PC_WIENER. lr_tools_uv_present is written as 1
// exactly when the chroma and luma RESTORE_WIENER_NONSEP flags differ.
struct LoopRestorationTools {
    bool disable_pc_wiener = false;
    bool disable_wiener_nonsep = false;
    bool disable_chroma_wiener_nonsep = false;
};

// AV2 spec 5.4.10
struct FilterTools {
    bool disable_loopfilters_across_tiles = false;
    bool enable_cdef = true;
    bool enable_gdf = true;
    bool gdf_unit_matches_sb_size = false; // only with 64x64 superblocks
    std::optional<LoopRestorationTools> restoration = LoopRestorationTools{}; // enable_restoration
    bool enable_ccso = true;
    bool ccso_unit_matches_sb_size = false;
    CdefOnSkipTxfm cdef_on_skip_txfm = CdefOnSkipTxfm::AlwaysOn;
    uint8_t df_par_bits = 2; // df_par_bits_minus_2 + 2, 2..5
};

// The defaults describe a 1920x1080 4:2:0 10-bit video with one layer and the main tools on.
struct SequenceHeader {
    uint8_t seq_header_id = 0; // < max_seq_num
    Profile profile = Profile::Main420Ip0;
    bool single_picture_header = false; // single_picture_header_flag
    uint8_t level_idx = max_parameters_level; // seq_level_idx
    Tier tier = Tier::Main; // High only for level_idx > 3
    ChromaFormat chroma_format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Ten;
    LayerConfig layers;
    uint8_t frame_width_bits = 11; // 1..16
    uint8_t frame_height_bits = 11;
    uint32_t max_frame_width = 1920; // 1..2^frame_width_bits
    uint32_t max_frame_height = 1080;
    std::optional<CroppingWindow> cropping_window;
    std::optional<uint8_t> initial_display_delay_minus_1; // 0..15
    std::optional<DecoderModelInfo> decoder_model_info;
    PartitionTools partition;
    SegmentTools segment;
    IntraTools intra;
    InterTools inter;
    ScreenContentTools screen_content;
    TransformQuantEntropyTools transform_quant_entropy;
    FilterTools filter;
    bool film_grain_params_present = false;
};

// Succeeds when a decoder reading the written header reconstructs exactly `header` and the
// result meets the bitstream conformance requirements of spec 6.4 and Annex A.2 that the
// sequence header alone decides. Otherwise names the first rule `header` breaks.
[[nodiscard]] std::expected<void, std::string_view> validate(SequenceHeader const& header);

// The sequence header OBU payload: sequence_header_obu(), obu_extension_flag (0) and the
// trailing bits. Starts and ends byte aligned.
void write_sequence_header(BitWriter& writer, SequenceHeader const& header) NY_PRE(
    writer.byte_aligned()
) NY_PRE(validate(header).has_value());

// Appends one complete sequence header OBU for extended layer `xlayer_id`. Sequence headers
// sit on temporal layer 0 and embedded layer 0 (spec 6.2.2).
void write_sequence_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& header,
    uint8_t xlayer_id
) NY_PRE(xlayer_id < global_xlayer_id) NY_PRE(validate(header).has_value());

} // namespace nyav2
