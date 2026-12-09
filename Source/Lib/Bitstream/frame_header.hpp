// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/av2_common_int.h (FeatureFlags, CommonQuantParams,
// CommonTileParams), av2/common/seg_common.h, av2/common/cdef.h, av2/common/ccso.h

#pragma once

#include "Bitstream/bit_writer.hpp"
#include "Bitstream/frame_type.hpp"
#include "Bitstream/obu.hpp"
#include "Bitstream/sequence_header.hpp"
#include "Common/mv.hpp"
#include "Common/restoration_syntax.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace nyav2 {

// AV2 spec 5.18 (syntax) and 6.17 (semantics): frame_header_info().
//
// Every field holds the value a decoder reconstructs, including values the bitstream does not
// carry: a syntax element that is absent (single picture header, monochrome, a disabled tool,
// a lossless frame) must hold the value the spec infers, and `validate` rejects anything else.
// Optional groups model an enable flag together with the syntax it guards. Where the spec
// derives a value from the reference frames (the implicit reference list, a chosen primary
// reference frame), the header holds the syntax and `derive_references` gives the result.
//
// Covered, all with cur_mfh_id 0:
// - KEY_FRAME in a closed or open loop key OBU and INTRA_ONLY_FRAME in a regular or leading
//   tile group OBU,
// - INTER_FRAME in a regular or leading tile group OBU, including backward reference update
//   (an inactive frame carries no tile data),
// - SWITCH_FRAME in a switch OBU, with or without restricted prediction,
// - TIP_FRAME_AS_OUTPUT frames in a regular or leading TIP OBU,
// - show existing frames in a regular or leading SEF OBU (ShowExistingFrameHeader),
// with every tool of the frame header syntax, the reference signalling (explicit and implicit
// reference maps), CDF inheritance, global motion and the temporal prediction of restoration
// filters and CCSO parameters. Not covered: bridge frames, RAS frames, multi-frame headers and
// sequence-level tile info.
//
// The reference buffer a header reads is a FrameHeaderContext the caller fills: the state after
// the reference frame update process (7.23) of every earlier frame, and after the start of the
// temporal unit was handled (startCVS and the open loop key flush of 5.18.2).

inline constexpr int max_qm_count = 4; // pic_qm_num_minus_1 + 1
inline constexpr int max_tile_cols = 64; // MAX_TILE_COLS
inline constexpr int max_tile_rows = 64; // MAX_TILE_ROWS
inline constexpr uint8_t ccso_max_band_log2 = 6; // log2(CCSO_BAND_NUM)
// The most ccso_offset_idx values of one plane: 3 * 3 input intervals times 8 bands. Band offset
// only coding uses at most CCSO_BAND_NUM.
inline constexpr int ccso_max_offsets = 72;
inline constexpr int refs_per_frame = 7; // REFS_PER_FRAME
inline constexpr int num_ref_frames = 16; // NUM_REF_FRAMES, the most reference slots
inline constexpr int32_t restricted_order_hint = -1; // RESTRICTED_OH
inline constexpr uint8_t primary_ref_none = 7; // PRIMARY_REF_NONE
inline constexpr uint8_t primary_ref_choose = 8; // PRIMARY_REF_CHOOSE
inline constexpr int max_tip_global_mv = 15; // tip_mv_row and tip_mv_col are f(4)
// 1 << WARPEDMODEL_PREC_BITS: gm_params have 16 fractional bits.
inline constexpr int32_t gm_params_one = 65536;

// gm_params of one reference: the six warp model parameters with WARPEDMODEL_PREC_BITS
// fractional bits.
using WarpParams = std::array<int32_t, 6>;

// Default_Warp_Params: the identity model.
inline constexpr WarpParams default_warp_params{
    0,
    0,
    gm_params_one,
    0,
    0,
    gm_params_one,
};

// AV2 spec 5.18.3.4
struct IntraBcParams {
    bool allow_global = false; // allow_global_intrabc; only intra frames signal it, 0 otherwise
    bool allow_local = true; // allow_local_intrabc; inferred 1 without global
    uint8_t max_bvp_drl_bits = 3; // max_bvp_drl_bits_minus_1 + 1, 1..3
};

// uniform_tile_spacing_flag = 1: TileColsLog2 and TileRowsLog2 as signaled, before the spec
// recomputes them from the tile counts uniform_spacing() produces.
struct UniformTileSpacing {
    uint8_t cols_log2 = 0;
    uint8_t rows_log2 = 0;
};

// uniform_tile_spacing_flag = 0: tile sizes in superblocks of the frame.
struct ExplicitTileSpacing {
    std::vector<uint32_t> col_widths_sb;
    std::vector<uint32_t> row_heights_sb;
};

// AV2 spec 5.18.7.2 and 5.18.7.3
struct TileInfo {
    std::variant<UniformTileSpacing, ExplicitTileSpacing> spacing = UniformTileSpacing{};
    uint32_t context_update_tile_id = 0; // inferred 0 unless signaled
    uint8_t tile_size_bytes = 4; // 1..4; read only with more than one tile, not in TIP output
};

// AV2 spec 5.18.6.1. DeltaQ* in su(7) range; diff_uv_delta is written when U and V differ.
struct QuantizationParams {
    uint16_t base_q_idx = 128; // f(8) at 8 bits, f(9) at 10 bits; 0 can make the frame lossless
    int8_t delta_q_y_dc = 0;
    int8_t delta_q_u_dc = 0;
    int8_t delta_q_u_ac = 0;
    int8_t delta_q_v_dc = 0;
    int8_t delta_q_v_ac = 0;
};

// AV2 spec 5.18.7.1. reuse_seg_info is written as 1 exactly when the sequence header carries
// segment info equal to `segments`; without seq_allow_seg_info_change the frame must reuse it.
struct SegmentationParams {
    std::array<SegmentFeatures, max_segments> segments{}; // FeatureEnabled and FeatureData
    // Read when DerivedPrimaryRefFrame is not PRIMARY_REF_NONE (inter frames); inferred 1 and 0
    // otherwise. A switch frame infers no temporal update.
    bool update_map = true;
    bool temporal_update = false;
};

// qm_y, qm_u and qm_v of one quantizer matrix set, 0..15. qm_uv_same_as_y is written as 1
// exactly when all three are equal.
struct QmLevels {
    uint8_t y = 0;
    uint8_t u = 0;
    uint8_t v = 0;

    bool operator==(QmLevels const&) const = default;
};

// AV2 spec 5.18.6.2 and the per-segment qm_index of 5.18.2.
struct QmParams {
    uint8_t count = 1; // pic_qm_num_minus_1 + 1; above 1 only with segmentation
    std::array<QmLevels, max_qm_count> levels{}; // entries from `count` on are zero
    // qm_index per segment; 0 for lossless segments and from MaxSegments on.
    std::array<uint8_t, max_segments> segment_index{};
};

// DfDeltaQ for apply_deblocking_filter[0..3]: luma vertical edges, luma horizontal edges, U, V.
// df_delta_q_present is written as 1 when the value differs from the inferred one (DfDeltaQ[0]
// for index 1, else 0).
struct DeblockingParams {
    std::array<bool, 4> apply{};
    std::array<int8_t, 4> delta_q{}; // in [-2^(df_par_bits-1), 2^(df_par_bits-1)), 0 when off
};

// AV2 spec 5.18.7.9
struct GdfParams {
    bool per_block = false; // gdf_per_block
    uint8_t pic_qc_idx = 0; // 0..3
    uint8_t pic_scale_idx = 0; // 0..3
};

// One CDEF strength: primary 0..15, secondary 0, 1, 2 or 4.
struct CdefStrength {
    uint8_t primary = 0;
    uint8_t secondary = 0;

    bool operator==(CdefStrength const&) const = default;
};

// AV2 spec 5.18.7.10
struct CdefParams {
    uint8_t damping = 3; // CdefDamping, 3..6
    uint8_t strength_count = 1; // CdefStrengths, 1..8
    bool on_skip_txfm = true; // cdef_on_skip_txfm_frame_enable
    std::array<CdefStrength, max_cdef_strengths> luma{}; // entries from strength_count on are 0
    std::array<CdefStrength, max_cdef_strengths> chroma{}; // all 0 for monochrome
};

// One class of the frame-level Wiener filters of a plane (read_wienerns_filter with
// readFrameFilters 1, AV2 spec 5.20.10.6).
struct WienerNsFrameClass {
    // matchIndices[c], the filter class c is predicted from, in groups: 0 is the all-zero filter
    // and 1 to c the filter of class m - 1; then come the filters of the reference frames
    // (search_frame_filters: for each reference that is not restricted, the classes of its
    // plane and, for chroma, of the other chroma plane, at most maxRefFilters of them; none in
    // intra and switch frames), then the pixel classified filters Shuffled_Index[...] of set 0
    // (luma only, and not when lr_tools_disable turns RESTORE_PC_WIENER off), up to 63.
    // 0 for filters copied with temporal_pred_flag.
    uint8_t match_index = 0;
    // FrameLrWienerNs[plane][c], each in its range; entries past the plane's count are 0.
    // merged_param is written as 1 exactly when they equal the predicted filter.
    WienerNsCoeffs coeffs{};

    bool operator==(WienerNsFrameClass const&) const = default;
};

// frame_filters_on[plane] = 1: the filters every WienerNonsep unit of the plane uses.
struct WienerNsFrameFilters {
    // NumFilterClasses: 1, 2, 3, 4, 6, 8, 12 or 16 for luma, 1 for chroma.
    uint8_t num_classes = 1;
    // Classes from num_classes on are value-initialised.
    std::array<WienerNsFrameClass, wiener_ns_classes> classes{};

    bool operator==(WienerNsFrameFilters const&) const = default;
};

// AV2 spec 5.18.7.11. LoopRestorationSize[0] is RESTORATION_TILESIZE_MAX >> luma_unit_shift and
// LoopRestorationSize[1] is (RESTORATION_TILESIZE_MAX >> Max(SubsamplingX, SubsamplingY)) >>
// chroma_unit_shift. A shift is 3 when no plane of its kind uses restoration.
struct RestorationParams {
    std::array<RestorationType, 3> types{}; // FrameRestorationType; None beyond NumPlanes
    uint8_t luma_unit_shift = 3;
    uint8_t chroma_unit_shift = 3;
    // frame_filters_on: only for a plane of type WienerNonsep or Switchable.
    std::array<std::optional<WienerNsFrameFilters>, 3> frame_filters;
    // temporal_pred_flag with rst_ref_pic_idx, for a plane with frame filters in an inter frame:
    // the reference the filters are copied from (its plane, or for chroma the other chroma plane
    // when its own has none). frame_filters then holds the copy: the reference's
    // NumFilterClasses (luma) and coefficients, with match indices 0.
    std::array<std::optional<uint8_t>, 3> temporal_ref;
};

// The signaled CCSO parameters of one plane, AV2 spec 5.18.7.12.
struct CcsoPlaneParams {
    bool bo_only = false; // ccso_bo_only
    uint8_t scale_idx = 0; // 0..3
    uint8_t quant_idx = 0; // 0..3; 0 with bo_only
    uint8_t ext_filter = 0; // 0..6; 0 with bo_only
    bool edge_clf = false; // 0 with bo_only or a zero CCSO_Quant_Sz
    uint8_t max_band_log2 = 0; // 1 << max_band_log2 <= CCSO_BAND_NUM; at most 3 without bo_only
    // ccso_offset_idx (0..7) in syntax order: d0, d1, then band. Entries past the count are 0.
    std::array<uint8_t, ccso_max_offsets> offset_idx{};

    bool operator==(CcsoPlaneParams const&) const = default;
};

// reuse_ccso, sb_reuse_ccso and ccso_ref_idx of one plane: read in inter frames only.
struct CcsoReuse {
    bool params = false; // reuse_ccso: the plane's parameters are the reference's
    bool blocks = false; // sb_reuse_ccso: the block enable flags are the reference's
    uint8_t ref = 0; // ccso_ref_idx, a reference below NumTotalRefs; 0 without reuse
};

// ccso_planes[plane] with its parameters; planes beyond NumPlanes are absent.
struct CcsoParams {
    std::array<std::optional<CcsoPlaneParams>, 3> planes;
    // For a plane with reuse.params, planes holds the parameters the reference saved.
    std::array<CcsoReuse, 3> reuse{};
};

// film_grain_config() with apply_grain = 1.
struct FilmGrainConfig {
    uint8_t model_id = 0; // fgm_id, 0..7
    uint16_t grain_seed = 0;
};

// TipFrameMode (Table 6.20) other than TIP_FRAME_DISABLED.
enum class TipFrameMode : uint8_t {
    AsRef = 1,
    AsOutput = 2,
};

// interpolation_filter, and TipInterpFilter (EightTap, Smooth or Sharp).
enum class InterpolationFilter : uint8_t {
    EightTap = 0,
    Smooth = 1,
    Sharp = 2,
    Bilinear = 3,
    Switchable = 4,
};

// GmType as global_motion_params() sets it.
enum class GlobalMotionType : uint8_t {
    Identity = 0,
    RotZoom = 2,
    Affine = 3,
};

// TipFrameMode with the syntax it guards (AV2 spec 5.18.2).
struct TipParams {
    TipFrameMode mode = TipFrameMode::AsRef; // AsOutput exactly in a TIP OBU
    bool allow_hole_fill = false; // allow_tip_hole_fill; 0 without enable_tip_hole_fill
    uint8_t global_wtd_index = 0; // tip_global_wtd_index, 0..7; 0 when usesEqualWeight
    // TIP_FRAME_AS_OUTPUT only; otherwise zero, Sharp and 0.
    std::array<int8_t, 2> global_mv{}; // TipGlobalMv (row, col), each in [-15, 15]
    InterpolationFilter interp_filter = InterpolationFilter::Sharp; // TipInterpFilter
    bool apply_deblocking = false; // apply_deblocking_filter_tip; needs allow_df_sub_pu
};

// use_bru = 1, AV2 spec 5.18.2 and 5.19.
struct BruParams {
    uint8_t ref = 0; // bru_ref, a reference below NumTotalRefs
    bool inactive = false; // bru_inactive: the tile group OBU carries no tile data
    // bru_tile_active of every tile in raster order, written in the tile group OBU, for an
    // active frame with more than one tile; empty otherwise (one tile is active).
    std::vector<bool> tile_active;
};

// GmType and gm_params of one reference.
struct GlobalMotionModel {
    GlobalMotionType type = GlobalMotionType::Identity;
    // Identity: Default_Warp_Params. RotZoom: gm_params[4] = -gm_params[3] and gm_params[5] =
    // gm_params[2]. Each coded parameter in steps of 2^(WARPEDMODEL_PREC_BITS - precBits) around
    // its default, at most GM_TRANS_MAX (parameters 0 and 1) or GM_ALPHA_MAX steps away.
    WarpParams params = default_warp_params;

    bool operator==(GlobalMotionModel const&) const = default;
};

// use_global_motion = 1, AV2 spec 5.18.9.
struct GlobalMotionParams {
    // our_ref: the reference whose saved models predict this frame's (it must not be
    // restricted), or NumTotalRefs for the default model, which switch frames infer.
    uint8_t our_ref = 0;
    // their_ref: the model of our_ref's reference their_ref predicts, read when our_ref names a
    // reference with RefNumTotalRefs > 0 (below it); 0 otherwise.
    uint8_t their_ref = 0;
    // One per reference; identity from NumTotalRefs on and for a reference that is restricted
    // or at relative distance 0.
    std::array<GlobalMotionModel, refs_per_frame> models{};
};

// The syntax of an INTER_FRAME or SWITCH_FRAME header (AV2 spec 5.18.2) that intra frames do
// not have. A TIP_FRAME_AS_OUTPUT frame and a frame with bru_inactive read only part of it; the
// rest holds the values documented here.
struct InterFrameParams {
    bool restricted_prediction_switch = false; // switch frames only
    // primary_ref_frame as read (a reference below NumTotalRefs or primary_ref_none), or
    // primary_ref_choose when signal_primary_ref_frame is 0. primary_ref_none for switch frames.
    uint8_t primary_ref_frame = primary_ref_choose;
    // disable_cross_frame_cdf_init as read; 0 where it is not (switch frames, TIP OBUs).
    bool disable_cross_frame_cdf_init = false;
    // explicitRefFrameMap with ref_frame_idx[0..num_total_refs): always for switch frames, and
    // with frame_explicit_ref_frame_map otherwise. Absent, get_ref_frames picks them.
    std::optional<std::vector<uint8_t>> ref_frame_idx;
    std::optional<BruParams> bru; // use_bru
    bool use_ref_frame_mvs = false;
    // ProjStep: tmvp_sample_step_minus_1 + 1, read with use_ref_frame_mvs, NumTotalRefs > 1
    // and superblocks larger than 64x64; 1 otherwise.
    uint8_t tmvp_sample_step = 1;
    std::optional<TipParams> tip; // TipFrameMode other than TIP_FRAME_DISABLED
    // opfl_refine_type: None, Switchable or All. Not read (None) with bru_inactive.
    OpflRefine opfl_refine = OpflRefine::None;
    // From here to motion_modes: read unless TIP_FRAME_AS_OUTPUT or bru_inactive, which hold
    // the sequence value, OnePel, EightTap and no motion modes.
    uint8_t max_drl_bits = 5; // max_drl_bits_minus_1 + 1, 1..5
    MvPrecision mv_precision = MvPrecision::OnePel; // FrameMvPrecision; OnePel with integer MVs
    InterpolationFilter interpolation_filter = InterpolationFilter::Switchable;
    // frame_enabled_motion_modes: the sequence's modes unless chosen per frame among them.
    MotionModes motion_modes;
    // allow_df_sub_pu: read for an INTER_FRAME with enable_df_sub_pu that is a TIP output frame
    // or is not coded lossless.
    bool allow_df_sub_pu = false;
    bool reference_select = false;
    bool skip_mode_present = false; // not in switch frames
    bool allow_bawp = false; // needs enable_bawp
    bool allow_warpmv_mode = false; // needs the frame's delta warp motion mode
    std::optional<GlobalMotionParams> global_motion; // use_global_motion; needs the tool
};

// The defaults describe a lossy closed loop key frame that is legal after the default
// SequenceHeader.
struct FrameHeader {
    // The OBU carrying the header: ClosedLoopKey or OpenLoopKey for a KEY_FRAME, RegularTileGroup
    // or LeadingTileGroup for an INTRA_ONLY_FRAME or an INTER_FRAME, Switch for a SWITCH_FRAME,
    // and RegularTip or LeadingTip for an INTER_FRAME with TIP_FRAME_AS_OUTPUT. A single picture
    // header uses ClosedLoopKey.
    ObuType obu_type = ObuType::ClosedLoopKey;
    FrameType frame_type = FrameType::Key;
    std::optional<uint8_t> long_term_id; // LongTermId of a KEY_FRAME, < 2^bits - 1
    // ref_long_term_id of an open loop key, at most 7. AVM's decoder also rejects an id that no
    // frame in the DPB carries (see Docs/avm-spec-divergences.md); that is the caller's to keep.
    std::vector<uint8_t> ref_long_term_ids;
    bool immediate_output = true; // immediate_output_frame; 0 for an open loop key
    bool implicit_output = false; // implicit_output_frame
    // OrderHint, the display order hint below 2^(DISPLAY_ORDER_HINT_BITS - 1). order_hint is
    // its low OrderHintBits bits, and get_disp_order_hint must give it back from the context.
    uint32_t order_hint = 0;
    uint32_t refresh_frame_flags = 0xFF; // bit i refreshes slot i < NumRefFrames (default 8)
    // frame_size_override_flag is written when the size differs from the maximum (switch frames
    // always signal it); an inter frame takes it from the first reference that is not
    // restricted and has the same size (found_ref) where it can.
    uint32_t frame_width = 1920;
    uint32_t frame_height = 1080;
    // screen_content_params() and intrabc_params(): not read by a TIP output frame or one with
    // bru_inactive, which hold 0, 0 and no intra block copy.
    bool allow_screen_content_tools = true;
    bool force_integer_mv = false; // 0 without screen content tools
    std::optional<IntraBcParams> intrabc; // allow_intrabc
    std::optional<InterFrameParams> inter; // INTER_FRAME and SWITCH_FRAME only
    // From here on, a TIP output frame reads only the quantizer (with enable_tip_explicit_qp)
    // and the tile info (with apply_deblocking_filter_tip) and a frame with bru_inactive reads
    // none of it but film_grain. Their quantizer is derived from the references otherwise, and
    // the other fields hold their defaults (filters, segmentation, quantizer matrices, delta q,
    // TCQ and parity hiding off, Select, 0).
    bool disable_cdf_update = false;
    TileInfo tile_info;
    QuantizationParams quantization;
    std::optional<SegmentationParams> segmentation; // segmentation_enabled
    std::optional<QmParams> qm; // using_qmatrix
    std::optional<uint8_t> delta_q_res; // delta_q_present with delta_q_res (0..3); base_q_idx > 0
    bool allow_tcq = true; // inferred from enable_tcq unless chosen per frame; 0 when lossless
    bool allow_parity_hiding = false;
    DeblockingParams deblocking;
    std::optional<GdfParams> gdf; // gdf_frame_enable
    std::optional<CdefParams> cdef; // cdef_frame_enable
    RestorationParams restoration;
    std::optional<CcsoParams> ccso; // ccso_frame_flag
    TxMode tx_mode = TxMode::Select; // ONLY_4X4 exactly for coded lossless frames
    uint8_t reduced_tx_set = 0; // 0..3
    std::optional<FilmGrainConfig> film_grain; // apply_grain
};

// A show existing frame (OBU_REGULAR_SEF or OBU_LEADING_SEF), AV2 spec 5.18.2.
struct ShowExistingFrameHeader {
    ObuType obu_type = ObuType::RegularSef;
    // A valid slot below NumRefFrames that is not restricted (AVM rejects one that is).
    uint8_t frame_to_show_map_idx = 0;
    // derive_sef_order_hint = 0 with the OrderHint sef_order_hint gives through
    // get_disp_order_hint; absent, the OrderHint is the slot's (derive_sef_order_hint = 1), which
    // needs a frame that was neither output nor marked for output.
    std::optional<uint32_t> order_hint;
    std::optional<FilmGrainConfig> film_grain; // apply_grain
};

// Layer ids of the OBUs that carry one frame. Spec 6.2.2 requires tlayer_id and mlayer_id to be
// at most max_tlayer_id and max_mlayer_id of the active sequence header.
struct FrameLayerIds {
    uint8_t tlayer_id = 0;
    uint8_t mlayer_id = 0;
    uint8_t xlayer_id = 0;
};

// What the reference frame update process (7.23) saved in one slot, as far as a frame header
// reads it.
struct ReferenceFrame {
    // RefCounter: slots that hold the same decoded frame carry the same value and must agree on
    // everything else.
    uint32_t counter = 0;
    FrameType frame_type = FrameType::Key; // RefFrameType
    // RefOrderHint, below 2^(DISPLAY_ORDER_HINT_BITS - 1), or restricted_order_hint after a
    // restricted switch frame marked the slot.
    int32_t order_hint = 0;
    uint32_t frame_width = 1920; // RefFrameWidth
    uint32_t frame_height = 1080; // RefFrameHeight
    bool immediate_output = true; // RefImmediateOutputFrame
    bool implicit_output = false; // RefImplicitOutputFrame
    bool shown = false; // already output by a show existing frame with derive_sef_order_hint
    uint8_t tlayer_id = 0; // RefTLayerId
    uint8_t mlayer_id = 0; // RefMLayerId
    uint16_t base_q_idx = 128; // RefBaseQIdx
    int8_t delta_q_u_ac = 0; // RefDeltaQUAc
    int8_t delta_q_v_ac = 0; // RefDeltaQVAc
    uint8_t num_total_refs = 0; // RefNumTotalRefs, at most REFS_PER_FRAME
    // SavedOrderHints and SavedGmParams; entries from num_total_refs on are not read.
    std::array<int32_t, refs_per_frame> saved_order_hints{};
    std::array<WarpParams, refs_per_frame> saved_gm_params{
        default_warp_params,
        default_warp_params,
        default_warp_params,
        default_warp_params,
        default_warp_params,
        default_warp_params,
        default_warp_params,
    };
    // RefFrameFiltersOn with RefFrameLrWienerNs and RefNumFilterClasses (luma); match indices
    // are not read.
    std::array<std::optional<WienerNsFrameFilters>, 3> frame_filters;
    // SavedCcsoPlanes with the saved parameters, and SavedCcsoLumaSizeLog2.
    std::array<std::optional<CcsoPlaneParams>, 3> ccso;
    uint8_t ccso_luma_size_log2 = 8;

    bool operator==(ReferenceFrame const&) const = default;
};

// The decoder state a frame header reads.
struct FrameHeaderContext {
    FrameLayerIds layers; // of the OBU that carries the frame
    // The reference slots; empty where RefValid is 0. Slots from NumRefFrames on are empty.
    std::array<std::optional<ReferenceFrame>, num_ref_frames> slots;
    // OlkRefresh of every embedded layer OR'ed: the slots open loop keys, and the regular frames
    // of their temporal unit, refreshed. A leading frame must not refresh them. A refresh
    // stores a frame in all of its slots at once, so it holds every slot of a frame or none.
    uint32_t olk_refresh = 0;
    // OlkEncountered with FirstPictureInTU 0: a regular frame in the temporal unit of an open
    // loop key references only slots in olk_refresh (AllowedFrames).
    bool in_olk_temporal_unit = false;
};

// Succeeds when a decoder reading the written header, after `sequence` and with `context`,
// reconstructs exactly `frame` and the result meets the bitstream conformance requirements of
// spec 6.17 that the headers and the reference state decide. Otherwise names the first rule
// `frame` breaks. Cross-OBU requirements (film grain model and quantizer matrix availability,
// level limits) are the caller's.
[[nodiscard]] std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
);

// The references a decoder derives while it reads an INTER_FRAME or SWITCH_FRAME header
// (AV2 spec 5.18.2, 7.7 and 7.8). Reference indices are -1 where the spec has NONE.
struct DerivedReferences {
    uint8_t num_total_refs = 0; // NumTotalRefs
    std::array<uint8_t, refs_per_frame> ref_frame_idx{}; // the slot of each reference
    // OrderHints: RefOrderHint of each reference, restricted_order_hint for a restricted one.
    std::array<int32_t, refs_per_frame> order_hints{};
    int8_t closest_past = -1; // ClosestPast
    int8_t closest_future = -1; // ClosestFuture
    int8_t furthest_future = -1; // FurthestFuture
    uint8_t num_past_refs = 0; // NumPastRefs
    uint8_t num_future_refs = 0; // NumFutureRefs
    // ClosestPast and ClosestFuture as motion_field_estimation (7.9) leaves them in a frame with
    // use_ref_frame_mvs: the references TIP interpolates between. -1 without use_ref_frame_mvs.
    int8_t tip_past = -1;
    int8_t tip_future = -1;
    // After set_primary_ref_frame_and_ctx: primary_ref_frame (a reference or primary_ref_none),
    // DerivedPrimaryRefFrame, the secondary reference choose_primary_secondary_ref_frame
    // picked, and disable_cross_frame_cdf_init.
    uint8_t primary_ref_frame = primary_ref_none;
    uint8_t derived_primary_ref_frame = primary_ref_none;
    uint8_t derived_secondary_ref_frame = primary_ref_none;
    bool disable_cross_frame_cdf_init = true;
};

[[nodiscard]] DerivedReferences derive_references(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) NY_PRE(frame.inter.has_value()) NY_PRE(validate(sequence, context, frame).has_value());

// frame_header_info(), AV2 spec 5.18.2.
void write_frame_header(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) NY_PRE(validate(sequence).has_value()) NY_PRE(validate(sequence, context, frame).has_value());

// Appends the OBU of `frame.obu_type` that starts the frame, on `context.layers`. A tile group
// OBU (spec 5.19) holds is_first_tile_group, the frame header, then for a frame with tile data
// tile_start_and_end_present_flag = 0 when the frame has more than one tile, bru_tile_active,
// byte alignment and `tile_group_payload` verbatim (the tile data of every tile, which the
// caller codes). A TIP OBU and a tile group OBU with bru_inactive end with trailing bits
// instead and carry no payload.
void write_frame_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    std::span<uint8_t const> tile_group_payload
) NY_PRE(validate(sequence).has_value()) NY_PRE(validate(sequence, context, frame).has_value());

// Like validate() above, for a show existing frame.
[[nodiscard]] std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    ShowExistingFrameHeader const& frame
);

// Appends the SEF OBU (frame_header(1) and trailing bits) on `context.layers`.
void write_show_existing_frame_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    ShowExistingFrameHeader const& frame
) NY_PRE(validate(sequence).has_value()) NY_PRE(validate(sequence, context, frame).has_value());

} // namespace nyav2
