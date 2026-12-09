// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/av2_common_int.h (FeatureFlags, CommonQuantParams,
// CommonTileParams), av2/common/seg_common.h, av2/common/cdef.h, av2/common/ccso.h

#pragma once

#include "Bitstream/bit_writer.hpp"
#include "Bitstream/frame_type.hpp"
#include "Bitstream/obu.hpp"
#include "Bitstream/sequence_header.hpp"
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

// AV2 spec 5.18 (syntax) and 6.17 (semantics): frame_header_info() for intra frames.
//
// Every field holds the value a decoder reconstructs, including values the bitstream does not
// carry: a syntax element that is absent (single picture header, monochrome, a disabled tool,
// a lossless frame) must hold the value the spec infers, and `validate` rejects anything else.
// Optional groups model an enable flag together with the syntax it guards.
//
// Covered: KEY_FRAME in a closed or open loop key OBU and INTRA_ONLY_FRAME in a regular or
// leading tile group OBU, cur_mfh_id 0, with every intra tool, tile info, quantization,
// segmentation, quantizer matrices, delta q, TCQ, parity hiding, deblocking, GDF, CDEF, loop
// restoration, CCSO, TX mode and the film grain config. Not covered: inter and switch frames,
// show existing, TIP, bridge and RAS frames, multi-frame headers and sequence-level tile info.
// An intra frame reads no decoder state (NumTotalRefs is 0 and primary_ref_frame is
// PRIMARY_REF_NONE), so there is no context argument yet; for the frame-level Wiener filters
// that means no temporal_pred_flag and no reference frame filters.

inline constexpr int max_qm_count = 4; // pic_qm_num_minus_1 + 1
inline constexpr int max_tile_cols = 64; // MAX_TILE_COLS
inline constexpr int max_tile_rows = 64; // MAX_TILE_ROWS
inline constexpr uint8_t ccso_max_band_log2 = 6; // log2(CCSO_BAND_NUM)
// The most ccso_offset_idx values of one plane: 3 * 3 input intervals times 8 bands. Band offset
// only coding uses at most CCSO_BAND_NUM.
inline constexpr int ccso_max_offsets = 72;

// AV2 spec 5.18.3.4
struct IntraBcParams {
    bool allow_global = false; // allow_global_intrabc; only intra frames signal it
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
    uint8_t tile_size_bytes = 4; // 1..4; read only with more than one tile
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
    bool update_map = true; // inferred 1 for intra frames
    bool temporal_update = false; // inferred 0 for intra frames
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
    // matchIndices[c], the filter class c is predicted from: 0 is the all-zero filter, 1 to c
    // the filter of class m - 1, and from NumFilterClasses to 63 the pixel classified filter
    // Shuffled_Index[m - NumFilterClasses] of set 0 (luma only, and not when lr_tools_disable
    // turns RESTORE_PC_WIENER off). An intra frame has no reference frame filters.
    uint8_t match_index = 0;
    // FrameLrWienerNs[plane][c], each in its range; entries past the plane's count are 0.
    // merged_param is written as 1 exactly when they equal the predicted filter.
    WienerNsCoeffs coeffs{};

    bool operator==(WienerNsFrameClass const&) const = default;
};

// frame_filters_on[plane] = 1 with temporal_pred_flag 0: the filters every WienerNonsep unit of
// the plane uses.
struct WienerNsFrameFilters {
    // NumFilterClasses: 1, 2, 3, 4, 6, 8, 12 or 16 for luma, 1 for chroma.
    uint8_t num_classes = 1;
    // Classes from num_classes on are value-initialised.
    std::array<WienerNsFrameClass, wiener_ns_classes> classes{};
};

// AV2 spec 5.18.7.11 for an intra frame. LoopRestorationSize[0] is
// RESTORATION_TILESIZE_MAX >> luma_unit_shift and LoopRestorationSize[1] is
// (RESTORATION_TILESIZE_MAX >> Max(SubsamplingX, SubsamplingY)) >> chroma_unit_shift. A shift
// is 3 when no plane of its kind uses restoration.
struct RestorationParams {
    std::array<RestorationType, 3> types{}; // FrameRestorationType; None beyond NumPlanes
    uint8_t luma_unit_shift = 3;
    uint8_t chroma_unit_shift = 3;
    // frame_filters_on: only for a plane of type WienerNonsep or Switchable.
    std::array<std::optional<WienerNsFrameFilters>, 3> frame_filters;
};

// The signaled CCSO parameters of one plane, AV2 spec 5.18.7.12 (reuse_ccso is 0 for intra).
struct CcsoPlaneParams {
    bool bo_only = false; // ccso_bo_only
    uint8_t scale_idx = 0; // 0..3
    uint8_t quant_idx = 0; // 0..3; 0 with bo_only
    uint8_t ext_filter = 0; // 0..6; 0 with bo_only
    bool edge_clf = false; // 0 with bo_only or a zero CCSO_Quant_Sz
    uint8_t max_band_log2 = 0; // 1 << max_band_log2 <= CCSO_BAND_NUM; at most 3 without bo_only
    // ccso_offset_idx (0..7) in syntax order: d0, d1, then band. Entries past the count are 0.
    std::array<uint8_t, ccso_max_offsets> offset_idx{};
};

// ccso_planes[plane] with its parameters; planes beyond NumPlanes are absent.
struct CcsoParams {
    std::array<std::optional<CcsoPlaneParams>, 3> planes;
};

// film_grain_config() with apply_grain = 1.
struct FilmGrainConfig {
    uint8_t model_id = 0; // fgm_id, 0..7
    uint16_t grain_seed = 0;
};

// The defaults describe a lossy closed loop key frame that is legal after the default
// SequenceHeader.
struct FrameHeader {
    // The OBU carrying the header: ClosedLoopKey or OpenLoopKey for a KEY_FRAME, RegularTileGroup
    // or LeadingTileGroup for an INTRA_ONLY_FRAME. A single picture header uses ClosedLoopKey.
    ObuType obu_type = ObuType::ClosedLoopKey;
    FrameType frame_type = FrameType::Key;
    std::optional<uint8_t> long_term_id; // LongTermId of a KEY_FRAME, < 2^bits - 1
    // ref_long_term_id of an open loop key, at most 7. AVM's decoder also rejects an id that no
    // frame in the DPB carries (see Docs/avm-spec-divergences.md); that is the caller's to keep.
    std::vector<uint8_t> ref_long_term_ids;
    bool immediate_output = true; // immediate_output_frame; 0 for an open loop key
    bool implicit_output = false; // implicit_output_frame
    uint32_t order_hint = 0; // order_hint, OrderHintBits bits
    uint32_t refresh_frame_flags = 0xFF; // bit i refreshes slot i < NumRefFrames (default 8)
    uint32_t frame_width = 1920; // frame_size_override_flag is written when the size differs
    uint32_t frame_height = 1080; // from the maximum
    bool allow_screen_content_tools = true;
    bool force_integer_mv = false; // 0 without screen content tools
    std::optional<IntraBcParams> intrabc; // allow_intrabc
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

// Succeeds when a decoder reading the written header, after `sequence`, reconstructs exactly
// `frame` and the result meets the bitstream conformance requirements of spec 6.17 that the two
// headers alone decide. Otherwise names the first rule `frame` breaks. Cross-OBU requirements
// (film grain model and quantizer matrix availability, level limits) are the caller's.
[[nodiscard]] std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeader const& frame
);

// frame_header_info(), AV2 spec 5.18.2.
void write_frame_header(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) NY_PRE(validate(sequence).has_value()) NY_PRE(validate(sequence, frame).has_value());

// Layer ids of the OBUs that carry one frame. Spec 6.2.2 requires tlayer_id and mlayer_id to be
// at most max_tlayer_id and max_mlayer_id of the active sequence header.
struct FrameLayerIds {
    uint8_t tlayer_id = 0;
    uint8_t mlayer_id = 0;
    uint8_t xlayer_id = 0;
};

// Appends a tile group OBU (spec 5.19) that starts the frame: is_first_tile_group, the frame
// header, tile_start_and_end_present_flag = 0 when the frame has more than one tile, and byte
// alignment, then `tile_group_payload` verbatim (the tile data of every tile, which the caller
// codes). The OBU carries `frame.obu_type` on `layers`.
void write_frame_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    FrameLayerIds layers,
    std::span<uint8_t const> tile_group_payload
) NY_PRE(validate(sequence).has_value()) NY_PRE(validate(sequence, frame).has_value())
    NY_PRE(layers.tlayer_id <= sequence.layers.max_tlayer_id)
        NY_PRE(layers.mlayer_id <= sequence.layers.max_mlayer_id)
            NY_PRE(layers.xlayer_id < global_xlayer_id);

} // namespace nyav2
