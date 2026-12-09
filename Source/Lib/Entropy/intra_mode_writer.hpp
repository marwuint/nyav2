// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/reconintra.c, av2/common/reconintra.h,
// av2/common/pred_common.h, av2/common/pred_common.c, av2/common/av2_common_int.h,
// av2/common/cfl.h, av2/common/intra_dip.h, av2/encoder/palette.c

#pragma once

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

// Mode info of a block in an intra frame: AV2 spec 5.20.5.3 (intra_frame_mode_info) and the
// syntax it calls (5.20.5.4 to 5.20.5.11, 5.20.7.9, 5.20.7.32, 5.20.8.1, 5.20.10.1 to
// 5.20.10.3), with the CDF selection of 8.3.2. The intra block mode info of an inter frame
// (5.20.7.5) and the filter and segment syntax every block shares are exposed for
// `inter_mode_writer.hpp`.
//
// The writer takes the block's decisions and the neighbour values the contexts read in one
// struct. The neighbour values are what the spec stores per 4x4 unit after a block is decoded
// (`IntraJointModes`, `FscModes`, `UsesMrls`, `UseDip`, `UVCfls`, `SegmentIds`, `cdef_idx`,
// `CcsoBlks`, `PaletteSizes`, `PaletteColors`); the caller looks them up at the positions
// 8.3.2 names.
//
// An intra block copy block (use_intrabc 1) codes skip_flag and the block vector syntax of
// `mv_writer.hpp` (write_intrabc_info). Its predicted vector and the conformance check on the
// resulting vector are the caller's.

namespace nyav2 {

// Lossless DPCM prediction (spec use_dpcm_y / dpcm_mode_y and the UV pair).
enum class Dpcm : uint8_t {
    Off,
    Vertical, // dpcm_mode 0; the block predicts as V_PRED
    Horizontal, // dpcm_mode 1; the block predicts as H_PRED
};

// AVM: CFL_TYPE; spec cfl_index. The numeric values are the coded ones.
enum class CflType : uint8_t {
    Explicit, // CFL_EXPLICIT: alphas are coded
    DerivedAlpha, // alpha derived from the neighbouring samples
    MultiHypothesis, // CFL_MULTI (AVM CFL_MULTI_PARAM): MHCCP, a direction is coded
};

// AVM: LUMA_MODE_COUNT. Values of IntraJointMode: 5 non-directional modes and 8 directional
// modes with 7 angle deltas each.
inline constexpr int luma_joint_mode_count = 61;
// AVM: NON_DIRECTIONAL_MODES_COUNT.
inline constexpr int non_directional_mode_count = 5;
// AVM: TOTAL_ANGLE_DELTA_COUNT and MAX_ANGLE_DELTA.
inline constexpr int angle_delta_count = 7;
inline constexpr int max_angle_delta = 3;
// AVM: INTRA_MODE_SETS, LUMA_INTRA_MODE_INDEX_COUNT (spec MODE_INDEX_COUNT),
// LUMA_INTRA_MODE_OFFSET_COUNT, FIRST_MODE_COUNT and SECOND_MODE_COUNT.
inline constexpr int intra_mode_set_count = 4;
inline constexpr int luma_mode_index_count = 8;
inline constexpr int luma_mode_offset_count = 6;
inline constexpr int first_mode_count = 13;
inline constexpr int second_mode_count = 16;
// AVM: CHROMA_INTRA_MODE_INDEX_COUNT; spec CHROMA_MODE_COUNT.
inline constexpr int chroma_mode_index_count = 8;
// Spec UV_INTRA_MODES_CFL_NOT_ALLOWED: the chroma modes `uv_mode` codes.
inline constexpr int chroma_mode_list_size = 13;
// AVM: MRL_LINE_NUMBER; values of mrl_index.
inline constexpr int mrl_line_count = 4;
// AVM: MHCCP_MODE_NUM; values of cfl_mh_dir.
inline constexpr int mhccp_direction_count = 3;
// AVM: CFL_ALPHABET_SIZE; largest |CflAlphaU| and |CflAlphaV|.
// AVM: MAX_SEGMENTS_8.
inline constexpr int segment_id_alphabet_size = 8;
// AVM: DELTA_Q_SMALL.
inline constexpr int delta_q_small = 7;
// Largest |delta_qindex| the escape code reaches: 3 bits of rem_bits, at most 8 more bits.
inline constexpr int max_delta_qindex = 255 + 256 + delta_q_small - 2;
// Spec CcsoLumaSizeLog2 is 6, 7 or 8; GdfBlkSize is 64 or larger.
inline constexpr int min_ccso_unit_log2 = 6;
inline constexpr int max_ccso_unit_log2 = 8;
inline constexpr int min_gdf_block_size = 64;
// AVM: PALETTE_MIN_SIZE and PALETTE_MAX_SIZE.
inline constexpr int palette_min_size = 2;
inline constexpr int palette_max_size = 8;
// AVM: INTRA_DIP_MODE_CNT.
inline constexpr int dip_mode_count = 6;

// Sequence and frame header values the syntax reads.
struct IntraFrameTools {
    BlockSize sb_size = BlockSize::Block128x128; // SbSize
    BitDepth bit_depth = BitDepth::Eight;
    bool monochrome = false;
    int ss_x = 1; // SubsamplingX
    int ss_y = 1; // SubsamplingY
    // Sequence header tool flags.
    bool enable_mrls = false;
    bool enable_idtx_intra = false; // forward skip coding (fsc_mode)
    bool enable_cfl_intra = false;
    bool enable_mhccp = false;
    bool enable_intra_dip = false;
    // Frame header.
    bool allow_screen_content_tools = false;
    bool allow_intrabc = false;
    // Segmentation (5.9.14). An intra frame always codes the map.
    bool segmentation_enabled = false;
    bool segid_preskip = false; // SegIdPreSkip
    bool enable_ext_seg = false;
    int last_active_segid = 0; // LastActiveSegId
    std::array<bool, max_segments> lossless{}; // LosslessArray
    // Loop filter signalling. Each is false when the frame codes no per-block flags, for
    // example in a coded lossless frame.
    bool gdf_per_block = false; // gdf_frame_enable && gdf_per_block
    int gdf_block_size = min_gdf_block_size; // GdfBlkSize, in luma samples
    bool cdef_frame_enable = false;
    int cdef_strengths = 1; // CdefStrengths
    bool enable_ccso = false; // ccso_frame_flag
    std::array<bool, 3> ccso_planes{}; // intra frames never reuse (sb_reuse_ccso is 0)
    int ccso_unit_log2 = max_ccso_unit_log2; // CcsoLumaSizeLog2
    bool delta_q_present = false;
    // FrameIsIntra. False when an inter frame codes an intra block (write_intra_block_mode_info):
    // the fsc_mode context and CflAllowedInSdp then differ.
    bool frame_is_intra = true;
    bool cdef_on_skip = false; // cdef_on_skip_txfm_frame_enable
    // FeatureEnabled[ segment ][ SEG_LVL_SKIP ] and [ SEG_LVL_GLOBALMV ].
    std::array<bool, max_segments> seg_skip{};
    std::array<bool, max_segments> seg_globalmv{};
};

// SegmentIds of the 4x4 units above-left, above and left of the block, or -1 where the
// spec's AvailU / AvailL rule out the read (5.20.5.8).
struct SegmentNeighbours {
    int above_left = -1;
    int above = -1;
    int left = -1;
};

// What 8.3.2 reads from one entry of NPos (5.20.4, add_neighbor): at most two spatial
// neighbours in the superblock row. Each context sums over the entries, so a missing
// neighbour is a value-initialised entry.
struct IntraNeighbour {
    bool fsc_mode = false; // FscModes
    int uses_mrl = 0; // UsesMrls: 0, 1 (mrl_index > 0) or 2 (and mrl_sec_index)
    bool use_dip = false; // UseDip
    // An intra block copy block: RefFrames[0] is INTRA_FRAME and IsInters is 1. Its FscModes,
    // UsesMrls and UseDip are 0.
    bool intrabc = false;
};

// A luma palette: PaletteSizeY colors (palette_colors_y), ascending, distinct and below
// 1 << BitDepth. Size 0 is no palette.
struct Palette {
    int size = 0;
    std::array<uint16_t, palette_max_size> colors{};
};

// The luma prediction decision.
struct LumaModeSyntax {
    PredictionMode mode = PredictionMode::Dc; // YMode
    int angle_delta = 0; // AngleDeltaY
    Dpcm dpcm = Dpcm::Off; // lossless only; then `mode` is V or H and the delta 0
    bool fsc_mode = false;
    int mrl_index = 0;
    bool mrl_sec_index = false; // AVM multi_line_mrl
    // Data-driven intra prediction (5.20.7.9), for a DC_PRED block without a palette.
    bool use_dip = false;
    bool dip_transpose = false;
    int dip_mode = 0; // below dip_mode_count
};

// The chroma prediction decision.
struct ChromaModeSyntax {
    UvPredictionMode mode = UvPredictionMode::Dc; // UVMode
    Dpcm dpcm = Dpcm::Off; // lossless only; then `mode` is V or H
    CflType cfl_type = CflType::Explicit; // read when `mode` is Cfl
    int mh_dir = 0; // cfl_mh_dir, read for MultiHypothesis
    int alpha_u = 0; // CflAlphaU, -8 to 8, read for Explicit
    int alpha_v = 0; // CflAlphaV; not both zero
};

// Per-block loop filter signalling (5.20.10) and the quantizer delta (5.20.5.11). A value is
// written only by the block the syntax picks; see the `*_coded` functions.
struct BlockFilterSyntax {
    bool use_gdf = false;
    // cdef_idx of the block's 64x64 unit, below CdefStrengths. Set only on the first block
    // whose top-left lies in a unit no earlier block of the superblock covered (spec
    // cdef_idx[ r ][ c ] == -1): with AV2's partitions that need not be the unit's corner.
    std::optional<int> cdef_index;
    std::array<bool, 3> ccso_blk{}; // per plane
    int delta_qindex = 0; // reduced delta: (CurrentQIndex - previous) >> delta_q_res
    // Neighbour values. cdef_idx of the unit to the left and above, nullopt where 8.3.2 does
    // not read it, -1 where it holds no index.
    std::optional<int> cdef_left;
    std::optional<int> cdef_above;
    // CcsoBlks of the unit to the left, nullopt where 8.3.2 does not read it.
    std::array<std::optional<bool>, 3> ccso_left{};
};

struct IntraBlockSyntax {
    IntraFrameTools tools;
    // MiSize: the block of the tree being coded, in luma samples.
    BlockSize size = BlockSize::Block8x8;
    TreeType tree = TreeType::Shared;
    int mi_row = 0; // MiRow and MiCol, in 4x4 luma units
    int mi_col = 0;
    // The block carries the chroma of its area (AVM is_chroma_ref); a 4xN or Nx4 block in a
    // shared tree may leave it to a later block. Ignored for the luma tree and monochrome.
    bool is_chroma_ref = true;
    BlockSize chroma_size = BlockSize::Block8x8; // ChromaMiSize, in luma samples
    bool cfl_allowed_in_sdp = true; // CflAllowedInSdp; read for the chroma tree only
    int segment_id = 0;
    SegmentNeighbours segment_neighbours;
    BlockFilterSyntax filters;
    LumaModeSyntax luma;
    ChromaModeSyntax chroma;
    // IntraJointModes at the get_joint_mode(0) and get_joint_mode(1) positions: bottom-left
    // of the left column and top-right of the above row; DC_PRED (0) where not inside.
    int left_joint_mode = 0;
    int above_joint_mode = 0;
    std::array<IntraNeighbour, 2> neighbours{};
    // UVCfls above and left of the chroma block (false where AvailUChroma / AvailLChroma is 0).
    bool chroma_above_cfl = false;
    bool chroma_left_cfl = false;
    // The block's palette; size 0 unless palette_allowed.
    Palette palette;
    // PaletteSizes and PaletteColors above and left of the block's top-left 4x4 unit, which
    // get_palette_cache merges. Size 0 for the left one where AvailL is 0; the above one is
    // ignored in the top row of each 64x64 area.
    Palette above_palette;
    Palette left_palette;
    // Intra block copy (use_intrabc), where intrabc_flag_coded holds. The block then codes
    // skip_flag and `intrabc`, and no intra modes, palette or DIP.
    bool use_intrabc = false;
    IntrabcSyntax intrabc;
    // skip_flag. Read for an intra block copy block (and an inter block of an inter frame); an
    // intra block has 0.
    bool skip = false;
    // Skips of the NPosBuf entries, the skip_flag context; false for a missing entry.
    std::array<bool, 2> neighbour_skips{};
    // RegionType == INTRA_REGION: the block lies in an extended SDP region of an inter frame.
    bool intra_region = false;
};

// IntraJointMode (AVM joint_y_mode_delta_angle) of a luma mode and angle delta: the
// Reordered_Y_Mode index for a non-directional mode; for a directional mode
// 5 + 7 * (index - 5) + angle_delta + 3.
[[nodiscard]] int
luma_joint_mode(PredictionMode mode, int angle_delta) NY_PRE(is_intra_mode(mode)) NY_PRE(
    angle_delta >= -max_angle_delta && angle_delta <= max_angle_delta
) NY_PRE(is_directional_mode(mode) || angle_delta == 0);

// Spec get_intra_y_mode_set as a table: entry modeIdx is the IntraJointMode that modeIdx
// codes. AVM: get_y_intra_mode_set (left first, then above).
[[nodiscard]] std::array<uint8_t, luma_joint_mode_count>
luma_mode_list(BlockSize size, int left_joint_mode, int above_joint_mode) NY_PRE(is_valid(size)) NY_PRE(
    left_joint_mode >= 0 && left_joint_mode < luma_joint_mode_count
) NY_PRE(above_joint_mode >= 0 && above_joint_mode < luma_joint_mode_count);

// Spec get_intra_uv_mode_set as a table: entry i is the UVMode that uv_mode (plus uv_mode_idx)
// equal to i codes. AVM: get_uv_intra_mode_set.
[[nodiscard]] std::array<UvPredictionMode, chroma_mode_list_size> chroma_mode_list(
    PredictionMode y_mode
) NY_PRE(is_intra_mode(y_mode));

// 8.3.2 y_mode_index and y_mode_offset: how many of the two get_joint_mode neighbours are
// directional.
[[nodiscard]] int y_mode_index_context(int left_joint_mode, int above_joint_mode);

// 8.3.2 fsc_mode: the FscModes sum (in an intra frame or region), and Fsc_Bsize_Groups.
[[nodiscard]] int fsc_mode_context(std::array<IntraNeighbour, 2> const& neighbours);
// The fsc_mode context of the block: the sum where FrameIsIntra or RegionType is INTRA_REGION,
// 3 otherwise.
[[nodiscard]] int fsc_mode_context(IntraBlockSyntax const& block);
[[nodiscard]] int fsc_size_group(BlockSize size) NY_PRE(is_valid(size));

// 8.3.2 mrl_index and mrl_sec_index.
[[nodiscard]] int mrl_index_context(std::array<IntraNeighbour, 2> const& neighbours);
[[nodiscard]] int mrl_sec_index_context(std::array<IntraNeighbour, 2> const& neighbours);

// 8.3.2 use_dip.
[[nodiscard]] int dip_context(std::array<IntraNeighbour, 2> const& neighbours);

// 8.3.2 use_intrabc.
[[nodiscard]] int intrabc_context(std::array<IntraNeighbour, 2> const& neighbours);

// 8.3.2 skip_flag: the Skips of NPosBuf, plus 3 (SKIP_CONTEXTS / 2) for a skip mode block.
[[nodiscard]] int skip_context(std::array<bool, 2> const& neighbour_skips, bool skip_mode);

// 5.20.5.12 seg_feature_active for the block's segment.
[[nodiscard]] bool segment_skip_active(IntraBlockSyntax const& block);
[[nodiscard]] bool segment_globalmv_active(IntraBlockSyntax const& block);

// HasLosslessSegment (5.18.2): a lossless segment among the MaxSegments of the frame.
[[nodiscard]] bool has_lossless_segment(IntraFrameTools const& tools);

// 5.20.5.10: whether skip_flag is coded (it is inferred 1 when SegIdPreSkip and the segment
// has SEG_LVL_SKIP).
[[nodiscard]] bool skip_flag_coded(IntraBlockSyntax const& block);

// 5.20.5.8: whether read_segment_id codes the id, given skip_flag when it runs (0 before
// read_skip). A skipped block of a frame without a lossless segment takes the predicted id.
[[nodiscard]] bool segment_id_coded(IntraFrameTools const& tools, bool skip_flag);

// 8.3.2 is_cfl.
[[nodiscard]] int is_cfl_context(bool chroma_above_cfl, bool chroma_left_cfl);

// AVM size_group_lookup (spec Size_Group): the cfl_mh_dir context.
[[nodiscard]] int size_group(BlockSize size) NY_PRE(is_valid(size));

// 5.20.5.8: the predicted segment id and the context of seg_id_ext_flag and segment_id.
struct SegmentPrediction {
    int pred = 0;
    int context = 0;
};

[[nodiscard]] SegmentPrediction predict_segment_id(SegmentNeighbours const& neighbours);

// AVM av2_neg_interleave: the coded value of `segment_id` around `pred`; the inverse of the
// spec's neg_deinterleave.
[[nodiscard]] int neg_interleave(int segment_id, int pred, int max) NY_PRE(max >= 1) NY_PRE(
    segment_id >= 0 && segment_id < max
) NY_PRE(pred >= 0 && pred < max);

// 8.3.2 cdef_index0.
[[nodiscard]] int cdef_index0_context(std::optional<int> left, std::optional<int> above);

// 8.3.2 ccso_blk.
[[nodiscard]] int ccso_context(std::optional<bool> left);

// 5.20.5.5 allow_fsc_intra.
[[nodiscard]] bool fsc_allowed(IntraFrameTools const& tools, BlockSize size) NY_PRE(
    is_valid(size)
);

// 5.20.5.6 cflAllowed and is_mhccp_allowed.
[[nodiscard]] bool cfl_allowed(IntraBlockSyntax const& block);
[[nodiscard]] bool mhccp_allowed(IntraBlockSyntax const& block);

// 5.20.5.3 and 5.20.8.1: whether the block codes has_palette_y.
[[nodiscard]] bool palette_allowed(IntraBlockSyntax const& block);

// 5.20.8.1 get_palette_cache: the above and left colors interleaved, repeats kept.
struct PaletteCache {
    int size = 0;
    std::array<uint16_t, size_t{2} * palette_max_size> colors{};
};

[[nodiscard]] PaletteCache palette_cache(IntraBlockSyntax const& block);

// 5.20.7.9: whether the block codes use_dip.
[[nodiscard]] bool dip_allowed(IntraBlockSyntax const& block);

// 5.20.5.3: whether the block codes use_intrabc.
[[nodiscard]] bool intrabc_flag_coded(IntraBlockSyntax const& block);

// Whether the block carries the chroma mode syntax (HasChroma in 5.20.5.3).
[[nodiscard]] bool codes_chroma(IntraBlockSyntax const& block);

// Which block writes each piece of per-block filter signalling.
[[nodiscard]] bool gdf_flag_coded(IntraBlockSyntax const& block);
[[nodiscard]] bool cdef_index_coded(IntraBlockSyntax const& block);
[[nodiscard]] bool ccso_flags_coded(IntraBlockSyntax const& block);
[[nodiscard]] bool delta_qindex_coded(IntraBlockSyntax const& block);

// `Encoder` is `RangeEncoder`, or `CostCounter` (rate_estimator.hpp) to cost the syntax
// without coding it; the .cpp instantiates both.
// 5.20.5.8 read_segment_id (AVM write_segment_id): the coded id, or nothing where
// segment_id_coded is false (the block must then carry the predicted id). `skip_flag` is its
// value when read_segment_id runs.
template<class Encoder>
void write_segment_id(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block,
    bool skip_flag
);

// The filter and quantizer signalling of a luma or shared tree block (5.20.5.3 and 5.20.7.1):
// read_gdf, read_cdef, read_ccso and read_delta_qindex.
template<class Encoder>
void write_block_filters(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block);

// The intra modes of a block that is not an intra block copy block: read_intra_y_mode for the
// luma and shared trees, read_intra_uv_mode and read_cfl_alphas where the block has chroma,
// palette_mode_info and dip_mode_info. This is the body of 5.20.7.5 (intra_block_mode_info of
// an inter frame) and the tail of 5.20.5.3.
template<class Encoder>
void write_intra_block_mode_info(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block
) NY_PRE(is_valid(block.size)) NY_PRE(!block.use_intrabc)
    NY_PRE(!block.luma.use_dip || dip_allowed(block))
        NY_PRE(block.luma.dip_mode >= 0 && block.luma.dip_mode < dip_mode_count)
            NY_PRE(block.palette.size == 0 || palette_allowed(block))
                NY_PRE(block.palette.size == 0
                        || (block.palette.size >= palette_min_size
                            && block.palette.size <= palette_max_size));

// Whether an intra block copy block is legal syntax: the flag is coded, the vector syntax is
// codable, and the block has no intra-only tool.
[[nodiscard]] bool intrabc_block_codable(IntraBlockSyntax const& block);

// Writes every symbol of the block's mode info in an intra frame and adapts the CDFs. The
// block's decisions must be legal for its size, tree and the frame tools; the contracts check
// that each coded value is in range.
template<class Encoder>
void write_intra_frame_mode_info(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block
) NY_PRE(is_valid(block.size)) NY_PRE(block.tools.frame_is_intra)
    NY_PRE(!block.use_intrabc || intrabc_block_codable(block))
        NY_PRE(!block.luma.use_dip || dip_allowed(block))
            NY_PRE(block.luma.dip_mode >= 0 && block.luma.dip_mode < dip_mode_count)
                NY_PRE(block.palette.size == 0 || palette_allowed(block))
                    NY_PRE(block.palette.size == 0
                            || (block.palette.size >= palette_min_size
                                && block.palette.size <= palette_max_size));

} // namespace nyav2
