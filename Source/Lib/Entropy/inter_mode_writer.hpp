// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/decoder/decodemv.c, av2/common/pred_common.h,
// av2/common/pred_common.c, av2/common/mvref_common.h, av2/common/av2_common_int.h,
// av2/common/blockd.h

#pragma once

#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>

// Mode info of a block in an inter frame: AV2 spec 5.20.7.1 (inter_frame_mode_info) and the
// syntax it calls (5.20.5.9, 5.20.5.10, 5.20.7.2 to 5.20.7.19), the region_type of extended
// SDP (5.20.3.1), with the CDF selection of 8.3.2. Intra blocks reuse `intra_mode_writer.hpp`,
// motion vector differences and intra block copy `mv_writer.hpp`.
//
// The writer takes the block's decisions, the frame values and the neighbour values the contexts
// read as plain data. Motion vector prediction is the caller's: the syntax reads the results of
// find_mode_ctx (NewMvContext, WarpMvCount, WarpSampleFound) and the caller passes the
// differences from its predicted vectors.
//
// The order of an inter block (5.20.7.1 and 5.20.7.6): segment id before skip (SegIdPreSkip),
// skip_mode, is_inter, use_intrabc, skip_flag, segment id after skip, the filter signalling,
// then tip_mode, comp_mode, comp_ref or single_ref, the prediction mode (compound_mode_same_refs,
// or is_joint and compound_mode_non_joint, or tip_pred_mode, or is_warp and warp_mv, or
// single_mode), use_optflow, use_amvd, the BAWP flags, the motion mode (use_extend_warp,
// use_local_warp, inter_intra with its mode and wedge), warp_idx, warpmv_with_mvd,
// jmvd_scale_mode, drl_mode, use_most_probable_precision and pb_mv_precision, the differences,
// the warp deltas, warp_inter_intra, use_refinemv, comp_group_idx with compound_type and its
// wedge or mask, cwp_idx and interp_filter.

namespace nyav2 {

// Spec MAX_WARP_REF_CANDIDATES: warp_idx codes at most this minus one bits.
inline constexpr int max_warp_ref_candidates = 4;
// Spec MAX_CWP_NUM: cwp_idx codes at most this minus one bits.
inline constexpr int max_cwp_count = 5;
// AVM JOINT_NEWMV_SCALE_FACTOR_CNT and JOINT_AMVD_SCALE_FACTOR_CNT: values of jmvd_scale_mode.
inline constexpr int jmvd_scale_mode_count = 5;
inline constexpr int jmvd_amvd_scale_mode_count = 3;
// AVM EXPLICIT_BAWP_SCALE_CNT: values of explicit_bawp_scale.
inline constexpr int explicit_bawp_scale_count = 2;
// Spec WARP_DELTA_NUM_SYMBOLS_LOW and _HIGH.
inline constexpr int warp_delta_symbols_low = 8;
inline constexpr int warp_delta_symbols_high = 8;
// Spec MAX_REF_MV_STACK_SIZE: max_drl_bits_minus_1 + 1 is below it.
inline constexpr int max_ref_mv_stack_size = 6;
// AVM WARPMV_MODE_CONTEXT: values of WarpMvCount the is_warp CDF distinguishes.
inline constexpr int warp_mv_contexts = 5;
// AVM INTER_MODE_CONTEXTS: values of NewMvContext.
inline constexpr int new_mv_contexts = 5;

// Frame values of an inter frame that the block syntax reads. The sequence and frame values the
// intra syntax reads stay in `IntraBlockSyntax::tools`, with frame_is_intra false.
struct InterFrameTools {
    int num_total_refs = max_inter_refs; // NumTotalRefs, 1 to 7
    int num_same_ref_compound = 0; // NumSameRefCompound
    int order_hint = 0; // OrderHint
    // OrderHints[ i ] of the references, -1 (RESTRICTED_OH) for a restricted one.
    std::array<int, max_inter_refs> ref_order_hints{};
    std::array<bool, max_inter_refs> ref_scaled{}; // is_scaled( i, 0 ): the size differs
    std::array<bool, max_inter_refs> global_motion{}; // GmType[ i ] > IDENTITY
    int furthest_future = no_ref_frame; // FurthestFuture (7.8)
    int skip_seg_frame = 0; // SkipSegFrame (7.8): the reference of a SEG_LVL_SKIP or GLOBALMV block
    bool switch_frame = false; // FrameType == SWITCH_FRAME
    bool reference_select = false;
    bool skip_mode_present = false;
    bool tip_enabled = false; // TipFrameMode != TIP_FRAME_DISABLED
    bool allow_warpmv_mode = false;
    bool enable_six_param_warp_delta = false;
    std::array<bool, motion_mode_count> enabled_motion_modes{}; // frame_enabled_motion_modes
    OpflRefine opfl_refine = OpflRefine::None; // opfl_refine_type, never Auto
    bool enable_refinemv = false;
    bool enable_cwp = false;
    bool enable_masked_compound = false;
    bool allow_bawp = false;
    bool enable_adaptive_mvd = false;
    bool enable_mvd_sign_derive = false;
    bool force_integer_mv = false; // also limits FrameMvPrecision to OnePel
    MvPrecision frame_precision = MvPrecision::EighthPel; // FrameMvPrecision
    bool per_block_precision = false; // enable_flex_mvres && UsePerBlockMvPrecision
    int max_drl_bits = 1; // max_drl_bits_minus_1 + 1
    std::optional<InterpFilter> interpolation_filter; // nullopt: SWITCHABLE
    bool segmentation_update_map = true; // segmentation_update_map
    bool segmentation_temporal_update = false;
};

// What 8.3.2 reads from one entry of NPos or NPosBuf (5.20.4.1, add_neighbor): the values the
// spec stores per 4x4 unit after a block is decoded.
struct InterNeighbour {
    std::array<int, 2> ref_frames{intra_frame, no_ref_frame}; // RefFrames (NRefFrame)
    bool is_inter = false; // IsInters, 1 for an intra block copy block
    bool skip_mode = false; // SkipModes
    bool skip = false; // Skips
    bool use_amvd = false; // UsesAmvds
    int comp_group_idx = 0; // CompGroupIdxs
    InterpFilter interp_filter = InterpFilter::EightTap; // InterpFilters
    MotionMode motion_mode = MotionMode::Simple; // MotionModes
    bool use_most_probable_precision = false; // UseMostProbablePrecisions
    MvPrecision precision = MvPrecision::EighthPel; // MvPrecisions
};

// NPos or NPosBuf: at most two entries.
struct InterNeighbours {
    std::array<InterNeighbour, 2> entries{};
    int count = 0; // NNum or NNumBuf

    [[nodiscard]] std::span<InterNeighbour const> list() const NY_PRE(count >= 0 && count <= 2) {
        return std::span(entries).first(static_cast<size_t>(count));
    }
};

// The segment id syntax of an inter frame (5.20.7.2) beyond read_segment_id.
struct InterSegmentSyntax {
    int predicted = 0; // get_segment_id( ): the smallest PrevSegmentIds under the block
    // seg_id_predicted, coded with segmentation_temporal_update for a block that is not skipped
    // (or whose id is read before skip_flag); the block then carries `predicted`.
    bool seg_id_predicted = false;
    int pred_context = 0; // LeftSegPredContext[ MiRow ] + AboveSegPredContext[ MiCol ]
};

// The warp deltas of 5.20.7.7: the values read_warp_delta_param returns before the shift.
struct WarpDeltaSyntax {
    bool high_precision = false; // warp_delta_precision
    // Deltas of params[ 2 ] to params[ 5 ]; the last two only with the six-parameter form.
    std::array<int, 4> deltas{};
};

// The inter decisions of a block (inter_block_mode_info).
struct InterModeSyntax {
    // RefFrame; RefFrame[ 1 ] is NONE for a single reference block (also an inter-intra one).
    std::array<int, 2> ref_frames{0, no_ref_frame};
    // YMode, NearMv to JointNewMv: the spec's mode, never an *Optflow value.
    PredictionMode mode = PredictionMode::NewMv;
    bool use_optflow = false; // coded, or inferred 1 under REFINE_ALL
    bool use_amvd = false;
    bool use_bawp = false;
    bool explicit_bawp = false;
    int explicit_bawp_scale = 0;
    bool use_bawp_chroma = false;
    MotionMode motion_mode = MotionMode::Simple;
    int warp_idx = 0; // RefWarpIdx
    bool warpmv_with_mvd = false;
    int jmvd_scale_mode = 0;
    // RefMvIdx, or RefMvIdx0 and RefMvIdx1 for a mode with two DRL indices (has_second_drl).
    std::array<int, 2> ref_mv_idx{};
    MvPrecision precision = MvPrecision::EighthPel; // MvPrecision
    // diffMvs of the lists that read a difference (mvdRead), from the caller's predicted
    // vectors (see `mv_difference`); nullopt for the others.
    std::array<std::optional<Mv>, 2> diffs{};
    WarpDeltaSyntax warp_delta; // read for DELTAWARP with WARP_NEWMV, see warp_delta_coded
    // Inter-intra (read_interintra_mode): the INTERINTRA motion mode, or warp_inter_intra of a
    // WARPMV block.
    bool inter_intra = false;
    InterIntraMode interintra_mode = InterIntraMode::Dc;
    bool wedge_interintra = false;
    int interintra_wedge_index = 0; // WedgeIndex of the inter-intra wedge
    // The value read_refinemv gives use_refinemv; comp_group_idx 1 later clears it
    // (DecidedAgainstRefinemv).
    bool use_refinemv = false;
    int comp_group_idx = 0;
    CompoundType compound_type = CompoundType::Average; // of a compound block
    int wedge_index = 0; // WedgeIndex of COMPOUND_WEDGE
    bool wedge_sign = false;
    bool mask_type = false; // COMPOUND_DIFFWTD
    int cwp_index = 0; // the idx of cwp_idx: 0 is CWP_EQUAL
    InterpFilter interp_filter = InterpFilter::EightTap;
    // Results of the find mode context process (find_mode_ctx, 7.11.2) the syntax reads.
    int new_mv_context = 0; // NewMvContext
    int warp_mv_count = 0; // WarpMvCount
    std::array<bool, 2> warp_sample_found{}; // WarpSampleFound
};

// A block of an inter frame. `block` holds what every block shares (size, tree, position,
// segment, skip_flag, filters, the intra and intra block copy decisions) with
// `block.tools.frame_is_intra` false; `block.neighbours` must hold the NPos intra values.
struct InterBlockSyntax {
    IntraBlockSyntax block;
    InterFrameTools tools;
    InterNeighbours npos; // NPos
    InterNeighbours npos_buf; // NPosBuf
    InterSegmentSyntax segment;
    bool skip_mode = false;
    // An inter block (inter_block_mode_info). An intra block copy block has block.use_intrabc
    // and is_inter false here; the spec's is_inter becomes 1 for it after use_intrabc.
    bool is_inter = false;
    InterModeSyntax inter;
};

// 5.18.3.1 get_relative_dist: the clipped difference, with the RESTRICTED_OH rules.
[[nodiscard]] int relative_dist(int a, int b);

// FrameDistance[ ref ] (5.18.2).
[[nodiscard]] int frame_distance(InterFrameTools const& tools, int ref) NY_PRE(
    ref >= 0 && ref < max_inter_refs
);

// 5.20.7.14 is_scaled( ref, 1 ).
[[nodiscard]] bool reference_scaled(InterFrameTools const& tools, int ref) NY_PRE(
    ref >= 0 && ref < max_inter_refs
);

// 5.20.5.9 is_comp_ref_allowed and 5.20.7.14 is_thin_4xn_nx4_block.
[[nodiscard]] bool compound_reference_allowed(BlockSize size) NY_PRE(is_valid(size));
[[nodiscard]] bool thin_block(BlockSize size) NY_PRE(is_valid(size));

// 5.20.7.6 is_same_side, for a compound block.
[[nodiscard]] bool same_side(InterFrameTools const& tools, std::array<int, 2> const& refs);

// 5.20.3.1 is_bsize_allowed_for_extended_sdp, and the region_type context of 8.3.2.
[[nodiscard]] bool extended_sdp_size_allowed(BlockSize size, PartitionType partition) NY_PRE(
    is_valid(size)
) NY_PRE(is_valid(partition));
[[nodiscard]] int region_type_context(BlockSize size) NY_PRE(is_valid(size));

// 5.20.3.1 region_type, where the partition syntax reads it: true for INTRA_REGION.
void write_region_type(
    RangeEncoder& encoder,
    FrameContext& fc,
    BlockSize size,
    bool intra_region
) NY_PRE(is_valid(size));

// 8.3.2 contexts of the block-level flags.
[[nodiscard]] int skip_mode_context(InterBlockSyntax const& block);
[[nodiscard]] int is_inter_context(InterBlockSyntax const& block);
[[nodiscard]] int tip_mode_context(InterBlockSyntax const& block);
[[nodiscard]] int comp_mode_context(InterBlockSyntax const& block);
// comp_ref and single_ref at `ref`: count_refs of ref against those of the later references.
[[nodiscard]] int reference_context(InterBlockSyntax const& block, int ref);
[[nodiscard]] int is_joint_context(InterBlockSyntax const& block);
[[nodiscard]] int comp_group_idx_context(InterBlockSyntax const& block);
[[nodiscard]] int interp_filter_context(InterBlockSyntax const& block);
[[nodiscard]] int local_warp_context(InterBlockSyntax const& block);
[[nodiscard]] int extend_warp_context(InterBlockSyntax const& block);
[[nodiscard]] int refinemv_context(InterBlockSyntax const& block);

// 5.20.5.9: whether skip_mode is coded; 5.20.7.3: whether is_inter and use_intrabc are coded.
[[nodiscard]] bool skip_mode_coded(InterBlockSyntax const& block);
[[nodiscard]] bool is_inter_coded(InterBlockSyntax const& block);
[[nodiscard]] bool inter_intrabc_coded(InterBlockSyntax const& block);

// 5.20.7.14 motion_mode_allowed: AllowedMotionModes, indexed by MotionMode.
[[nodiscard]] std::array<bool, motion_mode_count> allowed_motion_modes(
    InterBlockSyntax const& block
);

// 5.20.7.17 read_refinemv: whether use_refinemv is coded (switchable) or inferred 1.
[[nodiscard]] bool refinemv_allowed(InterBlockSyntax const& block);
[[nodiscard]] bool refinemv_switchable(InterBlockSyntax const& block);

// 5.20.7.7: whether read_warp_delta reads deltas, and whether it reads all four.
[[nodiscard]] bool warp_delta_coded(InterBlockSyntax const& block);
[[nodiscard]] bool warp_delta_six_param(InterBlockSyntax const& block);

// 5.20.7.6 has_second_drl.
[[nodiscard]] bool has_second_drl(InterBlockSyntax const& block);

// 5.20.7.13: whether list `list` reads a difference (mvdRead).
[[nodiscard]] bool reads_difference(InterBlockSyntax const& block, int list) NY_PRE(
    list == 0 || list == 1
);

// 5.20.7.18 Wedge_Angle_Dist_2_Index and its inverse: the wedge_quad, wedge_angle and
// wedge_dist (wedge_dist1, or wedge_dist2 plus 1) of a WedgeIndex.
struct WedgeSymbols {
    int quad = 0;
    int angle = 0; // within the quad
    int dist = 0;
};

[[nodiscard]] WedgeSymbols wedge_symbols(int wedge_index) NY_PRE(
    wedge_index >= 0 && wedge_index < wedge_count
);

// Writes the mode info of a block in an inter frame (5.20.7.1) and adapts the CDFs. The
// decisions must be legal for the block, its frame and its neighbours; values the syntax infers
// must equal the inferred ones. The contracts check the ranges, the writer asserts the rest.
void write_inter_frame_mode_info(
    RangeEncoder& encoder,
    FrameContext& fc,
    InterBlockSyntax const& block
) NY_PRE(is_valid(block.block.size)) NY_PRE(!block.block.tools.frame_is_intra)
    NY_PRE(block.npos.count >= 0 && block.npos.count <= 2)
        NY_PRE(block.npos_buf.count >= 0 && block.npos_buf.count <= 2)
            NY_PRE(!block.is_inter || !block.block.use_intrabc)
                NY_PRE(block.tools.num_total_refs >= 1
                        && block.tools.num_total_refs <= max_inter_refs)
                    NY_PRE(block.tools.opfl_refine != OpflRefine::Auto)
                    NY_PRE(block.tools.max_drl_bits >= 1
                            && block.tools.max_drl_bits < max_ref_mv_stack_size)
                        NY_PRE(block.inter.new_mv_context >= 0
                                && block.inter.new_mv_context < new_mv_contexts)
                            NY_PRE(block.inter.warp_mv_count >= 0
                                    && block.inter.warp_mv_count < warp_mv_contexts);

} // namespace nyav2
