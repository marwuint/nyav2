// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/decoder/decodemv.c, av2/common/pred_common.h,
// av2/common/pred_common.c, av2/common/mvref_common.h, av2/common/av2_common_int.h,
// av2/common/blockd.h

#include "Entropy/inter_mode_writer.hpp"

#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_rate.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>

namespace nyav2 {

namespace {

using enum PredictionMode;

// Spec WEDGE_QUADS, QUAD_WEDGE_ANGLES, NUM_WEDGE_DIST, H_WEDGE_ANGLES, WEDGE_0 and WEDGE_90.
constexpr int wedge_quads = 4;
constexpr int quad_wedge_angles = 5;
constexpr int wedge_dists = 4;
constexpr int h_wedge_angles = 10;
constexpr int wedge_angle_0 = 0;
constexpr int wedge_angle_90 = 5;

// Spec Wedge_Angle_Dist_2_Index.
constexpr std::array<std::array<int8_t, wedge_dists>, wedge_angle_count> wedge_angle_dist_index{
    {
        {-1, 0, 1, 2},    {3, 4, 5, 6},     {7, 8, 9, 10},    {11, 12, 13, 14}, {15, 16, 17, 18},
        {-1, 19, 20, 21}, {22, 23, 24, 25}, {26, 27, 28, 29}, {30, 31, 32, 33}, {34, 35, 36, 37},
        {-1, 38, 39, 40}, {-1, 41, 42, 43}, {-1, 44, 45, 46}, {-1, 47, 48, 49}, {-1, 50, 51, 52},
        {-1, 53, 54, 55}, {-1, 56, 57, 58}, {-1, 59, 60, 61}, {-1, 62, 63, 64}, {-1, 65, 66, 67},
    },
};

// Spec DRL contexts: TileDrlModeCdf and the skip and TIP forms take Min( idx, 2 ).
constexpr int drl_cdf_types = 3;

[[nodiscard]] bool is_compound(InterModeSyntax const& inter) {
    return is_inter_ref_frame(inter.ref_frames[1]);
}

[[nodiscard]] int min_side(BlockSize const size) {
    return std::min(block_width(size), block_height(size));
}

[[nodiscard]] bool segment_feature_skip_or_globalmv(InterBlockSyntax const& b) {
    return segment_skip_active(b.block) || segment_globalmv_active(b.block);
}

// The spec mode with use_optflow folded in, as `mv_writer.hpp` takes it.
[[nodiscard]] PredictionMode mode_with_optflow(PredictionMode const mode, bool const use_optflow) {
    if (!use_optflow) {
        return mode;
    }
    switch (mode) {
    case NearNearMv:
        return NearNearMvOptflow;
    case NearNewMv:
        return NearNewMvOptflow;
    case NewNearMv:
        return NewNearMvOptflow;
    case NewNewMv:
        return NewNewMvOptflow;
    case JointNewMv:
        return JointNewMvOptflow;
    default:
        return mode;
    }
}

// opfl_allowed_for_refs (5.20.7.6).
[[nodiscard]] bool optflow_allowed_for_refs(InterBlockSyntax const& b) {
    InterFrameTools const& t = b.tools;
    std::array<int, 2> const& refs = b.inter.ref_frames;
    if (t.switch_frame || reference_scaled(t, refs[0]) || reference_scaled(t, refs[1])) {
        return false;
    }
    int const d0 = relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[0])]);
    int const d1 = relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[1])]);
    return (d0 <= 0) != (d1 <= 0);
}

// Whether use_optflow is coded after the compound mode (5.20.7.6).
[[nodiscard]] bool optflow_coded(InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    return !b.skip_mode && !segment_feature_skip_or_globalmv(b) && is_compound(in)
           && b.tools.opfl_refine == OpflRefine::Switchable && optflow_allowed_for_refs(b)
           && block_width(b.block.size) >= 8 && block_height(b.block.size) >= 8
           && in.mode != GlobalGlobalMv;
}

// use_optflow as the syntax holds it until REFINE_ALL sets it after the CWP index: the coded
// value, else 0.
[[nodiscard]] bool early_optflow(InterBlockSyntax const& b) {
    return optflow_coded(b) && b.inter.use_optflow;
}

[[nodiscard]] PredictionMode early_mode(InterBlockSyntax const& b) {
    return mode_with_optflow(b.inter.mode, early_optflow(b));
}

// 5.20.7.13: the list whose difference JOINT_NEWMV reads.
[[nodiscard]] int joint_base_list(InterBlockSyntax const& b) {
    InterFrameTools const& t = b.tools;
    std::array<int, 2> const& refs = b.inter.ref_frames;
    int const hint0 = t.ref_order_hints[static_cast<size_t>(refs[0])];
    int const hint1 = t.ref_order_hints[static_cast<size_t>(refs[1])];
    int const first = std::abs(relative_dist(hint0, t.order_hint));
    int const second = std::abs(relative_dist(hint1, t.order_hint));
    bool const restrict0 = hint0 == restricted_order_hint;
    bool const restrict1 = hint1 == restricted_order_hint;
    return first < second || (!restrict0 && restrict1) ? 1 : 0;
}

[[nodiscard]] int count_refs(InterBlockSyntax const& b, int const ref) {
    int count = 0;
    for (InterNeighbour const& n : b.npos_buf.list()) {
        count += (n.ref_frames[0] == ref ? 1 : 0) + (n.ref_frames[1] == ref ? 1 : 0);
    }
    return count;
}

// check_backward (8.3.2 comp_mode).
[[nodiscard]] bool check_backward(InterFrameTools const& t, int const ref) {
    if (ref == tip_frame) {
        return true;
    }
    return is_inter_ref_frame(ref) && frame_distance(t, ref) < 0;
}

// AV2 spec 5.20.7.2 (AVM write_inter_segment_id).
template<class Encoder>
void write_inter_segment_id(
    Encoder& encoder,
    FrameContext& fc,
    InterBlockSyntax const& b,
    bool const pre_skip
) {
    IntraBlockSyntax const& block = b.block;
    if (block.tree == TreeType::Chroma || !block.tools.segmentation_enabled) {
        return;
    }
    InterSegmentSyntax const& segment = b.segment;
    if (!b.tools.segmentation_update_map) {
        NY_ASSERT(block.segment_id == segment.predicted && !segment.seg_id_predicted);
        return;
    }
    if (pre_skip && !block.tools.segid_preskip) {
        return;
    }
    if (!pre_skip && block.skip) {
        NY_ASSERT(!segment.seg_id_predicted);
        write_segment_id(encoder, fc, block, true);
        return;
    }
    if (b.tools.segmentation_temporal_update) {
        NY_ASSERT(segment.pred_context >= 0 && segment.pred_context <= 2);
        auto const ctx = static_cast<size_t>(segment.pred_context);
        encoder.encode_flag(segment.seg_id_predicted, fc.seg.pred_cdf[ctx]);
        if (segment.seg_id_predicted) {
            NY_ASSERT(block.segment_id == segment.predicted);
            return;
        }
    } else {
        NY_ASSERT(!segment.seg_id_predicted);
    }
    write_segment_id(encoder, fc, block, false);
}

// AV2 spec 5.20.7.11 (AVM write_ref_frames, the compound part).
template<class Encoder>
void write_compound_ref(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterFrameTools const& t = b.tools;
    std::array<int, 2> const& refs = b.inter.ref_frames;
    int const last = t.num_total_refs - 1;
    int found = 0;
    for (int ref = 0; ref < last && found < 2; ++ref) {
        bool const bit = refs[static_cast<size_t>(found)] == ref;
        bool const forced =
            found == 0 && (ref == 2 || (ref + 1 >= t.num_same_ref_compound && ref + 1 == last));
        if (forced) {
            NY_ASSERT(bit);
        } else {
            auto const ctx = static_cast<size_t>(reference_context(b, ref));
            auto const r = static_cast<size_t>(ref);
            if (found == 0) {
                encoder.encode_flag(bit, fc.comp_ref0_cdf[ctx][r]);
            } else {
                bool const type =
                    (frame_distance(t, refs[0]) >= 0) != (frame_distance(t, ref) >= 0);
                encoder.encode_flag(bit, fc.comp_ref1_cdf[ctx][type ? 1 : 0][r]);
            }
        }
        if (bit) {
            ++found;
            if (ref < t.num_same_ref_compound) {
                --ref;
            }
        }
    }
    for (int i = found; i < 2; ++i) {
        NY_ASSERT(refs[static_cast<size_t>(i)] == last);
    }
}

// AV2 spec 5.20.7.12 (AVM write_ref_frames, the single part).
template<class Encoder>
void write_single_ref(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    int const target = b.inter.ref_frames[0];
    int const last = b.tools.num_total_refs - 1;
    NY_ASSERT(target >= 0 && target <= last);
    for (int ref = 0; ref < last; ++ref) {
        auto const ctx = static_cast<size_t>(reference_context(b, ref));
        encoder.encode_flag(target == ref, fc.single_ref_cdf[ctx][static_cast<size_t>(ref)]);
        if (target == ref) {
            return;
        }
    }
}

// AV2 spec 5.20.7.10 (AVM write_ref_frames).
template<class Encoder>
void write_ref_frames(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterFrameTools const& t = b.tools;
    InterModeSyntax const& in = b.inter;
    BlockSize const size = b.block.size;
    if (b.skip_mode) {
        NY_ASSERT(is_compound(in) && in.ref_frames[0] < max_inter_refs);
        return;
    }
    bool const tip = in.ref_frames[0] == tip_frame;
    if (t.tip_enabled && std::min(block_width_mi(size), block_height_mi(size)) >= 2
        && size == b.block.chroma_size) {
        auto const ctx = static_cast<size_t>(tip_mode_context(b));
        encoder.encode_flag(tip, fc.tip_cdf[ctx]);
    } else {
        NY_ASSERT(!tip);
    }
    if (tip) {
        NY_ASSERT(in.ref_frames[1] == no_ref_frame);
        return;
    }
    if (segment_feature_skip_or_globalmv(b)) {
        NY_ASSERT(in.ref_frames[0] == t.skip_seg_frame && in.ref_frames[1] == no_ref_frame);
        return;
    }
    bool const compound = is_compound(in);
    if (t.reference_select && compound_reference_allowed(size)) {
        auto const ctx = static_cast<size_t>(comp_mode_context(b));
        encoder.encode_flag(compound, fc.comp_inter_cdf[ctx]);
    } else {
        NY_ASSERT(!compound);
    }
    if (compound) {
        write_compound_ref(encoder, fc, b);
    } else {
        NY_ASSERT(in.ref_frames[1] == no_ref_frame);
        write_single_ref(encoder, fc, b);
    }
}

template<class Encoder>
void write_amvd_flag(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    PredictionMode const mode = early_mode(b);
    if (!amvd_allowed(b.tools.enable_adaptive_mvd, mode)) {
        NY_ASSERT(!b.inter.use_amvd);
        return;
    }
    std::array<AmvdNeighbour, 2> neighbours{};
    std::span<InterNeighbour const> const list = b.npos_buf.list();
    for (size_t n = 0; n < list.size(); ++n) {
        neighbours[n] = {.ref_frame = list[n].ref_frames[0], .use_amvd = list[n].use_amvd};
    }
    int const ctx = amvd_context(std::span(neighbours).first(list.size()), b.inter.ref_frames[0]);
    write_use_amvd(encoder, fc, mode, b.inter.use_amvd, ctx);
}

// AV2 spec 5.20.7.6, the BAWP flags of a single reference block (AVM write_inter_mode's bawp
// part).
template<class Encoder>
void write_bawp(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    InterFrameTools const& t = b.tools;
    bool const coded = t.allow_bawp && !reference_scaled(t, in.ref_frames[0])
                       && min_side(b.block.size) >= 8 && !t.switch_frame && in.mode != GlobalMv;
    if (!coded) {
        NY_ASSERT(!in.use_bawp);
    } else {
        encoder.encode_flag(in.use_bawp, fc.bawp_cdf[0]);
    }
    if (!in.use_bawp) {
        NY_ASSERT(!in.explicit_bawp && !in.use_bawp_chroma);
        return;
    }
    int ctx = 2;
    if (in.mode == NearMv) {
        ctx = 0;
    } else if (in.mode == NewMv && in.use_amvd) {
        ctx = 1;
    }
    encoder.encode_flag(in.explicit_bawp, fc.explicit_bawp_cdf[static_cast<size_t>(ctx)]);
    if (in.explicit_bawp) {
        NY_ASSERT(
            in.explicit_bawp_scale >= 0 && in.explicit_bawp_scale < explicit_bawp_scale_count
        );
        encoder.encode_symbol(
            in.explicit_bawp_scale,
            fc.explicit_bawp_scale_cdf,
            explicit_bawp_scale_count
        );
    } else {
        NY_ASSERT(in.explicit_bawp_scale == 0);
    }
    if (codes_chroma(b.block)) {
        encoder.encode_flag(in.use_bawp_chroma, fc.bawp_cdf[1]);
    } else {
        NY_ASSERT(!in.use_bawp_chroma);
    }
}

// AV2 spec 5.20.7.6, from YMode to use_bawp_chroma (AVM write_inter_mode,
// write_inter_compound_mode and the flags around them).
template<class Encoder>
void write_inter_mode(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    auto const mv_ctx = static_cast<size_t>(in.new_mv_context);
    bool const plain_single = !b.skip_mode && !segment_feature_skip_or_globalmv(b)
                              && !is_compound(in) && in.ref_frames[0] != tip_frame
                              && in.mode != WarpMv && in.mode != WarpNewMv;
    if (!plain_single) {
        NY_ASSERT(!in.use_bawp && !in.explicit_bawp && in.explicit_bawp_scale == 0);
        NY_ASSERT(!in.use_bawp_chroma);
    }
    if (b.skip_mode || segment_feature_skip_or_globalmv(b)) {
        NY_ASSERT(in.mode == (b.skip_mode ? NearNearMv : GlobalMv) && !in.use_amvd);
    } else if (is_compound(in)) {
        if (in.ref_frames[0] == in.ref_frames[1]) {
            int value = 0;
            switch (in.mode) {
            case NearNearMv:
                value = 0;
                break;
            case NearNewMv:
                value = 1;
                break;
            case GlobalGlobalMv:
                value = 2;
                break;
            default:
                NY_ASSERT(in.mode == NewNewMv);
                value = 3;
                break;
            }
            encoder.encode_symbol(value, fc.inter_compound_mode_same_refs_cdf[mv_ctx], 4);
        } else {
            bool const joint = in.mode == JointNewMv;
            auto const ctx = static_cast<size_t>(is_joint_context(b));
            encoder.encode_flag(joint, fc.inter_compound_mode_is_joint_cdf[ctx]);
            if (!joint) {
                NY_ASSERT(in.mode >= NearNearMv && in.mode <= NewNewMv);
                encoder.encode_symbol(
                    static_cast<int>(to_index(in.mode) - to_index(NearNearMv)),
                    fc.inter_compound_mode_non_joint_type_cdf[mv_ctx],
                    5
                );
            }
        }
        if (optflow_coded(b)) {
            encoder.encode_flag(in.use_optflow, fc.use_optflow_cdf[in.mode != NearNearMv ? 1 : 0]);
        }
        write_amvd_flag(encoder, fc, b);
    } else if (in.ref_frames[0] == tip_frame) {
        NY_ASSERT(in.mode == NearMv || in.mode == NewMv);
        encoder.encode_flag(in.mode == NewMv, fc.tip_pred_mode_cdf);
        write_amvd_flag(encoder, fc, b);
    } else {
        bool const warp = in.mode == WarpMv || in.mode == WarpNewMv;
        if (b.tools.allow_warpmv_mode && min_side(b.block.size) >= 8) {
            auto const ctx = static_cast<size_t>(in.warp_mv_count);
            encoder.encode_flag(warp, fc.inter_warp_mode_cdf[ctx]);
        } else {
            NY_ASSERT(!warp);
        }
        if (warp) {
            NY_ASSERT(!in.use_amvd);
            if (b.tools.force_integer_mv) {
                NY_ASSERT(in.mode == WarpMv);
            } else {
                encoder.encode_flag(in.mode == WarpMv, fc.is_warpmv_or_warp_newmv_cdf);
            }
        } else {
            NY_ASSERT(in.mode >= NearMv && in.mode <= NewMv);
            encoder.encode_symbol(
                static_cast<int>(to_index(in.mode) - to_index(NearMv)),
                fc.inter_single_mode_cdf[mv_ctx],
                3
            );
            write_amvd_flag(encoder, fc, b);
            write_bawp(encoder, fc, b);
        }
    }
}

// AV2 spec 5.20.7.18 (AVM write_wedge_mode).
template<class Encoder>
void write_wedge_mode(Encoder& encoder, FrameContext& fc, int const wedge_index) {
    WedgeSymbols const code = wedge_symbols(wedge_index);
    encoder.encode_symbol(code.quad, fc.wedge_quad_cdf, wedge_quads);
    encoder.encode_symbol(
        code.angle,
        fc.wedge_angle_cdf[static_cast<size_t>(code.quad)],
        quad_wedge_angles
    );
    int const angle = (code.quad * quad_wedge_angles) + code.angle;
    if (angle >= h_wedge_angles || angle == wedge_angle_90 || angle == wedge_angle_0) {
        encoder.encode_symbol(code.dist - 1, fc.wedge_dist_cdf2, wedge_dists - 1);
    } else {
        encoder.encode_symbol(code.dist, fc.wedge_dist_cdf, wedge_dists);
    }
}

// AV2 spec 5.20.7.15 (AVM write_interintra_mode and the warp_inter_intra flag).
template<class Encoder>
void write_interintra(
    Encoder& encoder,
    FrameContext& fc,
    InterBlockSyntax const& b,
    bool const warp
) {
    InterModeSyntax const& in = b.inter;
    BlockSize const size = b.block.size;
    auto const group = static_cast<size_t>(size_group(size));
    if (warp) {
        if (block_width(size) <= 64 && block_height(size) <= 64) {
            encoder.encode_flag(in.inter_intra, fc.warp_interintra_cdf[group]);
        } else {
            NY_ASSERT(!in.inter_intra);
        }
    } else {
        encoder.encode_flag(in.inter_intra, fc.interintra_cdf[group]);
    }
    if (!in.inter_intra) {
        return;
    }
    NY_ASSERT(is_valid(in.interintra_mode));
    encoder.encode_symbol(
        static_cast<int>(in.interintra_mode),
        fc.interintra_mode_cdf[group],
        static_cast<int>(inter_intra_mode_count)
    );
    if (wedge_allowed(size)) {
        encoder.encode_flag(in.wedge_interintra, fc.wedge_interintra_cdf);
    } else {
        NY_ASSERT(!in.wedge_interintra);
    }
    if (in.wedge_interintra) {
        write_wedge_mode(encoder, fc, in.interintra_wedge_index);
    }
}

// AV2 spec 5.20.7.14 (AVM write_motion_mode).
template<class Encoder>
void write_motion_mode(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    std::array<bool, motion_mode_count> const allowed = allowed_motion_modes(b);
    std::array<bool, motion_mode_count> const& enabled = b.tools.enabled_motion_modes;
    auto const on = [&](MotionMode const mode) {
        auto const m = static_cast<size_t>(mode);
        return allowed[m] && enabled[m];
    };
    MotionMode const mode = in.motion_mode;
    auto const flag = [&](MotionMode const coded, Cdf<2>& cdf) {
        encoder.encode_flag(mode == coded, cdf);
        return mode == coded;
    };
    if (in.mode == WarpMv) {
        NY_ASSERT(mode == MotionMode::DeltaWarp);
        return;
    }
    if (in.mode == WarpNewMv) {
        NY_ASSERT(!in.inter_intra);
        if (on(MotionMode::ExtendWarp)) {
            auto const ctx = static_cast<size_t>(extend_warp_context(b));
            if (flag(MotionMode::ExtendWarp, fc.warp_extend_cdf[ctx])) {
                return;
            }
        }
        if (on(MotionMode::LocalWarp)) {
            auto const ctx = static_cast<size_t>(local_warp_context(b));
            if (flag(MotionMode::LocalWarp, fc.warp_causal_cdf[ctx])) {
                return;
            }
        }
        NY_ASSERT(mode == MotionMode::DeltaWarp);
        return;
    }
    if (on(MotionMode::InterIntra)) {
        write_interintra(encoder, fc, b, false);
        NY_ASSERT(in.inter_intra == (mode == MotionMode::InterIntra));
        if (in.inter_intra) {
            return;
        }
    } else {
        NY_ASSERT(!in.inter_intra);
    }
    if (on(MotionMode::LocalWarp)) {
        auto const ctx = static_cast<size_t>(local_warp_context(b));
        if (flag(MotionMode::LocalWarp, fc.warp_causal_cdf[ctx])) {
            return;
        }
    }
    NY_ASSERT(mode == MotionMode::Simple);
}

// AV2 spec 5.20.7.8 (AVM write_drl_idx): drl_mode bits from `start` up to `value`.
template<class Encoder>
void write_drl_index(
    Encoder& encoder,
    FrameContext& fc,
    InterBlockSyntax const& b,
    int const start,
    int const value
) {
    int const m = b.tools.max_drl_bits;
    NY_ASSERT(start < m ? value >= start && value <= m : value == m);
    for (int idx = start; idx < m; ++idx) {
        auto const type = static_cast<size_t>(std::min(idx, drl_cdf_types - 1));
        bool const more = value > idx;
        if (b.inter.ref_frames[0] == tip_frame) {
            encoder.encode_flag(more, fc.tip_drl_cdf[type]);
        } else if (b.skip_mode) {
            encoder.encode_flag(more, fc.skip_drl_cdf[type]);
        } else {
            auto const ctx = static_cast<size_t>(b.inter.new_mv_context);
            encoder.encode_flag(more, fc.drl_cdf[type][ctx]);
        }
        if (!more) {
            return;
        }
    }
}

// AV2 spec 5.20.7.6, warp_idx to the DRL indices.
template<class Encoder>
void write_indices(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    if (in.mode == WarpMv || in.motion_mode == MotionMode::DeltaWarp) {
        NY_ASSERT(in.warp_idx >= 0 && in.warp_idx < max_warp_ref_candidates);
        for (int idx = 0; idx < max_warp_ref_candidates - 1; ++idx) {
            bool const more = in.warp_idx > idx;
            encoder.encode_flag(more, fc.warp_ref_idx_cdf[static_cast<size_t>(idx)][0]);
            if (!more) {
                break;
            }
        }
    } else {
        NY_ASSERT(in.warp_idx == 0);
    }
    if (in.mode == WarpMv && in.warp_idx < 2) {
        encoder.encode_flag(in.warpmv_with_mvd, fc.warpmv_with_mvd_flag_cdf);
    } else {
        NY_ASSERT(!in.warpmv_with_mvd);
    }
    if (in.mode == JointNewMv) {
        if (in.use_amvd) {
            NY_ASSERT(in.jmvd_scale_mode >= 0 && in.jmvd_scale_mode < jmvd_amvd_scale_mode_count);
            encoder.encode_symbol(
                in.jmvd_scale_mode,
                fc.jmvd_amvd_scale_mode_cdf,
                jmvd_amvd_scale_mode_count
            );
        } else {
            NY_ASSERT(in.jmvd_scale_mode >= 0 && in.jmvd_scale_mode < jmvd_scale_mode_count);
            encoder
                .encode_symbol(in.jmvd_scale_mode, fc.jmvd_scale_mode_cdf, jmvd_scale_mode_count);
        }
    } else {
        NY_ASSERT(in.jmvd_scale_mode == 0);
    }
    PredictionMode const mode = early_mode(b);
    if (!has_newmv(mode) && !has_nearmv(mode)) {
        NY_ASSERT(in.ref_mv_idx[0] == 0 && in.ref_mv_idx[1] == 0);
        return;
    }
    if (has_second_drl(b)) {
        write_drl_index(encoder, fc, b, 0, in.ref_mv_idx[0]);
        bool const same = in.ref_frames[0] == in.ref_frames[1] && in.mode == NearNearMv;
        write_drl_index(encoder, fc, b, same ? in.ref_mv_idx[0] + 1 : 0, in.ref_mv_idx[1]);
    } else {
        write_drl_index(encoder, fc, b, 0, in.ref_mv_idx[0]);
        NY_ASSERT(in.ref_mv_idx[1] == 0);
    }
}

// AV2 spec 5.20.7.6, from the precision to assign_mv (5.20.7.13).
template<class Encoder>
void write_motion_vectors(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    InterFrameTools const& t = b.tools;
    PredictionMode const mode = early_mode(b);
    bool const adaptive = t.enable_adaptive_mvd && in.use_amvd;
    if (mv_precision_coded(t.per_block_precision, mode, adaptive)) {
        std::array<PrecisionNeighbour, 2> neighbours{};
        std::span<InterNeighbour const> const list = b.npos.list();
        for (size_t n = 0; n < list.size(); ++n) {
            neighbours[n] = {
                .use_most_probable_precision = list[n].use_most_probable_precision,
                .precision = list[n].precision,
            };
        }
        write_mv_precision(
            encoder,
            fc,
            t.frame_precision,
            in.precision,
            std::span<PrecisionNeighbour const>(neighbours).first(list.size())
        );
    } else {
        NY_ASSERT(in.precision == t.frame_precision);
    }
    MvdSyntax const syntax{
        .diffs = in.diffs,
        .precision = in.precision,
        .adaptive = adaptive,
        .context = MvContext::Inter,
        .sign_derivation_allowed = mvd_sign_derivation_allowed({
            .use_intrabc = false,
            .enable_mvd_sign_derive = t.enable_mvd_sign_derive,
            .simple_motion = in.motion_mode == MotionMode::Simple,
            .adaptive_mvd = adaptive,
            .skip_mode = b.skip_mode,
            .allow_screen_content_tools = b.block.tools.allow_screen_content_tools,
            .frame_precision = t.frame_precision,
            .precision = in.precision,
            .mode = mode,
            .compound = is_compound(in),
            .ref_mv_idx = in.ref_mv_idx[0],
        }),
        .new_new = in.mode == NewNewMv,
    };
    bool any = false;
    for (int list = 0; list < 2; ++list) {
        bool const reads = reads_difference(b, list);
        NY_ASSERT(reads == in.diffs[static_cast<size_t>(list)].has_value());
        any = any || reads;
    }
    if (any) {
        write_mv_differences(encoder, fc, syntax);
    }
}

template<class Encoder>
void write_warp_delta_param(
    Encoder& encoder,
    FrameContext& fc,
    int const index,
    bool const high_precision,
    int const value
) {
    int const magnitude = std::abs(value);
    int const low_max = warp_delta_symbols_low - 1;
    NY_ASSERT(magnitude <= (high_precision ? low_max + warp_delta_symbols_high - 1 : low_max));
    auto const type = static_cast<size_t>(index == 3 || index == 4 ? 1 : 0);
    int const low = std::min(magnitude, low_max);
    encoder.encode_symbol(low, fc.warp_delta_param_cdf[type], warp_delta_symbols_low);
    if (high_precision && low == low_max) {
        encoder.encode_symbol(
            magnitude - low_max,
            fc.warp_delta_param_high_cdf[type],
            warp_delta_symbols_high
        );
    }
    if (value != 0) {
        encoder.encode_flag(value < 0, fc.warp_param_sign_cdf);
    }
}

// AV2 spec 5.20.7.7 (AVM write_warp_delta).
template<class Encoder>
void write_warp_delta(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    WarpDeltaSyntax const& delta = b.inter.warp_delta;
    bool const coded = b.inter.motion_mode == MotionMode::DeltaWarp && warp_delta_coded(b);
    bool const six = coded && warp_delta_six_param(b);
    if (!coded) {
        NY_ASSERT(!delta.high_precision);
    }
    for (size_t i = 0; i < delta.deltas.size(); ++i) {
        NY_ASSERT(delta.deltas[i] == 0 || (coded && (i < 2 || six)));
    }
    if (!coded) {
        return;
    }
    encoder.encode_flag(delta.high_precision, fc.warp_precision_idx_cdf[to_index(b.block.size)]);
    for (int index = 2; index < (six ? 6 : 4); ++index) {
        write_warp_delta_param(
            encoder,
            fc,
            index,
            delta.high_precision,
            delta.deltas[static_cast<size_t>(index - 2)]
        );
    }
}

// AV2 spec 5.20.7.17 (AVM write_refinemv_flag).
template<class Encoder>
void write_refinemv(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    bool const use = b.inter.use_refinemv;
    if (refinemv_allowed(b) && refinemv_switchable(b)) {
        auto const ctx = static_cast<size_t>(refinemv_context(b));
        encoder.encode_flag(use, fc.refinemv_flag_cdf[ctx]);
        return;
    }
    // Inferred: 1 where allowed, 0 elsewhere.
    NY_ASSERT(use == refinemv_allowed(b));
}

// AV2 spec 5.20.7.16 (AVM's compound type part of pack_inter_mode_mvs).
template<class Encoder>
void write_compound_type(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    BlockSize const size = b.block.size;
    bool const early = b.skip_mode || early_optflow(b) || (in.mode == JointNewMv && in.use_amvd)
                       || (in.use_refinemv && refinemv_switchable(b));
    if (early || !is_compound(in)) {
        NY_ASSERT(in.comp_group_idx == 0 && !in.wedge_sign && !in.mask_type);
        // A single reference block keeps compound_type for inter-intra: COMPOUND_WEDGE with a
        // wedge, COMPOUND_INTRA without one.
        NY_ASSERT(
            early || !in.inter_intra
            || in.compound_type == (in.wedge_interintra ? CompoundType::Wedge : CompoundType::Intra)
        );
        NY_ASSERT((!early && in.inter_intra) || in.compound_type == CompoundType::Average);
        return;
    }
    if (b.tools.enable_masked_compound && !thin_block(size)) {
        auto const ctx = static_cast<size_t>(comp_group_idx_context(b));
        NY_ASSERT(in.comp_group_idx == 0 || in.comp_group_idx == 1);
        encoder.encode_flag(in.comp_group_idx != 0, fc.comp_group_idx_cdf[ctx]);
    } else {
        NY_ASSERT(in.comp_group_idx == 0);
    }
    if (in.comp_group_idx == 0) {
        NY_ASSERT(in.compound_type == CompoundType::Average && !in.wedge_sign && !in.mask_type);
        return;
    }
    if (wedge_allowed(size)) {
        NY_ASSERT(
            in.compound_type == CompoundType::Wedge
            || in.compound_type == CompoundType::DiffWeighted
        );
        encoder.encode_flag(in.compound_type == CompoundType::DiffWeighted, fc.compound_type_cdf);
    } else {
        NY_ASSERT(in.compound_type == CompoundType::DiffWeighted);
    }
    if (in.compound_type == CompoundType::Wedge) {
        NY_ASSERT(!in.mask_type);
        write_wedge_mode(encoder, fc, in.wedge_index);
        encoder.encode_literal(in.wedge_sign ? 1 : 0, 1);
    } else {
        NY_ASSERT(!in.wedge_sign);
        encoder.encode_literal(in.mask_type ? 1 : 0, 1);
    }
}

// AV2 spec 5.20.7.6, cwp_idx (AVM write_cwp_idx).
template<class Encoder>
void write_cwp_index(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    bool const refinemv = in.use_refinemv && in.comp_group_idx == 0;
    bool const coded =
        b.tools.enable_cwp && is_compound(in) && !b.skip_mode && !refinemv
        && in.compound_type == CompoundType::Average && in.motion_mode == MotionMode::Simple
        && !early_optflow(b)
        && (in.mode == NearNearMv || (in.mode == JointNewMv && in.jmvd_scale_mode == 0));
    if (!coded) {
        NY_ASSERT(in.cwp_index == 0);
        return;
    }
    NY_ASSERT(in.cwp_index >= 0 && in.cwp_index < max_cwp_count);
    for (int idx = 0; idx < max_cwp_count - 1; ++idx) {
        bool const more = in.cwp_index > idx;
        encoder.encode_flag(more, fc.cwp_idx_cdf[0][static_cast<size_t>(idx)]);
        if (!more) {
            return;
        }
    }
}

// AV2 spec 5.20.7.6: optical flow under REFINE_ALL, set after the CWP index.
[[nodiscard, maybe_unused]] bool implicit_optflow(InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    return is_compound(in) && b.tools.opfl_refine == OpflRefine::All
           && in.compound_type == CompoundType::Average && in.mode != GlobalGlobalMv && !b.skip_mode
           && in.cwp_index == 0 && optflow_allowed_for_refs(b) && block_width(b.block.size) >= 8
           && block_height(b.block.size) >= 8;
}

// AV2 spec 5.20.7.6, interp_filter (AVM write_mb_interp_filter).
template<class Encoder>
void write_interp_filter(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    InterFrameTools const& t = b.tools;
    InterpFilter const filter = in.interp_filter;
    if (b.skip_mode || in.use_optflow || in.use_refinemv || in.ref_frames[0] == tip_frame) {
        NY_ASSERT(filter == InterpFilter::EightTapSharp);
        return;
    }
    if (t.interpolation_filter) {
        NY_ASSERT(filter == *t.interpolation_filter);
        return;
    }
    bool const large = min_side(b.block.size) >= 8;
    bool const needed = in.motion_mode < MotionMode::LocalWarp
                        && (!large || (in.mode != GlobalMv && in.mode != GlobalGlobalMv));
    if (!needed) {
        NY_ASSERT(filter == InterpFilter::EightTap);
        return;
    }
    constexpr int switchable_filters = 3;
    NY_ASSERT(static_cast<int>(filter) < switchable_filters);
    auto const ctx = static_cast<size_t>(interp_filter_context(b));
    encoder
        .encode_symbol(static_cast<int>(filter), fc.switchable_interp_cdf[ctx], switchable_filters);
}

// AV2 spec 5.20.7.6 (AVM pack_inter_mode_mvs).
template<class Encoder>
void write_inter_block_mode_info(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    NY_ASSERT(is_inter_mode(in.mode) && in.mode <= JointNewMv);
    NY_ASSERT(in.new_mv_context >= 0 && in.new_mv_context < new_mv_contexts);
    write_ref_frames(encoder, fc, b);
    NY_ASSERT(is_compound(in) == is_compound_inter_mode(in.mode));
    write_inter_mode(encoder, fc, b);
    write_motion_mode(encoder, fc, b);
    write_indices(encoder, fc, b);
    write_motion_vectors(encoder, fc, b);
    write_warp_delta(encoder, fc, b);
    if (in.mode == WarpMv) {
        write_interintra(encoder, fc, b, true);
    }
    write_refinemv(encoder, fc, b);
    write_compound_type(encoder, fc, b);
    write_cwp_index(encoder, fc, b);
    NY_ASSERT(in.use_optflow == (early_optflow(b) || implicit_optflow(b)));
    write_interp_filter(encoder, fc, b);
}

} // namespace

int frame_distance(InterFrameTools const& tools, int const ref) {
    int const hint = tools.ref_order_hints[static_cast<size_t>(ref)];
    int const dist = relative_dist(tools.order_hint, hint);
    return hint == restricted_order_hint ? -dist : dist;
}

bool reference_scaled(InterFrameTools const& tools, int const ref) {
    auto const r = static_cast<size_t>(ref);
    return tools.ref_order_hints[r] == restricted_order_hint || tools.ref_scaled[r];
}

bool compound_reference_allowed(BlockSize const size) {
    return min_side(size) >= 8 || thin_block(size);
}

bool thin_block(BlockSize const size) {
    int const w = block_width(size);
    int const h = block_height(size);
    return (w == 4 && h >= 16) || (h == 4 && w >= 16);
}

bool same_side(InterFrameTools const& tools, std::array<int, 2> const& refs) {
    int const d0 = frame_distance(tools, refs[0]);
    int const d1 = frame_distance(tools, refs[1]);
    return (d0 < 0 && d1 < 0) || (d0 > 0 && d1 > 0);
}

// AV2 spec 5.20.3.1.
bool extended_sdp_size_allowed(BlockSize const size, PartitionType const partition) {
    constexpr int inter_sdp_max_block_size = 64;
    int const w = block_width(size);
    int const h = block_height(size);
    return w <= inter_sdp_max_block_size && h <= inter_sdp_max_block_size && w >= 8 && h >= 8
           && partition < PartitionType::Horz4A && partition != PartitionType::None;
}

int region_type_context(BlockSize const size) {
    int const samples = block_width(size) * block_height(size);
    if (samples <= 128) {
        return 0;
    }
    if (samples <= 512) {
        return 1;
    }
    return samples <= 1024 ? 2 : 3;
}

template<class Encoder>
void write_region_type(
    Encoder& encoder,
    FrameContext& fc,
    BlockSize const size,
    bool const intra_region
) {
    // region_type: INTRA_REGION is 0, MIXED_REGION 1.
    auto const ctx = static_cast<size_t>(region_type_context(size));
    encoder.encode_flag(!intra_region, fc.region_type_cdf[ctx]);
}

// AV2 spec 8.3.2.
int skip_mode_context(InterBlockSyntax const& block) {
    int ctx = 0;
    for (InterNeighbour const& n : block.npos_buf.list()) {
        ctx += n.skip_mode ? 1 : 0;
    }
    return ctx;
}

int is_inter_context(InterBlockSyntax const& block) {
    std::span<InterNeighbour const> const list = block.npos_buf.list();
    if (list.size() == 2) {
        bool const intra0 = !list[0].is_inter;
        bool const intra1 = !list[1].is_inter;
        if (intra0 && intra1) {
            return 3;
        }
        return intra0 || intra1 ? 1 : 0;
    }
    if (list.size() == 1) {
        return list[0].is_inter ? 0 : 2;
    }
    return 0;
}

int tip_mode_context(InterBlockSyntax const& block) {
    int ctx = 0;
    for (InterNeighbour const& n : block.npos_buf.list()) {
        ctx += n.ref_frames[0] == tip_frame ? 1 : 0;
    }
    return ctx;
}

int comp_mode_context(InterBlockSyntax const& block) {
    InterFrameTools const& t = block.tools;
    std::span<InterNeighbour const> const list = block.npos_buf.list();
    auto const single = [](InterNeighbour const& n) {
        return !is_inter_ref_frame(n.ref_frames[1]);
    };
    auto const backward = [&](InterNeighbour const& n) {
        return check_backward(t, n.ref_frames[0]);
    };
    if (list.size() == 2) {
        if (single(list[0]) && single(list[1])) {
            return backward(list[0]) != backward(list[1]) ? 1 : 0;
        }
        if (single(list[0])) {
            return 2 + (backward(list[0]) || !list[0].is_inter ? 1 : 0);
        }
        if (single(list[1])) {
            return 2 + (backward(list[1]) || !list[1].is_inter ? 1 : 0);
        }
        return 4;
    }
    if (list.size() == 1) {
        if (!single(list[0])) {
            return 3;
        }
        return backward(list[0]) ? 1 : 0;
    }
    return 1;
}

int reference_context(InterBlockSyntax const& block, int const ref) {
    int const this_count = count_refs(block, ref);
    int next_count = 0;
    for (int i = ref + 1; i < block.tools.num_total_refs; ++i) {
        next_count += count_refs(block, i);
    }
    if (this_count == next_count) {
        return 1;
    }
    return this_count < next_count ? 0 : 2;
}

int is_joint_context(InterBlockSyntax const& block) {
    InterFrameTools const& t = block.tools;
    std::array<int, 2> const& refs = block.inter.ref_frames;
    int const hint0 = t.ref_order_hints[static_cast<size_t>(refs[0])];
    int const hint1 = t.ref_order_hints[static_cast<size_t>(refs[1])];
    int const first = std::abs(relative_dist(hint0, t.order_hint));
    int const second = std::abs(relative_dist(hint1, t.order_hint));
    bool const restricted_mismatch =
        (hint0 == restricted_order_hint) != (hint1 == restricted_order_hint);
    return same_side(t, refs) || first != second || restricted_mismatch ? 1 : 0;
}

int comp_group_idx_context(InterBlockSyntax const& block) {
    InterFrameTools const& t = block.tools;
    std::array<int, 2> const& refs = block.inter.ref_frames;
    int const bck_hint = t.ref_order_hints[static_cast<size_t>(refs[0])];
    int const fwd_hint = t.ref_order_hints[static_cast<size_t>(refs[1])];
    int const bck = std::abs(relative_dist(t.order_hint, fwd_hint));
    int const fwd = std::abs(relative_dist(bck_hint, t.order_hint));
    std::array<int, 2> ctxs{};
    std::span<InterNeighbour const> const list = block.npos_buf.list();
    for (size_t n = 0; n < list.size(); ++n) {
        if (is_inter_ref_frame(list[n].ref_frames[1])) {
            ctxs[n] = list[n].comp_group_idx;
        } else if (list[n].ref_frames[0] == t.furthest_future) {
            ctxs[n] = 2;
        }
    }
    constexpr int offset = 6;
    return ctxs[0] + ctxs[1] + (std::min(ctxs[0], ctxs[1]) > 0 ? 1 : 0) + (fwd == bck ? offset : 0);
}

int interp_filter_context(InterBlockSyntax const& block) {
    constexpr int none = 3;
    int const ref = block.inter.ref_frames[0];
    std::span<InterNeighbour const> const list = block.npos.list();
    auto const type = [&](size_t const n) {
        if (n >= list.size()) {
            return none;
        }
        InterNeighbour const& neighbour = list[n];
        return neighbour.ref_frames[0] == ref || neighbour.ref_frames[1] == ref
                   ? static_cast<int>(neighbour.interp_filter)
                   : none;
    };
    int const left = type(0);
    int const above = type(1);
    int ctx = is_compound(block.inter) ? 4 : 0;
    if (left == above || above == none) {
        ctx += left;
    } else if (left == none) {
        ctx += above;
    } else {
        ctx += none;
    }
    return ctx;
}

int local_warp_context(InterBlockSyntax const& block) {
    int ctx = 0;
    bool warp = false;
    for (InterNeighbour const& n : block.npos.list()) {
        warp = warp || n.motion_mode >= MotionMode::LocalWarp;
        ctx += n.motion_mode == MotionMode::LocalWarp ? 1 : 0;
    }
    return ctx + (warp ? 1 : 0);
}

int extend_warp_context(InterBlockSyntax const& block) {
    int ctx = 0;
    for (InterNeighbour const& n : block.npos.list()) {
        ctx += n.motion_mode >= MotionMode::LocalWarp ? 1 : 0;
    }
    return ctx;
}

int refinemv_context(InterBlockSyntax const& block) {
    bool const optflow = early_optflow(block);
    PredictionMode const mode = block.inter.mode;
    int ctx = 1 + static_cast<int>(to_index(mode) - to_index(NearNearMv)) + (optflow ? 6 : 0);
    if (optflow && mode > GlobalGlobalMv) {
        --ctx;
    }
    return ctx;
}

// AV2 spec 5.20.5.9.
bool skip_mode_coded(InterBlockSyntax const& block) {
    return !segment_feature_skip_or_globalmv(block) && block.tools.skip_mode_present
           && compound_reference_allowed(block.block.size) && !block.block.intra_region;
}

// AV2 spec 5.20.7.3.
bool is_inter_coded(InterBlockSyntax const& block) {
    IntraBlockSyntax const& b = block.block;
    return !b.intra_region && !block.skip_mode && !segment_globalmv_active(b)
           && (b.tree != TreeType::Shared || b.size == b.chroma_size);
}

bool inter_intrabc_coded(InterBlockSyntax const& block) {
    IntraBlockSyntax const& b = block.block;
    return !block.is_inter && b.tools.allow_intrabc && block_width(b.size) <= 64
           && block_height(b.size) <= 64 && b.size != BlockSize::Block64x64 && !b.intra_region;
}

// AV2 spec 5.20.7.14 motion_mode_allowed.
std::array<bool, motion_mode_count> allowed_motion_modes(InterBlockSyntax const& block) {
    std::array<bool, motion_mode_count> allowed{};
    auto const set = [&allowed](MotionMode const mode, bool const value) {
        allowed[static_cast<size_t>(mode)] = value;
    };
    InterModeSyntax const& in = block.inter;
    BlockSize const size = block.block.size;
    if (in.mode == WarpMv) {
        set(MotionMode::DeltaWarp, true);
        return allowed;
    }
    if (in.mode == WarpNewMv) {
        set(MotionMode::LocalWarp, in.warp_sample_found[0]);
        set(MotionMode::ExtendWarp, in.warp_sample_found[0]);
        set(MotionMode::DeltaWarp, true);
        return allowed;
    }
    bool const compound = is_compound(in);
    if (block.skip_mode || in.use_bawp || in.ref_frames[0] == tip_frame
        || segment_feature_skip_or_globalmv(block) || (compound && thin_block(size))) {
        return allowed;
    }
    set(MotionMode::InterIntra,
        !compound && to_index(size) >= to_index(BlockSize::Block8x8) && block_width(size) <= 64
            && block_height(size) <= 64);
    if (in.ref_frames[0] == in.ref_frames[1]) {
        return allowed;
    }
    InterFrameTools const& t = block.tools;
    if (!t.force_integer_mv && (in.mode == GlobalMv || in.mode == GlobalGlobalMv)
        && t.global_motion[static_cast<size_t>(in.ref_frames[0])]) {
        return allowed;
    }
    if (min_side(size) < 8) {
        return allowed;
    }
    set(MotionMode::LocalWarp,
        !t.force_integer_mv && in.mode == NewNewMv && !early_optflow(block)
            && t.opfl_refine != OpflRefine::All && in.warp_sample_found[0]
            && in.warp_sample_found[1]);
    return allowed;
}

// AV2 spec 5.20.7.17.
bool refinemv_allowed(InterBlockSyntax const& block) {
    InterModeSyntax const& in = block.inter;
    InterFrameTools const& t = block.tools;
    BlockSize const size = block.block.size;
    int const w = block_width(size);
    int const h = block_height(size);
    if (!t.enable_refinemv || !is_compound(in) || (w < 16 && h < 16) || w < 8 || h < 8) {
        return false;
    }
    // is_refinemv_allowed_mode.
    if (block.skip_mode || in.mode == GlobalGlobalMv || in.motion_mode != MotionMode::Simple) {
        return false;
    }
    if (t.opfl_refine == OpflRefine::Switchable && has_newmv(in.mode) && !early_optflow(block)) {
        return false;
    }
    // is_refinemv_allowed_reference.
    std::array<int, 2> const& refs = in.ref_frames;
    if (t.switch_frame || reference_scaled(t, refs[0]) || reference_scaled(t, refs[1])) {
        return false;
    }
    int const d0 = relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[0])]);
    int const d1 = relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[1])]);
    return d0 != 0 && d0 == -d1;
}

bool refinemv_switchable(InterBlockSyntax const& block) {
    PredictionMode const mode = block.inter.mode;
    return mode != NearNearMv
           && (mode != JointNewMv || !early_optflow(block)
               || block.tools.opfl_refine != OpflRefine::Switchable);
}

// AV2 spec 5.20.7.7.
bool warp_delta_coded(InterBlockSyntax const& block) {
    return block.inter.mode == WarpNewMv
           && (warp_delta_six_param(block) || block.inter.warp_idx == 0);
}

bool warp_delta_six_param(InterBlockSyntax const& block) {
    return block.tools.enable_six_param_warp_delta && block.inter.warp_idx == 1;
}

bool has_second_drl(InterBlockSyntax const& block) {
    PredictionMode const mode = block.inter.mode;
    return (mode == NearNearMv || mode == NearNewMv) && !block.skip_mode && !early_optflow(block);
}

// AV2 spec 5.20.7.13 and 5.20.7.19.
bool reads_difference(InterBlockSyntax const& block, int const list) {
    InterModeSyntax const& in = block.inter;
    if (!block.is_inter || (list == 1 && !is_compound(in))) {
        return false;
    }
    if (in.mode == JointNewMv) {
        return list == joint_base_list(block);
    }
    if (list == 0) {
        return in.mode == NewMv || in.mode == WarpNewMv || in.mode == NewNewMv
               || in.mode == NewNearMv || (in.mode == WarpMv && in.warpmv_with_mvd);
    }
    return in.mode == NewNewMv || in.mode == NearNewMv;
}

WedgeSymbols wedge_symbols(int const wedge_index) {
    for (int angle = 0; angle < wedge_angle_count; ++angle) {
        auto const& row = wedge_angle_dist_index[static_cast<size_t>(angle)];
        for (int dist = 0; dist < wedge_dists; ++dist) {
            if (row[static_cast<size_t>(dist)] == wedge_index) {
                return {
                    .quad = angle / quad_wedge_angles,
                    .angle = angle % quad_wedge_angles,
                    .dist = dist,
                };
            }
        }
    }
    NY_ASSERT(false);
    return {};
}

namespace {

// AV2 spec 5.20.7.1 up to the start of the intra or inter mode info.
template<class Encoder>
void write_inter_header(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    IntraBlockSyntax const& block = b.block;
    write_inter_segment_id(encoder, fc, b, true);

    if (skip_mode_coded(b)) {
        auto const ctx = static_cast<size_t>(skip_mode_context(b));
        encoder.encode_flag(b.skip_mode, fc.skip_mode_cdfs[ctx]);
    } else {
        NY_ASSERT(!b.skip_mode);
    }

    if (is_inter_coded(b)) {
        auto const ctx = static_cast<size_t>(is_inter_context(b));
        encoder.encode_flag(b.is_inter, fc.intra_inter_cdf[ctx]);
    } else {
        NY_ASSERT(b.is_inter == !block.intra_region);
    }
    if (inter_intrabc_coded(b)) {
        auto const ctx = static_cast<size_t>(intrabc_context(block.neighbours));
        encoder.encode_flag(block.use_intrabc, fc.intrabc_cdf[ctx]);
    } else {
        NY_ASSERT(!block.use_intrabc);
    }

    if (b.is_inter || block.use_intrabc) {
        if (skip_flag_coded(block)) {
            std::array<bool, 2> skips{};
            std::span<InterNeighbour const> const list = b.npos_buf.list();
            for (size_t n = 0; n < list.size(); ++n) {
                skips[n] = list[n].skip;
            }
            auto const ctx = static_cast<size_t>(skip_context(skips, b.skip_mode));
            encoder.encode_flag(block.skip, fc.skip_txfm_cdfs[ctx]);
        } else {
            NY_ASSERT(block.skip);
        }
    } else {
        // SEG_LVL_SKIP is for inter blocks; an intra block has skip_flag 0.
        NY_ASSERT(!block.skip && !segment_skip_active(block));
    }

    if (!block.tools.segid_preskip) {
        write_inter_segment_id(encoder, fc, b, false);
    }
    write_block_filters(encoder, fc, block);
}

} // namespace

bool InterModeRates::supported(InterFrameTools const& t) {
    return t.interpolation_filter && !t.tip_enabled && !t.allow_warpmv_mode && !t.allow_bawp
           && !t.per_block_precision && !t.enable_adaptive_mvd && !t.enable_mvd_sign_derive
           && !t.enable_masked_compound && !t.enable_cwp && t.opfl_refine == OpflRefine::None
           && !std::ranges::contains(t.enabled_motion_modes, true);
}

InterModeRates::InterModeRates(FrameContext const& fc, int const max_drl_bits) {
    // Each index below the limit terminates with a zero. The last index is all ones.
    auto const fill = [&](DrlRates& rates, auto const& cdf) {
        Rate prefix;
        for (int i = 0; i < max_drl_bits; ++i) {
            auto const& row = cdf(static_cast<size_t>(std::min(i, drl_cdf_types - 1)));
            rates[static_cast<size_t>(i)] = prefix + symbol_rate(row, 0, 2);
            prefix += symbol_rate(row, 1, 2);
        }
        rates[static_cast<size_t>(max_drl_bits)] = prefix;
    };
    fill(skip_drl, [&](size_t i) -> auto const& {
        return fc.skip_drl_cdf[i];
    });
    for (size_t ctx = 0; ctx < drl.size(); ++ctx) {
        fill(drl[ctx], [&](size_t i) -> auto const& {
            return fc.drl_cdf[i][ctx];
        });
        symbol_rates(fc.inter_single_mode_cdf[ctx], 3, single[ctx]);
        symbol_rates(fc.inter_compound_mode_non_joint_type_cdf[ctx], 5, compound[ctx]);
    }
}

Rate inter_reference_rate(FrameContext& fc, InterBlockSyntax const& block) {
    CostCounter counter;
    write_inter_header(counter, fc, block);
    write_ref_frames(counter, fc, block);
    if (!block.skip_mode && is_compound(block.inter)) {
        NY_ASSERT(block.inter.ref_frames[0] != block.inter.ref_frames[1]);
        auto const ctx = static_cast<size_t>(is_joint_context(block));
        counter.encode_flag(false, fc.inter_compound_mode_is_joint_cdf[ctx]);
    }
    return counter.rate();
}

template<class Encoder>
void write_inter_frame_mode_info(Encoder& encoder, FrameContext& fc, InterBlockSyntax const& b) {
    IntraBlockSyntax const& block = b.block;
    write_inter_header(encoder, fc, b);
    if (block.use_intrabc) {
        NY_ASSERT(intrabc_syntax_codable(block.intrabc) && !block.intrabc.tools.morph_pred_allowed);
        write_intrabc_info(encoder, fc, block.intrabc);
    } else if (b.is_inter) {
        write_inter_block_mode_info(encoder, fc, b);
    } else {
        write_intra_block_mode_info(encoder, fc, block);
    }
}

template void write_region_type<RangeEncoder>(RangeEncoder&, FrameContext&, BlockSize, bool);
template void write_region_type<CostCounter>(CostCounter&, FrameContext&, BlockSize, bool);
template void write_inter_frame_mode_info<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    InterBlockSyntax const&
);
template void write_inter_frame_mode_info<CostCounter>(
    CostCounter&,
    FrameContext&,
    InterBlockSyntax const&
);

} // namespace nyav2
