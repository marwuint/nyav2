#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
#include "av2/common/mvref_common.h"
#include "av2/common/pred_common.h"
#include "av2/common/reconinter.h"
#include "av2/common/reconintra.h"
#include "av2/common/scale.h"
#include "av2/common/warped_motion.h"
#include "av2/decoder/decodemv.h"
#include "av2/decoder/decoder.h"
#include "avm_dsp/bitreader.h"
#include "config/avm_dsp_rtcd.h"
}

// The block syntax of inter frames against AVM's reader: random frames and random legal blocks
// are written with write_inter_frame_mode_info, then AVM's av2_read_mode_info decodes them one
// by one. Every decoded field, a sentinel after each block and the adapted CDFs must match.
//
// Motion vector prediction stays AVM's: the scenes place real neighbour blocks in AVM's mode
// info grid, and the values the syntax takes from find_mode_ctx (NewMvContext, WarpMvCount,
// WarpSampleFound) come from AVM's functions on the same grid. Every neighbour has zero motion
// vectors and identity warps, and every global motion is the identity, so the predicted vectors
// are zero and a decoded vector equals the coded difference.

namespace {

using nyav2::BlockSize;
using nyav2::CompoundType;
using nyav2::Dpcm;
using nyav2::FrameContext;
using nyav2::InterBlockSyntax;
using nyav2::InterFrameTools;
using nyav2::InterModeSyntax;
using nyav2::InterNeighbour;
using nyav2::InterpFilter;
using nyav2::IntraBlockSyntax;
using nyav2::IntraFrameTools;
using nyav2::IntraNeighbour;
using nyav2::MotionMode;
using nyav2::Mv;
using nyav2::MvPrecision;
using nyav2::OpflRefine;
using nyav2::RangeEncoder;
using nyav2::TreeType;
using nyav2::UvPredictionMode;
using PM = nyav2::PredictionMode;

static_assert(sizeof(FrameContext) <= offsetof(FRAME_CONTEXT, initialized));
static_assert(nyav2::max_inter_refs == INTER_REFS_PER_FRAME);
static_assert(nyav2::max_warp_ref_candidates == MAX_WARP_REF_CANDIDATES);
static_assert(nyav2::max_cwp_count == MAX_CWP_NUM);
static_assert(nyav2::cwp_equal == CWP_EQUAL);
static_assert(nyav2::jmvd_scale_mode_count == JOINT_NEWMV_SCALE_FACTOR_CNT);
static_assert(nyav2::jmvd_amvd_scale_mode_count == JOINT_AMVD_SCALE_FACTOR_CNT);
static_assert(nyav2::explicit_bawp_scale_count == EXPLICIT_BAWP_SCALE_CNT);
static_assert(nyav2::warp_delta_symbols_low == WARP_DELTA_NUMSYMBOLS_LOW);
static_assert(nyav2::warp_delta_symbols_high == WARP_DELTA_NUMSYMBOLS_HIGH);
static_assert(nyav2::max_ref_mv_stack_size == MAX_REF_MV_STACK_SIZE);
static_assert(nyav2::warp_mv_contexts == WARPMV_MODE_CONTEXT);
static_assert(nyav2::new_mv_contexts == INTER_MODE_CONTEXTS);
static_assert(nyav2::wedge_count == MAX_WEDGE_TYPES);
static_assert(nyav2::motion_mode_count == MOTION_MODES);
static_assert(nyav2::inter_intra_mode_count == INTERINTRA_MODES);
static_assert(static_cast<int>(PM::NearMv) == NEARMV);
static_assert(static_cast<int>(PM::GlobalMv) == GLOBALMV);
static_assert(static_cast<int>(PM::NewMv) == NEWMV);
static_assert(static_cast<int>(PM::WarpMv) == WARPMV);
static_assert(static_cast<int>(PM::WarpNewMv) == WARP_NEWMV);
static_assert(static_cast<int>(PM::NearNearMv) == NEAR_NEARMV);
static_assert(static_cast<int>(PM::NearNewMv) == NEAR_NEWMV);
static_assert(static_cast<int>(PM::NewNearMv) == NEW_NEARMV);
static_assert(static_cast<int>(PM::GlobalGlobalMv) == GLOBAL_GLOBALMV);
static_assert(static_cast<int>(PM::NewNewMv) == NEW_NEWMV);
static_assert(static_cast<int>(PM::JointNewMv) == JOINT_NEWMV);
static_assert(static_cast<int>(PM::NearNearMvOptflow) == NEAR_NEARMV_OPTFLOW);
static_assert(static_cast<int>(PM::NearNewMvOptflow) == NEAR_NEWMV_OPTFLOW);
static_assert(static_cast<int>(PM::NewNearMvOptflow) == NEW_NEARMV_OPTFLOW);
static_assert(static_cast<int>(PM::NewNewMvOptflow) == NEW_NEWMV_OPTFLOW);
static_assert(static_cast<int>(PM::JointNewMvOptflow) == JOINT_NEWMV_OPTFLOW);
static_assert(static_cast<int>(MotionMode::Simple) == SIMPLE_TRANSLATION);
static_assert(static_cast<int>(MotionMode::InterIntra) == INTERINTRA);
static_assert(static_cast<int>(MotionMode::LocalWarp) == WARP_CAUSAL);
static_assert(static_cast<int>(MotionMode::DeltaWarp) == WARP_DELTA);
static_assert(static_cast<int>(MotionMode::ExtendWarp) == WARP_EXTEND);
static_assert(static_cast<int>(nyav2::InterIntraMode::Dc) == II_DC_PRED);
static_assert(static_cast<int>(nyav2::InterIntraMode::V) == II_V_PRED);
static_assert(static_cast<int>(nyav2::InterIntraMode::H) == II_H_PRED);
static_assert(static_cast<int>(nyav2::InterIntraMode::Smooth) == II_SMOOTH_PRED);
static_assert(static_cast<int>(InterpFilter::EightTap) == EIGHTTAP_REGULAR);
static_assert(static_cast<int>(InterpFilter::EightTapSmooth) == EIGHTTAP_SMOOTH);
static_assert(static_cast<int>(InterpFilter::EightTapSharp) == MULTITAP_SHARP);
static_assert(static_cast<int>(InterpFilter::Bilinear) == BILINEAR);
static_assert(nyav2::to_int(MvPrecision::OnePel) == MV_PRECISION_ONE_PEL);
static_assert(nyav2::to_int(MvPrecision::EighthPel) == MV_PRECISION_ONE_EIGHTH_PEL);
static_assert(static_cast<int>(TreeType::Chroma) == CHROMA_PART);

constexpr int frame_mi = 128; // a 512x512 frame
constexpr int frame_size = frame_mi * MI_SIZE;
constexpr int sentinel_bits = 8;
constexpr int cdef_mi = 16;

using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

template<typename T>
T pick(Rng& rng, std::span<T const> const values) {
    return values[static_cast<size_t>(below(rng, static_cast<int>(values.size())))];
}

BlockSize block(int const i) {
    return static_cast<BlockSize>(i);
}

size_t at(int const row, int const col) {
    return static_cast<size_t>((row * frame_mi) + col);
}

// Prints the first mismatches, then counts each as a failure.
void same(char const* const what, int const ours, int const theirs, int const where) {
    if (ours == theirs) {
        return;
    }
    static int printed = 0;
    if (printed++ < 40) {
        std::println(stderr, "{}: ours {} AVM {} (block {})", what, ours, theirs, where);
    }
    CHECK(ours == theirs);
}

// Our RefFrame values as AVM's MV_REFERENCE_FRAME.
int8_t avm_ref(int const ref) {
    if (ref == nyav2::tip_frame) {
        return TIP_FRAME;
    }
    if (ref == nyav2::intra_frame) {
        return INTRA_FRAME;
    }
    if (ref == nyav2::no_ref_frame) {
        return NONE_FRAME;
    }
    return static_cast<int8_t>(ref);
}

int avm_compound_type(CompoundType const type) {
    switch (type) {
    case CompoundType::Wedge:
        return COMPOUND_WEDGE;
    case CompoundType::DiffWeighted:
        return COMPOUND_DIFFWTD;
    default:
        return COMPOUND_AVERAGE;
    }
}

bool is_compound(InterModeSyntax const& in) {
    return nyav2::is_inter_ref_frame(in.ref_frames[1]);
}

PM mode_with_optflow(PM const mode, bool const optflow) {
    if (!optflow) {
        return mode;
    }
    switch (mode) {
    case PM::NearNearMv:
        return PM::NearNearMvOptflow;
    case PM::NearNewMv:
        return PM::NearNewMvOptflow;
    case PM::NewNearMv:
        return PM::NewNearMvOptflow;
    case PM::NewNewMv:
        return PM::NewNewMvOptflow;
    case PM::JointNewMv:
        return PM::JointNewMvOptflow;
    default:
        return mode;
    }
}

bool segment_skip_or_globalmv(InterBlockSyntax const& b) {
    return nyav2::segment_skip_active(b.block) || nyav2::segment_globalmv_active(b.block);
}

// 5.20.7.6 opfl_allowed_for_refs and whether use_optflow is coded after the compound mode;
// the writer keeps these file-local.
bool optflow_allowed_for_refs(InterBlockSyntax const& b) {
    InterFrameTools const& t = b.tools;
    std::array<int, 2> const& refs = b.inter.ref_frames;
    if (t.switch_frame || nyav2::reference_scaled(t, refs[0])
        || nyav2::reference_scaled(t, refs[1])) {
        return false;
    }
    int const d0 =
        nyav2::relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[0])]);
    int const d1 =
        nyav2::relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(refs[1])]);
    return (d0 <= 0) != (d1 <= 0);
}

bool optflow_coded(InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    BlockSize const size = b.block.size;
    return !b.skip_mode && !segment_skip_or_globalmv(b) && is_compound(in)
           && b.tools.opfl_refine == OpflRefine::Switchable && optflow_allowed_for_refs(b)
           && nyav2::block_width(size) >= 8 && nyav2::block_height(size) >= 8
           && in.mode != PM::GlobalGlobalMv;
}

bool early_optflow(InterBlockSyntax const& b) {
    return optflow_coded(b) && b.inter.use_optflow;
}

bool implicit_optflow(InterBlockSyntax const& b) {
    InterModeSyntax const& in = b.inter;
    BlockSize const size = b.block.size;
    return is_compound(in) && b.tools.opfl_refine == OpflRefine::All
           && in.compound_type == CompoundType::Average && in.mode != PM::GlobalGlobalMv
           && !b.skip_mode && in.cwp_index == 0 && optflow_allowed_for_refs(b)
           && nyav2::block_width(size) >= 8 && nyav2::block_height(size) >= 8;
}

// ---------------------------------------------------------------------------------------
// Pure functions against AVM's.

void check_pure() {
    // get_relative_dist.
    OrderHintInfo oh{};
    oh.order_hint_bits_minus_1 = 6;
    for (int a = 0; a < 400; a += 3) {
        for (int b = 0; b < 400; b += 7) {
            same("relative_dist", nyav2::relative_dist(a, b), get_relative_dist(&oh, a, b), a);
        }
    }
    // The wedge index coding.
    for (int index = 0; index < nyav2::wedge_count; ++index) {
        nyav2::WedgeSymbols const code = nyav2::wedge_symbols(index);
        int const angle = (code.quad * QUAD_WEDGE_ANGLES) + code.angle;
        same("wedge_symbols", index, wedge_angle_dist_2_index[angle][code.dist], index);
    }
    for (int i = 0; i < BLOCK_SIZES_ALL; ++i) {
        auto const size = static_cast<BLOCK_SIZE>(i);
        same("wedge_allowed", nyav2::wedge_allowed(block(i)) ? 1 : 0, av2_is_wedge_used(size), i);
        same(
            "compound_reference_allowed",
            nyav2::compound_reference_allowed(block(i)) ? 1 : 0,
            is_comp_ref_allowed(size) ? 1 : 0,
            i
        );
        same("thin_block", nyav2::thin_block(block(i)) ? 1 : 0, is_thin_4xn_nx4_block(size), i);
        same(
            "region_type_context",
            nyav2::region_type_context(block(i)),
            get_intra_region_context(size),
            i
        );
        for (int p = 0; p < EXT_PARTITION_TYPES; ++p) {
            auto const partition = static_cast<nyav2::PartitionType>(p);
            // AVM's check leaves PARTITION_NONE to its caller.
            int const theirs =
                p != PARTITION_NONE
                && is_bsize_allowed_for_extended_sdp(size, static_cast<PARTITION_TYPE>(p));
            same(
                "extended_sdp_size_allowed",
                nyav2::extended_sdp_size_allowed(block(i), partition) ? 1 : 0,
                theirs != 0 ? 1 : 0,
                i
            );
        }
    }
}

// region_type through AVM's reader.
void check_region_type(Rng& rng) {
    FrameContext fc;
    nyav2::init_default(fc, 100, false);
    auto avm_fc = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(avm_fc.get(), &fc, sizeof(FrameContext));
    RangeEncoder encoder;
    std::vector<std::pair<BlockSize, bool>> values;
    for (int i = 0; i < 2000; ++i) {
        BlockSize const size = block(below(rng, BLOCK_SIZES_ALL));
        bool const intra = coin(rng);
        nyav2::write_region_type(encoder, fc, size, intra);
        values.emplace_back(size, intra);
    }
    std::vector<uint8_t> const bytes = encoder.finish();
    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    for (size_t i = 0; i < values.size(); ++i) {
        auto const [size, intra] = values[i];
        int const ctx = get_intra_region_context(static_cast<BLOCK_SIZE>(size));
        int const region = avm_read_symbol(&reader, avm_fc->region_type_cdf[ctx], 2, ACCT_INFO());
        same(
            "region_type",
            intra ? INTRA_REGION : MIXED_INTER_INTRA_REGION,
            region,
            static_cast<int>(i)
        );
    }
    CHECK(std::memcmp(&fc, avm_fc.get(), sizeof(FrameContext)) == 0);
}

// ---------------------------------------------------------------------------------------
// Random frames.

struct Frame {
    // An intra frame (KEY_FRAME or INTRA_ONLY_FRAME): its blocks go through
    // write_intra_frame_mode_info, and `inter` keeps only force_integer_mv.
    bool intra_frame = false;
    bool intra_only = false;
    bool enable_bawp = false; // morph_pred in an intra frame with screen content tools
    IntraFrameTools intra;
    InterFrameTools inter;
    std::array<int, 2> skip_mode_frames{}; // SkipModeFrame
    std::array<int, 2> tip_refs{}; // ClosestPast and ClosestFuture, the frames TIP projects
    int max_bvp_drl_bits = 1;
    // The (RefFrame[ 0 ], RefFrame[ 1 ]) pairs read_compound_ref can return.
    std::vector<std::array<int, 2>> compound_pairs;
};

// Every pair read_compound_ref (5.20.7.11) reaches, by trying both values of each coded bit.
void explore_compound(
    InterFrameTools const& t,
    int const ref,
    int const found,
    std::array<int, 2> refs,
    std::vector<std::array<int, 2>>& out
) {
    int const last = t.num_total_refs - 1;
    if (ref >= last || found == 2) {
        for (int i = found; i < 2; ++i) {
            refs[static_cast<size_t>(i)] = last;
        }
        if (std::ranges::find(out, refs) == out.end()) {
            out.push_back(refs);
        }
        return;
    }
    bool const forced =
        found == 0 && (ref == 2 || (ref + 1 >= t.num_same_ref_compound && ref + 1 == last));
    if (!forced) {
        explore_compound(t, ref + 1, found, refs, out);
    }
    refs[static_cast<size_t>(found)] = ref;
    explore_compound(t, ref < t.num_same_ref_compound ? ref : ref + 1, found + 1, refs, out);
}

IntraFrameTools random_intra_tools(Rng& rng) {
    IntraFrameTools t;
    std::array<BlockSize, 3> const sb_sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256
    };
    t.sb_size = sb_sizes[static_cast<size_t>(below(rng, 3))];
    std::array<std::array<int, 2>, 3> const formats{{{1, 1}, {1, 0}, {0, 0}}};
    auto const format = formats[static_cast<size_t>(below(rng, 3))];
    t.ss_x = format[0];
    t.ss_y = format[1];
    t.bit_depth = coin(rng) ? nyav2::BitDepth::Eight : nyav2::BitDepth::Ten;
    t.monochrome = coin(rng, 10);
    t.allow_screen_content_tools = coin(rng);
    t.allow_intrabc = t.allow_screen_content_tools && coin(rng, 60);
    t.enable_intra_dip = coin(rng, 60);
    t.enable_mrls = coin(rng, 70);
    t.enable_idtx_intra = coin(rng, 70);
    t.enable_cfl_intra = coin(rng, 70);
    t.enable_mhccp = coin(rng, 70);
    t.segmentation_enabled = coin(rng, 40);
    t.enable_ext_seg = coin(rng);
    t.last_active_segid = below(rng, t.enable_ext_seg ? nyav2::max_segments : 8);
    for (bool& lossless : t.lossless) {
        lossless = coin(rng, 20);
    }
    // SegIdPreSkip: a SEG_LVL_SKIP or SEG_LVL_GLOBALMV feature on an active segment.
    t.segid_preskip = false;
    if (t.segmentation_enabled && coin(rng)) {
        for (size_t i = 0; std::cmp_less_equal(i, t.last_active_segid); ++i) {
            t.seg_skip[i] = coin(rng, 25);
            t.seg_globalmv[i] = coin(rng, 25);
            t.segid_preskip = t.segid_preskip || t.seg_skip[i] || t.seg_globalmv[i];
        }
    }
    int const sb_width = nyav2::block_width(t.sb_size);
    t.gdf_per_block = coin(rng, 60);
    t.gdf_block_size =
        coin(rng) ? std::max(sb_width, 128) : std::max(sb_width, nyav2::min_gdf_block_size);
    t.cdef_frame_enable = coin(rng, 70);
    t.cdef_strengths = 1 + below(rng, nyav2::max_cdef_strengths);
    t.cdef_on_skip = coin(rng);
    t.enable_ccso = coin(rng, 70);
    for (bool& plane : t.ccso_planes) {
        plane = coin(rng, 70);
    }
    t.ccso_unit_log2 = coin(rng) ? 8 : nyav2::block_width_mi_log2(t.sb_size) + 2;
    t.delta_q_present = coin(rng, 60);
    // LosslessArray needs delta_q_present 0.
    if (t.delta_q_present) {
        t.lossless.fill(false);
    }
    t.frame_is_intra = false;
    return t;
}

Frame random_frame(Rng& rng) {
    Frame f;
    f.intra = random_intra_tools(rng);
    IntraFrameTools const& it = f.intra;
    InterFrameTools& t = f.inter;
    t.num_total_refs = 1 + below(rng, nyav2::max_inter_refs);
    t.num_same_ref_compound = below(rng, t.num_total_refs + 1);
    t.order_hint = 40 + below(rng, 40);
    for (size_t i = 0; i < t.ref_order_hints.size(); ++i) {
        int const pick_side = below(rng, 10);
        int offset = 1 + below(rng, 12);
        if (pick_side < 6) {
            offset = -offset; // past
        } else if (pick_side == 9) {
            offset = 0;
        }
        t.ref_order_hints[i] = t.order_hint + offset;
        t.ref_scaled[i] = coin(rng, 10);
        t.global_motion[i] = coin(rng, 30);
    }
    // Distinct order hints, none the current one: where AVM's TIP reference pair (the sorted
    // neighbours of the current frame) is the spec's ClosestPast and ClosestFuture.
    bool const distinct = coin(rng, 40);
    if (distinct) {
        std::vector<int> offsets;
        for (int d = 1; d <= 12; ++d) {
            offsets.push_back(d);
            offsets.push_back(-d);
        }
        std::ranges::shuffle(offsets, rng);
        for (size_t i = 0; i < t.ref_order_hints.size(); ++i) {
            t.ref_order_hints[i] = t.order_hint + offsets[i];
        }
    }
    // A reference mirrored about the current frame: refinemv (5.20.7.17) needs such a pair.
    if (t.num_total_refs >= 2 && coin(rng, 30)) {
        auto const i = static_cast<size_t>(below(rng, t.num_total_refs - 1));
        auto const j =
            i + 1 + static_cast<size_t>(below(rng, t.num_total_refs - 1 - static_cast<int>(i)));
        int const mirrored = (2 * t.order_hint) - t.ref_order_hints[i];
        bool const taken =
            std::ranges::find(t.ref_order_hints, mirrored) != t.ref_order_hints.end();
        if (mirrored != t.order_hint && (!distinct || !taken)) {
            t.ref_order_hints[j] = mirrored;
        }
    }
    // FurthestFuture and SkipSegFrame (7.8), as get_furthest_future_ref_index and
    // get_closest_pastcur_ref_or_ref0 pick them.
    t.furthest_future = nyav2::no_ref_frame;
    int closest_past = -1;
    int closest_future = -1;
    int cur_ref = -1;
    for (int i = 0; i < t.num_total_refs; ++i) {
        int const hint = t.ref_order_hints[static_cast<size_t>(i)];
        int const dist = nyav2::frame_distance(t, i);
        if (dist < 0
            && (t.furthest_future == nyav2::no_ref_frame
                || hint > t.ref_order_hints[static_cast<size_t>(t.furthest_future)])) {
            t.furthest_future = i;
        }
        if (dist > 0 && (closest_past < 0 || dist < nyav2::frame_distance(t, closest_past))) {
            closest_past = i;
        }
        if (dist < 0
            && (closest_future < 0
                || hint < t.ref_order_hints[static_cast<size_t>(closest_future)])) {
            closest_future = i;
        }
        if (dist == 0 && cur_ref < 0) {
            cur_ref = i;
        }
    }
    t.skip_seg_frame = cur_ref >= 0 ? cur_ref : std::max(closest_past, 0);
    t.switch_frame = coin(rng, 5);
    t.reference_select = t.num_total_refs >= 2 && coin(rng, 80);
    t.skip_mode_present = t.reference_select && !t.switch_frame && coin(rng, 70);
    t.tip_enabled = distinct && t.num_total_refs >= 2 && closest_past >= 0 && closest_future >= 0
                    && !t.switch_frame && coin(rng, 60);
    f.tip_refs = {closest_past, closest_future};
    t.enable_six_param_warp_delta = coin(rng);
    t.enabled_motion_modes[static_cast<size_t>(MotionMode::Simple)] = true;
    for (size_t m = 1; m < t.enabled_motion_modes.size(); ++m) {
        t.enabled_motion_modes[m] = coin(rng, 75);
    }
    t.allow_warpmv_mode =
        t.enabled_motion_modes[static_cast<size_t>(MotionMode::DeltaWarp)] && coin(rng, 75);
    t.opfl_refine = static_cast<OpflRefine>(below(rng, 3));
    t.enable_refinemv = coin(rng, 60);
    t.enable_cwp = coin(rng, 60);
    t.enable_masked_compound = coin(rng, 70);
    t.allow_bawp = coin(rng, 60);
    t.enable_adaptive_mvd = coin(rng, 60);
    t.enable_mvd_sign_derive = coin(rng, 60);
    t.force_integer_mv = it.allow_screen_content_tools && coin(rng, 20);
    if (t.force_integer_mv) {
        t.frame_precision = MvPrecision::OnePel;
    } else {
        std::array<MvPrecision, 6> const precisions{
            MvPrecision::OnePel,
            MvPrecision::HalfPel,
            MvPrecision::QuarterPel,
            MvPrecision::QuarterPel,
            MvPrecision::EighthPel,
            MvPrecision::EighthPel,
        };
        t.frame_precision = pick(rng, std::span<MvPrecision const>(precisions));
    }
    t.per_block_precision = t.frame_precision >= MvPrecision::HalfPel && coin(rng, 70);
    t.max_drl_bits = 1 + below(rng, nyav2::max_ref_mv_stack_size - 1);
    if (coin(rng, 30)) {
        t.interpolation_filter =
            static_cast<InterpFilter>(below(rng, nyav2::interp_filter_count));
    }
    t.segmentation_update_map = !it.segmentation_enabled || coin(rng, 75);
    t.segmentation_temporal_update = t.segmentation_update_map && coin(rng);

    // SkipModeFrame (skip_mode_params).
    auto const cur_to = [&](int const ref) {
        return std::abs(
            nyav2::relative_dist(t.order_hint, t.ref_order_hints[static_cast<size_t>(ref)])
        );
    };
    f.skip_mode_frames = {0, t.num_total_refs > 1 ? 1 : 0};
    if (t.num_total_refs > 1 && std::abs(cur_to(0) - cur_to(1)) > 1) {
        f.skip_mode_frames = {0, 0};
    }
    f.max_bvp_drl_bits = 1 + below(rng, nyav2::max_ref_bv_stack_size - 1);
    if (t.reference_select) {
        explore_compound(t, 0, 0, {0, 0}, f.compound_pairs);
    }
    if (coin(rng, 25)) {
        // An intra frame always codes the segment map and has no references to predict from.
        f.intra_frame = true;
        f.intra_only = coin(rng, 30);
        f.enable_bawp = coin(rng, 60);
        f.intra.frame_is_intra = true;
        f.intra.allow_intrabc = it.allow_screen_content_tools && coin(rng, 85);
        t.switch_frame = false;
        t.reference_select = false;
        t.skip_mode_present = false;
        t.tip_enabled = false;
        t.per_block_precision = false;
        t.frame_precision = t.force_integer_mv ? MvPrecision::OnePel : MvPrecision::QuarterPel;
        t.segmentation_update_map = true;
        t.segmentation_temporal_update = false;
        f.compound_pairs.clear();
        // SEG_LVL_SKIP is legal only on intra block copy blocks, so an intra frame needs a
        // segment without it for its other blocks.
        IntraFrameTools& seg = f.intra;
        auto const active = static_cast<size_t>(seg.last_active_segid + 1);
        if (!seg.allow_intrabc) {
            seg.seg_skip.fill(false);
        }
        if (std::all_of(seg.seg_skip.begin(), seg.seg_skip.begin() + active, std::identity{})) {
            seg.seg_skip[0] = false;
        }
        seg.segid_preskip = false;
        for (size_t i = 0; i < active; ++i) {
            seg.segid_preskip = seg.segid_preskip || seg.seg_skip[i] || seg.seg_globalmv[i];
        }
    }
    return f;
}

// ---------------------------------------------------------------------------------------
// Random blocks.

// One neighbouring 4x4 unit: the block AVM sees in its grid and the values our syntax reads.
struct Cell {
    MB_MODE_INFO m{};
    InterNeighbour inter;
    IntraNeighbour intra;
    int joint_mode = 0; // IntraJointMode; DC_PRED for an inter or intra block copy block
    nyav2::Palette palette;
    bool seg_id_predicted = false;
    bool morph_pred = false; // MorphPreds of an intra block copy block in an intra frame
};

enum class Kind : uint8_t {
    Intra,
    Intrabc,
    Tip,
    Single,
    Compound
};

MB_MODE_INFO intra_mbmi() {
    MB_MODE_INFO mbmi{};
    mbmi.ref_frame[0] = INTRA_FRAME;
    mbmi.ref_frame[1] = NONE_FRAME;
    mbmi.cwp_idx = CWP_EQUAL;
    mbmi.wm_params[0] = default_warp_params;
    mbmi.wm_params[1] = default_warp_params;
    mbmi.region_type = MIXED_INTER_INTRA_REGION;
    mbmi.chroma_ref_info.is_chroma_ref = 1;
    return mbmi;
}

// `size` distinct colors below `levels`, ascending.
nyav2::Palette random_palette(
    Rng& rng,
    int const size,
    int const levels,
    std::vector<int> const& pool
) {
    std::vector<int> colors;
    while (std::ssize(colors) < size) {
        bool const pooled = !pool.empty() && coin(rng);
        int const color = pooled
                              ? pool[static_cast<size_t>(below(rng, static_cast<int>(pool.size())))]
                              : below(rng, levels);
        if (std::ranges::find(colors, color) == colors.end()) {
            colors.push_back(color);
        }
    }
    std::ranges::sort(colors);
    nyav2::Palette p;
    p.size = size;
    for (size_t i = 0; i < colors.size(); ++i) {
        p.colors[i] = static_cast<uint16_t>(colors[i]);
    }
    return p;
}

// A random precision the block may use, with use_most_probable_precision to match.
MvPrecision random_block_precision(Rng& rng, InterFrameTools const& t) {
    if (!t.per_block_precision || coin(rng)) {
        return t.frame_precision;
    }
    while (true) {
        auto const p = static_cast<MvPrecision>(below(rng, nyav2::mv_precision_count));
        if (nyav2::block_precision_allowed(t.frame_precision, p)) {
            return p;
        }
    }
}

Cell random_cell(Rng& rng, Frame const& f, int const row, int const col) {
    InterFrameTools const& t = f.inter;
    IntraFrameTools const& it = f.intra;
    Cell cell;
    MB_MODE_INFO& m = cell.m;
    m = intra_mbmi();
    m.mi_row_start = row;
    m.mi_col_start = col;
    m.sb_type[0] = BLOCK_4X4;
    m.sb_type[1] = BLOCK_4X4;
    m.chroma_ref_info.bsize_base = BLOCK_4X4;
    m.chroma_ref_info.bsize = BLOCK_4X4;
    m.chroma_ref_info.mi_row_chroma_base = row;
    m.chroma_ref_info.mi_col_chroma_base = col;
    m.max_mv_precision = static_cast<MvSubpelPrecision>(nyav2::to_int(t.frame_precision));
    m.most_probable_pb_mv_precision = m.max_mv_precision;
    m.pb_mv_precision = m.max_mv_precision;
    m.segment_id = static_cast<uint8_t>(below(rng, it.last_active_segid + 1) & 15);
    cell.seg_id_predicted = coin(rng);
    m.seg_id_predicted = cell.seg_id_predicted ? 1 : 0;
    InterNeighbour& n = cell.inter;
    n.precision = t.frame_precision;

    int const pick_kind = below(rng, 100);
    Kind kind = Kind::Compound;
    if (pick_kind < 30) {
        kind = Kind::Intra;
    } else if (pick_kind < 40) {
        kind = Kind::Intrabc;
    } else if (pick_kind < 50 && t.tip_enabled) {
        kind = Kind::Tip;
    } else if (pick_kind < 75) {
        kind = Kind::Single;
    }
    if (kind == Kind::Intrabc && !it.allow_intrabc) {
        kind = Kind::Intra;
    }
    if (f.intra_frame) {
        kind = it.allow_intrabc && coin(rng, 40) ? Kind::Intrabc : Kind::Intra;
    }
    if (kind == Kind::Compound && f.compound_pairs.empty()) {
        kind = Kind::Single;
    }

    switch (kind) {
    case Kind::Intra: {
        bool const fsc = coin(rng);
        int const mrl = below(rng, 4);
        bool const sec = mrl > 0 && coin(rng);
        bool const dip = coin(rng, 30);
        m.fsc_mode[PLANE_TYPE_Y] = fsc ? 1 : 0;
        m.mrl_index = static_cast<uint8_t>(mrl);
        m.multi_line_mrl = sec;
        m.use_intra_dip = dip ? 1 : 0;
        cell.intra.fsc_mode = fsc;
        cell.intra.uses_mrl = mrl > 0 ? (sec ? 2 : 1) : 0;
        cell.intra.use_dip = dip;
        cell.joint_mode = below(rng, LUMA_MODE_COUNT);
        m.joint_y_mode_delta_angle = static_cast<uint8_t>(cell.joint_mode);
        av2_set_y_mode_and_delta_angle(cell.joint_mode, &m);
        if (it.allow_screen_content_tools && coin(rng, 60)) {
            int const levels = 1 << nyav2::bit_count(it.bit_depth);
            int const size = nyav2::palette_min_size + below(rng, nyav2::palette_max_size - 1);
            cell.palette = random_palette(rng, size, levels, {});
            m.palette_mode_info.palette_size[0] = static_cast<uint8_t>(size);
            for (size_t i = 0; i < cell.palette.colors.size(); ++i) {
                m.palette_mode_info.palette_colors[i] = cell.palette.colors[i];
            }
        }
        break;
    }
    case Kind::Intrabc: {
        // AVM keeps the block vector precision in pb_mv_precision and leaves intra block copy
        // neighbours out of the precision contexts; MvPrecisions holds FrameMvPrecision
        // (5.20.4.1), which no context counts either.
        MvPrecision const bv_precision =
            t.force_integer_mv || coin(rng) ? MvPrecision::OnePel : MvPrecision::QuarterPel;
        m.use_intrabc[PLANE_TYPE_Y] = 1;
        m.interp_fltr = BILINEAR;
        m.pb_mv_precision = static_cast<MvSubpelPrecision>(nyav2::to_int(bv_precision));
        m.skip_txfm[0] = coin(rng) ? 1 : 0;
        cell.morph_pred = f.intra_frame && coin(rng);
        m.morph_pred = cell.morph_pred ? 1 : 0;
        cell.intra.intrabc = true;
        n.is_inter = true;
        n.skip = m.skip_txfm[0] != 0;
        n.interp_filter = InterpFilter::Bilinear;
        n.precision = t.frame_precision;
        break;
    }
    case Kind::Tip: {
        m.mode = coin(rng) ? NEARMV : NEWMV;
        auto const mode = static_cast<PM>(m.mode);
        n.is_inter = true;
        n.ref_frames = {nyav2::tip_frame, nyav2::no_ref_frame};
        n.skip = coin(rng);
        n.use_amvd = nyav2::amvd_allowed(true, mode) && coin(rng, 30);
        n.interp_filter = InterpFilter::EightTapSharp;
        if (nyav2::mv_precision_coded(
                t.per_block_precision,
                mode,
                n.use_amvd && t.enable_adaptive_mvd
            )) {
            n.precision = random_block_precision(rng, t);
        }
        n.use_most_probable_precision = n.precision == t.frame_precision;
        m.ref_frame[0] = TIP_FRAME;
        m.ref_frame[1] = NONE_FRAME;
        m.skip_txfm[0] = n.skip ? 1 : 0;
        m.use_amvd = n.use_amvd ? 1 : 0;
        m.interp_fltr = MULTITAP_SHARP;
        m.pb_mv_precision = static_cast<MvSubpelPrecision>(nyav2::to_int(n.precision));
        break;
    }
    case Kind::Single:
    case Kind::Compound: {
        bool const compound = kind == Kind::Compound;
        std::array<int, 2> refs{below(rng, t.num_total_refs), nyav2::no_ref_frame};
        if (compound) {
            refs = pick(rng, std::span<std::array<int, 2> const>(f.compound_pairs));
        }
        std::array<PREDICTION_MODE, 5> const singles{NEARMV, GLOBALMV, NEWMV, WARPMV, WARP_NEWMV};
        std::array<PREDICTION_MODE, 6> const
            compounds{NEAR_NEARMV, NEAR_NEWMV, NEW_NEARMV, GLOBAL_GLOBALMV, NEW_NEWMV, JOINT_NEWMV};
        // A state a decoder can reach: skip mode blocks are NEAR_NEARMV, use_amvd and a coded
        // precision go with the modes that read them, motion modes with the modes that allow them.
        n.skip_mode = compound && t.skip_mode_present && coin(rng, 30);
        if (n.skip_mode) {
            m.mode = NEAR_NEARMV;
        } else {
            m.mode = compound ? pick(rng, std::span<PREDICTION_MODE const>(compounds))
                              : pick(rng, std::span<PREDICTION_MODE const>(singles));
        }
        auto const mode = static_cast<PM>(m.mode);
        n.is_inter = true;
        n.ref_frames = refs;
        n.skip = coin(rng);
        n.use_amvd = !n.skip_mode && nyav2::amvd_allowed(true, mode) && coin(rng, 30);
        n.comp_group_idx = compound && !n.skip_mode && coin(rng) ? 1 : 0;
        n.interp_filter =
            n.skip_mode ? InterpFilter::EightTapSharp : static_cast<InterpFilter>(below(rng, 3));
        if (m.mode == WARPMV) {
            n.motion_mode = MotionMode::DeltaWarp;
        } else if (m.mode == WARP_NEWMV) {
            std::array<MotionMode, 3> const warps{
                MotionMode::LocalWarp,
                MotionMode::DeltaWarp,
                MotionMode::ExtendWarp
            };
            n.motion_mode = pick(rng, std::span<MotionMode const>(warps));
        } else if (compound) {
            n.motion_mode =
                m.mode == NEW_NEWMV && coin(rng, 30) ? MotionMode::LocalWarp : MotionMode::Simple;
        } else {
            std::array<MotionMode, 3> const motions{
                MotionMode::Simple,
                MotionMode::InterIntra,
                MotionMode::LocalWarp
            };
            n.motion_mode = pick(rng, std::span<MotionMode const>(motions));
        }
        n.precision = t.frame_precision;
        if (nyav2::mv_precision_coded(
                t.per_block_precision,
                mode,
                n.use_amvd && t.enable_adaptive_mvd
            )) {
            n.precision = random_block_precision(rng, t);
        }
        n.use_most_probable_precision = n.precision == t.frame_precision;
        m.ref_frame[0] = avm_ref(refs[0]);
        m.ref_frame[1] = avm_ref(refs[1]);
        if (n.motion_mode == MotionMode::InterIntra) {
            n.ref_frames[1] = nyav2::intra_frame;
            m.ref_frame[1] = INTRA_FRAME;
        }
        m.skip_mode = n.skip_mode ? 1 : 0;
        m.skip_txfm[0] = n.skip ? 1 : 0;
        m.use_amvd = n.use_amvd ? 1 : 0;
        m.comp_group_idx = static_cast<uint8_t>(n.comp_group_idx & 1);
        m.interp_fltr = static_cast<int>(n.interp_filter);
        m.motion_mode = static_cast<MOTION_MODE>(n.motion_mode);
        m.pb_mv_precision = static_cast<MvSubpelPrecision>(nyav2::to_int(n.precision));
        break;
    }
    }
    return cell;
}

// The block and the scene around it.
struct Case {
    InterBlockSyntax block;
    // Bottom-left (P0), above-right (P1), left (P2) and above (P3) of 5.20.4.1 add_neighbor;
    // P0 and P2 are one unit for a block one unit high, P1 and P3 for one a unit wide.
    std::array<std::optional<Cell>, 4> cells;
    std::array<int, 3> segment_ids{}; // SegmentIds above-left, above and left
    std::vector<uint8_t> prev_segment_ids; // PrevSegmentIds under the block, row by row
    std::optional<MB_MODE_INFO> chroma_above;
    std::optional<MB_MODE_INFO> chroma_left;
    std::optional<int> cdef_left;
    std::optional<int> cdef_above;
    int base_qindex = 0;
    int sentinel = 0;
};

std::array<std::array<int, 2>, 4> cell_positions(IntraBlockSyntax const& b) {
    int const w = nyav2::block_width_mi(b.size);
    int const h = nyav2::block_height_mi(b.size);
    return {{
        {b.mi_row + h - 1, b.mi_col - 1},
        {b.mi_row - 1, b.mi_col + w - 1},
        {b.mi_row, b.mi_col - 1},
        {b.mi_row - 1, b.mi_col},
    }};
}

// NPos (in_sb_row) or NPosBuf: the cells add_neighbor takes, at most two.
std::vector<size_t> neighbour_cells(Case const& k, bool const line_buffer) {
    IntraBlockSyntax const& b = k.block.block;
    int const sb_mi = nyav2::block_width_mi(b.tools.sb_size);
    bool const above_ok = line_buffer || b.mi_row % sb_mi != 0;
    std::vector<size_t> list;
    for (size_t p : {size_t{0}, size_t{1}, size_t{2}, size_t{3}}) {
        bool const above = p == 1 || p == 3;
        if (k.cells[p] && (!above || above_ok) && list.size() < 2) {
            list.push_back(p);
        }
    }
    return list;
}

// ---------------------------------------------------------------------------------------
// AVM decoder state for one frame.

struct Prediction {
    int new_mv_context = 0;
    int warp_mv_count = 0;
    std::array<bool, 2> warp_sample_found{};
};

struct Avm {
    AV2Decoder* pbi = static_cast<AV2Decoder*>(std::calloc(1, sizeof(AV2Decoder)));
    DecoderCodingBlock* dcb =
        static_cast<DecoderCodingBlock*>(std::calloc(1, sizeof(DecoderCodingBlock)));
    RefCntBuffer* frame = static_cast<RefCntBuffer*>(std::calloc(1, sizeof(RefCntBuffer)));
    RefCntBuffer* tip_frame = static_cast<RefCntBuffer*>(std::calloc(1, sizeof(RefCntBuffer)));
    std::array<RefCntBuffer*, nyav2::max_inter_refs> refs{};
    std::vector<MB_MODE_INFO*> grid = std::vector<MB_MODE_INFO*>(frame_mi * frame_mi);
    std::vector<SUBMB_INFO> submi = std::vector<SUBMB_INFO>(frame_mi * frame_mi);
    std::vector<SUBMB_INFO*> submi_grid = std::vector<SUBMB_INFO*>(frame_mi * frame_mi);
    std::vector<uint8_t> seg_map = std::vector<uint8_t>(frame_mi * frame_mi);
    std::vector<uint8_t> prev_seg_map = std::vector<uint8_t>(frame_mi * frame_mi);
    // The temporal motion field AVM reads for the candidates of a TIP neighbour: all zero, so a
    // TIP block's vectors are its own (zero) ones.
    std::vector<TPL_MV_REF> tpl_mvs = std::vector<TPL_MV_REF>(frame_mi * frame_mi);
    std::array<std::unique_ptr<bool[]>, 3> ccso_control;
    std::vector<int> gdf_flags = std::vector<int>(frame_mi * frame_mi);
    std::unique_ptr<MB_MODE_INFO> background = std::make_unique<MB_MODE_INFO>();
    std::unique_ptr<MB_MODE_INFO> current = std::make_unique<MB_MODE_INFO>();
    std::unique_ptr<FRAME_CONTEXT> fc = std::make_unique<FRAME_CONTEXT>();
    std::array<MB_MODE_INFO, 2> cdef_cells{};
    std::array<MB_MODE_INFO, 4> cells{};
    SB_INFO sbi{};

    Avm(Avm const&) = delete;
    Avm& operator=(Avm const&) = delete;

    Avm() {
        for (auto& control : ccso_control) {
            control = std::make_unique<bool[]>(frame_mi * frame_mi);
        }
        for (auto& ref : refs) {
            ref = static_cast<RefCntBuffer*>(std::calloc(1, sizeof(RefCntBuffer)));
        }
        for (size_t i = 0; i < submi.size(); ++i) {
            submi_grid[i] = &submi[i];
        }
    }

    ~Avm() {
        for (RefCntBuffer* ref : refs) {
            std::free(ref);
        }
        std::free(tip_frame);
        std::free(frame);
        std::free(dcb);
        std::free(pbi);
    }

    [[nodiscard]] AV2_COMMON& cm() const {
        return pbi->common;
    }

    [[nodiscard]] MACROBLOCKD& xd() const {
        return dcb->xd;
    }

    void set_frame(Frame const& f, FrameContext const& ours) {
        IntraFrameTools const& t = f.intra;
        InterFrameTools const& in = f.inter;
        AV2_COMMON& c = cm();
        c.current_frame.frame_type = in.switch_frame ? S_FRAME : INTER_FRAME;
        if (f.intra_frame) {
            c.current_frame.frame_type = f.intra_only ? INTRA_ONLY_FRAME : KEY_FRAME;
        }
        c.current_frame.reference_mode =
            in.reference_select ? REFERENCE_MODE_SELECT : SINGLE_REFERENCE;
        c.current_frame.order_hint = static_cast<unsigned int>(in.order_hint);
        c.current_frame.display_order_hint = static_cast<unsigned int>(in.order_hint);
        c.current_frame.skip_mode_info.skip_mode_allowed = in.skip_mode_present ? 1 : 0;
        c.current_frame.skip_mode_info.skip_mode_flag = in.skip_mode_present ? 1 : 0;
        c.current_frame.skip_mode_info.ref_frame_idx_0 = f.skip_mode_frames[0];
        c.current_frame.skip_mode_info.ref_frame_idx_1 = f.skip_mode_frames[1];
        c.width = frame_size;
        c.height = frame_size;

        SequenceHeader& seq = c.seq_params;
        seq.monochrome = t.monochrome ? 1 : 0;
        seq.subsampling_x = t.ss_x;
        seq.subsampling_y = t.ss_y;
        seq.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(t.bit_depth));
        seq.enable_mrls = t.enable_mrls ? 1 : 0;
        seq.enable_idtx_intra = t.enable_idtx_intra ? 1 : 0;
        seq.enable_cfl_intra = t.enable_cfl_intra;
        seq.enable_mhccp = t.enable_mhccp ? 1 : 0;
        seq.enable_intra_dip = t.enable_intra_dip ? 1 : 0;
        seq.enable_ccso = t.enable_ccso ? 1 : 0;
        seq.ccso_unit_matches_sb_size = t.ccso_unit_log2 != 8 ? 1 : 0;
        seq.enable_refmvbank = 0;
        seq.order_hint_info.order_hint_bits_minus_1 = 6;
        seq.order_hint_info.enable_ref_frame_mvs = 0;
        seq.enable_refinemv = in.enable_refinemv ? 1 : 0;
        seq.enable_adaptive_mvd = in.enable_adaptive_mvd ? 1 : 0;
        seq.enable_mvd_sign_derive = in.enable_mvd_sign_derive ? 1 : 0;
        seq.enable_six_param_warp_delta = in.enable_six_param_warp_delta ? 1 : 0;
        seq.enable_masked_compound = in.enable_masked_compound ? 1 : 0;
        seq.enable_flex_mvres = in.per_block_precision ? 1 : 0;
        seq.enable_opfl_refine = AVM_OPFL_REFINE_AUTO;
        seq.enable_tip_refinemv = 1;
        seq.enable_tip = in.tip_enabled ? 1 : 0;
        seq.num_same_ref_compound = in.num_same_ref_compound;
        seq.sb_size = static_cast<BLOCK_SIZE>(t.sb_size);

        FeatureFlags& ft = c.features;
        ft.allow_screen_content_tools = t.allow_screen_content_tools ? 1 : 0;
        ft.allow_intrabc = t.allow_intrabc ? 1 : 0;
        ft.allow_local_intrabc = t.allow_intrabc;
        ft.coded_lossless = 0;
        ft.allow_ref_frame_mvs = 0;
        ft.tip_frame_mode = in.tip_enabled ? TIP_FRAME_AS_REF : TIP_FRAME_DISABLED;
        // The frames TIP projects between; AVM derives them in av2_setup_motion_field, which
        // needs the temporal motion field the oracle leaves out (allow_ref_frame_mvs 0).
        c.tip_ref.ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(f.tip_refs[0]);
        c.tip_ref.ref_frame[1] = static_cast<MV_REFERENCE_FRAME>(f.tip_refs[1]);
        c.tpl_mvs = tpl_mvs.data();
        tip_frame->order_hint = static_cast<unsigned int>(in.order_hint);
        tip_frame->display_order_hint = static_cast<unsigned int>(in.order_hint);
        tip_frame->buf.y_crop_width = frame_size;
        tip_frame->buf.y_crop_height = frame_size;
        c.tip_ref.tip_frame = tip_frame;
        av2_setup_scale_factors_for_frame(
            &c.tip_ref.scale_factor,
            frame_size,
            frame_size,
            frame_size,
            frame_size
        );
        for (size_t i = 0; i < 2; ++i) {
            int const ref = std::max(f.tip_refs[i], 0);
            int const hint = in.ref_order_hints[static_cast<size_t>(ref)];
            c.tip_ref.ref_offset[i] = nyav2::relative_dist(in.order_hint, hint);
            c.tip_ref.ref_order_hint[i] = hint;
            c.tip_ref.ref_frame_buffer[i] = refs[static_cast<size_t>(ref)];
            c.tip_ref.ref_scale_factor[i] = &c.ref_scale_factors[ref];
        }
        ft.opfl_refine_type = static_cast<OPTFLOW_REFINE_TYPE>(in.opfl_refine);
        int enabled = 0;
        for (size_t m = 0; m < in.enabled_motion_modes.size(); ++m) {
            enabled |= in.enabled_motion_modes[m] ? 1 << m : 0;
        }
        ft.enabled_motion_modes = enabled;
        ft.allow_warpmv_mode = in.allow_warpmv_mode;
        ft.max_drl_bits = in.max_drl_bits;
        ft.max_bvp_drl_bits = f.max_bvp_drl_bits;
        ft.fr_mv_precision = static_cast<MvSubpelPrecision>(nyav2::to_int(in.frame_precision));
        ft.most_probable_fr_mv_precision = ft.fr_mv_precision;
        ft.use_pb_mv_precision = in.per_block_precision;
        ft.cur_frame_force_integer_mv = in.force_integer_mv ? 1 : 0;
        ft.interp_filter = in.interpolation_filter
                               ? static_cast<::InterpFilter>(*in.interpolation_filter)
                               : SWITCHABLE;
        ft.enable_bawp = in.allow_bawp;
        ft.enable_intra_bawp = f.enable_bawp ? 1 : 0;
        ft.enable_cwp = in.enable_cwp;

        c.tiles.cols = 1;
        c.tiles.rows = 1;
        c.sb_size = static_cast<BLOCK_SIZE>(t.sb_size);
        c.mib_size = nyav2::block_width_mi(t.sb_size);
        c.mib_size_log2 = nyav2::block_width_mi_log2(t.sb_size);

        // References: one buffer per rank, order hints, sizes and the past and future lists.
        RefScoreData scores[REF_FRAMES] = {};
        c.ref_frames_info.num_total_refs = in.num_total_refs;
        c.ref_frames_info.num_total_refs_res_indep = in.num_total_refs;
        c.ref_frames_info.num_same_ref_compound = in.num_same_ref_compound;
        c.ref_frames_info.num_valid_refs_without_restricted_ref = in.num_total_refs;
        c.ref_frames_info.num_valid_refs_with_restricted_ref = in.num_total_refs;
        c.ref_frames_info.num_restricted_ref = 0;
        for (int i = 0; i < REF_FRAMES; ++i) {
            c.ref_frame_map[i] = nullptr;
        }
        for (int i = 0; i < nyav2::max_inter_refs; ++i) {
            auto const r = static_cast<size_t>(i);
            RefCntBuffer& buf = *refs[r];
            int const hint = in.ref_order_hints[r];
            buf.order_hint = static_cast<unsigned int>(hint);
            buf.display_order_hint = static_cast<unsigned int>(hint);
            buf.is_restricted = 0;
            int const side = in.ref_scaled[r] ? frame_size * 2 : frame_size;
            buf.buf.y_crop_width = side;
            buf.buf.y_crop_height = side;
            buf.width = side;
            buf.height = side;
            c.ref_frame_map[i] = &buf;
            c.remapped_ref_idx[i] = i;
            av2_setup_scale_factors_for_frame(
                &c.ref_scale_factors[i],
                side,
                side,
                c.width,
                c.height
            );
            c.ref_frames_info.ref_frame_distance[i] = nyav2::frame_distance(in, i);
            scores[i].distance = nyav2::relative_dist(in.order_hint, hint);
            c.global_motion[i] = default_warp_params;
            c.global_motion[i].wmtype = in.global_motion[r] ? ROTZOOM : IDENTITY;
        }
        av2_get_past_future_cur_ref_lists(&c, scores);
        frame->order_hint = static_cast<unsigned int>(in.order_hint);
        frame->display_order_hint = static_cast<unsigned int>(in.order_hint);
        c.cur_frame = frame;
        av2_setup_frame_sign_bias(&c);
        av2_setup_ref_frame_sides(&c);

        std::memset(&c.seg, 0, sizeof(c.seg));
        c.seg.enabled = t.segmentation_enabled ? 1 : 0;
        c.seg.update_map = in.segmentation_update_map ? 1 : 0;
        c.seg.temporal_update = in.segmentation_temporal_update ? 1 : 0;
        c.seg.segid_preskip = t.segid_preskip ? 1 : 0;
        c.seg.enable_ext_seg = t.enable_ext_seg ? 1 : 0;
        c.seg.last_active_segid = t.last_active_segid;
        for (size_t i = 0; i < t.seg_skip.size(); ++i) {
            c.seg.feature_mask[i] = (t.seg_skip[i] ? 1U << SEG_LVL_SKIP : 0U)
                                    | (t.seg_globalmv[i] ? 1U << SEG_LVL_GLOBALMV : 0U);
        }
        bool any_lossless = false;
        for (size_t i = 0; i < t.lossless.size(); ++i) {
            xd().lossless[i] = t.lossless[i] ? 1 : 0;
            size_t const segments = t.enable_ext_seg ? MAX_SEGMENTS : MAX_SEGMENTS_8;
            any_lossless = any_lossless || (t.lossless[i] && i < segments);
        }
        ft.has_lossless_segment = any_lossless;
        c.last_frame_seg_map = prev_seg_map.data();

        c.gdf_info.gdf_mode = t.gdf_per_block ? 2 : 1;
        c.gdf_info.gdf_block_size = t.gdf_block_size;
        int const gdf_blocks = (frame_size + t.gdf_block_size - 1) / t.gdf_block_size;
        c.gdf_info.gdf_block_num_w = gdf_blocks;
        c.gdf_info.gdf_block_num_h = gdf_blocks;
        c.gdf_info.gdf_block_num = gdf_blocks * gdf_blocks;
        c.gdf_info.gdf_block_flags = gdf_flags.data();

        c.cdef_info.cdef_frame_enable = t.cdef_frame_enable ? 1 : 0;
        c.cdef_info.nb_cdef_strengths = t.cdef_strengths;
        c.cdef_info.cdef_on_skip_txfm_frame_enable = t.cdef_on_skip ? 1 : 0;
        for (int p = 0; p < 3; ++p) {
            bool const plane = p == 0 || !t.monochrome;
            c.ccso_info.ccso_enable[p] =
                t.enable_ccso && t.ccso_planes[static_cast<size_t>(p)] && plane ? 1 : 0;
            c.ccso_info.sb_reuse_ccso[p] = 0;
            frame->ccso_info.sb_filter_control[p] = ccso_control[static_cast<size_t>(p)].get();
        }
        frame->seg_map = seg_map.data();
        frame->order_hint = static_cast<unsigned int>(in.order_hint);
        frame->display_order_hint = static_cast<unsigned int>(in.order_hint);
        c.cur_frame = frame;

        c.delta_q_info.delta_q_present_flag = t.delta_q_present ? 1 : 0;
        c.delta_q_info.delta_q_res = 1;

        c.mi_params.mi_rows = frame_mi;
        c.mi_params.mi_cols = frame_mi;
        c.mi_params.mi_stride = frame_mi;
        c.mi_params.mi_grid_base = grid.data();
        c.mi_params.submi_grid_base = submi_grid.data();

        MACROBLOCKD& x = xd();
        x.tile.mi_row_start = 0;
        x.tile.mi_col_start = 0;
        x.tile.mi_row_end = frame_mi;
        x.tile.mi_col_end = frame_mi;
        x.tile.tile_active_mode = 1;
        x.mi_stride = frame_mi;
        x.error_info = &c.error;
        x.global_motion = c.global_motion;
        x.cur_frame_force_integer_mv = in.force_integer_mv ? 1 : 0;
        x.sbi = &sbi;
        sbi.sb_mv_precision = ft.fr_mv_precision;
        sbi.sb_active_mode = BRU_ACTIVE_SB;
        for (int p = 1; p < 3; ++p) {
            x.plane[p].subsampling_x = t.ss_x;
            x.plane[p].subsampling_y = t.ss_y;
        }
        std::memcpy(fc.get(), &ours, sizeof(FrameContext));
        x.tile_ctx = fc.get();
    }

    // Points AVM at one block and its neighbours.
    void set_block(Case const& k) {
        InterBlockSyntax const& ib = k.block;
        IntraBlockSyntax const& b = ib.block;
        AV2_COMMON& c = cm();
        MACROBLOCKD& x = xd();
        *background = intra_mbmi();
        std::ranges::fill(grid, background.get());
        std::ranges::fill(submi, SUBMB_INFO{});

        // The block.
        *current = intra_mbmi();
        MB_MODE_INFO& m = *current;
        int const w = nyav2::block_width_mi(b.size);
        int const h = nyav2::block_height_mi(b.size);
        m.mi_row_start = b.mi_row;
        m.mi_col_start = b.mi_col;
        m.segment_id = static_cast<uint8_t>(b.segment_id & 15);
        int const plane_type = b.tree == TreeType::Chroma ? 1 : 0;
        m.sb_type[plane_type] = static_cast<BLOCK_SIZE>(b.size);
        m.tree_type = static_cast<TREE_TYPE>(b.tree);
        m.region_type = b.intra_region ? INTRA_REGION : MIXED_INTER_INTRA_REGION;
        CHROMA_REF_INFO& cr = m.chroma_ref_info;
        cr.is_chroma_ref = b.is_chroma_ref ? 1 : 0;
        cr.bsize = static_cast<BLOCK_SIZE>(b.size);
        cr.bsize_base = static_cast<BLOCK_SIZE>(b.chroma_size);
        cr.offset_started = b.tree == TreeType::Shared && b.size != b.chroma_size ? 1 : 0;
        cr.mi_row_chroma_base = b.mi_row & ~(nyav2::block_height_mi(b.chroma_size) - 1);
        cr.mi_col_chroma_base = b.mi_col & ~(nyav2::block_width_mi(b.chroma_size) - 1);
        if (b.tree == TreeType::Chroma) {
            m.mode = static_cast<PREDICTION_MODE>(b.luma.mode);
            m.angle_delta[PLANE_TYPE_Y] = static_cast<int8_t>(b.luma.angle_delta);
        }
        m.ref_frame[0] = avm_ref(ib.inter.ref_frames[0]);
        m.ref_frame[1] = avm_ref(ib.inter.ref_frames[1]);
        m.skip_mode = ib.skip_mode ? 1 : 0;
        m.mode = ib.is_inter ? static_cast<PREDICTION_MODE>(ib.inter.mode) : m.mode;
        for (int r = 0; r < h; ++r) {
            for (int col = 0; col < w; ++col) {
                grid[at(b.mi_row + r, b.mi_col + col)] = current.get();
            }
        }

        // The neighbours.
        auto const positions = cell_positions(b);
        for (size_t p = 0; p < 4; ++p) {
            if (k.cells[p]) {
                cells[p] = k.cells[p]->m;
                grid[at(positions[p][0], positions[p][1])] = &cells[p];
            }
        }
        if (k.cdef_left) {
            int const row = b.mi_row & ~(cdef_mi - 1);
            int const col = (b.mi_col - cdef_mi) & ~(cdef_mi - 1);
            cdef_cells[0] = intra_mbmi();
            cdef_cells[0].cdef_strength = *k.cdef_left < 0 ? -1 : (*k.cdef_left & 7);
            cdef_cells[0].mi_row_start = row;
            cdef_cells[0].mi_col_start = col;
            grid[at(row, col)] = &cdef_cells[0];
        }
        if (k.cdef_above) {
            int const row = (b.mi_row - cdef_mi) & ~(cdef_mi - 1);
            int const col = b.mi_col & ~(cdef_mi - 1);
            cdef_cells[1] = intra_mbmi();
            cdef_cells[1].cdef_strength = *k.cdef_above < 0 ? -1 : (*k.cdef_above & 7);
            cdef_cells[1].mi_row_start = row;
            cdef_cells[1].mi_col_start = col;
            grid[at(row, col)] = &cdef_cells[1];
        }

        // Segment maps.
        if (b.mi_row > 0 && b.mi_col > 0) {
            seg_map[at(b.mi_row - 1, b.mi_col - 1)] = static_cast<uint8_t>(k.segment_ids[0]);
        }
        if (b.mi_row > 0) {
            seg_map[at(b.mi_row - 1, b.mi_col)] = static_cast<uint8_t>(k.segment_ids[1]);
        }
        if (b.mi_col > 0) {
            seg_map[at(b.mi_row, b.mi_col - 1)] = static_cast<uint8_t>(k.segment_ids[2]);
        }
        for (int r = 0; r < h; ++r) {
            for (int col = 0; col < w; ++col) {
                prev_seg_map[at(b.mi_row + r, b.mi_col + col)] =
                    k.prev_segment_ids[static_cast<size_t>((r * w) + col)];
            }
        }

        x.mi = &grid[at(b.mi_row, b.mi_col)];
        x.submi = &submi_grid[at(b.mi_row, b.mi_col)];
        x.tree_type = static_cast<TREE_TYPE>(b.tree);
        set_mi_row_col(&c, &x, &x.tile, b.mi_row, h, b.mi_col, w, frame_mi, frame_mi, &cr);
        x.is_chroma_ref = b.is_chroma_ref;
        x.is_cfl_allowed_in_sdp = CFL_ALLOWED_FOR_CHROMA;
        auto const pointer = [](std::optional<MB_MODE_INFO> const& slot) {
            return slot ? const_cast<MB_MODE_INFO*>(&*slot) : nullptr;
        };
        x.chroma_above_mbmi = pointer(k.chroma_above);
        x.chroma_left_mbmi = pointer(k.chroma_left);
        x.chroma_up_available = k.chroma_above.has_value();
        x.chroma_left_available = k.chroma_left.has_value();
        x.current_base_qindex = k.base_qindex;
        std::memset(x.cdef_transmitted, 0, sizeof(x.cdef_transmitted));
        x.cdef_transmitted[av2_get_cdef_transmitted_index(b.mi_row, b.mi_col)] =
            !b.filters.cdef_index.has_value();
        std::ranges::fill(gdf_flags, 2);
        std::memset(&x.warp_param_bank, 0, sizeof(x.warp_param_bank));
        std::memset(&x.ref_mv_bank, 0, sizeof(x.ref_mv_bank));
        av2_reset_is_mi_coded_map(&x, c.mib_size);
        sbi.mi_row = b.mi_row & ~(c.mib_size - 1);
        sbi.mi_col = b.mi_col & ~(c.mib_size - 1);
    }

    // The find_mode_ctx results (7.11.2) for the block's references, from AVM's functions.
    Prediction predict(Case const& k) {
        set_block(k);
        AV2_COMMON const& c = cm();
        MACROBLOCKD& x = xd();
        MB_MODE_INFO const& m = *current;
        Prediction p;
        std::array<int16_t, MODE_CTX_REF_FRAMES> ctx{};
        MV_REFERENCE_FRAME const type = av2_ref_frame_type(m.ref_frame);
        av2_find_mode_ctx(&c, &x, ctx.data(), type);
        p.new_mv_context = av2_mode_context_analyzer(ctx.data(), m.ref_frame);
        bool const compound = m.ref_frame[1] >= 0 && m.ref_frame[1] < INTER_REFS_PER_FRAME;
        if (!compound && m.ref_frame[0] != TIP_FRAME) {
            p.warp_mv_count = inter_warpmv_mode_ctx(&c, &x, &m);
        }
        if (m.ref_frame[0] != TIP_FRAME) {
            p.warp_sample_found[0] = av2_is_warp_causal_allowed(&c, &x, m.ref_frame[0]) != 0;
        }
        if (compound) {
            p.warp_sample_found[1] = av2_is_warp_causal_allowed(&c, &x, m.ref_frame[1]) != 0;
        }
        return p;
    }
};

// How often the random blocks reached each path, so a generator change cannot quietly drop one.
struct Coverage {
    // Each coded flag with both values, each multi-valued element with every value.
    std::map<std::string, std::set<int>> values;
    std::map<std::string, int> expected;

    // An element the random blocks must reach with `count` values.
    void expect(std::string const& what, int const count) {
        expected[what] = count;
    }

    void see(std::string const& what, int const value, int const count = 2) {
        values[what].insert(value);
        expected[what] = count;
    }

    void flag(std::string const& what, bool const value) {
        see(what, value ? 1 : 0, 2);
    }

    void print() const {
        for (auto const& [what, seen] : values) {
            std::print(stderr, "{}:", what);
            for (int const v : seen) {
                std::print(stderr, " {}", v);
            }
            std::println(stderr, "");
        }
    }

    void check() const {
        for (auto const& [what, count] : expected) {
            auto const it = values.find(what);
            int const seen = it == values.end() ? 0 : static_cast<int>(it->second.size());
            if (seen < count) {
                std::print(stderr, "{}: {} of {} values reached:", what, seen, count);
                if (it != values.end()) {
                    for (int const v : it->second) {
                        std::print(stderr, " {}", v);
                    }
                }
                std::println(stderr, "");
            }
            CHECK(seen >= count);
        }
    }
};

// ---------------------------------------------------------------------------------------
// The random block generator, in syntax order.

BlockSize random_size(
    Rng& rng,
    IntraFrameTools const& t,
    TreeType const tree,
    bool const intra_region,
    bool const intra_frame
) {
    while (true) {
        BlockSize const size = block(below(rng, BLOCK_SIZES_ALL));
        int const w = nyav2::block_width(size);
        int const h = nyav2::block_height(size);
        if (w > nyav2::block_width(t.sb_size) || h > nyav2::block_height(t.sb_size)) {
            continue;
        }
        if (intra_region && (w > 64 || h > 64)) {
            continue;
        }
        // No 4x4 block in a mixed region of an inter frame (is_partition_allowed).
        if (!intra_frame && !intra_region && size == BlockSize::Block4x4) {
            continue;
        }
        if (tree == TreeType::Chroma
            && !nyav2::is_valid(nyav2::subsampled_size(size, t.ss_x, t.ss_y))) {
            continue;
        }
        return size;
    }
}

int random_delta_qindex(Rng& rng) {
    int const pick_range = below(rng, 10);
    int magnitude = 0;
    if (pick_range < 3) {
        magnitude = below(rng, 7);
    } else if (pick_range < 8) {
        magnitude = below(rng, 40);
    } else {
        magnitude = below(rng, nyav2::max_delta_qindex + 1);
    }
    return coin(rng) ? -magnitude : magnitude;
}

Mv random_shell_difference(Rng& rng, MvPrecision const p) {
    // Moderate magnitudes, below 2^12 eighth samples: AVM clamps a vector to 2^16.
    int const classes = std::min(nyav2::shell_class_count(p), 12 - nyav2::precision_shift(p));
    int const cls = below(rng, classes);
    int const base = cls == 0 ? 0 : 1 << cls;
    int const count = cls < 2 ? 2 : 1 << cls;
    int const index = base + (coin(rng, 20) ? count - 1 : below(rng, count));
    int const col = coin(rng, 20) ? (coin(rng) ? 0 : index) : below(rng, index + 1);
    int const shift = nyav2::precision_shift(p);
    Mv diff{(index - col) << shift, col << shift};
    diff.row = coin(rng) ? -diff.row : diff.row;
    diff.col = coin(rng) ? -diff.col : diff.col;
    return diff;
}

Mv random_adaptive_difference(Rng& rng) {
    auto const component = [&] {
        int32_t const m =
            nyav2::amvd_index_to_mvd[static_cast<size_t>(below(rng, nyav2::max_amvd_index))];
        return coin(rng) ? -m : m;
    };
    int const joint = below(rng, 4);
    return {(joint & 2) != 0 ? component() : 0, (joint & 1) != 0 ? component() : 0};
}

// The luma, palette, DIP and chroma decisions of an intra block (intra oracle's generator).
void random_intra_modes(Rng& rng, IntraBlockSyntax& b) {
    IntraFrameTools const& t = b.tools;
    bool const lossless = t.lossless[static_cast<size_t>(b.segment_id)];
    nyav2::LumaModeSyntax& luma = b.luma;
    luma.dpcm = lossless ? static_cast<Dpcm>(below(rng, 3)) : Dpcm::Off;
    if (luma.dpcm != Dpcm::Off) {
        luma.mode = luma.dpcm == Dpcm::Horizontal ? PM::H : PM::V;
    } else {
        luma.mode = static_cast<PM>(below(rng, INTRA_MODES));
        if (nyav2::is_directional_mode(luma.mode)) {
            luma.angle_delta = below(rng, 7) - 3;
        }
    }
    luma.fsc_mode = nyav2::fsc_allowed(t, b.size) && coin(rng);
    if (luma.dpcm == Dpcm::Off && t.enable_mrls && nyav2::is_directional_mode(luma.mode)) {
        luma.mrl_index = below(rng, 4);
        luma.mrl_sec_index = luma.mrl_index > 0 && coin(rng);
    }
    int const levels = 1 << nyav2::bit_count(t.bit_depth);
    if (nyav2::palette_allowed(b) && coin(rng)) {
        nyav2::PaletteCache const cache = nyav2::palette_cache(b);
        std::vector<int> pool;
        if (coin(rng, 70)) {
            pool.assign(cache.colors.begin(), cache.colors.begin() + cache.size);
        }
        int const size = nyav2::palette_min_size + below(rng, nyav2::palette_max_size - 1);
        b.palette = random_palette(rng, size, levels, pool);
    }
    if (nyav2::dip_allowed(b) && coin(rng)) {
        luma.use_dip = true;
        luma.dip_transpose = coin(rng);
        luma.dip_mode = below(rng, nyav2::dip_mode_count);
    }
    nyav2::ChromaModeSyntax& chroma = b.chroma;
    if (nyav2::codes_chroma(b)) {
        chroma.dpcm = lossless ? static_cast<Dpcm>(below(rng, 3)) : Dpcm::Off;
        bool const cfl = nyav2::cfl_allowed(b);
        bool const mhccp = nyav2::mhccp_allowed(b);
        if (chroma.dpcm != Dpcm::Off) {
            chroma.mode =
                chroma.dpcm == Dpcm::Horizontal ? UvPredictionMode::H : UvPredictionMode::V;
        } else if ((cfl || mhccp) && coin(rng, 40)) {
            chroma.mode = UvPredictionMode::Cfl;
            if (mhccp && t.enable_cfl_intra) {
                chroma.cfl_type = static_cast<nyav2::CflType>(below(rng, 3));
            } else if (mhccp) {
                chroma.cfl_type = nyav2::CflType::MultiHypothesis;
            } else {
                chroma.cfl_type = static_cast<nyav2::CflType>(below(rng, 2));
            }
            chroma.mh_dir = below(rng, 3);
            do {
                chroma.alpha_u = below(rng, 17) - 8;
                chroma.alpha_v = below(rng, 17) - 8;
            } while (chroma.alpha_u == 0 && chroma.alpha_v == 0);
        } else {
            chroma.mode = static_cast<UvPredictionMode>(below(rng, UV_CFL_PRED));
        }
    }
}

// The segment id when read_segment_id runs with `skip_flag`, or nullopt where the block must
// take another one. Sets seg_id_predicted.
void choose_segment(Rng& rng, Case& k, bool const skip_flag) {
    InterBlockSyntax& ib = k.block;
    IntraBlockSyntax& b = ib.block;
    IntraFrameTools const& t = b.tools;
    InterFrameTools const& in = ib.tools;
    nyav2::SegmentPrediction const spatial = nyav2::predict_segment_id(b.segment_neighbours);
    ib.segment.seg_id_predicted = false;
    if (!t.segmentation_enabled) {
        b.segment_id = 0;
        return;
    }
    if (!in.segmentation_update_map) {
        b.segment_id = ib.segment.predicted;
        return;
    }
    if (skip_flag) {
        b.segment_id =
            nyav2::segment_id_coded(t, true) ? below(rng, t.last_active_segid + 1) : spatial.pred;
        return;
    }
    if (in.segmentation_temporal_update && coin(rng, 40)) {
        ib.segment.seg_id_predicted = true;
        b.segment_id = ib.segment.predicted;
        return;
    }
    b.segment_id = below(rng, t.last_active_segid + 1);
}

// skip_mode_frames (5.20.5.9): the references of a skip mode block.
std::array<int, 2> skip_mode_refs(Frame const& f, Case const& k) {
    for (size_t p : neighbour_cells(k, true)) {
        InterNeighbour const& n = k.cells[p]->inter;
        if (n.ref_frames[0] == nyav2::tip_frame) {
            return {std::ranges::min(f.tip_refs), std::ranges::max(f.tip_refs)};
        }
        if (!nyav2::is_inter_ref_frame(n.ref_frames[0])) {
            continue;
        }
        if (nyav2::is_inter_ref_frame(n.ref_frames[1])) {
            return n.ref_frames;
        }
        break;
    }
    return f.skip_mode_frames;
}

void random_wedge(Rng& rng, int& index) {
    index = below(rng, nyav2::wedge_count);
}

void random_inter_modes(Rng& rng, Frame const& f, Avm& avm, Case& k, Coverage& cov) {
    InterBlockSyntax& ib = k.block;
    IntraBlockSyntax const& b = ib.block;
    InterFrameTools const& t = ib.tools;
    InterModeSyntax& in = ib.inter;
    BlockSize const size = b.size;
    int const w = nyav2::block_width(size);
    int const h = nyav2::block_height(size);
    int const min_side = std::min(w, h);
    bool const seg_forced = segment_skip_or_globalmv(ib);

    // References.
    if (ib.skip_mode) {
        in.ref_frames = skip_mode_refs(f, k);
    } else if (seg_forced) {
        in.ref_frames = {t.skip_seg_frame, nyav2::no_ref_frame};
    } else {
        bool const tip_coded = t.tip_enabled && std::min(w, h) >= 8 && size == b.chroma_size;
        bool const compound =
            t.reference_select && nyav2::compound_reference_allowed(size) && coin(rng, 45);
        if (tip_coded && coin(rng, 25)) {
            in.ref_frames = {nyav2::tip_frame, nyav2::no_ref_frame};
        } else if (compound) {
            in.ref_frames = pick(rng, std::span<std::array<int, 2> const>(f.compound_pairs));
        } else {
            in.ref_frames = {below(rng, t.num_total_refs), nyav2::no_ref_frame};
        }
    }
    bool const compound = is_compound(in);
    bool const tip = in.ref_frames[0] == nyav2::tip_frame;
    bool const same_refs = compound && in.ref_frames[0] == in.ref_frames[1];
    k.block.inter.mode = compound ? PM::NearNearMv : PM::NewMv;
    Prediction const pred = avm.predict(k);
    in.new_mv_context = pred.new_mv_context;
    in.warp_mv_count = pred.warp_mv_count;
    in.warp_sample_found = pred.warp_sample_found;

    // The prediction mode.
    if (ib.skip_mode) {
        in.mode = PM::NearNearMv;
    } else if (seg_forced) {
        in.mode = PM::GlobalMv;
    } else if (tip) {
        in.mode = coin(rng) ? PM::NearMv : PM::NewMv;
    } else if (same_refs) {
        std::array<PM, 4> const
            modes{PM::NearNearMv, PM::NearNewMv, PM::GlobalGlobalMv, PM::NewNewMv};
        in.mode = pick(rng, std::span<PM const>(modes));
    } else if (compound) {
        std::array<PM, 6> const modes{
            PM::NearNearMv,
            PM::NearNewMv,
            PM::NewNearMv,
            PM::GlobalGlobalMv,
            PM::NewNewMv,
            PM::JointNewMv
        };
        in.mode = pick(rng, std::span<PM const>(modes));
    } else {
        bool const warp = t.allow_warpmv_mode && min_side >= 8 && coin(rng, 35);
        if (warp) {
            in.mode = t.force_integer_mv || coin(rng) ? PM::WarpMv : PM::WarpNewMv;
        } else {
            std::array<PM, 3> const modes{PM::NearMv, PM::GlobalMv, PM::NewMv};
            in.mode = pick(rng, std::span<PM const>(modes));
        }
    }
    in.use_optflow = optflow_coded(ib) && coin(rng);
    PM const early = mode_with_optflow(in.mode, early_optflow(ib));
    in.use_amvd = !ib.skip_mode && !seg_forced && in.mode != PM::WarpMv && in.mode != PM::WarpNewMv
                  && nyav2::amvd_allowed(t.enable_adaptive_mvd, early) && coin(rng, 40);

    // BAWP.
    bool const plain_single = !ib.skip_mode && !seg_forced && !compound && !tip
                              && in.mode != PM::WarpMv && in.mode != PM::WarpNewMv;
    bool const bawp_coded = plain_single && t.allow_bawp
                            && !nyav2::reference_scaled(t, in.ref_frames[0]) && min_side >= 8
                            && !t.switch_frame && in.mode != PM::GlobalMv;
    if (bawp_coded && coin(rng, 40)) {
        in.use_bawp = true;
        in.explicit_bawp = coin(rng);
        in.explicit_bawp_scale =
            in.explicit_bawp ? below(rng, nyav2::explicit_bawp_scale_count) : 0;
        in.use_bawp_chroma = nyav2::codes_chroma(b) && coin(rng);
    }

    // The motion mode.
    std::array<bool, nyav2::motion_mode_count> const allowed = nyav2::allowed_motion_modes(ib);
    auto const on = [&](MotionMode const mode) {
        auto const i = static_cast<size_t>(mode);
        return allowed[i] && t.enabled_motion_modes[i];
    };
    auto const random_interintra = [&] {
        in.inter_intra = true;
        in.interintra_mode = static_cast<nyav2::InterIntraMode>(below(rng, 4));
        in.wedge_interintra = nyav2::wedge_allowed(size) && coin(rng);
        if (in.wedge_interintra) {
            random_wedge(rng, in.interintra_wedge_index);
        }
    };
    if (in.mode == PM::WarpMv) {
        in.motion_mode = MotionMode::DeltaWarp;
    } else if (in.mode == PM::WarpNewMv) {
        std::vector<MotionMode> options{MotionMode::DeltaWarp};
        for (MotionMode const mode : {MotionMode::ExtendWarp, MotionMode::LocalWarp}) {
            if (on(mode)) {
                options.push_back(mode);
            }
        }
        in.motion_mode = pick(rng, std::span<MotionMode const>(options));
    } else {
        std::vector<MotionMode> options{MotionMode::Simple};
        for (MotionMode const mode : {MotionMode::InterIntra, MotionMode::LocalWarp}) {
            if (on(mode)) {
                options.push_back(mode);
            }
        }
        in.motion_mode = pick(rng, std::span<MotionMode const>(options));
        if (in.motion_mode == MotionMode::InterIntra) {
            random_interintra();
        }
    }

    // warp_idx, warpmv_with_mvd, jmvd_scale_mode and the DRL indices.
    if (in.mode == PM::WarpMv || in.motion_mode == MotionMode::DeltaWarp) {
        in.warp_idx = below(rng, nyav2::max_warp_ref_candidates);
    }
    in.warpmv_with_mvd = in.mode == PM::WarpMv && in.warp_idx < 2 && coin(rng);
    if (in.mode == PM::JointNewMv) {
        in.jmvd_scale_mode = below(
            rng,
            in.use_amvd ? nyav2::jmvd_amvd_scale_mode_count : nyav2::jmvd_scale_mode_count
        );
    }
    int const m = t.max_drl_bits;
    if (nyav2::has_newmv(early) || nyav2::has_nearmv(early)) {
        in.ref_mv_idx[0] = below(rng, m + 1);
        if (nyav2::has_second_drl(ib)) {
            bool const same_near = same_refs && in.mode == PM::NearNearMv;
            int const start = same_near ? in.ref_mv_idx[0] + 1 : 0;
            in.ref_mv_idx[1] = start > m ? m : start + below(rng, m - start + 1);
        }
    }

    // The precision and the differences.
    bool const adaptive = t.enable_adaptive_mvd && in.use_amvd;
    in.precision = t.frame_precision;
    if (nyav2::mv_precision_coded(t.per_block_precision, early, adaptive)) {
        in.precision = random_block_precision(rng, t);
    }
    for (int list = 0; list < 2; ++list) {
        if (nyav2::reads_difference(ib, list)) {
            in.diffs[static_cast<size_t>(list)] = adaptive
                                                      ? random_adaptive_difference(rng)
                                                      : random_shell_difference(rng, in.precision);
        }
    }
    nyav2::MvdSyntax syntax{
        .diffs = in.diffs,
        .precision = in.precision,
        .adaptive = adaptive,
        .context = nyav2::MvContext::Inter,
        .sign_derivation_allowed = nyav2::mvd_sign_derivation_allowed({
            .use_intrabc = false,
            .enable_mvd_sign_derive = t.enable_mvd_sign_derive,
            .simple_motion = in.motion_mode == MotionMode::Simple,
            .adaptive_mvd = adaptive,
            .skip_mode = ib.skip_mode,
            .allow_screen_content_tools = b.tools.allow_screen_content_tools,
            .frame_precision = t.frame_precision,
            .precision = in.precision,
            .mode = early,
            .compound = compound,
            .ref_mv_idx = in.ref_mv_idx[0],
        }),
        .new_new = in.mode == PM::NewNewMv,
    };
    // An encoder makes the derived sign the true one.
    if (std::optional<nyav2::DerivedSign> const d = nyav2::derived_sign(syntax)) {
        Mv& diff = *in.diffs[static_cast<size_t>(d->list)];
        int32_t& c = d->component == 0 ? diff.row : diff.col;
        if ((c < 0) != d->negative) {
            c = -c;
        }
        cov.flag("derived mvd sign", true);
    } else {
        cov.flag("derived mvd sign", false);
    }
    syntax.diffs = in.diffs;
    CHECK(nyav2::mvd_syntax_codable(syntax));

    // Warp deltas and warp_inter_intra.
    if (in.motion_mode == MotionMode::DeltaWarp && nyav2::warp_delta_coded(ib)) {
        in.warp_delta.high_precision = coin(rng);
        int const limit = in.warp_delta.high_precision ? 14 : 7;
        int const count = nyav2::warp_delta_six_param(ib) ? 4 : 2;
        for (int i = 0; i < count; ++i) {
            int const magnitude = coin(rng, 20) ? limit : below(rng, limit + 1);
            in.warp_delta.deltas[static_cast<size_t>(i)] = coin(rng) ? -magnitude : magnitude;
        }
    }
    if (in.mode == PM::WarpMv && w <= 64 && h <= 64 && coin(rng)) {
        random_interintra();
    }

    // refinemv, the compound type and the CWP index.
    if (nyav2::refinemv_allowed(ib)) {
        in.use_refinemv = !nyav2::refinemv_switchable(ib) || coin(rng);
    }
    bool const early_type = ib.skip_mode || early_optflow(ib)
                            || (in.mode == PM::JointNewMv && in.use_amvd)
                            || (in.use_refinemv && nyav2::refinemv_switchable(ib));
    in.compound_type = CompoundType::Average;
    if (compound && !early_type) {
        if (t.enable_masked_compound && !nyav2::thin_block(size) && coin(rng)) {
            in.comp_group_idx = 1;
            in.compound_type = nyav2::wedge_allowed(size) && coin(rng)
                                   ? CompoundType::Wedge
                                   : CompoundType::DiffWeighted;
            if (in.compound_type == CompoundType::Wedge) {
                random_wedge(rng, in.wedge_index);
                in.wedge_sign = coin(rng);
            } else {
                in.mask_type = coin(rng);
            }
        }
    } else if (!compound && in.inter_intra) {
        in.compound_type = in.wedge_interintra ? CompoundType::Wedge : CompoundType::Intra;
    }
    bool const refinemv_kept = in.use_refinemv && in.comp_group_idx == 0;
    bool const cwp_coded =
        t.enable_cwp && compound && !ib.skip_mode && !refinemv_kept
        && in.compound_type == CompoundType::Average && in.motion_mode == MotionMode::Simple
        && !early_optflow(ib)
        && (in.mode == PM::NearNearMv || (in.mode == PM::JointNewMv && in.jmvd_scale_mode == 0));
    if (cwp_coded) {
        in.cwp_index = below(rng, nyav2::max_cwp_count);
    }
    in.use_optflow = early_optflow(ib) || implicit_optflow(ib);

    // The interpolation filter.
    in.interp_filter = InterpFilter::EightTap;
    if (ib.skip_mode || in.use_optflow || in.use_refinemv
        || in.ref_frames[0] == nyav2::tip_frame) {
        in.interp_filter = InterpFilter::EightTapSharp;
    } else if (t.interpolation_filter) {
        in.interp_filter = *t.interpolation_filter;
    } else {
        bool const needed =
            in.motion_mode < MotionMode::LocalWarp
            && !(min_side >= 8 && (in.mode == PM::GlobalMv || in.mode == PM::GlobalGlobalMv));
        if (needed) {
            in.interp_filter = static_cast<InterpFilter>(below(rng, 3));
        }
    }
}

// The intra block copy decisions of a block, and the morph_pred context from its NPos cells.
void random_intrabc(Rng& rng, Frame const& f, Case& k, std::vector<size_t> const& npos) {
    IntraBlockSyntax& b = k.block.block;
    nyav2::IntrabcSyntax& s = b.intrabc;
    s.tools.force_integer_mv = f.inter.force_integer_mv;
    s.tools.max_bvp_drl_bits = f.max_bvp_drl_bits;
    s.tools.morph_pred_allowed =
        f.intra_frame && f.intra.allow_screen_content_tools && f.enable_bawp;
    s.morph_pred = s.tools.morph_pred_allowed && coin(rng);
    std::array<bool, 2> morphs{};
    for (size_t i = 0; i < npos.size(); ++i) {
        Cell const& cell = *k.cells[npos[i]];
        morphs[i] = cell.intra.intrabc && cell.morph_pred;
    }
    s.morph_context =
        nyav2::morph_pred_context(std::span<bool const>(morphs.data(), npos.size()));
    s.intrabc_mode = coin(rng, 30);
    s.ref_mv_idx = below(rng, s.tools.max_bvp_drl_bits + 1);
    bool const precision_coded = !s.intrabc_mode && !s.tools.force_integer_mv;
    if (precision_coded) {
        s.precision = coin(rng) ? MvPrecision::OnePel : MvPrecision::QuarterPel;
    } else {
        s.precision = s.tools.force_integer_mv ? MvPrecision::OnePel : MvPrecision::QuarterPel;
    }
    if (!s.intrabc_mode) {
        s.diff = random_shell_difference(rng, s.precision);
        s.diff.row = std::clamp(s.diff.row, -(1 << 12), 1 << 12);
        s.diff.col = std::clamp(s.diff.col, -(1 << 12), 1 << 12);
        int const step = 1 << nyav2::precision_shift(s.precision);
        s.diff.row = s.diff.row / step * step;
        s.diff.col = s.diff.col / step * step;
    }
    CHECK(nyav2::intrabc_syntax_codable(s));
}

// One block: nullopt where the random choices conflict, and the caller draws again.
std::optional<Case> try_case(Rng& rng, Frame const& f, Avm& avm, Coverage& cov) {
    Case k;
    InterBlockSyntax& ib = k.block;
    IntraBlockSyntax& b = ib.block;
    IntraFrameTools const& t = f.intra;
    InterFrameTools const& in = f.inter;
    b.tools = t;
    ib.tools = in;

    // Region, tree, size and position. An intra frame has no regions; its luma and chroma may
    // have separate trees.
    if (f.intra_frame) {
        int const pick_tree = below(rng, 10);
        b.tree =
            pick_tree < 5 ? TreeType::Shared : (pick_tree < 8 ? TreeType::Luma : TreeType::Chroma);
    } else {
        b.intra_region = coin(rng, 15);
        b.tree =
            b.intra_region ? (coin(rng, 60) ? TreeType::Luma : TreeType::Chroma) : TreeType::Shared;
    }
    b.size = random_size(rng, t, b.tree, b.intra_region, f.intra_frame);
    int const sb_mi = nyav2::block_width_mi(t.sb_size);
    int const sbs = frame_mi / sb_mi;
    int const w_mi = nyav2::block_width_mi(b.size);
    int const h_mi = nyav2::block_height_mi(b.size);
    b.mi_row = below(rng, sbs) * sb_mi;
    b.mi_col = below(rng, sbs) * sb_mi;
    if (coin(rng, 70)) {
        b.mi_row += below(rng, sb_mi / h_mi) * h_mi;
        b.mi_col += below(rng, sb_mi / w_mi) * w_mi;
    }
    b.chroma_size = b.size;
    b.is_chroma_ref = true;
    if (b.tree == TreeType::Shared) {
        while (!nyav2::is_valid(nyav2::subsampled_size(b.chroma_size, t.ss_x, t.ss_y))
               || nyav2::block_width(b.chroma_size) < nyav2::block_width(b.size)
               || nyav2::block_height(b.chroma_size) < nyav2::block_height(b.size)
               || nyav2::block_width(b.chroma_size) > 2 * nyav2::block_width(b.size)
               || nyav2::block_height(b.chroma_size) > 2 * nyav2::block_height(b.size)) {
            b.chroma_size = block(below(rng, BLOCK_SIZES_ALL));
        }
        if (b.chroma_size != b.size) {
            b.is_chroma_ref = coin(rng);
        }
    }

    // Neighbours.
    auto const positions = cell_positions(b);
    for (size_t p = 0; p < 4; ++p) {
        bool const available = p == 0 || p == 2 ? b.mi_col > 0 : b.mi_row > 0;
        if (!available) {
            continue;
        }
        bool const shared_with_previous = (p == 2 && h_mi == 1) || (p == 3 && w_mi == 1);
        if (shared_with_previous) {
            k.cells[p] = k.cells[p - 2];
        } else {
            k.cells[p] = random_cell(rng, f, positions[p][0], positions[p][1]);
        }
    }
    std::vector<size_t> const npos = neighbour_cells(k, false);
    std::vector<size_t> const npos_buf = neighbour_cells(k, true);
    for (size_t i = 0; i < npos.size(); ++i) {
        ib.npos.entries[i] = k.cells[npos[i]]->inter;
        b.neighbours[i] = k.cells[npos[i]]->intra;
    }
    ib.npos.count = static_cast<int>(npos.size());
    for (size_t i = 0; i < npos_buf.size(); ++i) {
        ib.npos_buf.entries[i] = k.cells[npos_buf[i]]->inter;
        b.neighbour_skips[i] = k.cells[npos_buf[i]]->inter.skip;
    }
    ib.npos_buf.count = static_cast<int>(npos_buf.size());
    if (k.cells[0]) {
        b.left_joint_mode = k.cells[0]->joint_mode;
    }
    if (k.cells[1]) {
        b.above_joint_mode = k.cells[1]->joint_mode;
    }
    if (k.cells[2]) {
        b.left_palette = k.cells[2]->palette;
    }
    if (k.cells[3]) {
        b.above_palette = k.cells[3]->palette;
    }
    for (auto* slot : {&k.chroma_above, &k.chroma_left}) {
        if (coin(rng, 70)) {
            MB_MODE_INFO m = intra_mbmi();
            m.uv_mode = static_cast<UV_PREDICTION_MODE>(
                coin(rng) ? static_cast<int>(UV_CFL_PRED) : below(rng, UV_CFL_PRED)
            );
            *slot = m;
        }
    }
    b.chroma_above_cfl = k.chroma_above && k.chroma_above->uv_mode == UV_CFL_PRED;
    b.chroma_left_cfl = k.chroma_left && k.chroma_left->uv_mode == UV_CFL_PRED;

    // Segment ids around and under the block.
    for (int& id : k.segment_ids) {
        id = below(rng, t.last_active_segid + 1);
    }
    bool const up = b.mi_row > 0;
    bool const left = b.mi_col > 0;
    b.segment_neighbours.above_left = up && left ? k.segment_ids[0] : -1;
    b.segment_neighbours.above = up ? k.segment_ids[1] : -1;
    b.segment_neighbours.left = left ? k.segment_ids[2] : -1;
    int const base_prev = below(rng, t.last_active_segid + 1);
    k.prev_segment_ids.resize(static_cast<size_t>(w_mi * h_mi));
    for (uint8_t& id : k.prev_segment_ids) {
        id = static_cast<uint8_t>(coin(rng, 80) ? base_prev : below(rng, t.last_active_segid + 1));
    }
    ib.segment.predicted = *std::ranges::min_element(k.prev_segment_ids);
    ib.segment.pred_context = (k.cells[2] && k.cells[2]->seg_id_predicted ? 1 : 0)
                              + (k.cells[3] && k.cells[3]->seg_id_predicted ? 1 : 0);
    if (b.tree != TreeType::Chroma && (t.segid_preskip || !in.segmentation_update_map)) {
        choose_segment(rng, k, false);
    } else if (b.tree == TreeType::Chroma) {
        b.segment_id = t.segmentation_enabled ? below(rng, t.last_active_segid + 1) : 0;
    }
    bool const seg_skip = nyav2::segment_skip_active(b);
    // SEG_LVL_SKIP is for inter blocks; an intra region holds intra blocks only.
    if (b.intra_region && seg_skip) {
        return std::nullopt;
    }

    // skip_mode, is_inter and use_intrabc.
    if (f.intra_frame) {
        if (nyav2::intrabc_flag_coded(b)) {
            b.use_intrabc = seg_skip || coin(rng, 40);
        }
        // SEG_LVL_SKIP is for intra block copy blocks only.
        if (seg_skip && !b.use_intrabc) {
            return std::nullopt;
        }
    } else {
        ib.skip_mode = nyav2::skip_mode_coded(ib) && coin(rng, 30);
        if (ib.skip_mode) {
            ib.inter.ref_frames = skip_mode_refs(f, k);
        }
        if (nyav2::is_inter_coded(ib)) {
            ib.is_inter = seg_skip || coin(rng, 70);
        } else {
            ib.is_inter = !b.intra_region;
        }
        if (nyav2::inter_intrabc_coded(ib)) {
            b.use_intrabc = coin(rng, 40);
        }
    }
    if (b.use_intrabc) {
        random_intrabc(rng, f, k, npos);
    }

    // skip_flag and the segment id after it.
    if (ib.is_inter || b.use_intrabc) {
        b.skip = nyav2::skip_flag_coded(b) ? coin(rng) : true;
    }
    if (b.use_intrabc && !nyav2::intrabc_block_codable(b)) {
        return std::nullopt;
    }
    if (b.tree != TreeType::Chroma && !t.segid_preskip && in.segmentation_update_map) {
        choose_segment(rng, k, b.skip);
    }

    // Filters.
    b.filters.use_gdf = coin(rng);
    bool const unit_corner = b.mi_row % cdef_mi == 0 && b.mi_col % cdef_mi == 0;
    // A skipped block leaves the unit's index to a later block unless cdef_on_skip.
    if ((unit_corner || coin(rng, 30)) && (!b.skip || t.cdef_on_skip)) {
        b.filters.cdef_index = below(rng, t.cdef_strengths);
    }
    for (bool& flag : b.filters.ccso_blk) {
        flag = coin(rng);
    }
    b.filters.delta_qindex = random_delta_qindex(rng);
    if (b.mi_col - cdef_mi >= 0) {
        k.cdef_left = below(rng, t.cdef_strengths + 1) - 1;
    }
    int const sb_log2 = nyav2::block_width_mi_log2(t.sb_size);
    if (b.mi_row - cdef_mi >= 0 && ((b.mi_row - cdef_mi) >> sb_log2) == (b.mi_row >> sb_log2)) {
        k.cdef_above = below(rng, t.cdef_strengths + 1) - 1;
    }
    b.filters.cdef_left = k.cdef_left;
    b.filters.cdef_above = k.cdef_above;
    if (nyav2::ccso_flags_coded(b) && b.mi_col > 0) {
        // At a CCSO unit corner NPos holds P0 and P2, both in the unit to the left.
        for (size_t p = 0; p < 3; ++p) {
            bool const flag = coin(rng);
            b.filters.ccso_left[p] = flag;
            for (size_t c : {size_t{0}, size_t{2}}) {
                MB_MODE_INFO& m = k.cells[c]->m;
                (p == 0 ? m.ccso_blk_y : (p == 1 ? m.ccso_blk_u : m.ccso_blk_v)) = flag ? 1 : 0;
            }
        }
    }

    // The mode info.
    if (b.use_intrabc) {
        // Nothing more.
    } else if (ib.is_inter) {
        random_inter_modes(rng, f, avm, k, cov);
    } else {
        random_intra_modes(rng, b);
    }
    k.sentinel = below(rng, 1 << sentinel_bits);
    return k;
}

Case random_case(Rng& rng, Frame const& f, Avm& avm, Coverage& cov) {
    while (true) {
        if (std::optional<Case> k = try_case(rng, f, avm, cov)) {
            return *k;
        }
    }
}

// ---------------------------------------------------------------------------------------
// Coverage of one block.

void count_intra_frame(Coverage& cov, IntraBlockSyntax const& b) {
    cov.values["intra frame sizes, tree " + std::to_string(static_cast<int>(b.tree))].insert(
        static_cast<int>(nyav2::to_index(b.size))
    );
    if (b.tree != TreeType::Chroma && b.tools.segmentation_enabled) {
        cov.flag("SEG_LVL_SKIP in an intra frame", nyav2::segment_skip_active(b));
    }
    if (!nyav2::intrabc_flag_coded(b)) {
        return;
    }
    cov.values["intra block copy sizes"].insert(static_cast<int>(nyav2::to_index(b.size)));
    cov.flag("use_intrabc in an intra frame", b.use_intrabc);
    cov.see("use_intrabc context", nyav2::intrabc_context(b.neighbours), 3);
    if (!b.use_intrabc) {
        return;
    }
    nyav2::IntrabcSyntax const& s = b.intrabc;
    if (nyav2::skip_flag_coded(b)) {
        cov.flag("intra frame skip_flag", b.skip);
        cov.see("skip_flag context", nyav2::skip_context(b.neighbour_skips, false), 6);
    }
    cov.flag("intrabc_mode in an intra frame", s.intrabc_mode);
    cov.see("intrabc RefMvIdx", s.ref_mv_idx, nyav2::max_ref_bv_stack_size);
    cov.flag("intrabc force_integer_mv", s.tools.force_integer_mv);
    if (!s.intrabc_mode && !s.tools.force_integer_mv) {
        cov.flag("intrabc_precision", s.precision == MvPrecision::QuarterPel);
    }
    if (s.tools.morph_pred_allowed) {
        cov.flag("morph_pred", s.morph_pred);
        cov.see("morph_pred context", s.morph_context, 3);
    }
}

void count(Coverage& cov, Case const& k) {
    InterBlockSyntax const& ib = k.block;
    IntraBlockSyntax const& b = ib.block;
    InterModeSyntax const& in = ib.inter;
    InterFrameTools const& t = ib.tools;
    if (b.tools.frame_is_intra) {
        count_intra_frame(cov, b);
        return;
    }
    std::string const region = b.intra_region ? "intra region" : "mixed region";
    cov.values[region + " sizes, tree " + std::to_string(static_cast<int>(b.tree))].insert(
        static_cast<int>(nyav2::to_index(b.size))
    );
    cov.flag("8-bit or 10-bit", b.tools.bit_depth == nyav2::BitDepth::Ten);
    cov.flag("intra region", b.intra_region);
    if (nyav2::skip_mode_coded(ib)) {
        cov.flag("skip_mode", ib.skip_mode);
        if (ib.skip_mode && t.tip_enabled) {
            bool tip_neighbour = false;
            for (nyav2::InterNeighbour const& n : ib.npos_buf.list()) {
                tip_neighbour = tip_neighbour || n.ref_frames[0] == nyav2::tip_frame;
            }
            cov.flag("skip_mode next to a TIP block", tip_neighbour);
        }
        cov.see("skip_mode context", nyav2::skip_mode_context(ib), 3);
    }
    if (nyav2::is_inter_coded(ib)) {
        cov.flag("is_inter", ib.is_inter);
        cov.see("is_inter context", nyav2::is_inter_context(ib), 3);
    }
    if (nyav2::inter_intrabc_coded(ib)) {
        cov.flag("use_intrabc in an inter frame", b.use_intrabc);
    }
    if (b.tree != TreeType::Chroma && b.tools.segmentation_enabled) {
        cov.flag("SegIdPreSkip", b.tools.segid_preskip);
        cov.flag("segmentation_update_map", t.segmentation_update_map);
        if (t.segmentation_temporal_update) {
            cov.flag("seg_id_predicted", ib.segment.seg_id_predicted);
        }
        cov.flag("SEG_LVL_SKIP", nyav2::segment_skip_active(b));
        cov.flag("SEG_LVL_GLOBALMV", nyav2::segment_globalmv_active(b));
    }
    if ((ib.is_inter || b.use_intrabc) && nyav2::skip_flag_coded(b)) {
        cov.flag("skip_flag", b.skip);
        cov.see("skip_flag context", nyav2::skip_context(b.neighbour_skips, ib.skip_mode), 6);
    }
    if (b.tree != TreeType::Chroma && nyav2::cdef_index_coded(b)) {
        cov.flag("cdef_idx on a skipped block", b.skip);
    }
    if (b.use_intrabc) {
        cov.flag("intrabc_mode", b.intrabc.intrabc_mode);
        return;
    }
    if (!ib.is_inter) {
        cov.flag("intra block palette", b.palette.size > 0);
        cov.flag("intra block chroma", nyav2::codes_chroma(b));
        return;
    }
    bool const compound = is_compound(in);
    cov.flag("compound", compound);
    cov.flag("switch frame", t.switch_frame);
    for (int const ref : in.ref_frames) {
        if (nyav2::is_inter_ref_frame(ref) && ref != nyav2::tip_frame) {
            cov.flag("scaled reference", nyav2::reference_scaled(t, ref));
            cov.flag("global motion reference", t.global_motion[static_cast<size_t>(ref)]);
        }
    }
    cov.see("RefFrame[ 0 ]", in.ref_frames[0], nyav2::max_inter_refs);
    if (compound) {
        cov.see("RefFrame[ 1 ]", in.ref_frames[1], nyav2::max_inter_refs);
        cov.flag("same-reference compound", in.ref_frames[0] == in.ref_frames[1]);
        if (!ib.skip_mode) {
            cov.see("comp_mode context", nyav2::comp_mode_context(ib), 5);
        }
    }
    bool const tip = in.ref_frames[0] == nyav2::tip_frame;
    if (t.tip_enabled && !ib.skip_mode
        && std::min(nyav2::block_width(b.size), nyav2::block_height(b.size)) >= 8
        && b.size == b.chroma_size) {
        cov.flag("TIP block", tip);
        cov.see("tip_mode context", nyav2::tip_mode_context(ib), 3);
    }
    if (tip) {
        cov.flag("TIP NEWMV", in.mode == PM::NewMv);
        cov.see("TIP RefMvIdx", in.ref_mv_idx[0], nyav2::max_ref_mv_stack_size);
    }
    if (!ib.skip_mode && !segment_skip_or_globalmv(ib) && !tip) {
        cov.see("reference context", nyav2::reference_context(ib, 0), 3);
    }
    cov.see("YMode", static_cast<int>(in.mode) - static_cast<int>(PM::NearMv), 11);
    cov.see("NewMvContext", in.new_mv_context, nyav2::new_mv_contexts);
    if (in.mode == PM::WarpMv || in.mode == PM::WarpNewMv) {
        cov.see("WarpMvCount", in.warp_mv_count, 3);
    }
    if (optflow_coded(ib)) {
        cov.flag("use_optflow (coded)", in.use_optflow);
    }
    if (compound && t.opfl_refine == OpflRefine::All) {
        cov.flag("use_optflow (REFINE_ALL)", implicit_optflow(ib));
    }
    if (t.enable_adaptive_mvd) {
        cov.flag("use_amvd", in.use_amvd);
    }
    if (in.use_bawp) {
        cov.flag("explicit_bawp", in.explicit_bawp);
        cov.flag("use_bawp_chroma", in.use_bawp_chroma);
        cov.see("explicit_bawp_scale", in.explicit_bawp_scale, 2);
    }
    cov.flag("use_bawp", in.use_bawp);
    cov.see("motion_mode", static_cast<int>(in.motion_mode), 5);
    if (in.inter_intra) {
        cov.see("interintra_mode", static_cast<int>(in.interintra_mode), 4);
        cov.flag("wedge_interintra", in.wedge_interintra);
        cov.flag("warp_inter_intra", in.mode == PM::WarpMv);
    }
    if (in.mode == PM::WarpMv || in.motion_mode == MotionMode::DeltaWarp) {
        cov.see("warp_idx", in.warp_idx, 4);
    }
    if (in.mode == PM::WarpMv && in.warp_idx < 2) {
        cov.flag("warpmv_with_mvd", in.warpmv_with_mvd);
    }
    if (in.mode == PM::JointNewMv) {
        cov.see(
            in.use_amvd ? "jmvd_scale_mode with amvd" : "jmvd_scale_mode",
            in.jmvd_scale_mode,
            in.use_amvd ? 3 : 5
        );
    }
    cov.see("RefMvIdx", in.ref_mv_idx[0], 6);
    if (nyav2::has_second_drl(ib)) {
        cov.see("RefMvIdx1", in.ref_mv_idx[1], 6);
    }
    cov.see("MvPrecision", nyav2::to_int(in.precision), 4);
    if (in.motion_mode == MotionMode::DeltaWarp && nyav2::warp_delta_coded(ib)) {
        cov.flag("warp_delta_precision", in.warp_delta.high_precision);
        cov.flag("six-parameter warp delta", nyav2::warp_delta_six_param(ib));
    }
    if (nyav2::refinemv_allowed(ib)) {
        if (nyav2::refinemv_switchable(ib)) {
            cov.flag("use_refinemv (coded)", in.use_refinemv);
            cov.see("refinemv context", nyav2::refinemv_context(ib), 7);
        } else {
            cov.see("use_refinemv (inferred)", in.use_refinemv ? 1 : 0, 1);
        }
    }
    if (compound) {
        cov.see("compound_type", static_cast<int>(in.compound_type), 3);
        if (in.compound_type == CompoundType::Wedge) {
            cov.flag("wedge_sign", in.wedge_sign);
        }
        if (in.compound_type == CompoundType::DiffWeighted) {
            cov.flag("mask_type", in.mask_type);
        }
    }
    if (in.cwp_index > 0 || (compound && t.enable_cwp)) {
        cov.see("cwp_idx", in.cwp_index, 5);
    }
    cov.see("interp_filter", static_cast<int>(in.interp_filter), 4);
    for (int list = 0; list < 2; ++list) {
        if (nyav2::reads_difference(ib, list)) {
            cov.flag("difference on list 1", list == 1);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Compares what AVM decoded with the block's decisions.

void check_intra_decoded(Avm const& avm, IntraBlockSyntax const& b, int const index) {
    MB_MODE_INFO const& m = *avm.current;
    if (b.tree != TreeType::Chroma) {
        same("use_dpcm_y", b.luma.dpcm != Dpcm::Off ? 1 : 0, m.use_dpcm_y, index);
        same("y_mode", static_cast<int>(b.luma.mode), m.mode, index);
        same("angle_delta_y", b.luma.angle_delta, m.angle_delta[PLANE_TYPE_Y], index);
        same("fsc_mode", b.luma.fsc_mode ? 1 : 0, m.fsc_mode[PLANE_TYPE_Y], index);
        same("mrl_index", b.luma.mrl_index, m.mrl_index, index);
        same("mrl_sec_index", b.luma.mrl_sec_index ? 1 : 0, m.multi_line_mrl ? 1 : 0, index);
        same("palette_size", b.palette.size, m.palette_mode_info.palette_size[0], index);
        same("use_dip", b.luma.use_dip ? 1 : 0, m.use_intra_dip, index);
        for (size_t i = 0; std::cmp_less(i, b.palette.size); ++i) {
            same(
                "palette_color",
                b.palette.colors[i],
                m.palette_mode_info.palette_colors[i],
                index
            );
        }
    }
    if (nyav2::codes_chroma(b)) {
        same("use_dpcm_uv", b.chroma.dpcm != Dpcm::Off ? 1 : 0, m.use_dpcm_uv, index);
        same("uv_mode", static_cast<int>(b.chroma.mode), m.uv_mode, index);
        if (b.chroma.mode == UvPredictionMode::Cfl) {
            same("cfl_index", static_cast<int>(b.chroma.cfl_type), m.cfl_idx, index);
        }
    }
}

void check_inter_decoded(Avm const& avm, InterBlockSyntax const& ib, int const index) {
    MB_MODE_INFO const& m = *avm.current;
    InterModeSyntax const& in = ib.inter;
    same("ref_frame[0]", avm_ref(in.ref_frames[0]), m.ref_frame[0], index);
    same("ref_frame[1]", avm_ref(in.ref_frames[1]), m.ref_frame[1], index);
    same("mode", static_cast<int>(mode_with_optflow(in.mode, early_optflow(ib))), m.mode, index);
    same("use_amvd", in.use_amvd ? 1 : 0, m.use_amvd, index);
    int const bawp = in.use_bawp ? 1 + (in.explicit_bawp ? 1 + in.explicit_bawp_scale : 0) : 0;
    same("bawp_flag[0]", bawp, m.bawp_flag[0], index);
    same("bawp_flag[1]", in.use_bawp_chroma ? 1 : 0, m.bawp_flag[1], index);
    same("motion_mode", static_cast<int>(in.motion_mode), m.motion_mode, index);
    if (in.motion_mode == MotionMode::InterIntra) {
        same("interintra_mode", static_cast<int>(in.interintra_mode), m.interintra_mode, index);
        same("use_wedge_interintra", in.wedge_interintra ? 1 : 0, m.use_wedge_interintra, index);
    }
    if (in.mode == PM::WarpMv) {
        same("warp_inter_intra", in.inter_intra ? 1 : 0, m.warp_inter_intra, index);
        if (in.inter_intra) {
            same("interintra_mode", static_cast<int>(in.interintra_mode), m.interintra_mode, index);
            same(
                "use_wedge_interintra",
                in.wedge_interintra ? 1 : 0,
                m.use_wedge_interintra,
                index
            );
        }
    }
    if (in.inter_intra && in.wedge_interintra) {
        same("interintra_wedge_index", in.interintra_wedge_index, m.interintra_wedge_index, index);
    }
    same("warp_ref_idx", in.warp_idx, m.warp_ref_idx, index);
    same("warpmv_with_mvd_flag", in.warpmv_with_mvd ? 1 : 0, m.warpmv_with_mvd_flag, index);
    same("jmvd_scale_mode", in.jmvd_scale_mode, m.jmvd_scale_mode, index);
    same("ref_mv_idx[0]", in.ref_mv_idx[0], m.ref_mv_idx[0], index);
    same("ref_mv_idx[1]", in.ref_mv_idx[1], m.ref_mv_idx[1], index);
    PM const early = mode_with_optflow(in.mode, early_optflow(ib));
    bool const adaptive = ib.tools.enable_adaptive_mvd && in.use_amvd;
    if (nyav2::mv_precision_coded(ib.tools.per_block_precision, early, adaptive)) {
        same("pb_mv_precision", nyav2::to_int(in.precision), m.pb_mv_precision, index);
    }
    for (int list = 0; list < 2; ++list) {
        std::optional<Mv> const& diff = in.diffs[static_cast<size_t>(list)];
        if (diff && in.mode != PM::WarpMv) {
            same("mv row", diff->row, m.mv[list].as_mv.row, index);
            same("mv col", diff->col, m.mv[list].as_mv.col, index);
        }
    }
    if (in.motion_mode == MotionMode::DeltaWarp && nyav2::warp_delta_coded(ib)) {
        same(
            "warp_precision_idx",
            in.warp_delta.high_precision ? 1 : 0,
            m.warp_precision_idx,
            index
        );
        same(
            "six_param_warp_model_flag",
            nyav2::warp_delta_six_param(ib) ? 1 : 0,
            m.six_param_warp_model_flag,
            index
        );
    }
    if (!ib.skip_mode) {
        same("refinemv_flag", in.use_refinemv ? 1 : 0, m.refinemv_flag, index);
        same(
            "cwp_idx is CWP_EQUAL",
            in.cwp_index == 0 ? 1 : 0,
            m.cwp_idx == CWP_EQUAL ? 1 : 0,
            index
        );
    }
    same("comp_group_idx", in.comp_group_idx, m.comp_group_idx, index);
    if (is_compound(in)) {
        same("compound type", avm_compound_type(in.compound_type), m.interinter_comp.type, index);
        if (in.compound_type == CompoundType::Wedge) {
            same("wedge_index", in.wedge_index, m.interinter_comp.wedge_index, index);
            same("wedge_sign", in.wedge_sign ? 1 : 0, m.interinter_comp.wedge_sign, index);
        }
        if (in.compound_type == CompoundType::DiffWeighted) {
            same("mask_type", in.mask_type ? 1 : 0, m.interinter_comp.mask_type, index);
        }
    }
    same("interp_filter", static_cast<int>(in.interp_filter), m.interp_fltr, index);
}

void check_decoded(Avm const& avm, Case const& k, int const index, int const max_qindex) {
    InterBlockSyntax const& ib = k.block;
    IntraBlockSyntax const& b = ib.block;
    IntraFrameTools const& t = b.tools;
    MB_MODE_INFO const& m = *avm.current;
    if (b.tree != TreeType::Chroma) {
        if (t.segmentation_enabled) {
            same("segment_id", b.segment_id, m.segment_id, index);
        }
        same("skip_mode", ib.skip_mode ? 1 : 0, m.skip_mode, index);
        same(
            "is_inter",
            ib.is_inter || b.use_intrabc ? 1 : 0,
            is_inter_block(&m, SHARED_PART),
            index
        );
        same("use_intrabc", b.use_intrabc ? 1 : 0, m.use_intrabc[PLANE_TYPE_Y], index);
        same("skip_txfm", b.skip ? 1 : 0, m.skip_txfm[0], index);
        if (nyav2::gdf_flag_coded(b)) {
            int const size = t.gdf_block_size;
            int const blk =
                ((b.mi_row * 4 / size) * avm.cm().gdf_info.gdf_block_num_w) + (b.mi_col * 4 / size);
            same(
                "use_gdf",
                b.filters.use_gdf ? 1 : 0,
                avm.gdf_flags[static_cast<size_t>(blk)],
                index
            );
        }
        if (nyav2::cdef_index_coded(b)) {
            size_t const corner = at(b.mi_row & ~(cdef_mi - 1), b.mi_col & ~(cdef_mi - 1));
            same("cdef_index", *b.filters.cdef_index, avm.grid[corner]->cdef_strength, index);
        }
        if (nyav2::ccso_flags_coded(b)) {
            std::array<int, 3> const theirs{m.ccso_blk_y, m.ccso_blk_u, m.ccso_blk_v};
            for (size_t p = 0; p < 3; ++p) {
                if (t.ccso_planes[p] && (p == 0 || !t.monochrome)) {
                    same("ccso_blk", b.filters.ccso_blk[p] ? 1 : 0, theirs[p], index);
                }
            }
        }
        if (nyav2::delta_qindex_coded(b)) {
            int const expected = std::clamp(k.base_qindex + b.filters.delta_qindex, 1, max_qindex);
            same("delta_qindex", expected, avm.xd().current_base_qindex, index);
        }
    }
    if (b.use_intrabc) {
        same("intrabc_mode", b.intrabc.intrabc_mode ? 1 : 0, m.intrabc_mode, index);
        same("intrabc_drl_idx", b.intrabc.ref_mv_idx, m.intrabc_drl_idx, index);
        same("intrabc precision", nyav2::to_int(b.intrabc.precision), m.pb_mv_precision, index);
        same("morph_pred", b.intrabc.morph_pred ? 1 : 0, m.morph_pred, index);
        if (!b.intrabc.intrabc_mode) {
            // assign_dv: BlockMvs[ 0 ] is the lowered prediction plus the difference.
            MV prediction = avm.xd().ref_mv_stack[INTRA_FRAME][m.intrabc_drl_idx].this_mv.as_mv;
            if (m.pb_mv_precision < MV_PRECISION_HALF_PEL) {
                lower_mv_precision(&prediction, m.pb_mv_precision);
            }
            same(
                "bv difference row",
                b.intrabc.diff.row,
                m.mv[0].as_mv.row - prediction.row,
                index
            );
            same(
                "bv difference col",
                b.intrabc.diff.col,
                m.mv[0].as_mv.col - prediction.col,
                index
            );
        }
    } else if (ib.is_inter) {
        check_inter_decoded(avm, ib, index);
    } else {
        check_intra_decoded(avm, b, index);
    }
}

// The block's decisions, printed with its first mismatch.
void describe(Case const& k, int const index) {
    InterBlockSyntax const& ib = k.block;
    IntraBlockSyntax const& b = ib.block;
    InterModeSyntax const& in = ib.inter;
    InterFrameTools const& t = ib.tools;
    std::println(
        stderr,
        "block {}: size {} at ({}, {}) tree {} intra_region {} seg {} skip_mode {} is_inter {} "
        "intrabc {} skip {}",
        index,
        static_cast<int>(b.size),
        b.mi_row,
        b.mi_col,
        static_cast<int>(b.tree),
        b.intra_region,
        b.segment_id,
        ib.skip_mode,
        ib.is_inter,
        b.use_intrabc,
        b.skip
    );
    if (b.use_intrabc) {
        nyav2::IntrabcSyntax const& s = b.intrabc;
        std::println(
            stderr,
            "  intrabc: intra frame {} mode {} drl {} of {} precision {} diff ({}, {}) morph {} "
            "allowed {} ctx {}",
            b.tools.frame_is_intra,
            s.intrabc_mode,
            s.ref_mv_idx,
            s.tools.max_bvp_drl_bits,
            nyav2::to_int(s.precision),
            s.diff.row,
            s.diff.col,
            s.morph_pred,
            s.tools.morph_pred_allowed,
            s.morph_context
        );
    }
    std::println(
        stderr,
        "  frame: refs {} same {} select {} opfl {} amvd {} sign {} force_int {} precision {} "
        "per_block {} drl {} bawp {} cwp {} masked {} refinemv {} warpmv {} six {}",
        t.num_total_refs,
        t.num_same_ref_compound,
        t.reference_select,
        static_cast<int>(t.opfl_refine),
        t.enable_adaptive_mvd,
        t.enable_mvd_sign_derive,
        t.force_integer_mv,
        nyav2::to_int(t.frame_precision),
        t.per_block_precision,
        t.max_drl_bits,
        t.allow_bawp,
        t.enable_cwp,
        t.enable_masked_compound,
        t.enable_refinemv,
        t.allow_warpmv_mode,
        t.enable_six_param_warp_delta
    );
    std::println(
        stderr,
        "  seg: enabled {} preskip {} update {} temporal {} predicted {} seg_id_predicted {} ctx "
        "{} "
        "neighbours ({}, {}, {}) last {} skip {} globalmv {}; filters gdf {} cdef {} ccso ({} {} "
        "{}) "
        "left ({} {} {}) dq {} coded: cdef {} ccso {} dq {} gdf {} sb {} skip_ctx_flags ({}, {})",
        b.tools.segmentation_enabled,
        b.tools.segid_preskip,
        t.segmentation_update_map,
        t.segmentation_temporal_update,
        ib.segment.predicted,
        ib.segment.seg_id_predicted,
        ib.segment.pred_context,
        b.segment_neighbours.above_left,
        b.segment_neighbours.above,
        b.segment_neighbours.left,
        b.tools.last_active_segid,
        nyav2::segment_skip_active(b),
        nyav2::segment_globalmv_active(b),
        b.filters.use_gdf,
        b.filters.cdef_index.value_or(-9),
        b.filters.ccso_blk[0],
        b.filters.ccso_blk[1],
        b.filters.ccso_blk[2],
        b.filters.ccso_left[0].value_or(false),
        b.filters.ccso_left[1].value_or(false),
        b.filters.ccso_left[2].value_or(false),
        b.filters.delta_qindex,
        nyav2::cdef_index_coded(b),
        nyav2::ccso_flags_coded(b),
        nyav2::delta_qindex_coded(b),
        nyav2::gdf_flag_coded(b),
        nyav2::block_width(b.tools.sb_size),
        b.neighbour_skips[0],
        b.neighbour_skips[1]
    );
    if (!ib.is_inter || b.use_intrabc) {
        return;
    }
    std::println(
        stderr,
        "  refs ({}, {}) mode {} optflow {} amvd {} bawp {}/{}/{} motion {} warp_idx {} "
        "warpmv_mvd {} jmvd {} drl ({}, {}) precision {} refinemv {} type {} cwp {} filter {} "
        "ctx {} warp_count {} samples ({}, {})",
        in.ref_frames[0],
        in.ref_frames[1],
        static_cast<int>(in.mode),
        in.use_optflow,
        in.use_amvd,
        in.use_bawp,
        in.explicit_bawp,
        in.use_bawp_chroma,
        static_cast<int>(in.motion_mode),
        in.warp_idx,
        in.warpmv_with_mvd,
        in.jmvd_scale_mode,
        in.ref_mv_idx[0],
        in.ref_mv_idx[1],
        nyav2::to_int(in.precision),
        in.use_refinemv,
        static_cast<int>(in.compound_type),
        in.cwp_index,
        static_cast<int>(in.interp_filter),
        in.new_mv_context,
        in.warp_mv_count,
        in.warp_sample_found[0],
        in.warp_sample_found[1]
    );
    for (size_t list = 0; list < 2; ++list) {
        if (in.diffs[list]) {
            std::println(
                stderr,
                "  diff {}: ({}, {})",
                list,
                in.diffs[list]->row,
                in.diffs[list]->col
            );
        }
    }
    for (size_t p = 0; p < 4; ++p) {
        if (k.cells[p]) {
            InterNeighbour const& n = k.cells[p]->inter;
            std::println(
                stderr,
                "  cell {}: inter {} refs ({}, {}) mode {} intrabc {} precision {}",
                p,
                n.is_inter,
                n.ref_frames[0],
                n.ref_frames[1],
                static_cast<int>(k.cells[p]->m.mode),
                k.cells[p]->intra.intrabc,
                nyav2::to_int(n.precision)
            );
        }
    }
}

bool same_contexts(FrameContext const& ours, FRAME_CONTEXT const& theirs, int const index) {
    if (std::memcmp(&ours, &theirs, sizeof(FrameContext)) == 0) {
        return true;
    }
    static int printed = 0;
    if (printed++ < 10) {
        auto const* a = reinterpret_cast<uint8_t const*>(&ours);
        auto const* b = reinterpret_cast<uint8_t const*>(&theirs);
        size_t offset = 0;
        while (a[offset] == b[offset]) {
            ++offset;
        }
        std::println(stderr, "adapted CDFs differ after block {} at byte {}", index, offset);
    }
    CHECK(false);
    return false;
}

// One frame: a run of random blocks written into one stream with our writer, then decoded block
// by block with AVM's av2_read_mode_info.
void check_frame(Rng& rng, Avm& avm, Coverage& coverage, int const frame) {
    Frame const f = random_frame(rng);
    int const max_qindex =
        f.intra.bit_depth == nyav2::BitDepth::Eight ? MAXQ_8_BITS : MAXQ_10_BITS;
    FrameContext fc;
    nyav2::init_default(fc, below(rng, nyav2::max_base_qindex + 1), coin(rng));
    avm.set_frame(f, fc);
    coverage.flag("intra frame", f.intra_frame);
    if (f.intra_frame) {
        coverage.flag("INTRA_ONLY_FRAME", f.intra_only);
    }

    int const blocks = 48;
    std::vector<Case> cases;
    std::vector<FrameContext> after;
    RangeEncoder encoder;
    for (int i = 0; i < blocks; ++i) {
        Case k = random_case(rng, f, avm, coverage);
        k.base_qindex = 1 + below(rng, max_qindex);
        if (f.intra_frame) {
            nyav2::write_intra_frame_mode_info(encoder, fc, k.block.block);
        } else {
            nyav2::write_inter_frame_mode_info(encoder, fc, k.block);
        }
        encoder.encode_bypass(static_cast<uint32_t>(k.sentinel), sentinel_bits);
        cases.push_back(std::move(k));
        after.push_back(fc);
    }
    std::vector<uint8_t> const bytes = encoder.finish();

    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    for (int i = 0; i < blocks; ++i) {
        Case const& k = cases[static_cast<size_t>(i)];
        avm.set_block(k);
        av2_read_mode_info(avm.pbi, avm.dcb, &reader, 1, 1);
        int const where = (frame * blocks) + i;
        int const failures = check_failures();
        check_decoded(avm, k, where, max_qindex);
        count(coverage, k);
        same("sentinel", k.sentinel, avm_read_literal(&reader, sentinel_bits, ACCT_INFO()), where);
        same_contexts(after[static_cast<size_t>(i)], *avm.fc, where);
        if (check_failures() != failures) {
            describe(k, where);
            break;
        }
    }
}

} // namespace

int main() {
    // The range decoder runs through an rtcd pointer; pin it to the C kernel.
    setenv("AVM_SIMD_CAPS", "0", 1);
    avm_dsp_rtcd();

    check_pure();
    Rng rng(20261209);
    check_region_type(rng);
    Avm avm;
    Coverage coverage;
    // TwoPel is in none of the precision sets; is_inter context 2 needs a lone neighbour, and
    // NPosBuf holds both units of a side.
    std::array<std::pair<char const*, int>, 82> const required{{
        {"8-bit or 10-bit", 2},
        {"MvPrecision", 6},
        {"NewMvContext", nyav2::new_mv_contexts},
        {"RefFrame[ 0 ]", nyav2::max_inter_refs},
        {"RefFrame[ 1 ]", nyav2::max_inter_refs},
        {"RefMvIdx", nyav2::max_ref_mv_stack_size},
        {"RefMvIdx1", nyav2::max_ref_mv_stack_size},
        {"SEG_LVL_GLOBALMV", 2},
        {"SEG_LVL_SKIP", 2},
        {"SegIdPreSkip", 2},
        {"WarpMvCount", 3},
        {"YMode", 11},
        {"cdef_idx on a skipped block", 2},
        {"comp_mode context", 5},
        {"compound", 2},
        {"compound_type", 3},
        {"cwp_idx", nyav2::max_cwp_count},
        {"derived mvd sign", 2},
        {"difference on list 1", 2},
        {"explicit_bawp", 2},
        {"explicit_bawp_scale", 2},
        {"interintra_mode", 4},
        {"interp_filter", 4},
        {"intra block chroma", 2},
        {"intra block palette", 2},
        {"intra region", 2},
        {"intra region sizes, tree 1", 23},
        {"intra region sizes, tree 2", 23},
        {"intrabc_mode", 2},
        {"is_inter", 2},
        {"is_inter context", 3},
        {"jmvd_scale_mode", nyav2::jmvd_scale_mode_count},
        {"jmvd_scale_mode with amvd", nyav2::jmvd_amvd_scale_mode_count},
        {"mask_type", 2},
        {"mixed region sizes, tree 0", BLOCK_SIZES_ALL - 1},
        {"motion_mode", nyav2::motion_mode_count},
        {"reference context", 3},
        {"same-reference compound", 2},
        {"seg_id_predicted", 2},
        {"segmentation_update_map", 2},
        {"six-parameter warp delta", 2},
        {"skip_flag", 2},
        {"skip_flag context", 6},
        {"skip_mode", 2},
        {"skip_mode context", 3},
        {"use_amvd", 2},
        {"use_bawp", 2},
        {"use_bawp_chroma", 2},
        {"use_intrabc in an inter frame", 2},
        {"use_optflow (REFINE_ALL)", 2},
        {"use_optflow (coded)", 2},
        {"use_refinemv (coded)", 2},
        {"use_refinemv (inferred)", 1},
        {"warp_delta_precision", 2},
        {"warp_idx", nyav2::max_warp_ref_candidates},
        {"warp_inter_intra", 2},
        {"warpmv_with_mvd", 2},
        {"wedge_interintra", 2},
        {"wedge_sign", 2},
        {"scaled reference", 2},
        {"global motion reference", 2},
        {"switch frame", 2},
        {"TIP block", 2},
        {"tip_mode context", 3},
        {"TIP NEWMV", 2},
        {"TIP RefMvIdx", nyav2::max_ref_mv_stack_size},
        {"skip_mode next to a TIP block", 2},
        {"intra frame", 2},
        {"INTRA_ONLY_FRAME", 2},
        {"intra frame sizes, tree 0", BLOCK_SIZES_ALL},
        {"intra frame sizes, tree 1", BLOCK_SIZES_ALL},
        {"intra frame sizes, tree 2", BLOCK_SIZES_ALL},
        {"SEG_LVL_SKIP in an intra frame", 2},
        {"use_intrabc in an intra frame", 2},
        {"use_intrabc context", 3},
        {"intra frame skip_flag", 2},
        {"intrabc_mode in an intra frame", 2},
        {"intrabc RefMvIdx", nyav2::max_ref_bv_stack_size},
        {"intrabc force_integer_mv", 2},
        {"intrabc_precision", 2},
        {"morph_pred", 2},
        {"morph_pred context", 3},
    }};
    for (auto const& [what, count] : required) {
        coverage.expect(what, count);
    }
    int intrabc_sizes = 0;
    for (int i = 0; i < BLOCK_SIZES_ALL; ++i) {
        int const w = block_size_wide[i];
        int const h = block_size_high[i];
        intrabc_sizes += w <= 64 && h <= 64 && (w != 64 || h != 64) ? 1 : 0;
    }
    coverage.expect("intra block copy sizes", intrabc_sizes);
    for (int frame = 0; frame < 400; ++frame) {
        check_frame(rng, avm, coverage, frame);
    }
    if (std::getenv("NY_PRINT_COVERAGE") != nullptr) {
        coverage.print();
    }
    coverage.check();
    return check_result();
}
