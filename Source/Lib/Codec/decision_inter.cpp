#include "Codec/decision_search.hpp"
#include "Codec/mv_precision_search.hpp"
#include "Common/search_census.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

void nyav2::ModeDecisionScratch::Buffers::sort_inter_candidates() {
    // Equal scores keep the previous pass's order without a stable sort's
    // temporary allocation. Joint refinement can change that order.
    static_assert(decltype(inter_candidates)::capacity() <= std::numeric_limits<uint16_t>::max());
    for (size_t i = 0; i < inter_candidates.size(); ++i) {
        inter_candidates[i].order = static_cast<uint16_t>(i);
    }
    std::ranges::sort(inter_candidates, {}, [](InterCandidate const& c) {
        return std::pair{c.score, c.order};
    });
}

namespace nyav2::decision {

namespace {

[[nodiscard]] RefFrame ref_frame(int8_t const ref) {
    if (ref == tip_frame) {
        return RefFrame::Tip;
    }
    return ref < 0 ? RefFrame::None : inter_ref(ref);
}

[[nodiscard]] bool is_compound(InterChoice const& choice) {
    return choice.refs[1] != no_ref_frame;
}

// Whether the mode codes a DRL index (has_newmv or has_nearmv; skip mode codes one too).
[[nodiscard]] bool has_drl(InterChoice const& choice) {
    switch (choice.mode) {
    case PredictionMode::NearMv:
    case PredictionMode::WarpNewMv:
    case PredictionMode::NewMv:
    case PredictionMode::NearNearMv:
    case PredictionMode::NearNewMv:
    case PredictionMode::NewNearMv:
    case PredictionMode::NewNewMv:
    case PredictionMode::JointNewMv:
        return true;
    default:
        return false;
    }
}

// has_second_drl: a DRL index per list, into each reference's own stack.
[[nodiscard]] bool has_second_drl(InterChoice const& choice) {
    return (choice.mode == PredictionMode::NearNearMv || choice.mode == PredictionMode::NearNewMv)
           && !choice.skip_mode;
}

// Whether a block of `size` may be a wedge compound with this choice's references and mode
// (5.20.7.16): a compound outside skip mode, of a size that carries a wedge.
[[nodiscard]] bool wedge_codable(
    InterFrameTools const& tools,
    InterChoice const& choice,
    BlockSize const size
) {
    return tools.enable_masked_compound && is_compound(choice) && !choice.skip_mode
           && wedge_allowed(size);
}

// Whether the block codes cwp_idx (5.20.7.6): a NEAR_NEARMV average outside skip mode whose
// vectors the decoder does not refine.
[[nodiscard]] bool codes_cwp(InterFrameTools const& tools, InterChoice const& choice) {
    return tools.enable_cwp && is_compound(choice) && !choice.skip_mode && choice.wedge < 0
           && choice.refinemv != RefineMv::On && choice.mode == PredictionMode::NearNearMv;
}

// relative_dist( OrderHint, OrderHints[ ref ] ).
[[nodiscard]] int reference_distance(InterFrameTools const& tools, int8_t const ref) {
    return relative_dist(tools.order_hint, tools.ref_order_hints[static_cast<uint8_t>(ref)]);
}

// read_refinemv (5.20.7.17) without optical flow: whether a block of `size` with this
// choice's references and mode reads use_refinemv, or takes it as 1 (NEAR_NEARMV, which is
// not switchable). The references lie at equal distances on either side of the frame.
[[nodiscard]] bool reads_refinemv(
    InterFrameTools const& tools,
    InterChoice const& choice,
    BlockSize const size
) {
    int const width = block_width(size);
    int const height = block_height(size);
    if (!tools.enable_refinemv || !is_compound(choice) || choice.skip_mode
        || choice.motion != MotionMode::Simple || choice.bawp != BawpChoice::Off
        || choice.mode == PredictionMode::GlobalGlobalMv || std::max(width, height) < 16
        || std::min(width, height) < 8) {
        return false;
    }
    if (tools.switch_frame || reference_scaled(tools, choice.refs[0])
        || reference_scaled(tools, choice.refs[1])) {
        return false;
    }
    int const first = reference_distance(tools, choice.refs[0]);
    return first != 0 && first == -reference_distance(tools, choice.refs[1]);
}

// The weights cwp_idx chooses from for the block's references.
[[nodiscard]] std::array<int8_t, max_cwp_count> const& cwp_weights(
    InterFrameTools const& tools,
    InterChoice const& choice
) {
    return cwp_weighting_factor[static_cast<size_t>(
        same_side(tools, {choice.refs[0], choice.refs[1]})
    )];
}

// Whole samples, rounded to the nearest and half away from zero.
[[nodiscard]] FullpelMv fullpel(Mv const mv) {
    auto const round = [](int32_t v) {
        return v >= 0 ? (v / 8) + static_cast<int32_t>(v % 8 >= 4)
                      : -((-(v / 8)) + static_cast<int32_t>(-(v % 8) >= 4));
    };
    return {.row = round(mv.row), .col = round(mv.col)};
}

// The SATD of source minus prediction (SAD where a side is below 8).
[[nodiscard]] int64_t block_satd(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    KernelTable const& kernels
) {
    int const width = source.width;
    int const height = source.height;
    if (width < 8 || height < 8) {
        return kernels.sad(source, prediction);
    }
    // A strip of 8 rows at a time, the whole tiles of each.
    int const tiles_width = width & ~7;
    constexpr size_t strip_size = 8U * static_cast<size_t>(max_distortion_side);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<Residual, strip_size> strip;
    int64_t sum = 0;
    for (int y = 0; y + 8 <= height; y += 8) {
        ResidualView const residual(strip.data(), tiles_width, tiles_width, 8);
        kernels.compute_residual(
            source.subview(0, y, tiles_width, 8),
            prediction.subview(0, y, tiles_width, 8),
            residual
        );
        sum += kernels.hadamard_satd(residual);
    }
    return sum;
}

[[nodiscard]] std::optional<size_t> joint_list(
    ConstPlaneView source,
    ConstInterPredView first,
    ConstInterPredView second,
    BitDepth depth
) {
    int const shift = inter_rounding(depth, true).post_round;
    int difference = 0;
    int error0 = 0;
    int error1 = 0;
    // Sample one position per 4x4 unit in the list predictions' precision.
    for (int y = 0; y < source.height; y += 4) {
        for (size_t x = 0; std::cmp_less(x, source.width); x += 4) {
            int const sample = int{source.row(y)[x]} << shift;
            int const a = first.row(y)[x];
            int const b = second.row(y)[x];
            difference += std::abs(a - b);
            error0 += std::abs(a - sample);
            error1 += std::abs(b - sample);
        }
    }
    int const count = ((source.width + 3) / 4) * ((source.height + 3) / 4);
    // Skip predictions less than one 8-bit level apart on average, or
    // lists whose errors differ by more than 20% of the smaller error.
    if (difference < (count << (shift + bit_count(depth) - 8))
        || 5 * std::max(error0, error1) > 6 * std::min(error0, error1)) {
        return std::nullopt;
    }
    return error0 <= error1 ? 0 : 1;
}

} // namespace

MvPredBlock SuperblockSearch::prediction_block(
    PartitionBlock const& block,
    std::array<int8_t, 2> refs,
    bool const skip_mode
) const {
    return {
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .size = block.size,
        .ref_frame = {ref_frame(refs[0]), ref_frame(refs[1])},
        .skip_mode = skip_mode,
        .derive_wrl = (sequence_.inter_tools.warp_mv || sequence_.inter_tools.warp_delta)
                      && refs[0] != tip_frame && refs[1] == no_ref_frame
                      && warp_search_size(block.size),
        .tile = mi_tile(tile_),
    };
}

SuperblockSearch::ReferencePrediction SuperblockSearch::reference_prediction(
    PartitionBlock const& block,
    int ref
) const {
    MvPredBlock const target = prediction_block(
        block,
        {static_cast<int8_t>(ref), static_cast<int8_t>(no_ref_frame)},
        false
    );
    return {
        .stack = find_mv_stack(
            target,
            inter_->prediction,
            motion_grid_,
            coding_.motion_field,
            motion_banks()
        ),
        .new_mv_context = new_mv_context(target, inter_->prediction, motion_grid_),
        .warp = inter_->tools.allow_warpmv_mode
                    ? warp_context(target, inter_->prediction, motion_grid_)
                    : WarpContext{},
    };
}

SuperblockSearch::ReferencePrediction SuperblockSearch::skip_prediction(
    PartitionBlock const& block,
    std::array<int8_t, 2> const refs
) const {
    // Skip mode reads only the pair's stack, even for NEAR_NEARMV.
    return {
        .stack = find_mv_stack(
            prediction_block(block, refs, true),
            inter_->prediction,
            motion_grid_,
            coding_.motion_field,
            motion_banks()
        ),
    };
}

SuperblockSearch::ReferencePrediction SuperblockSearch::pair_prediction(
    PartitionBlock const& block,
    std::array<int8_t, 2> const refs,
    ReferencePrediction const& first,
    ReferencePrediction const& second
) const {
    MvPredBlock const target = prediction_block(block, refs, false);
    ReferencePrediction out{
        .stack = find_mv_stack(
            target,
            inter_->prediction,
            motion_grid_,
            coding_.motion_field,
            motion_banks()
        ),
        .new_mv_context = new_mv_context(target, inter_->prediction, motion_grid_),
        .warp = {.found = {first.warp.found[0], second.warp.found[0]}},
        .list_counts = {first.stack.count, second.stack.count},
    };
    for (size_t i = 0; i < out.list_mvs[0].size(); ++i) {
        out.list_mvs[0][i] = first.stack.candidates[i].mv[0];
        out.list_mvs[1][i] = second.stack.candidates[i].mv[0];
    }
    return out;
}

SuperblockSearch::ReferencePrediction SuperblockSearch::choice_prediction(
    PartitionBlock const& block,
    InterChoice const& choice
) const {
    if (!is_compound(choice)) {
        return reference_prediction(block, choice.refs[0]);
    }
    if (choice.skip_mode) {
        return skip_prediction(block, choice.refs);
    }
    return pair_prediction(
        block,
        choice.refs,
        reference_prediction(block, choice.refs[0]),
        reference_prediction(block, choice.refs[1])
    );
}

std::array<int8_t, 2> SuperblockSearch::skip_mode_pair(PartitionBlock const& block) const {
    auto const& npos_buf = inter_context(block.mi_row, block.mi_col, block.size).syntax.npos_buf;
    std::array<int, 2> const refs =
        skip_mode_refs(npos_buf, inter_->skip_mode_frame, inter_->prediction);
    return {static_cast<int8_t>(refs[0]), static_cast<int8_t>(refs[1])};
}

SuperblockSearch::InterContext const& SuperblockSearch::inter_context(
    int mi_row,
    int mi_col,
    BlockSize size
) const {
    if (inter_context_) {
        auto const& b = inter_context_->syntax.block;
        if (b.mi_row == mi_row && b.mi_col == mi_col && b.size == size) {
            return *inter_context_;
        }
    }
    auto const [npos, npos_buf] = nyav2::inter_neighbours(
        mi_row,
        mi_col,
        size,
        sequence_.superblock_size,
        tile_,
        [&](int row, int col) {
            MvRefBlock const* const at = motion_grid_.block_at(row, col);
            // Every position add_neighbor reads is decoded.
            NY_ASSERT(at != nullptr);
            [[assume(at != nullptr)]];
            size_t const cell = grid(row, col);
            return inter_neighbour(
                context_.has(cell, CellFlag::SkipMode),
                context_.has(cell, CellFlag::Skip),
                context_.has(cell, CellFlag::MaskedCompound),
                inter_->tools.frame_precision,
                *at,
                block_filter(false)
            );
        }
    );
    InterContext& ctx = inter_context_.emplace(InterContext{});
    auto& syntax = ctx.syntax;
    syntax.tools = inter_->tools;
    syntax.npos = npos;
    syntax.npos_buf = npos_buf;
    syntax.block = mode_syntax(
        {.size = size, .mi_row = mi_row, .mi_col = mi_col, .chroma = {}},
        {},
        UvPredictionMode::Dc,
        planes_ > 1
    );
    ctx.memo_key = (static_cast<uint64_t>(is_inter_context(syntax)) << 48U)
                   | (static_cast<uint64_t>(skip_mode_context(syntax)) << 52U);
    // Without segmentation or block filter signalling only skip_flag changes
    // between an ordinary candidate's residual and skipped forms.
    auto const& n = npos_buf.entries;
    auto const index = static_cast<size_t>(skip_context({n[0].skip, n[1].skip}, false));
    auto const& cdf = buffers_.frozen->skip_txfm_cdfs[index];
    ctx.skip_delta = symbol_rate(cdf, 1, 2) - symbol_rate(cdf, 0, 2);
    return ctx;
}

InterBlockSyntax SuperblockSearch::inter_frame_syntax(IntraBlockSyntax const& intra) const {
    InterBlockSyntax syntax = inter_context(intra.mi_row, intra.mi_col, intra.size).syntax;
    syntax.block = intra;
    return syntax;
}

InterBlockSyntax SuperblockSearch::inter_block_syntax(
    PartitionBlock const& block,
    InterChoice const& choice,
    bool skip,
    ReferencePrediction const& prediction
) const {
    NY_ASSERT(block.tree_type == TreeType::Shared);
    InterBlockSyntax syntax = inter_context(block.mi_row, block.mi_col, block.size).syntax;
    syntax.block.skip = skip;
    syntax.is_inter = true;
    syntax.skip_mode = choice.skip_mode;
    InterModeSyntax& mode = syntax.inter;
    MvPrecision const precision = choice.precision;
    mode.ref_frames = {choice.refs[0], choice.refs[1]};
    mode.mode = choice.mode;
    mode.motion_mode = choice.motion;
    mode.use_bawp = choice.bawp != BawpChoice::Off;
    mode.use_bawp_chroma = mode.use_bawp && planes_ > 1;
    mode.explicit_bawp = choice.bawp == BawpChoice::Darker || choice.bawp == BawpChoice::Brighter;
    mode.explicit_bawp_scale = choice.bawp == BawpChoice::Brighter ? 1 : 0;
    mode.warp_idx = choice.delta.index;
    if (choice.motion == MotionMode::DeltaWarp && choice.mode == PredictionMode::WarpNewMv) {
        mode.warp_delta = {.high_precision = true, .deltas = choice.delta.steps};
    }
    mode.warp_sample_found = prediction.warp.found;
    mode.warp_mv_count = prediction.warp.count;
    if (choice.intra) {
        mode.motion_mode = MotionMode::InterIntra;
        mode.inter_intra = true;
        mode.interintra_mode = *choice.intra;
        mode.wedge_interintra = choice.intra_wedge >= 0;
        mode.interintra_wedge_index = int{choice.intra_wedge};
        mode.compound_type = mode.wedge_interintra ? CompoundType::Wedge : CompoundType::Intra;
    }
    mode.use_amvd = choice.use_amvd;
    mode.jmvd_scale_mode = choice.jmvd_scale_mode;
    mode.precision = precision;
    bool const second_drl = has_second_drl(choice);
    if (second_drl) {
        mode.ref_mv_idx = {choice.drl[0], choice.drl[1]};
    } else if (has_drl(choice)) {
        mode.ref_mv_idx = {choice.drl[0], 0};
    }
    for (size_t list = 0; list < 2; ++list) {
        if (reads_difference(syntax, static_cast<int>(list))) {
            Mv const pred = second_drl ? prediction.list_mvs[list][choice.drl[list]]
                                       : prediction.stack.candidates[choice.drl[0]].mv[list];
            mode.diffs[list] = mv_difference(choice.mv[list], pred, precision, choice.use_amvd);
        }
    }
    mode.interp_filter = choice.prediction_filter();
    // The value read_refinemv gives; a wedge then clears it (DecidedAgainstRefinemv).
    mode.use_refinemv = choice.refinemv != RefineMv::Off;
    mode.new_mv_context = prediction.new_mv_context;
    if (codes_cwp(inter_->tools, choice)) {
        auto const& weights = cwp_weights(inter_->tools, choice);
        mode.cwp_index = static_cast<int>(std::ranges::find(weights, choice.cwp) - weights.begin());
    }
    if (choice.wedge >= 0) {
        mode.comp_group_idx = 1;
        mode.compound_type = CompoundType::Wedge;
        mode.wedge_index = int{choice.wedge};
        mode.wedge_sign = choice.wedge_sign;
    }
    return syntax;
}

InterChoice SuperblockSearch::codable_choice(
    InterChoice choice,
    ReferencePrediction const& prediction,
    BlockSize const size
) const {
    choice.precision = std::min(choice.precision, inter_->tools.frame_precision);
    if (choice.refs[0] == tip_frame) {
        choice.filter = InterpFilter::EightTapSharp;
    } else if (choice.skip_mode || inter_->tools.interpolation_filter) {
        choice.filter = block_filter(choice.skip_mode);
    }
    if (choice.use_amvd || choice.mode == PredictionMode::JointNewMv
        || (inter_->tools.enable_mvd_sign_derive && choice.precision < MvPrecision::QuarterPel)) {
        settle_differences(choice, prediction);
    } else {
        choice = codable_vectors(choice, prediction);
    }
    if (!has_newmv(choice.mode)) {
        choice.precision = inter_->tools.frame_precision;
    }
    InterFrameTools const& tools = inter_->tools;
    // A wedge stays with any compound outside skip mode; the block's size, which does not
    // change, allowed it when the search made the candidate.
    if (!tools.enable_masked_compound || !is_compound(choice) || choice.skip_mode) {
        choice.wedge = -1;
    }
    if (choice.wedge < 0) {
        choice.wedge_sign = false;
    }
    // use_refinemv: NEAR_NEARMV reads it as 1 and a wedge then declines it; the other modes
    // code it, and coded 1 they code no mask, so a wedge there means it was coded 0.
    bool const reads = reads_refinemv(tools, choice, size);
    if (reads && choice.mode == PredictionMode::NearNearMv) {
        choice.refinemv = choice.wedge >= 0 ? RefineMv::Declined : RefineMv::On;
    } else if (reads && choice.wedge < 0 && choice.refinemv != RefineMv::Off) {
        choice.refinemv = RefineMv::On;
    } else {
        choice.refinemv = RefineMv::Off;
    }
    // The weight: skip mode takes its predictor's, NEAR_NEARMV codes one of its pair's.
    if (tools.enable_cwp && is_compound(choice) && choice.skip_mode) {
        choice.cwp = static_cast<int8_t>(prediction.stack.candidates[choice.drl[0]].cwp_idx);
    } else if (
        !codes_cwp(tools, choice) || !std::ranges::contains(cwp_weights(tools, choice), choice.cwp)
    ) {
        choice.cwp = cwp_equal;
    }
    return choice;
}

InterChoice SuperblockSearch::codable_vectors(
    InterChoice choice,
    ReferencePrediction const& prediction
) const {
    MvStack const& stack = prediction.stack;
    MvPrecision const precision = choice.precision;
    // The last index the syntax can code into a stack of `count` entries.
    auto const last = [&](int const count) {
        return std::max(0, std::min(count, inter_->tools.max_drl_bits + 1) - 1);
    };
    auto const clamp_drl = [&](size_t const list, int const count) {
        choice.drl[list] = static_cast<uint8_t>(std::min<int>(choice.drl[list], last(count)));
    };
    // A NEW list's vector as the syntax codes it around `pred`, or none.
    auto const new_mv = [&](Mv const mv, Mv const pred) -> std::optional<Mv> {
        return rounded_new_mv(mv, pred, precision);
    };
    if (!is_compound(choice)) {
        NY_ASSERT(stack.count >= 1);
        choice.drl[1] = 0;
        clamp_drl(0, stack.count);
        if (choice.mode == PredictionMode::WarpMv) {
            choice.drl = {};
            return choice;
        }
        if (choice.mode == PredictionMode::GlobalMv) {
            choice.drl[0] = 0;
            choice.mv[0] = stack.global_mvs[0];
            return choice;
        }
        Mv const pred = stack.candidates[choice.drl[0]].mv[0];
        if (choice.mode == PredictionMode::NewMv || choice.mode == PredictionMode::WarpNewMv) {
            std::optional<Mv> const mv = new_mv(choice.mv[0], pred);
            if (mv && *mv != new_mv_predictor(pred, precision)) {
                choice.mv[0] = *mv;
                return choice;
            }
        }
        choice.delta = {};
        choice.motion = MotionMode::Simple;
        choice.mode = PredictionMode::NearMv;
        choice.mv[0] = pred;
        return choice;
    }
    // Compound modes; skip mode is NEAR_NEARMV from the pair's own stack.
    switch (choice.mode) {
    case PredictionMode::GlobalGlobalMv:
        choice.drl = {0, 0};
        choice.mv = stack.global_mvs;
        return choice;
    case PredictionMode::NewNewMv:
    case PredictionMode::NewNearMv: {
        clamp_drl(0, stack.count);
        choice.drl[1] = 0;
        std::array<Mv, 2> const& pred = stack.candidates[choice.drl[0]].mv;
        std::optional<Mv> const first = new_mv(choice.mv[0], pred[0]);
        std::optional<Mv> const second = choice.mode == PredictionMode::NewNewMv
                                             ? new_mv(choice.mv[1], pred[1])
                                             : std::optional<Mv>(pred[1]);
        if (first && second) {
            choice.mv = {*first, *second};
            return choice;
        }
        break;
    }
    case PredictionMode::NearNewMv: {
        clamp_drl(0, prediction.list_counts[0]);
        clamp_drl(1, prediction.list_counts[1]);
        if (std::optional<Mv> const second =
                new_mv(choice.mv[1], prediction.list_mvs[1][choice.drl[1]])) {
            choice.mv = {prediction.list_mvs[0][choice.drl[0]], *second};
            return choice;
        }
        break;
    }
    default:
        NY_ASSERT(choice.mode == PredictionMode::NearNearMv);
        if (choice.skip_mode) {
            clamp_drl(0, stack.count);
            choice.drl[1] = 0;
            choice.mv = stack.candidates[choice.drl[0]].mv;
            return choice;
        }
        clamp_drl(0, prediction.list_counts[0]);
        clamp_drl(1, prediction.list_counts[1]);
        choice.mv = {
            prediction.list_mvs[0][choice.drl[0]],
            prediction.list_mvs[1][choice.drl[1]],
        };
        return choice;
    }
    // A difference the syntax cannot code: the pair's first predictors.
    choice.mode = PredictionMode::NearNearMv;
    choice.drl = {0, 0};
    choice.mv = {prediction.list_mvs[0][0], prediction.list_mvs[1][0]};
    return choice;
}

Rate SuperblockSearch::inter_mode_info_rate(InterBlockSyntax const& syntax) {
    Rate const estimate = rates_.inter_frame_mode_info(syntax);
    if (final_) {
        account(estimate, buffers_.counter.inter_frame_mode_info(running(), syntax), [&] {
            return buffers_.exact.inter_frame_mode_info(syntax);
        });
    }
    return estimate;
}

ConstInterPredView SuperblockSearch::luma_list_prediction(
    PartitionBlock const& block,
    int8_t const ref,
    Mv const mv,
    InterpFilter const filter,
    size_t const list
) {
    int const width = block_width(block.size);
    int const height = block_height(block.size);
    using Scratch = ModeDecisionScratch::Buffers;
    Scratch::ListKey const wanted{.mv = mv, .ref = ref, .filter = filter};
    auto& keys = buffers_.list_keys;
    size_t const samples = static_cast<size_t>(width) * static_cast<size_t>(height);
    auto const slot = static_cast<size_t>(std::ranges::find(keys, wanted) - keys.begin());
    bool const known = slot < keys.size();
    InterPred* data = buffers_.compound_prediction[list].data();
    if (known) {
        data = buffers_.list_predictions.data() + (slot * Scratch::list_slot_samples);
    } else if (keys.size() < Scratch::list_slots && samples <= Scratch::list_slot_samples) {
        data = buffers_.list_predictions.data() + (keys.size() * Scratch::list_slot_samples);
        keys.push_back(wanted);
    }
    InterPredView const view(data, width, width, height);
    if (!known) {
        Picture const& reference = picture_.references[static_cast<uint8_t>(ref)]->reconstruction();
        predict_inter_compound(
            reference.coded_plane(0),
            inter_position(block.mi_col * 4, block.mi_row * 4, mv, MvUnit::EighthLuma, {}),
            filter,
            view,
            sequence_.bit_depth,
            convolve_kernels(*sequence_.kernels, buffers_.inter.get())
        );
    }
    return view;
}

void SuperblockSearch::predict_inter_block(
    PartitionBlock const& block,
    InterChoice const& choice,
    int planes
) {
    if (choice.refinemv == RefineMv::On) {
        predict_refined_block(block, choice, planes);
        return;
    }
    if (choice.refs[0] == tip_frame) {
        predict_tip_block(block, choice, planes);
        return;
    }
    auto& keys = buffers_.single_keys;
    if (prediction_stage_ != PredictionStage::Replay && !is_compound(choice)
        && choice.motion == MotionMode::Simple && choice.bawp == BawpChoice::Off && !choice.intra
        && (choice.mode != PredictionMode::GlobalMv
            || !inter_->tools.global_motion[static_cast<uint8_t>(choice.refs[0])])) {
        using Scratch = ModeDecisionScratch::Buffers;
        Scratch::ListKey const key{
            .mv = choice.mv[0],
            .ref = choice.refs[0],
            .filter = choice.prediction_filter(),
        };
        size_t const samples = area(block_width(block.size), block_height(block.size));
        auto* const luma = buffers_.inter_prediction[0].data();
        auto const slot = [&](size_t i) {
            return buffers_.single_predictions.data() + (i * Scratch::list_slot_samples);
        };
        if (prediction_stage_ == PredictionStage::Rank && keys.size() < Scratch::single_slots
            && samples <= Scratch::list_slot_samples) {
            predict_inter_planes(block, choice, 0, planes);
            std::copy_n(luma, samples, slot(keys.size()));
            keys.push_back(key);
            return;
        }
        auto const match = std::ranges::find(keys, key);
        if (match != keys.end()) {
            std::copy_n(slot(static_cast<size_t>(match - keys.begin())), samples, luma);
            if (planes > 1) {
                predict_inter_planes(block, choice, 1, planes);
            }
            return;
        }
    }
    predict_inter_planes(block, choice, 0, planes);
}

void SuperblockSearch::predict_inter_planes(
    PartitionBlock const& block,
    InterChoice const& choice,
    int begin,
    int end
) {
    NY_ASSERT(begin == 0 || choice.bawp == BawpChoice::Off);
    InterpFilter const filter = choice.prediction_filter();
    bool const compound = is_compound(choice);
    int luma_alpha = 256;
    ConstMaskView mask;
    if (choice.wedge >= 0) {
        int const width = block_width(block.size);
        MaskView const weights(buffers_.wedge_mask.data(), width, width, block_height(block.size));
        wedge_mask(block.size, choice.wedge, choice.wedge_sign ? 1 : 0, weights);
        mask = weights;
    }
    for (int plane = begin; plane < end; ++plane) {
        int const sx = ss_x(plane);
        int const sy = ss_y(plane);
        // The whole block, as the decoder predicts it: the filter of a side of 4 differs.
        int const width = block_width(block.size) >> sx;
        int const height = block_height(block.size) >> sy;
        PlaneView const
            dst(buffers_.inter_prediction[static_cast<size_t>(plane)].data(), width, width, height);
        std::array<ConstInterPredView, 2> lists{};
        for (size_t list = 0; list < (compound ? 2U : 1U); ++list) {
            if (compound && plane == 0) {
                lists[list] =
                    luma_list_prediction(block, choice.refs[list], choice.mv[list], filter, list);
                continue;
            }
            Picture const& reference =
                picture_.references[static_cast<uint8_t>(choice.refs[list])]->reconstruction();
            auto const ref = static_cast<uint8_t>(choice.refs[list]);
            bool const global =
                choice.mode == PredictionMode::GlobalMv && inter_->tools.global_motion[ref];
            if (global || choice.motion >= MotionMode::LocalWarp) {
                InterPredView const
                    view(buffers_.compound_prediction[list].data(), width, width, height);
                predict_warp(
                    reference.coded_plane(plane),
                    global ? inter_->prediction.gm_params[ref] : choice.model,
                    {
                        .pred = view,
                        .x = (block.mi_col >> sx) * 4,
                        .y = (block.mi_row >> sy) * 4,
                        .sub = {.x = sx, .y = sy},
                    },
                    dst,
                    sequence_.bit_depth,
                    warp_kernels(*sequence_.kernels)
                );
                continue;
            }
            InterPosition const position = inter_position(
                (block.mi_col >> sx) * 4,
                (block.mi_row >> sy) * 4,
                choice.mv[list],
                MvUnit::EighthLuma,
                {.x = sx, .y = sy}
            );
            if (!compound) {
                predict_inter(
                    reference.coded_plane(plane),
                    position,
                    filter,
                    dst,
                    sequence_.bit_depth,
                    convolve_kernels(*sequence_.kernels, buffers_.inter.get())
                );
                if (choice.bawp != BawpChoice::Off) {
                    auto const model = illumination_model(
                        std::as_const(*picture_.reconstruction).coded_plane(plane),
                        reference.coded_plane(plane),
                        illumination_block(block, choice.mv[0], plane),
                        {
                            .choice = choice.bawp,
                            .mode = choice.mode,
                            .distance = std::abs(inter_->prediction.frame_distance[ref]),
                            .luma_alpha = luma_alpha,
                        }
                    );
                    if (plane == 0) {
                        luma_alpha = model.alpha;
                    }
                    sequence_.kernels->apply_bawp(dst, model, sequence_.bit_depth);
                }
            } else {
                InterPredView const
                    view(buffers_.compound_prediction[list].data(), width, width, height);
                predict_inter_compound(
                    reference.coded_plane(plane),
                    position,
                    filter,
                    view,
                    sequence_.bit_depth,
                    convolve_kernels(*sequence_.kernels, buffers_.inter.get())
                );
                lists[list] = view;
            }
        }
        if (choice.intra) {
            blend_intra_prediction(block, choice, plane, dst);
        } else if (compound && choice.wedge >= 0) {
            sequence_.kernels->blend_compound(
                dst,
                lists[0],
                lists[1],
                mask,
                {.x = sx, .y = sy},
                sequence_.bit_depth
            );
        } else if (compound) {
            sequence_.kernels
                ->compound_average(lists[0], lists[1], choice.cwp, dst, sequence_.bit_depth);
        }
    }
}

void SuperblockSearch::predict_refined_block(
    PartitionBlock const& block,
    InterChoice const& choice,
    int const planes
) {
#ifdef NYAV2_SEARCH_CENSUS
    size_t const stage = final_ ? size_t{3} : std::to_underlying(prediction_stage_);
    CompoundSearch const key{
        .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
        .refs = choice.refs,
        .mvs = choice.mv,
        .keep_centre = choice.mode == PredictionMode::NearNearMv,
    };
    census<"refine_search">(stage);
    census<"refine_tiles">(
        stage,
        ((block_width(block.size) + 15) / 16) * ((block_height(block.size) + 15) / 16)
    );
    census<"refine_switchable">(stage, !key.keep_centre);
    if (std::ranges::contains(refined_searches_, key)) {
        census<"refine_repeat">(stage);
    } else {
        refined_searches_.push_back(key);
    }
#endif
    if (!buffers_.refined_mvs) {
        buffers_.refined_mvs = std::make_unique<RefinedMvs>();
        buffers_.refinement_memo = std::make_unique<RefinemvMemo>();
    }
    InterFrameTools const& tools = inter_->tools;
    std::array<Picture const*, 2> const references{
        &picture_.references[static_cast<uint8_t>(choice.refs[0])]->reconstruction(),
        &picture_.references[static_cast<uint8_t>(choice.refs[1])]->reconstruction(),
    };
    for (int plane = 0; plane < planes; ++plane) {
        int const sx = ss_x(plane);
        int const sy = ss_y(plane);
        int const width = block_width(block.size) >> sx;
        int const height = block_height(block.size) >> sy;
        RefinedCompoundBlock const refined{
            .x = (block.mi_col >> sx) * 4,
            .y = (block.mi_row >> sy) * 4,
            .width = width,
            .height = height,
            .chroma = plane > 0,
            .sub = {.x = sx, .y = sy},
            .mvs = choice.mv,
            .references = {references[0]->coded_plane(plane), references[1]->coded_plane(plane)},
            .distances =
                {
                    reference_distance(tools, choice.refs[0]),
                    reference_distance(tools, choice.refs[1]),
                },
            .optflow = false,
            .refinemv = true,
            // is_switchable_refinemv: only a block that could have coded 0 must move.
            .keep_centre = choice.mode == PredictionMode::NearNearMv,
            .depth = sequence_.bit_depth,
            .kernels = refinement_kernels(*sequence_.kernels, buffers_.inter.get()),
            .memo = buffers_.refinement_memo.get(),
        };
        std::array<InterPredView, 2> const lists{
            InterPredView(buffers_.compound_prediction[0].data(), width, width, height),
            InterPredView(buffers_.compound_prediction[1].data(), width, width, height),
        };
        predict_refined_compound(refined, *buffers_.refined_mvs, lists[0], lists[1]);
        PlaneView const
            dst(buffers_.inter_prediction[static_cast<size_t>(plane)].data(), width, width, height);
        sequence_.kernels
            ->compound_average(lists[0], lists[1], cwp_equal, dst, sequence_.bit_depth);
    }
}

ConstPlaneView SuperblockSearch::inter_prediction(PartitionBlock const& block, int plane) const {
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, plane);
    return {
        buffers_.inter_prediction[static_cast<size_t>(plane)].data(),
        block_width(block.size) >> ss_x(plane),
        area.width,
        area.height,
    };
}

int64_t SuperblockSearch::inter_luma_satd(PartitionBlock const& block) const {
    ConstPlaneView const prediction = inter_prediction(block, 0);
    ConstPlaneView const source =
        std::as_const(picture_.source)
            .coded_plane(0)
            .subview(block.mi_col * 4, block.mi_row * 4, prediction.width, prediction.height);
    return block_satd(source, prediction, *sequence_.kernels);
}

int64_t SuperblockSearch::inter_skip_sse(PartitionBlock const& block, int begin, int end) const {
    int64_t sse = 0;
    for (int plane = begin; plane < end; ++plane) {
        ConstPlaneView const prediction = inter_prediction(block, plane);
        sse += sequence_.kernels->sse(
            prediction,
            std::as_const(picture_.source)
                .coded_plane(plane)
                .subview(
                    (block.mi_col * 4) >> ss_x(plane),
                    (block.mi_row * 4) >> ss_y(plane),
                    prediction.width,
                    prediction.height
                )
        );
    }
    return sse;
}

int64_t SuperblockSearch::code_inter_skip(PartitionBlock const& block) {
    write_inter_skip(block);
    return inter_skip_sse(block, 0, block.tree_type == TreeType::Luma ? 1 : planes_);
}

void SuperblockSearch::write_inter_skip(
    PartitionBlock const& block,
    std::span<Sample const> saved
) {
    int const planes = block.tree_type == TreeType::Luma ? 1 : planes_;
    for (int plane = 0; plane < planes; ++plane) {
        auto const p = static_cast<size_t>(plane);
        ConstPlaneView prediction = inter_prediction(block, plane);
        if (!saved.empty()) {
            prediction.data = saved.data();
            prediction.stride = prediction.width;
            saved = saved.subspan(area(prediction.width, prediction.height));
        }
        PlaneView const recon = picture_.reconstruction->coded_plane(plane);
        int const x = (block.mi_col * 4) >> ss_x(plane);
        int const y = (block.mi_row * 4) >> ss_y(plane);
        for (int r = 0; r < prediction.height; ++r) {
            std::ranges::copy(prediction.row(r), recon.row(y + r).begin() + x);
        }
        // reset_block_context: the coefficient contexts over the block's columns and rows.
        auto const sx = static_cast<unsigned>(ss_x(plane));
        auto const sy = static_cast<unsigned>(ss_y(plane));
        auto const col = static_cast<unsigned>(block.mi_col);
        auto const row = static_cast<unsigned>(block.mi_row);
        auto const w4 = static_cast<unsigned>(block_width_mi(block.size));
        auto const h4 = static_cast<unsigned>(block_height_mi(block.size));
        auto const root_col = static_cast<unsigned>(root_.mi_col) >> sx;
        auto const root_row = static_cast<unsigned>(root_.mi_row) >> sy;
        std::fill(
            context_.above_coefficients[p].begin() + ((col >> sx) - root_col),
            context_.above_coefficients[p].begin() + (((col + w4) >> sx) - root_col),
            uint8_t{0}
        );
        std::fill(
            context_.left_coefficients[p].begin() + ((row >> sy) - root_row),
            context_.left_coefficients[p].begin() + (((row + h4) >> sy) - root_row),
            uint8_t{0}
        );
    }
    if (final_) {
        // A skipped block's transform blocks are its largest, with nothing coded.
        for_each_tx_block(
            partition_picture_,
            block,
            TxPartition::None,
            [&](TxBlockPlace const& place) {
                if (place.plane < planes) {
                    record_filter_tx(sequence_, coding_.filters.facts, place, 0);
                }
            }
        );
    }
}

SuperblockSearch::InterOutcome SuperblockSearch::code_inter_residual(
    PartitionBlock const& block,
    BlockFeatures const& features,
    Rate mode_rate,
    RdCost bound,
    LeafDecision& leaf,
    InterPass pass
) {
    bool const fixed = pass == InterPass::Fixed;
    InterOutcome luma_out;
    TxType first_coded = TxType::DctDct;
    if (fixed || inter_tx_ == InterTx::Dct) {
        Rate const rate = mode_rate + tx_size_rate(tx_syntax(block.size, leaf.tx_partition));
        RdCost const header = cost(rate, 0);
        if (header >= bound) {
            return {};
        }
        LumaOutcome const luma = code_luma_blocks(
            block,
            features,
            LumaMode{},
            leaf.tx_partition,
            fixed ? &leaf.luma_tx : nullptr,
            fixed ? infeasible_cost : bound - header
        );
        if (luma.cost >= infeasible_cost) {
            return {};
        }
        if (!fixed) {
            leaf.luma_tx = luma.tx;
        }
        luma_out = {.cost = header + luma.cost, .has_coefficients = luma.has_coefficients};
        first_coded = luma.tx.first_coded;
    } else {
        BestState saved;
        LumaChoice const luma =
            search_luma_mode(block, features, LumaMode{}, mode_rate, bound, saved);
        if (luma.cost >= infeasible_cost) {
            return {};
        }
        take_best(saved);
        leaf.tx_partition = luma.partition;
        leaf.luma_tx = luma.tx;
        luma_out = {.cost = luma.cost, .has_coefficients = luma.has_coefficients};
        first_coded = luma.tx.first_coded;
    }
    if (planes_ == 1) {
        return luma_out;
    }
    if (pass == InterPass::TrialLumaOnly) {
        predict_inter_planes(block, leaf.inter, 1, planes_);
    }
    std::optional<uint8_t> trellis;
    if (fixed) {
        trellis = leaf.chroma_trellis;
    }
    ChromaOutcome const chroma = code_chroma_blocks(
        block,
        LumaMode{},
        {.luma_type = first_coded},
        fixed ? infeasible_cost : bound - luma_out.cost,
        trellis
    );
    if (chroma.cost >= infeasible_cost) {
        return {};
    }
    leaf.chroma_trellis = chroma.trellis;
    return {
        .cost = luma_out.cost + chroma.cost,
        .has_coefficients = luma_out.has_coefficients || chroma.has_coefficients,
    };
}

SuperblockSearch::InterOutcome SuperblockSearch::code_inter(
    PartitionBlock const& block,
    BlockFeatures const& features,
    ReferencePrediction const& prediction,
    LeafDecision& leaf,
    RdCost bound,
    InterPass pass
) {
    Rate const mode_rate = inter_candidate_rate(block, leaf, prediction);
    inter_block_ = true;
    InterOutcome out;
    if (leaf.skip) {
        leaf.tx_partition = TxPartition::None;
        if (leaf.skip_offset >= 0) {
            write_inter_skip(
                block,
                buffers_.skip_samples.from(static_cast<size_t>(leaf.skip_offset))
            );
            out.cost = cost(mode_rate, leaf.skip_sse);
        } else {
            out.cost = cost(mode_rate, code_inter_skip(block));
        }
    } else {
        out = code_inter_residual(block, features, mode_rate, bound, leaf, pass);
    }
    inter_block_ = false;
    if (out.cost >= bound) {
        return {};
    }
    finish_block(block, leaf);
    return out;
}

void SuperblockSearch::estimate_motion() {
    if (picture_.features.motion_search_level == 0) {
        buffers_.motion.clear();
        return;
    }
    MotionEstimationPlan plan =
        motion_estimation_plan(picture_.features, picture_.source_pyramid.levels());
    PlaneRect const rect = sequence_.superblock_rect(0, sb_row_, sb_col_);
    int const evidence = picture_.features.partition_evidence;
    plan.rectangles =
        evidence != 0 && picture_.features.rect_partition_level != 0
        && (evidence == 1 || !picture_.tpl.analysed || has_motion_boundary(picture_.tpl, rect));
    plan.depth = sequence_.bit_depth;
    // The nearest references first.
    MvPredFrame const& frame = inter_->prediction;
    auto const distance = [&](int ref) {
        return std::abs(frame.frame_distance[static_cast<size_t>(ref)]);
    };
    std::inplace_vector<int, refs_per_frame> order;
    for (int ref = 0; ref < inter_->tools.num_total_refs; ++ref) {
        order.insert(std::ranges::upper_bound(order, distance(ref), {}, distance), ref);
    }
    std::inplace_vector<MotionReference, refs_per_frame> references;
    for (int const ref : order) {
        if (std::cmp_greater_equal(references.size(), plan.references)) {
            break;
        }
        ReferenceEntry const& entry = *picture_.references[static_cast<size_t>(ref)];
        SearchPlane const plane = search_plane(entry.reconstruction(), 0);
        references.push_back({
            .ref = ref,
            .plane = plane,
            .pyramid = entry.reconstruction_pyramid().planes(plane),
            .seed = picture_.features.temporal_reuse != 0
                        ? picture_.scroll[static_cast<size_t>(ref)]
                        : FullpelMv{},
            .history = picture_.features.temporal_reuse >= 2 && !picture_.scene_cut
                           ? &entry.skip_history
                           : nullptr,
            .global = picture_.features.temporal_reuse != 0 && !picture_.scene_cut
                              && inter_->tools.global_motion[static_cast<size_t>(ref)]
                          ? &frame.gm_params[static_cast<size_t>(ref)]
                          : nullptr,
        });
    }
    Picture const& source = picture_.source;
    std::inplace_vector<SearchPlane, max_pyramid_levels> const source_planes =
        picture_.source_pyramid.planes(search_plane(source, 0));
    buffers_.motion.estimate(
        rect,
        source.coded_plane(0),
        source_planes,
        references,
        plan,
        motion_kernels(*sequence_.kernels)
    );
}

Mv SuperblockSearch::search_vector(
    SearchBlock const& target,
    int const ref,
    Mv const pred,
    VectorSearch const& search
) {
    SearchPlane const plane =
        search_plane(picture_.references[static_cast<size_t>(ref)]->reconstruction(), 0);
    MvPrecision const precision = inter_->tools.frame_precision;
    int64_t const multiplier = motion_multiplier_ * search.rate_scale;
    // SAD + sqrt(lambda) * the difference's rate, as the prediction-cost stage weighs SATD,
    // with the picture's motion factor.
    Mv const base = new_mv_predictor(pred, precision);
    auto const mv_cost = [&](Mv const mv) -> MotionCost {
        census<"mv_points">();
        Mv const diff{.row = mv.row - base.row, .col = mv.col - base.col};
        Rate const rate = mv_rates_->rate(diff);
        return static_cast<MotionCost>(((int64_t{rate.value} * multiplier) >> rate_shift) >> 8);
    };
    MotionSearchKernels const kernels = motion_kernels(*sequence_.kernels);
    census<"mv_search">();
    FullpelMatch const coarse = pattern_search(
        target,
        plane,
        {
            .starts = search.starts,
            .pattern = diamond_pattern,
            .steps = search.steps,
            .max_moves = 4,
        },
        mv_cost,
        kernels
    );
    if (precision <= MvPrecision::OnePel) {
        return to_mv(coarse.mv);
    }
    std::inplace_vector<Mv, 2> subpel_starts{to_mv(coarse.mv)};
    if (search.subpel_start != to_mv(coarse.mv)) {
        subpel_starts.push_back(search.subpel_start);
    }
    SubpelRefinement const refinement = subpel_refinement(picture_.features);
    SubpelMatch const fine = subpel_search(
        target,
        plane,
        {
            .starts = subpel_starts,
            .pattern = square_pattern,
            .precision = precision,
            .max_moves = refinement.max_moves,
            .filter = picture_.frame.inter.interpolation_filter,
            .shape = refinement.shape,
            .memo = search.memo,
        },
        sequence_.bit_depth,
        each_mv_cost(mv_cost),
        kernels
    );
    census<"mv_changed">(0, fine.mv != to_mv(coarse.mv));
    return fine.mv;
}

Mv SuperblockSearch::search_new_mv(
    PartitionBlock const& block,
    int ref,
    Mv pred,
    std::span<FullpelMv const> centres,
    SubpelMemo* const memo
) {
    ConstPlaneView const source = std::as_const(picture_.source).coded_plane(0);
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
    SearchBlock const target{
        .source = source.subview(area.x, area.y, area.width, area.height),
        .x = area.x,
        .y = area.y,
    };
    std::inplace_vector<FullpelMv, max_motion_centres + 2> starts{fullpel(pred)};
    for (FullpelMv const centre : centres) {
        if (std::ranges::find(starts, centre) == starts.end()) {
            starts.push_back(centre);
        }
    }
    FullpelMv const scroll = picture_.scroll[static_cast<size_t>(ref)];
    // The sequence header may have disabled screen tools since lookahead.
    if ((picture_.screen_content || picture_.features.temporal_reuse != 0) && scroll != FullpelMv{}
        && std::ranges::find(starts, scroll) == starts.end()) {
        starts.push_back(scroll);
    }
    constexpr std::array<int, 5> steps{16, 8, 4, 2, 1};
    int const radius = std::max<int>(1, picture_.features.motion_search_radius);
    size_t first = 0;
    while (first + 1 < steps.size() && steps[first] > radius) {
        ++first;
    }
    return search_vector(
        target,
        ref,
        pred,
        {
            .starts = starts,
            .steps = std::span{steps}.subspan(first),
            .subpel_start = pred,
            .memo = memo,
        }
    );
}

// For one block and filter. Equal starts with different DRL predictors can
// give different results because search_vector charges for the difference.
struct SuperblockSearch::JointSearch {
    struct Key {
        int8_t ref;
        int8_t fixed;
        Mv start;
        Mv other;
        Mv pred;

        friend bool operator==(Key const&, Key const&) = default;
    };

    struct Result {
        Key key;
        Mv mv;
    };

    std::inplace_vector<Result, 8> results;
    int8_t target_ref = no_ref_frame;
    Mv target_mv{};
    SearchBlock target;
};

Mv SuperblockSearch::search_joint_mv(
    PartitionBlock const& block,
    JointSearch& search,
    InterChoice const& choice,
    size_t const list,
    Mv const pred
) {
    size_t const other_list = 1 - list;
    JointSearch::Key const key{
        .ref = choice.refs[list],
        .fixed = choice.refs[other_list],
        .start = choice.mv[list],
        .other = choice.mv[other_list],
        .pred = pred,
    };
    auto& results = search.results;
    auto const found = std::ranges::find(results, key, &JointSearch::Result::key);
    if (found != results.end()) {
        census<"joint_vector_hit">();
        return found->mv;
    }
    census<"joint_vectors">();
    if (search.target_ref != key.fixed || search.target_mv != key.other) {
        census<"joint_target">();
        ConstInterPredView const other =
            luma_list_prediction(block, key.fixed, key.other, block_filter(false), other_list);
        PlaneRect const area =
            plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
        // The other reference's prediction as samples: its average with itself.
        PlaneView const
            rounded(buffers_.inter_prediction[0].data(), other.width, other.width, other.height);
        sequence_.kernels->compound_average(other, other, cwp_equal, rounded, sequence_.bit_depth);
        // The source this reference would have to predict for the average of the two to equal the
        // source: 2 * source - other (VVenC's bi-prediction refinement). Clipping it to the sample
        // range changes the SAD of every prediction by the same amount, so not the best vector.
        ConstPlaneView const source = std::as_const(picture_.source).coded_plane(0);
        int const max = max_sample(sequence_.bit_depth);
        PlaneView const wanted(buffers_.joint_target.data(), area.width, area.width, area.height);
        for (int y = 0; y < area.height; ++y) {
            std::span<Sample const> const src =
                source.row(area.y + y).subspan(static_cast<size_t>(area.x));
            std::span<Sample const> const fixed = std::as_const(rounded).row(y);
            std::span<Sample> const out = wanted.row(y);
            for (size_t x = 0; x < out.size(); ++x) {
                out[x] = static_cast<Sample>(std::clamp((2 * int{src[x]}) - int{fixed[x]}, 0, max));
            }
        }
        search.target = {.source = wanted, .x = area.x, .y = area.y};
        search.target_ref = key.fixed;
        search.target_mv = key.other;
    }
    std::array<FullpelMv, 1> const starts{fullpel(key.start)};
    constexpr std::array<int, 2> steps{2, 1};
    // The SAD against the wanted source is twice the error of the average.
    Mv const mv = search_vector(
        search.target,
        key.ref,
        pred,
        {.starts = starts, .steps = steps, .subpel_start = key.start, .rate_scale = 2}
    );
    if (results.size() < decltype(search.results)::capacity()) {
        results.push_back({.key = key, .mv = mv});
    }
    return mv;
}

InterFeatures SuperblockSearch::reference_features(
    PartitionBlock const& block,
    BlockFeatures const& features
) const {
    InterFeatures out{.block = features, .references = {}};
    MvPredFrame const& frame = inter_->prediction;
    for (int ref = 0; ref < inter_->tools.num_total_refs; ++ref) {
        InterReference reference{
            .ref = static_cast<uint8_t>(ref),
            .distance = frame.frame_distance[static_cast<size_t>(ref)],
        };
        if (std::optional<MotionEstimate> const estimate = motion_estimate(block, ref)) {
            reference.searched = true;
            reference.centre = to_mv(estimate->match.mv);
            reference.sad = static_cast<uint32_t>(
                std::min<MotionCost>(estimate->match.cost, std::numeric_limits<uint32_t>::max())
            );
            if (picture_.features.temporal_reuse != 0 && !picture_.scene_cut) {
                auto const& history = picture_.references[static_cast<size_t>(ref)]->skip_history;
                reference.stable = history.stable(
                    {
                        .x = block.mi_col * 4,
                        .y = block.mi_row * 4,
                        .width = block_width(block.size),
                        .height = block_height(block.size),
                    },
                    reference.centre,
                    reference.sad,
                    sequence_.bit_depth
                );
            }
        }
        out.references.push_back(reference);
    }
    return out;
}

std::optional<MotionEstimate> SuperblockSearch::motion_estimate(
    PartitionBlock const& block,
    int ref
) const {
    int const x = block.mi_col * 4;
    int const y = block.mi_row * 4;
    int const w = block_width(block.size);
    int const h = block_height(block.size);
    auto estimate = buffers_.motion.find(ref, x, y, w, h);
    if (estimate && w != h && buffers_.motion.has_rectangles()) {
        if (auto const match = buffers_.motion.find_rectangle(ref, x, y, w, h)) {
            estimate->match = *match;
        }
    }
    return estimate;
}

void SuperblockSearch::add_inter_candidate(
    BlockSize const size,
    InterChoice const& choice,
    size_t const prediction
) {
    InterChoice const codable =
        codable_choice(choice, buffers_.inter_predictions[prediction], size);
    auto& candidates = buffers_.inter_candidates;
    bool const known = std::ranges::any_of(candidates, [&](InterCandidate const& c) {
        return c.choice == codable;
    });
    if (!known) {
        candidates.push_back({.choice = codable, .prediction = prediction});
    }
}

Mv SuperblockSearch::add_reference_candidates(
    PartitionBlock const& block,
    MotionFeatures motion,
    int predictors
) {
    int const ref = motion.reference.ref;
    auto const slot = static_cast<size_t>(ref);
    ReferencePrediction const& prediction = buffers_.inter_predictions[slot];
    int const entries = std::min(prediction.stack.count, inter_->tools.max_drl_bits + 1);
    int const drls = std::max(1, std::min(entries, predictors));
    std::array<int8_t, 2> const single{
        static_cast<int8_t>(ref),
        static_cast<int8_t>(no_ref_frame),
    };
    for (int drl = 0; drl < drls; ++drl) {
        add_inter_candidate(
            block.size,
            {.refs = single, .mode = PredictionMode::NearMv, .drl = {static_cast<uint8_t>(drl), 0}},
            slot
        );
    }
    if (!inter_->tools.global_motion[slot] || warp_search_size(block.size)) {
        add_inter_candidate(block.size, {.refs = single, .mode = PredictionMode::GlobalMv}, slot);
    }
    if (auto const estimate = buffers_.motion.find(
            ref,
            block.mi_col * 4,
            block.mi_row * 4,
            block_width(block.size),
            block_height(block.size)
        )) {
        for (FullpelMatch const& match : estimate->area) {
            motion.area.push_back(to_mv(match.mv));
        }
    }
    MotionCentres const answered = policy_.motion_centres(motion);
    record(key(DecisionKind::MotionCentre, block, static_cast<uint16_t>(ref)), to_answer(answered));
    std::inplace_vector<FullpelMv, max_motion_centres> centres;
    for (Mv const mv : answered) {
        centres.push_back(fullpel(mv));
    }
    // A verified, zero-error integer centre already predicts every luma
    // sample. Keep the normal predictor and coding-rate competition.
    auto const refine = [&](Mv pred, SubpelMemo* memo) {
        if (motion.reference.stable && motion.reference.sad == 0
            && is_precision_compliant(motion.reference.centre, inter_->tools.frame_precision)
            && std::ranges::find(answered, motion.reference.centre) != answered.end()) {
            return motion.reference.centre;
        }
        return search_new_mv(block, ref, pred, centres, memo);
    };
    if (picture_.features.single_new_mv != 0 && predictors == 2 && drls == 2
        && centres.size() < max_motion_centres && inter_rates_) {
        auto const& stack = prediction.stack.candidates;
        centres.push_back(fullpel(stack[1].mv[0]));
        Mv const refined = refine(stack[0].mv[0], nullptr);
        // Keep one NEWMV slot. The two predictors may code the result at
        // different rates or turn it into a NEARMV already in the list.
        auto const candidate = [&](uint8_t index) {
            return codable_choice(
                {
                    .refs = single,
                    .mode = PredictionMode::NewMv,
                    .drl = {index, 0},
                    .mv = {refined, Mv{}},
                },
                prediction,
                block.size
            );
        };
        auto const rate = [&](InterChoice const& choice) {
            return plain_inter_rate(*inter_rates_, block.size, choice, prediction);
        };
        InterChoice const first = candidate(0);
        InterChoice const second = candidate(1);
        if (first.mode == PredictionMode::NewMv
            && (second.mode != PredictionMode::NewMv || rate(first) <= rate(second))) {
            buffers_.inter_candidates.push_back({.choice = first, .prediction = slot});
        } else if (second.mode == PredictionMode::NewMv) {
            buffers_.inter_candidates.push_back({.choice = second, .prediction = slot});
        }
        return refined;
    }
    SubpelMemo memo;
    Mv first{};
    for (int drl = 0; drl < drls; ++drl) {
        Mv const pred = prediction.stack.candidates[static_cast<size_t>(drl)].mv[0];
        Mv const refined = refine(pred, drls > 1 ? &memo : nullptr);
        if (drl == 0) {
            first = refined;
        }
        add_inter_candidate(
            block.size,
            {
                .refs = single,
                .mode = PredictionMode::NewMv,
                .drl = {static_cast<uint8_t>(drl), 0},
                .mv = {refined, Mv{}},
            },
            slot
        );
    }
    return first;
}

void SuperblockSearch::add_compound_candidates(
    BlockSize const size,
    std::array<int8_t, 2> const refs,
    size_t const slot,
    int const predictors,
    std::array<Mv, 2> const& new_mvs
) {
    ReferencePrediction const& prediction = buffers_.inter_predictions[slot];
    int const limit = std::min(predictors, max_compound_predictors);
    auto const count = [&](int entries) {
        return std::max(1, std::min({entries, inter_->tools.max_drl_bits + 1, limit}));
    };
    int const stack_drls = count(prediction.stack.count);
    int const first_drls = count(prediction.list_counts[0]);
    int const second_drls = count(prediction.list_counts[1]);
    auto const add = [&](PredictionMode mode, int drl0, int drl1, std::array<Mv, 2> mv) {
        add_inter_candidate(
            size,
            {
                .refs = refs,
                .mode = mode,
                .drl = {static_cast<uint8_t>(drl0), static_cast<uint8_t>(drl1)},
                .mv = mv,
            },
            slot
        );
    };
    // The list cache is keyed by translational MV, so only use it for
    // GLOBAL_GLOBALMV when both models are identity.
    if (!inter_->tools.global_motion[static_cast<uint8_t>(refs[0])]
        && !inter_->tools.global_motion[static_cast<uint8_t>(refs[1])]) {
        add(PredictionMode::GlobalGlobalMv, 0, 0, {});
    }
    for (int i = 0; i < first_drls; ++i) {
        for (int j = 0; j < second_drls; ++j) {
            add(PredictionMode::NearNearMv, i, j, {});
        }
    }
    // The NEW vectors are each reference's own search result; the ranking stage searches the
    // promising ones again for the pair (`refine_joint_candidates`).
    for (int drl = 0; drl < stack_drls; ++drl) {
        add(PredictionMode::NewNewMv, drl, 0, new_mvs);
        add(PredictionMode::NewNearMv, drl, 0, new_mvs);
    }
    for (int drl = 0; drl < std::min(first_drls, second_drls); ++drl) {
        add(PredictionMode::NearNewMv, drl, drl, new_mvs);
    }
}

void SuperblockSearch::search_compounds(
    PartitionBlock const& block,
    InterFeatures const& features,
    std::span<int const> const chosen,
    int const predictors,
    std::span<Mv const> const new_mvs
) {
    CompoundFeatures compound{.block = features.block, .references = {}};
    for (int const ref : chosen) {
        compound.references.push_back(features.references[static_cast<size_t>(ref)]);
    }
    CompoundCandidates const answer = policy_.compound_references(compound);
    record(key(DecisionKind::CompoundReference, block), to_answer(answer));
    int const refs = inter_->tools.num_total_refs;
    int const compound_predictors =
        std::max(1, static_cast<int>(std::min<uint8_t>(answer.refine_count, 8)));
    std::inplace_vector<CompoundPair, max_compound_pairs> tried;
    for (CompoundPair const asked : answer.items) {
        // read_compound_ref: RefFrame[ 0 ] is one of the first three references and comes
        // before RefFrame[ 1 ].
        CompoundPair const pair{
            .first = std::min(asked.first, asked.second),
            .second = std::max(asked.first, asked.second),
        };
        if (pair.first == pair.second || pair.first > 2 || std::cmp_greater_equal(pair.second, refs)
            || std::ranges::find(chosen, int{pair.first}) == chosen.end()
            || std::ranges::find(chosen, int{pair.second}) == chosen.end()
            || std::ranges::find(tried, pair) != tried.end()) {
            continue;
        }
        size_t const slot = pair_predictions + tried.size();
        tried.push_back(pair);
        std::array<int8_t, 2> const pair_refs{
            static_cast<int8_t>(pair.first),
            static_cast<int8_t>(pair.second),
        };
        buffers_.inter_predictions[slot] = pair_prediction(
            block,
            pair_refs,
            buffers_.inter_predictions[pair.first],
            buffers_.inter_predictions[pair.second]
        );
        add_compound_candidates(
            block.size,
            pair_refs,
            slot,
            std::min(predictors, compound_predictors),
            {new_mvs[pair.first], new_mvs[pair.second]}
        );
    }
}

Rate SuperblockSearch::plain_inter_prefix(
    PartitionBlock const& block,
    InterChoice const& choice,
    ReferencePrediction const& prediction
) {
    auto& prefix = prediction.prefix[static_cast<size_t>(choice.skip_mode)];
    if (!prefix) {
        InterBlockSyntax syntax = inter_context(block.mi_row, block.mi_col, block.size).syntax;
        syntax.is_inter = true;
        syntax.inter.ref_frames = {choice.refs[0], choice.refs[1]};
        syntax.skip_mode = choice.skip_mode;
        syntax.block.skip = choice.skip_mode;
        prefix = inter_reference_rate(*buffers_.frozen, syntax);
    }
    return *prefix;
}

Rate SuperblockSearch::inter_candidate_rate(
    PartitionBlock const& block,
    LeafDecision const& leaf,
    ReferencePrediction const& prediction
) {
    InterChoice const& choice = leaf.inter;
    if (!final_ && inter_rates_ && !tools_.delta_q_present
        && choice.mode != PredictionMode::JointNewMv) {
        InterModeRates const& tables = *inter_rates_;
        Rate rate = plain_inter_prefix(block, choice, prediction)
                    + plain_inter_rate(tables, block.size, choice, prediction);
        if (leaf.skip && !choice.skip_mode) {
            rate += inter_context(block.mi_row, block.mi_col, block.size).skip_delta;
        }
        NY_ASSERT(
            rate
            == rates_.inter_frame_mode_info(
                inter_block_syntax(block, choice, leaf.skip, prediction)
            )
        );
        return rate;
    }
    InterBlockSyntax const syntax = inter_block_syntax(block, choice, leaf.skip, prediction);
    Rate const rate = inter_mode_info_rate(syntax);
    if (final_) {
        superblock_.inter_modes.push_back(syntax.inter);
    }
    return rate;
}

Rate SuperblockSearch::plain_inter_rate(
    InterModeRates const& tables,
    BlockSize const size,
    InterChoice const& choice,
    ReferencePrediction const& prediction
) {
    using enum PredictionMode;
    if (choice.skip_mode) {
        return tables.skip_drl[choice.drl[0]];
    }
    auto const ctx = static_cast<size_t>(prediction.new_mv_context);
    PredictionMode const mode = choice.mode;
    Rate rate;
    if (is_compound(choice)) {
        NY_ASSERT(mode >= NearNearMv && mode <= NewNewMv);
        rate.value = tables.compound[ctx][to_index(mode) - to_index(NearNearMv)];
        if (mode == GlobalGlobalMv) {
            return rate;
        }
        if (mode != NearNearMv && reads_refinemv(inter_->tools, choice, size)) {
            auto const index = 1 + to_index(mode) - to_index(NearNearMv);
            rate += symbol_rate(
                buffers_.frozen->refinemv_flag_cdf[index],
                int{choice.refinemv == RefineMv::On},
                2
            );
        }
    } else {
        NY_ASSERT(mode >= NearMv && mode <= NewMv);
        rate.value = tables.single[ctx][to_index(mode) - to_index(NearMv)];
        if (mode == GlobalMv) {
            return rate;
        }
    }
    rate += tables.drl[ctx][choice.drl[0]];
    if (has_second_drl(choice)) {
        rate += tables.drl[ctx][choice.drl[1]];
    }
    NY_ASSERT(choice.precision == inter_->tools.frame_precision);
    auto const difference = [&](size_t list, Mv pred) {
        Mv const diff = mv_difference(choice.mv[list], pred, choice.precision, false);
        return mv_rates_->rate(diff) + Rate::bits(int{diff.row != 0} + int{diff.col != 0});
    };
    auto const& pair = prediction.stack.candidates[choice.drl[0]].mv;
    if (mode == NewMv || mode == NewNearMv || mode == NewNewMv) {
        rate += difference(0, pair[0]);
    }
    if (mode == NewNewMv) {
        rate += difference(1, pair[1]);
    } else if (mode == NearNewMv) {
        rate += difference(1, prediction.list_mvs[1][choice.drl[1]]);
    }
    return rate;
}

void SuperblockSearch::rank_plain_inter(PartitionBlock const& block) {
    auto& candidates = buffers_.inter_candidates;
    if (!inter_rates_) {
        for (InterCandidate& candidate : candidates) {
            candidate.score = inter_prediction_cost(block, candidate);
        }
        return;
    }
    InterModeRates const& tables = *inter_rates_;
    int64_t const scale = inter_rank_rate_scale(
        picture_.features.inter_rank_level,
        block_width(block.size),
        block_height(block.size)
    );
    int64_t const multiplier = satd_multiplier_ * scale;

    // Before sorting, modes of each reference or pair are contiguous. Skip mode can
    // share a prediction slot with an ordinary compound but has its own header.
    struct RankedPrediction {
        MvPair mv;
        int64_t distortion;
    };

    std::inplace_vector<RankedPrediction, 8> ranked;
    size_t previous = prediction_slots;
    Rate prefix;
    for (InterCandidate& candidate : candidates) {
        InterChoice const& choice = candidate.choice;
        size_t const slot = choice.skip_mode ? skip_mode_prediction : candidate.prediction;
        ReferencePrediction const& prediction = buffers_.inter_predictions[candidate.prediction];
        if (slot != previous) {
            ranked.clear();
            previous = slot;
            prefix = plain_inter_prefix(block, choice, prediction);
        }
        Rate const rate = prefix + plain_inter_rate(tables, block.size, choice, prediction);
        NY_ASSERT(
            rate
            == rates_.inter_frame_mode_info(
                inter_block_syntax(block, choice, choice.skip_mode, prediction)
            )
        );
        // The plain modes of one slot share the filter and compound weights.
        // Different DRL indices and modes can signal the same translation.
        if (choice.refinemv != RefineMv::Off
            || (choice.mode == PredictionMode::GlobalMv && inter_->tools.global_motion[slot])) {
            candidate.score = inter_prediction_cost(block, candidate, rate);
            continue;
        }
        auto const match = std::ranges::find(ranked, choice.mv, &RankedPrediction::mv);
        if (match != ranked.end()) {
            candidate.score = satd_cost(multiplier, rate, match->distortion);
            continue;
        }
        predict_inter_block(block, choice, 1);
        int64_t const distortion = inter_luma_satd(block);
        candidate.score = satd_cost(multiplier, rate, distortion);
        if (ranked.size() < decltype(ranked)::capacity()) {
            ranked.push_back({.mv = choice.mv, .distortion = distortion});
        }
    }
}

RdCost SuperblockSearch::inter_prediction_cost(
    PartitionBlock const& block,
    InterCandidate const& candidate
) {
    ReferencePrediction const& prediction = buffers_.inter_predictions[candidate.prediction];
    Rate const rate = rates_.inter_frame_mode_info(
        inter_block_syntax(block, candidate.choice, candidate.choice.skip_mode, prediction)
    );
    return inter_prediction_cost(block, candidate, rate);
}

RdCost SuperblockSearch::inter_prediction_cost(
    PartitionBlock const& block,
    InterCandidate const& candidate,
    Rate const rate
) {
    // Rank implicit refinement on the shared list predictions. Keep the coded
    // choice for its rate and the decoder's prediction for exact evaluation.
    if (picture_.features.inter_refinemv_level < 3 && candidate.choice.refinemv == RefineMv::On
        && candidate.choice.mode == PredictionMode::NearNearMv) {
        InterChoice proxy = candidate.choice;
        proxy.refinemv = RefineMv::Off;
        predict_inter_block(block, proxy, 1);
    } else {
        predict_inter_block(block, candidate.choice, 1);
    }
    int64_t const scale = inter_rank_rate_scale(
        picture_.features.inter_rank_level,
        block_width(block.size),
        block_height(block.size)
    );
    int64_t const multiplier = satd_multiplier_ * scale;
    return satd_cost(multiplier, rate, inter_luma_satd(block));
}

bool SuperblockSearch::refine_joint_candidates(
    PartitionBlock const& block,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    RdCost const best = candidates.front().score;
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
    ConstPlaneView const source = std::as_const(picture_.source)
                                      .coded_plane(0)
                                      .subview(area.x, area.y, area.width, area.height);
    JointSearch search;
    bool moved = false;
    uint8_t searched = 0;
    for (size_t i = 0; i < candidates.size() && searched < plan.joint_candidates; ++i) {
        InterCandidate const& candidate = candidates[i];
        if (!within_margin(candidate.score, best, plan.joint_margin)) {
            break;
        }
        InterChoice const& choice = candidate.choice;
        bool const both = choice.mode == PredictionMode::NewNewMv;
        bool const one = plan.joint_near
                         && (choice.mode == PredictionMode::NewNearMv
                             || choice.mode == PredictionMode::NearNewMv);
        if (!is_compound(choice) || choice.skip_mode || !(both || one)) {
            continue;
        }
        ++searched;
        ReferencePrediction const& prediction = buffers_.inter_predictions[candidate.prediction];
        std::array<Mv, 2> const& stack = prediction.stack.candidates[choice.drl[0]].mv;
        InterCandidate joint = candidate;
        size_t list = choice.mode == PredictionMode::NewNearMv ? 0 : 1;
        if (plan.joint_best_list) {
            auto const first =
                luma_list_prediction(block, choice.refs[0], choice.mv[0], block_filter(false), 0);
            auto const second =
                luma_list_prediction(block, choice.refs[1], choice.mv[1], block_filter(false), 1);
            auto const better = joint_list(source, first, second, sequence_.bit_depth);
            if (!better || (one && *better != list)) {
                census<"joint_skipped">();
                continue;
            }
            list = *better;
        }
#ifdef NYAV2_SEARCH_CENSUS
        CompoundSearch const key{
            .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
            .refs = choice.refs,
            .mvs = choice.mv,
        };
        census<"joint_search">(std::to_underlying(prediction_stage_));
        if (std::ranges::contains(joint_searches_, key)) {
            census<"joint_repeat">(std::to_underlying(prediction_stage_));
        } else {
            joint_searches_.push_back(key);
        }
#endif
        if (both && !plan.joint_best_list) {
            for (uint8_t round = 0; round < plan.joint_rounds; ++round) {
                MvPair const before = joint.choice.mv;
                for (size_t side = 0; side < 2; ++side) {
                    joint.choice.mv[side] =
                        search_joint_mv(block, search, joint.choice, side, stack[side]);
                }
                if (joint.choice.mv == before) {
                    break;
                }
            }
        } else {
            Mv const pred = both || list == 0 ? stack[list] : prediction.list_mvs[1][choice.drl[1]];
            joint.choice.mv[list] = search_joint_mv(block, search, choice, list, pred);
        }
        joint.choice = codable_choice(joint.choice, prediction, block.size);
        bool const known = std::ranges::any_of(candidates, [&](InterCandidate const& c) {
            return c.choice == joint.choice;
        });
        if (known) {
            continue;
        }
        joint.score = inter_prediction_cost(block, joint);
        if (joint.score < candidate.score) {
            candidates[i] = joint;
            moved = true;
        }
    }
    return moved;
}

void SuperblockSearch::add_weighted_candidates(
    PartitionBlock const& block,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    size_t const plain = candidates.size();
    RdCost const best = candidates.front().score;
    uint8_t pairs = 0;
    for (size_t i = 0; i < plain && pairs < plan.cwp_pairs; ++i) {
        // A copy: the candidates grow below.
        InterCandidate const equal = candidates[i];
        if (!within_margin(equal.score, best, plan.cwp_margin)) {
            break;
        }
        if (!codes_cwp(inter_->tools, equal.choice)) {
            continue;
        }
        ++pairs;
        auto const& weights = cwp_weights(inter_->tools, equal.choice);
        auto const add = [&](size_t const index) {
            InterCandidate weighted = equal;
            weighted.choice.cwp = weights[index];
            weighted.tool = InterTool::Weighted;
            weighted.score = inter_prediction_cost(block, weighted);
            candidates.push_back(weighted);
            return weighted.score;
        };
        // cwp_idx 1 and 2 weigh one list three times the other; 3 and 4 lie beyond them on
        // the same sides (references on one side of the frame) or between them and the plain
        // average.
        RdCost const first = add(1);
        RdCost const second = add(2);
        if (plan.cwp_all_weights) {
            add(3);
            add(4);
        } else if (std::min(first, second) < equal.score) {
            add(first <= second ? 3 : 4);
        }
    }
}

void SuperblockSearch::add_wedge_candidates(
    PartitionBlock const& block,
    size_t const count,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    int const width = block_width(block.size);
    int const height = block_height(block.size);
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
    // A block that leaves the picture has no source for a part of its rows and columns.
    if (area.width != width || area.height != height) {
        return;
    }
    ConstPlaneView const source = std::as_const(picture_.source).coded_plane(0);
    RdCost const best = candidates.front().score;
    std::span<int32_t> const prefix = buffers_.wedge_prefix;
    constexpr size_t stride = 65;
    uint8_t pairs = 0;
    for (size_t i = 0; i < count && pairs < plan.wedge_pairs; ++i) {
        // A copy: the candidates grow below.
        InterCandidate const average = candidates[i];
        if (!within_margin(average.score, best, plan.wedge_margin)) {
            break;
        }
        // A wedge on a compound that codes use_refinemv means the flag was coded 0: the
        // candidate without it gives the same wedges.
        bool const coded_refined = average.choice.refinemv == RefineMv::On
                                   && average.choice.mode != PredictionMode::NearNearMv;
        if (average.tool != InterTool::Plain || coded_refined
            || !wedge_codable(inter_->tools, average.choice, block.size)) {
            continue;
        }
        ++pairs;
        // NEAR_NEARMV that the syntax refines declines the refinement with the wedge and
        // keeps the sharp filter.
        InterChoice masked = average.choice;
        if (masked.refinemv == RefineMv::On) {
            masked.refinemv = RefineMv::Declined;
        }
        // Each list's prediction as samples: its average with itself.
        std::array<PlaneView, 2> const samples{
            PlaneView(buffers_.inter_prediction[0].data(), width, width, height),
            PlaneView(buffers_.joint_target.data(), width, width, height),
        };
        for (size_t list = 0; list < 2; ++list) {
            ConstInterPredView const pred = luma_list_prediction(
                block,
                masked.refs[list],
                masked.mv[list],
                masked.prediction_filter(),
                list
            );
            sequence_.kernels
                ->compound_average(pred, pred, cwp_equal, samples[list], sequence_.bit_depth);
        }
        // Per row, the prefix sums of |source - list 0| - |source - list 1|, and the whole
        // error of list 1: a wedge's cost with sign 0 is that error plus the sums over the
        // samples list 0 has most of.
        int64_t second = 0;
        int64_t difference = 0;
        for (int y = 0; y < height; ++y) {
            std::span<Sample const> const src =
                source.row(area.y + y).subspan(static_cast<size_t>(area.x));
            std::span<Sample const> const p0 = std::as_const(samples[0]).row(y);
            std::span<Sample const> const p1 = std::as_const(samples[1]).row(y);
            std::span<int32_t> const sums = prefix.subspan(static_cast<size_t>(y) * stride, stride);
            int32_t sum = 0;
            sums[0] = 0;
            for (size_t x = 0; x < p0.size(); ++x) {
                int const e1 = std::abs(int{src[x]} - int{p1[x]});
                second += e1;
                sum += std::abs(int{src[x]} - int{p0[x]}) - e1;
                sums[x + 1] = sum;
            }
            difference += sum;
        }

        struct Estimate {
            int64_t cost = 0;
            int8_t wedge = 0;
            bool sign = false;
        };

        constexpr size_t most = 4;
        std::inplace_vector<Estimate, most> kept;
        size_t const keep = std::min<size_t>(plan.wedges_scored, most);
        auto const offer = [&](Estimate const estimate) {
            auto const at = std::ranges::upper_bound(kept, estimate.cost, {}, &Estimate::cost);
            if (kept.size() < keep) {
                kept.insert(at, estimate);
            } else if (at != kept.end()) {
                kept.pop_back();
                kept.insert(at, estimate);
            }
        };
        for (int wedge = 0; wedge < wedge_count; ++wedge) {
            std::span<WedgeRun const> const runs = wedge_runs(block.size, wedge);
            int64_t first = 0;
            for (size_t y = 0; y < runs.size(); ++y) {
                first += prefix[(y * stride) + runs[y].end] - prefix[(y * stride) + runs[y].begin];
            }
            // Sign 1 swaps the lists: the complement of the samples.
            offer({.cost = second + first, .wedge = static_cast<int8_t>(wedge), .sign = false});
            offer({
                .cost = second + difference - first,
                .wedge = static_cast<int8_t>(wedge),
                .sign = true,
            });
        }
        for (Estimate const& estimate : kept) {
            InterCandidate wedged = average;
            wedged.choice = masked;
            wedged.choice.wedge = estimate.wedge;
            wedged.choice.wedge_sign = estimate.sign;
            wedged.tool = InterTool::Wedge;
            wedged.score = inter_prediction_cost(block, wedged);
            candidates.push_back(wedged);
        }
    }
}

void SuperblockSearch::add_refined_candidates(
    PartitionBlock const& block,
    size_t const count,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    RdCost const best = candidates.front().score;
    uint8_t tried = 0;
    for (size_t i = 0; i < count && tried < plan.refine_candidates; ++i) {
        // A copy: the candidates grow below.
        InterCandidate refined = candidates[i];
        if (!within_margin(refined.score, best, plan.refine_margin)) {
            break;
        }
        // NEAR_NEARMV has no choice, and a wedge codes the flag 0.
        if (refined.tool != InterTool::Plain || refined.choice.refinemv != RefineMv::Off
            || refined.choice.mode == PredictionMode::NearNearMv
            || !reads_refinemv(inter_->tools, refined.choice, block.size)) {
            continue;
        }
        ++tried;
        refined.choice.refinemv = RefineMv::On;
        refined.tool = InterTool::Refined;
        refined.score = inter_prediction_cost(block, refined);
        candidates.push_back(refined);
    }
}

void SuperblockSearch::rank_inter_candidates(
    PartitionBlock const& block,
    uint8_t const exact_count,
    uint8_t margin,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    bool const bawp = inter_->tools.allow_bawp
                      && std::min(block_width(block.size), block_height(block.size)) >= 8;
    bool const warp = inter_->tools.allow_warpmv_mode && warp_search_size(block.size);
    bool const weights = plan.cwp_pairs > 0 && inter_->tools.enable_cwp;
    bool const precision = plan.flex_mvres > 0 && inter_->tools.per_block_precision;
    bool const differences = plan.jmvd > 0 || plan.adaptive_mvd;
    bool const blends = plan.inter_intra > 0;
    bool const wedges =
        plan.wedge_pairs > 0 && inter_->tools.enable_masked_compound && wedge_allowed(block.size);
    // The joint target has room for one list slot.
    bool const joint = plan.joint_candidates > 0
                       && static_cast<size_t>(block_width(block.size))
                                  * static_cast<size_t>(block_height(block.size))
                              <= ModeDecisionScratch::Buffers::list_slot_samples
                       && std::ranges::any_of(candidates, [](InterCandidate const& c) {
                              return is_compound(c.choice) && !c.choice.skip_mode;
                          });
    bool const refines = plan.refine_candidates > 0 && inter_->tools.enable_refinemv;
    if (stage_size(exact_count, candidates.size()) >= candidates.size() && margin == no_margin
        && inter_->tools.interpolation_filter && !blends && !differences && !precision && !weights
        && !wedges && !joint && !warp && !bawp && !refines) {
        return;
    }
    rank_plain_inter(block);
    buffers_.sort_inter_candidates();
    if (joint && refine_joint_candidates(block, plan)) {
        buffers_.sort_inter_candidates();
    }
    if ((blends || differences || precision || weights || wedges || warp || bawp || refines)
        && !candidates.empty()) {
        size_t const plain = candidates.size();
        if (warp) {
            add_warp_candidates(block);
        }
        if (bawp) {
            add_bawp_candidates(block);
        }
        if (blends) {
            add_intra_blends(block, plain);
        }
        if (differences) {
            add_difference_candidates(block, plain, plan);
        }
        if (precision) {
            add_precision_candidates(block, plain, plan);
        }
        if (weights) {
            add_weighted_candidates(block, plan);
        }
        if (wedges) {
            add_wedge_candidates(block, plain, plan);
        }
        if (refines) {
            add_refined_candidates(block, plain, plan);
        }
        buffers_.sort_inter_candidates();
    }
    if (!candidates.empty()) {
        margin =
            inter_survivor_margin(picture_.features, margin, candidates.front().choice.skip_mode);
    }
    size_t kept = 0;
    take_ranked(
        std::span<InterCandidate const>(candidates),
        stage_size(exact_count, candidates.size()),
        margin,
        plan,
        [&](size_t const index) {
            // In place: a kept candidate never lies before the place it moves to.
            candidates[kept++] = candidates[index];
        }
    );
    candidates.resize(kept);
    if (!inter_->tools.interpolation_filter) {
        choose_block_filters(block);
    }
}

SuperblockSearch::InterOutcome SuperblockSearch::try_inter_candidate(
    PartitionBlock const& block,
    BlockFeatures const& features,
    InterCandidate const& candidate,
    RdCost limit,
    LeafDecision& leaf
) {
    // Price skip without touching the picture. It wins ties, so its cost
    // bounds the residual trial. Only the better form finishes the block.
    ReferencePrediction const& prediction = buffers_.inter_predictions[candidate.prediction];
    // BAWP carries the luma scale into chroma. Keep it and the
    // specialised all-plane predictors together.
    InterChoice const& choice = candidate.choice;
    bool const defer = limit < infeasible_cost && planes_ > 1 && !choice.intra
                       && choice.bawp == BawpChoice::Off && choice.refinemv != RefineMv::On
                       && choice.refs[0] != tip_frame;
    predict_inter_block(block, choice, defer ? 1 : planes_);
    Rate const rate = inter_mode_info_rate(inter_block_syntax(block, choice, true, prediction));
    int64_t sse = inter_skip_sse(block, 0, 1);
    RdCost skip = infeasible_cost;
    InterPass pass = defer ? InterPass::TrialLumaOnly : InterPass::Trial;
    if (cost(rate, sse) < limit) {
        if (defer) {
            predict_inter_planes(block, choice, 1, planes_);
            pass = InterPass::Trial;
        }
        sse += inter_skip_sse(block, 1, planes_);
        skip = cost(rate, sse);
    }
    if (!candidate.choice.skip_mode) {
        InterOutcome const coded =
            code_inter(block, features, prediction, leaf, std::min(limit, skip), pass);
        if (coded.cost < infeasible_cost) {
            return coded;
        }
    }
    if (skip >= limit) {
        return {};
    }
    // Skip replaces any partial residual, including its coefficient contexts.
    leaf = {.is_inter = true, .skip = true, .inter = candidate.choice, .skip_sse = sse};
    write_inter_skip(block);
    finish_block(block, leaf);
    return {.cost = skip};
}

void SuperblockSearch::search_inter(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost bound,
    RdCost& best,
    LeafOutcome& out,
    BestState& saved
) {
    // The block's own area as the decoder sees it before the block.
    restore_checkpoint(saved);
    InterFeatures const inter_features = reference_features(block, features);
    DecisionKey const reference_key = key(DecisionKind::InterReference, block);
    InterReferenceCandidates const answer = policy_.inter_references(inter_features);
    record(reference_key, to_answer(answer));
    int const refs = inter_->tools.num_total_refs;
    std::inplace_vector<int, refs_per_frame> chosen;
    for (uint8_t const ref : answer.items) {
        if (std::cmp_less(ref, refs) && std::ranges::find(chosen, int{ref}) == chosen.end()) {
            chosen.push_back(ref);
        }
    }
    if (chosen.empty()) {
        chosen.push_back(0);
    }
    int const predictors = std::max(1, static_cast<int>(std::min<uint8_t>(answer.refine_count, 8)));

    InterToolPlan const plan = inter_tool_plan(picture_.features);
    buffers_.inter_candidates.clear();
    buffers_.list_keys.clear();
    std::array<Mv, refs_per_frame> new_mvs{};
    for (int const ref : chosen) {
        auto const at = static_cast<size_t>(ref);
        buffers_.inter_predictions[at] = reference_prediction(block, ref);
        new_mvs[at] = add_reference_candidates(
            block,
            {.block = features, .reference = inter_features.references[at], .area = {}},
            predictors
        );
    }
    // Compounds and skip mode, on blocks of 8x8 and more (the syntax also allows thin ones).
    bool const two_lists = std::min(block_width(block.size), block_height(block.size)) >= 8;
    if (two_lists && inter_->tools.reference_select && chosen.size() >= 2) {
        search_compounds(block, inter_features, chosen, predictors, new_mvs);
    }
    if (two_lists && inter_->tools.skip_mode_present) {
        std::array<int8_t, 2> const pair = skip_mode_pair(block);
        // Only same-reference pairs treat temporal candidates differently in skip mode.
        auto const& candidates = buffers_.inter_candidates;
        auto const match = std::ranges::find(candidates, pair, [](InterCandidate const& c) {
            return c.choice.refs;
        });
        size_t const slot = match == candidates.end() ? skip_mode_prediction : match->prediction;
        if (slot == skip_mode_prediction) {
            buffers_.inter_predictions[slot] = skip_prediction(block, pair);
        }
        int const entries =
            std::min(buffers_.inter_predictions[slot].stack.count, inter_->tools.max_drl_bits + 1);
        for (int drl = 0; drl < std::max(1, std::min(entries, predictors)); ++drl) {
            add_inter_candidate(
                block.size,
                {
                    .refs = pair,
                    .mode = PredictionMode::NearNearMv,
                    .drl = {static_cast<uint8_t>(drl), 0},
                    .skip_mode = true,
                },
                slot
            );
        }
    }

    if (inter_->tools.tip_enabled && block_width(block.size) >= 16
        && block_height(block.size) >= 16) {
        buffers_.inter_predictions[tip_prediction] = reference_prediction(block, tip_frame);
        add_inter_candidate(
            block.size,
            {.refs = {tip_frame, no_ref_frame}, .mode = PredictionMode::NearMv},
            tip_prediction
        );
    }

    // The prediction-cost stage: luma SATD and the mode info rate of the residual form.
    census<"inter_blocks">();
    census<"refs">(0, chosen.size());
    census<"inter_modes">(0, buffers_.inter_candidates.size());
    buffers_.single_keys.clear();
    prediction_stage_ = PredictionStage::Rank;
    rank_inter_candidates(block, answer.exact_count, answer.exact_margin, plan);
    prediction_stage_ = PredictionStage::Exact;

    RdCost const inter_cost =
        search_inter_survivors(block, features, answer, std::min(bound, best), out, saved);
    best = std::min(best, inter_cost);
    prediction_stage_ = PredictionStage::Replay;
    if (out.leaf.is_inter && best < infeasible_cost) {
        census<"inter_win">();
        census<"inter_first">(0, out.leaf.inter == buffers_.inter_candidates.front().choice);
    }
}

RdCost SuperblockSearch::search_inter_survivors(
    PartitionBlock const& block,
    BlockFeatures const& features,
    InterReferenceCandidates const& answer,
    RdCost bound,
    LeafOutcome& out,
    BestState& saved
) {
    RdCost best = infeasible_cost;
    // Give the leader the full search: a split can beat skip even when
    // the unsplit DCT cannot. Screen edges need that choice on every trial.
    bool const defer = picture_.features.inter_tx_refinement != 0
                       && answer.exact_count != all_candidates
                       && !tools_.allow_screen_content_tools;
    InterCandidate const* winner = nullptr;
    for (InterCandidate const& candidate : buffers_.inter_candidates) {
        census<"inter_exact">();
        if (&candidate != &buffers_.inter_candidates.front()) {
            if (defer) {
                inter_tx_ = InterTx::Dct;
            }
            restore_checkpoint(saved);
        }
        LeafDecision leaf{.is_inter = true, .inter = candidate.choice};
        InterOutcome const coded =
            try_inter_candidate(block, features, candidate, std::min(bound, best), leaf);
        if (coded.cost >= infeasible_cost) {
            continue;
        }
        winner = inter_tx_ == InterTx::Dct ? &candidate : nullptr;
        best = coded.cost;
        out = {.leaf = leaf, .has_coefficients = coded.has_coefficients};
        keep_best(saved, block, 0, planes_);
        if (!out.leaf.skip && !coded.has_coefficients
            && answer.early_exit == EarlyExit::OnZeroResidual) {
            break;
        }
    }
    // The unsplit DCT stays ahead unless the extra transforms improve
    // the total cost, including chroma.
    if (winner != nullptr && !out.leaf.skip && out.has_coefficients) {
        restore_checkpoint(saved);
        inter_tx_ = InterTx::Refine;
        LeafDecision leaf = out.leaf;
        predict_inter_block(block, leaf.inter, planes_);
        InterOutcome const coded = code_inter(
            block,
            features,
            buffers_.inter_predictions[winner->prediction],
            leaf,
            best,
            InterPass::Trial
        );
        if (coded.cost < best) {
            best = coded.cost;
            out = {.leaf = leaf, .has_coefficients = coded.has_coefficients};
            keep_best(saved, block, 0, planes_);
        }
    }
    inter_tx_ = InterTx::Full;
    return best;
}

SuperblockSearch::ReferencePrediction SuperblockSearch::settle_inter(
    PartitionBlock const& block,
    InterChoice& choice
) const {
    if (choice.skip_mode) {
        choice.refs = skip_mode_pair(block);
    }
    ReferencePrediction prediction = choice_prediction(block, choice);
    choice = codable_choice(choice, prediction, block.size);
    if (choice.bawp != BawpChoice::Off && !can_weight(block, choice)) {
        choice.bawp = BawpChoice::Off;
    }
    if (choice.motion >= MotionMode::LocalWarp && !derive_warp(block, choice, prediction)) {
        choice.mode =
            choice.mode == PredictionMode::WarpMv ? PredictionMode::NearMv : PredictionMode::NewMv;
        choice.motion = MotionMode::Simple;
        choice.delta = {};
        choice = codable_choice(choice, prediction, block.size);
    }
    return prediction;
}

RdCost SuperblockSearch::code_inter_block(
    PartitionBlock const& block,
    LeafDecision& leaf,
    ReferencePrediction const& prediction
) {
    if (leaf.skip_offset < 0) {
        // The list cache holds another block's predictions.
        buffers_.list_keys.clear();
        predict_inter_block(block, leaf.inter, planes_);
    }
    if (final_ && leaf.inter.refinemv == RefineMv::On) {
        // RefineMvs, for the motion field the picture saves (7.22).
        int const rows =
            std::min(block.mi_row + (block_height(block.size) / 4), coding_.mode_info.mi_rows());
        int const cols =
            std::min(block.mi_col + (block_width(block.size) / 4), coding_.mode_info.mi_cols());
        for (int row = block.mi_row; row < rows; row += 2) {
            for (int col = block.mi_col; col < cols; col += 2) {
                coding_.mode_info.refined_mv(row, col) =
                    buffers_.refined_mvs
                        ->refine[RefinedMvs::index(row - block.mi_row, col - block.mi_col)];
            }
        }
    }
    BlockFeatures const no_features{};
    RdCost const total =
        code_inter(block, no_features, prediction, leaf, infeasible_cost, InterPass::Fixed).cost;
    NY_ASSERT(total < infeasible_cost);
    return total;
}

MvRefBlock motion_record(PartitionBlock const& block, LeafDecision const& leaf) {
    MvRefBlock record{
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .size = block.size,
        .ref_frame = {RefFrame::Intra, RefFrame::None},
    };
    if (leaf.is_inter) {
        record.mode = leaf.inter.mode;
        record.is_inter = true;
        if (leaf.inter.refs[0] != intra_frame) {
            record.ref_frame = {ref_frame(leaf.inter.refs[0]), ref_frame(leaf.inter.refs[1])};
        }
        if (leaf.inter.intra) {
            record.ref_frame[1] = RefFrame::Intra;
        }
        record.mv = leaf.inter.mv;
        record.motion_mode = leaf.inter.intra ? MotionMode::InterIntra : leaf.inter.motion;
        record.is_warp = leaf.inter.motion >= MotionMode::LocalWarp;
        record.warp = leaf.inter.model;
        record.cwp_idx = static_cast<uint8_t>(leaf.inter.cwp);
        record.precision = leaf.inter.precision;
        record.use_amvd = leaf.inter.use_amvd;
        record.filter = leaf.inter.prediction_filter();
        record.tip_16x16 = leaf.inter.refs[0] == tip_frame;
    }
    return record;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
