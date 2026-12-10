#include "Codec/decision_search.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

namespace {

[[nodiscard]] RefFrame ref_frame(int8_t const ref) {
    return ref < 0 ? RefFrame::None : inter_ref(ref);
}

// The index of the choice's first reference.
[[nodiscard]] size_t first_ref(InterChoice const& choice) {
    NY_ASSERT(choice.refs[0] >= 0);
    return static_cast<uint8_t>(choice.refs[0]);
}

[[nodiscard]] bool has_drl(PredictionMode const mode) {
    return mode == PredictionMode::NearMv || mode == PredictionMode::NewMv;
}

// The full-sample vector nearest to `mv`.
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
    std::array<Residual, 64> residual{};
    std::array<Coeff, 64> transformed{};
    int64_t sum = 0;
    for (int y = 0; y + 8 <= height; y += 8) {
        for (int x = 0; x + 8 <= width; x += 8) {
            for (int r = 0; r < 8; ++r) {
                std::span<Sample const> const from =
                    source.row(y + r).subspan(static_cast<size_t>(x), 8);
                std::span<Sample const> const predicted =
                    prediction.row(y + r).subspan(static_cast<size_t>(x), 8);
                for (size_t c = 0; c < 8; ++c) {
                    residual[(static_cast<size_t>(r) * 8) + c] =
                        static_cast<Residual>(from[c] - predicted[c]);
                }
            }
            kernels.hadamard_8x8(ConstResidualView(residual.data(), 8, 8, 8), transformed);
            sum += kernels.satd(transformed);
        }
    }
    return sum;
}

} // namespace

MvPredBlock SuperblockSearch::prediction_block(
    PartitionBlock const& block,
    std::array<int8_t, 2> refs
) const {
    return {
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .size = block.size,
        .ref_frame = {ref_frame(refs[0]), ref_frame(refs[1])},
        .tile = mi_tile(tile_),
    };
}

SuperblockSearch::ReferencePrediction SuperblockSearch::reference_prediction(
    PartitionBlock const& block,
    int ref
) const {
    MvPredBlock const target =
        prediction_block(block, {static_cast<int8_t>(ref), static_cast<int8_t>(no_ref_frame)});
    return {
        .stack =
            find_mv_stack(target, inter_->prediction, motion_grid_, inter_->field, inter_->banks),
        .new_mv_context = new_mv_context(target, inter_->prediction, motion_grid_),
    };
}

std::array<InterNeighbours, 2> SuperblockSearch::inter_neighbours(
    int mi_row,
    int mi_col,
    BlockSize size
) const {
    return nyav2::inter_neighbours(
        mi_row,
        mi_col,
        size,
        sequence_.superblock_size,
        tile_,
        [&](int row, int col) {
            MvRefBlock const* const at = motion_grid_.block_at(row, col);
            // Every position add_neighbor reads is decoded.
            NY_ASSERT(at != nullptr);
            size_t const cell = grid(row, col);
            return inter_neighbour(
                at->ref_frame,
                at->is_inter,
                context_.skip_mode[cell] != 0,
                context_.skip[cell] != 0,
                inter_->tools.frame_precision
            );
        }
    );
}

InterBlockSyntax SuperblockSearch::inter_frame_syntax(IntraBlockSyntax const& intra) const {
    auto const [npos, npos_buf] = inter_neighbours(intra.mi_row, intra.mi_col, intra.size);
    InterBlockSyntax syntax;
    syntax.block = intra;
    syntax.tools = inter_->tools;
    syntax.npos = npos;
    syntax.npos_buf = npos_buf;
    return syntax;
}

InterBlockSyntax SuperblockSearch::inter_block_syntax(
    PartitionBlock const& block,
    InterChoice const& choice,
    bool skip,
    ReferencePrediction const& prediction
) const {
    IntraBlockSyntax intra = mode_syntax(block, {}, UvPredictionMode::Dc, planes_ > 1);
    intra.skip = skip;
    InterBlockSyntax syntax = inter_frame_syntax(intra);
    syntax.is_inter = true;
    InterModeSyntax& mode = syntax.inter;
    MvPrecision const precision = inter_->tools.frame_precision;
    mode.ref_frames = {choice.refs[0], choice.refs[1]};
    mode.mode = choice.mode;
    mode.ref_mv_idx = {has_drl(choice.mode) ? int{choice.drl} : 0, 0};
    mode.precision = precision;
    if (choice.mode == PredictionMode::NewMv) {
        mode.diffs[0] = mv_difference(
            choice.mv[0],
            prediction.stack.candidates[choice.drl].mv[0],
            precision,
            false
        );
    }
    mode.interp_filter = InterpFilter::EightTap;
    mode.new_mv_context = prediction.new_mv_context;
    return syntax;
}

InterChoice SuperblockSearch::codable_choice(
    InterChoice choice,
    ReferencePrediction const& prediction
) const {
    MvStack const& stack = prediction.stack;
    NY_ASSERT(stack.count >= 1);
    int const entries = std::min(stack.count, inter_->tools.max_drl_bits + 1);
    choice.drl = static_cast<uint8_t>(std::min<int>(choice.drl, entries - 1));
    MvPrecision const precision = inter_->tools.frame_precision;
    switch (choice.mode) {
    case PredictionMode::GlobalMv:
        choice.drl = 0;
        choice.mv[0] = stack.global_mvs[0];
        break;
    case PredictionMode::NewMv: {
        Mv const pred = stack.candidates[choice.drl].mv[0];
        Mv const base = mv_difference(pred, Mv{}, precision, false);
        Mv diff = mv_difference(choice.mv[0], pred, precision, false);
        if (!is_precision_compliant(diff, precision)) {
            diff = lower_mv_precision(diff, precision);
        }
        if (mv_difference_codable(diff, precision, false) && diff != Mv{}) {
            choice.mv[0] = {.row = base.row + diff.row, .col = base.col + diff.col};
            break;
        }
        choice.mode = PredictionMode::NearMv;
        choice.mv[0] = pred;
        break;
    }
    default:
        NY_ASSERT(choice.mode == PredictionMode::NearMv);
        choice.mv[0] = stack.candidates[choice.drl].mv[0];
        break;
    }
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

void SuperblockSearch::predict_inter_block(
    PartitionBlock const& block,
    InterChoice const& choice,
    int planes
) {
    NY_ASSERT(choice.refs[1] == no_ref_frame);
    Picture const& reference =
        picture_.references[static_cast<size_t>(choice.refs[0])]->reconstruction();
    for (int plane = 0; plane < planes; ++plane) {
        int const sx = ss_x(plane);
        int const sy = ss_y(plane);
        // The whole block, as the decoder predicts it: the filter of a side of 4 differs.
        int const width = block_width(block.size) >> sx;
        int const height = block_height(block.size) >> sy;
        PlaneView const
            dst(buffers_.inter_prediction[static_cast<size_t>(plane)].data(), width, width, height);
        predict_inter(
            reference.coded_plane(plane),
            inter_position(
                (block.mi_col >> sx) * 4,
                (block.mi_row >> sy) * 4,
                choice.mv[0],
                MvUnit::EighthLuma,
                {.x = sx, .y = sy}
            ),
            InterpFilter::EightTap,
            dst,
            sequence_.bit_depth
        );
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

int64_t SuperblockSearch::code_inter_skip(PartitionBlock const& block) {
    int64_t sse = 0;
    BlockRect const rect{.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size};
    for (int plane = 0; plane < planes_; ++plane) {
        auto const p = static_cast<size_t>(plane);
        PlaneRect const area = plane_area(rect, plane);
        ConstPlaneView const prediction = inter_prediction(block, plane);
        PlaneView const recon = picture_.reconstruction->coded_plane(plane);
        for (int y = 0; y < area.height; ++y) {
            std::ranges::copy(prediction.row(y), recon.row(area.y + y).begin() + area.x);
        }
        sse += sequence_.kernels->sse(
            prediction,
            std::as_const(picture_.source)
                .coded_plane(plane)
                .subview(area.x, area.y, area.width, area.height)
        );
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
                record_filter_tx(sequence_, coding_.filters.facts, place, 0);
            }
        );
    }
    return sse;
}

SuperblockSearch::InterOutcome SuperblockSearch::code_inter_residual(
    PartitionBlock const& block,
    BlockFeatures const& features,
    Rate mode_rate,
    RdCost bound,
    LeafDecision& leaf,
    bool fixed
) {
    InterOutcome luma_out;
    if (fixed) {
        Rate const rate = mode_rate + tx_size_rate(tx_syntax(block.size, leaf.tx_partition));
        LumaOutcome const luma = code_luma_blocks(
            block,
            features,
            LumaMode{},
            leaf.tx_partition,
            &leaf.luma_tx,
            infeasible_cost
        );
        luma_out = {.cost = cost(rate, 0) + luma.cost, .has_coefficients = luma.has_coefficients};
    } else {
        bool saved = false;
        LumaChoice const luma =
            search_luma_mode(block, features, LumaMode{}, mode_rate, bound, saved);
        if (luma.cost >= infeasible_cost) {
            return {};
        }
        take_best();
        leaf.tx_partition = luma.partition;
        leaf.luma_tx = luma.tx;
        luma_out = {.cost = luma.cost, .has_coefficients = luma.has_coefficients};
    }
    if (planes_ == 1) {
        return luma_out;
    }
    std::optional<uint8_t> trellis;
    if (fixed) {
        trellis = leaf.chroma_trellis;
    }
    ChromaOutcome const chroma = code_chroma_blocks(
        block,
        LumaMode{},
        UvPredictionMode::Dc,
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
    bool fixed
) {
    InterBlockSyntax const syntax = inter_block_syntax(block, leaf.inter, leaf.skip, prediction);
    Rate const mode_rate = inter_mode_info_rate(syntax);
    if (final_) {
        superblock_.inter_modes.push_back(syntax.inter);
    }
    inter_block_ = true;
    InterOutcome out;
    if (leaf.skip) {
        leaf.tx_partition = TxPartition::None;
        out = {.cost = cost(mode_rate, code_inter_skip(block)), .has_coefficients = false};
    } else {
        out = code_inter_residual(block, features, mode_rate, bound, leaf, fixed);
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
    MotionEstimationPlan const plan =
        motion_estimation_plan(picture_.features, picture_.source_pyramid.levels());
    // The nearest references first.
    MvPredFrame const& frame = inter_->prediction;
    std::inplace_vector<int, refs_per_frame> order;
    for (int ref = 0; ref < inter_->tools.num_total_refs; ++ref) {
        order.push_back(ref);
    }
    std::ranges::stable_sort(order, {}, [&](int ref) {
        return std::abs(frame.frame_distance[static_cast<size_t>(ref)]);
    });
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
        });
    }
    Picture const& source = picture_.source;
    std::inplace_vector<SearchPlane, max_pyramid_levels> const source_planes =
        picture_.source_pyramid.planes(search_plane(source, 0));
    buffers_.motion.estimate(
        sequence_.superblock_rect(0, sb_row_, sb_col_),
        source.coded_plane(0),
        source_planes,
        references,
        plan,
        motion_kernels(*sequence_.kernels)
    );
}

Mv SuperblockSearch::search_new_mv(
    PartitionBlock const& block,
    int ref,
    Mv pred,
    std::span<FullpelMv const> centres
) {
    ConstPlaneView const source = std::as_const(picture_.source).coded_plane(0);
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
    SearchBlock const target{
        .source = source.subview(area.x, area.y, area.width, area.height),
        .x = area.x,
        .y = area.y,
    };
    SearchPlane const plane =
        search_plane(picture_.references[static_cast<size_t>(ref)]->reconstruction(), 0);
    MvPrecision const precision = inter_->tools.frame_precision;
    NmvContext& nmvc = buffers_.frozen->nmvc;
    int64_t const multiplier = satd_multiplier_;
    // SAD + sqrt(lambda) * the difference's rate, as the prediction-cost stage weighs SATD.
    auto const mv_cost = [&](Mv const mv) -> MotionCost {
        Mv const diff = mv_difference(mv, pred, precision, false);
        Rate const rate = mv_difference_codable(diff, precision, false)
                              ? mv_difference_rate(nmvc, diff, precision)
                              : Rate::bits(64);
        return static_cast<MotionCost>(((int64_t{rate.value} * multiplier) >> rate_shift) >> 8);
    };
    MotionSearchKernels const kernels = motion_kernels(*sequence_.kernels);
    std::inplace_vector<FullpelMv, max_motion_centres + 1> starts{fullpel(pred)};
    for (FullpelMv const centre : centres) {
        if (std::ranges::find(starts, centre) == starts.end()) {
            starts.push_back(centre);
        }
    }
    constexpr std::array<int, 5> steps{16, 8, 4, 2, 1};
    int const radius = std::max<int>(1, picture_.features.motion_search_radius);
    size_t first = 0;
    while (first + 1 < steps.size() && steps[first] > radius) {
        ++first;
    }
    FullpelMatch const coarse = pattern_search(
        target,
        plane,
        {
            .starts = starts,
            .pattern = diamond_pattern,
            .steps = std::span{steps}.subspan(first),
            .max_moves = 4,
        },
        mv_cost,
        kernels
    );
    if (precision <= MvPrecision::OnePel) {
        return to_mv(coarse.mv);
    }
    std::inplace_vector<Mv, 2> subpel_starts{to_mv(coarse.mv)};
    if (pred != to_mv(coarse.mv)) {
        subpel_starts.push_back(pred);
    }
    SubpelMatch const fine = subpel_search(
        target,
        plane,
        {
            .starts = subpel_starts,
            .pattern = square_pattern,
            .precision = precision,
            .max_moves = 2,
        },
        sequence_.bit_depth,
        mv_cost,
        kernels
    );
    return fine.mv;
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
        }
        out.references.push_back(reference);
    }
    return out;
}

std::optional<MotionEstimate> SuperblockSearch::motion_estimate(
    PartitionBlock const& block,
    int ref
) const {
    return buffers_.motion.find(
        ref,
        block.mi_col * 4,
        block.mi_row * 4,
        block_width(block.size),
        block_height(block.size)
    );
}

void SuperblockSearch::add_reference_candidates(
    PartitionBlock const& block,
    MotionFeatures motion,
    int predictors,
    ReferencePrediction const& prediction,
    InterCandidates& candidates
) {
    auto const add = [&](InterChoice const& choice) {
        bool const known = std::ranges::any_of(candidates, [&](InterCandidate const& c) {
            return c.choice == choice;
        });
        if (!known) {
            candidates.push_back({.choice = choice});
        }
    };
    int const ref = motion.reference.ref;
    int const entries = std::min(prediction.stack.count, inter_->tools.max_drl_bits + 1);
    int const drls = std::min(entries, predictors);
    std::array<int8_t, 2> const pair{
        static_cast<int8_t>(ref),
        static_cast<int8_t>(no_ref_frame),
    };
    for (int drl = 0; drl < drls; ++drl) {
        add(codable_choice(
            {.refs = pair, .mode = PredictionMode::NearMv, .drl = static_cast<uint8_t>(drl)},
            prediction
        ));
    }
    add(codable_choice({.refs = pair, .mode = PredictionMode::GlobalMv}, prediction));
    if (std::optional<MotionEstimate> const estimate = motion_estimate(block, ref)) {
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
    for (int drl = 0; drl < drls; ++drl) {
        Mv const pred = prediction.stack.candidates[static_cast<size_t>(drl)].mv[0];
        InterChoice const choice = codable_choice(
            {
                .refs = pair,
                .mode = PredictionMode::NewMv,
                .drl = static_cast<uint8_t>(drl),
                .mv = {search_new_mv(block, ref, pred, centres), Mv{}},
            },
            prediction
        );
        if (choice.mode == PredictionMode::NewMv) {
            add(choice);
        }
    }
}

void SuperblockSearch::rank_inter_candidates(
    PartitionBlock const& block,
    std::span<ReferencePrediction const> predictions,
    InterCandidates& candidates,
    size_t keep
) {
    if (keep >= candidates.size()) {
        return;
    }
    for (InterCandidate& candidate : candidates) {
        ReferencePrediction const& prediction = predictions[first_ref(candidate.choice)];
        predict_inter_block(block, candidate.choice, 1);
        Rate const rate = rates_.inter_frame_mode_info(
            inter_block_syntax(block, candidate.choice, false, prediction)
        );
        candidate.score = satd_cost(satd_multiplier_, rate, inter_luma_satd(block));
    }
    std::ranges::stable_sort(candidates, {}, &InterCandidate::score);
    candidates.resize(keep);
}

void SuperblockSearch::search_inter(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost bound,
    RdCost& best,
    LeafOutcome& out,
    bool& saved
) {
    // The block's own area as the decoder sees it before the block.
    restore_checkpoint();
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

    std::array<ReferencePrediction, refs_per_frame> predictions{};
    InterCandidates candidates;
    for (int const ref : chosen) {
        auto const at = static_cast<size_t>(ref);
        predictions[at] = reference_prediction(block, ref);
        add_reference_candidates(
            block,
            {.block = features, .reference = inter_features.references[at], .area = {}},
            predictors,
            predictions[at],
            candidates
        );
    }

    // The prediction-cost stage: luma SATD and the mode info rate of the residual form.
    rank_inter_candidates(
        block,
        predictions,
        candidates,
        stage_size(answer.exact_count, candidates.size())
    );

    // The exact stage: each candidate skipped, then with its residual coded.
    for (InterCandidate const& candidate : candidates) {
        ReferencePrediction const& prediction = predictions[first_ref(candidate.choice)];
        predict_inter_block(block, candidate.choice, planes_);
        bool stop = false;
        for (bool const skip : {true, false}) {
            restore_checkpoint();
            LeafDecision leaf{.is_inter = true, .skip = skip, .inter = candidate.choice};
            RdCost const limit = std::min(bound, best);
            InterOutcome const coded = code_inter(block, features, prediction, leaf, limit, false);
            if (coded.cost < limit) {
                best = coded.cost;
                out = {.leaf = leaf, .has_coefficients = coded.has_coefficients};
                keep_best(saved, block, 0, planes_);
            }
            stop = !skip && coded.cost < infeasible_cost && !coded.has_coefficients
                   && answer.early_exit == EarlyExit::OnZeroResidual;
        }
        if (stop) {
            break;
        }
    }
}

RdCost SuperblockSearch::code_inter_block(
    PartitionBlock const& block,
    LeafDecision const& decided
) {
    LeafDecision leaf = decided;
    ReferencePrediction const prediction = reference_prediction(block, leaf.inter.refs[0]);
    // A cached subtree coded again next to other neighbours may see another stack, so the
    // choice is derived again (as the search derived it when it coded the subtree there).
    InterChoice const choice = codable_choice(leaf.inter, prediction);
    leaf.inter = choice;
    predict_inter_block(block, choice, planes_);
    BlockFeatures const no_features{};
    RdCost const total =
        code_inter(block, no_features, prediction, leaf, infeasible_cost, true).cost;
    NY_ASSERT(total < infeasible_cost);
    return total;
}

MvRefBlock SuperblockSearch::motion_record(PartitionBlock const& block, LeafDecision const& leaf) {
    MvRefBlock record{
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .size = block.size,
        .ref_frame = {RefFrame::Intra, RefFrame::None},
    };
    if (leaf.is_inter) {
        record.mode = leaf.inter.mode;
        record.is_inter = true;
        record.ref_frame = {ref_frame(leaf.inter.refs[0]), ref_frame(leaf.inter.refs[1])};
        record.mv = leaf.inter.mv;
    }
    return record;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
