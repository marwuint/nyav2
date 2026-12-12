#include "Codec/decision_search.hpp"
#include "Common/search_census.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

SuperblockSearch::LumaOutcome SuperblockSearch::code_luma_blocks(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    TxPartition partition,
    LumaTx const* fixed,
    RdCost bound
) {
    LumaOutcome out{.cost = 0};
    bool feasible = true;
    for_each_plane_tx_block(
        partition_picture_,
        block,
        0,
        partition,
        [&](TxBlockPlace const& place) {
            if (!feasible) {
                return;
            }
            int64_t const residual_sse = predict(block, place, luma);
            auto const index = static_cast<size_t>(place.index);
            TxOutcome result;
            if (fixed != nullptr) {
                std::array<TxChoice, 1> const type{fixed->types[index]};
                TxQuantizer const quantizer = ((fixed->trellis >> index) & 1U) != 0
                                                  ? TxQuantizer::Trellis
                                                  : TxQuantizer::Rounding;
                result = finish_tx_block(
                    block,
                    place,
                    luma,
                    {.types = type, .quantizer = quantizer, .bound = bound - out.cost}
                );
            } else if (inter_tx_ == InterTx::Dct) {
                constexpr std::array<TxChoice, 1> dct{};
                result =
                    finish_tx_block(block, place, luma, {.types = dct, .bound = bound - out.cost});
            } else {
                TxTypeContext const type_context = tx_type_context(place.size, luma);
                result = search_tx_types(
                    block,
                    place,
                    {
                        .block = features,
                        .is_inter = inter_block_,
                        .luma = luma,
                        .partition = partition,
                        .index = place.index,
                        .tx_size = place.size,
                        .row4 = place.row_off,
                        .col4 = place.col_off,
                        .intra_dir = type_context.intra_mode,
                        .legal = allowed_tx_types(type_context, 2),
                        .residual = ConstResidualView(
                            buffers_.residual.data(),
                            tx_width(place.size),
                            tx_width(place.size),
                            tx_height(place.size)
                        ),
                        .residual_sse = residual_sse,
                    },
                    bound - out.cost
                );
            }
            if (result.cost >= infeasible_cost) {
                feasible = false;
                return;
            }
            out.cost += result.cost;
            out.tx.types[index] = result.choice;
            out.tx.eob_sum = static_cast<uint16_t>(out.tx.eob_sum + result.eob);
            if (place.row_off == 0 && place.col_off == 0) {
                out.tx.first_coded = result.eob == 0 ? TxType::DctDct : result.choice.type;
            }
            if (result.trellis) {
                out.tx.trellis = static_cast<uint8_t>(out.tx.trellis | (1U << index));
            }
            out.has_coefficients = out.has_coefficients || result.eob > 0;
        }
    );
    if (!feasible) {
        out.cost = infeasible_cost;
    }
    return out;
}

SuperblockSearch::TxOutcome SuperblockSearch::search_tx_types(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    TxTypeFeatures const& type_features,
    RdCost bound
) {
    LumaMode const luma = type_features.luma;
    TxTypeContext const type_context = tx_type_context(place.size, luma);
    uint16_t const sub = tx_type_sub(luma, type_features.partition, place.index, inter_block_);
    DecisionKey const type_key = key(DecisionKind::TxType, block, sub);
    bool const decides = std::popcount(type_features.legal) > 1;
    TxTypeCandidates answer;
    if (decides) {
        answer = policy_.tx_types(type_features);
        record(type_key, to_answer(answer));
    }
    std::inplace_vector<TxChoice, tx_choice_capacity> choices;
    for (TxType const type : answer.items) {
        TxChoice const choice{.type = type};
        if (is_valid(type) && (type_features.legal & (1U << to_index(type))) != 0
            && !std::ranges::contains(choices, choice)) {
            choices.push_back(choice);
        }
    }
    if (choices.empty()) {
        choices.push_back(TxChoice{.type = fsc_ ? TxType::Idtx : TxType::DctDct});
    }
    size_t const primaries = choices.size();
    // The secondary transforms, on the primary types that carry one.
    // AV2 5.20.8.2. Four is the smallest eligible inter EOB. evaluate_levels
    // checks the actual EOB again after quantization, including the upper limit.
    bool const ist = secondary_tx_coded(type_context, TxType::DctDct, 4);
    DecisionKey const ist_key = key(DecisionKind::Ist, block, sub);
    IstCandidates ist_answer;
    if (ist) {
        ist_answer = policy_.ist_choices(type_features);
        record(ist_key, to_answer(ist_answer));
        for (size_t p = 0; p < primaries; ++p) {
            TxType const type = choices[p].type;
            if (!secondary_tx_coded(type_context, type, 4)) {
                continue;
            }
            int const sets = inter_block_ ? 1 : stx_set_choices(place.size, type);
            for (IstChoice const c : ist_answer.items) {
                TxChoice const choice{
                    .type = type,
                    .sec_tx_type = c.sec_tx_type,
                    .stx_set = c.stx_set,
                };
                if (is_valid(c) && int{c.stx_set} < sets
                    && !std::ranges::contains(choices, choice)) {
                    choices.push_back(choice);
                }
            }
        }
    }
    DecisionNote type_note = note(type_key, decides);
    DecisionNote ist_note = note(ist_key, ist);
    bool const logging = log_ != nullptr && !final_;
    DecisionNote* const noted = decides && logging ? &type_note : nullptr;
    DecisionNote* const ist_noted = ist && logging ? &ist_note : nullptr;
    if (noted != nullptr || ist_noted != nullptr) {
        LoggedFeatures logged_features = logged(type_features.block);
        logged_features.legal = type_features.legal;
        logged_features.luma = luma;
        logged_features.tx_partition = type_features.partition;
        logged_features.tx_index = static_cast<uint8_t>(place.index);
        logged_features.tx_size = place.size;
        logged_features.row4 = static_cast<uint8_t>(place.row_off);
        logged_features.col4 = static_cast<uint8_t>(place.col_off);
        logged_features.intra_dir = type_context.intra_mode;
        logged_features.residual_sse = type_features.residual_sse;
        if (noted != nullptr) {
            noted->features(logged_features);
            std::inplace_vector<uint8_t, luma_joint_mode_count> values;
            for (TxChoice const choice : std::span(choices).first(primaries)) {
                values.push_back(static_cast<uint8_t>(choice.type));
            }
            noted->candidates(values, answer);
        }
        if (ist_noted != nullptr) {
            ist_noted->features(logged_features);
            std::inplace_vector<uint16_t, tx_choice_capacity> values{no_ist_log_value};
            for (TxChoice const choice : std::span(choices).subspan(primaries)) {
                values.push_back(ist_log_value(choice));
            }
            ist_noted->candidates(values, ist_answer);
        }
    }
    if (inter_tx_ == InterTx::Refine && type_features.partition == TxPartition::None) {
        std::erase(choices, TxChoice{});
        if (choices.empty()) {
            return {};
        }
    }
    return finish_tx_block(
        block,
        place,
        luma,
        {
            .types = choices,
            .early_exit = answer.early_exit,
            .trellis_count = answer.refine_count,
            .refine_margin = answer.refine_margin,
            .ist_min_eob = ist_answer.exact_count,
            .bound = bound,
            .note = noted,
            .ist_note = ist_noted,
        }
    );
}

namespace {

// The search codes non-lossless, non-skipped blocks with TX_MODE_SELECT
// and the full partition set. Inter and intra have the same legal partitions.
[[nodiscard]] uint16_t legal_tx_partitions(BlockSize size) {
    static auto const masks = [] {
        std::array<uint16_t, block_size_count> bits{};
        for (size_t i = 0; i < bits.size(); ++i) {
            for (size_t p = 0; p < tx_partition_count; ++p) {
                if (tx_partition_allowed(
                        static_cast<BlockSize>(i),
                        static_cast<TxPartition>(p),
                        false
                    )) {
                    bits[i] = static_cast<uint16_t>(bits[i] | (1U << p));
                }
            }
        }
        return bits;
    }();
    return masks[to_index(size)];
}

} // namespace

SuperblockSearch::LumaChoice SuperblockSearch::search_luma_mode(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    Rate mode_rate,
    RdCost bound,
    BestState& saved
) {
    uint16_t const legal = legal_tx_partitions(block.size);
    TxPartitionCandidates answer;
    DecisionKey const partition_key =
        key(DecisionKind::TxPartition, block, tx_partition_sub(luma, inter_block_));
    bool const decides = std::popcount(legal) > 1;
    if (decides) {
        answer = policy_.tx_partitions(
            {.block = features, .is_inter = inter_block_, .luma = luma, .legal = legal}
        );
        record(partition_key, to_answer(answer));
    }
    std::inplace_vector<TxPartition, tx_partition_count> partitions;
    for (TxPartition const p : answer.items) {
        if (is_valid(p) && (legal & (1U << to_index(p))) != 0
            && std::ranges::find(partitions, p) == partitions.end()) {
            partitions.push_back(p);
        }
    }
    if (partitions.empty()) {
        partitions.push_back(static_cast<TxPartition>(std::countr_zero(legal)));
    }
    DecisionNote partition_note = note(partition_key, decides);
    bool const logging = decides && log_ != nullptr;
    if (logging) {
        LoggedFeatures logged_features = logged(features);
        logged_features.legal = legal;
        logged_features.luma = luma;
        partition_note.features(logged_features);
        std::inplace_vector<uint8_t, luma_joint_mode_count> values;
        for (TxPartition const p : partitions) {
            values.push_back(static_cast<uint8_t>(p));
        }
        partition_note.candidates(values, answer);
    }
    LumaChoice best{.cost = infeasible_cost, .luma = luma};
    bool first = true;
    census<"tx_search">();
    for (TxPartition const partition : partitions) {
        census<"tx_part">(to_index(partition));
        if (!first) {
            restore_checkpoint(saved);
        }
        first = false;
        Rate const rate = mode_rate + tx_size_rate(tx_syntax(block.size, partition));
        RdCost const header = cost(rate, 0);
        RdCost const limit = std::min(bound, best.cost);
        if (header >= limit) {
            continue;
        }
        LumaOutcome const outcome =
            code_luma_blocks(block, features, luma, partition, nullptr, limit - header);
        RdCost const total =
            outcome.cost >= infeasible_cost ? infeasible_cost : header + outcome.cost;
        if (logging) {
            partition_note.cost(static_cast<uint8_t>(partition), total);
        }
        if (total < best.cost) {
            best = {
                .cost = total,
                .luma = luma,
                .partition = partition,
                .tx = outcome.tx,
                .has_coefficients = outcome.has_coefficients,
            };
            keep_best(saved, block, 0, 1);
        }
        if (answer.early_exit == EarlyExit::OnZeroResidual && total < infeasible_cost
            && !outcome.has_coefficients) {
            break;
        }
    }
    if (best.cost < infeasible_cost) {
        census<"tx_part_win">(to_index(best.partition));
        census<"tx_part_first">(0, best.partition == partitions.front());
    }
    if (logging && best.cost < infeasible_cost) {
        partition_note.chosen(static_cast<uint8_t>(best.partition));
    }
    return best;
}

SuperblockSearch::LumaShortlist SuperblockSearch::luma_shortlist(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaModeCandidates const& answer,
    DecisionNote& note,
    bool allow_dip,
    RdCost inter_score
) {
    LumaShortlist out;
    for (LumaMode luma : answer.items) {
        // The mrl decision chooses the line.
        luma.mrl_index = 0;
        if ((luma.dip == 0 || allow_dip) && is_valid(luma)
            && std::ranges::find(out.modes, luma) == out.modes.end()) {
            out.modes.push_back(luma);
        }
    }
    if (out.modes.empty()) {
        out.modes.push_back({});
    }
    if (log_ != nullptr) {
        note.features(logged(features));
        std::inplace_vector<uint8_t, luma_candidate_count> values;
        for (LumaMode const luma : out.modes) {
            values.push_back(luma_candidate_index(luma));
        }
        note.candidates(values, answer);
    }
    IntraBlockSyntax syntax = mode_syntax(block, {}, UvPredictionMode::Dc, false);
    for (size_t i = 0; i < out.modes.size(); ++i) {
        syntax.luma = luma_mode_syntax(out.modes[i], fsc_);
        out.rates[i] = mode_info_rate(syntax);
    }
    out.order.resize(out.modes.size());
    std::ranges::iota(out.order, size_t{0});
    size_t const exact = stage_size(answer.exact_count, out.modes.size());
    bool const filter = inter_score < infeasible_cost && picture_.features.intra_inter_pruning >= 2;
    bool const rank = exact < out.modes.size() || filter;
    if (!rank && inter_score == infeasible_cost) {
        return out;
    }
    TxBlockPlace const whole{
        .plane = 0,
        .size = max_rect_tx_size(block.size),
        .x = block.mi_col * 4,
        .y = block.mi_row * 4,
    };
    uint8_t const margin = picture_.features.intra_after_inter == 2 ? 50 : 30;
    int64_t const multiplier =
        satd_multiplier_ * intra_rank_rate_scale(picture_.features, whole.size);
    std::array<RdCost, luma_candidate_count> scores{};
    for (size_t i = 0; i < out.modes.size(); ++i) {
        LumaMode const luma = out.modes[i];
        static_cast<void>(predict(block, whole, luma));
        scores[i] =
            satd_cost(multiplier, out.rates[i], satd(tx_width(whole.size), tx_height(whole.size)));
        note.prediction_cost(luma_candidate_index(luma), scores[i]);
        // With no ranking, one competitive prediction keeps the original order.
        if (!rank && within_margin(scores[i], inter_score, margin)) {
            return out;
        }
    }
    if (rank) {
        shortlist(out.order, scores, exact);
    }
    if (!rank || !within_margin(scores[out.order.front()], inter_score, margin)) {
        census<"luma_inter_pruned">();
        out.order.clear();
        return out;
    }
    if (filter || answer.exact_margin != no_margin) {
        size_t kept = 1;
        while (kept < exact
               && (!filter || within_margin(scores[out.order[kept]], inter_score, margin))
               && keep_luma_rank(
                   scores[out.order[kept]],
                   scores[out.order.front()],
                   kept,
                   answer.exact_margin
               )) {
            ++kept;
        }
        out.order.resize(kept);
    }
    return out;
}

void SuperblockSearch::plain_stage(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaShortlist& list,
    LumaModeCandidates const& answer,
    RdCost inter_cost,
    DecisionNote& note
) {
    size_t const refine = stage_size(answer.refine_count, list.order.size());
    Rate const plain_size = tx_size_rate(tx_syntax(block.size, TxPartition::None));
    // DCT_DCT everywhere, rounded.
    LumaTx plain;
    plain.types.fill(TxChoice{});
    std::array<RdCost, luma_candidate_count> costs{};
    for (size_t const i : list.order) {
        LumaOutcome const outcome = code_luma_blocks(
            block,
            features,
            list.modes[i],
            TxPartition::None,
            &plain,
            infeasible_cost
        );
        costs[i] = cost(list.rates[i] + plain_size, 0) + outcome.cost;
        note.plain_cost(luma_candidate_index(list.modes[i]), costs[i]);
        restore_checkpoint();
    }
    refine_order(list.order, refine, [&](size_t i) {
        return costs[i];
    });
    RdCost const best = std::min(costs[list.order.front()], inter_cost);
    size_t kept = 0;
    while (kept < std::min(refine, list.order.size())
           && within_margin(costs[list.order[kept]], best, answer.refine_margin)) {
        ++kept;
    }
    list.order.resize(kept);
}

SuperblockSearch::LumaChoice SuperblockSearch::search_luma(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost inter_cost,
    RdCost bound
) {
    DecisionKey const luma_key = key(DecisionKind::LumaMode, block);
    bool allow_dip = false;
    if (tools_.enable_intra_dip) {
        IntraBlockSyntax dc;
        dc.tools = tools_;
        dc.size = block.size;
        allow_dip = dip_allowed(dc);
    }
    LumaModeCandidates const answer =
        policy_.luma_modes({.block = features, .dip_allowed = allow_dip});
    record(luma_key, to_answer(answer));
    int const prune =
        answer.exact_count == all_candidates ? 0 : picture_.features.intra_inter_pruning;
    // Half a bit per luma sample at the current lambda. Screen pictures
    // still need the independent palette and identity transform trials.
    if (prune != 0 && features.inter_skip && !tools_.allow_screen_content_tools
        && inter_cost <= rdmult_ * block_width(block.size) * block_height(block.size) / 2) {
        census<"intra_skip_exit">();
        return {};
    }
    DecisionNote luma_note = note(luma_key);
    RdCost inter_score = infeasible_cost;
    if (picture_.features.intra_after_inter >= 2
        && (answer.refine_margin != no_margin || prune >= 2) && inter_cost < infeasible_cost
        && !buffers_.inter_candidates.empty()) {
        // The inter rank stage leaves the cheapest luma SATD plus mode rate first.
        // An unranked list has zero scores.
        RdCost const score = buffers_.inter_candidates.front().score;
        if (score > 0) {
            inter_score = score;
        }
    }
    LumaShortlist list = luma_shortlist(block, features, answer, luma_note, allow_dip, inter_score);
    if (list.order.empty() && !tools_.allow_screen_content_tools) {
        return {};
    }
    push_checkpoint(block, 0, 1);
    size_t const refine = stage_size(answer.refine_count, list.order.size());
    // The best inter candidate's exact cost competes in the plain stage when known.
    bool const margin = answer.refine_margin != no_margin
                        && (list.order.size() > 1 || inter_cost < infeasible_cost);
    if ((refine < list.order.size() || margin) && !list.order.empty()) {
        census<"luma_plain">(0, list.order.size());
        plain_stage(block, features, list, answer, inter_cost, luma_note);
    }
    census<"luma_blocks">();
    census<"luma_modes">(0, list.modes.size());
    census<"luma_refined">(0, list.order.size());
    LumaChoice best;
    bool first = true;
    BestState saved;
    for (size_t const i : list.order) {
        if (!first) {
            restore_checkpoint(saved);
        }
        first = false;
        LumaChoice const choice = search_luma_mode(
            block,
            features,
            list.modes[i],
            list.rates[i],
            std::min(bound, best.cost),
            saved
        );
        if (log_ != nullptr) {
            luma_note.cost(luma_candidate_index(list.modes[i]), choice.cost);
        }
        if (choice.cost < best.cost) {
            best = choice;
        }
    }
    // AV2 spec 5.20.5.5 and 5.20.8.2. Compare the best plain predictor with
    // the same mode using identity transforms throughout the luma block.
    if (tools_.allow_screen_content_tools && fsc_allowed(tools_, block.size)) {
        restore_checkpoint(saved);
        fsc_ = true;
        LumaMode const mode = best.cost < infeasible_cost ? best.luma : LumaMode{};
        Rate const rate = mode_info_rate(mode_syntax(block, mode, UvPredictionMode::Dc, false));
        LumaChoice const choice =
            search_luma_mode(block, features, mode, rate, std::min(bound, best.cost), saved);
        if (choice.cost < best.cost) {
            best = choice;
            best.fsc = true;
        }
        fsc_ = false;
    }
    if (tools_.allow_screen_content_tools && sequence_.palette) {
        search_palette(block, features, std::min(bound, best.cost), best, saved);
    }
    if (best.cost >= infeasible_cost) {
        restore_checkpoint();
        pop_checkpoint();
        return best;
    }
    census<"luma_win">();
    census<"luma_first">(0, !list.order.empty() && list.modes[list.order.front()] == best.luma);
    luma_note.chosen(luma_candidate_index(best.luma));
    if (tools_.enable_mrls && is_directional_mode(best.luma.mode)) {
        search_mrl(block, features, bound, best, saved);
    }
    take_best(saved);
    pop_checkpoint();
    return best;
}

void SuperblockSearch::search_mrl(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost bound,
    LumaChoice& best,
    BestState& saved
) {
    DecisionKey const mrl_key = key(DecisionKind::Mrl, block);
    MrlCandidates const answer = policy_.mrl_lines({.block = features, .luma = best.luma});
    record(mrl_key, to_answer(answer));
    DecisionNote mrl_note = note(mrl_key);
    // Line 0 is coded already.
    std::inplace_vector<uint8_t, mrl_line_count> lines{0};
    for (uint8_t const line : answer.items) {
        if (line < mrl_line_count && !std::ranges::contains(lines, line)) {
            lines.push_back(line);
        }
    }
    if (log_ != nullptr) {
        LoggedFeatures logged_features = logged(features);
        logged_features.luma = best.luma;
        mrl_note.features(logged_features);
        mrl_note.candidates(lines, answer);
        mrl_note.cost(0, best.cost);
    }
    LumaMode const base = best.luma;
    // Rank against the already coded line too. A win for line 0 needs no more transforms.
    size_t const exact = stage_size(answer.exact_count, lines.size());
    if (exact < lines.size()) {
        restore_checkpoint(saved);
        TxBlockPlace const whole{
            .plane = 0,
            .size = max_rect_tx_size(block.size),
            .x = block.mi_col * 4,
            .y = block.mi_row * 4,
        };
        int64_t const multiplier =
            satd_multiplier_ * intra_rank_rate_scale(picture_.features, whole.size);
        std::array<RdCost, mrl_line_count> scores{};
        for (uint8_t const line : lines) {
            LumaMode luma = base;
            luma.mrl_index = line;
            Rate const rate = mode_info_rate(mode_syntax(block, luma, UvPredictionMode::Dc, false));
            static_cast<void>(predict(block, whole, luma));
            scores[line] =
                satd_cost(multiplier, rate, satd(tx_width(whole.size), tx_height(whole.size)));
            mrl_note.prediction_cost(line, scores[line]);
        }
        for (size_t i = 0; i < exact; ++i) {
            auto const remaining = std::span(lines).subspan(i);
            auto const winner = std::ranges::min_element(remaining, {}, [&](uint8_t line) {
                return scores[line];
            });
            std::swap(lines[i], *winner);
        }
        lines.resize(exact);
    }
    for (uint8_t const line : lines) {
        if (line == 0) {
            continue;
        }
        LumaMode const luma{.mode = base.mode, .angle_delta = base.angle_delta, .mrl_index = line};
        restore_checkpoint(saved);
        Rate const rate = mode_info_rate(mode_syntax(block, luma, UvPredictionMode::Dc, false));
        LumaChoice const choice =
            search_luma_mode(block, features, luma, rate, std::min(bound, best.cost), saved);
        mrl_note.cost(line, choice.cost);
        if (choice.cost < best.cost) {
            best = choice;
        }
    }
    mrl_note.chosen(best.luma.mrl_index);
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
