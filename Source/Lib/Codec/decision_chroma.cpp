#include "Codec/decision_search.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

std::pair<PredictionMode, int> SuperblockSearch::chroma_prediction(
    UvPredictionMode uv,
    LumaMode luma
) {
    PredictionMode const mode = to_prediction_mode(uv);
    int const delta = to_index(uv) == to_index(luma.mode) ? luma.angle_delta : 0;
    return {mode, delta};
}

SuperblockSearch::ChromaOutcome SuperblockSearch::code_chroma_blocks(
    PartitionBlock const& block,
    LumaMode luma,
    UvPredictionMode uv,
    RdCost bound,
    std::optional<uint8_t> fixed
) {
    auto const [mode, delta] = chroma_prediction(uv, luma);
    ChromaOutcome out;
    RdCost& total = out.cost;
    int eob_u = 0;
    int index = 0;
    constexpr std::array<TxType, 1> dct{TxType::DctDct};
    for (int plane = 1; plane < planes_ && total < infeasible_cost; ++plane) {
        for_each_plane_tx_block(
            partition_picture_,
            block,
            plane,
            TxPartition::None,
            [&](TxBlockPlace const& place) {
                if (total >= infeasible_cost) {
                    return;
                }
                static_cast<void>(predict(block, place, mode, delta));
                NY_ASSERT(index < 8);
                auto const bit = static_cast<uint8_t>(1U << index);
                ++index;
                TxQuantizer quantizer = TxQuantizer::Search;
                if (fixed) {
                    quantizer = (*fixed & bit) != 0 ? TxQuantizer::Trellis : TxQuantizer::Rounding;
                }
                TxOutcome const result = finish_tx_block(
                    block,
                    place,
                    luma,
                    {
                        .types = dct,
                        .quantizer = quantizer,
                        .eob_u_nonzero = eob_u != 0,
                        .bound = bound - total,
                    }
                );
                if (result.cost >= infeasible_cost) {
                    total = infeasible_cost;
                    return;
                }
                total += result.cost;
                out.has_coefficients = out.has_coefficients || result.eob > 0;
                if (result.trellis) {
                    out.trellis = static_cast<uint8_t>(out.trellis | bit);
                }
                if (plane == 1) {
                    eob_u = result.eob;
                }
            }
        );
    }
    return out;
}

SuperblockSearch::ChromaShortlist SuperblockSearch::chroma_shortlist(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    ChromaModeCandidates const& answer,
    DecisionNote& note
) {
    ChromaShortlist out;
    for (UvPredictionMode const uv : answer.items) {
        if (to_index(uv) < intra_mode_count
            && std::ranges::find(out.modes, uv) == out.modes.end()) {
            out.modes.push_back(uv);
        }
    }
    if (out.modes.empty()) {
        out.modes.push_back(UvPredictionMode::Dc);
    }
    if (log_ != nullptr) {
        LoggedFeatures logged_features = logged(features);
        logged_features.luma = luma;
        note.features(logged_features);
        std::inplace_vector<uint8_t, luma_joint_mode_count> values;
        for (UvPredictionMode const uv : out.modes) {
            values.push_back(static_cast<uint8_t>(uv));
        }
        note.candidates(values, answer);
    }
    Rate const luma_only = mode_info_rate(mode_syntax(block, luma, UvPredictionMode::Dc, false));
    for (size_t i = 0; i < out.modes.size(); ++i) {
        out.rates[i] = mode_info_rate(mode_syntax(block, luma, out.modes[i], true)) - luma_only;
    }
    out.order.resize(out.modes.size());
    std::ranges::iota(out.order, size_t{0});
    size_t const exact = stage_size(answer.exact_count, out.modes.size());
    if (exact == out.modes.size()) {
        return out;
    }
    std::array<RdCost, chroma_candidate_capacity> scores{};
    for (size_t i = 0; i < out.modes.size(); ++i) {
        auto const [mode, delta] = chroma_prediction(out.modes[i], luma);
        int64_t sum = 0;
        for (int plane = 1; plane < planes_; ++plane) {
            bool done = false;
            for_each_plane_tx_block(
                partition_picture_,
                block,
                plane,
                TxPartition::None,
                [&](TxBlockPlace const& place) {
                    if (done) {
                        return;
                    }
                    done = true;
                    static_cast<void>(predict(block, place, mode, delta));
                    sum += satd(tx_width(place.size), tx_height(place.size));
                }
            );
        }
        scores[i] = satd_cost(satd_multiplier_, out.rates[i], sum);
        note.prediction_cost(static_cast<uint8_t>(out.modes[i]), scores[i]);
    }
    std::ranges::stable_sort(out.order, [&](size_t a, size_t b) {
        return scores[a] < scores[b];
    });
    out.order.resize(exact);
    return out;
}

SuperblockSearch::ChromaChoice SuperblockSearch::search_chroma(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    RdCost bound
) {
    DecisionKey const chroma_key = key(DecisionKind::ChromaMode, block);
    ChromaModeCandidates const answer = policy_.chroma_modes({.block = features, .luma = luma});
    record(chroma_key, to_answer(answer));
    DecisionNote chroma_note = note(chroma_key);
    ChromaShortlist const list = chroma_shortlist(block, features, luma, answer, chroma_note);
    push_checkpoint(block, 1, planes_);
    ChromaChoice best;
    bool first = true;
    bool saved = false;
    for (size_t const i : list.order) {
        if (!first) {
            restore_checkpoint();
        }
        first = false;
        RdCost const header = cost(list.rates[i], 0);
        RdCost const limit = std::min(bound, best.cost);
        if (header >= limit) {
            continue;
        }
        ChromaOutcome const coded = code_chroma_blocks(block, luma, list.modes[i], limit - header);
        RdCost const total = coded.cost >= infeasible_cost ? infeasible_cost : header + coded.cost;
        if (log_ != nullptr) {
            chroma_note.cost(static_cast<uint8_t>(list.modes[i]), total);
        }
        if (total < best.cost) {
            best = {
                .cost = total,
                .uv = list.modes[i],
                .has_coefficients = coded.has_coefficients,
                .trellis = coded.trellis,
            };
            keep_best(saved, block, 1, planes_);
        }
    }
    if (best.cost >= infeasible_cost) {
        restore_checkpoint();
        pop_checkpoint();
        return best;
    }
    take_best();
    pop_checkpoint();
    chroma_note.chosen(static_cast<uint8_t>(best.uv));
    return best;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
