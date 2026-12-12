#include "Codec/mv_precision_search.hpp"

#include "Codec/decision_search.hpp"

#include <algorithm>
#include <cstdlib>

namespace nyav2::decision {

std::optional<Mv> rounded_new_mv(Mv const mv, Mv const pred, MvPrecision const precision) {
    Mv const base = new_mv_predictor(pred, precision);
    Mv diff{.row = mv.row - base.row, .col = mv.col - base.col};
    if (!is_precision_compliant(diff, precision)) {
        if (std::abs(diff.row) >= mv_upp || std::abs(diff.col) >= mv_upp) {
            return std::nullopt;
        }
        diff = lower_mv_precision(diff, precision);
    }
    Mv const rounded{.row = base.row + diff.row, .col = base.col + diff.col};
    if (!mv_difference_codable(diff, precision, false) || std::abs(rounded.row) >= mv_upp
        || std::abs(rounded.col) >= mv_upp) {
        return std::nullopt;
    }
    return rounded;
}

void SuperblockSearch::add_precision_candidates(
    PartitionBlock const& block,
    size_t const count,
    InterToolPlan const& plan
) {
    using enum MvPrecision;
    auto& candidates = buffers_.inter_candidates;
    size_t tried = 0;
    for (size_t i = 0; i < count && tried < plan.flex_mvres; ++i) {
        InterCandidate const original = candidates[i];
        if (!has_newmv(original.choice.mode)) {
            continue;
        }
        auto const& prediction = buffers_.inter_predictions[original.prediction];
        auto const& diffs =
            inter_block_syntax(block, original.choice, false, prediction).inter.diffs;
        // Fast AMVR (VTM EncCu): skip below two quarter samples, reuse the searched
        // vectors, and gate further steps on the full-sample prediction cost.
        if (std::ranges::none_of(diffs, [](std::optional<Mv> const& diff) {
                return diff && std::max(std::abs(diff->row), std::abs(diff->col)) >= 4;
            })) {
            continue;
        }
        ++tried;
        auto const offer = [&](MvPrecision const precision) {
            InterCandidate next = original;
            next.choice.precision = precision;
            next.choice = codable_choice(next.choice, prediction, block.size);
            if (next.choice.mode != original.choice.mode) {
                return infeasible_cost;
            }
            next.tool = InterTool::Precision;
            // The mode writer costs both precision symbols, the shell and the signs.
            next.score = inter_prediction_cost(block, next);
            candidates.push_back(next);
            return next.score;
        };
        RdCost const full = offer(OnePel);
        RdCost const best = candidates.front().score;
        if (within_margin(full, best, 6)) {
            offer(FourPel);
            if (inter_->tools.frame_precision != EighthPel) {
                offer(EightPel);
            }
        }
        if (inter_->tools.frame_precision == EighthPel && within_margin(full, best, 25)) {
            offer(HalfPel);
        }
    }
}

} // namespace nyav2::decision
