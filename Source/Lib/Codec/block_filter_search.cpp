#include "Codec/block_filter_search.hpp"

#include "Codec/decision_search.hpp"

#include <algorithm>

namespace nyav2::decision {

// Each survivor keeps one slot. Compare the three filters by luma SATD and mode
// rate (including the filter context) before the exact stage tries the residual.
void SuperblockSearch::choose_block_filters(PartitionBlock const& block) {
    auto& candidates = buffers_.inter_candidates;
    for (InterCandidate& candidate : candidates) {
        if (candidate.choice.refs[0] == tip_frame || candidate.choice.refinemv != RefineMv::Off
            || candidate.choice.motion >= MotionMode::LocalWarp
            || !switchable_block(block.size, candidate.choice.mode, candidate.choice.skip_mode)) {
            continue;
        }
        InterCandidate trial = candidate;
        for (auto const filter : {InterpFilter::EightTapSmooth, InterpFilter::EightTapSharp}) {
            trial.choice.filter = filter;
            trial.score = inter_prediction_cost(block, trial);
            if (trial.score < candidate.score) {
                candidate = trial;
            }
        }
    }
    // Only a few survivors. Keep ranking order on ties without a temporary buffer.
    for (auto it = candidates.begin(); it != candidates.end(); ++it) {
        auto const pos = std::upper_bound(
            candidates.begin(),
            it,
            it->score,
            [](RdCost cost, InterCandidate const& c) {
                return cost < c.score;
            }
        );
        std::rotate(pos, it, it + 1);
    }
}

} // namespace nyav2::decision
