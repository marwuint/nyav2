#include "Codec/warp_search.hpp"

#include "Codec/decision_search.hpp"

#include <algorithm>
#include <cstdint>

namespace nyav2 {

// AV2 spec 7.11.2 and 7.11.4. The four probes can count a neighbour twice.
// The first match also supplies the fallback position for EXTENDWARP.
WarpContext warp_context(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid
) {
    WarpContext out;
    bool const border = block.mi_row % block_height_mi(frame.sb_size) == 0;
    auto const scan = [&](int dr, int dc) {
        if (dr < 0 && border) {
            dc -= block.mi_col % 2;
        }
        int const row = block.mi_row + dr;
        int const col = block.mi_col + dc;
        auto const& t = block.tile;
        if (row < t.row_start || col < t.col_start || row >= t.row_end || col >= t.col_end) {
            return;
        }
        auto const* n = grid.block_at(row, col);
        if (!n || !n->is_inter) {
            return;
        }
        if (std::ranges::contains(n->ref_frame, block.ref_frame[0])) {
            if (!out.found[0]) {
                out.row_offset = dr;
                out.col_offset = dc;
            }
            out.found[0] = true;
            out.count += n->is_warp ? 1 : 0;
        }
        out.found[1] |= std::ranges::contains(n->ref_frame, block.ref_frame[1]);
    };
    int const width = block_width_mi(block.size);
    scan(block_height_mi(block.size) - 1, -1);
    scan(-1, border ? std::max(0, width - 2) : width - 1);
    scan(0, -1);
    if (width >= (border ? 4 : 2)) {
        scan(-1, 0);
    }
    return out;
}

// AV2 spec 7.12.3 and 7.13.3.23. Skip fits which need the extended filter.
std::optional<WarpModel> local_warp_candidate(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    WarpContext const& context,
    Mv mv
) {
    if (!context.found[0] || !warp_search_size(block.size)) {
        return std::nullopt;
    }
    WarpSamples const samples = find_warp_samples(block, frame, grid, 0);
    WarpBlock const target{block.mi_row, block.mi_col, block.size};
    if (!samples.count || !local_warp_args_valid(samples.used(), target, mv)) {
        return std::nullopt;
    }
    WarpModel const model = estimate_local_warp(samples.used(), target, mv);
    if (!setup_shear(model).valid) {
        return std::nullopt;
    }
    return model;
}

// AV2 spec 7.13.3.19 and 7.22, get_sub_block_warp_mv with rnd=1.
Mv warp_sub_mv(WarpModel const& model, int x, int y) {
    auto const& p = model.params;
    auto const component = [&](int a, int b, int t) {
        int64_t const v = int64_t{a} * (x + 4) + int64_t{b} * (y + 4) + t;
        return static_cast<int32_t>(
            std::clamp<int64_t>(round2_signed(v, warpedmodel_prec_bits - 3), mv_low + 1, mv_upp - 1)
        );
    };
    return {
        .row = component(p[4], p[5] - warpedmodel_one, p[1]),
        .col = component(p[2] - warpedmodel_one, p[3], p[0])
    };
}

void predict_warp(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    PlaneView dst,
    BitDepth depth,
    WarpKernels const& kernels
) {
    warp_predict(ref, model, target, {}, {}, inter_rounding(depth, false), kernels);
    for (int y = 0; y < dst.height; ++y) {
        std::ranges::transform(target.pred.row(y), dst.row(y).begin(), [&](InterPred v) {
            return static_cast<Sample>(std::clamp<int>(v, 0, max_sample(depth)));
        });
    }
}

namespace decision {

void SuperblockSearch::add_warp_candidates(PartitionBlock const& block) {
    auto& candidates = buffers_.inter_candidates;
    size_t const plain = candidates.size();
    int tried = 0;
    for (size_t i = 0; i < plain && tried < 3; ++i) {
        InterCandidate candidate = candidates[i];
        auto& choice = candidate.choice;
        if (choice.mode != PredictionMode::NewMv) {
            continue;
        }
        ++tried;
        auto const& prediction = buffers_.inter_predictions[candidate.prediction];
        auto const model = local_warp_candidate(
            prediction_block(block, choice.refs, false),
            inter_->prediction,
            motion_grid_,
            prediction.warp,
            choice.mv[0]
        );
        if (model) {
            choice.model = *model;
            choice.motion = MotionMode::LocalWarp;
            choice.mode = PredictionMode::WarpNewMv;
            candidate.tool = InterTool::Warp;
            candidate.score = inter_prediction_cost(block, candidate);
            candidates.push_back(candidate);
        }
    }
}

} // namespace decision
} // namespace nyav2
