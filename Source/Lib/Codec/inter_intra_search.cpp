#include "Codec/inter_intra_search.hpp"

#include "Codec/decision_search.hpp"

namespace nyav2::decision {

// AV2 spec 5.20.7.22 and 7.13.3.29-30. Inter-intra combines rounded samples.
// A smooth mask belongs to the plane. A wedge belongs to luma and is subsampled.
void SuperblockSearch::blend_intra_prediction(
    PartitionBlock const& block,
    InterChoice const& choice,
    int const plane,
    PlaneView const dst
) {
    if (!choice.intra) {
        std::unreachable();
    }
    int const sx = ss_x(plane);
    int const sy = ss_y(plane);
    TxBlockPlace const place{
        .plane = plane,
        .size = max_rect_tx_size(subsampled_size(block.size, sx, sy)),
        .x = block.mi_col * 4 / (1 + sx),
        .y = block.mi_row * 4 / (1 + sy),
    };
    IntraNeighbours const neighbours =
        intra_neighbours(intra_context(block, place), place.size, 0, 0, plane);
    PlaneView const intra(buffers_.prediction.data(), dst.width, dst.width, dst.height);
    predict_intra_block(
        intra,
        std::as_const(*picture_.reconstruction).coded_plane(plane),
        place.x,
        place.y,
        {
            .mode = inter_intra_prediction_mode(*choice.intra),
            .plane = plane,
            .enable_ibp = picture_.intra_edges.ibp,
            .enable_edge_filter = picture_.intra_edges.filter,
            .depth = sequence_.bit_depth,
        },
        neighbours,
        intra_kernels(*sequence_.kernels)
    );
    bool const wedge = choice.intra_wedge >= 0;
    int const w = wedge ? block_width(block.size) : dst.width;
    int const h = wedge ? block_height(block.size) : dst.height;
    MaskView const mask(buffers_.wedge_mask.data(), w, w, h);
    if (!wedge) {
        smooth_inter_intra_mask(*choice.intra, mask);
    } else if (plane == 0) {
        wedge_mask(block.size, choice.intra_wedge, 0, mask);
    }
    sequence_.kernels->blend_inter_intra(
        dst,
        intra,
        mask,
        wedge ? PlaneSubsampling{.x = sx, .y = sy} : PlaneSubsampling{}
    );
}

void SuperblockSearch::add_intra_blends(PartitionBlock const& block, size_t const count) {
    if (!wedge_allowed(block.size)) {
        return;
    }
    auto& candidates = buffers_.inter_candidates;
    for (size_t i = 0; i < count; ++i) {
        InterCandidate const single = candidates[i];
        if (single.choice.refs[0] == tip_frame || single.choice.refs[1] != no_ref_frame) {
            continue;
        }
        InterCandidate best = single;
        best.score = infeasible_cost;
        for (auto const mode :
             {InterIntraMode::Dc, InterIntraMode::Smooth, InterIntraMode::V, InterIntraMode::H}) {
            InterCandidate trial = single;
            trial.tool = InterTool::InterIntra;
            trial.choice.intra = mode;
            trial.score = inter_prediction_cost(block, trial);
            if (trial.score < best.score) {
                best = trial;
            }
        }
        candidates.push_back(best);
        // Try the best smooth mode with horizontal, vertical and diagonal boundaries.
        for (int const index : {1, 11, 20, 26, 39, 54}) {
            InterCandidate trial = best;
            trial.choice.intra_wedge = static_cast<int8_t>(index);
            trial.score = inter_prediction_cost(block, trial);
            candidates.push_back(trial);
        }
        return;
    }
}

} // namespace nyav2::decision
