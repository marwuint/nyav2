#include "Codec/decision_search.hpp"

namespace nyav2::decision {

// AV2 spec 5.20.5.4. Settle the difference from the current stack whenever
// the block is replayed. A key frame uses no temporal candidates or banks.
IntrabcSyntax SuperblockSearch::copy_syntax(PartitionBlock const& block, Mv mv) const {
    MvPredBlock const target{
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .size = block.size,
        .ref_frame = {RefFrame::Intra, RefFrame::None},
        .use_intrabc = true,
        .tile = mi_tile(tile_),
    };
    MvPredFrame const frame{
        .mi_rows = sequence_.mi_rows,
        .mi_cols = sequence_.mi_cols,
        .sb_size = sequence_.superblock_size,
        .frame_mv_precision = MvPrecision::OnePel,
        .frame_is_intra = true,
        .drl_reorder = picture_.frame.copy_reorder,
        .max_bvp_drl_bits_minus_1 = picture_.frame.max_bvp_drl_bits - 1,
    };
    static constexpr MvBanks banks{};
    auto const stack = find_mv_stack(target, frame, motion_grid_, coding_.motion_field, banks);
    IntrabcSyntax result{
        .tools =
            {
                .force_integer_mv = true,
                .max_bvp_drl_bits = picture_.frame.max_bvp_drl_bits,
                // On a screen key frame enable_bawp requires an explicit zero morph_pred.
                .morph_pred_allowed = sequence_.inter_tools.bawp,
            },
        .precision = MvPrecision::OnePel,
        .diff = {},
    };
    int best = std::numeric_limits<int>::max();
    for (int i = 0; i < std::min(picture_.frame.max_bvp_drl_bits + 1, stack.count); ++i) {
        Mv const pred = stack.candidates[static_cast<size_t>(i)].mv[0];
        Mv const diff = mv_difference(mv, pred, MvPrecision::OnePel, false);
        int const score = std::abs(diff.row) + std::abs(diff.col) + i;
        if (score < best && mv_difference_codable(diff, MvPrecision::OnePel, false)) {
            best = score;
            result.intrabc_mode = pred == mv;
            result.ref_mv_idx = i;
            result.diff = diff;
        }
    }
    NY_ASSERT(best < std::numeric_limits<int>::max());
    return result;
}

// Hash hits are verified over the whole source block. Also test nearby
// integer translations. Rank using the available pre-filter reconstruction.
Mv SuperblockSearch::find_copy(PartitionBlock const& block) const {
    BlockRect const rect{.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size};
    PlaneRect const area = plane_area(rect, 0);
    if (area.width != block_width(block.size) || area.height != block_height(block.size)
        || area.width < 8 || area.height < 8 || area.width > 64 || area.height > 64
        || block.size == BlockSize::Block64x64) {
        return {};
    }
    auto const original = std::as_const(picture_.source).coded_plane(0);
    auto const current = original.subview(area.x, area.y, area.width, area.height);
    auto const rec = std::as_const(*picture_.reconstruction).coded_plane(0);
    Mv selected{};
    int64_t best = std::numeric_limits<int64_t>::max();
    auto const consider = [&](int x, int y, bool exact) {
        Mv const mv{.row = (y - area.y) * 8, .col = (x - area.x) * 8};
        if (!copy_reference_allowed(rect, mv, mi_tile(tile_), sb_mi())) {
            return;
        }
        if (exact
            && sequence_.kernels->sse(current, original.subview(x, y, area.width, area.height))
                   != 0) {
            return;
        }
        int64_t const error =
            sequence_.kernels->sse(current, rec.subview(x, y, area.width, area.height));
        if (error < best) {
            best = error;
            selected = mv;
        }
    };
    int cell = (block.mi_row * sequence_.mi_cols) + block.mi_col;
    for (int probe = 0; probe < 32 && best != 0; ++probe) {
        cell = coding_.copies.previous(cell);
        if (cell < 0) {
            break;
        }
        consider((cell % sequence_.mi_cols) * 4, (cell / sequence_.mi_cols) * 4, true);
    }
    for (int delta = 0; delta <= 16 && best != 0; delta += 2) {
        consider(area.x - area.width - delta, area.y, false);
        consider(area.x, area.y - area.height - delta, false);
    }
    return selected;
}

RdCost SuperblockSearch::code_copy(PartitionBlock const& block, LeafDecision const& leaf) {
    Mv const mv = leaf.inter.mv[0];
    int const planes = block.tree_type == TreeType::Luma ? 1 : planes_;
    auto syntax = mode_syntax(block, {}, UvPredictionMode::Dc, planes > 1);
    syntax.use_intrabc = true;
    syntax.skip = true;
    syntax.intrabc = copy_syntax(block, mv);
    if (final_) {
        superblock_.copy_modes.push_back(syntax.intrabc);
    }
    Rate const rate = mode_info_rate(syntax);
    for (int plane = 0; plane < planes; ++plane) {
        int const sx = 1 + ss_x(plane);
        int const sy = 1 + ss_y(plane);
        int const w = block_width(block.size) / sx;
        int const h = block_height(block.size) / sy;
        auto const reference = std::as_const(*picture_.reconstruction)
                                   .coded_plane(plane)
                                   .subview(
                                       ((block.mi_col * 4) + (mv.col / 8)) / sx,
                                       ((block.mi_row * 4) + (mv.row / 8)) / sy,
                                       w,
                                       h
                                   );
        auto& dst = buffers_.inter_prediction[static_cast<size_t>(plane)];
        for (int y = 0; y < h; ++y) {
            std::ranges::copy(reference.row(y), dst.begin() + (ptrdiff_t{y} * w));
        }
    }
    int64_t const error = code_inter_skip(block);
    finish_block(block, leaf);
    return cost(rate, error);
}

RdCost SuperblockSearch::search_copy(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost bound,
    LeafOutcome& out
) {
    Mv const mv = find_copy(block);
    if (mv == Mv{}) {
        return search_intra(block, features, infeasible_cost, bound, out);
    }
    push_checkpoint(block, 0, planes_);
    BestState saved;
    LeafDecision copy{.is_inter = true, .skip = true};
    copy.inter.refs = {static_cast<int8_t>(intra_frame), static_cast<int8_t>(no_ref_frame)};
    copy.inter.mode = PredictionMode::Dc;
    copy.inter.mv[0] = mv;
    RdCost const copy_cost = code_copy(block, copy);
    keep_best(saved, block, 0, planes_);
    restore_checkpoint(saved);
    RdCost const normal =
        search_intra(block, features, infeasible_cost, std::min(bound, copy_cost), out);
    if (normal < copy_cost) {
        keep_best(saved, block, 0, planes_);
    } else {
        out = {.leaf = copy, .has_coefficients = false};
    }
    take_best(saved);
    pop_checkpoint();
    return std::min(copy_cost, normal);
}

} // namespace nyav2::decision
