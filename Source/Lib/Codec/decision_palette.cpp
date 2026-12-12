#include "Codec/decision_search.hpp"

namespace nyav2::decision {

PaletteTokensSyntax SuperblockSearch::palette_tokens(
    PartitionBlock const& block,
    PaletteChoice const& choice
) const {
    return {
        .size = block.size,
        .palette_size = choice.palette.size,
        .onscreen = onscreen_size(
            block.size,
            block.mi_row,
            block.mi_col,
            sequence_.mi_rows,
            sequence_.mi_cols
        ),
        .direction = choice.direction,
    };
}

Rate SuperblockSearch::map_rate(PaletteTokensSyntax const& tokens) {
    Rate const estimate = rates_.palette_tokens(tokens, buffers_.color_map);
    if (final_) {
        account(
            estimate,
            buffers_.counter.palette_tokens(running(), tokens, buffers_.color_map),
            [&] {
                return buffers_.exact.palette_tokens(tokens, buffers_.color_map);
            }
        );
    }
    return estimate;
}

ConstPlaneView SuperblockSearch::palette_source(PartitionBlock const& block) const {
    PlaneRect const area =
        plane_area({.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}, 0);
    return std::as_const(picture_.source)
        .coded_plane(0)
        .subview(area.x, area.y, area.width, area.height);
}

// Rank by untransformed error and the actual mode and index syntax. Only the
// winner goes through the transform search alongside ordinary luma modes.
void SuperblockSearch::search_palette(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost bound,
    LumaChoice& best,
    BestState& saved
) {
    auto syntax = mode_syntax(block, {}, UvPredictionMode::Dc, false);
    if (!palette_allowed(syntax)) {
        return;
    }
    ConstPlaneView const source = palette_source(block);
    PaletteChoice selected;
    RdCost score = infeasible_cost;
    Rate selected_rate{};
    for (auto const& palette : fit_palettes(source, palette_cache(syntax), sequence_.bit_depth)) {
        syntax.palette = palette;
        Rate const mode = mode_info_estimate(syntax);
        if (cost(mode, 0) >= bound) {
            continue;
        }
        int64_t const error = palette_map(source, block.size, palette, buffers_.color_map);
        for (auto const direction : {PaletteDirection::Rows, PaletteDirection::Columns}) {
            if (direction == PaletteDirection::Columns && !palette_direction_coded(block.size)) {
                break;
            }
            PaletteChoice const choice{.palette = palette, .direction = direction};
            Rate const rate = mode + map_rate(palette_tokens(block, choice));
            RdCost const candidate = cost(rate, error);
            if (candidate < score) {
                selected = choice;
                selected_rate = rate;
                score = candidate;
            }
        }
    }
    if (selected.palette.size == 0 || cost(selected_rate, 0) >= bound) {
        return;
    }
    restore_checkpoint(saved);
    active_palette_ = selected.palette;
    static_cast<void>(palette_map(source, block.size, active_palette_, buffers_.color_map));
    LumaChoice const result = search_luma_mode(block, features, {}, selected_rate, bound, saved);
    active_palette_ = {};
    if (result.cost < best.cost) {
        best = result;
        best.palette = selected;
    }
}

} // namespace nyav2::decision
