#pragma once

#include "Inter/mv_prediction.hpp"

#include <optional>

namespace nyav2 {

struct WarpContext {
    std::array<bool, 2> found{};
    int count = 0;
    int row_offset = 0;
    int col_offset = 0;
};

[[nodiscard]] WarpContext warp_context(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid
) NY_PRE(mv_pred_block_valid(block, frame) && mv_ref_grid_valid(grid));

// Keep even the subsampled planes on the 8x8 warp filter.
[[nodiscard]] constexpr bool warp_search_size(BlockSize size) {
    return block_width(size) >= 16 && block_height(size) >= 16;
}

[[nodiscard]] std::optional<WarpModel> local_warp_candidate(
    MvPredBlock const& block,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    WarpContext const& context,
    Mv mv
) NY_PRE(mv_pred_block_valid(block, frame) && mv_ref_grid_valid(grid));

[[nodiscard]] Mv warp_sub_mv(WarpModel const& model, int x, int y);

void predict_warp(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    PlaneView dst,
    BitDepth depth,
    WarpKernels const& kernels
) NY_PRE(dst.width == target.pred.width && dst.height == target.pred.height);

} // namespace nyav2
