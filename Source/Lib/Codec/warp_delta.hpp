#pragma once

#include "Codec/warp_search.hpp"

namespace nyav2 {

// Index zero signals a rotation/zoom, index one a full affine model.
// The search uses high precision (1/64 steps) for both.
struct WarpDelta {
    uint8_t index = 0;
    std::array<int, 4> steps{};
    friend constexpr bool operator==(WarpDelta const&, WarpDelta const&) = default;
};

[[nodiscard]] WarpDelta gradient_warp_delta(
    ConstPlaneView src,
    ConstPlaneView prediction,
    WarpDelta initial
) NY_PRE(src.width == prediction.width && src.height == prediction.height && initial.index < 2);

[[nodiscard]] WarpModel delta_warp_model(
    WarpBlock block,
    Mv mv,
    WarpModel base,
    WarpDelta delta
) NY_PRE(warp_block_valid(block) && delta.index < 2);

[[nodiscard]] std::optional<WarpModel> extended_model(
    MvPredBlock const& target,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    WarpContext const& context,
    MvCandidate const& candidate,
    Mv mv
) NY_PRE(mv_pred_block_valid(target, frame) && mv_ref_grid_valid(grid));

} // namespace nyav2
