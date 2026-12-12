#pragma once

#include "Common/inter_mode.hpp"
#include "Common/prediction_mode.hpp"

#include <array>

namespace nyav2::decision {

// AV2 spec 5.20.7.22, compute_prediction. All planes take the same intra mode.
[[nodiscard]] constexpr PredictionMode inter_intra_prediction_mode(InterIntraMode mode) NY_PRE(
    is_valid(mode)
) {
    constexpr std::array
        modes{PredictionMode::Dc, PredictionMode::V, PredictionMode::H, PredictionMode::Smooth};
    return modes[static_cast<size_t>(mode)];
}

} // namespace nyav2::decision
