#pragma once

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"

#include <algorithm>

namespace nyav2::decision {

// AV2 spec 5.20.7.6, needs_interp_filter for translational predictions.
[[nodiscard]] constexpr bool switchable_block(BlockSize size, PredictionMode mode, bool skip_mode) {
    return !skip_mode
           && (std::min(block_width(size), block_height(size)) < 8
               || (mode != PredictionMode::GlobalMv && mode != PredictionMode::GlobalGlobalMv));
}

} // namespace nyav2::decision
