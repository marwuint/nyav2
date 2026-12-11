#pragma once

#include "Common/mv.hpp"

#include <optional>

namespace nyav2::decision {

// AV2 spec 5.20.7.13. Only NEW lists lower the predictor, and only below half pel.
[[nodiscard]] constexpr Mv new_mv_predictor(Mv pred, MvPrecision precision) {
    return precision < MvPrecision::HalfPel ? lower_mv_precision(pred, precision) : pred;
}

// Round the difference around the predictor the decoder will use.
[[nodiscard]] std::optional<Mv> rounded_new_mv(Mv mv, Mv pred, MvPrecision precision);

} // namespace nyav2::decision
