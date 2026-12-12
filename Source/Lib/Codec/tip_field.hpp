#pragma once

#include "Inter/mv_prediction.hpp"

namespace nyav2 {

// AV2 spec 7.10.2-5, for the encoder's ProjStep of one.
void setup_tip_field(MotionField& field, int offset, bool fill) NY_PRE(
    offset > 0 && offset <= max_frame_distance
);

[[nodiscard]] std::array<Mv, 2> tip_vectors(
    MvPredFrame const& frame,
    MotionField const& field,
    int y8,
    int x8,
    Mv base
);

} // namespace nyav2
