#pragma once

#include "Entropy/inter_mode_writer.hpp"

namespace nyav2::decision {

// AV2 spec 5.20.7.13. The base list codes a difference, the other projects it.
struct JointProjection {
    size_t base = 0;
    int numerator = 0;
    int denominator = 0;
};

[[nodiscard]] JointProjection joint_projection(
    InterFrameTools const& tools,
    std::array<int8_t, 2> refs
);
[[nodiscard]] Mv projected_difference(
    JointProjection projection,
    Mv diff,
    int scale,
    bool adaptive
);
[[nodiscard]] Mv adaptive_difference(Mv diff);

// Correct a parity mismatch by changing the last magnitude by one step.
void settle_sign(MvdSyntax& syntax);

} // namespace nyav2::decision
