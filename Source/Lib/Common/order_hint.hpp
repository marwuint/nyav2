#pragma once

#include <algorithm>
#include <cstdint>

// Order hints and the distance between them (AV2 spec 5.18.3.1), shared by the frame header,
// the mode info syntax and motion vector prediction.
namespace nyav2 {

// REFS_PER_FRAME: the most ranked references of a frame.
inline constexpr int refs_per_frame = 7;
// RESTRICTED_OH: the order hint of a reference a restricted frame may not use for motion.
inline constexpr int32_t restricted_order_hint = -1;
// The largest magnitude get_relative_dist returns.
inline constexpr int max_relative_dist = 127;

// relative_dist(a, b): the clipped difference, with the RESTRICTED_OH rules.
[[nodiscard]] constexpr int relative_dist(int32_t const a, int32_t const b) {
    if (a == restricted_order_hint && b == restricted_order_hint) {
        return 0;
    }
    if (a == restricted_order_hint) {
        return max_relative_dist;
    }
    if (b == restricted_order_hint) {
        return -max_relative_dist;
    }
    return static_cast<int>(
        std::clamp<int64_t>(int64_t{a} - b, -max_relative_dist, max_relative_dist)
    );
}

} // namespace nyav2
