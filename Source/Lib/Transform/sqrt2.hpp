#pragma once

#include <cstdint>

namespace nyav2 {

// AVM: NewSqrt2Bits, the precision of the 2:1 rectangle scale, and the scales themselves:
// NewSqrt2 (2^12 * sqrt(2)) for the forward transform and NewInvSqrt2 (2^12 / sqrt(2)) for the
// inverse one.
inline constexpr int sqrt2_bits = 12;
inline constexpr int64_t sqrt2_scale = 5793;
inline constexpr int64_t inv_sqrt2_scale = 2896;

} // namespace nyav2
