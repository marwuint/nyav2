#pragma once

#include "Globals/contracts.hpp"

#include <cstdint>
#include <span>

namespace nyav2 {

// Sub-sample interpolation filters of inter prediction (AV2 spec 7.13.3.18).

// The spec's `interpolation_filter` values 0 to 3 (6.17.5.1). The values equal AVM's
// EIGHTTAP_REGULAR, EIGHTTAP_SMOOTH, MULTITAP_SHARP and BILINEAR. SWITCHABLE (4) is a frame
// header value, never a block's filter, so it has no enumerator.
enum class InterpFilter : uint8_t {
    EightTap,
    EightTapSmooth,
    EightTapSharp,
    Bilinear,
};

inline constexpr int interp_filter_count = 4;

[[nodiscard]] constexpr bool is_valid(InterpFilter filter) {
    return static_cast<int>(filter) < interp_filter_count;
}

// Every kernel has 8 taps. Tap t weighs the sample at offset t - 3 from the position.
inline constexpr int subpel_taps = 8;

// Sub-sample phases: positions in 1/16 of a sample (SUBPEL_BITS = 4).
inline constexpr int subpel_bits = 4;
inline constexpr int subpel_phases = 1 << subpel_bits; // NOLINT(bugprone-signed-bitwise)

// The taps of every kernel sum to 1 << filter_bits (FILTER_BITS).
inline constexpr int filter_bits = 7;

using SubpelKernel = std::span<int16_t const, subpel_taps>;

// The kernel for `phase` of `filter` along a block dimension of `size` samples: row
// `filter` of the spec's Subpel_Filters, except that a dimension of 4 or fewer samples
// takes the four-tap set 4 for EIGHTTAP and EIGHTTAP_SHARP and set 5 for EIGHTTAP_SMOOTH.
// `size` is the width for the horizontal kernel and the height for the vertical one.
[[nodiscard]] SubpelKernel subpel_kernel(InterpFilter filter, int size, int phase) NY_PRE(
    is_valid(filter) && size >= 1 && phase >= 0 && phase < subpel_phases
);

} // namespace nyav2
