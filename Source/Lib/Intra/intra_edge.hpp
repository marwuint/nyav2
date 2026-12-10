#pragma once

#include "Common/sample.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Smoothing of the reference edges before directional intra prediction.

// AVM: the edge buffer of av2_filter_intra_edge_high_c. The longest edge filtered is one
// above-left sample plus 64 above and 64 above-right samples.
inline constexpr size_t intra_edge_max_samples = 129;

// AVM: filt_type. `Smooth` when the block above or to the left uses a smooth intra mode.
enum class IntraEdgeFilterType : uint8_t {
    Normal,
    Smooth,
};

// AVM: intra_edge_filter_strength. Filter strength 0 (off) to 3 for an edge of a block of
// `width` x `height` predicted `delta` degrees away from that edge's axis. Only the sum of
// width and height matters, so the left edge may pass them in either order.
[[nodiscard]] int intra_edge_filter_strength(
    int width,
    int height,
    int delta,
    IntraEdgeFilterType type
) NY_PRE(width > 0 && height > 0);

// AVM: av2_filter_intra_edge_high_c. Filters `edge` in place with the 5-tap kernel of
// `strength`, replicating the end samples. The first sample is left unchanged. Strength 0
// changes nothing.
void filter_intra_edge(std::span<Sample> edge, int strength) NY_PRE(
    edge.size() <= intra_edge_max_samples
) NY_PRE(strength >= 0 && strength <= 3);

// The type of `filter_intra_edge` and of its variants.
using FilterIntraEdgeFn = void (*)(std::span<Sample> edge, int strength);

// The AVX2 variant (intra_edge_avx2.cpp): the same contract and output.
namespace avx2 {

void filter_intra_edge(std::span<Sample> edge, int strength) NY_PRE(
    edge.size() <= intra_edge_max_samples
) NY_PRE(strength >= 0 && strength <= 3);

} // namespace avx2

// The AVX-512 variant (intra_edge_avx512.cpp): the same contract and output.
namespace avx512 {

void filter_intra_edge(std::span<Sample> edge, int strength) NY_PRE(
    edge.size() <= intra_edge_max_samples
) NY_PRE(strength >= 0 && strength <= 3);

} // namespace avx512

// AVM: filter_intra_edge_corner_high. The filtered above-left sample from the unfiltered
// above-left sample and its neighbours on the above and left edges. The caller stores the
// result as the above-left sample of both edges.
[[nodiscard]] Sample filter_intra_edge_corner(Sample above_left, Sample above, Sample left);

} // namespace nyav2
