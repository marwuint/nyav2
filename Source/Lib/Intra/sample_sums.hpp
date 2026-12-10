#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Bins of the gradient direction histogram: the edge orientations 0, 22.5, ..., 157.5 degrees
// in the angle convention of the intra modes (90 vertical, 180 = 0 horizontal).
inline constexpr size_t gradient_bins = 8;

// Per-sample terms of the source statistics the mode decision's candidate policy reads (it
// builds them in `Codec/candidate_policy.hpp`): each sample's differences to its right and
// lower neighbours, held to the plane at its right and bottom edge.
struct SampleSums {
    uint64_t sum = 0;
    uint64_t sum_squares = 0;
    uint64_t gradient_x = 0;
    uint64_t gradient_y = 0;
    std::array<uint64_t, gradient_bins> gradient_histogram{};

    SampleSums& operator+=(SampleSums const& other);
};

// True when `sample_sums` accepts these arguments: a non-empty rectangle inside `plane`. O(1).
[[nodiscard]] constexpr bool sample_sums_args_valid(
    ConstPlaneView plane,
    int x,
    int y,
    int width,
    int height
) {
    return x >= 0 && y >= 0 && width > 0 && height > 0 && x + width <= plane.width
           && y + height <= plane.height;
}

// The sums over the `width` x `height` samples at (x, y) of `plane`.
[[nodiscard]] SampleSums sample_sums(
    ConstPlaneView plane,
    int x,
    int y,
    int width,
    int height
) NY_PRE(sample_sums_args_valid(plane, x, y, width, height));

// The type of `sample_sums` and of its variants.
using SampleSumsFn = SampleSums (*)(ConstPlaneView plane, int x, int y, int width, int height);

// The AVX2 variant (sample_sums_avx2.cpp): the same contract and output.
namespace avx2 {

[[nodiscard]] SampleSums sample_sums(
    ConstPlaneView plane,
    int x,
    int y,
    int width,
    int height
) NY_PRE(sample_sums_args_valid(plane, x, y, width, height));

} // namespace avx2

// The AVX-512 variant (sample_sums_avx512.cpp): the same contract and output; a rectangle
// narrower than 16 samples runs the AVX2 one.
namespace avx512 {

[[nodiscard]] SampleSums sample_sums(
    ConstPlaneView plane,
    int x,
    int y,
    int width,
    int height
) NY_PRE(sample_sums_args_valid(plane, x, y, width, height));

} // namespace avx512

} // namespace nyav2
