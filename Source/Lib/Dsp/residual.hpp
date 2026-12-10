#pragma once

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

// The residual of a block: the source minus its prediction, as `Residual` (int16). Source and
// prediction are samples of at most 12 bits (the difference then fits 16 bits), a block has
// at most `max_distortion_side` samples on a side, and the three views have the same size.
[[nodiscard]] constexpr bool residual_args_valid(
    ConstPlaneView source,
    ConstPlaneView prediction,
    ResidualView residual
) {
    return block_pair_args_valid(source, prediction) && residual.width == source.width
           && residual.height == source.height;
}

// A residual block of at most `max_distortion_side` samples on a side (`residual_abs_sum`).
[[nodiscard]] constexpr bool residual_view_valid(ConstResidualView residual) {
    return residual.width >= 0 && residual.height >= 0 && residual.width <= max_distortion_side
           && residual.height <= max_distortion_side;
}

// `residual` = `source` - `prediction`.
void compute_residual(ConstPlaneView source, ConstPlaneView prediction, ResidualView residual)
    NY_PRE(residual_args_valid(source, prediction, residual));

// `compute_residual`, and the sum of the squares of the residual.
[[nodiscard]] int64_t compute_residual_sse(
    ConstPlaneView source,
    ConstPlaneView prediction,
    ResidualView residual
) NY_PRE(residual_args_valid(source, prediction, residual));

// The sum of the absolute values of a residual block, any `int16_t` values.
[[nodiscard]] uint32_t residual_abs_sum(ConstResidualView residual)
    NY_PRE(residual_view_valid(residual));

// The AVX2 variants (residual_avx2.cpp): the same contracts and results.
namespace avx2 {

void compute_residual(ConstPlaneView source, ConstPlaneView prediction, ResidualView residual)
    NY_PRE(residual_args_valid(source, prediction, residual));

[[nodiscard]] int64_t compute_residual_sse(
    ConstPlaneView source,
    ConstPlaneView prediction,
    ResidualView residual
) NY_PRE(residual_args_valid(source, prediction, residual));

[[nodiscard]] uint32_t residual_abs_sum(ConstResidualView residual)
    NY_PRE(residual_view_valid(residual));

} // namespace avx2

// The AVX-512 variants (residual_avx512.cpp): the same contracts and results.
namespace avx512 {

void compute_residual(ConstPlaneView source, ConstPlaneView prediction, ResidualView residual)
    NY_PRE(residual_args_valid(source, prediction, residual));

[[nodiscard]] int64_t compute_residual_sse(
    ConstPlaneView source,
    ConstPlaneView prediction,
    ResidualView residual
) NY_PRE(residual_args_valid(source, prediction, residual));

[[nodiscard]] uint32_t residual_abs_sum(ConstResidualView residual)
    NY_PRE(residual_view_valid(residual));

} // namespace avx512

} // namespace nyav2
