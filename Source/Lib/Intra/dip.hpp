#pragma once

#include "Intra/intra_predictors.hpp"

namespace nyav2 {

// One-based in mode decisions. Zero is ordinary prediction, 1..6 select a matrix,
// 7..12 select the same matrices with dip_transpose set.
inline constexpr uint8_t dip_matrices = 6;
inline constexpr uint8_t dip_choices = 2 * dip_matrices;

using DipFeatures = std::span<Sample const, 11>;
using DipOutput = std::span<Sample, 64>;
using DipMatrixFn = void (*)(DipFeatures, DipOutput, unsigned, BitDepth);

[[nodiscard]] constexpr bool dip_matrix_args_valid(unsigned mode) {
    return mode < dip_matrices;
}

// AV2 spec 7.13.2.5. Input features have the bit depth of the source samples.
void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) NY_PRE(
    dip_matrix_args_valid(mode)
);

namespace avx2 {
void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) NY_PRE(
    dip_matrix_args_valid(mode)
);
}

namespace avx512 {
void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) NY_PRE(
    dip_matrix_args_valid(mode)
);
}

// AV2 spec 7.13.2.3. Each edge extends a quarter of its length beyond the block.
void predict_dip(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, uint8_t dip, BitDepth depth, DipMatrixFn matrix = dip_matrix) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.lead >= 1 && above.end() >= dst.width + dst.width / 4) NY_PRE(left.end() >= dst.height + dst.height / 4) NY_PRE(dip > 0 && dip <= dip_choices);

} // namespace nyav2
