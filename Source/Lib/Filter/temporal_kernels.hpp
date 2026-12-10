#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>

// The sample loops of the temporal filter (Codec/temporal_filter.hpp): the per-sample weights
// of a moved block, and the weighted mean of an area's sums. They are kernels of the dispatch
// table (Kernel/kernel_table.hpp).

namespace nyav2 {

// The sums of one plane of an area: the weights of each sample and the weighted samples.
using FilterCountView = BasicPlaneView<uint16_t>;
using FilterTotalView = BasicPlaneView<uint32_t>;
using ConstFilterCountView = BasicPlaneView<uint16_t const>;
using ConstFilterTotalView = BasicPlaneView<uint32_t const>;

inline constexpr int filter_block_max_side = 16;
// The largest `strength` (libvpx's filter strength plus twice the bit depth less 8).
inline constexpr int filter_max_strength = 30;

[[nodiscard]] constexpr bool filter_add_args_valid(
    ConstPlaneView centre,
    ConstPlaneView predicted,
    FilterCountView count,
    FilterTotalView total,
    int block_weight,
    int strength
) {
    return centre.width >= 1 && centre.width <= filter_block_max_side && centre.height >= 1
           && centre.height <= filter_block_max_side && predicted.width == centre.width
           && predicted.height == centre.height && count.width == centre.width
           && count.height == centre.height && total.width == centre.width
           && total.height == centre.height && block_weight >= 0 && block_weight <= 2
           && strength >= 0 && strength <= filter_max_strength;
}

// For each sample of the moved block `predicted` against `centre` (libvpx's
// apply_temporal_filter): the squared differences of the 3x3 window around the sample, cut at
// the block's edge, give a modifier min(((3 * sum / window size) + rounding) >> strength, 16),
// and the sample adds the weight (16 - modifier) * block_weight to its `count` and the weight
// times the moved sample to its `total` (the count wraps in 16 bits). Samples are at most 12
// bits.
void filter_add(
    ConstPlaneView centre,
    ConstPlaneView predicted,
    FilterCountView count,
    FilterTotalView total,
    int block_weight,
    int strength
) NY_PRE(filter_add_args_valid(centre, predicted, count, total, block_weight, strength));

[[nodiscard]] constexpr bool filter_finish_args_valid(
    ConstFilterCountView count,
    ConstFilterTotalView total,
    PlaneView target
) {
    return count.width >= 1 && count.height >= 1 && total.width == count.width
           && total.height == count.height && target.width == count.width
           && target.height == count.height;
}

// target = (total + count / 2) / count. Every count is at least 1 and at most 255, and every
// total is at most its count times 4095, so that the mean is a sample.
void filter_finish(
    ConstFilterCountView count,
    ConstFilterTotalView total,
    PlaneView target
) NY_PRE(filter_finish_args_valid(count, total, target));

// The AVX2 variants (temporal_kernels_avx2.cpp): the same contracts and output.
namespace avx2 {

void filter_add(
    ConstPlaneView centre,
    ConstPlaneView predicted,
    FilterCountView count,
    FilterTotalView total,
    int block_weight,
    int strength
) NY_PRE(filter_add_args_valid(centre, predicted, count, total, block_weight, strength));

void filter_finish(
    ConstFilterCountView count,
    ConstFilterTotalView total,
    PlaneView target
) NY_PRE(filter_finish_args_valid(count, total, target));

} // namespace avx2

// The AVX-512 variants (temporal_kernels_avx512.cpp): the same contracts and output.
namespace avx512 {

void filter_add(
    ConstPlaneView centre,
    ConstPlaneView predicted,
    FilterCountView count,
    FilterTotalView total,
    int block_weight,
    int strength
) NY_PRE(filter_add_args_valid(centre, predicted, count, total, block_weight, strength));

void filter_finish(
    ConstFilterCountView count,
    ConstFilterTotalView total,
    PlaneView target
) NY_PRE(filter_finish_args_valid(count, total, target));

} // namespace avx512

} // namespace nyav2
