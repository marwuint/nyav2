#pragma once

#include "Bitstream/frame_type.hpp"
#include "Codec/prediction_structure.hpp"
#include "Common/sample.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

// Rate-distortion cost: D + lambda * R in integers, as avm-enc computes it (the RDCOST macro of
// av2/encoder/rd.h), with lambda from the quantizer index as avm-enc derives it for all-intra
// coding (av2/encoder/rd.c, av2_compute_rd_mult_based_on_qindex).
//
// RDCOST(rdmult, R, D) = (R * rdmult >> 9) + (D << 7), with R a `Rate` (1/512 bit, the unit of
// Entropy/rate_estimator.hpp) and D in sixteenths of a squared sample error: a pixel-domain SSE
// counts 16 times (`pixel_distortion`), and the transform-domain error of RDOQ (Codec/rdoq.hpp)
// is about 64 times the SSE it causes, which `rdoq_multiplier` accounts for.
//
// avm-enc scales the SSE of a 10-bit block to 8 bits (>> 4) and its rdmult down by the same
// 16. Here neither is scaled: the SSE and rdmult stay at the stream's bit depth, so a 10-bit
// cost is 16 times avm-enc's, which orders candidates the same way without losing the low bits
// of small errors.

// Shifts here scale non-negative costs, rates and sample counts, where the signed operation is
// well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// A count of the range coder's `tell_frac` (1/65536 bit) as a `Rate` (1/512 bit), rounded to
// the nearest.
[[nodiscard]] constexpr Rate rate_of_tell_frac(uint64_t q16) {
    constexpr int shift = 16 - rate_shift;
    return {.value = static_cast<int32_t>((q16 + (uint64_t{1} << (shift - 1))) >> shift)};
}

// A cost D + lambda * R; lower is better.
using RdCost = int64_t;

// A cost no candidate reaches: what an infeasible choice costs.
inline constexpr RdCost infeasible_cost = std::numeric_limits<RdCost>::max() / 4;

// AVM RDDIV_BITS: the weight of the distortion in `rd_cost`.
inline constexpr int rd_dist_shift = 7;

// The multiplier of the rate term at the stream's bit depth. avm-enc:
// round(q^2 * 80 / 32 / 2^6) with q the luma DC quantizer step (3 fractional bits) of
// `qindex`; avm-enc then divides by 16 at 10 bits, which this function leaves out (see
// above).
[[nodiscard]] int64_t rd_multiplier(int qindex, BitDepth depth) NY_PRE(qindex >= 0);

// `rdmult` scaled by `scale_q4` sixteenths (a lambda offset of a decision map).
[[nodiscard]] constexpr int64_t scaled_rd_multiplier(int64_t rdmult, int scale_q4) NY_PRE(
    scale_q4 > 0
) {
    int64_t const scaled = ((rdmult * scale_q4) + 8) >> 4;
    return scaled > 0 ? scaled : 1;
}

// The unit of a lambda factor: 128 leaves a lambda as it is (the unit of avm-enc's
// rd_layer_depth_factor and SVT-AV1's rd_frame_type_factor).
inline constexpr int lambda_factor_one = 128;
inline constexpr int min_lambda_factor = 16;
inline constexpr int max_lambda_factor = 1024;

// The lambdas of one picture as multiples of what `rd_multiplier` gives its quantizer index.
struct LambdaFactors {
    // Mode decision: the rdmult of `rd_cost`, and through it every lambda below.
    int mode = lambda_factor_one;
    // The motion search's weight of a vector's rate, on top of `mode`.
    int motion = lambda_factor_one;
    // The trellis's weight of a level's rate in a luma and in a chroma block, on top of `mode`
    // (avm-enc's `plane_rd_mult`, which is in sixteenths).
    int trellis_luma = lambda_factor_one;
    int trellis_chroma = lambda_factor_one;

    friend constexpr bool operator==(LambdaFactors const&, LambdaFactors const&) = default;
};

// A value per class of pictures: {key, layer 0, ..., layer 5}.
inline constexpr size_t picture_class_count = 1 + static_cast<size_t>(max_hierarchical_levels);
template<typename T>
using PerPictureClass = std::array<T, picture_class_count>;

struct LambdaTable {
    using Row = PerPictureClass<int16_t>;
    Row mode{128, 128, 128, 128, 128, 128, 128};
    Row motion{128, 128, 128, 128, 128, 128, 128};
    Row trellis_luma{128, 128, 128, 128, 128, 128, 128};
    Row trellis_chroma{128, 128, 128, 128, 128, 128, 128};

    friend constexpr bool operator==(LambdaTable const&, LambdaTable const&) = default;
};

// The factors of one picture: a key's, or those of an inter picture's temporal layer.
[[nodiscard]] constexpr LambdaFactors lambda_factors(
    LambdaTable const& table,
    FrameType type,
    int temporal_layer
) NY_PRE(temporal_layer >= 0 && temporal_layer < max_hierarchical_levels) {
    size_t const index = type == FrameType::Key ? 0 : 1 + static_cast<size_t>(temporal_layer);
    return {
        .mode = table.mode[index],
        .motion = table.motion[index],
        .trellis_luma = table.trellis_luma[index],
        .trellis_chroma = table.trellis_chroma[index],
    };
}

// `rdmult` times `factor` / 128, rounded.
[[nodiscard]] constexpr int64_t apply_lambda_factor(int64_t rdmult, int factor) NY_PRE(
    rdmult >= 0 && factor >= min_lambda_factor && factor <= max_lambda_factor
) {
    int64_t const scaled = ((rdmult * factor) + (lambda_factor_one / 2)) / lambda_factor_one;
    return scaled > 0 ? scaled : 1;
}

// The multiplier RDOQ weighs its transform-domain distortion with, so that its costs are those
// of `rd_cost` with `rdmult` (about four times over: see above), times the plane's `factor`.
// With a factor of 128 the levels it chooses are the cheapest under the cost the search
// compares. Clamped to what RDOQ accepts.
[[nodiscard]] constexpr int64_t rdoq_multiplier(int64_t rdmult, int factor) NY_PRE(
    rdmult >= 0 && factor >= min_lambda_factor && factor <= max_lambda_factor
) {
    constexpr int64_t limit = (int64_t{1} << 32) - 1;
    // A plane factor below unity can bring 4 * rdmult back into range.
    // Only saturate early when even the smallest factor would reach the limit.
    constexpr int64_t saturates = (limit * lambda_factor_one) / (int64_t{4} * min_lambda_factor);
    return rdmult >= saturates ? limit : std::min(apply_lambda_factor(rdmult * 4, factor), limit);
}

// avm-enc's D of a pixel-domain sum of squared errors.
[[nodiscard]] constexpr int64_t pixel_distortion(int64_t sse) NY_PRE(sse >= 0) {
    return sse * 16;
}

// D + lambda * R: avm-enc's RDCOST.
[[nodiscard]] constexpr RdCost rd_cost(int64_t rdmult, Rate rate, int64_t distortion) NY_PRE(
    rdmult >= 0 && distortion >= 0
) {
    int64_t const r = (int64_t{rate.value} * rdmult) + (int64_t{1} << (rate_shift - 1));
    return (r >> rate_shift) + (distortion << rd_dist_shift);
}

// The multiplier of the rate term when the distortion is a sum of absolute transformed
// differences (the prediction-cost stage): about sqrt(lambda), in 1/256.
[[nodiscard]] int64_t satd_multiplier_q8(int64_t rdmult) NY_PRE(rdmult > 0);

// An unnormalised 8x8 Hadamard multiplies the residual L2 norm by eight.
// On thin blocks the search uses SAD, where twice the base weight fitted best.
[[nodiscard]] constexpr int64_t inter_rank_rate_scale(uint8_t level, int width, int height) {
    if (level == 0) {
        return 4;
    }
    return std::min(width, height) < 8 ? 2 : 8;
}

// SATD + sqrt(lambda) * R, in 1/256 of the SATD.
[[nodiscard]] constexpr RdCost satd_cost(int64_t satd_multiplier_q8, Rate rate, int64_t satd) {
    return (satd << 8) + ((int64_t{rate.value} * satd_multiplier_q8) >> rate_shift);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
