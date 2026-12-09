#pragma once

#include "Common/sample.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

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

// The multiplier RDOQ weighs its transform-domain distortion with, so that its costs are those
// of `rd_cost` with `rdmult` (about four times over: see above). avm-enc multiplies by 17/16
// for luma and 13/16 for chroma on top (`plane_rd_mult`); this one does not, so the levels it
// chooses are the cheapest under the cost the search compares. Clamped to what RDOQ accepts.
[[nodiscard]] constexpr int64_t rdoq_multiplier(int64_t rdmult) NY_PRE(rdmult >= 0) {
    constexpr int64_t limit = (int64_t{1} << 32) - 1;
    return rdmult < limit / 4 ? rdmult * 4 : limit;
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

// SATD + sqrt(lambda) * R, in 1/256 of the SATD.
[[nodiscard]] constexpr RdCost satd_cost(int64_t satd_multiplier_q8, Rate rate, int64_t satd) {
    return (satd << 8) + ((int64_t{rate.value} * satd_multiplier_q8) >> rate_shift);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
