#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <compare>
#include <cstdint>
#include <limits>

// ExactRate-distortion cost of mode decision: D + lambda * R in integers, with lambda from the
// quantizer index as avm-enc derives it (av2/encoder/rd.c, av2_compute_rd_mult_based_on_qindex
// for all-intra coding, and the RDCOST macro of rd.h).
//
// avm-enc computes RDCOST(rdmult, R, D) = (R * rdmult >> 9) + (D << 7), with R in 1/512 bit and
// D = 16 * SSE, where the SSE of a 10-bit block is first scaled to 8 bits (>> 4) and rdmult is
// scaled down by the same 16. Here neither is scaled: the SSE and rdmult stay at the
// stream's bit depth, so a 10-bit cost is 16 times avm-enc's, which orders candidates the same
// way without losing the low bits of small errors.

// Shifts here scale non-negative costs, rates and sample counts, where the signed operation is
// well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// A rate in 1/65536 bit, the unit of the range coder's `tell_frac`. The estimator of
// Entropy/rate_estimator.hpp has its own `Rate` in 1/512 bit; mode decision moves to that one
// when it adopts the estimator (ticket 63).
struct ExactRate {
    int64_t q16 = 0;

    friend constexpr ExactRate operator+(ExactRate a, ExactRate b) {
        return {a.q16 + b.q16};
    }

    friend constexpr ExactRate operator-(ExactRate a, ExactRate b) {
        return {a.q16 - b.q16};
    }

    constexpr ExactRate& operator+=(ExactRate other) {
        q16 += other.q16;
        return *this;
    }

    friend constexpr auto operator<=>(ExactRate, ExactRate) = default;
};

inline constexpr int rate_fraction_bits = 16;

// A cost D + lambda * R; lower is better.
using RdCost = int64_t;

// A cost no candidate reaches: what an infeasible choice costs.
inline constexpr RdCost infeasible_cost = std::numeric_limits<RdCost>::max() / 4;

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

// D + lambda * R: avm-enc's RDCOST with D = 16 * sse.
[[nodiscard]] constexpr RdCost rd_cost(int64_t rdmult, ExactRate rate, int64_t sse) NY_PRE(
    rdmult > 0 && sse >= 0
) {
    int64_t const rate_term =
        ((rate.q16 * rdmult) + (int64_t{1} << (rate_fraction_bits - 1))) >> rate_fraction_bits;
    return (sse << 11) + rate_term;
}

// The multiplier of the rate term when the distortion is a sum of absolute transformed
// differences (the prediction-cost stage): about sqrt(lambda), in 1/256.
[[nodiscard]] int64_t satd_multiplier_q8(int64_t rdmult) NY_PRE(rdmult > 0);

// SATD + sqrt(lambda) * R, in 1/256 of the SATD.
[[nodiscard]] constexpr RdCost satd_cost(int64_t satd_multiplier_q8, ExactRate rate, int64_t satd) {
    return (satd << 8) + ((rate.q16 * satd_multiplier_q8) >> rate_fraction_bits);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
