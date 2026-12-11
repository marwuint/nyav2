#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// The vector passes of plain rounding, the quantizer the searches never lose to
// (`round_levels` in Codec/rdoq.hpp): where the block ends, the rounded level of every
// coefficient, and the TCQ indices of a block. The scalar kernels are the specification;
// `avx2::` and `avx512::` give the same results.
//
// Encoder-only code, written for this codebase: neither SVT-AV1 (no TCQ, and its
// `svt_av1_highbd_quantize_fp` rounds with a table of reciprocals instead of the lattice
// distance) nor AVM has a counterpart. The AVX2 variants follow the structure of
// `quantize_avx2.cpp` (64-bit lanes for the scaled values, the tail of a span in scalar code).

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// The fixed point of a rounding offset: 1/256 of a quantizer step.
inline constexpr int rounding_bits = 8;
// Round to the nearest reconstruction.
inline constexpr uint8_t round_to_nearest = 1 << (rounding_bits - 1);

// The plain rounding offset of each coefficient (its dead zone), in 1/256 of the distance
// between the two reconstructions around the coefficient: the upper one is chosen when the
// coefficient is at least `256 - offset` 256ths of the way to it. 128 rounds to the nearest,
// smaller values widen the dead zone. `per_position` is empty (every coefficient uses
// `uniform`) or holds one offset per coded coefficient in raster order. A rounding table or
// a model predicting the offsets plugs in here.
struct RoundingOffsets {
    std::span<uint8_t const> per_position;
    uint8_t uniform = round_to_nearest;

    [[nodiscard]] constexpr int at(int const pos) const {
        return per_position.empty() ? uniform : per_position[static_cast<size_t>(pos)];
    }
};

// The largest level plain rounding gives: 2^20 - 1, the largest a decoder accepts. With TCQ
// the largest index is as large, so level 2^19 of quantizer 1 (index 2^20 - 1) and 2^19 - 1
// of quantizer 0 (index 2^20 - 2).
inline constexpr int32_t rounding_max_level = (1 << 20) - 1;
inline constexpr int32_t rounding_max_tcq_level_0 = (1 << 19) - 1;
inline constexpr int32_t rounding_max_tcq_level_1 = 1 << 19;

// Largest scaled value (`scale_coefficients` of a coefficient of a transform block, below
// 2^52).
inline constexpr int64_t rounding_max_scaled = int64_t{1} << 52;

[[nodiscard]] constexpr bool rounding_offsets_valid(RoundingOffsets const& r, size_t const n) {
    return r.per_position.empty() || r.per_position.size() == n;
}

// One past the last scan index whose coefficient has a scaled value of at least `threshold`
// (a non-negative integer), 0 when none does. `scaled` is in raster order and `iscan` is the
// inverse scan (`ScanOrder::iscan`: scan index of each raster position), so this is what a
// walk back from the last scan index to the first value that reaches the threshold finds.
[[nodiscard]] int scan_end_scaled(
    std::span<int64_t const> scaled,
    std::span<int16_t const> iscan,
    int64_t threshold
) NY_PRE(scaled.size() == iscan.size() && threshold >= 0);

// Plain rounding without TCQ: `out[i]` is `min((scaled[i] + offset) >> 8, 2^20 - 1)` with the
// sign of `coeff[i]` (the nearest level, or the upper of the two around the coefficient when
// it is at least `256 - offset` 256ths of the way).
void round_plain_levels(
    std::span<Coeff const> coeff,
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> out
) NY_PRE(scaled.size() == coeff.size() && out.size() == coeff.size())
    NY_PRE(rounding_offsets_valid(rounding, coeff.size()));

// Plain rounding with TCQ: the unsigned level of each coefficient in quantizer 0 (even half
// steps) and in quantizer 1 (zero and the odd ones), the nearer reconstruction under the
// rounding offset of the position (`round_tcq` of Codec/rdoq.cpp).
void round_tcq_levels(
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> level0,
    std::span<int32_t> level1
) NY_PRE(level0.size() == scaled.size() && level1.size() == scaled.size())
    NY_PRE(rounding_offsets_valid(rounding, scaled.size()));

// The signed TCQ index of each level of a block: 0 for level 0, else `2 * level - quantizer`
// with the sign of the level (spec 7.14.4). `quantizer` is 0 or 1 where `levels` is not 0 and
// anything where it is.
void tcq_indices(
    std::span<Coeff const> levels,
    std::span<uint8_t const> quantizer,
    std::span<Coeff> out
) NY_PRE(quantizer.size() == levels.size() && out.size() == levels.size());

namespace avx2 {

[[nodiscard]] int scan_end_scaled(
    std::span<int64_t const> scaled,
    std::span<int16_t const> iscan,
    int64_t threshold
) NY_PRE(scaled.size() == iscan.size() && threshold >= 0);

void round_plain_levels(
    std::span<Coeff const> coeff,
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> out
) NY_PRE(scaled.size() == coeff.size() && out.size() == coeff.size())
    NY_PRE(rounding_offsets_valid(rounding, coeff.size()));

void round_tcq_levels(
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> level0,
    std::span<int32_t> level1
) NY_PRE(level0.size() == scaled.size() && level1.size() == scaled.size())
    NY_PRE(rounding_offsets_valid(rounding, scaled.size()));

void tcq_indices(
    std::span<Coeff const> levels,
    std::span<uint8_t const> quantizer,
    std::span<Coeff> out
) NY_PRE(quantizer.size() == levels.size() && out.size() == levels.size());

} // namespace avx2

namespace avx512 {

[[nodiscard]] int scan_end_scaled(
    std::span<int64_t const> scaled,
    std::span<int16_t const> iscan,
    int64_t threshold
) NY_PRE(scaled.size() == iscan.size() && threshold >= 0);

void round_plain_levels(
    std::span<Coeff const> coeff,
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> out
) NY_PRE(scaled.size() == coeff.size() && out.size() == coeff.size())
    NY_PRE(rounding_offsets_valid(rounding, coeff.size()));

void round_tcq_levels(
    std::span<int64_t const> scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> level0,
    std::span<int32_t> level1
) NY_PRE(level0.size() == scaled.size() && level1.size() == scaled.size())
    NY_PRE(rounding_offsets_valid(rounding, scaled.size()));

void tcq_indices(
    std::span<Coeff const> levels,
    std::span<uint8_t const> quantizer,
    std::span<Coeff> out
) NY_PRE(quantizer.size() == levels.size() && out.size() == levels.size());

} // namespace avx512

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
