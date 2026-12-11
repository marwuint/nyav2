#include "Quant/rounding.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// Shifts and masks below work on non-negative values: scaled values, levels and positions.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

constexpr int64_t rounding_lattice_unit = int64_t{1} << rounding_bits;

// The two lattice points around a scaled value and where between them it lies. Points are in
// lattice units (levels without TCQ, half steps with TCQ).
struct RoundingBracket {
    int64_t low;
    int64_t high;
    int64_t offset; // scaled value - low * 256
};

[[nodiscard]] bool rounding_takes_high(RoundingBracket const& b, int const rounding) {
    return b.offset >= (int64_t{(1 << rounding_bits) - rounding} * (b.high - b.low));
}

[[nodiscard]] RoundingBracket rounding_plain_bracket(int64_t const scaled) {
    int64_t const low = scaled >> rounding_bits;
    return {.low = low, .high = low + 1, .offset = scaled - (low << rounding_bits)};
}

// TCQ: quantizer 0 has the even half steps, quantizer 1 zero and the odd ones.
[[nodiscard]] RoundingBracket rounding_tcq_bracket(int64_t const scaled, int const q) {
    if (q == 0) {
        int64_t const low = (scaled >> (rounding_bits + 1)) << 1;
        return {.low = low, .high = low + 2, .offset = scaled - (low << rounding_bits)};
    }
    if (scaled < rounding_lattice_unit) {
        return {.low = 0, .high = 1, .offset = scaled};
    }
    int64_t const low = (((scaled - rounding_lattice_unit) >> (rounding_bits + 1)) << 1) + 1;
    return {.low = low, .high = low + 2, .offset = scaled - (low << rounding_bits)};
}

[[nodiscard]] int32_t round_plain_level(int64_t const scaled, int const rounding) {
    RoundingBracket const b = rounding_plain_bracket(scaled);
    return static_cast<int32_t>(
        std::min<int64_t>(rounding_takes_high(b, rounding) ? b.high : b.low, rounding_max_level)
    );
}

// TCQ level of a point of quantizer `q` (points are half steps: quantizer 0 reconstructs level
// L at point 2 L, quantizer 1 at 2 L - 1), the point clamped to the largest index a decoder
// accepts.
[[nodiscard]] int32_t round_tcq_level(int64_t const scaled, int const q, int const rounding) {
    RoundingBracket const b = rounding_tcq_bracket(scaled, q);
    int64_t const point = rounding_takes_high(b, rounding) ? b.high : b.low;
    int64_t const top = q == 0 ? (int64_t{1} << 20) - 2 : (int64_t{1} << 20) - 1;
    int64_t const clamped = std::min(point, top);
    return static_cast<int32_t>(q == 0 ? clamped >> 1 : (clamped + 1) >> 1);
}

} // namespace

int scan_end_scaled(
    std::span<int64_t const> const scaled,
    std::span<int16_t const> const iscan,
    int64_t const threshold
) {
    int end = 0;
    for (size_t pos = 0; pos < scaled.size(); ++pos) {
        if (scaled[pos] >= threshold) {
            end = std::max(end, iscan[pos] + 1);
        }
    }
    return end;
}

void round_plain_levels(
    std::span<Coeff const> const coeff,
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> const out
) {
    for (size_t pos = 0; pos < coeff.size(); ++pos) {
        int32_t const level = round_plain_level(scaled[pos], rounding.at(static_cast<int>(pos)));
        out[pos] = coeff[pos] < 0 ? -level : level;
    }
}

void round_tcq_levels(
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> const level0,
    std::span<int32_t> const level1
) {
    for (size_t pos = 0; pos < scaled.size(); ++pos) {
        int const offset = rounding.at(static_cast<int>(pos));
        level0[pos] = round_tcq_level(scaled[pos], 0, offset);
        level1[pos] = round_tcq_level(scaled[pos], 1, offset);
    }
}

void tcq_indices(
    std::span<Coeff const> const levels,
    std::span<uint8_t const> const quantizer,
    std::span<Coeff> const out
) {
    for (size_t pos = 0; pos < levels.size(); ++pos) {
        int32_t const level = levels[pos];
        int32_t const index = level == 0 ? 0 : (2 * (level < 0 ? -level : level)) - quantizer[pos];
        out[pos] = level < 0 ? -index : index;
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
