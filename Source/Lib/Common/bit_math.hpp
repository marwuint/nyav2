#pragma once

#include "Globals/contracts.hpp"

#include <bit>

namespace nyav2 {

// 2^k for 0 <= k < 31.
[[nodiscard]] constexpr int pow2(int const k) NY_PRE(k >= 0 && k < 31) {
    return static_cast<int>(1U << static_cast<unsigned>(k));
}

// AVM's `value >> shift` and `value << shift` on an int: an arithmetic shift, so floor(value /
// 2^shift) for a negative value. The shift count lies in [0, 31]. A name instead of the
// operator keeps the NOLINT for signed bitwise operations in one place.
[[nodiscard]] constexpr int asr(int const value, int const shift) {
    return value >> shift; // NOLINT(bugprone-signed-bitwise)
}

[[nodiscard]] constexpr int shl(int const value, int const shift) {
    return value << shift; // NOLINT(bugprone-signed-bitwise)
}

// AVM ROUND_POWER_OF_TWO: adds half before the shift.
[[nodiscard]] constexpr int round_shift(int const value, int const bits) {
    return asr(value + (pow2(bits) / 2), bits);
}

// AVM ROUND_POWER_OF_TWO_SIGNED, spec Round2Signed: rounds half away from zero.
[[nodiscard]] constexpr int round_shift_signed(int const value, int const bits) {
    return value < 0 ? -round_shift(-value, bits) : round_shift(value, bits);
}

// True when `value` is 2^log2.
[[nodiscard]] constexpr bool is_power_of_two(int const value, int const log2) {
    return value > 0 && std::has_single_bit(static_cast<unsigned>(value))
           && std::countr_zero(static_cast<unsigned>(value)) == log2;
}

} // namespace nyav2
