#pragma once

#include "Globals/contracts.hpp"

#include <cstdint>
#include <cstdlib>

// Motion vectors: AV2 spec Table 6.19 (FrameMvPrecision values) and the helper functions of
// 5.20.7.13 (assign_mv).

namespace nyav2 {

// AV2 spec Table 6.19; AVM MvSubpelPrecision with the same values. A precision is the step of
// a coded difference: EighthPel steps by 1/8 sample, EightPel by 8 samples.
enum class MvPrecision : uint8_t {
    EightPel, // MV_PRECISION_EIGHT_PEL
    FourPel,
    TwoPel,
    OnePel,
    HalfPel,
    QuarterPel,
    EighthPel,
};

// NUM_MV_PRECISIONS.
inline constexpr int mv_precision_count = 7;

// DrlReorder, Table 6.4: when the nearest candidates of a motion vector list are sorted by
// weight. AVM DRL_REORDER_* with the same values.
enum class DrlReorder : uint8_t {
    Disabled,
    Constrained,
    Always,
};

[[nodiscard]] constexpr int to_int(MvPrecision const precision) {
    return static_cast<int>(precision);
}

[[nodiscard]] constexpr bool is_valid(MvPrecision const precision) {
    return to_int(precision) < mv_precision_count;
}

// MV_PRECISION_EIGHTH_PEL - precision: how many low bits of a 1/8-sample value the precision
// drops.
[[nodiscard]] constexpr int precision_shift(MvPrecision const precision) NY_PRE(
    is_valid(precision)
) {
    return to_int(MvPrecision::EighthPel) - to_int(precision);
}

// Shifts and masks below work on non-negative values or on constants whose result is exact:
// the bounds, the precision step and its mask.
// NOLINTBEGIN(bugprone-signed-bitwise)

// MV_LOW and MV_UPP: exclusive bounds of a motion vector component, in 1/8 samples.
inline constexpr int32_t mv_low = -(1 << 16);
inline constexpr int32_t mv_upp = 1 << 16;

// A motion vector or a motion vector difference in 1/8 samples. Component 0 of the spec's
// arrays (BlockMvs[ i ][ 0 ], diffMv[ 0 ]) is `row`, component 1 is `col`.
struct Mv {
    int32_t row = 0;
    int32_t col = 0;

    friend constexpr bool operator==(Mv, Mv) = default;
};

// Whether both components are multiples of the precision's step (AVM
// is_this_mv_precision_compliant).
[[nodiscard]] constexpr bool is_precision_compliant(
    Mv const mv,
    MvPrecision const precision
) NY_PRE(is_valid(precision)) {
    int32_t const mask = (int32_t{1} << precision_shift(precision)) - 1;
    return (mv.row & mask) == 0 && (mv.col & mask) == 0;
}

// AV2 spec 5.20.7.13 lower_mv_precision: rounds the magnitude of each component to the nearest
// step of the precision, a tie toward zero, and keeps a rounded component inside (MV_LOW, MV_UPP).
[[nodiscard]] constexpr Mv lower_mv_precision(Mv const mv, MvPrecision const precision) NY_PRE(
    is_valid(precision)
) NY_PRE(mv.row > mv_low && mv.row < mv_upp && mv.col > mv_low && mv.col < mv_upp) {
    int const bits = precision_shift(precision);
    if (bits == 0) {
        return mv;
    }
    int32_t const radix = int32_t{1} << bits;
    auto const lower = [&](int32_t const v) {
        int32_t const a = v < 0 ? -v : v;
        int32_t const a_int = (a - 1 + (radix >> 1)) >> bits; // Round2( a - 1, bits )
        int32_t out = v >= 0 ? a_int * radix : -(a_int * radix);
        if (a_int * radix != a) {
            out = out < mv_low + radix ? mv_low + radix : out;
            out = out > mv_upp - radix ? mv_upp - radix : out;
        }
        return out;
    };
    return {.row = lower(mv.row), .col = lower(mv.col)};
}

// NOLINTEND(bugprone-signed-bitwise)

// AV2 spec 5.20.7.13 mv_clamp_to_integer: a component that left (MV_LOW, MV_UPP) moves to the
// nearest whole sample inside.
[[nodiscard]] constexpr int32_t mv_clamp_to_integer(int32_t const v) {
    if (v < mv_low + 1) {
        return mv_low + 8;
    }
    if (v > mv_upp - 1) {
        return mv_upp - 8;
    }
    return v;
}

} // namespace nyav2
