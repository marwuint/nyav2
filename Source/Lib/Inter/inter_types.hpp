#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/interp_filters.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

// Rounding variables are AV2 spec 7.13.3.16. The spec's arithmetic shifts signed values
// (Round2 of negative sums); C++20 defines them as floor.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// SCALE_SUBPEL_BITS: bits below the sample in a reference position (startX, xStep).
inline constexpr int scale_subpel_bits = 10;

// REF_SCALE_SHIFT: bits below one in a reference scale factor (xScale, yScale).
inline constexpr int ref_scale_shift = 14;

// The spec's Round2 for a shift in [0, 62]: rounds half up, also for a negative value.
[[nodiscard]] constexpr int64_t round2(int64_t value, int n) NY_PRE(n >= 0 && n < 63) {
    if (n < 0 || n >= 63) {
        std::unreachable();
    }
    if (n == 0) {
        return value;
    }
    return (value + (int64_t{1} << (n - 1))) >> n;
}

// The spec's Round2Signed: rounds half away from zero.
[[nodiscard]] constexpr int64_t round2_signed(int64_t value, int n) NY_PRE(n >= 0 && n < 63) {
    return value >= 0 ? round2(value, n) : -round2(-value, n);
}

// AV2 spec 7.13.3.16: the shifts after the horizontal pass (InterRound0) and the vertical
// pass (InterRound1), and the shift left for the end (InterPostRound).
struct InterRounding {
    int round0 = 3;
    int round1 = 11;
    int post_round = 0;

    friend constexpr bool operator==(InterRounding, InterRounding) = default;
};

// Spec values at 8 and 10 bits: InterRound0 is 3, InterRound1 is 11 (single) or 7 (compound).
// At 12 bits a horizontal output rounded by 3 reaches 94185 and does not fit 16-bit
// InterIntermediate; 12-bit streams are reserved (6.4.1). AVM's get_conv_params_no_round:
// InterRound0 5, InterRound1 9 for a single prediction, so InterPostRound is 0 (single) or 2
// (compound).
[[nodiscard]] constexpr InterRounding inter_rounding(BitDepth depth, bool compound) {
    int const extra = depth == BitDepth::Twelve ? 2 : 0;
    int const round0 = 3 + extra;
    int const round1 = compound ? 7 : 11 - extra;
    return {.round0 = round0, .round1 = round1, .post_round = (2 * filter_bits) - round0 - round1};
}

// Always inlined so a variant file does not emit it.
[[nodiscard, gnu::always_inline]] constexpr bool inter_rounding_valid(InterRounding rounding) {
    return rounding == inter_rounding(BitDepth::Eight, false)
           || rounding == inter_rounding(BitDepth::Eight, true)
           || rounding == inter_rounding(BitDepth::Ten, false)
           || rounding == inter_rounding(BitDepth::Ten, true)
           || rounding == inter_rounding(BitDepth::Twelve, false)
           || rounding == inter_rounding(BitDepth::Twelve, true);
}

// The spec's Preds[refList]: one prediction after both filter passes, before InterPostRound
// and Clip1. Signed, no offset. A compound value lies in `compound_pred_range(depth)`. At 10
// bits that is [-20588, 36956], which does not fit signed 16 bits (warp filters reach 32802).
// AVM's CONV_BUF_TYPE adds an offset to fit 16 bits; this keeps the spec's value in 32 bits.
// With the single rounding (warp only) a value is the sample before Clip1.
using InterPred = int32_t;
using InterPredView = BasicPlaneView<InterPred>;
using ConstInterPredView = BasicPlaneView<InterPred const>;

struct InterPredRange {
    int32_t min = 0;
    int32_t max = 0;
};

// Extremes of a compound InterPred over every kernel that writes one (Subpel_Filters in either
// pass, Warped_Filters, Ext_Warped_Filters): horizontal extremes of each kernel, then the
// vertical kernel that weighs them worst. The sub-pixel filters set both bounds. 12 bits uses
// AVM's rounding (`inter_rounding`); the spec's InterRound0 of 3 would be four times as wide.
[[nodiscard]] constexpr InterPredRange compound_pred_range(BitDepth depth) {
    switch (depth) {
    case BitDepth::Eight:
        return {.min = -5132, .max = 9212};
    case BitDepth::Ten:
        return {.min = -20588, .max = 36956};
    case BitDepth::Twelve:
        return {.min = -20602, .max = 36983};
    }
    std::unreachable();
}

// The subsampling of a plane: 0 for luma, the stream's subsampling for chroma.
struct PlaneSubsampling {
    int x = 0;
    int y = 0;

    friend constexpr bool operator==(PlaneSubsampling, PlaneSubsampling) = default;
};

[[nodiscard]] constexpr bool plane_subsampling_valid(PlaneSubsampling sub) {
    return (sub.x == 0 || sub.x == 1) && (sub.y == 0 || sub.y == 1);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
