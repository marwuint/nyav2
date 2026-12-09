// The shared inter prediction types:
// - every Inter header compiles with every other (this file includes them all);
// - inter_rounding gives the spec's values at 8 and 10 bits and AVM's at 12;
// - compound_pred_range is the range of a compound InterPred: derived here from the filter
//   tables of every kernel that writes one, and reached exactly by the sub-pixel filters on
//   the worst sample pattern; it does not fit a signed 16-bit value at 10 bits, and the
//   kernels that read it cannot overflow 32 bits;
// - InterIntermediate holds every horizontal output.

#include "Common/sample.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
#include "Inter/warp.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::InterpFilter;
using nyav2::InterPred;
using nyav2::InterPredRange;
using nyav2::InterRounding;
using nyav2::Sample;

constexpr std::array depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array filters = {
    InterpFilter::EightTap,
    InterpFilter::EightTapSmooth,
    InterpFilter::EightTapSharp,
    InterpFilter::Bilinear,
};

// The sums of the positive and of the negative taps of a kernel.
struct TapSums {
    int64_t positive = 0;
    int64_t negative = 0;
};

TapSums tap_sums(std::span<int16_t const> taps) {
    TapSums sums;
    for (int16_t const tap : taps) {
        (tap > 0 ? sums.positive : sums.negative) += tap;
    }
    return sums;
}

// The extremes of one pass's output for inputs in [low, high].
struct Extremes {
    int64_t low = 0;
    int64_t high = 0;
};

Extremes pass_extremes(TapSums sums, Extremes in, int round) {
    return {
        .low = nyav2::round2((sums.positive * in.low) + (sums.negative * in.high), round),
        .high = nyav2::round2((sums.positive * in.high) + (sums.negative * in.low), round),
    };
}

void widen(Extremes& range, Extremes value) {
    range.low = std::min(range.low, value.low);
    range.high = std::max(range.high, value.high);
}

// Every kernel `subpel_kernel` gives for `filter`: both size classes, every phase.
std::vector<std::span<int16_t const>> subpel_kernels(InterpFilter filter) {
    std::vector<std::span<int16_t const>> kernels;
    for (int const size : {4, 8}) {
        for (int phase = 0; phase < nyav2::subpel_phases; ++phase) {
            kernels.emplace_back(nyav2::subpel_kernel(filter, size, phase));
        }
    }
    return kernels;
}

// The sub-pixel filters use one horizontal kernel for every row of a block and one vertical
// kernel for every column, both of one filter. Rows are independent, so the vertical kernel
// can weigh the highest horizontal output with its positive taps and the lowest with its
// negative ones: the extremes are reached. Returns them, and the horizontal extremes in `im`.
Extremes convolve_range(BitDepth depth, Extremes& im) {
    InterRounding const rounding = nyav2::inter_rounding(depth, true);
    Extremes const samples{.low = 0, .high = nyav2::max_sample(depth)};
    Extremes range;
    for (InterpFilter const filter : filters) {
        std::vector<std::span<int16_t const>> const kernels = subpel_kernels(filter);
        for (std::span<int16_t const> const kx : kernels) {
            Extremes const horizontal = pass_extremes(tap_sums(kx), samples, rounding.round0);
            widen(im, horizontal);
            for (std::span<int16_t const> const ky : kernels) {
                widen(range, pass_extremes(tap_sums(ky), horizontal, rounding.round1));
            }
        }
    }
    return range;
}

// A warp picks a kernel per sample in both passes, so the bound takes the extremes of every
// kernel of the table in each pass.
template<typename Table>
Extremes warp_range(Table const& table, BitDepth depth) {
    InterRounding const rounding = nyav2::inter_rounding(depth, true);
    Extremes const samples{.low = 0, .high = nyav2::max_sample(depth)};
    Extremes horizontal;
    for (auto const& kernel : table) {
        widen(horizontal, pass_extremes(tap_sums(kernel), samples, rounding.round0));
    }
    Extremes range;
    for (auto const& kernel : table) {
        widen(range, pass_extremes(tap_sums(kernel), horizontal, rounding.round1));
    }
    return range;
}

// The kernels `kx` and `ky` run through `convolve_horizontal` and
// `convolve_vertical_compound` on the sample pattern that drives the output to its high end
// (or its low end): returns that output.
InterPred convolve_extreme(
    std::span<int16_t const> kx,
    std::span<int16_t const> ky,
    BitDepth depth,
    bool high
) {
    constexpr size_t taps = nyav2::subpel_taps;
    std::array<Sample, taps * taps> source{};
    auto const top = static_cast<Sample>(nyav2::max_sample(depth));
    for (size_t r = 0; r < taps; ++r) {
        // A row the vertical kernel weighs positively is driven to the same end as the output.
        bool const row_high = (ky[r] > 0) == high;
        for (size_t c = 0; c < taps; ++c) {
            source[(r * taps) + c] = ((kx[c] > 0) == row_high) ? top : Sample{0};
        }
    }
    std::array<nyav2::InterIntermediate, taps> intermediate{};
    nyav2::convolve_horizontal(
        nyav2::ConstPlaneView(source.data(), taps, taps, taps),
        nyav2::SubpelKernel(kx.first<taps>()),
        nyav2::InterIntermediateView(intermediate.data(), 1, 1, taps),
        depth
    );
    InterPred out = 0;
    nyav2::convolve_vertical_compound(
        nyav2::ConstInterIntermediateView(intermediate.data(), 1, 1, taps),
        nyav2::SubpelKernel(ky.first<taps>()),
        nyav2::InterPredView(&out, 1, 1, 1),
        depth
    );
    return out;
}

// The extremes the sub-pixel filters reach on their worst patterns.
Extremes convolve_reached(BitDepth depth) {
    Extremes reached;
    for (InterpFilter const filter : filters) {
        std::vector<std::span<int16_t const>> const kernels = subpel_kernels(filter);
        for (std::span<int16_t const> const kx : kernels) {
            for (std::span<int16_t const> const ky : kernels) {
                widen(
                    reached,
                    {
                        .low = convolve_extreme(kx, ky, depth, false),
                        .high = convolve_extreme(kx, ky, depth, true),
                    }
                );
            }
        }
    }
    return reached;
}

void check_rounding() {
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        CHECK((nyav2::inter_rounding(depth, false) == InterRounding{3, 11, 0}));
        CHECK((nyav2::inter_rounding(depth, true) == InterRounding{3, 7, 4}));
    }
    CHECK((nyav2::inter_rounding(BitDepth::Twelve, false) == InterRounding{5, 9, 0}));
    CHECK((nyav2::inter_rounding(BitDepth::Twelve, true) == InterRounding{5, 7, 2}));
    for (BitDepth const depth : depths) {
        CHECK(nyav2::inter_rounding_valid(nyav2::inter_rounding(depth, true)));
    }
    CHECK(!nyav2::inter_rounding_valid(InterRounding{3, 7, 0}));
    CHECK(!nyav2::inter_rounding_valid(InterRounding{5, 11, -2}));

    CHECK(nyav2::round2(5, 0) == 5);
    CHECK(nyav2::round2(5, 1) == 3);
    CHECK(nyav2::round2(-5, 1) == -2);
    CHECK(nyav2::round2(-6, 2) == -1);
    CHECK(nyav2::round2_signed(-5, 1) == -3);
    CHECK(nyav2::round2_signed(-6, 2) == -2);
    CHECK(nyav2::round2_signed(6, 2) == 2);
}

void check_ranges() {
    for (BitDepth const depth : depths) {
        Extremes im;
        Extremes range = convolve_range(depth, im);
        CHECK(im.low >= std::numeric_limits<nyav2::InterIntermediate>::min());
        CHECK(im.high <= std::numeric_limits<nyav2::InterIntermediate>::max());
        widen(range, warp_range(nyav2::warped_filters, depth));
        widen(range, warp_range(nyav2::ext_warped_filters, depth));

        InterPredRange const stated = nyav2::compound_pred_range(depth);
        CHECK(range.low == stated.min);
        CHECK(range.high == stated.max);
        // The sub-pixel filters reach both ends.
        Extremes const reached = convolve_reached(depth);
        CHECK(reached.low == stated.min);
        CHECK(reached.high == stated.max);

        // The readers' sums stay inside 32 bits: the average weighs by at most 20 and -4,
        // the blends by at most 64, and the difference mask subtracts two values.
        int64_t const magnitude = std::max(-int64_t{stated.min}, int64_t{stated.max});
        int64_t const limit = std::numeric_limits<int32_t>::max();
        CHECK(((nyav2::cwp_weight_max - nyav2::cwp_weight_min) * magnitude) <= limit);
        CHECK((nyav2::mask_weight_max * magnitude) <= limit);
        CHECK(int64_t{stated.max} - stated.min <= limit);
    }
    // Why InterPred is 32 bits: at 10 bits the spec's value leaves int16_t.
    CHECK(nyav2::compound_pred_range(BitDepth::Ten).max > std::numeric_limits<int16_t>::max());
    CHECK(nyav2::compound_pred_range(BitDepth::Eight).max <= std::numeric_limits<int16_t>::max());
}

} // namespace

int main() {
    check_rounding();
    check_ranges();
    return check_result();
}
