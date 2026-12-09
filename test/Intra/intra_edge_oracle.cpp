// Compares the intra edge filter with AVM's av2_filter_intra_edge_high_c for every edge
// length, strength and bit depth. intra_edge_filter_strength and filter_intra_edge_corner
// are static in AVM; intra_directional_oracle checks them through
// av2_build_intra_predictors_high_default.

#include "Intra/intra_edge.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <print>
#include <random>
#include <span>

extern "C" {
#include "config/av2_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// Patterns 0..3 are fixed extremes, the rest random in range or random extremes.
Sample draw(int pattern, int i, int max, std::mt19937& rng) {
    switch (pattern) {
    case 0:
        return 0;
    case 1:
        return static_cast<Sample>(max);
    case 2:
        return static_cast<Sample>((i & 1) != 0 ? max : 0);
    case 3:
        return static_cast<Sample>((rng() & 1U) != 0 ? max : 0);
    default:
        return static_cast<Sample>(rng() % static_cast<uint32_t>(max + 1));
    }
}

} // namespace

int main() {
    constexpr int patterns = 4 + 12;
    constexpr uint16_t guard = 0xBEEF;
    std::mt19937 rng(20261209);
    int cases = 0;
    for (BitDepth const depth : depths) {
        int const max = static_cast<int>(nyav2::max_sample(depth));
        for (int size = 1; size <= static_cast<int>(nyav2::intra_edge_max_samples); ++size) {
            for (int strength = 0; strength <= 3; ++strength) {
                for (int pattern = 0; pattern < patterns; ++pattern) {
                    // One guard sample after the edge catches writes past it.
                    std::array<uint16_t, nyav2::intra_edge_max_samples + 1> ref{};
                    ref.fill(guard);
                    for (int i = 0; i < size; ++i) {
                        ref[static_cast<size_t>(i)] = draw(pattern, i, max, rng);
                    }
                    auto ours = ref;
                    av2_filter_intra_edge_high_c(ref.data(), size, strength);
                    nyav2::filter_intra_edge(
                        std::span(ours.data(), static_cast<size_t>(size)),
                        strength
                    );
                    CHECK(ours == ref);
                    ++cases;
                }
            }
        }
    }
    std::println("intra_edge_oracle: {} cases", cases);
    return check_result();
}
