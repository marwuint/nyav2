#include "Codec/prediction_structure.hpp"

#include <bit>
#include <utility>

namespace nyav2 {

PredictionStructure PredictionStructure::hierarchical(int levels) {
    PredictionStructure structure;
    structure.levels_ = levels;
    int const size = mini_gop_size(levels);
    structure.entries_.reserve(static_cast<size_t>(size));
    structure.entries_.push_back({
        .offset = size,
        .temporal_layer = 0,
        .is_reference = true,
        .reference_offsets = {0},
    });
    // Each interval between two coded pictures is halved: the middle picture is coded, then
    // its left half, then its right half. A stack of intervals replaces the recursion.
    std::inplace_vector<std::pair<int, int>, max_hierarchical_levels + 1> pending;
    pending.emplace_back(0, size);
    while (!pending.empty()) {
        auto const [low, high] = pending.back();
        pending.pop_back();
        if (high - low < 2) {
            continue;
        }
        int const middle = (low + high) / 2;
        int const layer = levels - 1 - std::countr_zero(static_cast<unsigned>(middle));
        structure.entries_.push_back({
            .offset = middle,
            .temporal_layer = static_cast<uint8_t>(layer),
            .is_reference = layer < levels - 1,
            .reference_offsets = {low, high},
        });
        pending.emplace_back(middle, high);
        pending.emplace_back(low, middle);
    }
    return structure;
}

} // namespace nyav2
