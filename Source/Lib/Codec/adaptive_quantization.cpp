#include "Codec/adaptive_quantization.hpp"

#include "Codec/learned_features.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

void balance_offsets(std::span<SuperblockCell> cells, int limit, std::span<uint8_t const> limits) {
    constexpr int step = 4;
    NY_ASSERT(limits.empty() || limits.size() == cells.size());
    auto const steps = [&](size_t i, int centre) {
        int const bound = (limits.empty() ? limit : std::min<int>(limit, limits[i])) / step;
        auto const score = cells[i].qindex_offset;
        // Floor division also for negative differences.
        return std::clamp(((score - centre + 256) / step) - (256 / step), -bound, bound);
    };
    // Find adjacent centres bracketing a zero sum *after* clipping and rounding.
    int lo = -128;
    int hi = 128;
    int64_t deficit = 0;
    while (hi - lo > 1) {
        int const mid = lo + ((hi - lo) / 2);
        int64_t sum = 0;
        for (size_t i = 0; i < cells.size(); ++i) {
            sum += steps(i, mid);
        }
        if (sum > 0) {
            lo = mid;
        } else {
            hi = mid;
            deficit = -sum;
        }
    }
    // Only ties move between the two centres, by one step each.
    for (size_t i = 0; i < cells.size(); ++i) {
        int value = steps(i, hi);
        if (deficit > 0 && value < steps(i, lo)) {
            ++value;
            --deficit;
        }
        cells[i].qindex_offset = static_cast<int8_t>(step * value);
    }
    NY_ASSERT(deficit == 0);
}

void adaptive_quantization(SequenceControl const& sequence, PictureControl& picture) {
    if (!sequence.lookahead_tools.aq || !sequence.lookahead_tools.delta_q) {
        return;
    }
    auto& cells = picture.superblock_priors;
    cells.resize(picture.sb_activity.size());
    for (int row = 0; row < sequence.sb_rows; ++row) {
        for (int col = 0; col < sequence.sb_cols; ++col) {
            auto const i = static_cast<size_t>(sequence.superblock_index(row, col));
            PlaneRect const rect = sequence.superblock_rect(0, row, col);
            int const nx = (rect.width + probe_step - 1) / probe_step;
            int const ny = (rect.height + probe_step - 1) / probe_step;
            auto const samples = static_cast<uint32_t>(nx * ny * probe_size * probe_size);
            // Three qindex units per doubling of local variance, with a noise floor of
            // two sample levels RMS. A textured superblock can mask more error.
            uint32_t const variance = picture.sb_activity[i] / samples;
            int const score = ((3 * learned_log2(variance + 4)) + (learned_one / 2)) / learned_one;
            cells[i].qindex_offset = static_cast<int8_t>(cells[i].qindex_offset + score);
        }
    }
    balance_offsets(
        cells,
        std::min({8, picture.qindex - 1, max_qindex(sequence.bit_depth) - picture.qindex})
    );
}

} // namespace nyav2
