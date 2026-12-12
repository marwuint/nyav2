#include "Codec/screen_content.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace nyav2 {

bool detect_screen_content(ConstPlaneView luma, BitDepth depth) {
    constexpr int side = 16;
    constexpr int samples = side * side;
    constexpr int span = 64 * side;
    int const dx = side * (1 + (luma.width / span));
    int const dy = side * (1 + (luma.height / span));
    int const contrast = depth == BitDepth::Ten ? 64 : 16;
    int total = 0;
    int flat = 0;
    int sparse = 0;
    int text = 0;
    int repeated = 0;
    // A direct-mapped table of fingerprints. A collision can only affect the heuristic.
    std::array<uint32_t, 256> recent{};
    for (int y = 0; y + side <= luma.height; y += dy) {
        for (int x = 0; x + side <= luma.width; x += dx) {
            ++total;
            auto const block = luma.subview(x, y, side, side);
            std::array<int, 1024> histogram{};
            Sample low = max_sample(depth);
            Sample high = 0;
            int colors = 0;
            int peak = 0;
            uint32_t hash = 2166136261U;
            for (int row = 0; row < side; ++row) {
                for (Sample const value : block.row(row)) {
                    low = std::min(low, value);
                    high = std::max(high, value);
                    int& count = histogram[value];
                    colors += count == 0 ? 1 : 0;
                    peak = std::max(peak, ++count);
                    hash = (hash ^ value) * 16777619U;
                }
            }
            auto& previous = recent[hash >> 24U];
            repeated += previous == hash && hash != 0 ? 1 : 0;
            previous = hash;
            flat += colors == 1 ? 1 : 0;
            if (high - low >= contrast) {
                sparse += colors <= 4 ? 1 : 0;
                // Antialiased glyphs still have many pixels at the background level.
                text += peak * 4 >= samples * 3 ? 1 : 0;
            }
        }
    }
    // Different glyphs rarely repeat a whole tile. Require some repeated background
    // to distinguish their dominant colour from smooth regions of natural video.
    if (repeated * 8 > total && text * 16 > total) {
        return true;
    }
    // On repeated backgrounds, judge the artwork by its non-flat blocks. Keep at least
    // a quarter of the picture in the denominator so a small logo cannot qualify alone.
    if (repeated * 2 > total) {
        return sparse * 40 > std::max(total, 4 * (total - flat));
    }
    return sparse * 10 > total;
}

} // namespace nyav2
