#include "Codec/palette.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>

namespace nyav2 {
namespace {

[[nodiscard]] size_t nearest_color(Sample value, Palette const& palette) {
    size_t i = 0;
    while (i + 1 < static_cast<size_t>(palette.size)
           && 2 * value > palette.colors[i] + palette.colors[i + 1]) {
        ++i;
    }
    return i;
}

// Like SVT-AV1's palette search, start with evenly spaced centres, then
// snap nearby centres to cached colours. Work on weighted values instead of pixels.
using Counts = std::array<int, 1024>;
using Values = std::inplace_vector<Sample, 64>;

[[nodiscard]] Palette cluster_colors(Values const& values, Counts const& counts, int k) {
    Palette result{.size = k};
    auto const centers = std::span(result.colors).first(static_cast<size_t>(k));
    if (centers.size() == values.size()) {
        std::ranges::copy(values, centers.begin());
        return result;
    }
    int const range = values.back() - values.front();
    for (size_t i = 0; i < centers.size(); ++i) {
        centers[i] =
            static_cast<Sample>(values.front() + ((static_cast<int>(i) * range) / (k - 1)));
    }
    for (int iteration = 0; iteration < 8; ++iteration) {
        std::array<int, palette_max_size> weight{};
        std::array<int, palette_max_size> sum{};
        for (auto const value : values) {
            size_t const index = nearest_color(value, result);
            weight[index] += counts[value];
            sum[index] += value * counts[value];
        }
        bool changed = false;
        for (size_t i = 0; i < centers.size(); ++i) {
            if (weight[i] > 0) {
                auto const mean = static_cast<Sample>((sum[i] + (weight[i] / 2)) / weight[i]);
                changed |= mean != centers[i];
                centers[i] = mean;
            }
        }
        if (!changed) {
            break;
        }
    }
    return result;
}

void snap_colors(Palette& palette, PaletteCache const& cache, BitDepth depth) {
    auto const centers = std::span(palette.colors).first(static_cast<size_t>(palette.size));
    for (auto& center : centers) {
        Sample const initial = center;
        int distance = depth == BitDepth::Ten ? 5 : 2;
        for (auto const value : std::span(cache.colors).first(static_cast<size_t>(cache.size))) {
            int const delta = std::abs(value - initial);
            if (delta < distance) {
                center = value;
                distance = delta;
            }
        }
    }
    std::ranges::sort(centers);
    palette.size = static_cast<int>(std::ranges::unique(centers).begin() - centers.begin());
}

} // namespace

PaletteCandidates fit_palettes(ConstPlaneView source, PaletteCache const& cache, BitDepth depth) {
    Counts counts{};
    Values values;
    for (int y = 0; y < source.height; ++y) {
        for (Sample const value : source.row(y)) {
            if (++counts[value] == 1) {
                if (values.size() == Values::capacity()) {
                    return {};
                }
                values.push_back(value);
            }
        }
    }
    if (values.size() < 2) {
        return {};
    }
    std::ranges::sort(values);
    PaletteCandidates out;
    int const colors = static_cast<int>(values.size());
    for (int const size : {2, 4, 6, 8}) {
        Palette candidate = cluster_colors(values, counts, std::min(colors, size));
        snap_colors(candidate, cache, depth);
        if (candidate.size >= palette_min_size) {
            out.push_back(candidate);
        }
        if (size >= colors) {
            break;
        }
    }
    return out;
}

int64_t palette_map(ConstPlaneView source, BlockSize size, Palette const& palette, ColorMap& map) {
    int64_t sse = 0;
    for (int y = 0; y < source.height; ++y) {
        int x = 0;
        for (Sample const value : source.row(y)) {
            size_t const i = nearest_color(value, palette);
            map.at(y, x++) = static_cast<uint8_t>(i);
            int const error = value - palette.colors[i];
            sse += int64_t{error} * error;
        }
    }
    extend_color_map(map, size, {.width = source.width, .height = source.height});
    return sse;
}

// AV2 spec 7.13.4.
void predict_palette(
    PlaneView prediction,
    Palette const& palette,
    ColorMap const& map,
    int x,
    int y
) {
    for (int row = 0; row < prediction.height; ++row) {
        int col = 0;
        for (Sample& value : prediction.row(row)) {
            value = palette.colors[map.at(y + row, x + col)];
            ++col;
        }
    }
}

} // namespace nyav2
