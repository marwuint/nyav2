#include "Codec/palette.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace {

using namespace nyav2;

void check_palette(BitDepth depth) {
    std::array<Sample, 64> samples{};
    PlaneView const source(samples.data(), 8, 8, 8);
    CHECK(fit_palettes(source, {}, depth).empty());
    int const scale = depth == BitDepth::Ten ? 4 : 1;
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<Sample>(((i % 2 == 0 ? 20 : 200) * scale) + (i % 4 < 2 ? 0 : 2));
    }
    PaletteCandidates const candidates = fit_palettes(source, {}, depth);
    CHECK(candidates.size() == 2);
    CHECK(candidates[0].size == 2);
    CHECK(candidates[0].colors[0] == (20 * scale) + 1);
    CHECK(candidates[0].colors[1] == (200 * scale) + 1);
    PaletteCache const cache{
        .size = 2,
        .colors = {static_cast<Sample>(200 * scale), static_cast<Sample>(20 * scale)},
    };
    auto const cached = fit_palettes(source, cache, depth);
    CHECK(cached.front().colors[0] == 20 * scale);
    CHECK(cached.front().colors[1] == 200 * scale);

    ColorMap map;
    Palette const exact = candidates.back();
    CHECK(palette_map(source, BlockSize::Block16x16, exact, map) == 0);
    std::array<Sample, 64> buffer{};
    PlaneView const prediction(buffer.data(), 8, 8, 8);
    predict_palette(prediction, exact, map, 4, 4);
    for (int y = 0; y < 8; ++y) {
        for (size_t x = 0; x < 8; ++x) {
            CHECK(
                prediction.row(y)[x] == source.row(std::min(7, y + 4))[std::min(size_t{7}, x + 4)]
            );
        }
    }
    samples.fill(100);
    Palette const tied{.size = 2, .colors = {90, 110}};
    CHECK(palette_map(source, BlockSize::Block8x8, tied, map) == 6400);
    CHECK(map.at(0, 0) == 0);
}

} // namespace

int main() {
    check_palette(nyav2::BitDepth::Eight);
    check_palette(nyav2::BitDepth::Ten);
    return check_result();
}
