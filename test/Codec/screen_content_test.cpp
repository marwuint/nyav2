#include "Codec/screen_content.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace {

using namespace nyav2;

void check_detector(BitDepth depth) {
    constexpr int width = 128;
    constexpr int height = 128;
    std::array<Sample, area(width, height)> samples{};
    PlaneView const plane(samples.data(), width, width, height);
    CHECK(!detect_screen_content(plane, depth));
    auto const fill = [&](auto value) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                plane.row(y)[static_cast<size_t>(x)] =
                    static_cast<Sample>(value(x, y) * (depth == BitDepth::Ten ? 4 : 1));
            }
        }
    };
    fill([](int x, int y) {
        return ((x * 41) + (y * 17)) % 256;
    });
    CHECK(!detect_screen_content(plane, depth));
    fill([](int x, int y) {
        return ((x + y) % 13) < 3 ? 230 : 16;
    });
    CHECK(detect_screen_content(plane, depth));
    // A small patch of two-colour tiles on a solid background.
    for (int const tiles : {1, 3}) {
        fill([&](int x, int y) {
            return y < 16 && x < 16 * tiles && x % 16 < 8 ? 230 : 16;
        });
        CHECK(detect_screen_content(plane, depth) == (tiles == 3));
    }
    // Repeated glyphs with antialiased edges and more than four colours.
    fill([](int x, int y) {
        return x % 16 < 3 ? (100 + (y % 16)) : 16;
    });
    CHECK(detect_screen_content(plane, depth));
    // Different glyphs on a common background. Only a quarter of the tiles repeat.
    fill([](int x, int y) {
        return x < 32 || x % 16 >= 3 ? 16 : 80 + (x / 16) + y;
    });
    CHECK(detect_screen_content(plane, depth));
    // The same dominant colour without repeated tiles is insufficient.
    fill([](int x, int y) {
        return x % 16 >= 3 ? 16 : 80 + (x / 16) + y;
    });
    CHECK(!detect_screen_content(plane, depth));
    fill([](int x, int y) {
        return 16 + ((x + y) % 3);
    });
    CHECK(!detect_screen_content(plane, depth));
    CHECK(!detect_screen_content(plane.subview(0, 0, 8, 8), depth));
}

void check_scroll() {
    constexpr int side = 384;
    std::array<Sample, area(side, side)> data{};
    PlaneView const plane(data.data(), side, side, side);
    uint32_t state = 1;
    for (Sample& value : data) {
        state = (state * 1664525U) + 1013904223U;
        value = static_cast<Sample>(state >> 22U);
    }
    auto const origin = plane.subview(0, 0, 256, 256);
    auto const across = plane.subview(117, 0, 256, 256);
    auto const down = plane.subview(0, 81, 256, 256);
    CHECK(screen_scroll(origin, origin) == FullpelMv{});
    CHECK(screen_scroll(across, origin) == FullpelMv{.col = 117});
    CHECK(screen_scroll(origin, down) == FullpelMv{.row = -81});
    CHECK((screen_scroll(across, down) == FullpelMv{.row = -81, .col = 117}));
}

} // namespace

int main() {
    check_detector(nyav2::BitDepth::Eight);
    check_detector(nyav2::BitDepth::Ten);
    check_scroll();
    return check_result();
}
