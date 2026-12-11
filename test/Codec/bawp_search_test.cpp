#include "Codec/bawp_search.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace {

using namespace nyav2;

void gate(BitDepth depth) {
    std::array<Sample, 1024> a{};
    std::array<Sample, 1024> b{};
    ConstPlaneView const src(a.data(), 32, 32, 32);
    ConstPlaneView const ref(b.data(), 32, 32, 32);
    a.fill(100);
    b.fill(101);
    CHECK(!brightness_change(src, ref, depth));
    std::fill_n(b.begin(), 256, 180);
    CHECK(!brightness_change(src, ref, depth));
    b.fill(120);
    CHECK(brightness_change(src, ref, depth));
    b.fill(80);
    CHECK(brightness_change(src, ref, depth));
}

void model() {
    std::array<Sample, 1024> a{};
    std::array<Sample, 1024> b{};
    for (size_t i = 0; i < a.size(); ++i) {
        b[i] = static_cast<Sample>(i % 128);
        a[i] = static_cast<Sample>(b[i] + 20);
    }
    ConstPlaneView const src(a.data(), 32, 32, 32);
    ConstPlaneView const ref(b.data(), 32, 32, 32);
    BawpBlock area{
        .x = 8,
        .y = 8,
        .width = 16,
        .height = 16,
        .ref_x = 8,
        .ref_y = 8,
        .plane_width = 32,
        .plane_height = 32,
        .above = true,
        .left = true,
    };
    auto const params = illumination_model(
        src,
        ref,
        area,
        {
            .choice = BawpChoice::Derived,
            .mode = PredictionMode::NearMv,
            .distance = 1,
            .luma_alpha = 0,
        }
    );
    // The reciprocal lookup for this template truncates the unit slope to 255.
    CHECK(params.alpha == 255);
    CHECK(params.beta == (20 * 256) + 83);
    CHECK(
        illumination_model(
            src,
            ref,
            area,
            {
                .choice = BawpChoice::Brighter,
                .mode = PredictionMode::NewMv,
                .distance = 5,
                .luma_alpha = 0,
            }
        )
            .alpha
        == 320
    );
    CHECK(
        illumination_model(
            src,
            ref,
            area,
            {
                .choice = BawpChoice::Darker,
                .mode = PredictionMode::NearMv,
                .distance = 1,
                .luma_alpha = 0,
            }
        )
            .alpha
        == 240
    );
    area.chroma = true;
    CHECK(
        illumination_model(
            src,
            ref,
            area,
            {
                .choice = BawpChoice::Derived,
                .mode = PredictionMode::NearMv,
                .distance = 1,
                .luma_alpha = 200,
            }
        )
            .alpha
        == 200
    );
    area.ref_y = 0;
    CHECK(!bawp_args_valid(src, ref, area, BawpAlpha::Chroma, 200));
}
} // namespace

int main() {
    gate(BitDepth::Eight);
    gate(BitDepth::Ten);
    model();
    return check_result();
}
