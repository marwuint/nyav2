#include "Common/picture.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

extern "C" {
#include "avm_scale/yv12config.h"
}

// avm_extend_frame_borders is a function pointer behind rtcd; call the C version directly.
extern "C" void avm_extend_frame_borders_c(YV12_BUFFER_CONFIG* ybf, int num_planes, bool decoding);

namespace {

using nyav2::ChromaFormat;
using nyav2::Picture;
using nyav2::Sample;

constexpr Sample sentinel = 0xBEEF;

struct Case {
    int width;
    int height;
    int border;
};

constexpr std::array cases = {
    Case{.width = 1, .height = 1, .border = 32},
    Case{.width = 8, .height = 8, .border = 32},
    Case{.width = 17, .height = 9, .border = 32},
    Case{.width = 33, .height = 31, .border = 64},
    Case{.width = 64, .height = 48, .border = 0},
    Case{.width = 127, .height = 65, .border = 96},
    Case{.width = 130, .height = 7, .border = 160},
};

constexpr std::array formats = {
    ChromaFormat::Yuv420,
    ChromaFormat::Yuv422,
    ChromaFormat::Yuv444,
    ChromaFormat::Yuv400,
};

// Sample values at the extremes of every bit depth, mixed with random ones.
Sample random_sample(std::mt19937& rng) {
    static constexpr std::array extremes = {Sample{0}, Sample{255}, Sample{1023}, Sample{4095}};
    auto const roll = static_cast<uint32_t>(rng());
    if (roll % 4 == 0) {
        return extremes.at((roll >> 2) % extremes.size());
    }
    return static_cast<Sample>((roll >> 8) & 0xFFF);
}

void run_case(Case const& test_case, ChromaFormat format, std::mt19937& rng) {
    int const ss_x = nyav2::subsampling_x(format);
    int const ss_y = nyav2::subsampling_y(format);
    // AVM has no 4:0:0 allocation: it allocates 4:2:0 and extends the luma plane only.
    bool const mono = format == ChromaFormat::Yuv400;
    int const num_planes = nyav2::plane_count(format);

    YV12_BUFFER_CONFIG ybf{};
    int const status = avm_alloc_frame_buffer(
        &ybf,
        test_case.width,
        test_case.height,
        mono ? 1 : ss_x,
        mono ? 1 : ss_y,
        test_case.border,
        0,
        false
    );
    CHECK(status == 0);
    if (status != 0) {
        return;
    }

    auto created = Picture::create(test_case.width, test_case.height, format, test_case.border);
    CHECK(created.has_value());
    if (!created) {
        avm_free_frame_buffer(&ybf);
        return;
    }
    Picture& picture = *created;

    CHECK(picture.plane_count() == num_planes);
    CHECK(picture.plane(0).width == ybf.y_crop_width);
    CHECK(picture.plane(0).height == ybf.y_crop_height);
    CHECK(picture.coded_plane(0).width == ybf.y_width);
    CHECK(picture.coded_plane(0).height == ybf.y_height);

    for (int plane = 0; plane < num_planes; ++plane) {
        int const is_uv = plane > 0 ? 1 : 0;
        auto const coded = picture.coded_plane(plane);
        auto const visible = picture.plane(plane);
        int const bx = picture.plane_border_x(plane);
        int const by = picture.plane_border_y(plane);

        CHECK(coded.width == ybf.widths[is_uv]);
        CHECK(coded.height == ybf.heights[is_uv]);
        CHECK(visible.width == ybf.crop_widths[is_uv]);
        CHECK(visible.height == ybf.crop_heights[is_uv]);
        if (is_uv == 0) {
            CHECK(bx == ybf.border);
            CHECK(by == ybf.border);
        } else {
            CHECK(bx == (ybf.border >> ss_x));
            CHECK(by == (ybf.border >> ss_y));
        }

        // Same sentinel in both borders, same random pixels in the coded area.
        uint16_t* const theirs = ybf.buffers[plane];
        ptrdiff_t const their_stride = ybf.strides[is_uv];
        for (int y = -by; y < coded.height + by; ++y) {
            for (int x = -bx; x < coded.width + bx; ++x) {
                bool const inside = x >= 0 && x < coded.width && y >= 0 && y < coded.height;
                Sample const value = inside ? random_sample(rng) : sentinel;
                theirs[(y * their_stride) + x] = value;
                coded.data[(y * coded.stride) + x] = value;
            }
        }
    }

    avm_extend_frame_borders_c(&ybf, num_planes, false);
    nyav2::extend_borders(picture);

    for (int plane = 0; plane < num_planes; ++plane) {
        int const is_uv = plane > 0 ? 1 : 0;
        auto const coded = picture.coded_plane(plane);
        int const bx = picture.plane_border_x(plane);
        int const by = picture.plane_border_y(plane);
        uint16_t const* const theirs = ybf.buffers[plane];
        ptrdiff_t const their_stride = ybf.strides[is_uv];
        size_t mismatches = 0;
        for (int y = -by; y < coded.height + by; ++y) {
            for (int x = -bx; x < coded.width + bx; ++x) {
                if (theirs[(y * their_stride) + x] != coded.data[(y * coded.stride) + x]) {
                    ++mismatches;
                }
            }
        }
        CHECK(mismatches == 0);
    }

    avm_free_frame_buffer(&ybf);
}

} // namespace

int main() {
    std::mt19937 rng(0x5eed);
    for (Case const& test_case : cases) {
        for (ChromaFormat const format : formats) {
            for (int repeat = 0; repeat < 3; ++repeat) {
                run_case(test_case, format, rng);
            }
        }
    }
    return check_result();
}
