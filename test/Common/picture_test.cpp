#include "Common/picture.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace {

using nyav2::ChromaFormat;
using nyav2::Picture;
using nyav2::PictureError;
using nyav2::Sample;

static_assert(!std::is_copy_constructible_v<Picture>);
static_assert(!std::is_copy_assignable_v<Picture>);
static_assert(std::is_nothrow_move_constructible_v<Picture>);
static_assert(std::is_nothrow_move_assignable_v<Picture>);

static_assert(nyav2::subsampling_x(ChromaFormat::Yuv420) == 1);
static_assert(nyav2::subsampling_y(ChromaFormat::Yuv420) == 1);
static_assert(nyav2::subsampling_x(ChromaFormat::Yuv422) == 1);
static_assert(nyav2::subsampling_y(ChromaFormat::Yuv422) == 0);
static_assert(nyav2::subsampling_x(ChromaFormat::Yuv444) == 0);
static_assert(nyav2::subsampling_y(ChromaFormat::Yuv444) == 0);
static_assert(nyav2::plane_count(ChromaFormat::Yuv400) == 1);
static_assert(nyav2::plane_count(ChromaFormat::Yuv444) == 3);

Picture make(int width, int height, ChromaFormat format, int border) {
    auto created = Picture::create(width, height, format, border);
    CHECK(created.has_value());
    return *std::move(created);
}

void test_invalid_arguments() {
    CHECK(Picture::create(0, 8, ChromaFormat::Yuv420, 32).error() == PictureError::InvalidArgument);
    CHECK(Picture::create(8, 0, ChromaFormat::Yuv420, 32).error() == PictureError::InvalidArgument);
    CHECK(
        Picture::create(65537, 8, ChromaFormat::Yuv420, 32).error() == PictureError::InvalidArgument
    );
    CHECK(Picture::create(8, 8, ChromaFormat::Yuv420, 16).error() == PictureError::InvalidArgument);
    CHECK(
        Picture::create(8, 8, ChromaFormat::Yuv420, -32).error() == PictureError::InvalidArgument
    );
    CHECK(
        Picture::create(8, 8, ChromaFormat::Yuv420, 544).error() == PictureError::InvalidArgument
    );
    CHECK(Picture::create(8, 8, ChromaFormat::Yuv420, 0).has_value());
}

void test_odd_size_geometry() {
    Picture const picture = make(17, 9, ChromaFormat::Yuv420, 32);
    CHECK(picture.width() == 17);
    CHECK(picture.height() == 9);
    CHECK(picture.border() == 32);
    CHECK(picture.plane_count() == 3);
    CHECK(picture.plane(0).width == 17);
    CHECK(picture.plane(0).height == 9);
    CHECK(picture.plane(1).width == 9);
    CHECK(picture.plane(1).height == 5);
    CHECK(picture.plane(2).width == 9);
    CHECK(picture.plane(2).height == 5);
    CHECK(picture.coded_plane(0).width == 24);
    CHECK(picture.coded_plane(0).height == 16);
    CHECK(picture.coded_plane(1).width == 12);
    CHECK(picture.coded_plane(1).height == 8);
    CHECK(picture.plane_border_x(0) == 32);
    CHECK(picture.plane_border_x(1) == 16);
    CHECK(picture.plane_border_y(2) == 16);

    Picture const wide = make(17, 9, ChromaFormat::Yuv422, 32);
    CHECK(wide.plane(1).width == 9);
    CHECK(wide.plane(1).height == 9);
    CHECK(wide.coded_plane(1).width == 12);
    CHECK(wide.coded_plane(1).height == 16);
    CHECK(wide.plane_border_x(1) == 16);
    CHECK(wide.plane_border_y(1) == 32);

    Picture const full = make(17, 9, ChromaFormat::Yuv444, 32);
    CHECK(full.plane(2).width == 17);
    CHECK(full.plane(2).height == 9);

    Picture const mono = make(17, 9, ChromaFormat::Yuv400, 32);
    CHECK(mono.plane_count() == 1);
    CHECK(mono.plane(0).width == 17);
}

void test_alignment() {
    constexpr std::array formats = {
        ChromaFormat::Yuv420,
        ChromaFormat::Yuv422,
        ChromaFormat::Yuv444,
        ChromaFormat::Yuv400,
    };
    for (ChromaFormat const format : formats) {
        Picture const picture = make(37, 19, format, 64);
        for (int plane = 0; plane < picture.plane_count(); ++plane) {
            auto const view = picture.coded_plane(plane);
            CHECK(view.stride % 32 == 0);
            CHECK(view.stride >= view.width + (2 * picture.plane_border_x(plane)));
            for (int y = 0; y < view.height; ++y) {
                CHECK(reinterpret_cast<uintptr_t>(view.row(y).data()) % 64 == 0);
            }
        }
    }
}

void test_border_is_addressable() {
    Picture picture = make(10, 6, ChromaFormat::Yuv420, 32);
    for (int plane = 0; plane < 3; ++plane) {
        auto const view = picture.coded_plane(plane);
        int const bx = picture.plane_border_x(plane);
        int const by = picture.plane_border_y(plane);
        // Corners of the bordered rectangle.
        view.data[(-by * view.stride) - bx] = 1;
        view.data[((view.height + by - 1) * view.stride) + view.width + bx - 1] = 2;
        CHECK(view.data[(-by * view.stride) - bx] == 1);
        CHECK(view.data[((view.height + by - 1) * view.stride) + view.width + bx - 1] == 2);
    }
    // Planes do not overlap: distinct writes to each plane's corner stay distinct.
    CHECK(picture.plane(0).data[0] == 0);
    CHECK(picture.plane(1).data[0] == 0);
    CHECK(picture.plane(2).data[0] == 0);
}

void test_zero_initialised() {
    Picture const picture = make(9, 9, ChromaFormat::Yuv444, 32);
    for (int plane = 0; plane < 3; ++plane) {
        auto const view = picture.coded_plane(plane);
        int const bx = picture.plane_border_x(plane);
        int const by = picture.plane_border_y(plane);
        for (int y = -by; y < view.height + by; ++y) {
            for (int x = -bx; x < view.width + bx; ++x) {
                CHECK(view.data[(y * view.stride) + x] == 0);
            }
        }
    }
}

void test_move_transfers_ownership() {
    Picture first = make(16, 16, ChromaFormat::Yuv420, 32);
    Sample* const data = first.plane(0).data;
    first.plane(0).data[0] = 7;

    Picture second = std::move(first);
    CHECK(second.plane(0).data == data);
    CHECK(second.plane(0).data[0] == 7);

    Picture third = make(8, 8, ChromaFormat::Yuv444, 0);
    third = std::move(second);
    CHECK(third.plane(0).data == data);
    CHECK(third.width() == 16);
    CHECK(third.format() == ChromaFormat::Yuv420);
}

// Expected values written by hand, independent of the AVM oracle.
void test_extend_replicates_coded_edge() {
    Picture picture = make(3, 2, ChromaFormat::Yuv400, 32);
    auto const coded = picture.coded_plane(0);
    CHECK(coded.width == 8);
    CHECK(coded.height == 8);
    for (int y = 0; y < coded.height; ++y) {
        for (int x = 0; x < coded.width; ++x) {
            coded.data[(y * coded.stride) + x] = static_cast<Sample>((y * 10) + x);
        }
    }
    nyav2::extend_borders(picture);

    auto const at = [&](int x, int y) {
        return coded.data[(y * coded.stride) + x];
    };
    CHECK(at(-1, 0) == 0);
    CHECK(at(-32, 3) == 30);
    CHECK(at(8, 3) == 37);
    CHECK(at(39, 7) == 77);
    CHECK(at(2, -1) == 2);
    CHECK(at(2, -32) == 2);
    CHECK(at(2, 8) == 72);
    CHECK(at(-32, -32) == 0);
    CHECK(at(-5, 39) == 70);
    CHECK(at(39, 39) == 77);
    CHECK(at(39, -32) == 7);
}

} // namespace

int main() {
    test_invalid_arguments();
    test_odd_size_geometry();
    test_alignment();
    test_border_is_addressable();
    test_zero_initialised();
    test_move_transfers_ownership();
    test_extend_replicates_coded_edge();
    return check_result();
}
