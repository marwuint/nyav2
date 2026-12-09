#include "check.hpp"
#include "ivf_writer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <span>
#include <string>
#include <vector>

// Files are written under the directory passed as argv[1] (the meson build directory).

namespace {

using nyav2::IvfInfo;
using nyav2::IvfWriter;

std::vector<uint8_t> read_file(std::string const& path) {
    std::ifstream in{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

std::vector<uint8_t> bytes(std::initializer_list<uint8_t> values) {
    return values;
}

void test_exact_bytes(std::string const& dir) {
    std::string const path = dir + "/ivf_exact.ivf";
    // 320x240 at 30/1 (rate 30, scale 1). Two frames: 3 bytes at pts 0 and 2 bytes at pts
    // 0x1'00000005.
    IvfInfo const info{.width = 320, .height = 240, .frame_rate_num = 30, .frame_rate_den = 1};
    auto writer = IvfWriter::create(path, info);
    CHECK(writer.has_value());
    if (!writer) {
        return;
    }
    std::array<uint8_t, 3> const first{0xAA, 0xBB, 0xCC};
    std::array<uint8_t, 2> const second{0x11, 0x22};
    CHECK(writer->write_frame(0, first).has_value());
    CHECK(writer->write_frame(0x1'00000005U, second).has_value());
    CHECK(writer->close().has_value());

    auto const expected = bytes({
        // File header: "DKIF", version 0, header size 32, fourcc "AV02", width, height,
        // rate 30, scale 1, frame count 2, unused.
        'D',
        'K',
        'I',
        'F',
        0x00,
        0x00,
        0x20,
        0x00,
        'A',
        'V',
        '0',
        '2',
        0x40,
        0x01,
        0xF0,
        0x00,
        30,
        0x00,
        0x00,
        0x00,
        1,
        0x00,
        0x00,
        0x00,
        2,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        // Frame 0: size 3, pts 0.
        3,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0xAA,
        0xBB,
        0xCC,
        // Frame 1: size 2, pts 0x1'00000005.
        2,
        0x00,
        0x00,
        0x00,
        0x05,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x11,
        0x22,
    });
    CHECK(read_file(path) == expected);
}

void test_frame_rate_is_num_over_den(std::string const& dir) {
    std::string const path = dir + "/ivf_ntsc.ivf";
    IvfInfo const info{.width = 2, .height = 2, .frame_rate_num = 30000, .frame_rate_den = 1001};
    auto writer = IvfWriter::create(path, info);
    CHECK(writer.has_value());
    if (!writer) {
        return;
    }
    CHECK(writer->close().has_value());

    auto const data = read_file(path);
    CHECK(data.size() == 32);
    if (data.size() == 32) {
        // rate = 30000 (0x7530), scale = 1001 (0x03E9), frame count 0.
        CHECK(
            std::ranges::equal(
                std::span{data}.subspan(16, 4),
                std::array<uint8_t, 4>{0x30, 0x75, 0, 0}
            )
        );
        CHECK(
            std::ranges::equal(
                std::span{data}.subspan(20, 4),
                std::array<uint8_t, 4>{0xE9, 0x03, 0, 0}
            )
        );
        CHECK(
            std::ranges::equal(std::span{data}.subspan(24, 4), std::array<uint8_t, 4>{0, 0, 0, 0})
        );
    }
}

void test_destructor_finalises_frame_count(std::string const& dir) {
    std::string const path = dir + "/ivf_dropped.ivf";
    {
        IvfInfo const info{.width = 2, .height = 2, .frame_rate_num = 25, .frame_rate_den = 1};
        auto writer = IvfWriter::create(path, info);
        CHECK(writer.has_value());
        if (writer) {
            std::array<uint8_t, 1> const payload{0x7F};
            CHECK(writer->write_frame(7, payload).has_value());
        }
    }
    auto const data = read_file(path);
    CHECK(data.size() == 32 + 12 + 1);
    if (data.size() == 32 + 12 + 1) {
        CHECK(data[24] == 1);
    }
}

void test_writes_after_close_are_rejected(std::string const& dir) {
    std::string const path = dir + "/ivf_closed.ivf";
    IvfInfo const info{.width = 2, .height = 2, .frame_rate_num = 25, .frame_rate_den = 1};
    auto writer = IvfWriter::create(path, info);
    CHECK(writer.has_value());
    if (!writer) {
        return;
    }
    CHECK(writer->close().has_value());
    CHECK(writer->close().has_value());
    std::array<uint8_t, 1> const payload{0};
    auto result = writer->write_frame(0, payload);
    CHECK(!result.has_value());
    if (!result) {
        CHECK(result.error().contains("closed"));
    }
}

void test_zero_dimensions_are_rejected(std::string const& dir) {
    IvfInfo const no_width{.width = 0, .height = 2, .frame_rate_num = 25, .frame_rate_den = 1};
    auto result = IvfWriter::create(dir + "/ivf_zero_width.ivf", no_width);
    CHECK(!result.has_value());
    if (!result) {
        CHECK(result.error().contains("dimensions"));
    }
    IvfInfo const no_rate{.width = 2, .height = 2, .frame_rate_num = 25, .frame_rate_den = 0};
    auto rate_result = IvfWriter::create(dir + "/ivf_zero_rate.ivf", no_rate);
    CHECK(!rate_result.has_value());
    if (!rate_result) {
        CHECK(rate_result.error().contains("frame rate"));
    }
}

} // namespace

int main(int argc, char* const* argv) {
    if (argc < 2) {
        return EXIT_FAILURE;
    }
    std::string const dir = argv[1];
    test_exact_bytes(dir);
    test_frame_rate_is_num_over_den(dir);
    test_destructor_finalises_frame_count(dir);
    test_writes_after_close_are_rejected(dir);
    test_zero_dimensions_are_rejected(dir);
    return check_result();
}
