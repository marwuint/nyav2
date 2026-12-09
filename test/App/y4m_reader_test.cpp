#include "check.hpp"
#include "y4m_reader.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

// Files are written under the directory passed as argv[1] (the meson build directory).

namespace {

using nyav2::BitDepth;
using nyav2::ChromaFormat;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::Y4mReader;

std::string write_file(std::string const& dir, std::string const& name, std::string const& bytes) {
    std::string const path = dir + "/" + name;
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

std::string raw(std::initializer_list<int> values) {
    std::string out;
    for (int const value : values) {
        out.push_back(static_cast<char>(value));
    }
    return out;
}

// `count` bytes with values first, first + 1, ...
std::string sequence(int first, size_t count) {
    std::string out;
    for (size_t i = 0; i < count; ++i) {
        out.push_back(static_cast<char>(first + static_cast<int>(i)));
    }
    return out;
}

PlaneView view(std::vector<Sample>& samples, int width, int height) {
    return PlaneView{samples.data(), width, width, height};
}

// True when samples[i] == first + i for every i.
bool counts_from(std::vector<Sample> const& samples, int first) {
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i] != first + static_cast<int>(i)) {
            return false;
        }
    }
    return true;
}

void test_8bit_420_odd_size(std::string const& dir) {
    std::string const header = "YUV4MPEG2 W3 H3 F30:1 Ip A1:1 C420jpeg X any comment words\n";
    std::string const contents =
        header + "FRAME\n" + sequence(0, 17) + "FRAME Ixyz\n" + sequence(100, 17);
    auto const path = write_file(dir, "y4m_8bit_420.y4m", contents);

    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (!reader) {
        return;
    }
    auto const& info = reader->info();
    CHECK(info.width == 3);
    CHECK(info.height == 3);
    CHECK(info.frame_rate_num == 30);
    CHECK(info.frame_rate_den == 1);
    CHECK(info.chroma_format == ChromaFormat::Yuv420);
    CHECK(info.bit_depth == BitDepth::Eight);

    std::vector<Sample> y(9);
    std::vector<Sample> u(4);
    std::vector<Sample> v(4);

    auto const first = reader->read_frame(view(y, 3, 3), view(u, 2, 2), view(v, 2, 2));
    CHECK(first.has_value());
    CHECK(first.value_or(false));
    CHECK(counts_from(y, 0));
    CHECK(counts_from(u, 9));
    CHECK(counts_from(v, 13));

    auto const second = reader->read_frame(view(y, 3, 3), view(u, 2, 2), view(v, 2, 2));
    CHECK(second.value_or(false));
    CHECK(counts_from(y, 100));
    CHECK(counts_from(u, 109));
    CHECK(counts_from(v, 113));

    auto const end = reader->read_frame(view(y, 3, 3), view(u, 2, 2), view(v, 2, 2));
    CHECK(end.has_value());
    CHECK(!end.value_or(true));
}

void test_10bit_444_little_endian(std::string const& dir) {
    std::string const contents = "YUV4MPEG2 W2 H1 F25:2 C444p10\n" + std::string{"FRAME\n"}
                                 + raw({0xFF, 0x03, 0x00, 0x01}) + raw({0x00, 0x00, 0x34, 0x02})
                                 + raw({0xFF, 0x01, 0xFF, 0x03});
    auto const path = write_file(dir, "y4m_10bit_444.y4m", contents);

    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (!reader) {
        return;
    }
    CHECK(reader->info().frame_rate_num == 25);
    CHECK(reader->info().frame_rate_den == 2);
    CHECK(reader->info().chroma_format == ChromaFormat::Yuv444);
    CHECK(reader->info().bit_depth == BitDepth::Ten);

    std::vector<Sample> y(2);
    std::vector<Sample> u(2);
    std::vector<Sample> v(2);
    auto frame = reader->read_frame(view(y, 2, 1), view(u, 2, 1), view(v, 2, 1));
    CHECK(frame.has_value() && *frame);
    CHECK(y == (std::vector<Sample>{1023, 256}));
    CHECK(u == (std::vector<Sample>{0, 564}));
    CHECK(v == (std::vector<Sample>{511, 1023}));
}

void test_mono_has_no_chroma(std::string const& dir) {
    std::string const contents =
        "YUV4MPEG2 W2 H2 F30:1 Cmono\n" + std::string{"FRAME\n"} + raw({5, 6, 7, 8});
    auto const path = write_file(dir, "y4m_mono.y4m", contents);

    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (!reader) {
        return;
    }
    CHECK(reader->info().chroma_format == ChromaFormat::Yuv400);

    std::vector<Sample> y(4);
    auto frame = reader->read_frame(view(y, 2, 2), PlaneView{}, PlaneView{});
    CHECK(frame.has_value() && *frame);
    CHECK(y == (std::vector<Sample>{5, 6, 7, 8}));
}

void test_header_without_frames_is_end_of_stream(std::string const& dir) {
    auto const path = write_file(dir, "y4m_no_frames.y4m", "YUV4MPEG2 W2 H2 F30:1\n");
    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (!reader) {
        return;
    }
    std::vector<Sample> y(4);
    std::vector<Sample> uv(1);
    auto const frame = reader->read_frame(view(y, 2, 2), view(uv, 1, 1), view(uv, 1, 1));
    CHECK(frame.has_value());
    CHECK(!frame.value_or(true));
}

void test_malformed_headers_are_rejected(std::string const& dir) {
    struct Case {
        std::string_view header;
        std::string_view message;
    };

    constexpr auto cases = std::to_array<Case>({
        {.header = "P6 W2 H2 F30:1\n", .message = "not a YUV4MPEG2 stream"},
        {.header = "YUV4MPEG2 H2 F30:1\n", .message = "width (W) tag"},
        {.header = "YUV4MPEG2 W2 F30:1\n", .message = "height (H) tag"},
        {.header = "YUV4MPEG2 W2 H2\n", .message = "frame rate (F) tag"},
        {.header = "YUV4MPEG2 W0 H2 F30:1\n", .message = "invalid width"},
        {.header = "YUV4MPEG2 W2 H2 F30:0\n", .message = "invalid frame rate"},
        {.header = "YUV4MPEG2 W2 H2 F30:1 C420p16\n", .message = "unsupported colour space"},
        {.header = "YUV4MPEG2 W2 H2 F30:1 It\n", .message = "interlaced input"},
        {.header = "YUV4MPEG2 W2 H2 F30:1 Z9\n", .message = "unknown header tag"},
        {.header = "YUV4MPEG2 W2 H2 F30:1", .message = "truncated Y4M header"},
    });
    for (size_t index = 0; index < cases.size(); ++index) {
        auto const& test = cases[index];
        auto const path = write_file(
            dir,
            "y4m_bad_header_" + std::to_string(index) + ".y4m",
            std::string{test.header}
        );
        auto reader = Y4mReader::open(path);
        CHECK(!reader.has_value());
        if (!reader) {
            CHECK(reader.error().contains(test.message));
        }
    }
}

void test_truncated_frames_are_rejected(std::string const& dir) {
    std::string const header = "YUV4MPEG2 W2 H2 F30:1 C420\n";
    {
        // Luma and U are present; the V plane is missing.
        auto const path =
            write_file(dir, "y4m_truncated_payload.y4m", header + "FRAME\n" + sequence(0, 5));
        auto reader = Y4mReader::open(path);
        CHECK(reader.has_value());
        if (reader) {
            std::vector<Sample> y(4);
            std::vector<Sample> u(1);
            std::vector<Sample> v(1);
            auto frame = reader->read_frame(view(y, 2, 2), view(u, 1, 1), view(v, 1, 1));
            CHECK(!frame.has_value());
            if (!frame) {
                CHECK(frame.error().contains("truncated frame payload"));
            }
        }
    }
    {
        auto const path = write_file(dir, "y4m_truncated_frame_tag.y4m", header + "FRA");
        auto reader = Y4mReader::open(path);
        CHECK(reader.has_value());
        if (reader) {
            std::vector<Sample> y(4);
            std::vector<Sample> u(1);
            std::vector<Sample> v(1);
            auto frame = reader->read_frame(view(y, 2, 2), view(u, 1, 1), view(v, 1, 1));
            CHECK(!frame.has_value());
            if (!frame) {
                CHECK(frame.error().contains("truncated frame header"));
            }
        }
    }
}

void test_bad_frame_tag_is_rejected(std::string const& dir) {
    auto const path = write_file(dir, "y4m_bad_frame_tag.y4m", "YUV4MPEG2 W2 H2 F30:1\nFRAMX\n");
    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (reader) {
        std::vector<Sample> y(4);
        std::vector<Sample> uv(1);
        auto frame = reader->read_frame(view(y, 2, 2), view(uv, 1, 1), view(uv, 1, 1));
        CHECK(!frame.has_value());
        if (!frame) {
            CHECK(frame.error().contains("expected FRAME tag"));
        }
    }
}

void test_sample_above_bit_depth_is_rejected(std::string const& dir) {
    // 0x0400 is 1024, one more than the 10-bit maximum.
    std::string const contents = "YUV4MPEG2 W2 H2 F30:1 C420p10\n" + std::string{"FRAME\n"}
                                 + raw({0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})
                                 + raw({0, 0, 0, 0});
    auto const path = write_file(dir, "y4m_sample_range.y4m", contents);
    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (reader) {
        std::vector<Sample> y(4);
        std::vector<Sample> u(1);
        std::vector<Sample> v(1);
        auto frame = reader->read_frame(view(y, 2, 2), view(u, 1, 1), view(v, 1, 1));
        CHECK(!frame.has_value());
        if (!frame) {
            CHECK(frame.error().contains("exceeds bit depth"));
        }
    }
}

void test_plane_geometry_must_match(std::string const& dir) {
    auto const path = write_file(dir, "y4m_geometry.y4m", "YUV4MPEG2 W2 H2 F30:1 C420\nFRAME\n");
    auto reader = Y4mReader::open(path);
    CHECK(reader.has_value());
    if (!reader) {
        return;
    }
    std::vector<Sample> y(2);
    std::vector<Sample> u(1);
    std::vector<Sample> v(1);

    auto bad_luma = reader->read_frame(view(y, 2, 1), view(u, 1, 1), view(v, 1, 1));
    CHECK(!bad_luma.has_value());
    if (!bad_luma) {
        CHECK(bad_luma.error().contains("luma plane"));
    }
    auto bad_chroma = reader->read_frame(view(y, 2, 2), view(u, 1, 1), view(v, 2, 2));
    CHECK(!bad_chroma.has_value());
    if (!bad_chroma) {
        CHECK(bad_chroma.error().contains("chroma planes"));
    }
}

void test_missing_file_is_reported(std::string const& dir) {
    auto reader = Y4mReader::open(dir + "/y4m_does_not_exist.y4m");
    CHECK(!reader.has_value());
    if (!reader) {
        CHECK(reader.error().contains("cannot open"));
    }
}

void test_chroma_sizes_round_up() {
    CHECK(nyav2::chroma_width(ChromaFormat::Yuv420, 3) == 2);
    CHECK(nyav2::chroma_height(ChromaFormat::Yuv420, 3) == 2);
    CHECK(nyav2::chroma_width(ChromaFormat::Yuv422, 3) == 2);
    CHECK(nyav2::chroma_height(ChromaFormat::Yuv422, 3) == 3);
    CHECK(nyav2::chroma_width(ChromaFormat::Yuv444, 3) == 3);
    CHECK(nyav2::chroma_height(ChromaFormat::Yuv444, 3) == 3);
    CHECK(nyav2::chroma_width(ChromaFormat::Yuv400, 3) == 0);
    CHECK(nyav2::chroma_height(ChromaFormat::Yuv400, 3) == 0);
}

} // namespace

int main(int argc, char* const* argv) {
    if (argc < 2) {
        return EXIT_FAILURE;
    }
    std::string const dir = argv[1];
    test_8bit_420_odd_size(dir);
    test_10bit_444_little_endian(dir);
    test_mono_has_no_chroma(dir);
    test_header_without_frames_is_end_of_stream(dir);
    test_malformed_headers_are_rejected(dir);
    test_truncated_frames_are_rejected(dir);
    test_bad_frame_tag_is_rejected(dir);
    test_sample_above_bit_depth_is_rejected(dir);
    test_plane_geometry_must_match(dir);
    test_missing_file_is_reported(dir);
    test_chroma_sizes_round_up();
    return check_result();
}
