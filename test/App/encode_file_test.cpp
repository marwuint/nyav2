#include "check.hpp"
#include "encode_file.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <string_view>

// Files are written under the directory passed as argv[1] (the meson build directory).

namespace {

using nyav2::EncodeOptions;

constexpr int width = 96;
constexpr int height = 72;
constexpr int frames = 21;

// An 8-bit 4:2:0 clip whose samples follow a formula.
std::string write_clip(std::string const& dir) {
    std::string const path = dir + "/encode_file_test.y4m";
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out << "YUV4MPEG2 W" << width << " H" << height << " F30:1 Ip C420\n";
    for (int frame = 0; frame < frames; ++frame) {
        out << "FRAME\n";
        // Luma, then two chroma planes of half the size.
        for (int const divisor : {1, 2, 2}) {
            for (int y = 0; y < height / divisor; ++y) {
                for (int x = 0; x < width / divisor; ++x) {
                    out.put(static_cast<char>(((x * 3) + (y * 5) + (frame * 11)) % 251));
                }
            }
        }
    }
    return path;
}

EncodeOptions options_for(std::string const& path, int threads) {
    EncodeOptions options;
    options.input_path = path;
    options.config.thread_count = threads;
    options.config.hierarchical_levels = 3;
    options.config.superblock_size = 64;
    return options;
}

void encodes_the_file(std::string const& path) {
    auto const one = nyav2::encode_file(options_for(path, 1));
    CHECK(one.has_value());
    if (!one) {
        return;
    }
    CHECK(one->pictures == frames);
    CHECK(one->thread_count == 1);
    CHECK(one->stream_digest != 0);
    // The same file on more threads gives the same stream.
    auto const many = nyav2::encode_file(options_for(path, 6));
    CHECK(many.has_value());
    CHECK(many->stream_digest == one->stream_digest);

    EncodeOptions limited = options_for(path, 2);
    limited.frame_limit = 5;
    auto const five = nyav2::encode_file(limited);
    CHECK(five.has_value());
    CHECK(five->pictures == 5);
    CHECK(five->stream_digest != one->stream_digest);
}

void reports_errors(std::string const& path) {
    auto const missing = nyav2::encode_file(options_for(path + ".missing", 1));
    CHECK(!missing.has_value());
    EncodeOptions bad = options_for(path, 1);
    bad.config.qp = 999;
    auto const rejected = nyav2::encode_file(bad);
    CHECK(!rejected.has_value());
    CHECK(rejected.error() == "qp must be between 0 and 255");
}

void parses_the_command_line() {
    std::array<char const*, 9> const arguments{
        "-i",
        "clip.y4m",
        "--preset",
        "4",
        "--qp",
        "110",
        "--frames",
        "8",
        "--verbose",
    };
    auto const options = nyav2::parse_options(arguments);
    CHECK(options.has_value());
    if (options) {
        CHECK(options->input_path == "clip.y4m");
        CHECK(options->config.preset == 4);
        CHECK(options->config.qp == 110);
        CHECK(options->frame_limit == 8);
        CHECK(options->verbose);
    }
    // Each mistake has its own message.
    std::array<char const*, 2> const unknown{"--bogus", "1"};
    CHECK(nyav2::parse_options(unknown).error() == "unknown option --bogus");
    std::array<char const*, 3> const no_value{"-i", "clip.y4m", "--qp"};
    CHECK(nyav2::parse_options(no_value).error() == "--qp needs a value");
    std::array<char const*, 4> const not_a_number{"-i", "clip.y4m", "--qp", "abc"};
    CHECK(nyav2::parse_options(not_a_number).error() == "--qp: 'abc' is not a valid number");
    std::array<char const*, 2> const no_input{"--qp", "100"};
    CHECK(nyav2::parse_options(no_input).error() == "no input file; give one with -i");
    CHECK(nyav2::usage().contains("--preset"));
}

} // namespace

int main(int argc, char** argv) {
    std::span<char const* const> const arguments(argv, static_cast<size_t>(argc));
    if (arguments.size() < 2) {
        return EXIT_FAILURE;
    }
    std::string const path = write_clip(arguments[1]);
    encodes_the_file(path);
    reports_errors(path);
    parses_the_command_line();
    return check_result();
}
