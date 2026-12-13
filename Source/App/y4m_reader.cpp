#include "y4m_reader.hpp"

#include "Common/sample.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace nyav2 {
namespace {

constexpr std::string_view magic = "YUV4MPEG2";
constexpr std::string_view frame_tag = "FRAME";
constexpr size_t max_line_length = 1024;

struct ColorSpace {
    std::string_view token;
    ChromaFormat chroma_format;
    BitDepth bit_depth;
};

constexpr auto color_spaces = std::to_array<ColorSpace>({
    {.token = "420", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Eight},
    {.token = "420jpeg", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Eight},
    {.token = "420mpeg2", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Eight},
    {.token = "420paldv", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Eight},
    {.token = "420p10", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Ten},
    {.token = "420p12", .chroma_format = ChromaFormat::Yuv420, .bit_depth = BitDepth::Twelve},
    {.token = "422", .chroma_format = ChromaFormat::Yuv422, .bit_depth = BitDepth::Eight},
    {.token = "422p10", .chroma_format = ChromaFormat::Yuv422, .bit_depth = BitDepth::Ten},
    {.token = "422p12", .chroma_format = ChromaFormat::Yuv422, .bit_depth = BitDepth::Twelve},
    {.token = "444", .chroma_format = ChromaFormat::Yuv444, .bit_depth = BitDepth::Eight},
    {.token = "444p10", .chroma_format = ChromaFormat::Yuv444, .bit_depth = BitDepth::Ten},
    {.token = "444p12", .chroma_format = ChromaFormat::Yuv444, .bit_depth = BitDepth::Twelve},
    {.token = "mono", .chroma_format = ChromaFormat::Yuv400, .bit_depth = BitDepth::Eight},
    {.token = "mono10", .chroma_format = ChromaFormat::Yuv400, .bit_depth = BitDepth::Ten},
    {.token = "mono12", .chroma_format = ChromaFormat::Yuv400, .bit_depth = BitDepth::Twelve},
});

struct Ratio {
    uint32_t num;
    uint32_t den;
};

// True when `line` starts with `tag` and the tag ends at a space or at the end of the line.
[[nodiscard]] bool has_tag(std::string_view line, std::string_view tag) {
    return line.starts_with(tag) && (line.size() == tag.size() || line[tag.size()] == ' ');
}

template<typename T>
[[nodiscard]] std::optional<T> parse_number(std::string_view text) {
    T value{};
    auto const [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

[[nodiscard]] std::optional<Ratio> parse_ratio(std::string_view text) {
    size_t const colon = text.find(':');
    if (colon == std::string_view::npos) {
        return std::nullopt;
    }
    auto const num = parse_number<uint32_t>(text.substr(0, colon));
    auto const den = parse_number<uint32_t>(text.substr(colon + 1));
    if (!num || !den) {
        return std::nullopt;
    }
    return Ratio{.num = *num, .den = *den};
}

[[nodiscard]] std::expected<std::string, std::string> read_line(
    std::istream& in,
    std::string_view what
) {
    std::string line;
    while (true) {
        int const c = in.get();
        if (c == std::char_traits<char>::eof()) {
            return std::unexpected{std::format("truncated {}", what)};
        }
        if (c == '\n') {
            return line;
        }
        if (line.size() == max_line_length) {
            return std::unexpected{std::format("{} longer than {} bytes", what, max_line_length)};
        }
        line.push_back(static_cast<char>(c));
    }
}

// Space-separated tags, each a one-letter key. Unknown keys are errors.
[[nodiscard]] std::expected<Y4mInfo, std::string> parse_header(std::string_view line) {
    if (!has_tag(line, magic)) {
        return std::unexpected{std::string{"not a YUV4MPEG2 stream"}};
    }
    line.remove_prefix(magic.size());

    Y4mInfo info;
    bool seen_width = false;
    bool seen_height = false;
    bool seen_rate = false;
    while (true) {
        size_t const start = line.find_first_not_of(' ');
        if (start == std::string_view::npos) {
            break;
        }
        line.remove_prefix(start);
        std::string_view const token = line.substr(0, line.find(' '));
        line.remove_prefix(token.size());
        std::string_view const value = token.substr(1);

        switch (token.front()) {
        case 'W': {
            auto const width = parse_number<int>(value);
            if (!width || *width <= 0) {
                return std::unexpected{std::format("invalid width '{}'", value)};
            }
            info.width = *width;
            seen_width = true;
            break;
        }
        case 'H': {
            auto const height = parse_number<int>(value);
            if (!height || *height <= 0) {
                return std::unexpected{std::format("invalid height '{}'", value)};
            }
            info.height = *height;
            seen_height = true;
            break;
        }
        case 'F': {
            auto const rate = parse_ratio(value);
            if (!rate || rate->num == 0 || rate->den == 0) {
                return std::unexpected{std::format("invalid frame rate '{}'", value)};
            }
            info.frame_rate_num = rate->num;
            info.frame_rate_den = rate->den;
            seen_rate = true;
            break;
        }
        case 'I':
            if (value != "p") {
                return std::unexpected{std::string{"interlaced input is not supported"}};
            }
            break;
        case 'A':
            if (!parse_ratio(value)) {
                return std::unexpected{std::format("invalid pixel aspect ratio '{}'", value)};
            }
            break;
        case 'C': {
            auto const* const space = std::ranges::find(color_spaces, value, &ColorSpace::token);
            if (space == color_spaces.end()) {
                return std::unexpected{std::format("unsupported colour space '{}'", value)};
            }
            info.chroma_format = space->chroma_format;
            info.bit_depth = space->bit_depth;
            break;
        }
        case 'X':
            // A free-form comment runs to the end of the line.
            line = {};
            break;
        default:
            return std::unexpected{std::format("unknown header tag '{}'", token)};
        }
    }

    if (!seen_width) {
        return std::unexpected{std::string{"header has no width (W) tag"}};
    }
    if (!seen_height) {
        return std::unexpected{std::string{"header has no height (H) tag"}};
    }
    if (!seen_rate) {
        return std::unexpected{std::string{"header has no frame rate (F) tag"}};
    }
    return info;
}

[[nodiscard]] bool plane_matches(PlaneView plane, int width, int height) {
    return plane.width == width && plane.height == height;
}

[[nodiscard]] std::expected<void, std::string> read_plane(
    std::istream& in,
    PlaneView plane,
    BitDepth depth
) {
    size_t const bytes_per_sample = depth == BitDepth::Eight ? 1U : 2U;
    // Two-byte samples are little-endian in the file: on such a machine they are read in place.
    bool const in_place =
        bytes_per_sample == sizeof(Sample) && std::endian::native == std::endian::little;
    std::vector<uint8_t> bytes(in_place ? 0 : static_cast<size_t>(plane.width) * bytes_per_sample);
    auto const limit = static_cast<unsigned>(max_sample(depth));
    for (int row = 0; row < plane.height; ++row) {
        auto const samples = plane.row(row);
        auto const size = static_cast<std::streamsize>(samples.size() * bytes_per_sample);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the stream reads bytes.
        in.read(
            reinterpret_cast<char*>(in_place ? static_cast<void*>(samples.data()) : bytes.data()),
            size
        );
        if (in.gcount() != size) {
            return std::unexpected{std::string{"truncated frame payload"}};
        }
        if (!in_place) {
            for (size_t x = 0; x < samples.size(); ++x) {
                uint8_t const* const src = bytes.data() + (x * bytes_per_sample);
                auto value = static_cast<unsigned>(src[0]);
                if (bytes_per_sample == 2) {
                    value |= static_cast<unsigned>(src[1]) << 8U;
                }
                samples[x] = static_cast<Sample>(value);
            }
        }
        // One comparison a row: the largest sample decides.
        unsigned largest = 0;
        for (Sample const sample : samples) {
            largest = std::max<unsigned>(largest, sample);
        }
        if (largest > limit) {
            return std::unexpected{std::format("sample value {} exceeds bit depth", largest)};
        }
    }
    return {};
}

} // namespace

int chroma_width(ChromaFormat format, int luma_width) {
    switch (format) {
    case ChromaFormat::Yuv400:
        return 0;
    case ChromaFormat::Yuv420:
    case ChromaFormat::Yuv422:
        return (luma_width + 1) / 2;
    case ChromaFormat::Yuv444:
        return luma_width;
    }
    return 0;
}

int chroma_height(ChromaFormat format, int luma_height) {
    switch (format) {
    case ChromaFormat::Yuv400:
        return 0;
    case ChromaFormat::Yuv420:
        return (luma_height + 1) / 2;
    case ChromaFormat::Yuv422:
    case ChromaFormat::Yuv444:
        return luma_height;
    }
    return 0;
}

Y4mReader::Y4mReader(std::ifstream stream, Y4mInfo info)
    : stream_(std::move(stream))
    , info_(info) {}

std::expected<Y4mReader, std::string> Y4mReader::open(std::string const& path) {
    std::ifstream stream{path, std::ios::binary};
    if (!stream.is_open()) {
        return std::unexpected{std::format("cannot open '{}'", path)};
    }
    auto line = read_line(stream, "Y4M header");
    if (!line) {
        return std::unexpected{line.error()};
    }
    auto info = parse_header(*line);
    if (!info) {
        return std::unexpected{info.error()};
    }
    Y4mReader reader{std::move(stream), *info};
    std::streampos const start = reader.stream_.tellg();
    reader.stream_.seekg(0, std::ios::end);
    std::streampos const end = reader.stream_.tellg();
    reader.stream_.clear();
    reader.stream_.seekg(start);
    if (start != std::streampos(-1) && end != std::streampos(-1) && reader.stream_.good()) {
        int64_t const sample_bytes = info->bit_depth == BitDepth::Eight ? 1 : 2;
        int64_t samples = int64_t{info->width} * info->height;
        if (info->chroma_format != ChromaFormat::Yuv400) {
            samples += 2 * int64_t{chroma_width(info->chroma_format, info->width)}
                       * chroma_height(info->chroma_format, info->height);
        }
        int64_t const frame_bytes = std::ssize(frame_tag) + 1 + (samples * sample_bytes);
        reader.frame_count_ = static_cast<int64_t>(end - start) / frame_bytes;
    } else {
        reader.stream_.clear();
    }
    return reader;
}

std::expected<bool, std::string> Y4mReader::read_frame(PlaneView y, PlaneView u, PlaneView v) {
    if (!plane_matches(y, info_.width, info_.height)) {
        return std::unexpected{std::string{"luma plane does not match the stream size"}};
    }
    bool const has_chroma = info_.chroma_format != ChromaFormat::Yuv400;
    int const cw = chroma_width(info_.chroma_format, info_.width);
    int const ch = chroma_height(info_.chroma_format, info_.height);
    if (has_chroma && (!plane_matches(u, cw, ch) || !plane_matches(v, cw, ch))) {
        return std::unexpected{std::string{"chroma planes do not match the stream format"}};
    }

    if (stream_.peek() == std::char_traits<char>::eof()) {
        return false;
    }
    auto line = read_line(stream_, "frame header");
    if (!line) {
        return std::unexpected{line.error()};
    }
    if (!has_tag(*line, frame_tag)) {
        return std::unexpected{std::format("expected FRAME tag, found '{}'", *line)};
    }

    if (auto status = read_plane(stream_, y, info_.bit_depth); !status) {
        return std::unexpected{status.error()};
    }
    if (has_chroma) {
        if (auto status = read_plane(stream_, u, info_.bit_depth); !status) {
            return std::unexpected{status.error()};
        }
        if (auto status = read_plane(stream_, v, info_.bit_depth); !status) {
            return std::unexpected{status.error()};
        }
    }
    return true;
}

} // namespace nyav2
