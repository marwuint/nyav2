#pragma once

#include "Common/sample.hpp"

#include <cstdint>
#include <expected>
#include <fstream>
#include <string>

namespace nyav2 {

enum class ChromaFormat : uint8_t {
    Mono,
    Yuv420,
    Yuv422,
    Yuv444,
};

struct Y4mInfo {
    int width = 0;
    int height = 0;
    uint32_t frame_rate_num = 0;
    uint32_t frame_rate_den = 0;
    ChromaFormat chroma_format = ChromaFormat::Yuv420;
    BitDepth bit_depth = BitDepth::Eight;
};

// Chroma plane size for a luma size. Odd luma sizes round up, as in Y4M.
[[nodiscard]] int chroma_width(ChromaFormat format, int luma_width);
[[nodiscard]] int chroma_height(ChromaFormat format, int luma_height);

// Reads a progressive YUV4MPEG2 stream. Samples are widened to `Sample` at every bit depth.
class Y4mReader {
  public:
    // Opens the file and parses its header. Missing W, H or F tags, interlaced input and
    // unknown colour spaces are errors. A missing C tag means 8-bit 4:2:0, as in Y4M.
    [[nodiscard]] static std::expected<Y4mReader, std::string> open(std::string const& path);

    [[nodiscard]] Y4mInfo const& info() const {
        return info_;
    }

    // Reads the next frame into the caller's planes. Returns false at a clean end of stream.
    // The planes must match info(): `y` is width x height, `u` and `v` are the chroma
    // sizes. For mono streams `u` and `v` are not touched.
    [[nodiscard]] std::expected<bool, std::string> read_frame(
        PlaneView y,
        PlaneView u,
        PlaneView v
    );

  private:
    Y4mReader(std::ifstream stream, Y4mInfo info);

    std::ifstream stream_;
    Y4mInfo info_;
};

} // namespace nyav2
