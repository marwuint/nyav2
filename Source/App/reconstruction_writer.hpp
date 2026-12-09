#pragma once

#include "Common/sample.hpp"
#include "Pipeline/reconstruction.hpp"

#include <cstdint>
#include <expected>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace nyav2 {

// Writes reconstructed pictures to a file in display order, as the conformance harness reads
// them: raw planar frames, luma then chroma, the visible area only. A sample is one byte at 8
// bits and two bytes, little-endian, at every other depth.
//
// Pictures finish in coding order, so one that arrives early waits until the pictures before it
// have been written.
class ReconstructionWriter {
  public:
    [[nodiscard]] static std::expected<ReconstructionWriter, std::string> open(
        std::string const& path,
        BitDepth bit_depth
    );

    // Takes a picture and writes every picture that is now next in display order.
    [[nodiscard]] std::expected<void, std::string> add(ReconstructedPicture picture);

    // Flushes the file. Fails when a picture is missing, so that a gap in the display order is
    // not mistaken for a short clip.
    [[nodiscard]] std::expected<void, std::string> finish();

    // Pictures in the file so far.
    [[nodiscard]] int64_t written() const {
        return next_display_order_;
    }

  private:
    ReconstructionWriter(std::string path, std::ofstream file, BitDepth bit_depth);

    [[nodiscard]] std::expected<void, std::string> write(ReconstructedPicture const& picture);

    std::string path_;
    std::ofstream file_;
    BitDepth bit_depth_;
    int64_t next_display_order_ = 0;
    std::map<int64_t, ReconstructedPicture> waiting_;
    std::vector<char> bytes_;
};

} // namespace nyav2
