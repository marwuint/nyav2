#pragma once

#include <cstdint>
#include <expected>
#include <fstream>
#include <span>
#include <string>

namespace nyav2 {

struct IvfInfo {
    uint16_t width = 0;
    uint16_t height = 0;
    // The IVF rate and scale fields hold the frame rate as num / den.
    uint32_t frame_rate_num = 0;
    uint32_t frame_rate_den = 0;
};

// Writes an IVF file with the AV2 fourcc. The header is written on create(); close() rewrites
// it with the frame count. The destructor closes the file too, but cannot report errors.
class IvfWriter {
  public:
    // Fails when a dimension or frame rate is zero, or when the file cannot be created.
    [[nodiscard]] static std::expected<IvfWriter, std::string> create(
        std::string const& path,
        IvfInfo const& info
    );

    // Appends one frame. `pts` is in frame-rate units. The payload is at most UINT32_MAX bytes.
    [[nodiscard]] std::expected<void, std::string> write_frame(
        uint64_t pts,
        std::span<uint8_t const> payload
    );

    // Finalises the frame count and closes the file. Calling it again does nothing.
    [[nodiscard]] std::expected<void, std::string> close();

    IvfWriter(IvfWriter&&) = default;
    IvfWriter& operator=(IvfWriter&&) = delete;
    IvfWriter(IvfWriter const&) = delete;
    IvfWriter& operator=(IvfWriter const&) = delete;
    ~IvfWriter();

  private:
    IvfWriter(std::ofstream stream, IvfInfo info);

    std::ofstream stream_;
    IvfInfo info_;
    uint32_t frame_count_ = 0;
};

} // namespace nyav2
