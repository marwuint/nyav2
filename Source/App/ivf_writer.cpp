#include "ivf_writer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <utility>

namespace nyav2 {
namespace {

constexpr size_t file_header_size = 32;
constexpr size_t frame_header_size = 12;
constexpr std::array<uint8_t, 4> signature{'D', 'K', 'I', 'F'};
// The AV2 fourcc "AV02", written in byte order.
constexpr std::array<uint8_t, 4> av2_fourcc{'A', 'V', '0', '2'};

// Stores `value` in `out` as little-endian bytes.
void store_le(std::span<uint8_t> out, uint64_t value) {
    for (auto& byte : out) {
        byte = static_cast<uint8_t>(value & 0xFFU);
        value >>= 8U;
    }
}

[[nodiscard]] std::array<uint8_t, file_header_size> make_file_header(
    IvfInfo const& info,
    uint32_t frame_count
) {
    std::array<uint8_t, file_header_size> header{};
    std::ranges::copy(signature, header.begin());
    std::span<uint8_t> const fields{header};
    store_le(fields.subspan(4, 2), 0); // version
    store_le(fields.subspan(6, 2), file_header_size);
    std::ranges::copy(av2_fourcc, header.begin() + 8);
    store_le(fields.subspan(12, 2), info.width);
    store_le(fields.subspan(14, 2), info.height);
    store_le(fields.subspan(16, 4), info.frame_rate_num);
    store_le(fields.subspan(20, 4), info.frame_rate_den);
    store_le(fields.subspan(24, 4), frame_count);
    // Bytes 28..31 are unused and stay zero.
    return header;
}

[[nodiscard]] std::array<uint8_t, frame_header_size> make_frame_header(
    uint64_t pts,
    uint32_t size
) {
    std::array<uint8_t, frame_header_size> header{};
    std::span<uint8_t> const fields{header};
    store_le(fields.subspan(0, 4), size);
    store_le(fields.subspan(4, 8), pts);
    return header;
}

[[nodiscard]] bool write_bytes(std::ofstream& out, std::span<uint8_t const> bytes) {
    out.write(
        reinterpret_cast<char const*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())
    );
    return static_cast<bool>(out);
}

} // namespace

IvfWriter::IvfWriter(std::ofstream stream, IvfInfo info)
    : stream_(std::move(stream))
    , info_(info) {}

IvfWriter::~IvfWriter() {
    std::ignore = close();
}

std::expected<IvfWriter, std::string> IvfWriter::create(
    std::string const& path,
    IvfInfo const& info
) {
    if (info.width == 0 || info.height == 0) {
        return std::unexpected{std::string{"IVF dimensions must be non-zero"}};
    }
    if (info.frame_rate_num == 0 || info.frame_rate_den == 0) {
        return std::unexpected{std::string{"IVF frame rate must be non-zero"}};
    }
    std::ofstream stream{path, std::ios::binary | std::ios::trunc};
    if (!stream.is_open()) {
        return std::unexpected{std::format("cannot create '{}'", path)};
    }
    if (!write_bytes(stream, make_file_header(info, 0))) {
        return std::unexpected{std::format("cannot write IVF header to '{}'", path)};
    }
    return IvfWriter{std::move(stream), info};
}

std::expected<void, std::string> IvfWriter::write_frame(
    uint64_t pts,
    std::span<uint8_t const> payload
) {
    if (!stream_.is_open()) {
        return std::unexpected{std::string{"IVF writer is closed"}};
    }
    if (payload.size() > std::numeric_limits<uint32_t>::max()) {
        return std::unexpected{std::format("IVF frame of {} bytes is too large", payload.size())};
    }
    auto const header = make_frame_header(pts, static_cast<uint32_t>(payload.size()));
    if (!write_bytes(stream_, header) || !write_bytes(stream_, payload)) {
        return std::unexpected{std::string{"failed to write IVF frame"}};
    }
    ++frame_count_;
    return {};
}

std::expected<void, std::string> IvfWriter::close() {
    if (!stream_.is_open()) {
        return {};
    }
    stream_.seekp(0);
    bool const header_written = write_bytes(stream_, make_file_header(info_, frame_count_));
    stream_.close();
    if (!header_written || stream_.fail()) {
        return std::unexpected{std::string{"failed to finalise IVF file"}};
    }
    return {};
}

} // namespace nyav2
