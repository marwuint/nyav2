#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nyav2 {

// The error of a parser that returns std::expected<T, std::string>.
[[nodiscard]] inline std::unexpected<std::string> parse_error(std::string message) {
    return std::unexpected(std::move(message));
}

// FNV-1a, 32 bits. Model and tensor files carry it to catch truncation and corruption.
[[nodiscard]] constexpr uint32_t fnv1a(std::span<uint8_t const> bytes) {
    uint32_t hash = 0x811C9DC5U;
    for (uint8_t const b : bytes) {
        hash = (hash ^ b) * 0x01000193U;
    }
    return hash;
}

// Little-endian reader over a byte span. A read past the end returns zero and marks the reader
// failed; the caller checks `ok()` once per record instead of after every field.
class ByteReader {
  public:
    explicit constexpr ByteReader(std::span<uint8_t const> bytes)
        : bytes_(bytes) {}

    [[nodiscard]] constexpr bool ok() const {
        return ok_;
    }

    [[nodiscard]] constexpr size_t position() const {
        return position_;
    }

    [[nodiscard]] constexpr size_t remaining() const {
        return bytes_.size() - position_;
    }

    [[nodiscard]] constexpr std::span<uint8_t const> bytes(size_t count) {
        if (count > remaining()) {
            ok_ = false;
            position_ = bytes_.size();
            return {};
        }
        std::span<uint8_t const> const out = bytes_.subspan(position_, count);
        position_ += count;
        return out;
    }

    constexpr void skip(size_t count) {
        static_cast<void>(bytes(count));
    }

    template<typename T>
    [[nodiscard]] constexpr T read() {
        std::span<uint8_t const> const raw = bytes(sizeof(T));
        if (raw.empty()) {
            return T{};
        }
        using Bits = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;
        Bits value = 0;
        for (size_t i = 0; i < sizeof(T); ++i) {
            value |= static_cast<Bits>(raw[i]) << (8 * i);
        }
        if constexpr (sizeof(T) == sizeof(Bits)) {
            return std::bit_cast<T>(value);
        } else {
            using Narrow = std::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
            return std::bit_cast<T>(static_cast<Narrow>(value));
        }
    }

    // A NUL-padded name of `size` bytes. Returns false, without consuming more than `size`
    // bytes, when no NUL terminates it or a byte is not printable ASCII.
    [[nodiscard]] bool name(size_t size, std::string& out) {
        std::span<uint8_t const> const raw = bytes(size);
        out.clear();
        for (uint8_t const c : raw) {
            if (c == 0) {
                return true;
            }
            if (c < 0x20 || c > 0x7E) {
                return false;
            }
            out.push_back(static_cast<char>(c));
        }
        return false;
    }

  private:
    std::span<uint8_t const> bytes_;
    size_t position_ = 0;
    bool ok_ = true;
};

// Little-endian writer appending to a byte vector.
class ByteWriter {
  public:
    explicit ByteWriter(std::vector<uint8_t>& out)
        : out_(out) {}

    template<typename T>
    void write(T value) {
        using Bits = std::conditional_t<
            sizeof(T) == 8,
            uint64_t,
            std::conditional_t<
                sizeof(T) == 4,
                uint32_t,
                std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;
        auto const bits = std::bit_cast<Bits>(value);
        for (size_t i = 0; i < sizeof(T); ++i) {
            out_.push_back(static_cast<uint8_t>(bits >> (8 * i)));
        }
    }

    void bytes(std::span<uint8_t const> data) {
        out_.insert(out_.end(), data.begin(), data.end());
    }

    void name(std::string const& text, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            out_.push_back(i < text.size() ? static_cast<uint8_t>(text[i]) : uint8_t{0});
        }
    }

  private:
    std::vector<uint8_t>& out_;
};

} // namespace nyav2
