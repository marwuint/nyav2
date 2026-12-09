#pragma once

#include "Globals/contracts.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

// CeilLog2(x), AV2 spec 4.8.
[[nodiscard]] constexpr int ceil_log2(uint32_t const x) {
    return x < 2 ? 0 : std::bit_width(x - 1);
}

// MSB-first bit writer for header syntax (OBU/sequence/frame headers).
// Mirrors the AV2 spec descriptors f(n), uvlc() and svlc().
class BitWriter {
  public:
    void put_bit(bool bit);

    // f(n): `bits` in [0, 32], most significant bit first.
    void put_literal(uint32_t value, int bits) NY_PRE(bits >= 0 && bits <= 32) NY_PRE(
        bits == 32 || value < (uint32_t{1} << bits)
    );

    // uvlc(): Exp-Golomb style code used by AV1/AV2 headers.
    void put_uvlc(uint32_t value) NY_PRE(value != UINT32_MAX);

    // svlc(): signed variant mapped through uvlc().
    void put_svlc(int32_t value) NY_PRE(value != INT32_MIN);

    // su(bits), AV2 spec 4.11.7: two's complement in `bits` bits.
    void put_su(int32_t value, int bits) NY_PRE(bits >= 1 && bits <= 31) NY_PRE(
        value >= -(int32_t{1} << (bits - 1)) && value < (int32_t{1} << (bits - 1))
    );

    // ns(n), AV2 spec 4.11.8: `value` in [0, n). Writes nothing when n is 1.
    void put_ns(uint32_t n, uint32_t value) NY_PRE(n >= 1 && n <= (uint32_t{1} << 31)) NY_PRE(
        value < n
    );

    // trailing_bits(), AV2 spec 5.2.3: a one, then zeros up to the byte boundary.
    void put_trailing_bits();

    // byte_alignment(), AV2 spec 5.2.4: zeros up to the byte boundary.
    void put_byte_alignment();

    [[nodiscard]] bool byte_aligned() const {
        return bit_count_ % 8 == 0;
    }

    [[nodiscard]] size_t bit_count() const {
        return bit_count_;
    }

    [[nodiscard]] size_t byte_count() const {
        return (bit_count_ + 7) / 8;
    }

    [[nodiscard]] std::span<uint8_t const> bytes() const {
        return bytes_;
    }

  private:
    std::vector<uint8_t> bytes_;
    size_t bit_count_ = 0;
};

} // namespace nyav2
