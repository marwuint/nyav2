#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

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
