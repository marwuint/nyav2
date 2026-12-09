#include "Bitstream/bit_writer.hpp"

#include <bit>

namespace nyav2 {

void BitWriter::put_bit(bool const bit) {
    if (bit_count_ % 8 == 0) {
        bytes_.push_back(0);
    }
    if (bit) {
        bytes_.back() |= static_cast<uint8_t>(0x80U >> (bit_count_ % 8));
    }
    ++bit_count_;
}

void BitWriter::put_literal(uint32_t const value, int const bits) {
    for (int i = bits; i > 0; --i) {
        put_bit(((value >> static_cast<uint32_t>(i - 1)) & 1U) != 0);
    }
}

void BitWriter::put_uvlc(uint32_t const value) {
    uint32_t const v = value + 1;
    int const leading_zeros = std::bit_width(v) - 1;
    put_literal(0, leading_zeros);
    put_literal(v, leading_zeros + 1);
}

void BitWriter::put_svlc(int32_t const value) {
    if (value <= 0) {
        put_uvlc(2 * static_cast<uint32_t>(-value));
    } else {
        put_uvlc((2 * static_cast<uint32_t>(value)) - 1);
    }
}

} // namespace nyav2
