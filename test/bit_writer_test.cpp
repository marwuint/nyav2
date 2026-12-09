#include "Bitstream/bit_writer.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>

int main() {
    using nyav2::BitWriter;

    {
        BitWriter bw;
        bw.put_literal(0b101, 3);
        bw.put_literal(0xFF, 8);
        CHECK(bw.bit_count() == 11);
        CHECK(bw.byte_count() == 2);
        CHECK(!bw.byte_aligned());
        std::array<uint8_t, 2> const expected{0b10111111, 0b11100000};
        CHECK(bw.bytes()[0] == expected[0]);
        CHECK(bw.bytes()[1] == expected[1]);
    }
    {
        // uvlc: 0 -> "1", 1 -> "010", 2 -> "011", 3 -> "00100"
        BitWriter bw;
        bw.put_uvlc(0);
        bw.put_uvlc(1);
        bw.put_uvlc(2);
        bw.put_uvlc(3);
        CHECK(bw.bit_count() == 1 + 3 + 3 + 5);
        CHECK(bw.bytes()[0] == 0b10100110);
        CHECK(bw.bytes()[1] == 0b01000000);
    }
    return check_result();
}
