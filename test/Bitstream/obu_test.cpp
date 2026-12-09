#include "Bitstream/obu.hpp"
#include "check.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace {

using nyav2::ObuHeader;
using nyav2::ObuType;

void check_validity() {
    CHECK((ObuHeader{}.is_valid()));
    CHECK((!ObuHeader{.type = std::bit_cast<ObuType>(uint8_t{0})}.is_valid()));
    CHECK((!ObuHeader{.type = std::bit_cast<ObuType>(uint8_t{26})}.is_valid()));
    CHECK(
        (!ObuHeader{.type = ObuType::RegularTileGroup, .tlayer_id = 4, .xlayer_id = 0}.is_valid())
    );
    CHECK(
        (!ObuHeader{.type = ObuType::RegularTileGroup, .mlayer_id = 8, .xlayer_id = 0}.is_valid())
    );
    CHECK((!ObuHeader{.type = ObuType::RegularTileGroup, .xlayer_id = 32}.is_valid()));
    // Temporal delimiter and MSDO live on the global layer.
    CHECK((!ObuHeader{.type = ObuType::TemporalDelimiter, .xlayer_id = 0}.is_valid()));
    CHECK((!ObuHeader{.type = ObuType::MultiStreamDecoderOperation, .xlayer_id = 3}.is_valid()));
    // The global layer carries tlayer 0 and mlayer 0.
    CHECK(
        (!ObuHeader{.type = ObuType::SequenceHeader, .tlayer_id = 1, .xlayer_id = 31}.is_valid())
    );
    CHECK(
        (!ObuHeader{.type = ObuType::SequenceHeader, .mlayer_id = 1, .xlayer_id = 31}.is_valid())
    );
    CHECK((ObuHeader{.type = ObuType::SequenceHeader, .xlayer_id = 31}.is_valid()));
}

void check_known_bytes() {
    // Temporal delimiter: no extension, type 2, tlayer 0 -> 0b0'00010'00.
    std::vector<uint8_t> out;
    nyav2::write_obu(out, ObuHeader{}, {});
    CHECK((out == std::vector<uint8_t>{0x01, 0x08}));

    // Regular tile group, tlayer 2, base layer, 3 payload bytes.
    out.clear();
    std::array<uint8_t, 3> const payload{0x11, 0x22, 0x33};
    nyav2::write_obu(
        out,
        ObuHeader{.type = ObuType::RegularTileGroup, .tlayer_id = 2, .xlayer_id = 0},
        payload
    );
    CHECK((out == std::vector<uint8_t>{0x04, 0x1E, 0x11, 0x22, 0x33}));

    // Extension byte: mlayer 5, xlayer 9.
    out.clear();
    nyav2::write_obu(
        out,
        ObuHeader{.type = ObuType::Padding, .mlayer_id = 5, .xlayer_id = 9},
        {}
    );
    CHECK((out == std::vector<uint8_t>{0x02, 0xE4, 0xA9}));
}

void check_leb128() {
    CHECK(nyav2::leb128_size(0) == 1);
    CHECK(nyav2::leb128_size(127) == 1);
    CHECK(nyav2::leb128_size(128) == 2);
    CHECK(nyav2::leb128_size(UINT64_MAX) == 10);
    std::vector<uint8_t> out;
    nyav2::write_leb128(out, 300);
    CHECK((out == std::vector<uint8_t>{0xAC, 0x02}));
}

} // namespace

int main() {
    check_validity();
    check_known_bytes();
    check_leb128();
    return check_result();
}
