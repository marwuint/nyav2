#include "Bitstream/obu.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/obu_util.h"
#include "av2/encoder/bitstream.h"
#include "avm/avm_integer.h"
}

namespace {

using nyav2::ObuType;

constexpr int first_obu_type = 1;
constexpr int last_obu_type = 25;

// av2_write_obu_header() takes the whole extension byte as `obu_layer`: mlayer, then xlayer.
std::vector<uint8_t> reference_header(nyav2::ObuHeader const& header) {
    std::array<uint8_t, 2> buffer{};
    int const obu_layer = (header.mlayer_id << 5) | header.xlayer_id;
    uint32_t const size = av2_write_obu_header(
        static_cast<OBU_TYPE>(header.type),
        header.tlayer_id,
        obu_layer,
        buffer.data()
    );
    return {buffer.begin(), buffer.begin() + size};
}

std::vector<uint8_t> our_header(nyav2::ObuHeader const& header) {
    nyav2::BitWriter writer;
    nyav2::write_obu_header(writer, header);
    std::span<uint8_t const> const bytes = writer.bytes();
    std::vector<uint8_t> copy(bytes.size());
    std::ranges::copy(bytes, copy.begin());
    return copy;
}

void check_headers() {
    int legal = 0;
    int extended = 0;
    for (int type = first_obu_type; type <= last_obu_type; ++type) {
        for (int tlayer = 0; tlayer <= nyav2::max_tlayer_id; ++tlayer) {
            for (int mlayer = 0; mlayer <= nyav2::max_mlayer_id; ++mlayer) {
                for (int xlayer = 0; xlayer <= nyav2::global_xlayer_id; ++xlayer) {
                    nyav2::ObuHeader const header{
                        .type = static_cast<ObuType>(type),
                        .tlayer_id = static_cast<uint8_t>(tlayer),
                        .mlayer_id = static_cast<uint8_t>(mlayer),
                        .xlayer_id = static_cast<uint8_t>(xlayer),
                    };
                    if (!header.is_valid()) {
                        continue;
                    }
                    ++legal;
                    std::vector<uint8_t> const expected = reference_header(header);
                    std::vector<uint8_t> const got = our_header(header);
                    CHECK(got == expected);
                    CHECK(got.size() == header.size());
                    extended += header.has_extension() ? 1 : 0;
                }
            }
        }
    }
    // 25 types x 4 x 8 x 32 combinations, minus those the spec forbids.
    CHECK(legal > 0);
    CHECK(extended > 0);
    CHECK(legal > extended);
}

void check_leb128() {
    std::vector<uint64_t> values;
    for (int k = 0; k <= 9; ++k) {
        uint64_t const edge = k == 0 ? 0 : uint64_t{1} << (7 * k);
        values.push_back(edge);
        values.push_back(edge + 1);
        if (edge != 0) {
            values.push_back(edge - 1);
        }
    }
    values.push_back(UINT32_MAX - 1);
    values.push_back(UINT32_MAX);
    values.push_back(uint64_t{UINT32_MAX} + 1);
    values.push_back(UINT64_MAX - 1);
    values.push_back(UINT64_MAX);
    std::mt19937_64 rng(2468);
    for (int i = 0; i < 20000; ++i) {
        values.push_back(rng() >> (rng() % 64));
    }

    for (uint64_t const value : values) {
        CHECK(nyav2::leb128_size(value) == avm_uleb_size_in_bytes(value));
        if (value > nyav2::max_leb128_value) {
            continue;
        }
        std::array<uint8_t, 8> expected{};
        size_t expected_size = 0;
        CHECK(avm_uleb_encode(value, expected.size(), expected.data(), &expected_size) == 0);

        std::vector<uint8_t> got;
        nyav2::write_leb128(got, value);
        CHECK(got.size() == expected_size);
        for (size_t i = 0; i < got.size() && i < expected_size; ++i) {
            CHECK(got[i] == expected[i]);
        }

        // The size field as av2_write_uleb_obu_size() writes it, after `header_size` bytes. It
        // passes a 4-byte `available`, so it refuses sizes that need five bytes.
        std::array<uint8_t, 16> sized{};
        int const status = av2_write_uleb_obu_size(3, value, sized.data());
        if (got.size() <= 4) {
            CHECK(status == 0);
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(sized[3 + i] == got[i]);
            }
        } else {
            CHECK(status != 0);
        }
    }
}

void check_framing() {
    std::mt19937 rng(1357);
    size_t framed = 0;
    for (int round = 0; round < 5000; ++round) {
        nyav2::ObuHeader header;
        do {
            header.type = static_cast<ObuType>(first_obu_type + rng() % last_obu_type);
            header.tlayer_id = static_cast<uint8_t>(rng() % 4);
            header.mlayer_id = static_cast<uint8_t>(rng() % 8);
            header.xlayer_id = static_cast<uint8_t>(rng() % 32);
            if (rng() % 3 == 0) {
                header.xlayer_id = nyav2::global_xlayer_id;
            }
            if (rng() % 3 == 0) {
                header.mlayer_id = 0;
            }
        } while (!header.is_valid());

        // Payload sizes straddle the leb128 length boundaries 127/128 and 16383/16384.
        constexpr std::array<size_t, 8> edges{0, 1, 126, 127, 128, 16382, 16383, 16384};
        size_t const payload_size = round % 3 == 0 ? edges[rng() % edges.size()] : rng() % 400;
        std::vector<uint8_t> payload(payload_size);
        for (uint8_t& byte : payload) {
            byte = static_cast<uint8_t>(rng());
        }

        // Preamble proves write_obu appends rather than overwrites.
        std::vector<uint8_t> stream{0xAB, 0xCD};
        nyav2::write_obu(stream, header, payload);
        CHECK(stream[0] == 0xAB && stream[1] == 0xCD);

        // Our framing must be what AVM's decoder parses: size, header, payload.
        std::span<uint8_t const> const obu = std::span{stream}.subspan(2);
        ObuHeader parsed{};
        size_t parsed_payload_size = 0;
        size_t bytes_read = 0;
        avm_codec_err_t const status = avm_read_obu_header_and_size(
            obu.data(),
            obu.size(),
            &parsed,
            &parsed_payload_size,
            &bytes_read
        );
        CHECK(status == AVM_CODEC_OK);
        if (status != AVM_CODEC_OK) {
            continue;
        }
        CHECK(parsed.type == static_cast<OBU_TYPE>(header.type));
        CHECK(parsed.obu_tlayer_id == header.tlayer_id);
        CHECK(parsed.obu_mlayer_id == header.mlayer_id);
        CHECK(parsed.obu_xlayer_id == header.xlayer_id);
        CHECK(parsed.obu_header_extension_flag == (header.has_extension() ? 1 : 0));
        CHECK(parsed.size == header.size());
        CHECK(parsed_payload_size == payload.size());
        CHECK(bytes_read + parsed_payload_size == obu.size());
        CHECK(
            std::equal(
                payload.begin(),
                payload.end(),
                obu.begin() + static_cast<std::ptrdiff_t>(bytes_read)
            )
        );

        // The size field and header bytes also match the pieces AVM writes.
        std::vector<uint8_t> const expected_header = reference_header(header);
        size_t length = 0;
        uint64_t value = 0;
        CHECK(avm_uleb_decode(obu.data(), obu.size(), &value, &length) == 0);
        CHECK(value == expected_header.size() + payload.size());
        CHECK(
            std::equal(
                expected_header.begin(),
                expected_header.end(),
                obu.begin() + static_cast<std::ptrdiff_t>(length)
            )
        );
        ++framed;
    }
    CHECK(framed == 5000);
}

} // namespace

int main() {
    check_headers();
    check_leb128();
    check_framing();
    return check_result();
}
