#include "Bitstream/bit_writer.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <span>

extern "C" {
#include "avm_dsp/bitwriter_buffer.h"
}

namespace {

constexpr size_t buffer_size = 4096;

struct Reference {
    std::array<uint8_t, buffer_size> buffer{};
    avm_write_bit_buffer wb{.bit_buffer = buffer.data(), .bit_offset = 0};
};

} // namespace

int main() {
    std::mt19937 rng(12345);
    for (int round = 0; round < 2000; ++round) {
        nyav2::BitWriter ours;
        Reference ref;
        for (int i = 0; i < 40; ++i) {
            switch (rng() % 3) {
            case 0: {
                int const bits = static_cast<int>(rng() % 32);
                uint32_t const value =
                    bits == 0 ? 0 : static_cast<uint32_t>(rng()) & ((1U << bits) - 1);
                ours.put_literal(value, bits);
                avm_wb_write_literal(&ref.wb, static_cast<int>(value), bits);
                break;
            }
            case 1: {
                uint32_t const value = static_cast<uint32_t>(rng()) >> (rng() % 31 + 1);
                ours.put_uvlc(value);
                avm_wb_write_uvlc(&ref.wb, value);
                break;
            }
            default: {
                int32_t const value = static_cast<int32_t>(rng()) >> (rng() % 31 + 1);
                ours.put_svlc(value);
                avm_wb_write_svlc(&ref.wb, value);
                break;
            }
            }
        }
        CHECK(ours.bit_count() == ref.wb.bit_offset);
        CHECK(ours.byte_count() == avm_wb_bytes_written(&ref.wb));
        std::span<uint8_t const> const got = ours.bytes();
        for (size_t b = 0; b < got.size(); ++b) {
            CHECK(got[b] == ref.buffer[b]);
        }
    }
    return check_result();
}
