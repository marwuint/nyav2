#include "Bitstream/bit_writer.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <span>

extern "C" {
#include "avm_dsp/bitwriter_buffer.h"
#include "avm_ports/bitops.h"

// av2/encoder/bitstream.h, which needs the whole encoder context.
void av2_add_trailing_bits(struct avm_write_bit_buffer* wb);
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
            switch (rng() % 6) {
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
            case 2: {
                int32_t const value = static_cast<int32_t>(rng()) >> (rng() % 31 + 1);
                ours.put_svlc(value);
                avm_wb_write_svlc(&ref.wb, value);
                break;
            }
            case 3: {
                // ns(n); AVM takes 16-bit n.
                auto const n = static_cast<uint32_t>(1 + (rng() % 65535));
                auto const value = static_cast<uint32_t>(rng() % n);
                ours.put_ns(n, value);
                avm_wb_write_primitive_quniform(
                    &ref.wb,
                    static_cast<uint16_t>(n),
                    static_cast<uint16_t>(value)
                );
                break;
            }
            case 4: {
                // su(bits) is AVM's inverse signed literal of bits - 1 magnitude bits.
                int const bits = 2 + static_cast<int>(rng() % 30);
                uint32_t const half = uint32_t{1} << static_cast<unsigned>(bits - 1);
                auto const value =
                    static_cast<int32_t>(rng() % (2 * half)) - static_cast<int32_t>(half);
                ours.put_su(value, bits);
                avm_wb_write_inv_signed_literal(&ref.wb, value, bits - 1);
                break;
            }
            default:
                ours.put_trailing_bits();
                // AVM writes the one and leaves the zeros to the cleared buffer.
                av2_add_trailing_bits(&ref.wb);
                ref.wb.bit_offset = (ref.wb.bit_offset + 7) & ~uint32_t{7};
                break;
            }
        }
        CHECK(ours.bit_count() == ref.wb.bit_offset);
        CHECK(ours.byte_count() == avm_wb_bytes_written(&ref.wb));
        std::span<uint8_t const> const got = ours.bytes();
        for (size_t b = 0; b < got.size(); ++b) {
            CHECK(got[b] == ref.buffer[b]);
        }
    }
    for (uint32_t x = 0; x < 70000; ++x) {
        CHECK(nyav2::ceil_log2(x) == avm_ceil_log2(static_cast<int>(x)));
    }
    CHECK(nyav2::ceil_log2(UINT32_MAX) == 32);
    return check_result();
}
