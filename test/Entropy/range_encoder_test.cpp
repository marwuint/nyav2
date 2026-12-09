#include "Entropy/range_encoder.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace {

using nyav2::CdfProb;

constexpr auto make_cdf4() {
    return nyav2::make_cdf<4>({8000, 16000, 24000}, nyav2::para_rates(4, 0, 0, 0));
}

void encode_some(
    nyav2::RangeEncoder& enc,
    nyav2::Cdf<4>& cdf,
    int const first,
    int const count
) {
    for (int i = first; i < first + count; ++i) {
        enc.encode_symbol(i % 4, cdf, 4);
        enc.encode_bool(i % 3 == 0, 12000);
        enc.encode_bypass(static_cast<uint32_t>(i) & 0x1FFU, 9);
    }
}

} // namespace

int main() {
    // A fresh encoder reports one bit used and `finish` terminates it with a single byte.
    {
        nyav2::RangeEncoder const enc;
        CHECK(enc.tell() == 1);
        CHECK(enc.finish().size() == 1);
    }
    // `finish` leaves the encoder alone: it is repeatable and coding can go on afterwards.
    {
        nyav2::RangeEncoder enc;
        auto cdf = make_cdf4();
        encode_some(enc, cdf, 0, 20);
        std::vector<uint8_t> const first = enc.finish();
        CHECK(first == enc.finish());
        encode_some(enc, cdf, 20, 20);

        nyav2::RangeEncoder straight;
        auto straight_cdf = make_cdf4();
        encode_some(straight, straight_cdf, 0, 40);
        CHECK(enc.finish() == straight.finish());
        CHECK(enc.tell_frac() == straight.tell_frac());
    }
    // A copy is a checkpoint: assigning it back rolls the encoder back.
    {
        nyav2::RangeEncoder enc;
        auto cdf = make_cdf4();
        encode_some(enc, cdf, 0, 10);
        nyav2::RangeEncoder const checkpoint = enc;
        auto scratch = cdf;
        encode_some(enc, scratch, 10, 30);
        CHECK(enc.finish() != checkpoint.finish());
        enc = checkpoint;
        CHECK(enc.finish() == checkpoint.finish());
        CHECK(enc.tell() == checkpoint.tell());
    }
    // Encoding without adaptation leaves the CDF unchanged, encoding with adaptation moves it.
    {
        nyav2::RangeEncoder enc;
        auto cdf = make_cdf4();
        auto const before = cdf;
        enc.encode_cdf(2, cdf, 4);
        CHECK(cdf == before);
        enc.encode_symbol(2, cdf, 4);
        CHECK(cdf != before);
    }
    // More bits of probability-one-half cost more bits: tell grows by whole bypass bits.
    {
        nyav2::RangeEncoder enc;
        int const start = enc.tell();
        for (int i = 0; i < 64; ++i) {
            enc.encode_bypass_bool(true);
        }
        CHECK(enc.tell() == start + 64);
    }
    return check_result();
}
