#include "Entropy/range_encoder.hpp"
#include "check.hpp"
#include "random_cdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

extern "C" {
#include "avm_dsp/entenc.h"
#include "avm_dsp/prob.h"
}

namespace {

using nyav2::CdfProb;

// AVM encoder with a deliberately tiny initial buffer so that its growth paths run too.
class Reference {
  public:
    Reference() {
        avm_od_ec_enc_init(&enc_, 1);
    }

    Reference(Reference const&) = delete;
    Reference& operator=(Reference const&) = delete;

    ~Reference() {
        avm_od_ec_enc_clear(&enc_);
    }

    od_ec_enc& get() {
        return enc_;
    }

  private:
    od_ec_enc enc_{};
};

// Draws a symbol either uniformly or from the CDF's current distribution.
int pick_symbol(std::mt19937& rng, std::vector<CdfProb> const& cdf, int const nsymbs) {
    if ((rng() & 1U) == 0) {
        return static_cast<int>(rng() % static_cast<unsigned>(nsymbs));
    }
    int const u = static_cast<int>(rng() % 32768);
    for (int s = 0; s < nsymbs - 1; ++s) {
        if (32768 - cdf[static_cast<size_t>(s)] > u) {
            return s;
        }
    }
    return nsymbs - 1;
}

void check_tell(nyav2::RangeEncoder const& ours, od_ec_enc const& ref) {
    CHECK(ours.tell() == avm_od_ec_enc_tell(&ref));
    CHECK(ours.tell_frac() == avm_od_ec_enc_tell_frac(&ref));
}

void check_final_bytes(nyav2::RangeEncoder const& ours, od_ec_enc& ref) {
    std::vector<uint8_t> const got = ours.finish();
    uint32_t nbytes = 0;
    unsigned char const* const bytes = avm_od_ec_enc_done(&ref, &nbytes);
    CHECK(bytes != nullptr);
    if (bytes == nullptr) {
        return;
    }
    CHECK(got.size() == nbytes);
    CHECK(std::equal(got.begin(), got.end(), bytes, bytes + nbytes));
}

// One random stream over a pool of adaptive CDFs of one alphabet size, mixed with bool and
// bypass symbols, compared op by op.
void run_stream(std::mt19937& rng, int const nsymbs, int const ops) {
    nyav2::RangeEncoder ours;
    Reference ref;
    constexpr size_t pool_size = 4;
    std::array<std::vector<CdfProb>, pool_size> ours_cdf;
    std::array<std::vector<CdfProb>, pool_size> ref_cdf;
    for (size_t i = 0; i < pool_size; ++i) {
        ours_cdf[i] = random_cdf(rng, nsymbs);
        ref_cdf[i] = ours_cdf[i];
    }
    check_tell(ours, ref.get());
    for (int op = 0; op < ops; ++op) {
        size_t const k = rng() % pool_size;
        switch (rng() % 8) {
        case 0:
        case 1:
        case 2: {
            // Symbol with adaptation.
            int const symbol = pick_symbol(rng, ours_cdf[k], nsymbs);
            ours.encode_symbol(symbol, ours_cdf[k], nsymbs);
            avm_od_ec_encode_cdf_q15(&ref.get(), symbol, ref_cdf[k].data(), nsymbs);
            update_cdf(ref_cdf[k].data(), static_cast<int8_t>(symbol), nsymbs);
            CHECK(ours_cdf[k] == ref_cdf[k]);
            break;
        }
        case 3: {
            // Symbol without adaptation.
            int const symbol = pick_symbol(rng, ours_cdf[k], nsymbs);
            ours.encode_cdf(symbol, ours_cdf[k], nsymbs);
            avm_od_ec_encode_cdf_q15(&ref.get(), symbol, ref_cdf[k].data(), nsymbs);
            break;
        }
        case 4:
        case 5: {
            // Bool at a random probability, biased towards the extremes.
            unsigned prob = 1 + static_cast<unsigned>(rng() % 32767);
            switch (rng() % 4) {
            case 0:
                prob = 1;
                break;
            case 1:
                prob = 32767;
                break;
            default:
                break;
            }
            bool const value = (rng() & 1U) != 0;
            ours.encode_bool(value, prob);
            avm_od_ec_encode_bool_q15(&ref.get(), value ? 1 : 0, prob);
            break;
        }
        case 6: {
            int const bits = 1 + static_cast<int>(rng() % 16);
            uint32_t const value = static_cast<uint32_t>(rng()) & ((uint32_t{1} << bits) - 1);
            ours.encode_bypass(value, bits);
            od_ec_encode_literal_bypass(&ref.get(), static_cast<int>(value), bits);
            break;
        }
        default: {
            bool const value = (rng() & 1U) != 0;
            ours.encode_bypass_bool(value);
            od_ec_encode_bool_bypass(&ref.get(), value ? 1 : 0);
            break;
        }
        }
        check_tell(ours, ref.get());
    }
    check_final_bytes(ours, ref.get());
}

} // namespace

int main() {
    std::mt19937 rng(20260101);
    // Every alphabet size AVM supports, from empty streams to long ones that exercise carry
    // propagation and buffer growth.
    for (int nsymbs = 2; nsymbs <= 16; ++nsymbs) {
        for (int stream = 0; stream < 400; ++stream) {
            int const ops = stream < 8 ? stream : static_cast<int>(rng() % 300);
            run_stream(rng, nsymbs, ops);
        }
        for (int stream = 0; stream < 5; ++stream) {
            run_stream(rng, nsymbs, 20000);
        }
    }
    return check_result();
}
