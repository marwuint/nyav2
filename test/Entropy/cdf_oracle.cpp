#include "Entropy/cdf.hpp"
#include "check.hpp"
#include "random_cdf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

extern "C" {
#include "avm_dsp/entcode.h"
#include "avm_dsp/prob.h"
}

namespace {

using nyav2::CdfProb;

void check_update_cdf(std::mt19937& rng) {
    for (int nsymbs = 2; nsymbs <= 16; ++nsymbs) {
        for (int round = 0; round < 200; ++round) {
            std::vector<CdfProb> ours = random_cdf(rng, nsymbs);
            std::vector<CdfProb> ref = ours;
            // Long enough to run the counter to saturation and the cdf to its limits.
            for (int step = 0; step < 300; ++step) {
                int const val = static_cast<int>(rng() % static_cast<unsigned>(nsymbs));
                nyav2::update_cdf(ours, val, nsymbs);
                update_cdf(ref.data(), static_cast<int8_t>(val), nsymbs);
                CHECK(ours == ref);
            }
        }
    }
}

// An extreme symbol repeated until the CDF stops moving.
void check_update_cdf_extremes() {
    for (int nsymbs = 2; nsymbs <= 16; ++nsymbs) {
        for (int val : {0, nsymbs - 1}) {
            std::vector<CdfProb> ours(nyav2::cdf_size(nsymbs), 0);
            for (int i = 0; i < nsymbs - 1; ++i) {
                ours[static_cast<size_t>(i)] = nyav2::icdf((i + 1) * 32768 / nsymbs);
            }
            ours[static_cast<size_t>(nsymbs) + 1] = 0;
            ours[static_cast<size_t>(nsymbs) + 2] = 3;
            ours[static_cast<size_t>(nsymbs) + 3] = 6;
            std::vector<CdfProb> ref = ours;
            for (int step = 0; step < 5000; ++step) {
                nyav2::update_cdf(ours, val, nsymbs);
                update_cdf(ref.data(), static_cast<int8_t>(val), nsymbs);
                CHECK(ours == ref);
            }
        }
    }
}

void check_prob_tables(std::mt19937& rng) {
    for (int nsym = 2; nsym <= 16; ++nsym) {
        for (int n = 0; n < nsym; ++n) {
            CHECK(
                nyav2::prob_inc_tbl[static_cast<size_t>(nsym - 2)][static_cast<size_t>(n)]
                == av2_prob_inc_tbl[nsym - 2][n]
            );
            for (int i = 0; i < 2000; ++i) {
                auto const p = static_cast<uint16_t>(rng() % 32769);
                unsigned const r = 32768 + (static_cast<unsigned>(rng()) % 32768);
                CHECK(nyav2::prob_scale(p, r, n, nsym) == od_ec_prob_scale(p, r, n, nsym));
            }
            // The range and probability extremes.
            for (uint16_t const p : {uint16_t{0}, uint16_t{1}, uint16_t{32768}}) {
                for (unsigned const r : {32768U, 65535U}) {
                    CHECK(nyav2::prob_scale(p, r, n, nsym) == od_ec_prob_scale(p, r, n, nsym));
                }
            }
        }
    }
}

// make_cdf and para_rates against the AVM_CDFn and AVM_PARAn macros.
#define CHECK_MAKE_CDF(N, ...)                                                                     \
    do {                                                                                           \
        std::array<int, (N) - 1> const cum = {__VA_ARGS__};                                        \
        int const ref[CDF_SIZE(N)] = {                                                             \
            AVM_CDF##N(__VA_ARGS__),                                                               \
            AVM_PARA##N(ra, rb, rc),                                                               \
        };                                                                                         \
        auto const ours = nyav2::make_cdf<(N)>(cum, nyav2::para_rates((N), ra, rb, rc));           \
        for (size_t i = 0; i < ours.size(); ++i) {                                                 \
            CHECK(ours[i] == ref[i]);                                                              \
        }                                                                                          \
    } while (false)

void check_make_cdf(std::mt19937& rng) {
    for (int round = 0; round < 2000; ++round) {
        std::array<int, 7> c{};
        for (int& v : c) {
            v = static_cast<int>(rng() % 32767) + 1;
        }
        std::ranges::sort(c);
        int const ra = static_cast<int>(rng() % 4) - 2;
        int const rb = static_cast<int>(rng() % 4) - 2;
        int const rc = static_cast<int>(rng() % 4) - 2;
        CHECK_MAKE_CDF(2, c[0]);
        CHECK_MAKE_CDF(3, c[0], c[1]);
        CHECK_MAKE_CDF(4, c[0], c[1], c[2]);
        CHECK_MAKE_CDF(5, c[0], c[1], c[2], c[3]);
        CHECK_MAKE_CDF(6, c[0], c[1], c[2], c[3], c[4]);
        CHECK_MAKE_CDF(7, c[0], c[1], c[2], c[3], c[4], c[5]);
        CHECK_MAKE_CDF(8, c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    }
}

} // namespace

int main() {
    std::mt19937 rng(777);
    check_update_cdf(rng);
    check_update_cdf_extremes();
    check_prob_tables(rng);
    check_make_cdf(rng);
    return check_result();
}
