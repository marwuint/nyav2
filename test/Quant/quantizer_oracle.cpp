#include "Quant/quantizer.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <random>

extern "C" {
#include "av2/common/quant_common.h"
}

namespace {

using nyav2::BitDepth;

constexpr std::array<BitDepth, 3> bit_depths = {
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

avm_bit_depth_t to_avm(BitDepth depth) {
    return static_cast<avm_bit_depth_t>(nyav2::bit_count(depth));
}

} // namespace

int main() {
    std::mt19937 rng(12345);
    for (BitDepth const depth : bit_depths) {
        int const max_q = nyav2::max_qindex(depth);
        int const max_delta = max_q + 2;
        // Every qindex, and every delta from well below to well above the clamping range.
        for (int qindex = nyav2::min_qindex; qindex <= max_q; ++qindex) {
            for (int delta = -max_delta; delta <= max_delta; ++delta) {
                CHECK(
                    nyav2::dc_quant(qindex, delta, 0, depth)
                    == av2_dc_quant_QTX(qindex, delta, 0, to_avm(depth))
                );
                CHECK(
                    nyav2::ac_quant(qindex, delta, 0, depth)
                    == av2_ac_quant_QTX(qindex, delta, 0, to_avm(depth))
                );
            }
        }
        // Random qindex with a random base delta, to cover the base term.
        std::uniform_int_distribution<int> qindex_dist(nyav2::min_qindex, max_q);
        std::uniform_int_distribution<int> delta_dist(-max_delta, max_delta);
        for (int round = 0; round < 20000; ++round) {
            int const qindex = qindex_dist(rng);
            int const delta = delta_dist(rng);
            int const base_delta = delta_dist(rng);
            CHECK(
                nyav2::dc_quant(qindex, delta, base_delta, depth)
                == av2_dc_quant_QTX(qindex, delta, base_delta, to_avm(depth))
            );
            CHECK(
                nyav2::ac_quant(qindex, delta, base_delta, depth)
                == av2_ac_quant_QTX(qindex, delta, base_delta, to_avm(depth))
            );
        }
    }
    return check_result();
}
