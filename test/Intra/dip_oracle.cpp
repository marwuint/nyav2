#include "Common/tx_size.hpp"
#include "Intra/dip.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <random>

extern "C" {
#include "av2/common/intra_dip.h"
#include "config/av2_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::Sample;

void check_size(nyav2::TxSize tx, BitDepth depth, std::mt19937& rng) {
    int const width = tx_width(tx);
    int const height = tx_height(tx);
    constexpr int stride = 67;
    std::array<Sample, 81> above{};
    std::array<Sample, 81> left{};
    std::array<Sample, stride * 64> expected{};
    std::array<Sample, stride * 64> actual{};
    std::uniform_int_distribution<int> sample(0, max_sample(depth));
    for (int pattern = 0; pattern < 20; ++pattern) {
        auto const fill = [&](auto& edge) {
            for (size_t i = 0; i < edge.size(); ++i) {
                if (pattern < 4) {
                    edge[i] = (pattern == 1
                               || (pattern >= 2 && i % 2 == static_cast<size_t>(pattern - 2)))
                                  ? max_sample(depth)
                                  : 0;
                } else {
                    edge[i] = static_cast<Sample>(sample(rng));
                }
            }
        };
        fill(above);
        fill(left);
        left[0] = above[0];
        for (uint8_t dip = 1; dip <= nyav2::dip_choices; ++dip) {
            int const mode = (dip - 1) % INTRA_DIP_MODE_CNT + (dip > INTRA_DIP_MODE_CNT ? 16 : 0);
            std::array<Sample, 11> features{};
            av2_highbd_intra_dip_predictor(
                mode,
                expected.data(),
                stride,
                above.data() + 1,
                left.data() + 1,
                static_cast<TX_SIZE>(nyav2::to_index(tx)),
                bit_count(depth),
                features.data()
            );
            nyav2::predict_dip(
                {actual.data(), stride, width, height},
                {above, 1},
                {left, 1},
                dip,
                depth
            );
            CHECK(actual == expected);
        }
    }
}

} // namespace

int main() {
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    for (size_t i = 0; i < nyav2::tx_size_count; ++i) {
        std::mt19937 rng(94123);
        for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve}) {
            check_size(static_cast<nyav2::TxSize>(i), depth, rng);
        }
    }
    return check_result();
}
