#include "Codec/cctx.hpp"
#include "Common/bit_math.hpp"
#include "Common/tx_size.hpp"
#include "check.hpp"

#include <algorithm>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/idct.h"
#include "config/av2_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::CctxDirection;
using nyav2::Coeff;

void check_rotation(std::mt19937& rng, BitDepth depth, TX_SIZE size) {
    auto const tx = static_cast<nyav2::TxSize>(size);
    auto const count =
        static_cast<size_t>(nyav2::coded_tx_width(tx) * nyav2::coded_tx_height(tx));
    int const bits = nyav2::bit_count(depth);
    int const limit = nyav2::pow2(bits + 7);
    std::uniform_int_distribution<int> sample(-limit, limit - 1);
    std::vector<Coeff> u(count);
    std::vector<Coeff> v(count);
    std::ranges::generate(u, [&] {
        return sample(rng);
    });
    std::ranges::generate(v, [&] {
        return sample(rng);
    });
    u[0] = v[0] = -limit;
    u[1] = v[1] = limit - 1;
    u[2] = -limit;
    v[2] = limit - 1;
    u[3] = 128;
    v[3] = 0;
    for (size_t t = 0; t < nyav2::cctx_type_count; ++t) {
        for (auto const direction : {CctxDirection::Forward, CctxDirection::Inverse}) {
            auto a = u;
            auto b = v;
            auto x = u;
            auto y = v;
            nyav2::rotate_chroma(a, b, static_cast<nyav2::CctxType>(t), depth, direction);
            auto const avm = direction == CctxDirection::Forward ? av2_fwd_cross_chroma_tx_block_c
                                                                 : av2_inv_cross_chroma_tx_block;
            avm(x.data(), y.data(), size, static_cast<CctxType>(t), bits);
            CHECK(a == x);
            CHECK(b == y);
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(377);
    for (auto const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (int size = 0; size < TX_SIZES_ALL; ++size) {
            check_rotation(rng, depth, static_cast<TX_SIZE>(size));
        }
    }
    return check_result();
}
