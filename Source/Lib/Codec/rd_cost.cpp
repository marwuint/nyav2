#include "Codec/rd_cost.hpp"

#include "Quant/quantize.hpp"

#include <bit>

// Shifts here scale non-negative costs, rates and sample counts, where the signed operation is
// well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// avm-enc RDMULT_FROM_Q2_NUM_AI and RDMULT_FROM_Q2_DEN: the all-intra factor.
constexpr int64_t rdmult_from_q2_num = 80;
constexpr int64_t rdmult_from_q2_den = 32;

// floor(sqrt(value)).
[[nodiscard]] int64_t isqrt(int64_t value) {
    auto const v = static_cast<uint64_t>(value);
    uint64_t root = uint64_t{1} << ((std::bit_width(v) + 1) / 2);
    // Newton's iteration from above converges to the floor.
    while (true) {
        uint64_t const next = (root + (v / root)) / 2;
        if (next >= root) {
            break;
        }
        root = next;
    }
    return static_cast<int64_t>(root);
}

} // namespace

int64_t rd_multiplier(int qindex, BitDepth depth) {
    QuantizerTables const tables = build_quantizer(qindex, depth, {});
    int64_t const q = tables.planes[0].dequant[0];
    int64_t const scaled = (q * q * rdmult_from_q2_num) / rdmult_from_q2_den;
    // ROUND_POWER_OF_TWO_64(..., 2 * QUANT_TABLE_BITS)
    int64_t const rdmult = (scaled + (int64_t{1} << 5)) >> 6;
    return rdmult > 0 ? rdmult : 1;
}

LambdaTable lambda_table(StructureConfig const& /*structure*/) {
    return {};
}

int64_t satd_multiplier_q8(int64_t rdmult) {
    // lambda in SSE units per bit is rdmult / 2048 (see rd_cost); sqrt of that, times 256,
    // is sqrt(rdmult * 32).
    int64_t const root = isqrt(rdmult * 32);
    return root > 0 ? root : 1;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
