#include "Codec/rd_cost.hpp"
#include "check.hpp"

#include <cstdint>

namespace {

using nyav2::FrameType;
using nyav2::LambdaFactors;
using nyav2::LambdaTable;

// A factor is in 1/128: 128 changes nothing, and the result is rounded and never zero.
void a_factor_scales_a_lambda() {
    for (int64_t const rdmult : {int64_t{1}, int64_t{577}, int64_t{123'456'789}}) {
        CHECK(nyav2::apply_lambda_factor(rdmult, 128) == rdmult);
        CHECK(nyav2::rdoq_multiplier(rdmult, 128) == 4 * rdmult);
    }
    CHECK(nyav2::apply_lambda_factor(1000, 144) == 1125);
    CHECK(nyav2::apply_lambda_factor(1000, 80) == 625);
    CHECK(nyav2::apply_lambda_factor(3, 16) == 1);
    CHECK(nyav2::apply_lambda_factor(0, 16) == 1);
    CHECK(nyav2::rdoq_multiplier(1000, 80) == 2500);
    // RDOQ takes multipliers below 2^32.
    constexpr int64_t limit = (int64_t{1} << 32) - 1;
    CHECK(nyav2::rdoq_multiplier(limit, 128) == limit);
    CHECK(nyav2::rdoq_multiplier(limit / 4, 1024) == limit);
    CHECK(nyav2::rdoq_multiplier((limit / 4) - 1, 16) == (((limit / 4) - 1) * 4 * 16 + 64) / 128);
}

// A key takes the first entry of each row and an inter picture the entry of its layer.
void a_picture_takes_the_factors_of_its_class() {
    LambdaTable table;
    for (size_t i = 0; i < nyav2::picture_class_count; ++i) {
        auto const value = static_cast<int16_t>(100 + i);
        table.mode[i] = value;
        table.motion[i] = static_cast<int16_t>(value + 100);
        table.trellis_luma[i] = static_cast<int16_t>(value + 200);
        table.trellis_chroma[i] = static_cast<int16_t>(value + 300);
    }
    CHECK(
        nyav2::lambda_factors(table, FrameType::Key, 0)
        == (LambdaFactors{.mode = 100, .motion = 200, .trellis_luma = 300, .trellis_chroma = 400})
    );
    // A key's layer is 0; its factors are not layer 0's.
    CHECK(
        nyav2::lambda_factors(table, FrameType::Inter, 0)
        == (LambdaFactors{.mode = 101, .motion = 201, .trellis_luma = 301, .trellis_chroma = 401})
    );
    CHECK(
        nyav2::lambda_factors(table, FrameType::Inter, 5)
        == (LambdaFactors{.mode = 106, .motion = 206, .trellis_luma = 306, .trellis_chroma = 406})
    );
}

} // namespace

int main() {
    a_factor_scales_a_lambda();
    a_picture_takes_the_factors_of_its_class();
    return check_result();
}
