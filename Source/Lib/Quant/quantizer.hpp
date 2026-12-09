#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

// qindex range per bit depth (AVM MINQ, MAXQ_8_BITS, MAXQ_10_BITS and MAXQ).
constexpr int min_qindex = 0;
constexpr int max_qindex_8bit = 255;
constexpr int max_qindex_10bit = 303;
constexpr int max_qindex_12bit = 351;

[[nodiscard]] constexpr int max_qindex(BitDepth depth) {
    switch (depth) {
    case BitDepth::Eight:
        return max_qindex_8bit;
    case BitDepth::Ten:
        return max_qindex_10bit;
    case BitDepth::Twelve:
        break;
    }
    return max_qindex_12bit;
}

// Quantizer step for the DC coefficient (AVM av2_dc_quant_QTX).
[[nodiscard]] int32_t dc_quant(int qindex, int delta, int base_dc_delta_q, BitDepth depth) NY_PRE(
    qindex >= min_qindex && qindex <= max_qindex(depth)
);

// Quantizer step for AC coefficients (AVM av2_ac_quant_QTX with a zero AC base delta).
[[nodiscard]] int32_t ac_quant(int qindex, int delta, BitDepth depth) NY_PRE(
    qindex >= min_qindex && qindex <= max_qindex(depth)
);

} // namespace nyav2
