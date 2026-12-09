#pragma once

#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

// Quantizer step for the DC coefficient (AVM av2_dc_quant_QTX).
[[nodiscard]] int32_t dc_quant(int qindex, int delta, int base_dc_delta_q, BitDepth depth) NY_PRE(
    qindex >= min_qindex && qindex <= max_qindex(depth)
);

// Quantizer step for AC coefficients (AVM av2_ac_quant_QTX ).
[[nodiscard]] int32_t ac_quant(int qindex, int delta, int base_ac_delta_q, BitDepth depth) NY_PRE(
    qindex >= min_qindex && qindex <= max_qindex(depth)
);

} // namespace nyav2
