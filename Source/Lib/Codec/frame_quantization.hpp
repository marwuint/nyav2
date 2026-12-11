#pragma once

#include "Bitstream/frame_header.hpp"
#include "Common/tx_size.hpp"
#include "Quant/quantize.hpp"

namespace nyav2 {

class SequenceControl;

// One matrix set for all segments and superblocks of a frame.
[[nodiscard]] QmLevels frame_qm_levels(SequenceControl const& sequence, int base_qindex);

// AV2 spec 7.14.4. One forward and inverse weight per coded coefficient.
[[nodiscard]] QuantMatrices block_matrices(
    QmLevels levels,
    int plane,
    TxSize size,
    TxType type
) NY_PRE(plane >= 0 && plane < 3) NY_PRE(is_valid(size));

} // namespace nyav2
