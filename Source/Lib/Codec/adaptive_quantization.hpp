#pragma once

#include "Codec/decision_map.hpp"

#include <span>

namespace nyav2 {

struct PictureControl;
class SequenceControl;

// 8-bit variances of 8x8 luma probes on a 16x16 grid.
inline constexpr int probe_size = 8;
inline constexpr int probe_step = 16;

// Project scores onto a lattice of four qindex units. The resulting offsets sum to zero.
void balance_offsets(
    std::span<SuperblockCell> cells,
    int limit,
    std::span<uint8_t const> limits = {}
);

void measure_temporal_activity(
    SequenceControl const& sequence,
    PictureControl& picture,
    PictureControl const& previous
);

// Add the activity term to lookahead offsets before a decision map takes precedence.
void adaptive_quantization(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
