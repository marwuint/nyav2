#pragma once

#include "Codec/decision_map.hpp"

#include <span>

namespace nyav2 {

struct PictureControl;
class SequenceControl;

// PictureAnalysis sums the variances of 8x8 luma probes on a 16x16 grid, at 8 bits.
inline constexpr int probe_size = 8;
inline constexpr int probe_step = 16;

// Project scores onto a lattice of four qindex units. The resulting offsets sum to zero.
void balance_offsets(
    std::span<SuperblockCell> cells,
    int limit,
    std::span<uint8_t const> limits = {}
);

// Add the activity term to any lookahead offsets before decision maps take precedence.
// Pass the analysis grid so the probes can be grouped by coded superblock.
void adaptive_quantization(SequenceControl const& sequence, PictureControl& picture);

} // namespace nyav2
