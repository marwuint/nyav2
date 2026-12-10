#pragma once

#include "Bitstream/frame_type.hpp"
#include "Codec/prediction_structure.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantizer.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace nyav2 {

enum class RateControlMode : uint8_t {
    // Constant quality: the quantizer depends only on the picture's place in the structure.
    Crf,
};

// The user's quality setting uses AVM's `--qp` scale: 0 to 255 at every bit depth. The
// quantizer index of the bitstream is 24 higher for each bit of depth above 8.
inline constexpr int max_qp = 255;

// Quantizer index offsets from the `--qp` base: of key pictures, and of the other pictures by
// temporal layer.
struct LayerOffsets {
    int key = 0;
    std::array<int, max_hierarchical_levels> layers{};
};

// The offsets of a prediction structure, from the measured table in `rate_control.cpp`. When
// every picture is a key (`key_interval` 1) none is offset.
[[nodiscard]] LayerOffsets layer_offsets(StructureConfig const& structure) NY_PRE(
    is_valid(structure)
);

struct RateControlConfig {
    RateControlMode mode = RateControlMode::Crf;
    int qp = 160;
    LayerOffsets offsets;
};

// Everything the quantizer choice of one picture may depend on. The pipeline fills it before
// the picture starts, so the choice does not depend on when other pictures finish.
struct RateControlInput {
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    BitDepth bit_depth = BitDepth::Ten;
    // The share of the picture that no later picture inherits, in 1/65536, from the temporal
    // dependency model (Codec/tpl.hpp); nullopt where the model has no data. It refines the
    // layer table: the picture's step is the `--qp` base's times its square root, or the
    // table's when that is finer.
    std::optional<int> retained_q16;
};

struct QpDecision {
    // Base quantizer index of the picture, in [min_qindex, max_qindex(depth)].
    int qindex = 0;
};

// A pure function: the same input gives the same quantizer on any thread at any time.
[[nodiscard]] QpDecision
assign_qp(RateControlConfig const& config, RateControlInput const& input) NY_PRE(
    config.qp >= 0 && config.qp <= max_qp
) NY_PRE(input.temporal_layer < max_hierarchical_levels);

} // namespace nyav2
