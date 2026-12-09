#pragma once

#include "Codec/prediction_structure.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Quant/quantizer.hpp"

#include <cstdint>

namespace nyav2 {

enum class RateControlMode : uint8_t {
    // Constant quality: the quantizer depends only on the picture's place in the structure.
    Crf,
};

// The user's quality setting uses AVM's `--qp` scale: 0 to 255 at every bit depth. The
// quantizer index of the bitstream is 24 higher for each bit of depth above 8.
inline constexpr int max_qp = 255;

struct RateControlConfig {
    RateControlMode mode = RateControlMode::Crf;
    int qp = 160;
};

// Everything the quantizer choice of one picture may depend on. The pipeline fills it before
// the picture starts, so the choice does not depend on when other pictures finish.
struct RateControlInput {
    FrameType type = FrameType::Key;
    uint8_t temporal_layer = 0;
    BitDepth bit_depth = BitDepth::Ten;
};

struct QpDecision {
    // Base quantizer index of the picture, in [min_qindex, max_qindex(depth)].
    int qindex = 0;
};

// A pure function: the same input gives the same quantizer on any thread at any time.
[[nodiscard]] QpDecision assign_qp(
    RateControlConfig const& config,
    RateControlInput const& input
) NY_PRE(config.qp >= 0 && config.qp <= max_qp);

} // namespace nyav2
