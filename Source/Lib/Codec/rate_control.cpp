#include "Codec/rate_control.hpp"

#include <algorithm>

namespace nyav2 {

namespace {

// Quantizer index steps per temporal layer. A placeholder until the lambda and qindex tables
// are rederived for AV2 (Docs/carryover-plan.md).
constexpr int key_frame_offset = -16;
constexpr int layer_offset = 8;
constexpr int qindex_per_depth_bit = 24;

} // namespace

QpDecision assign_qp(RateControlConfig const& config, RateControlInput const& input) {
    int const depth_offset = (bit_count(input.bit_depth) - 8) * qindex_per_depth_bit;
    int const picture_offset =
        input.type == FrameType::Key ? key_frame_offset : layer_offset * input.temporal_layer;
    int const qindex = config.qp + depth_offset + picture_offset;
    return {.qindex = std::clamp(qindex, min_qindex + 1, max_qindex(input.bit_depth))};
}

} // namespace nyav2
