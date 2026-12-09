#pragma once

#include "Common/sample.hpp"
#include "Pipeline/output_queue.hpp"

#include <cstdint>
#include <vector>

namespace nyav2 {

// Whether the encoder hands the application a copy of every reconstructed picture. The
// conformance harness compares those copies with what a decoder outputs.
enum class ReconstructionOutput : uint8_t {
    Disabled,
    Enabled,
};

// The final reconstruction of one picture, after the last in-loop filter. It is not part of the
// packet: it exists to be compared with a decoder's output, and only when asked for.
struct ReconstructedPicture {
    int64_t display_order = 0;
    // The visible area of each plane in turn, row by row with no padding. Chroma planes follow
    // luma; a monochrome picture has luma only.
    std::vector<Sample> samples;
};

using ReconstructionQueue = OutputQueue<ReconstructedPicture>;

} // namespace nyav2
