#pragma once

#include "Common/sample.hpp"
#include "Pipeline/output_queue.hpp"

#include <cstdint>
#include <vector>

namespace nyav2 {

// Whether the encoder hands the application a copy of every reconstructed picture.
enum class ReconstructionOutput : uint8_t {
    Disabled,
    Enabled,
};

// The final reconstruction after the last in-loop filter. Separate from the packet, and only
// when asked for.
struct ReconstructedPicture {
    int64_t display_order = 0;
    // Visible area of each plane, row by row, no padding: chroma after luma, luma only when
    // monochrome.
    std::vector<Sample> samples;
};

using ReconstructionQueue = OutputQueue<ReconstructedPicture>;

} // namespace nyav2
