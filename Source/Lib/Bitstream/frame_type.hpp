#pragma once

#include <cstdint>

namespace nyav2 {

// FrameType, AV2 spec 6.17.2.
enum class FrameType : uint8_t {
    Key = 0,
    Inter = 1,
    IntraOnly = 2,
    Switch = 3,
};

} // namespace nyav2
