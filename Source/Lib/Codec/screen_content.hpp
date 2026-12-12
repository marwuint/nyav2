#pragma once

#include "Common/sample.hpp"

namespace nyav2 {

enum class ScreenContent : uint8_t {
    Off,
    Auto,
    Force,
};

// Analyse unfiltered luma, at most 64 by 64 complete 16x16 blocks.
[[nodiscard]] bool detect_screen_content(ConstPlaneView luma, BitDepth depth) NY_PRE(
    depth == BitDepth::Eight || depth == BitDepth::Ten
);

} // namespace nyav2
