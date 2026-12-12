#pragma once

#include "Common/prediction_mode.hpp"
#include "Inter/refinement.hpp"

namespace nyav2 {

enum class BawpChoice : uint8_t {
    Off,
    Derived,
    Darker,
    Brighter,
};

// Gate the picture using the direction and magnitude of changes in local
// means, so a moving object alone does not normally turn on the search.
[[nodiscard]] bool brightness_change(
    ConstPlaneView src,
    ConstPlaneView ref,
    BitDepth depth
) NY_PRE(src.width == ref.width && src.height == ref.height && src.width > 0 && src.height > 0);

struct Illumination {
    BawpChoice choice = BawpChoice::Derived;
    PredictionMode mode = PredictionMode::NearMv;
    int distance = 0;
    int luma_alpha = 256;
};

[[nodiscard]] BawpParams illumination_model(
    ConstPlaneView current,
    ConstPlaneView ref,
    BawpBlock const& block,
    Illumination const& settings
) NY_PRE(settings.choice != BawpChoice::Off && settings.distance >= 0);

} // namespace nyav2
