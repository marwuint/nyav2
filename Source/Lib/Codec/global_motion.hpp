#pragma once

#include "Bitstream/frame_header.hpp"
#include "Common/sample.hpp"

#include <span>

namespace nyav2 {

struct PictureControl;
void choose_global_motion(PictureControl& picture);

struct MotionMatch {
    double x = 0;
    double y = 0;
    double dx = 0;
    double dy = 0;
};

// Deterministic RANSAC and a least-squares refit of the inliers. Displacements
// go from the current picture into its decoded reference, in luma pixels.
[[nodiscard]] GlobalMotionModel fit_global_motion(
    std::span<MotionMatch const> matches,
    GlobalMotionType type
) NY_PRE(type != GlobalMotionType::Identity);

// Rate of the type and parameters when our_ref is NumTotalRefs.
[[nodiscard]] int global_motion_bits(GlobalMotionModel const& model);

[[nodiscard]] GlobalMotionModel estimate_global_motion(
    ConstPlaneView src,
    ConstPlaneView ref,
    int64_t rdmult,
    int overhead
) NY_PRE(src.width == ref.width && src.height == ref.height && rdmult >= 0 && overhead >= 0);

} // namespace nyav2
