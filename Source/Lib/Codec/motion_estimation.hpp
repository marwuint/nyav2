#pragma once

#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/mv.hpp"
#include "Common/order_hint.hpp"
#include "Common/picture.hpp"
#include "Globals/contracts.hpp"
#include "Inter/motion_search.hpp"
#include "Kernel/kernel_table.hpp"

#include <array>
#include <cstdint>
#include <inplace_vector>
#include <optional>
#include <span>
#include <vector>

// Motion estimation ahead of mode decision (encoder only). Before the partition search of a
// superblock of an inter picture, a hierarchical search over the luma pyramids of the source
// and of each reference's reconstruction finds the best vectors of every 64x64 area of the
// superblock, and a window search around them finds the vector of every aligned square of 8
// to 64 samples in one pass (Inter/motion_search.hpp). Mode decision reads the result as a
// prior: the policy sees each reference's vector and SAD for a block (`InterReference`) and
// answers where NEWMV searches (`CandidatePolicy::motion_centres`).
//
// It searches the reconstructions, not the sources, of the references: prediction reads the
// reconstruction, so at a high quantizer the vectors are measured on what the block will be
// predicted from, and the references' sources need not outlive their pictures. A picture
// starts mode decision only once its references are reconstructed anyway, so this adds no wait.
// The source's pyramid is built once per picture by the MotionEstimation stage, a reference's
// once when its reconstruction is published.

namespace nyav2 {

[[nodiscard]] inline MotionSearchKernels motion_kernels(KernelTable const& kernels) {
    return {
        .sad = kernels.sad,
        .sse = kernels.sse,
        .sad_grid = kernels.sad_grid,
        .sad_grid_row = kernels.sad_grid_row,
        .downsample_2x2 = kernels.downsample_2x2,
        .convolve_horizontal = kernels.convolve_horizontal,
        .convolve_vertical = kernels.convolve_vertical,
    };
}

inline constexpr int motion_area_side = 64;
inline constexpr int motion_area_cells = motion_area_side / 8;
// The aligned squares of a whole area: 64 of 8x8, 16 of 16x16, 4 of 32x32 and the area.
inline constexpr int motion_area_squares = 85;
// The areas of the largest superblock.
inline constexpr int max_motion_areas = (256 / motion_area_side) * (256 / motion_area_side);

// The pyramid levels a picture's motion estimation uses: as many as keep the coarsest level
// at least 16 samples on each side, at most `max_pyramid_levels`.
[[nodiscard]] int motion_pyramid_levels(int coded_width, int coded_height);

// What motion estimation searches, from the picture's speed features.
struct MotionEstimationPlan {
    // Window radii of the hierarchical search, coarsest level first, one per level used.
    std::inplace_vector<SearchRadius, max_pyramid_levels> radii;
    // Vectors the hierarchical search keeps per level.
    int keep = 1;
    // The radius of the full-sample window around each kept vector for the aligned squares.
    int window_radius = 8;
    // The references searched, nearest first.
    int references = 1;
};

[[nodiscard]] MotionEstimationPlan motion_estimation_plan(
    PictureFeatures const& speed,
    int levels
) NY_PRE(levels >= 1 && levels <= max_pyramid_levels);

// One reference as motion estimation reads it: its reconstruction's luma and pyramid.
struct MotionReference {
    int ref = 0; // its position, LAST_FRAME 0
    SearchPlane plane;
    std::inplace_vector<SearchPlane, max_pyramid_levels> pyramid;
};

// What motion estimation found for one block in one reference.
struct MotionEstimate {
    // The vector of the smallest aligned square that holds the block, and its SAD there.
    FullpelMatch match;
    // The hierarchical search's vectors for the 64x64 area, least SAD first.
    std::span<FullpelMatch const> area;
};

// The estimate of one superblock in each searched reference. Allocated once per thread.
class SuperblockMotion {
  public:
    SuperblockMotion();

    // Searches every 64x64 area of the superblock whose coded part is `rect` (luma samples,
    // sides multiples of 8) in each of `references`. `source` is the picture's coded luma and
    // `source_pyramid` its pyramid.
    void estimate(
        PlaneRect rect,
        ConstPlaneView source,
        std::span<SearchPlane const> source_pyramid,
        std::span<MotionReference const> references,
        MotionEstimationPlan const& plan,
        MotionSearchKernels const& kernels
    ) NY_PRE(rect.width % 8 == 0 && rect.height % 8 == 0) NY_PRE(references.size() <= static_cast<size_t>(refs_per_frame));

    // Forgets every estimate: the superblock of an intra picture.
    void clear();

    // The estimate in `ref` for the `width` x `height` block at luma (x, y), which lies in the
    // superblock; none where `ref` was not searched.
    [[nodiscard]] std::optional<MotionEstimate> find(
        int ref,
        int x,
        int y,
        int width,
        int height
    ) const;

  private:
    struct Area {
        std::array<FullpelMatch, motion_area_squares> squares{};
        HierarchicalMatches coarse;
        // The cells of the area inside the coded picture.
        uint8_t cols = 0;
        uint8_t rows = 0;
    };

    PlaneRect rect_{};
    int area_cols_ = 0;
    // Per reference position: whether it was searched, and its areas in raster order.
    std::array<bool, refs_per_frame> searched_{};
    std::vector<Area> areas_;
};

} // namespace nyav2
