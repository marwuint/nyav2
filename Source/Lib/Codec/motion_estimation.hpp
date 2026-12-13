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

// Mode decision searches aligned squares from 8 to 64 samples against the reconstruction.
// Lookahead searches 16x16 blocks against the sources, using 8x8 matches at partial edges.

namespace nyav2 {

class SkipHistory;
struct WarpModel;

[[nodiscard]] inline MotionSearchKernels motion_kernels(KernelTable const& kernels) {
    return {
        .sad_row_16 = kernels.sad_row_16,
        .cell_bounds = kernels.cell_bounds,
        .sad = kernels.sad,
        .sse = kernels.sse,
        .sad_grid = kernels.sad_grid,
        .sad_grid_row = kernels.sad_grid_row,
        .downsample_2x2 = kernels.downsample_2x2,
        .convolve_horizontal = kernels.convolve_horizontal,
        .convolve_vertical_distortion = kernels.convolve_vertical_distortion,
    };
}

inline constexpr int motion_area_side = 64;
inline constexpr int motion_area_cells = motion_area_side / 8;
// The aligned squares of a whole area: 64 of 8x8, 16 of 16x16, 4 of 32x32 and the area.
inline constexpr int motion_area_squares = 85;
inline constexpr int max_motion_areas = (256 / motion_area_side) * (256 / motion_area_side);

// The pyramid levels a picture's motion estimation uses: as many as keep the coarsest level
// at least 16 samples on each side, at most `max_pyramid_levels`.
[[nodiscard]] int motion_pyramid_levels(int coded_width, int coded_height);

struct MotionEstimationPlan {
    // Window radii of the hierarchical search, coarsest level first, one per level used.
    std::inplace_vector<SearchRadius, max_pyramid_levels> radii;
    // Vectors the hierarchical search keeps per level.
    int keep = 1;
    // The radius of the full-sample window around each kept vector for the aligned squares.
    int window_radius = 8;
    // The references searched, nearest first.
    int references = 1;
    // Lookahead reads just 16x16 matches (8x8 where a picture edge cuts a block).
    bool lookahead = false;
    // Also track aligned horizontal and vertical halves of 32x32 and 64x64 squares.
    bool rectangles = false;
    BitDepth depth = BitDepth::Eight;
};

[[nodiscard]] MotionEstimationPlan motion_estimation_plan(
    PictureFeatures const& speed,
    int levels
) NY_PRE(levels >= 1 && levels <= max_pyramid_levels);

[[nodiscard]] MotionEstimationPlan lookahead_motion_plan(
    PictureFeatures const& speed,
    int levels
) NY_PRE(levels >= 1 && levels <= max_pyramid_levels);

// A reference's luma and its pyramid.
struct MotionReference {
    int ref = 0; // its position, LAST_FRAME 0
    SearchPlane plane;
    std::inplace_vector<SearchPlane, max_pyramid_levels> pyramid;
    // An additional centre in full-resolution samples, searched after zero.
    FullpelMv seed{};
    // When present, try the seed alone on previously stable areas first.
    SkipHistory const* history = nullptr;
    // Projected at each area's centre for the hierarchical search only.
    WarpModel const* global = nullptr;
};

struct MotionEstimate {
    // The vector of the smallest aligned square that holds the block, and its SAD there.
    FullpelMatch match;
    // The hierarchical search's vectors for the 64x64 area, least SAD first.
    std::span<FullpelMatch const> area;
};

// Allocated once per thread.
class SuperblockMotion {
  public:
    SuperblockMotion();

    // Every 64x64 area of the superblock whose coded part is `rect`.
    void estimate(
        PlaneRect rect,
        ConstPlaneView source,
        std::span<SearchPlane const> source_pyramid,
        std::span<MotionReference const> references,
        MotionEstimationPlan const& plan,
        MotionSearchKernels const& kernels
    ) NY_PRE(rect.width % 8 == 0 && rect.height % 8 == 0) NY_PRE(references.size() <= static_cast<size_t>(refs_per_frame));

    void clear();

    [[nodiscard]] bool has_rectangles() const {
        return has_rectangles_;
    }

    // None where the reference or square was not searched.
    [[nodiscard]] std::optional<MotionEstimate> find(
        int ref,
        int x,
        int y,
        int width,
        int height
    ) const;

    // The rectangle's own best vector and SAD, or none unless that exact block was searched.
    [[nodiscard]] std::optional<FullpelMatch> find_rectangle(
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
        bool only_16 = false;
    };

    PlaneRect rect_{};
    int area_cols_ = 0;
    // Per reference position: whether it was searched, and its areas in raster order.
    std::array<bool, refs_per_frame> searched_{};
    std::vector<Area> areas_;
    // Separate storage so the square-only search keeps its footprint.
    std::vector<std::array<FullpelMatch, 20>> rectangles_;
    bool has_rectangles_ = false;
};

} // namespace nyav2
