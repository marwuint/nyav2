#include "Codec/motion_estimation.hpp"

#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace nyav2 {

namespace {

// The squares an area keeps, by kind: 8x8, 16x16, 32x32 and the area, as cells on a side and
// where the kind's slots start.
constexpr std::array<int, 4> square_sides{1, 2, 4, 8};
constexpr std::array<int, 4> square_offsets{0, 64, 80, 84};

// The slot of the aligned square of `kind` whose top-left cell is (col, row): each kind in
// raster order.
[[nodiscard]] constexpr size_t square_slot(size_t const kind, int const col, int const row) {
    int const side = square_sides[kind];
    int const slot =
        square_offsets[kind] + ((row / side) * (motion_area_cells / side)) + (col / side);
    return static_cast<size_t>(slot);
}

[[nodiscard]] size_t square_kind(int const cols) {
    auto const* const at = std::ranges::find(square_sides, cols);
    NY_ASSERT(at != square_sides.end());
    return static_cast<size_t>(at - square_sides.begin());
}

} // namespace

int motion_pyramid_levels(int const coded_width, int const coded_height) {
    int levels = 1;
    int width = coded_width / 2;
    int height = coded_height / 2;
    while (levels < max_pyramid_levels && width >= 16 && height >= 16) {
        ++levels;
        width /= 2;
        height /= 2;
    }
    return levels;
}

MotionEstimationPlan motion_estimation_plan(PictureFeatures const& speed, int const levels) {
    MotionEstimationPlan plan;
    // At a quarter of the size a window of radius 16 covers 64 samples of motion each way (96
    // at the slow presets); each finer level corrects the doubled vector by a few samples. A
    // picture too small for a quarter-size level searches its coarsest level that far.
    int const reach = speed.motion_search_level >= 3 ? 24 : 16;
    // The quarter-size reach in samples of each level: 4x at full size, 2x at half size.
    constexpr std::array<int, max_pyramid_levels> scale{4, 2, 1};
    bool const compact = speed.motion_window_reduction != 0;
    std::array<int, max_pyramid_levels> const correction{compact ? 1 : 2, compact ? 2 : 3, 3};
    for (int level = levels - 1; level >= 0; --level) {
        auto const at = static_cast<size_t>(level);
        int const radius = level == levels - 1 ? reach * scale[at] : correction[at];
        plan.radii.push_back({.x = radius, .y = radius});
    }
    plan.keep = std::clamp<int>(speed.motion_search_level, 1, max_hierarchical_keep);
    plan.window_radius = compact ? speed.motion_search_radius / 2 : speed.motion_search_radius;
    plan.references = std::clamp<int>(speed.inter_reference_count, 1, refs_per_frame);
    return plan;
}

MotionEstimationPlan lookahead_motion_plan(PictureFeatures const& speed, int const levels) {
    MotionEstimationPlan plan = motion_estimation_plan(
        {
            .motion_search_level = 1,
            .motion_search_radius = 4,
            .inter_reference_count = refs_per_frame,
            .motion_window_reduction = speed.motion_window_reduction,
        },
        levels
    );
    plan.lookahead = true;
    return plan;
}

SuperblockMotion::SuperblockMotion()
    : areas_(static_cast<size_t>(max_motion_areas) * refs_per_frame) {}

void SuperblockMotion::clear() {
    searched_.fill(false);
}

void SuperblockMotion::estimate(
    PlaneRect const rect,
    ConstPlaneView const source,
    std::span<SearchPlane const> const source_pyramid,
    std::span<MotionReference const> const references,
    MotionEstimationPlan const& plan,
    MotionSearchKernels const& kernels
) {
    clear();
    rect_ = rect;
    area_cols_ = (rect.width + motion_area_side - 1) / motion_area_side;
    int const area_rows = (rect.height + motion_area_side - 1) / motion_area_side;
    std::array<FullpelMv, 1> const seeds{};
    std::inplace_vector<SearchWindow, max_hierarchical_keep> windows;
    for (MotionReference const& reference : references) {
        searched_[static_cast<size_t>(reference.ref)] = true;
        for (int ar = 0; ar < area_rows; ++ar) {
            for (int ac = 0; ac < area_cols_; ++ac) {
                Area& area = areas_
                    [(static_cast<size_t>(reference.ref) * max_motion_areas)
                     + static_cast<size_t>((ar * area_cols_) + ac)];
                SearchRect const search{
                    .x = rect.x + (ac * motion_area_side),
                    .y = rect.y + (ar * motion_area_side),
                    .width = std::min(motion_area_side, rect.width - (ac * motion_area_side)),
                    .height = std::min(motion_area_side, rect.height - (ar * motion_area_side)),
                };
                area.cols = static_cast<uint8_t>(search.width / 8);
                area.rows = static_cast<uint8_t>(search.height / 8);
                area.coarse = hierarchical_search(
                    search,
                    source_pyramid,
                    reference.pyramid,
                    {.seeds = seeds, .radii = plan.radii, .keep = plan.keep},
                    kernels
                );
                windows.clear();
                for (FullpelMatch const& centre : area.coarse) {
                    windows.push_back({
                        .centre = centre.mv,
                        .radius = {.x = plan.window_radius, .y = plan.window_radius},
                    });
                }
                GridBlocks const squares = aligned_grid_blocks(area.cols, area.rows, false);
                area.only_16 = plan.lookahead && area.cols == motion_area_cells
                               && area.rows == motion_area_cells;
                std::span<GridBlock const> blocks = squares;
                if (area.only_16) {
                    blocks =
                        blocks.subspan<square_offsets[1], square_offsets[2] - square_offsets[1]>();
                }
                GridMatches const matches = multi_size_search(
                    {
                        .source = source.subview(search.x, search.y, search.width, search.height),
                        .x = search.x,
                        .y = search.y,
                    },
                    reference.plane,
                    {.windows = windows},
                    blocks,
                    kernels
                );
                for (size_t i = 0; i < blocks.size(); ++i) {
                    GridBlock const block = blocks[i];
                    area.squares[square_slot(square_kind(block.cols), block.col, block.row)] =
                        matches[i];
                }
            }
        }
    }
}

std::optional<MotionEstimate> SuperblockMotion::find(
    int const ref,
    int const x,
    int const y,
    int const width,
    int const height
) const {
    if (ref < 0 || ref >= refs_per_frame || !searched_[static_cast<size_t>(ref)]) {
        return std::nullopt;
    }
    int const dx = x - rect_.x;
    int const dy = y - rect_.y;
    Area const& area = areas_
        [(static_cast<size_t>(ref) * max_motion_areas)
         + static_cast<size_t>(((dy / motion_area_side) * area_cols_) + (dx / motion_area_side))];
    int const col = (dx % motion_area_side) / 8;
    int const row = (dy % motion_area_side) / 8;
    // The smallest square that holds the block, made smaller until it lies inside the area.
    int const cells = std::max(1, std::max(width, height) / 8);
    size_t kind = 0;
    while (kind + 1 < square_sides.size() && square_sides[kind] < cells) {
        ++kind;
    }
    auto const fits = [&](size_t k) {
        int const side = square_sides[k];
        return ((col / side) + 1) * side <= area.cols && ((row / side) + 1) * side <= area.rows;
    };
    while (kind > 0 && !fits(kind)) {
        --kind;
    }
    if (area.only_16 && kind != 1) {
        return std::nullopt;
    }
    return MotionEstimate{
        .match = area.squares[square_slot(kind, col, row)],
        .area = area.coarse,
    };
}

} // namespace nyav2
