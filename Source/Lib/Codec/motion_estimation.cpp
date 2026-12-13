#include "Codec/motion_estimation.hpp"

#include "Codec/temporal_search.hpp"
#include "Globals/contracts.hpp"
#include "Inter/warp.hpp"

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

// Slots in a complete 64x64 area, in the order of partition_grid_blocks:
// eight 32x16, eight 16x32, two 64x32 and two 32x64.
[[nodiscard]] size_t rectangle_slot(int col, int row, int cols, int rows) {
    bool const large = std::max(cols, rows) == motion_area_cells;
    int const wide_count = large ? 2 : 8;
    int const first = (large ? 16 : 0) + (cols < rows ? wide_count : 0);
    int const slot = first + ((row / rows) * (motion_area_cells / cols)) + (col / cols);
    return static_cast<size_t>(slot);
}

// The same centre as global_warp_mv, including for partial areas that have no AV2 block
// size. Round the displacement directly from the model's precision to whole samples.
[[nodiscard]] FullpelMv projected_seed(WarpModel const& model, SearchRect area, SearchPlane ref) {
    int64_t const x = int64_t{area.x} + (area.width / 2) - 1;
    int64_t const y = int64_t{area.y} + (area.height / 2) - 1;
    auto const& p = model.params;
    int64_t const dx = ((p[2] - int64_t{warpedmodel_one}) * x) + (p[3] * y) + p[0];
    int64_t const dy = (p[4] * x) + ((p[5] - int64_t{warpedmodel_one}) * y) + p[1];
    FullpelBounds const bounds = fullpel_bounds(ref, area.x, area.y, area.width, area.height);
    auto const component = [](int64_t offset, int32_t lo, int32_t hi) {
        int64_t const rounded = round2_signed(offset, warpedmodel_prec_bits);
        return static_cast<int32_t>(std::clamp<int64_t>(rounded, lo, hi));
    };
    return {
        .row = component(dy, bounds.min_row, bounds.max_row),
        .col = component(dx, bounds.min_col, bounds.max_col),
    };
}

// A single-position grid measures the proposed translation at all sizes.
// The first 64 entries of a complete area are the individual 8x8 cells.
[[nodiscard]] GridMatches probe_translation(
    SearchBlock target,
    MotionReference const& reference,
    std::span<GridBlock const> blocks,
    BitDepth depth,
    MotionSearchKernels const& kernels
) {
    std::array const probe{SearchWindow{.centre = reference.seed, .radius = {}}};
    GridMatches measured =
        multi_size_search(target, reference.plane, {.windows = probe}, blocks, kernels);
    auto const cells = std::span{measured}.first<64>();
    auto const limit = 64U << static_cast<unsigned>(bit_count(depth) - 8);
    if (measured.front().mv != reference.seed
        || std::ranges::any_of(cells, [limit](FullpelMatch const& cell) {
               return cell.cost > limit;
           })) {
        return {};
    }
    return measured;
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
    has_rectangles_ = false;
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
    has_rectangles_ = plan.rectangles && !plan.lookahead;
    if (has_rectangles_ && rectangles_.empty()) {
        rectangles_.resize(areas_.size());
    }
    std::inplace_vector<SearchWindow, max_hierarchical_keep> windows;
    for (MotionReference const& reference : references) {
        searched_[static_cast<size_t>(reference.ref)] = true;
        std::array seeds{FullpelMv{}, reference.seed, FullpelMv{}};
        size_t const translations = reference.seed == FullpelMv{} ? 1U : 2U;
        for (int ar = 0; ar < area_rows; ++ar) {
            for (int ac = 0; ac < area_cols_; ++ac) {
                size_t const index = (static_cast<size_t>(reference.ref) * max_motion_areas)
                                     + static_cast<size_t>((ar * area_cols_) + ac);
                Area& area = areas_[index];
                SearchRect const search{
                    .x = rect.x + (ac * motion_area_side),
                    .y = rect.y + (ar * motion_area_side),
                    .width = std::min(motion_area_side, rect.width - (ac * motion_area_side)),
                    .height = std::min(motion_area_side, rect.height - (ar * motion_area_side)),
                };
                area.cols = static_cast<uint8_t>(search.width / 8);
                area.rows = static_cast<uint8_t>(search.height / 8);
                GridBlocks const grid = has_rectangles_
                                            ? partition_grid_blocks(area.cols, area.rows)
                                            : aligned_grid_blocks(area.cols, area.rows, false);
                bool const complete =
                    area.cols == motion_area_cells && area.rows == motion_area_cells;
                area.only_16 = plan.lookahead && complete;
                std::span<GridBlock const> blocks = grid;
                if (area.only_16) {
                    blocks =
                        blocks.subspan<square_offsets[1], square_offsets[2] - square_offsets[1]>();
                }
                SearchBlock const target{
                    .source = source.subview(search.x, search.y, search.width, search.height),
                    .x = search.x,
                    .y = search.y,
                };
                auto const search_area = [&] -> GridMatches {
                    // Verify the history before spending work on the pyramid.
                    // Even one changed 8x8 returns the entire area to normal search.
                    if (complete && !area.only_16 && reference.history != nullptr
                        && reference.history->confident(
                            search.x,
                            search.y,
                            motion_area_side,
                            to_mv(reference.seed)
                        )) {
                        GridMatches measured =
                            probe_translation(target, reference, blocks, plan.depth, kernels);
                        if (!measured.empty()) {
                            area.coarse = {measured[motion_area_squares - 1]};
                            return measured;
                        }
                    }
                    size_t count = translations;
                    if (reference.global != nullptr) {
                        FullpelMv const mv =
                            projected_seed(*reference.global, search, reference.plane);
                        if (mv != FullpelMv{} && mv != reference.seed) {
                            seeds[count] = mv;
                            ++count;
                        }
                    }
                    auto const starts = std::span{seeds}.first(count);
                    area.coarse = hierarchical_search(
                        search,
                        source_pyramid,
                        reference.pyramid,
                        {.seeds = starts, .radii = plan.radii, .keep = plan.keep},
                        kernels
                    );
                    windows.clear();
                    for (FullpelMatch const& centre : area.coarse) {
                        windows.push_back({
                            .centre = centre.mv,
                            .radius = {.x = plan.window_radius, .y = plan.window_radius},
                        });
                    }
                    return multi_size_search(
                        target,
                        reference.plane,
                        {.windows = windows},
                        blocks,
                        kernels
                    );
                };
                GridMatches const matches = search_area();
                // A complete area already has its matches in slot order.
                if (complete) {
                    if (area.only_16) {
                        std::ranges::copy(matches, area.squares.begin() + square_offsets[1]);
                    } else {
                        auto const end = matches.begin() + motion_area_squares;
                        std::copy(matches.begin(), end, area.squares.begin());
                        if (has_rectangles_) {
                            std::copy(end, matches.end(), rectangles_[index].begin());
                        }
                    }
                    continue;
                }
                for (size_t i = 0; i < blocks.size(); ++i) {
                    GridBlock const b = blocks[i];
                    if (b.cols == b.rows) {
                        area.squares[square_slot(square_kind(b.cols), b.col, b.row)] = matches[i];
                    } else {
                        rectangles_[index][rectangle_slot(b.col, b.row, b.cols, b.rows)] =
                            matches[i];
                    }
                }
            }
        }
    }
}

std::optional<FullpelMatch> SuperblockMotion::find_rectangle(
    int const ref,
    int const x,
    int const y,
    int const width,
    int const height
) const {
    if (!has_rectangles_ || ref < 0 || ref >= refs_per_frame
        || !searched_[static_cast<size_t>(ref)]) {
        return std::nullopt;
    }
    int const side = std::max(width, height);
    if ((side != 32 && side != 64) || std::min(width, height) != side / 2 || x < rect_.x
        || y < rect_.y) {
        return std::nullopt;
    }
    int const dx = x - rect_.x;
    int const dy = y - rect_.y;
    if (dx > rect_.width - width || dy > rect_.height - height || dx % width != 0
        || dy % height != 0) {
        return std::nullopt;
    }
    size_t const index =
        (static_cast<size_t>(ref) * max_motion_areas)
        + static_cast<size_t>(((dy / motion_area_side) * area_cols_) + (dx / motion_area_side));
    int const col = (dx % motion_area_side) / 8;
    int const row = (dy % motion_area_side) / 8;
    return rectangles_[index][rectangle_slot(col, row, width / 8, height / 8)];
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
