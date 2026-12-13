#pragma once

#include "Common/mv.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/zeroed_pages.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Globals/contracts.hpp"
#include "Inter/convolve.hpp"
#include "Inter/interp_filters.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <inplace_vector>
#include <span>
#include <vector>

// Encoder motion search (no normative answer). Stages match SVT-AV1: hierarchical search,
// full-sample search, pattern search, and sub-sample search with the interpolation of AV2
// spec 7.13.3.18.
// Each function evaluates exactly the plan it is given. Costs are integers; ties go to the
// candidate evaluated first, in the plan's order.

namespace nyav2 {

// Sixteen adjacent whole-block SADs on the coarsest pyramid level. The source
// is 16 columns wide even on the last, possibly shorter, row of areas.
[[nodiscard]] constexpr bool sad_row_16_args_valid(ConstPlaneView src, ConstPlaneView ref) {
    return src.width == 16 && src.height >= 1 && src.height <= 16 && ref.width >= 31
           && ref.height == src.height;
}

void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) NY_PRE(
    sad_row_16_args_valid(src, ref)
);

namespace avx2 {
void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) NY_PRE(
    sad_row_16_args_valid(src, ref)
);
} // namespace avx2

namespace avx512 {
void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) NY_PRE(
    sad_row_16_args_valid(src, ref)
);
} // namespace avx512

// The side of the cells whose sums bound a SAD from below, and the cells on a side of the
// 16x16 block of the coarsest pyramid level.
inline constexpr int cell_sum_side = 4;
inline constexpr int bound_cells = 16 / cell_sum_side;

// `sums` holds, at every position, the sum of the 4x4 samples whose corner is there.
[[nodiscard]] constexpr bool cell_bounds_args_valid(ConstPlaneView sums) {
    return sums.width >= 15 + ((bound_cells - 1) * cell_sum_side) + 1
           && sums.height >= ((bound_cells - 1) * cell_sum_side) + 1;
}

// For each of sixteen adjacent positions p of a 16x16 block, the sum over its sixteen cells
// of |source[cell] - sums(p + 4 * (cell % 4), 4 * (cell / 4))|, at most 65535: never more than
// the block's SAD at p, where `source` holds the cell sums of the block compared. Bit p of the
// result is set where the bound is below `limit`.
[[nodiscard]] uint32_t cell_bounds(
    ConstPlaneView sums,
    std::span<uint16_t const, 16> source,
    uint32_t limit,
    std::span<uint16_t, 16> bounds
) NY_PRE(cell_bounds_args_valid(sums));

namespace avx2 {
[[nodiscard]] uint32_t cell_bounds(
    ConstPlaneView sums,
    std::span<uint16_t const, 16> source,
    uint32_t limit,
    std::span<uint16_t, 16> bounds
) NY_PRE(cell_bounds_args_valid(sums));
} // namespace avx2

struct MotionSearchKernels {
    void (*sad_row_16)(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads);
    uint32_t (*cell_bounds)(
        ConstPlaneView sums,
        std::span<uint16_t const, 16> source,
        uint32_t limit,
        std::span<uint16_t, 16> bounds
    );
    uint32_t (*sad)(ConstPlaneView a, ConstPlaneView b);
    int64_t (*sse)(ConstPlaneView a, ConstPlaneView b);
    void (*sad_grid)(
        ConstPlaneView src,
        ConstPlaneView ref,
        int cell_rows,
        std::span<uint32_t> sads
    );
    void (*sad_grid_row)(
        ConstPlaneView src,
        ConstPlaneView ref,
        int cell_rows,
        int positions,
        std::span<uint32_t> sads
    );
    void (*downsample_2x2)(ConstPlaneView src, PlaneView dst);
    void (*convolve_horizontal)(
        ConstPlaneView src,
        SubpelKernel kernel,
        InterIntermediateView dst,
        BitDepth depth
    );
    uint64_t (*convolve_vertical_distortion)(
        ConstInterIntermediateView src,
        SubpelKernel kernel,
        ConstPlaneView original,
        BitDepth depth,
        SubpelMetric metric
    );
};

inline constexpr MotionSearchKernels scalar_motion_search_kernels{
    .sad_row_16 = sad_row_16,
    .cell_bounds = cell_bounds,
    .sad = sad,
    .sse = sse,
    .sad_grid = sad_grid,
    .sad_grid_row = sad_grid_row,
    .downsample_2x2 = downsample_2x2,
    .convolve_horizontal = convolve_horizontal,
    .convolve_vertical_distortion = convolve_vertical_distortion,
};

// A vector in whole samples of the plane it is used on (a level of the hierarchy has its own
// sample size). `Mv` is in 1/8 samples.
struct FullpelMv {
    int32_t row = 0;
    int32_t col = 0;

    friend constexpr bool operator==(FullpelMv, FullpelMv) = default;
};

[[nodiscard]] constexpr Mv to_mv(FullpelMv const v) {
    return {.row = v.row * 8, .col = v.col * 8};
}

// Cost of a candidate: distortion plus the rate the cost callback returns. A SAD of a 256x256
// block fits 32 bits; an SSE does not.
using MotionCost = uint64_t;

// Rate of the full vector in 1/8 samples, in distortion units (lambda already applied). Returns
// 0 for a pure-distortion search.
using MvCostFn = std::function_ref<MotionCost(Mv) const>;

// `costs[i]` is the rate term of `mvs[i]`.
using MvCostsFn =
    std::function_ref<void(std::span<Mv const> mvs, std::span<MotionCost> costs) const>;

template<typename Cost>
struct EachMvCost {
    Cost cost;

    void operator()(std::span<Mv const> const mvs, std::span<MotionCost> const costs) const {
        for (size_t i = 0; i < mvs.size(); ++i) {
            costs[i] = cost(mvs[i]);
        }
    }
};

template<typename Cost>
[[nodiscard]] constexpr EachMvCost<Cost> each_mv_cost(Cost cost) {
    return {.cost = std::move(cost)};
}

// Whether a SAD reads every row, or every other row doubled (SVT-AV1's sub-sampled SAD).
enum class SadRows : uint8_t {
    All,
    Alternate,
};

// A luma plane the search reads. `padded` covers the coded area and a border of `border_x`
// columns and `border_y` rows on each side, which holds copies of the nearest coded sample
// (`extend_borders`). Reading such a copy is the coordinate clipping of 7.13.3.18, so a search
// that stays inside `padded` sees exactly what prediction will see.
struct SearchPlane {
    ConstPlaneView padded;
    int border_x = 0;
    int border_y = 0;
    // When present, the sum of the 4x4 samples whose corner is each position of `padded`, at
    // the stride of `padded`: what the bound of `hierarchical_search` reads. Positions less
    // than four samples from the right or bottom edge hold no sum; sixteen entries after the
    // last row are readable.
    uint16_t const* cell_sums = nullptr;

    // The coded area.
    [[nodiscard]] constexpr int width() const {
        return padded.width - (2 * border_x);
    }

    [[nodiscard]] constexpr int height() const {
        return padded.height - (2 * border_y);
    }
};

[[nodiscard]] constexpr bool search_plane_valid(SearchPlane const plane) {
    return plane.padded.data != nullptr && plane.border_x >= 0 && plane.border_y >= 0
           && plane.width() >= 1 && plane.height() >= 1;
}

// Plane `index` of `picture`, coded area and border. The border must have been extended.
[[nodiscard]] SearchPlane search_plane(Picture const& picture, int index) NY_PRE(
    index >= 0 && index < picture.plane_count()
);

// A rectangle of a plane, in samples of that plane.
struct SearchRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// The block being searched: its source samples and where it lies in the reference's plane.
struct SearchBlock {
    ConstPlaneView source;
    int x = 0;
    int y = 0;
};

// The full-sample vectors a block may take in a reference: those whose block, together with
// the 3 samples before and 4 after that the 8-tap filters read, stays inside the padded plane
// even when the vector moves by up to 7/8 of a sample in any direction, and whose components
// lie inside (MV_LOW, MV_UPP). Every vector a search returns obeys these bounds.
struct FullpelBounds {
    int32_t min_row = 0;
    int32_t max_row = 0;
    int32_t min_col = 0;
    int32_t max_col = 0;

    [[nodiscard]] constexpr bool contains(FullpelMv const v) const {
        return v.row >= min_row && v.row <= max_row && v.col >= min_col && v.col <= max_col;
    }

    // The 1/8 vectors whose filter taps stay inside the padded plane: one sample beyond the
    // full-sample bounds, less 1/8.
    [[nodiscard]] constexpr bool contains(Mv const v) const {
        return v.row >= (min_row - 1) * 8 && v.row <= (max_row * 8) + 7
               && v.col >= (min_col - 1) * 8 && v.col <= (max_col * 8) + 7;
    }

    [[nodiscard]] constexpr bool empty() const {
        return min_row > max_row || min_col > max_col;
    }
};

// The bounds of a `width` x `height` block at (x, y) of `ref`'s plane. The block's leftmost
// read is 3 samples left of x + floor(col / 8), and its rightmost 4 samples right of the
// block's right edge.
[[nodiscard]] constexpr FullpelBounds fullpel_bounds(
    SearchPlane const ref,
    int const x,
    int const y,
    int const width,
    int const height
) {
    constexpr int before = (subpel_taps / 2) - 1;
    constexpr int after = subpel_taps / 2;
    constexpr int32_t limit = (mv_upp / 8) - 1;
    auto const range =
        [&](int position, int size, int border, int extent, int32_t& lo, int32_t& hi) {
            lo = std::max<int32_t>(-border + before - position + 1, -limit);
            hi = std::min<int32_t>(extent + border - size - after - position, limit);
        };
    FullpelBounds bounds;
    range(x, width, ref.border_x, ref.width(), bounds.min_col, bounds.max_col);
    range(y, height, ref.border_y, ref.height(), bounds.min_row, bounds.max_row);
    return bounds;
}

[[nodiscard]] constexpr bool search_block_valid(SearchBlock const block, SearchPlane const ref) {
    return search_plane_valid(ref) && is_inter_block_side(block.source.width)
           && is_inter_block_side(block.source.height) && block.x >= 0 && block.y >= 0
           && block.x <= max_inter_coordinate && block.y <= max_inter_coordinate
           && !fullpel_bounds(ref, block.x, block.y, block.source.width, block.source.height)
                   .empty();
}

// Half the width and half the height of a window, in samples.
struct SearchRadius {
    int x = 0;
    int y = 0;
};

// The vectors centre + (dx, dy) for |dx| <= radius.x and |dy| <= radius.y, clipped to the
// bounds. Scanned row by row, top to bottom and left to right.
struct SearchWindow {
    FullpelMv centre;
    SearchRadius radius;
};

// Every vector of every window, in order. Only the first occurrence can win a tie.
struct FullpelPlan {
    std::span<SearchWindow const> windows;
    SadRows rows = SadRows::All;
};

struct FullpelMatch {
    FullpelMv mv;
    MotionCost cost = 0;

    friend constexpr bool operator==(FullpelMatch, FullpelMatch) = default;
};

// The vector of least SAD + mv_cost over the plan, for one block. A window that lies wholly
// outside the bounds contributes nothing; when no window has a vector inside the bounds, the
// first window's centre, clamped into the bounds, is returned with its cost. A window with a
// negative radius is empty. `SadRows::Alternate` reads every row of a block of odd height.
[[nodiscard]] FullpelMatch fullpel_search(
    SearchBlock block,
    SearchPlane ref,
    FullpelPlan const& plan,
    MvCostFn mv_cost,
    MotionSearchKernels const& kernels
) NY_PRE(search_block_valid(block, ref) && !plan.windows.empty());

// A block of an area that `multi_size_search` tracks, in 8x8 cells of the area.
struct GridBlock {
    uint8_t col = 0;
    uint8_t row = 0;
    uint8_t cols = 1;
    uint8_t rows = 1;

    friend constexpr bool operator==(GridBlock, GridBlock) = default;
};

inline constexpr int max_grid_blocks = 512;
using GridBlocks = std::inplace_vector<GridBlock, max_grid_blocks>;
using GridMatches = std::inplace_vector<FullpelMatch, max_grid_blocks>;

// Every block of an area of `cols` x `rows` cells that is a square of 1, 2, 4, 8 or 16 cells
// on a side, or (with `halves`) half of such a square cut across either axis, at a position
// that is a multiple of its own size: the aligned blocks of a superblock that SVT-AV1's motion
// estimation keeps a vector for. Smallest first, then row-major.
[[nodiscard]] GridBlocks aligned_grid_blocks(int cols, int rows, bool halves) NY_PRE(
    cols >= 1 && rows >= 1 && cols <= 16 && rows <= 16
);

// Aligned squares followed by the two orientations of 32x16 and 64x32, each in raster order.
[[nodiscard]] GridBlocks partition_grid_blocks(int cols, int rows) NY_PRE(
    cols >= 1 && rows >= 1 && cols <= 8 && rows <= 8
);

// For each block in `blocks`, the vector of least SAD over the plan, as if `fullpel_search`
// had run once per block with no rate term. Horizontally adjacent vectors are scored together
// by `sad_grid_row`; each block still takes the first vector of least SAD. `area.source` is a
// whole number of 8x8 cells, at most 128 samples on a side, and every block lies inside it.
// The bounds are those of the whole area.
[[nodiscard]] GridMatches multi_size_search(
    SearchBlock area,
    SearchPlane ref,
    FullpelPlan const& plan,
    std::span<GridBlock const> blocks,
    MotionSearchKernels const& kernels
) NY_PRE(search_block_valid(area, ref) && !plan.windows.empty())
    NY_PRE(area.source.width % 8 == 0 && area.source.height % 8 == 0)
        NY_PRE(area.source.width <= sad_grid_max_side && area.source.height <= sad_grid_max_side)
            NY_PRE(blocks.size() <= max_grid_blocks);

// Levels of the hierarchy: the picture, half its size, a quarter of its size.
inline constexpr int max_pyramid_levels = 3;

// The downsampled luma of one picture, levels 1 and 2 (level 0 is the picture itself). Built
// once per picture from the coded luma; allocated once, when the encoder starts.
class MotionPyramid {
  public:
    // `width` x `height` is the coded luma size; level n is (width >> n) x (height >> n) with a
    // border of max(border >> n, 32) samples.
    [[nodiscard]] static MotionPyramid create(int width, int height, int levels, int border) NY_PRE(
        width >= 4 && height >= 4 && levels >= 1 && levels <= max_pyramid_levels && border >= 0
    );

    // Fills every level from `luma`, the coded area of level 0, and extends each border.
    void build(ConstPlaneView luma, MotionSearchKernels const& kernels);

    [[nodiscard]] int levels() const {
        return levels_;
    }

    // The search planes of every level, level 0 being `full`.
    [[nodiscard]] std::inplace_vector<SearchPlane, max_pyramid_levels> planes(
        SearchPlane full
    ) const;

  private:
    struct Level {
        // Untouched until the first `build`, so a pooled picture that is never analysed costs
        // no memory.
        ZeroedPages pages;
        // The 4x4 sums of the coarsest level (`SearchPlane::cell_sums`); empty on the others.
        ZeroedPages sums;
        int width = 0;
        int height = 0;
        int border = 0;

        [[nodiscard]] ptrdiff_t stride() const {
            return width + (2 * static_cast<ptrdiff_t>(border));
        }

        [[nodiscard]] uint16_t* cell_sums() const {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the pages hold sums.
            return reinterpret_cast<uint16_t*>(sums.data());
        }

        [[nodiscard]] Sample* samples() const {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the pages hold samples.
            return reinterpret_cast<Sample*>(pages.data());
        }
    };

    std::array<Level, max_pyramid_levels - 1> levels_data_{};
    int levels_ = 1;
};

inline constexpr int max_hierarchical_keep = 4;
using HierarchicalMatches = std::inplace_vector<FullpelMatch, max_hierarchical_keep>;

// The hierarchical search of one area. `radii` has one window radius per level, coarsest
// first, and its size is the number of levels used. The coarsest level searches a window
// around each seed (full-resolution vectors, scaled down with rounding); each finer level
// searches a window around every kept vector of the level above, doubled. `keep` vectors of
// least SAD, all different, go from one level to the next.
struct HierarchicalPlan {
    std::span<FullpelMv const> seeds;
    std::span<SearchRadius const> radii;
    int keep = 1;
    SadRows rows = SadRows::All;
};

[[nodiscard]] constexpr bool hierarchical_plan_valid(HierarchicalPlan const& plan) {
    return !plan.seeds.empty() && !plan.radii.empty()
           && plan.radii.size() <= static_cast<size_t>(max_pyramid_levels) && plan.keep >= 1
           && plan.keep <= max_hierarchical_keep;
}

// The coarsest level skips a vector whose SAD cannot be among the kept ones, by a bound that
// never exceeds the SAD (Docs/architecture.md, "Shared search measurements"): the result is that of
// scoring every vector.
//
// The kept vectors of level 0, in full-resolution samples, least SAD first. `source` and
// `references` are the pyramids of the two pictures (`MotionPyramid::planes`), with at least
// as many levels as the plan has radii. `area` is in level-0 samples, and its sides shifted
// right by the coarsest level are at least 1.
[[nodiscard]] HierarchicalMatches
hierarchical_search(SearchRect area, std::span<SearchPlane const> source, std::span<SearchPlane const> references, HierarchicalPlan const& plan, MotionSearchKernels const& kernels) NY_PRE(
    hierarchical_plan_valid(plan)
) NY_PRE(source.size() >= plan.radii.size() && references.size() >= plan.radii.size());

// Unit offsets of the step patterns. A step of size s evaluates centre + s * offset.
inline constexpr std::array<FullpelMv, 4> diamond_pattern{
    {
        {.row = -1, .col = 0},
        {.row = 0, .col = -1},
        {.row = 0, .col = 1},
        {.row = 1, .col = 0},
    },
};

inline constexpr std::array<FullpelMv, 8> square_pattern{
    {
        {.row = -1, .col = -1},
        {.row = -1, .col = 0},
        {.row = -1, .col = 1},
        {.row = 0, .col = -1},
        {.row = 0, .col = 1},
        {.row = 1, .col = -1},
        {.row = 1, .col = 0},
        {.row = 1, .col = 1},
    },
};

inline constexpr std::array<FullpelMv, 6> hexagon_pattern{
    {
        {.row = -2, .col = -1},
        {.row = -2, .col = 1},
        {.row = 0, .col = -2},
        {.row = 0, .col = 2},
        {.row = 2, .col = -1},
        {.row = 2, .col = 1},
    },
};

// Every start is evaluated, and the best is the first centre. Then, for each step size in
// order, the pattern scaled by the step is evaluated around the centre; the centre moves to
// the best vector if that is better, at most `max_moves` times per step size.
struct PatternPlan {
    std::span<FullpelMv const> starts;
    std::span<FullpelMv const> pattern;
    std::span<int const> steps;
    int max_moves = 1;
    SadRows rows = SadRows::All;
};

[[nodiscard]] constexpr bool pattern_plan_valid(PatternPlan const& plan) {
    return !plan.starts.empty() && plan.max_moves >= 0;
}

// The best vector the plan reaches, by SAD + mv_cost. Starts outside the bounds are clamped
// into them. Never costs more than the best start.
[[nodiscard]] FullpelMatch pattern_search(
    SearchBlock block,
    SearchPlane ref,
    PatternPlan const& plan,
    MvCostFn mv_cost,
    MotionSearchKernels const& kernels
) NY_PRE(search_block_valid(block, ref) && pattern_plan_valid(plan));

// How a step chooses the vectors around its centre.
enum class SubpelShape : uint8_t {
    // `pattern` scaled by the step, around a centre that moves to the best vector at most
    // `max_moves` times per step.
    Pattern,
    // SVT-AV1's tree (svt_av1_find_best_sub_pixel_tree): the four vectors one step across a
    // side of the centre, then the corner between the better of each pair. Where that moved
    // the best and `max_moves` is above 1, the two vectors beside the best that lead away
    // from the centre, and the corner beyond them when one of the two is better. At most 8
    // vectors a step, where the square pattern scores up to 13. `pattern` is not read, and
    // no step is taken with a `max_moves` of 0.
    Tree,
};

// Predictors of the same block against the same plane can share whole
// square steps. Only the distortion is common: the vector rate can differ.
struct SubpelStep {
    std::array<Mv, square_pattern.size()> mvs;
    std::array<MotionCost, square_pattern.size()> distortion{};
};

using SubpelMemo = std::inplace_vector<SubpelStep, 3>;

// Every start (1/8 samples) is evaluated, after it is clamped into the bounds and lowered to
// `precision`, and the best is the first centre. Then each step of 1/2, 1/4 and 1/8 sample
// that `precision` allows evaluates the vectors of `shape` around the centre and moves to the
// best. Predictions use `filter` for both directions, through the two passes of 7.13.3.18.
struct SubpelPlan {
    std::span<Mv const> starts;
    std::span<FullpelMv const> pattern;
    MvPrecision precision = MvPrecision::EighthPel;
    int max_moves = 1;
    InterpFilter filter = InterpFilter::EightTap;
    SubpelMetric metric = SubpelMetric::Sad;
    SubpelShape shape = SubpelShape::Pattern;
    // Valid only for one block, reference, depth, filter and metric.
    SubpelMemo* memo = nullptr;
};

[[nodiscard]] constexpr bool subpel_plan_valid(SubpelPlan const& plan) {
    return !plan.starts.empty() && is_valid(plan.precision) && plan.precision >= MvPrecision::OnePel
           && plan.max_moves >= 0 && is_valid(plan.filter);
}

struct SubpelMatch {
    Mv mv;
    MotionCost cost = 0;
    // The distortion alone, in the plan's metric.
    MotionCost distortion = 0;

    friend constexpr bool operator==(SubpelMatch, SubpelMatch) = default;
};

// The best vector the plan reaches, by distortion + rate. The result is a multiple of the
// precision's step. Candidates around one centre are scored together: `mv_costs` is called once
// for them, and a vector scored before is not scored again (it cannot win: ties go to the first).
[[nodiscard]] SubpelMatch subpel_search(
    SearchBlock block,
    SearchPlane ref,
    SubpelPlan const& plan,
    BitDepth depth,
    MvCostsFn mv_costs,
    MotionSearchKernels const& kernels
) NY_PRE(search_block_valid(block, ref) && subpel_plan_valid(plan));

inline constexpr int max_search_windows = 16;
using SearchWindows = std::inplace_vector<SearchWindow, max_search_windows>;

struct MotionPriorInputs {
    // Most likely first.
    std::span<FullpelMv const> hints;
    // The hierarchical search's results for the area the block lies in.
    std::span<FullpelMatch const> coarse;
    // Vectors of neighbours and the predictor stack, rounded to whole samples.
    std::span<FullpelMv const> predictors;
};

struct MotionWindowSettings {
    int hint_radius = 8;
    int coarse_radius = 16;
    int predictor_radius = 4;
    int zero_radius = 4;
    int max_windows = 8;
};

// Windows around the hints, then the coarse results, then the predictors, then the zero
// vector, each kind with its radius, without a centre twice, at most `max_windows`. A radius of
// a kind below 0 leaves that kind out.
[[nodiscard]] SearchWindows default_search_windows(
    MotionPriorInputs const& inputs,
    MotionWindowSettings const& settings
) NY_PRE(settings.max_windows >= 0 && settings.max_windows <= max_search_windows);

} // namespace nyav2
