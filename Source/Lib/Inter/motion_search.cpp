#include "Inter/motion_search.hpp"

#include "Common/mv.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/zeroed_pages.hpp"
#include "Dsp/block_match.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <span>
#include <utility>

// Vectors and positions are signed; their shifts are floor, as C++20 defines them.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// `rect` of the padded plane, in plane coordinates (0, 0 is the coded area's corner).
ConstPlaneView padded_region(SearchPlane const ref, int x, int y, int width, int height) {
    return ref.padded.subview(x + ref.border_x, y + ref.border_y, width, height);
}

// The SAD of `source` against the same-sized block at (x, y) of the plane, every row or every
// other row doubled.
uint32_t block_sad(
    ConstPlaneView const source,
    ConstPlaneView const candidate,
    SadRows const rows,
    MotionSearchKernels const& kernels
) {
    if (rows == SadRows::All || source.height % 2 != 0) {
        return kernels.sad(source, candidate);
    }
    ConstPlaneView const a(source.data, source.stride * 2, source.width, source.height / 2);
    ConstPlaneView const
        b(candidate.data, candidate.stride * 2, candidate.width, candidate.height / 2);
    return 2 * kernels.sad(a, b);
}

FullpelMv clamp_to(FullpelBounds const& bounds, FullpelMv const v) {
    return {
        .row = std::clamp(v.row, bounds.min_row, bounds.max_row),
        .col = std::clamp(v.col, bounds.min_col, bounds.max_col),
    };
}

// The best of a sequence of candidates: the first of least cost.
template<typename Match>
struct Best {
    Match match{};
    bool found = false;

    bool offer(Match const& candidate) {
        if (found && candidate.cost >= match.cost) {
            return false;
        }
        match = candidate;
        found = true;
        return true;
    }
};

// The vectors of `window` that lie inside `bounds`, as the inclusive rectangle `scan_window`
// walks. Empty when `top > bottom` or `left > right`.
struct ClippedWindow {
    int32_t top = 0;
    int32_t bottom = -1;
    int32_t left = 0;
    int32_t right = -1;
};

ClippedWindow clip_window(SearchWindow const& window, FullpelBounds const& bounds) {
    // In 64 bits: a centre from outside may lie anywhere in 32 bits.
    auto const low = [](int32_t centre, int radius, int32_t bound) {
        return static_cast<int32_t>(std::max<int64_t>(int64_t{centre} - radius, bound));
    };
    auto const high = [](int32_t centre, int radius, int32_t bound) {
        return static_cast<int32_t>(std::min<int64_t>(int64_t{centre} + radius, bound));
    };
    return {
        .top = low(window.centre.row, window.radius.y, bounds.min_row),
        .bottom = high(window.centre.row, window.radius.y, bounds.max_row),
        .left = low(window.centre.col, window.radius.x, bounds.min_col),
        .right = high(window.centre.col, window.radius.x, bounds.max_col),
    };
}

template<typename Visit>
void scan_window(SearchWindow const& window, FullpelBounds const& bounds, Visit visit) {
    ClippedWindow const clipped = clip_window(window, bounds);
    for (int32_t row = clipped.top; row <= clipped.bottom; ++row) {
        for (int32_t col = clipped.left; col <= clipped.right; ++col) {
            visit(FullpelMv{.row = row, .col = col});
        }
    }
}

// Retained centres often differ by just one sample. Visit the gaps in earlier
// windows in raster order so that ties still go to the first occurrence.
class WindowScan {
  public:
    template<typename Visit>
    void scan(ClippedWindow const window, Visit visit) {
        if (window.left > window.right || window.top > window.bottom) {
            return;
        }
        for (int32_t row = window.top; row <= window.bottom; ++row) {
            int32_t col = window.left;
            while (col <= window.right) {
                int32_t next = window.right + 1;
                int32_t first = col;
                for (ClippedWindow const& prior : visited_) {
                    if (row < prior.top || row > prior.bottom) {
                        continue;
                    }
                    if (prior.left <= col) {
                        first = std::max(first, prior.right + 1);
                    } else {
                        next = std::min(next, prior.left);
                    }
                }
                if (first == col) {
                    visit(row, col, next);
                    col = next;
                } else {
                    col = first;
                }
            }
        }
        // Extra seeds can only cause a repeat.
        if (visited_.size() < decltype(visited_)::capacity()) {
            visited_.push_back(window);
        }
    }

  private:
    std::inplace_vector<ClippedWindow, max_hierarchical_keep> visited_;
};

struct FullpelEvaluator {
    SearchBlock block;
    SearchPlane ref;
    SadRows rows{};
    MvCostFn mv_cost;
    MotionSearchKernels const& kernels;

    [[nodiscard]] FullpelMatch operator()(FullpelMv const mv) const {
        ConstPlaneView const candidate = padded_region(
            ref,
            block.x + mv.col,
            block.y + mv.row,
            block.source.width,
            block.source.height
        );
        MotionCost const sad = block_sad(block.source, candidate, rows, kernels);
        return {.mv = mv, .cost = sad + mv_cost(to_mv(mv))};
    }
};

MotionCost no_rate(Mv /*mv*/) {
    return 0;
}

} // namespace

uint32_t cell_bounds(
    ConstPlaneView const sums,
    std::span<uint16_t const, 16> const source,
    uint32_t const limit,
    std::span<uint16_t, 16> const bounds
) {
    std::array<uint32_t, 16> total{};
    for (int cell = 0; cell < bound_cells * bound_cells; ++cell) {
        Sample const* const row = sums.subview(
                                          (cell % bound_cells) * cell_sum_side,
                                          (cell / bound_cells) * cell_sum_side,
                                          16,
                                          1
        )
                                      .data;
        int32_t const own = source[static_cast<size_t>(cell)];
        for (size_t p = 0; p < total.size(); ++p) {
            total[p] += static_cast<uint32_t>(std::abs(int32_t{row[p]} - own));
        }
    }
    uint32_t below = 0;
    for (size_t p = 0; p < total.size(); ++p) {
        bounds[p] = static_cast<uint16_t>(std::min<uint32_t>(total[p], 0xffff));
        below |= static_cast<uint32_t>(bounds[p] < limit) << p;
    }
    return below;
}

void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) {
    for (int p = 0; p < 16; ++p) {
        sads[static_cast<size_t>(p)] = sad(src, ref.subview(p, 0, 16, src.height));
    }
}

SearchPlane search_plane(Picture const& picture, int const index) {
    ConstPlaneView const coded = picture.coded_plane(index);
    int const bx = picture.plane_border_x(index);
    int const by = picture.plane_border_y(index);
    // The border lies before the coded area's first sample in the same allocation.
    Sample const* const corner = coded.data - (by * coded.stride) - bx;
    return {
        .padded =
            ConstPlaneView(corner, coded.stride, coded.width + (2 * bx), coded.height + (2 * by)),
        .border_x = bx,
        .border_y = by,
    };
}

FullpelMatch fullpel_search(
    SearchBlock const block,
    SearchPlane const ref,
    FullpelPlan const& plan,
    MvCostFn const mv_cost,
    MotionSearchKernels const& kernels
) {
    FullpelBounds const bounds =
        fullpel_bounds(ref, block.x, block.y, block.source.width, block.source.height);
    FullpelEvaluator const evaluate{
        .block = block,
        .ref = ref,
        .rows = plan.rows,
        .mv_cost = mv_cost,
        .kernels = kernels,
    };
    Best<FullpelMatch> best;
    for (SearchWindow const& window : plan.windows) {
        scan_window(window, bounds, [&](FullpelMv const mv) {
            best.offer(evaluate(mv));
        });
    }
    if (!best.found) {
        best.offer(evaluate(clamp_to(bounds, plan.windows.front().centre)));
    }
    return best.match;
}

namespace {

void add_grid_blocks(GridBlocks& blocks, int cols, int rows, int width, int height) {
    for (int r = 0; r + height <= rows; r += height) {
        for (int c = 0; c + width <= cols; c += width) {
            blocks.push_back({
                .col = static_cast<uint8_t>(c),
                .row = static_cast<uint8_t>(r),
                .cols = static_cast<uint8_t>(width),
                .rows = static_cast<uint8_t>(height),
            });
        }
    }
}

} // namespace

GridBlocks aligned_grid_blocks(int const cols, int const rows, bool const halves) {
    GridBlocks blocks;
    for (int side = 1; side <= 16; side *= 2) {
        if (halves && side >= 2) {
            add_grid_blocks(blocks, cols, rows, side, side / 2);
            add_grid_blocks(blocks, cols, rows, side / 2, side);
        }
        add_grid_blocks(blocks, cols, rows, side, side);
    }
    return blocks;
}

GridBlocks partition_grid_blocks(int const cols, int const rows) {
    GridBlocks blocks = aligned_grid_blocks(cols, rows, false);
    for (int const side : {4, 8}) {
        add_grid_blocks(blocks, cols, rows, side, side / 2);
        add_grid_blocks(blocks, cols, rows, side / 2, side);
    }
    return blocks;
}

namespace {

// Each parent SAD is the sum of its four children at the same vector, as in SVT-AV1's
// svt_ext_eight_sad_calculation_32x32_64x64_c, in raster order at each size.
// 4096 differences of 65535 fit uint32_t. Alternate rows share one positive weight, applied
// only to the winners.
template<bool rectangles>
struct SquareSearch {
    static constexpr size_t squares = 64 + 16 + 4 + 1;
    static constexpr size_t count = squares + (rectangles ? 16 + 4 : 0);
    std::array<uint32_t, count> costs{};
    std::array<FullpelMv, count> vectors{};

    template<size_t Side>
    static auto parent_sads(uint32_t const* grid) {
        constexpr size_t half = Side / 2;
        std::array<uint32_t, half * half> parent{};
        for (size_t r = 0; r < half; ++r) {
            for (size_t c = 0; c < half; ++c) {
                size_t const i = 2 * ((r * Side) + c);
                parent[(r * half) + c] =
                    grid[i] + grid[i + 1] + grid[i + Side] + grid[i + Side + 1];
            }
        }
        return parent;
    }

    template<size_t Side, size_t Offset = 0>
    void update(FullpelMv const mv, uint32_t const* grid) {
        static_assert(Offset + (Side * Side) <= count);
        for (size_t i = 0; i < Side * Side; ++i) {
            if (grid[i] < costs[Offset + i]) {
                costs[Offset + i] = grid[i];
                vectors[Offset + i] = mv;
            }
        }
    }

    template<size_t Side, size_t Offset = 0>
    void consider(FullpelMv const mv, uint32_t const* grid) {
        update<Side, Offset>(mv, grid);
        if constexpr (rectangles && (Side == 4 || Side == 2)) {
            // Pair adjacent children at this vector before taking minima. The first
            // half holds wide blocks and the second tall ones, as in partition_grid_blocks.
            constexpr size_t pairs = Side * Side / 2;
            std::array<uint32_t, 2 * pairs> halves{};
            for (size_t i = 0; i < pairs; ++i) {
                size_t const top = ((i / Side) * 2 * Side) + (i % Side);
                halves[i] = grid[2 * i] + grid[(2 * i) + 1];
                halves[pairs + i] = grid[top] + grid[top + Side];
            }
            update<Side, squares + (Side == 4 ? 0 : 16)>(mv, halves.data());
        }
        if constexpr (Side > 1) {
            auto const parent = parent_sads<Side>(grid);
            consider<Side / 2, Offset + (Side * Side)>(mv, parent.data());
        }
    }
};

// Summed-area table of a grid of cell SADs: sums[(r * (cols + 1)) + c] is the sum of the cells
// above and left of (r, c).
constexpr int grid_sum_side = (sad_grid_max_side / 8) + 1;

struct GridSums {
    std::array<uint32_t, static_cast<size_t>(grid_sum_side) * grid_sum_side> sums{};
    ptrdiff_t stride = 0;

    void build(std::span<uint32_t const> cells, int cols, int rows) {
        stride = cols + 1;
        std::fill_n(sums.begin(), stride, 0U);
        size_t cell = 0;
        for (int r = 0; r < rows; ++r) {
            uint32_t row_sum = 0;
            uint32_t* const out = sums.data() + ((r + 1) * stride);
            uint32_t const* const above = out - stride;
            out[0] = 0;
            for (int c = 0; c < cols; ++c) {
                row_sum += cells[cell++];
                out[c + 1] = above[c + 1] + row_sum;
            }
        }
    }

    [[nodiscard]] uint32_t block(GridBlock const b) const {
        auto const at = [&](int r, int c) {
            return sums[static_cast<size_t>((r * stride) + c)];
        };
        int const r1 = b.row + b.rows;
        int const c1 = b.col + b.cols;
        return at(r1, c1) - at(b.row, c1) - at(r1, b.col) + at(b.row, b.col);
    }
};

template<bool rectangles>
GridMatches search_grid(
    SearchBlock const area,
    SearchPlane const ref,
    FullpelPlan const& plan,
    std::span<GridBlock const> const blocks,
    MotionSearchKernels const& kernels
) {
    int const cols = area.source.width / 8;
    int const rows = area.source.height / 8;
    bool const alternate = plan.rows == SadRows::Alternate;
    int const cell_rows = alternate ? 4 : 8;
    int const row_step = alternate ? 2 : 1;
    MotionCost const row_weight = alternate ? 2 : 1;
    ConstPlaneView const source(
        area.source.data,
        area.source.stride * row_step,
        area.source.width,
        area.source.height / row_step
    );
    FullpelBounds const bounds =
        fullpel_bounds(ref, area.x, area.y, area.source.width, area.source.height);

    GridMatches best(blocks.size(), FullpelMatch{.mv = {}, .cost = UINT64_MAX});
    // One grid per horizontal position. Written by the kernel before it is read.
    constexpr auto cell_slots =
        static_cast<size_t>(sad_grid_row_max_positions) * static_cast<size_t>(sad_grid_max_cells);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<uint32_t, cell_slots> cells;
    GridSums sums;
    static GridBlocks const aligned = aligned_grid_blocks(8, 8, false);
    bool const full = cols == 8 && rows == 8;
    bool const squares = rectangles || (full && std::ranges::equal(blocks, aligned));
    bool const only_16 = full && std::ranges::equal(blocks, std::span(aligned).subspan(64, 16));
    SquareSearch<rectangles> search{};
    search.costs.fill(UINT32_MAX);
    bool any = false;
    int const cell_count = cols * rows;
    auto const consider = [&](FullpelMv const mv, std::span<uint32_t const> grid) {
        any = true;
        if (squares) {
            search.template consider<8>(mv, grid.data());
            return;
        }
        if (only_16) {
            auto const parent = SquareSearch<false>::parent_sads<8>(grid.data());
            search.template update<4>(mv, parent.data());
            return;
        }
        sums.build(grid, cols, rows);
        for (size_t i = 0; i < blocks.size(); ++i) {
            MotionCost const cost = MotionCost{sums.block(blocks[i])} * row_weight;
            if (cost < best[i].cost) {
                best[i] = {.mv = mv, .cost = cost};
            }
        }
    };
    // `n` candidates starting at `col` are inside the clipped window, so the reference from the
    // leftmost through the rightmost block's last sample stays inside the padded plane. The
    // view is exactly that wide: the kernel must not read a sample past it.
    auto const score_run = [&](int32_t row, int32_t col, int n) {
        ConstPlaneView const candidate = padded_region(
            ref,
            area.x + col,
            area.y + row,
            area.source.width + n - 1,
            area.source.height
        );
        ConstPlaneView const wide(
            candidate.data,
            candidate.stride * row_step,
            candidate.width,
            candidate.height / row_step
        );
        kernels.sad_grid_row(source, wide, cell_rows, n, cells);
        for (int p = 0; p < n; ++p) {
            consider(
                {.row = row, .col = col + p},
                std::span(
                    cells.data() + (static_cast<size_t>(p) * static_cast<size_t>(cell_count)),
                    static_cast<size_t>(cell_count)
                )
            );
        }
    };
    WindowScan scan;
    for (SearchWindow const& window : plan.windows) {
        scan.scan(clip_window(window, bounds), [&](int32_t row, int32_t col, int32_t end) {
            while (col < end) {
                int const n = std::min(end - col, sad_grid_row_max_positions);
                score_run(row, col, n);
                col += n;
            }
        });
    }
    if (!any) {
        FullpelMv const centre = clamp_to(bounds, plan.windows.front().centre);
        score_run(centre.row, centre.col, 1);
    }
    if (squares || only_16) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            best[i] = {.mv = search.vectors[i], .cost = search.costs[i] * row_weight};
        }
    }
    return best;
}

} // namespace

GridMatches multi_size_search(
    SearchBlock const area,
    SearchPlane const ref,
    FullpelPlan const& plan,
    std::span<GridBlock const> const blocks,
    MotionSearchKernels const& kernels
) {
    if (blocks.size() == SquareSearch<true>::count && area.source.width == 64
        && area.source.height == 64) {
        static GridBlocks const partition = partition_grid_blocks(8, 8);
        if (std::ranges::equal(blocks, partition)) {
            return search_grid<true>(area, ref, plan, blocks, kernels);
        }
    }
    return search_grid<false>(area, ref, plan, blocks, kernels);
}

MotionPyramid MotionPyramid::create(
    int const width,
    int const height,
    int const levels,
    int const border
) {
    MotionPyramid pyramid;
    pyramid.levels_ = levels;
    for (int level = 1; level < levels; ++level) {
        Level& data = pyramid.levels_data_[static_cast<size_t>(level - 1)];
        data.width = width >> level;
        data.height = height >> level;
        data.border = std::max(border >> level, 32);
        std::optional<ZeroedPages> pages = ZeroedPages::allocate(
            static_cast<size_t>(data.stride())
            * static_cast<size_t>(data.height + (2 * data.border)) * sizeof(Sample)
        );
        if (!pages) {
            // As a failed vector allocation would.
            std::abort();
        }
        data.pages = std::move(*pages);
        if (level == levels - 1) {
            std::optional<ZeroedPages> sums = ZeroedPages::allocate(
                (static_cast<size_t>(data.stride())
                 * static_cast<size_t>(data.height + (2 * data.border)) * sizeof(uint16_t))
                + (16 * sizeof(uint16_t))
            );
            if (!sums) {
                std::abort();
            }
            data.sums = std::move(*sums);
        }
    }
    return pyramid;
}

namespace {

// Copies the edge samples of the `width` x `height` area at `border`, `border` of `padded`
// outward, as `extend_borders` does: left and right first, then whole rows up and down.
void extend_plane(PlaneView const padded, int const border) {
    int const width = padded.width - (2 * border);
    int const height = padded.height - (2 * border);
    for (int r = border; r < border + height; ++r) {
        Sample* const row = padded.data + (r * padded.stride);
        std::fill_n(row, border, row[border]);
        std::fill_n(row + border + width, border, row[border + width - 1]);
    }
    Sample const* const first = padded.data + (border * padded.stride);
    Sample const* const last = padded.data + ((border + height - 1) * padded.stride);
    for (int r = 0; r < border; ++r) {
        std::copy_n(first, padded.width, padded.data + (r * padded.stride));
        std::copy_n(last, padded.width, padded.data + ((border + height + r) * padded.stride));
    }
}

// The sum of the 4x4 samples at every position of `padded` that has them all, at its stride.
// Sixteen samples of twelve bits fit sixteen bits.
void sum_cells(ConstPlaneView const padded, uint16_t* const sums) {
    constexpr int side = cell_sum_side;
    int const width = padded.width - side + 1;
    for (int y = 0; y + side <= padded.height; ++y) {
        uint16_t* const out = sums + (y * padded.stride);
        std::fill_n(out, width, uint16_t{0});
        for (int dy = 0; dy < side; ++dy) {
            Sample const* const row = padded.data + ((y + dy) * padded.stride);
            for (int x = 0; x < width; ++x) {
                out[x] =
                    static_cast<uint16_t>(out[x] + row[x] + row[x + 1] + row[x + 2] + row[x + 3]);
            }
        }
    }
}

} // namespace

void MotionPyramid::build(ConstPlaneView const luma, MotionSearchKernels const& kernels) {
    ConstPlaneView above = luma;
    for (int level = 1; level < levels_; ++level) {
        Level const& data = levels_data_[static_cast<size_t>(level - 1)];
        PlaneView const padded(
            data.samples(),
            data.stride(),
            data.width + (2 * data.border),
            data.height + (2 * data.border)
        );
        PlaneView const coded = padded.subview(data.border, data.border, data.width, data.height);
        kernels.downsample_2x2(above, coded);
        extend_plane(padded, data.border);
        if (data.sums.data() != nullptr) {
            sum_cells(padded, data.cell_sums());
        }
        above = coded;
    }
}

std::inplace_vector<SearchPlane, max_pyramid_levels> MotionPyramid::planes(
    SearchPlane const full
) const {
    std::inplace_vector<SearchPlane, max_pyramid_levels> out{full};
    for (int level = 1; level < levels_; ++level) {
        Level const& data = levels_data_[static_cast<size_t>(level - 1)];
        out.push_back({
            .padded = ConstPlaneView(
                data.samples(),
                data.stride(),
                data.width + (2 * data.border),
                data.height + (2 * data.border)
            ),
            .border_x = data.border,
            .border_y = data.border,
            .cell_sums = data.cell_sums(),
        });
    }
    return out;
}

namespace {

// The `keep` best distinct vectors seen so far, least cost first; an equal cost goes after the
// vectors already kept.
class KeptMatches {
  public:
    explicit KeptMatches(int keep)
        : keep_(static_cast<size_t>(keep)) {}

    void offer(FullpelMatch const& candidate) {
        if (matches_.size() == keep_ && candidate.cost >= matches_.back().cost) {
            return;
        }
        for (FullpelMatch const& kept : matches_) {
            if (kept.mv == candidate.mv) {
                return;
            }
        }
        auto const at = std::ranges::upper_bound(matches_, candidate.cost, {}, &FullpelMatch::cost);
        if (std::cmp_greater_equal(at - matches_.begin(), keep_)) {
            return;
        }
        if (matches_.size() == keep_) {
            matches_.pop_back();
        }
        matches_.insert(at, candidate);
    }

    [[nodiscard]] HierarchicalMatches const& matches() const {
        return matches_;
    }

    // An offer of this cost or more changes nothing.
    [[nodiscard]] MotionCost limit() const {
        return matches_.size() == keep_ ? matches_.back().cost : ~MotionCost{0};
    }

  private:
    size_t keep_;
    HierarchicalMatches matches_;
};

// A lower bound of the SAD of a 16x16 block from sums of its sixteen 4x4 cells. Over one cell
// the sum of |a - b| is at least |sum a - sum b| (the triangle inequality), and the SAD is the
// sum over the cells. A vector whose bound reaches the cost of the last kept vector has a SAD
// that reaches it too, and `KeptMatches::offer` would have refused it.
struct CellBound {
    static constexpr int span = 16;

    std::array<uint16_t, static_cast<size_t>(bound_cells) * bound_cells> source{};
    // The reference's sums, and the block's position in them for the zero vector.
    ConstPlaneView sums;
    int x = 0;
    int y = 0;
    // A SAD of this much or more cannot be kept: enough vectors of the scan are known to cost
    // less.
    MotionCost known = ~MotionCost{0};

    CellBound(SearchBlock const& block, SearchPlane const& ref)
        : sums(ref.cell_sums, ref.padded.stride, ref.padded.width + span, ref.padded.height)
        , x(block.x + ref.border_x)
        , y(block.y + ref.border_y) {
        for (int cy = 0; cy < bound_cells; ++cy) {
            for (int cx = 0; cx < bound_cells; ++cx) {
                uint32_t sum = 0;
                for (int dy = 0; dy < cell_sum_side; ++dy) {
                    std::span<Sample const> const row = block.source.row((cy * cell_sum_side) + dy);
                    for (int dx = 0; dx < cell_sum_side; ++dx) {
                        int const column = (cx * cell_sum_side) + dx;
                        sum += row[static_cast<size_t>(column)];
                    }
                }
                int const cell = (cy * bound_cells) + cx;
                source[static_cast<size_t>(cell)] = static_cast<uint16_t>(sum);
            }
        }
    }

    // The bounds of the first `count` of the sixteen vectors of one row from (`row`, `col`),
    // and a bit for each that is below `limit`. Those past the end of a row of the plane are
    // read from the next row, and mean nothing.
    [[nodiscard]] uint32_t measure(
        MotionSearchKernels const& kernels,
        int32_t const row,
        int32_t const col,
        int const count,
        MotionCost const limit,
        std::span<uint16_t, span> const bounds
    ) const {
        constexpr int reach = (bound_cells - 1) * cell_sum_side;
        uint32_t const below = kernels.cell_bounds(
            sums.subview(x + col, y + row, span + reach, reach + 1),
            source,
            static_cast<uint32_t>(std::min<MotionCost>(limit, 0x10000)),
            bounds
        );
        return below & ((1U << static_cast<unsigned>(count)) - 1U);
    }
};

[[nodiscard]] bool has_cell_bound(SearchBlock const& block, SearchPlane const& ref, SadRows rows) {
    return ref.cell_sums != nullptr && rows == SadRows::All && block.source.width == 16
           && block.source.height == 16;
}

// The vectors of one row whose bound allows them a place among the kept, scored one at a time
// where they are few.
void score_bounded_row(
    FullpelEvaluator const& evaluate,
    CellBound const& bound,
    KeptMatches& kept,
    int32_t const row,
    int32_t col,
    int32_t const end
) {
    constexpr int span = CellBound::span;
    // Above this many, one kernel call for all sixteen costs less than a SAD each.
    constexpr int single_limit = 8;
    SearchBlock const& block = evaluate.block;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<uint16_t, span> bounds;
    for (; col < end; col += span) {
        int const n = std::min(end - col, span);
        uint32_t open = bound.measure(
            evaluate.kernels,
            row,
            col,
            n,
            std::min(bound.known, kept.limit()),
            bounds
        );
        if (n == span && std::popcount(open) > single_limit) {
            ConstPlaneView const ref =
                padded_region(evaluate.ref, block.x + col, block.y + row, 31, span);
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
            [[gnu::uninitialized]] std::array<uint32_t, span> sads;
            evaluate.kernels.sad_row_16(block.source, ref, sads);
            for (int p = 0; p < span; ++p) {
                kept.offer({
                    .mv = {.row = row, .col = col + p},
                    .cost = sads[static_cast<size_t>(p)],
                });
            }
            continue;
        }
        for (; open != 0; open &= open - 1) {
            int const p = std::countr_zero(open);
            if (bounds[static_cast<size_t>(p)] < kept.limit()) {
                kept.offer(evaluate({.row = row, .col = col + p}));
            }
        }
    }
}

// The cost enough vectors of `window` are known to stay under: the SADs of the `keep` vectors
// of least bound. Every vector of the window is scored or was scored for an earlier window, so
// a SAD above the largest of these is not among the `keep` least.
[[nodiscard]] MotionCost probe_window(
    FullpelEvaluator const& evaluate,
    CellBound const& bound,
    ClippedWindow const window,
    int const keep
) {
    constexpr int span = CellBound::span;
    KeptMatches likely(keep);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<uint16_t, span> bounds;
    for (int32_t row = window.top; row <= window.bottom; ++row) {
        for (int32_t col = window.left; col <= window.right; col += span) {
            int const n = std::min(window.right + 1 - col, span);
            uint32_t low = bound.measure(evaluate.kernels, row, col, n, likely.limit(), bounds);
            for (; low != 0; low &= low - 1) {
                int const p = std::countr_zero(low);
                likely.offer({
                    .mv = {.row = row, .col = col + p},
                    .cost = bounds[static_cast<size_t>(p)],
                });
            }
        }
    }
    if (std::cmp_less(likely.matches().size(), keep)) {
        return ~MotionCost{0};
    }
    MotionCost worst = 0;
    for (FullpelMatch const& probe : likely.matches()) {
        worst = std::max(worst, evaluate(probe.mv).cost);
    }
    return worst + 1;
}

// Score adjacent positions together as in svt_sad_loop_kernel. Each grid
// covers the whole block, so its cell sum is the hierarchical SAD.
void score_row(
    FullpelEvaluator const& evaluate,
    KeptMatches& kept,
    int32_t row,
    int32_t col,
    int32_t end
) {
    SearchBlock const& block = evaluate.block;
    int const width = block.source.width;
    int const height = block.source.height;
    if (evaluate.rows == SadRows::All && width == 16 && height <= 16) {
        while (end - col >= 16) {
            ConstPlaneView const ref =
                padded_region(evaluate.ref, block.x + col, block.y + row, 31, height);
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
            [[gnu::uninitialized]] std::array<uint32_t, 16> sads;
            evaluate.kernels.sad_row_16(block.source, ref, sads);
            for (uint32_t const cost : sads) {
                kept.offer({.mv = {.row = row, .col = col}, .cost = cost});
                ++col;
            }
        }
    }
    constexpr int side = 64;
    if (evaluate.rows == SadRows::All && width <= side && height <= side && width % 8 == 0
        && height % 8 == 0) {
        constexpr int slots = sad_grid_row_max_positions * (side / 8) * (side / 8);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<uint32_t, slots> cells;
        int const count = (width / 8) * (height / 8);
        while (end - col >= 2) {
            int const n = std::min(end - col, sad_grid_row_max_positions);
            ConstPlaneView const ref =
                padded_region(evaluate.ref, block.x + col, block.y + row, width + n - 1, height);
            evaluate.kernels.sad_grid_row(block.source, ref, 8, n, cells);
            uint32_t const* grid = cells.data();
            for (int p = 0; p < n; ++p) {
                uint32_t const sad = std::accumulate(grid, grid + count, 0U);
                kept.offer({.mv = {.row = row, .col = col + p}, .cost = sad});
                grid += count;
            }
            col += n;
        }
    }
    for (; col < end; ++col) {
        kept.offer(evaluate({.row = row, .col = col}));
    }
}

// A level-0 vector at `level`, rounded to the nearest sample (half up).
FullpelMv scale_down(FullpelMv const v, int const level) {
    if (level == 0) {
        return v;
    }
    int32_t const half = int32_t{1} << (level - 1);
    return {.row = (v.row + half) >> level, .col = (v.col + half) >> level};
}

} // namespace

HierarchicalMatches hierarchical_search(
    SearchRect const area,
    std::span<SearchPlane const> const source,
    std::span<SearchPlane const> const references,
    HierarchicalPlan const& plan,
    MotionSearchKernels const& kernels
) {
    int const coarsest = static_cast<int>(plan.radii.size()) - 1;
    HierarchicalMatches centres;
    for (int level = coarsest; level >= 0; --level) {
        SearchPlane const src = source[static_cast<size_t>(level)];
        SearchPlane const ref = references[static_cast<size_t>(level)];
        int const x = area.x >> level;
        int const y = area.y >> level;
        SearchBlock const block{
            .source = padded_region(src, x, y, area.width >> level, area.height >> level),
            .x = x,
            .y = y,
        };
        FullpelBounds const bounds =
            fullpel_bounds(ref, x, y, block.source.width, block.source.height);
        FullpelEvaluator const evaluate{
            .block = block,
            .ref = ref,
            .rows = plan.rows,
            .mv_cost = no_rate,
            .kernels = kernels,
        };
        SearchRadius const radius = plan.radii[static_cast<size_t>(coarsest - level)];
        KeptMatches kept(plan.keep);
        WindowScan scan;
        // The widest windows are the coarsest level's.
        std::optional<CellBound> bound;
        if (level == coarsest && has_cell_bound(block, ref, plan.rows)) {
            bound.emplace(block, ref);
        }
        auto const search_around = [&](FullpelMv const centre) {
            ClippedWindow const window = clip_window({.centre = centre, .radius = radius}, bounds);
            if (window.left > window.right || window.top > window.bottom) {
                kept.offer(evaluate(clamp_to(bounds, centre)));
                return;
            }
            if (bound) {
                bound->known =
                    std::min(bound->known, probe_window(evaluate, *bound, window, plan.keep));
            }
            scan.scan(window, [&](int32_t row, int32_t col, int32_t end) {
                if (bound) {
                    score_bounded_row(evaluate, *bound, kept, row, col, end);
                } else {
                    score_row(evaluate, kept, row, col, end);
                }
            });
        };
        if (level == coarsest) {
            for (FullpelMv const seed : plan.seeds) {
                search_around(scale_down(seed, level));
            }
        } else {
            for (FullpelMatch const& above : centres) {
                search_around({.row = above.mv.row * 2, .col = above.mv.col * 2});
            }
        }
        centres = kept.matches();
    }
    return centres;
}

FullpelMatch pattern_search(
    SearchBlock const block,
    SearchPlane const ref,
    PatternPlan const& plan,
    MvCostFn const mv_cost,
    MotionSearchKernels const& kernels
) {
    FullpelBounds const bounds =
        fullpel_bounds(ref, block.x, block.y, block.source.width, block.source.height);
    FullpelEvaluator const evaluate{
        .block = block,
        .ref = ref,
        .rows = plan.rows,
        .mv_cost = mv_cost,
        .kernels = kernels,
    };
    Best<FullpelMatch> best;
    for (FullpelMv const start : plan.starts) {
        best.offer(evaluate(clamp_to(bounds, start)));
    }
    for (int const step : plan.steps) {
        for (int move = 0; move < plan.max_moves; ++move) {
            FullpelMv const centre = best.match.mv;
            bool moved = false;
            for (FullpelMv const offset : plan.pattern) {
                FullpelMv const mv{
                    .row = centre.row + (step * offset.row),
                    .col = centre.col + (step * offset.col),
                };
                if (bounds.contains(mv)) {
                    moved = best.offer(evaluate(mv)) || moved;
                }
            }
            if (!moved) {
                break;
            }
        }
    }
    return best.match;
}

namespace {

// Kernels are chosen from the whole block's size, so tiling does not change the prediction.
constexpr int motion_tile_side = 64;
// The candidates of a refinement step that lie in one column are predicted from one horizontal
// pass. Their first rows are at most this many rows apart, or they take a pass of their own.
constexpr int shared_pass_rows = 1;
constexpr int motion_tile_rows = motion_tile_side + inter_extra_rows + shared_pass_rows;
// The candidates scored together: a pattern's vectors around one centre.
constexpr size_t subpel_batch = 16;
// Vectors remembered at a step. One forgotten is scored again and cannot change the result.
constexpr size_t subpel_memory = 32;

// The horizontal pass writes every intermediate sample read by the vertical pass.
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
struct SubpelScratch {
    std::array<InterIntermediate, static_cast<size_t>(motion_tile_rows) * motion_tile_side>
        intermediate;
};

// NOLINTEND(cppcoreguidelines-pro-type-member-init)

// Where the prediction of a vector reads: the sample its first tap pair straddles and the
// filter phases.
struct SubpelPosition {
    int x0 = 0;
    int y0 = 0;
    int phase_x = 0;
    int phase_y = 0;

    [[nodiscard]] bool same_column(SubpelPosition const& other) const {
        return x0 == other.x0 && phase_x == other.phase_x;
    }

    [[nodiscard]] bool full_sample() const {
        return phase_x == 0 && phase_y == 0;
    }
};

// Distortions of the predictions of `block` from `ref` (7.13.3.18 with the single rounding),
// in `metric`.
struct SubpelEvaluator {
    SubpelScratch& scratch;
    SearchBlock block;
    SearchPlane ref;
    InterpFilter filter{};
    SubpelMetric metric{};
    BitDepth depth = BitDepth::Ten;
    MotionSearchKernels const& kernels;

    [[nodiscard]] SubpelPosition position(Mv const mv) const {
        constexpr int phase_shift = scale_subpel_bits - subpel_bits;
        InterPosition const at =
            inter_position(block.x, block.y, mv, MvUnit::EighthLuma, PlaneSubsampling{});
        return {
            .x0 = at.x >> scale_subpel_bits,
            .y0 = at.y >> scale_subpel_bits,
            .phase_x = (at.x >> phase_shift) & (subpel_phases - 1),
            .phase_y = (at.y >> phase_shift) & (subpel_phases - 1),
        };
    }

    [[nodiscard]] MotionCost compare(
        ConstPlaneView const original,
        ConstPlaneView const pred
    ) const {
        return metric == SubpelMetric::Sad ? MotionCost{kernels.sad(original, pred)}
                                           : static_cast<MotionCost>(kernels.sse(original, pred));
    }

    // A vector of whole samples predicts the reference's own samples: both passes filter with
    // the one tap of 128, which the two roundings undo.
    [[nodiscard]] MotionCost full_sample(SubpelPosition const at) const {
        int const width = block.source.width;
        int const height = block.source.height;
        return compare(block.source, padded_region(ref, at.x0, at.y0, width, height));
    }

    // At horizontal phase zero the only tap is 128. The first rounding leaves
    // an exact scale of 16 at 8 and 10 bits, or 4 at 12 bits.
    void scale_column(ConstPlaneView const src, InterIntermediateView const im) const {
        int const shift = filter_bits - inter_rounding(depth, false).round0;
        for (int r = 0; r < im.height; ++r) {
            Sample const* const in = src.data + (r * src.stride);
            InterIntermediate* const out = im.data + (r * im.stride);
            for (int c = 0; c < im.width; ++c) {
                out[c] = static_cast<InterIntermediate>(in[c] << shift);
            }
        }
    }

    // Members lie in one column and start at most `shared_pass_rows` below `top`.
    void column(
        std::span<SubpelPosition const> const positions,
        std::span<uint8_t const> const members,
        int const top,
        int const spread,
        std::span<MotionCost> const totals
    ) const {
        constexpr int lead = (subpel_taps / 2) - 1;
        int const width = block.source.width;
        int const height = block.source.height;
        SubpelPosition const& first = positions[members.front()];
        SubpelKernel const kernel_x = subpel_kernel(filter, width, first.phase_x);
        for (int ty = 0; ty < height; ty += motion_tile_side) {
            int const th = std::min(motion_tile_side, height - ty);
            for (int tx = 0; tx < width; tx += motion_tile_side) {
                int const tw = std::min(motion_tile_side, width - tx);
                int const rows = th + inter_extra_rows + spread;
                ConstPlaneView const src = padded_region(
                    ref,
                    first.x0 + tx - lead,
                    top + ty - lead,
                    tw + subpel_taps - 1,
                    rows
                );
                InterIntermediateView const im(scratch.intermediate.data(), tw, tw, rows);
                if (first.phase_x == 0) {
                    scale_column(src.subview(lead, 0, tw, rows), im);
                } else {
                    kernels.convolve_horizontal(src, kernel_x, im, depth);
                }
                ConstPlaneView const original = block.source.subview(tx, ty, tw, th);
                for (uint8_t const member : members) {
                    SubpelPosition const& at = positions[member];
                    totals[member] += kernels.convolve_vertical_distortion(
                        ConstInterIntermediateView(im)
                            .subview(0, at.y0 - top, tw, th + inter_extra_rows),
                        subpel_kernel(filter, height, at.phase_y),
                        original,
                        depth,
                        metric
                    );
                }
            }
        }
    }

    void distortions(std::span<Mv const> const mvs, std::span<MotionCost> const out) const {
        std::array<SubpelPosition, subpel_batch> positions{};
        std::array<bool, subpel_batch> done{};
        for (size_t i = 0; i < mvs.size(); ++i) {
            positions[i] = position(mvs[i]);
            out[i] = 0;
        }
        for (size_t i = 0; i < mvs.size(); ++i) {
            if (done[i]) {
                continue;
            }
            if (positions[i].full_sample()) {
                out[i] = full_sample(positions[i]);
                continue;
            }
            // No other vector in this column starts above `top` by more than the spread.
            int top = positions[i].y0;
            for (size_t j = i + 1; j < mvs.size(); ++j) {
                if (!done[j] && !positions[j].full_sample()
                    && positions[j].same_column(positions[i])) {
                    top = std::min(top, positions[j].y0);
                }
            }
            top = std::max(top, positions[i].y0 - shared_pass_rows);
            std::inplace_vector<uint8_t, subpel_batch> members;
            int spread = 0;
            for (size_t j = i; j < mvs.size(); ++j) {
                SubpelPosition const& at = positions[j];
                if (!done[j] && !at.full_sample() && at.same_column(positions[i]) && at.y0 >= top
                    && at.y0 - top <= shared_pass_rows) {
                    members.push_back(static_cast<uint8_t>(j));
                    spread = std::max(spread, at.y0 - top);
                    done[j] = true;
                }
            }
            column(std::span{positions}.first(mvs.size()), members, top, spread, out);
        }
    }
};

// The candidates of a search, scored a batch at a time and offered in the order named.
struct SubpelSearch {
    SubpelEvaluator const& evaluator;
    MvCostsFn mv_costs;
    SubpelMemo* memo;
    FullpelBounds bounds;
    Best<SubpelMatch> best{};
    std::inplace_vector<Mv, subpel_batch> batch;
    std::inplace_vector<Mv, subpel_memory> scored;
    bool moved = false;

    // A step starts from its centre. The vectors of the steps before lie on a coarser grid
    // around it, so none of them comes up again.
    void start_step() {
        scored.clear();
        scored.push_back(best.match.mv);
    }

    // A vector scored before cannot win now: the best costs no more than it, and ties go to
    // the first.
    void add(Mv const mv) {
        if (std::ranges::contains(scored, mv)) {
            return;
        }
        batch.push_back(mv);
        if (batch.size() == subpel_batch) {
            score();
        }
    }

    void score() {
        std::array<MotionCost, subpel_batch> costs{};
        offer(batch, costs);
        for (Mv const mv : batch) {
            if (scored.size() < subpel_memory) {
                scored.push_back(mv);
            }
        }
        batch.clear();
    }

    void distortions(std::span<Mv const> mvs, std::span<MotionCost> costs) const {
        if (memo == nullptr || mvs.size() != square_pattern.size()) {
            evaluator.distortions(mvs, costs);
            return;
        }
        for (SubpelStep const& step : *memo) {
            if (std::ranges::equal(step.mvs, mvs)) {
                std::ranges::copy(step.distortion, costs.begin());
                return;
            }
        }
        evaluator.distortions(mvs, costs);
        if (memo->size() < SubpelMemo::capacity()) {
            SubpelStep& step = memo->emplace_back();
            std::ranges::copy(mvs, step.mvs.begin());
            std::ranges::copy(costs, step.distortion.begin());
        }
    }

    // Offers `mvs` in order; `costs[i]` is the cost of `mvs[i]`.
    void offer(std::span<Mv const> const mvs, std::span<MotionCost> const costs) {
        if (mvs.empty()) {
            return;
        }
        std::array<MotionCost, subpel_batch> distortion{};
        distortions(mvs, std::span{distortion}.first(mvs.size()));
        mv_costs(mvs, costs.first(mvs.size()));
        for (size_t i = 0; i < mvs.size(); ++i) {
            costs[i] += distortion[i];
            bool const better =
                best.offer({.mv = mvs[i], .cost = costs[i], .distortion = distortion[i]});
            moved = moved || better;
        }
    }

    // Offers the vectors of `mvs` inside the bounds, in order. A vector outside costs the
    // most, as svt_check_better has it.
    template<size_t N>
    std::array<MotionCost, N> offer_inside(std::array<Mv, N> const& mvs) {
        std::array<MotionCost, N> costs{};
        costs.fill(std::numeric_limits<MotionCost>::max());
        std::inplace_vector<Mv, N> inside;
        std::inplace_vector<uint8_t, N> index;
        for (size_t i = 0; i < N; ++i) {
            if (bounds.contains(mvs[i])) {
                inside.push_back(mvs[i]);
                index.push_back(static_cast<uint8_t>(i));
            }
        }
        std::array<MotionCost, N> scored_costs{};
        offer(inside, scored_costs);
        for (size_t i = 0; i < inside.size(); ++i) {
            costs[index[i]] = scored_costs[i];
        }
        return costs;
    }

    void pattern_step(std::span<FullpelMv const> const pattern, int const step, int const moves) {
        start_step();
        for (int move = 0; move < moves; ++move) {
            Mv const centre = best.match.mv;
            moved = false;
            for (FullpelMv const offset : pattern) {
                Mv const mv{
                    .row = centre.row + (step * offset.row),
                    .col = centre.col + (step * offset.col),
                };
                if (bounds.contains(mv)) {
                    add(mv);
                }
            }
            score();
            if (!moved) {
                break;
            }
        }
    }

    // `SubpelShape::Tree` around the best: svt_first_level_check, then
    // svt_second_level_check_v2 where `second` asks for it.
    void tree_step(int const step, bool const second) {
        Mv const centre = best.match.mv;
        std::array<MotionCost, 4> const side = offer_inside(
            std::array{
                Mv{.row = centre.row, .col = centre.col - step},
                Mv{.row = centre.row, .col = centre.col + step},
                Mv{.row = centre.row - step, .col = centre.col},
                Mv{.row = centre.row + step, .col = centre.col},
            }
        );
        Mv diagonal{
            .row = side[2] <= side[3] ? -step : step,
            .col = side[0] <= side[1] ? -step : step,
        };
        offer_inside<1>({{{.row = centre.row + diagonal.row, .col = centre.col + diagonal.col}}});
        Mv const first = best.match.mv;
        if (!second || first == centre) {
            return;
        }
        // The corner did not win: search away from it.
        if (first.row == centre.row) {
            diagonal.row = -diagonal.row;
        } else if (first.col == centre.col) {
            diagonal.col = -diagonal.col;
        }
        MotionCost const before = best.match.cost;
        offer_inside(
            std::array{
                Mv{.row = first.row + diagonal.row, .col = first.col},
                Mv{.row = first.row, .col = first.col + diagonal.col},
            }
        );
        if (best.match.cost < before) {
            offer_inside<1>({{{.row = first.row + diagonal.row, .col = first.col + diagonal.col}}});
        }
    }
};

} // namespace

SubpelMatch subpel_search(
    SearchBlock const block,
    SearchPlane const ref,
    SubpelPlan const& plan,
    BitDepth const depth,
    MvCostsFn const mv_costs,
    MotionSearchKernels const& kernels
) {
    FullpelBounds const bounds =
        fullpel_bounds(ref, block.x, block.y, block.source.width, block.source.height);
    [[gnu::uninitialized]] SubpelScratch scratch; // NOLINT(cppcoreguidelines-pro-type-member-init)
    SubpelEvaluator const evaluator{
        .scratch = scratch,
        .block = block,
        .ref = ref,
        .filter = plan.filter,
        .metric = plan.metric,
        .depth = depth,
        .kernels = kernels,
    };
    SubpelSearch search{
        .evaluator = evaluator,
        .mv_costs = mv_costs,
        .memo = plan.memo,
        .bounds = bounds,
        .batch = {},
        .scored = {},
    };

    // Starts are clamped to the whole-sample bounds, which are multiples of every step down to
    // one sample, so lowering keeps them inside.
    for (Mv const start : plan.starts) {
        Mv const clamped{
            .row = std::clamp(start.row, bounds.min_row * 8, bounds.max_row * 8),
            .col = std::clamp(start.col, bounds.min_col * 8, bounds.max_col * 8),
        };
        search.add(lower_mv_precision(clamped, plan.precision));
    }
    search.score();
    if (plan.max_moves == 0) {
        return search.best.match;
    }
    int const finest = 1 << precision_shift(plan.precision);
    for (int step = 4; step >= finest; step /= 2) {
        if (plan.shape == SubpelShape::Tree) {
            search.tree_step(step, plan.max_moves > 1);
        } else {
            search.pattern_step(plan.pattern, step, plan.max_moves);
        }
    }
    return search.best.match;
}

SearchWindows default_search_windows(
    MotionPriorInputs const& inputs,
    MotionWindowSettings const& settings
) {
    SearchWindows windows;
    auto const add = [&](FullpelMv const centre, int radius) {
        if (radius < 0 || std::cmp_greater_equal(windows.size(), settings.max_windows)) {
            return;
        }
        for (SearchWindow const& window : windows) {
            if (window.centre == centre) {
                return;
            }
        }
        windows.push_back({.centre = centre, .radius = {.x = radius, .y = radius}});
    };
    for (FullpelMv const hint : inputs.hints) {
        add(hint, settings.hint_radius);
    }
    for (FullpelMatch const& coarse : inputs.coarse) {
        add(coarse.mv, settings.coarse_radius);
    }
    for (FullpelMv const predictor : inputs.predictors) {
        add(predictor, settings.predictor_radius);
    }
    add({}, settings.zero_radius);
    return windows;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
