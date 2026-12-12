// Properties of the motion search (encoder only, so no oracle), at 8 and 10 bits:
//
// - A planted translation is found exactly: whole-sample by the window, multi-size,
//   hierarchical and pattern searches, and 1/2, 1/4 and 1/8 sample by the sub-sample search,
//   in the middle of the picture, at its edges and corners, and with vectors that point outside
//   the reference. Sources are built with clipped coordinates and with `predict_inter` on the
//   coded plane, never from the padded plane the search reads.
// - The sub-sample search's distortion equals the SAD/SSE of `predict_inter` at the vector it
//   returns, so its prediction is the 7.13.3.18 prediction, near edges too.
// - The multi-size search equals one window search per block.
// - A wider window never returns a higher cost; a pattern search never costs more than its
//   best start; every result lies inside the bounds.
// - Results do not depend on call order or on the number of threads.
//
// With NYAV2_MOTION_BENCH set in the environment, it also prints a micro-benchmark per block
// size.

#include "Common/mv.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Inter/convolve.hpp"
#include "Inter/motion_search.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <print>
#include <random>
#include <span>
#include <thread>
#include <vector>

// Vectors are signed; their shifts are floor, as in the library.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::FullpelMatch;
using nyav2::FullpelMv;
using nyav2::MotionCost;
using nyav2::Mv;
using nyav2::MvPrecision;
using nyav2::Picture;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::SearchBlock;
using nyav2::SearchPlane;
using nyav2::SearchRadius;
using nyav2::SearchWindow;

constexpr nyav2::MotionSearchKernels const& kernels = nyav2::scalar_motion_search_kernels;
constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};
constexpr int test_border = 64;

MotionCost zero_rate(Mv /*mv*/) {
    return 0;
}

// A rate that grows with the vector's length, small next to any SAD of a mismatch.
MotionCost length_rate(Mv const mv) {
    return static_cast<MotionCost>(std::abs(mv.row)) + static_cast<MotionCost>(std::abs(mv.col));
}

// Index of (row, col) in a row-major array of rows `stride` long.
size_t index(int row, int stride, int col) {
    return (static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col);
}

enum class Texture : uint8_t {
    // Independent random samples: every mismatch costs a lot, but the cost surface has no slope.
    Noise,
    // Random control points 8 samples apart, interpolated, plus a little noise: a cost surface
    // that descends toward the optimum, at every level of the hierarchy.
    Smooth,
};

// A luma picture of `width` x `height` (multiples of 8) with its border extended.
Picture make_picture(int width, int height, BitDepth depth, Texture texture, std::mt19937& rng) {
    Picture picture =
        Picture::create(width, height, nyav2::ChromaFormat::Yuv400, test_border).value();
    int const max = nyav2::max_sample(depth);
    PlaneView const plane = picture.coded_plane(0);
    std::uniform_int_distribution<int> any(0, max);
    if (texture == Texture::Noise) {
        for (int r = 0; r < plane.height; ++r) {
            for (int c = 0; c < plane.width; ++c) {
                plane.data[(r * plane.stride) + c] = static_cast<Sample>(any(rng));
            }
        }
    } else {
        constexpr int spacing = 8;
        int const grid_cols = (plane.width / spacing) + 2;
        int const grid_rows = (plane.height / spacing) + 2;
        std::vector<int> grid(static_cast<size_t>(grid_cols) * static_cast<size_t>(grid_rows));
        std::ranges::generate(grid, [&] {
            return any(rng);
        });
        std::uniform_int_distribution<int> noise(-(max / 128), max / 128);
        for (int r = 0; r < plane.height; ++r) {
            for (int c = 0; c < plane.width; ++c) {
                int const gr = r / spacing;
                int const gc = c / spacing;
                int const fr = r % spacing;
                int const fc = c % spacing;
                auto const g = [&](int y, int x) {
                    return grid[index(y, grid_cols, x)];
                };
                int const top = (g(gr, gc) * (spacing - fc)) + (g(gr, gc + 1) * fc);
                int const bottom = (g(gr + 1, gc) * (spacing - fc)) + (g(gr + 1, gc + 1) * fc);
                int const value = ((top * (spacing - fr)) + (bottom * fr)) / (spacing * spacing);
                plane.data[(r * plane.stride) + c] =
                    static_cast<Sample>(std::clamp(value + noise(rng), 0, max));
            }
        }
    }
    nyav2::extend_borders(picture);
    return picture;
}

// A block of samples the test owns.
struct Block {
    std::vector<Sample> samples;
    int width = 0;
    int height = 0;

    Block(int w, int h)
        : samples(static_cast<size_t>(w) * static_cast<size_t>(h))
        , width(w)
        , height(h) {}

    [[nodiscard]] PlaneView view() {
        return {samples.data(), width, width, height};
    }

    [[nodiscard]] ConstPlaneView const_view() const {
        return {samples.data(), width, width, height};
    }
};

// The block at (x, y) of `picture` moved by the whole-sample vector `mv`, with coordinates
// clipped into the coded area (7.13.3.18), not read from the border.
Block shifted_block(Picture const& picture, int x, int y, int w, int h, FullpelMv mv) {
    ConstPlaneView const plane = picture.coded_plane(0);
    Block block(w, h);
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            int const yy = std::clamp(y + r + mv.row, 0, plane.height - 1);
            int const xx = std::clamp(x + c + mv.col, 0, plane.width - 1);
            block.samples[index(r, w, c)] = plane.data[(yy * plane.stride) + xx];
        }
    }
    return block;
}

// The 7.13.3.18 prediction of the block at (x, y) from the coded plane of `picture`.
Block predicted_block(Picture const& picture, nyav2::SearchRect rect, Mv mv, BitDepth depth) {
    int const x = rect.x;
    int const y = rect.y;
    int const w = rect.width;
    int const h = rect.height;
    Block block(w, h);
    nyav2::InterPosition const position =
        nyav2::inter_position(x, y, mv, nyav2::MvUnit::EighthLuma, nyav2::PlaneSubsampling{});
    nyav2::predict_inter(
        picture.coded_plane(0),
        position,
        nyav2::InterpFilter::EightTap,
        block.view(),
        depth
    );
    return block;
}

struct Placement {
    int x;
    int y;
    FullpelMv mv;
};

// Blocks in the middle, at each edge and corner, with vectors inside, along and across the
// edges, and pointing outside the reference. A block keeps max(2, size / 4) rows and columns
// inside the reference, so the planted vector is the only exact match: with fewer, the rows
// or columns read beyond the edge are all copies of one, and so are those of the next vector.
std::vector<Placement> placements(int width, int height, int w, int h) {
    int const right = width - w;
    int const bottom = height - h;
    auto const out = [](int size) {
        return size - std::max(2, size / 4);
    };
    auto const near = [&](int size, int v) {
        return std::min(out(size), v);
    };
    return {
        {.x = 64, .y = 48, .mv = {.row = 3, .col = -5}},
        {.x = 64, .y = 48, .mv = {.row = -11, .col = 13}},
        {.x = 0, .y = 0, .mv = {.row = 0, .col = 0}},
        {.x = 0, .y = 0, .mv = {.row = -out(h), .col = -out(w)}},
        {.x = right, .y = 0, .mv = {.row = -near(h, 3), .col = out(w)}},
        {.x = 0, .y = bottom, .mv = {.row = out(h), .col = -near(w, 7)}},
        {.x = right, .y = bottom, .mv = {.row = out(h), .col = out(w)}},
        {.x = 32, .y = 0, .mv = {.row = -out(h), .col = 2}},
        {.x = right, .y = 40, .mv = {.row = 6, .col = near(w, 5)}},
    };
}

// Sides of 4 or less take the four-tap kernels in their own direction only, so 4x16 and 16x4
// check that each direction picks its kernel by its own side.
constexpr std::array<std::array<int, 2>, 9> block_sizes{
    {
        {4, 4},
        {4, 16},
        {16, 4},
        {8, 8},
        {16, 8},
        {8, 32},
        {32, 32},
        {64, 16},
        {64, 64},
    },
};

void window_search_finds_planted(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        for (auto const [w, h] : block_sizes) {
            for (Placement const& p : placements(160, 128, w, h)) {
                Block const source = shifted_block(ref, p.x, p.y, w, h, p.mv);
                SearchBlock const block{.source = source.const_view(), .x = p.x, .y = p.y};
                std::array const windows{SearchWindow{.centre = {}, .radius = {.x = 64, .y = 64}}};
                FullpelMatch const found =
                    nyav2::fullpel_search(block, plane, {.windows = windows}, zero_rate, kernels);
                CHECK(found.mv == p.mv);
                CHECK(found.cost == 0);
                // The rate is added, and is small enough not to move the result.
                FullpelMatch const rated = nyav2::fullpel_search(
                    block,
                    plane,
                    {.windows = windows},
                    length_rate,
                    kernels
                );
                CHECK(rated.mv == p.mv);
                CHECK(rated.cost == length_rate(nyav2::to_mv(p.mv)));
                // Rows read alternately still see no mismatch at the planted vector.
                if (h % 2 == 0) {
                    FullpelMatch const alternate = nyav2::fullpel_search(
                        block,
                        plane,
                        {.windows = windows, .rows = nyav2::SadRows::Alternate},
                        zero_rate,
                        kernels
                    );
                    CHECK(alternate.cost == 0);
                }
            }
        }
    }
}

void multi_size_finds_planted(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(192, 160, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        nyav2::GridBlocks const blocks = nyav2::aligned_grid_blocks(8, 8, true);
        CHECK(blocks.size() == 85 + 84);
        std::vector<Placement> const cases = placements(192, 160, 64, 64);
        for (size_t c = 0; c < cases.size(); ++c) {
            Placement const& p = cases[c];
            Block const source = shifted_block(ref, p.x, p.y, 64, 64, p.mv);
            SearchBlock const area{.source = source.const_view(), .x = p.x, .y = p.y};
            std::array const windows{SearchWindow{.centre = {}, .radius = {.x = 64, .y = 64}}};
            nyav2::GridMatches const found =
                nyav2::multi_size_search(area, plane, {.windows = windows}, blocks, kernels);
            CHECK(found.size() == blocks.size());
            // Every block matches exactly. The whole area has one exact match; so does every
            // block of the first two cases, which lie inside the reference, but a small block of
            // an area at an edge may read only copies of the edge, as other vectors do.
            CHECK(found.back().mv == p.mv);
            for (FullpelMatch const& match : found) {
                CHECK(match.cost == 0);
                if (c < 2) {
                    CHECK(match.mv == p.mv);
                }
            }
        }

        // Each 32x32 quadrant moves its own way: the blocks inside a quadrant find its vector.
        std::array<FullpelMv, 4> const motion{
            {
                {.row = 2, .col = -3},
                {.row = -4, .col = 1},
                {.row = 5, .col = 6},
                {.row = 0, .col = -7},
            },
        };
        Block source(64, 64);
        for (int q = 0; q < 4; ++q) {
            int const qx = (q % 2) * 32;
            int const qy = (q / 2) * 32;
            Block const part =
                shifted_block(ref, 64 + qx, 48 + qy, 32, 32, motion[static_cast<size_t>(q)]);
            for (int r = 0; r < 32; ++r) {
                std::copy_n(
                    &part.samples[index(r, 32, 0)],
                    32,
                    &source.samples[index(qy + r, 64, qx)]
                );
            }
        }
        SearchBlock const area{.source = source.const_view(), .x = 64, .y = 48};
        std::array const windows{SearchWindow{.centre = {}, .radius = {.x = 8, .y = 8}}};
        nyav2::GridMatches const found =
            nyav2::multi_size_search(area, plane, {.windows = windows}, blocks, kernels);
        for (size_t i = 0; i < blocks.size(); ++i) {
            nyav2::GridBlock const b = blocks[i];
            if (b.cols > 4 || b.rows > 4) {
                CHECK(found[i].cost > 0);
                continue;
            }
            int const q = ((b.row / 4) * 2) + (b.col / 4);
            CHECK(found[i].mv == motion[static_cast<size_t>(q)]);
            CHECK(found[i].cost == 0);
        }
    }
}

// Reverse the block list to force the summed-area path on the very same candidates.
// Include flat inputs (all ties), the largest SAD and overlapping and clipped windows.
void square_search_matches_sums(std::mt19937& rng) {
    for (auto const depth : {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve}) {
        Picture const ref = make_picture(128, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        auto blocks = nyav2::aligned_grid_blocks(8, 8, false);
        auto reversed = blocks;
        std::ranges::reverse(reversed);
        Block source(64, 64);
        Block const flat(128, 128);
        for (int trial = 0; trial < 16; ++trial) {
            std::ranges::generate(source.samples, [&] {
                return static_cast<Sample>(
                    rng() & static_cast<unsigned>(nyav2::max_sample(depth))
                );
            });
            SearchPlane candidate = plane;
            if (trial < 2) {
                candidate = {.padded = flat.const_view(), .border_x = 0, .border_y = 0};
                std::ranges::fill(source.samples, static_cast<Sample>(trial * UINT16_MAX));
            }
            SearchBlock const area{.source = source.const_view(), .x = 32, .y = 32};
            std::array const windows{
                SearchWindow{.centre = {.row = 1, .col = -2}, .radius = {.x = trial, .y = 2}},
                SearchWindow{.centre = {}, .radius = {.x = 4, .y = 1}},
                SearchWindow{.centre = {.row = -96, .col = 95}, .radius = {.x = 3, .y = 3}},
            };
            for (auto const rows : {nyav2::SadRows::All, nyav2::SadRows::Alternate}) {
                nyav2::FullpelPlan const plan{.windows = windows, .rows = rows};
                auto want = nyav2::multi_size_search(area, candidate, plan, reversed, kernels);
                std::ranges::reverse(want);
                CHECK(nyav2::multi_size_search(area, candidate, plan, blocks, kernels) == want);
            }
        }
    }
}

// On random content: every tracked block's result equals a window search of that block alone.
void multi_size_equals_window_search(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        Picture const cur = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        for (auto const rows : {nyav2::SadRows::All, nyav2::SadRows::Alternate}) {
            for (auto const [aw, ah] :
                 {std::array{64, 64}, std::array{32, 16}, std::array{128, 64}}) {
                nyav2::GridBlocks const blocks =
                    nyav2::aligned_grid_blocks(aw / 8, ah / 8, true);
                int const x = aw == 128 ? 16 : 40;
                ConstPlaneView const source = cur.coded_plane(0).subview(x, 24, aw, ah);
                std::array const windows{
                    SearchWindow{.centre = {.row = 1, .col = -2}, .radius = {.x = 5, .y = 3}},
                    SearchWindow{.centre = {.row = -30, .col = 40}, .radius = {.x = 2, .y = 2}},
                };
                nyav2::FullpelPlan const plan{.windows = windows, .rows = rows};
                nyav2::GridMatches const found = nyav2::multi_size_search(
                    {.source = source, .x = x, .y = 24},
                    plane,
                    plan,
                    blocks,
                    kernels
                );
                for (size_t i = 0; i < blocks.size(); ++i) {
                    nyav2::GridBlock const b = blocks[i];
                    SearchBlock const one{
                        .source = source.subview(b.col * 8, b.row * 8, b.cols * 8, b.rows * 8),
                        .x = x + (b.col * 8),
                        .y = 24 + (b.row * 8),
                    };
                    FullpelMatch const alone =
                        nyav2::fullpel_search(one, plane, plan, zero_rate, kernels);
                    // The area's bounds are the tightest of its blocks', and the windows lie
                    // inside both, so both scan the same vectors.
                    CHECK(found[i] == alone);
                }
            }
        }
    }
}

// The current picture: the reference moved by `mv` everywhere, with clipped coordinates.
Picture moved_picture(Picture const& ref, FullpelMv mv) {
    int const width = ref.width();
    int const height = ref.height();
    Picture cur =
        Picture::create(width, height, nyav2::ChromaFormat::Yuv400, test_border).value();
    Block const whole = shifted_block(ref, 0, 0, width, height, mv);
    PlaneView const plane = cur.coded_plane(0);
    for (int r = 0; r < height; ++r) {
        std::copy_n(&whole.samples[index(r, width, 0)], width, plane.data + (r * plane.stride));
    }
    nyav2::extend_borders(cur);
    return cur;
}

void hierarchical_finds_planted(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(320, 256, depth, Texture::Smooth, rng);
        nyav2::MotionPyramid ref_pyramid =
            nyav2::MotionPyramid::create(320, 256, 3, test_border);
        ref_pyramid.build(ref.coded_plane(0), kernels);
        auto const ref_planes = ref_pyramid.planes(nyav2::search_plane(ref, 0));
        CHECK(ref_planes.size() == 3);
        CHECK(ref_planes[1].width() == 160);
        CHECK(ref_planes[2].height() == 64);
        for (Placement const p : {
                 Placement{.x = 128, .y = 96, .mv = {.row = -22, .col = 37}},
                 Placement{.x = 128, .y = 96, .mv = {.row = 41, .col = -50}},
                 Placement{.x = 0, .y = 0, .mv = {.row = -20, .col = -24}},
                 Placement{.x = 256, .y = 192, .mv = {.row = 18, .col = 30}},
             }) {
            Picture const cur = moved_picture(ref, p.mv);
            nyav2::MotionPyramid cur_pyramid =
                nyav2::MotionPyramid::create(320, 256, 3, test_border);
            cur_pyramid.build(cur.coded_plane(0), kernels);
            auto const cur_planes = cur_pyramid.planes(nyav2::search_plane(cur, 0));

            std::array const seeds{FullpelMv{}};
            std::array const radii{
                SearchRadius{.x = 16, .y = 12},
                SearchRadius{.x = 2, .y = 2},
                SearchRadius{.x = 2, .y = 2},
            };
            for (int const keep : {1, 3}) {
                nyav2::HierarchicalMatches const found = nyav2::hierarchical_search(
                    {.x = p.x, .y = p.y, .width = 64, .height = 64},
                    cur_planes,
                    ref_planes,
                    {.seeds = seeds, .radii = radii, .keep = keep},
                    kernels
                );
                CHECK(std::cmp_equal(found.size(), keep));
                CHECK(found[0].mv == p.mv);
                CHECK(found[0].cost == 0);
                for (size_t i = 1; i < found.size(); ++i) {
                    CHECK(found[i - 1].cost <= found[i].cost);
                    CHECK(!(found[i - 1].mv == found[i].mv));
                }
            }
        }
    }
}

// A seed is scaled to the nearest sample of a coarse level: a seed at the planted vector, with
// no search above level 0, lands within one sample of it when the vector is not 2 mod 4
// (here -21 = 4 * -5 - 1 and 37 = 4 * 9 + 1; flooring would land 3 samples off in rows).
void hierarchical_seed_is_rounded(std::mt19937& rng) {
    Picture const ref = make_picture(320, 256, BitDepth::Ten, Texture::Noise, rng);
    FullpelMv const planted{.row = -21, .col = 37};
    Picture const cur = moved_picture(ref, planted);
    nyav2::MotionPyramid ref_pyramid = nyav2::MotionPyramid::create(320, 256, 3, test_border);
    nyav2::MotionPyramid cur_pyramid = nyav2::MotionPyramid::create(320, 256, 3, test_border);
    ref_pyramid.build(ref.coded_plane(0), kernels);
    cur_pyramid.build(cur.coded_plane(0), kernels);
    std::array const seeds{planted};
    std::array const radii{SearchRadius{}, SearchRadius{}, SearchRadius{.x = 1, .y = 1}};
    nyav2::HierarchicalMatches const found = nyav2::hierarchical_search(
        {.x = 128, .y = 96, .width = 64, .height = 64},
        cur_pyramid.planes(nyav2::search_plane(cur, 0)),
        ref_pyramid.planes(nyav2::search_plane(ref, 0)),
        {.seeds = seeds, .radii = radii},
        kernels
    );
    CHECK(found[0].mv == planted);
    CHECK(found[0].cost == 0);
}

// A pattern search is a descent: it finds an optimum only when the cost surface leads there.
// These starts lie one scaled pattern offset from the planted vector, so the first move must
// reach it whatever the surface, and the later steps must not leave it: this checks the step
// scaling, the offsets and the bounds at every placement.
void pattern_finds_planted(std::mt19937& rng) {
    struct Case {
        std::span<FullpelMv const> pattern;
        std::array<int, 3> steps;
        FullpelMv start_offset; // start minus planted
    };

    std::array const cases{
        Case{
            .pattern = nyav2::square_pattern,
            .steps = {4, 2, 1},
            .start_offset = {.row = 4, .col = -4},
        },
        Case{
            .pattern = nyav2::diamond_pattern,
            .steps = {2, 1, 1},
            .start_offset = {.row = 0, .col = 2},
        },
        Case{
            .pattern = nyav2::hexagon_pattern,
            .steps = {1, 1, 1},
            .start_offset = {.row = 2, .col = 1},
        },
    };
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        for (auto const [w, h] : block_sizes) {
            for (Placement const& p : placements(160, 128, w, h)) {
                Block const source = shifted_block(ref, p.x, p.y, w, h, p.mv);
                SearchBlock const block{.source = source.const_view(), .x = p.x, .y = p.y};
                nyav2::FullpelBounds const bounds =
                    nyav2::fullpel_bounds(plane, p.x, p.y, w, h);
                for (Case const& c : cases) {
                    std::array const starts{
                        FullpelMv{
                            .row = p.mv.row + c.start_offset.row,
                            .col = p.mv.col + c.start_offset.col,
                        },
                    };
                    if (!bounds.contains(starts[0])) {
                        continue;
                    }
                    FullpelMatch const found = nyav2::pattern_search(
                        block,
                        plane,
                        {.starts = starts, .pattern = c.pattern, .steps = c.steps, .max_moves = 4},
                        length_rate,
                        kernels
                    );
                    CHECK(found.mv == p.mv);
                    CHECK(found.cost == length_rate(nyav2::to_mv(p.mv)));
                }
            }
        }
    }
}

// The search is a descent, so on noise it may stop anywhere; it must never end above its best
// start, and every result lies inside the bounds.
void pattern_never_worse_than_starts(std::mt19937& rng) {
    constexpr std::array steps{4, 2, 1};
    Picture const ref = make_picture(160, 128, BitDepth::Ten, Texture::Noise, rng);
    Picture const cur = make_picture(160, 128, BitDepth::Ten, Texture::Noise, rng);
    SearchPlane const plane = nyav2::search_plane(ref, 0);
    std::uniform_int_distribution<int> offset(-200, 200);
    for (int i = 0; i < 50; ++i) {
        SearchBlock const block{
            .source = cur.coded_plane(0).subview(48, 40, 16, 16),
            .x = 48,
            .y = 40,
        };
        std::array const starts{
            FullpelMv{.row = offset(rng), .col = offset(rng)},
            FullpelMv{.row = offset(rng) / 20, .col = offset(rng) / 20},
        };
        nyav2::FullpelBounds const bounds = nyav2::fullpel_bounds(plane, 48, 40, 16, 16);
        MotionCost best_start = UINT64_MAX;
        for (FullpelMv const start : starts) {
            FullpelMv const clamped{
                .row = std::clamp(start.row, bounds.min_row, bounds.max_row),
                .col = std::clamp(start.col, bounds.min_col, bounds.max_col),
            };
            std::array const one{SearchWindow{.centre = clamped, .radius = {}}};
            best_start = std::min(
                best_start,
                nyav2::fullpel_search(block, plane, {.windows = one}, length_rate, kernels).cost
            );
        }
        FullpelMatch const found = nyav2::pattern_search(
            block,
            plane,
            {.starts = starts, .pattern = nyav2::hexagon_pattern, .steps = steps, .max_moves = 4},
            length_rate,
            kernels
        );
        CHECK(found.cost <= best_start);
        CHECK(bounds.contains(found.mv));
    }
}

// A fractional vector of `precision` near the placement's vector; `index` varies the fraction.
Mv planted_subpel(Placement const& p, MvPrecision precision, int index) {
    int const step = 1 << nyav2::precision_shift(precision);
    int const fractions = 8 / step;
    return {
        .row = (p.mv.row * 8) + ((((index * 3) + 1) % fractions) * step) - 4,
        .col = (p.mv.col * 8) + ((((index * 5) + 2) % fractions) * step) - 4,
    };
}

// The whole-sample vector nearest `mv`.
Mv nearest_fullpel(Mv mv) {
    return {.row = ((mv.row + 4) >> 3) * 8, .col = ((mv.col + 4) >> 3) * 8};
}

// An exact sub-sample search, every vector of the precision within one sample of the nearest
// whole-sample vector given as a start, finds a planted vector made by `predict_inter` from the
// coded plane: the search's prediction is that one, at every size (both four-tap directions),
// placement and precision. On noise, so no other vector predicts the same block.
void subpel_finds_planted(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        int index = 0;
        for (auto const [w, h] : block_sizes) {
            for (Placement const& p : placements(160, 128, w, h)) {
                for (MvPrecision const precision :
                     {MvPrecision::HalfPel, MvPrecision::QuarterPel, MvPrecision::EighthPel}) {
                    Mv const planted = planted_subpel(p, precision, index++);
                    Block const source = predicted_block(
                        ref,
                        {.x = p.x, .y = p.y, .width = w, .height = h},
                        planted,
                        depth
                    );
                    SearchBlock const block{.source = source.const_view(), .x = p.x, .y = p.y};
                    int const step = 1 << nyav2::precision_shift(precision);
                    Mv const centre = nearest_fullpel(planted);
                    std::vector<Mv> starts;
                    for (int dy = -8; dy <= 8; dy += step) {
                        for (int dx = -8; dx <= 8; dx += step) {
                            starts.push_back({.row = centre.row + dy, .col = centre.col + dx});
                        }
                    }
                    nyav2::SubpelMatch const found = nyav2::subpel_search(
                        block,
                        plane,
                        {
                            .starts = starts,
                            .pattern = nyav2::square_pattern,
                            .precision = precision,
                            .max_moves = 0,
                        },
                        depth,
                        nyav2::each_mv_cost(zero_rate),
                        kernels
                    );
                    CHECK(found.mv == planted);
                    CHECK(found.distortion == 0);
                }
            }
        }
    }
}

// The descent from the nearest whole-sample vector: never above its start, always a multiple
// of the precision's step, and on blocks of 32x32 samples and more, where the smooth texture
// leaves no false minimum, the planted vector (no miss over 40 seeds at those sizes when this
// was written; 4x4 blocks missed about 6% of cases).
void subpel_descent(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Smooth, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        int index = 0;
        for (auto const [w, h] : block_sizes) {
            for (Placement const& p : placements(160, 128, w, h)) {
                for (MvPrecision const precision :
                     {MvPrecision::HalfPel, MvPrecision::QuarterPel, MvPrecision::EighthPel}) {
                    Mv const planted = planted_subpel(p, precision, index++);
                    Block const source = predicted_block(
                        ref,
                        {.x = p.x, .y = p.y, .width = w, .height = h},
                        planted,
                        depth
                    );
                    SearchBlock const block{.source = source.const_view(), .x = p.x, .y = p.y};
                    std::array const starts{nearest_fullpel(planted)};
                    nyav2::SubpelPlan plan{
                        .starts = starts,
                        .pattern = nyav2::square_pattern,
                        .precision = precision,
                        .max_moves = 0,
                    };
                    nyav2::SubpelMatch const start = nyav2::subpel_search(
                        block,
                        plane,
                        plan,
                        depth,
                        nyav2::each_mv_cost(length_rate),
                        kernels
                    );
                    plan.max_moves = 4;
                    nyav2::SubpelMatch const found = nyav2::subpel_search(
                        block,
                        plane,
                        plan,
                        depth,
                        nyav2::each_mv_cost(length_rate),
                        kernels
                    );
                    CHECK(found.cost <= start.cost);
                    CHECK(nyav2::is_precision_compliant(found.mv, precision));
                    if (w * h >= 32 * 32 && std::min(w, h) >= 16) {
                        CHECK(found.mv == planted);
                        CHECK(found.distortion == 0);
                    }
                }
            }
        }
    }
}

// Starts that are not multiples of the precision's step (a predictor at a finer precision) are
// lowered to it with the spec's rounding before they are evaluated.
void subpel_starts_are_lowered(std::mt19937& rng) {
    Picture const ref = make_picture(160, 128, BitDepth::Ten, Texture::Noise, rng);
    SearchPlane const plane = nyav2::search_plane(ref, 0);
    ConstPlaneView const source = ref.coded_plane(0).subview(48, 40, 16, 16);
    for (MvPrecision const precision :
         {MvPrecision::OnePel, MvPrecision::HalfPel, MvPrecision::QuarterPel}) {
        for (Mv const start :
             {Mv{.row = 13, .col = -27}, Mv{.row = -3, .col = 6}, Mv{.row = 21, .col = 2}}) {
            std::array const starts{start};
            nyav2::SubpelMatch const found = nyav2::subpel_search(
                {.source = source, .x = 48, .y = 40},
                plane,
                {
                    .starts = starts,
                    .pattern = nyav2::square_pattern,
                    .precision = precision,
                    .max_moves = 0,
                },
                BitDepth::Ten,
                nyav2::each_mv_cost(zero_rate),
                kernels
            );
            CHECK(found.mv == nyav2::lower_mv_precision(start, precision));
            CHECK(nyav2::is_precision_compliant(found.mv, precision));
        }
    }
}

// The distortion the sub-sample search reports is the SAD (or SSE) of the 7.13.3.18
// prediction at its vector, on noise, near edges, at every precision and both metrics.
void subpel_prediction_is_the_real_one(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        Picture const cur = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        for (auto const [w, h] : block_sizes) {
            for (Placement const& p : placements(160, 128, w, h)) {
                for (auto const metric : {nyav2::SubpelMetric::Sad, nyav2::SubpelMetric::Sse}) {
                    ConstPlaneView const source = cur.coded_plane(0).subview(p.x, p.y, w, h);
                    std::array const starts{nyav2::to_mv(p.mv)};
                    nyav2::SubpelMatch const found = nyav2::subpel_search(
                        {.source = source, .x = p.x, .y = p.y},
                        plane,
                        {
                            .starts = starts,
                            .pattern = nyav2::diamond_pattern,
                            .max_moves = 2,
                            .metric = metric,
                        },
                        depth,
                        nyav2::each_mv_cost(length_rate),
                        kernels
                    );
                    Block const prediction = predicted_block(
                        ref,
                        {.x = p.x, .y = p.y, .width = w, .height = h},
                        found.mv,
                        depth
                    );
                    MotionCost const expected =
                        metric == nyav2::SubpelMetric::Sad
                            ? nyav2::sad(source, prediction.const_view())
                            : static_cast<MotionCost>(
                                  nyav2::sse(source, prediction.const_view())
                              );
                    CHECK(found.distortion == expected);
                    CHECK(found.cost == expected + length_rate(found.mv));
                    CHECK(nyav2::fullpel_bounds(plane, p.x, p.y, w, h).contains(found.mv));
                }
            }
        }
    }
}

// The search as it is defined: every candidate of the plan predicted whole (7.13.3.18) and
// offered in the plan's order, a vector that comes up twice scored twice.
nyav2::SubpelMatch one_by_one(
    Picture const& ref,
    SearchPlane const plane,
    SearchBlock const block,
    nyav2::SubpelPlan const& plan,
    BitDepth const depth
) {
    int const w = block.source.width;
    int const h = block.source.height;
    nyav2::FullpelBounds const bounds = nyav2::fullpel_bounds(plane, block.x, block.y, w, h);
    nyav2::SubpelMatch best;
    bool found = false;
    auto const offer = [&](Mv const mv) {
        Block const prediction =
            predicted_block(ref, {.x = block.x, .y = block.y, .width = w, .height = h}, mv, depth);
        MotionCost const distortion =
            plan.metric == nyav2::SubpelMetric::Sad
                ? nyav2::sad(block.source, prediction.const_view())
                : static_cast<MotionCost>(nyav2::sse(block.source, prediction.const_view()));
        MotionCost const cost = distortion + length_rate(mv);
        if (found && cost >= best.cost) {
            return false;
        }
        best = {.mv = mv, .cost = cost, .distortion = distortion};
        found = true;
        return true;
    };
    for (Mv const start : plan.starts) {
        Mv const clamped{
            .row = std::clamp(start.row, bounds.min_row * 8, bounds.max_row * 8),
            .col = std::clamp(start.col, bounds.min_col * 8, bounds.max_col * 8),
        };
        offer(nyav2::lower_mv_precision(clamped, plan.precision));
    }
    if (plan.max_moves == 0) {
        return best;
    }
    // svt_check_better: a vector outside the bounds costs the most.
    auto const check = [&](Mv const centre, int const row, int const col) {
        Mv const mv{.row = centre.row + row, .col = centre.col + col};
        if (!bounds.contains(mv)) {
            return std::numeric_limits<MotionCost>::max();
        }
        Block const prediction =
            predicted_block(ref, {.x = block.x, .y = block.y, .width = w, .height = h}, mv, depth);
        MotionCost const distortion =
            plan.metric == nyav2::SubpelMetric::Sad
                ? nyav2::sad(block.source, prediction.const_view())
                : static_cast<MotionCost>(nyav2::sse(block.source, prediction.const_view()));
        offer(mv);
        return distortion + length_rate(mv);
    };
    int const finest = 1 << nyav2::precision_shift(plan.precision);
    for (int step = 4; step >= finest; step /= 2) {
        if (plan.shape == nyav2::SubpelShape::Tree) {
            // svt_first_level_check and svt_second_level_check_v2 of SVT-AV1's mcomp.c.
            Mv const centre = best.mv;
            MotionCost const left = check(centre, 0, -step);
            MotionCost const right = check(centre, 0, step);
            MotionCost const up = check(centre, -step, 0);
            MotionCost const down = check(centre, step, 0);
            int diag_col = left <= right ? -step : step;
            int diag_row = up <= down ? -step : step;
            check(centre, diag_row, diag_col);
            Mv const first = best.mv;
            if (first == centre || plan.max_moves <= 1) {
                continue;
            }
            if (centre.row == first.row) {
                diag_row = -diag_row;
            } else if (centre.col == first.col) {
                diag_col = -diag_col;
            }
            MotionCost const before = best.cost;
            check(first, diag_row, 0);
            check(first, 0, diag_col);
            if (best.cost < before) {
                check(first, diag_row, diag_col);
            }
            continue;
        }
        for (int move = 0; move < plan.max_moves; ++move) {
            Mv const centre = best.mv;
            bool moved = false;
            for (FullpelMv const offset : plan.pattern) {
                Mv const mv{
                    .row = centre.row + (step * offset.row),
                    .col = centre.col + (step * offset.col),
                };
                if (bounds.contains(mv)) {
                    moved = offer(mv) || moved;
                }
            }
            if (!moved) {
                break;
            }
        }
    }
    return best;
}

// The search scores the candidates around a centre together, shares the horizontal pass of
// those in one column, compares a whole-sample vector without filtering and skips a vector it
// scored before. None of that shows: the match is the one the candidates give one by one, on
// noise (many moves) and smooth texture, for every pattern and for the tree (the empty
// pattern here), every precision and metric, from one start and from two, in blocks of one
// tile and of two, at the picture's edges.
void subpel_equals_one_by_one(std::mt19937& rng) {
    constexpr std::array<std::span<FullpelMv const>, 4> patterns{
        nyav2::square_pattern,
        nyav2::diamond_pattern,
        nyav2::hexagon_pattern,
        std::span<FullpelMv const>{},
    };
    constexpr std::array precisions{
        MvPrecision::HalfPel,
        MvPrecision::QuarterPel,
        MvPrecision::EighthPel,
    };
    std::vector<std::array<int, 2>> sizes(block_sizes.begin(), block_sizes.end());
    sizes.push_back({128, 64});
    std::uniform_int_distribution<int> fraction(-12, 12);
    std::uniform_int_distribution<int> moves(0, 3);
    int index = 0;
    for (BitDepth const depth : depths) {
        for (Texture const texture : {Texture::Noise, Texture::Smooth}) {
            Picture const ref = make_picture(256, 160, depth, texture, rng);
            Picture const cur = make_picture(256, 160, depth, texture, rng);
            SearchPlane const plane = nyav2::search_plane(ref, 0);
            for (auto const [w, h] : sizes) {
                for (Placement const& p : placements(256, 160, w, h)) {
                    for (std::span<FullpelMv const> const pattern : patterns) {
                        ++index;
                        ConstPlaneView const source = cur.coded_plane(0).subview(p.x, p.y, w, h);
                        SearchBlock const block{.source = source, .x = p.x, .y = p.y};
                        Mv const whole = nyav2::to_mv(p.mv);
                        std::vector<Mv> starts{whole};
                        if (index % 2 == 0) {
                            starts.push_back({
                                .row = whole.row + fraction(rng),
                                .col = whole.col + fraction(rng),
                            });
                        }
                        nyav2::SubpelPlan const plan{
                            .starts = starts,
                            .pattern = pattern,
                            .precision = precisions[static_cast<size_t>(index) % 3],
                            .max_moves = moves(rng),
                            .metric = moves(rng) % 2 == 0 ? nyav2::SubpelMetric::Sad
                                                          : nyav2::SubpelMetric::Sse,
                            .shape = pattern.empty() ? nyav2::SubpelShape::Tree
                                                     : nyav2::SubpelShape::Pattern,
                        };
                        nyav2::SubpelMatch const found = nyav2::subpel_search(
                            block,
                            plane,
                            plan,
                            depth,
                            nyav2::each_mv_cost(length_rate),
                            kernels
                        );
                        CHECK(found == one_by_one(ref, plane, block, plan, depth));
                    }
                }
            }
        }
    }
}

// Where two sides of the centre cost the same, the tree takes its corner on the side scored
// first (left, up), as SVT-AV1's get_best_diag_step does. On a flat picture every prediction
// matches, so the rate alone decides: of the four corners only the top-left one is reached.
void tree_takes_the_first_of_equal_sides() {
    for (BitDepth const depth : depths) {
        Picture flat =
            Picture::create(160, 128, nyav2::ChromaFormat::Yuv400, test_border).value();
        PlaneView const samples = flat.coded_plane(0);
        for (int r = 0; r < samples.height; ++r) {
            std::fill_n(samples.data + (r * samples.stride), samples.width, Sample{100});
        }
        nyav2::extend_borders(flat);
        SearchPlane const plane = nyav2::search_plane(flat, 0);
        ConstPlaneView const source = std::as_const(flat).coded_plane(0).subview(64, 48, 16, 16);
        SearchBlock const block{.source = source, .x = 64, .y = 48};
        std::array const starts{Mv{}};
        for (int const row : {-4, 4}) {
            for (int const col : {-4, 4}) {
                Mv const corner{.row = row, .col = col};
                auto const rate = [&](Mv const mv) {
                    return MotionCost{mv == corner ? 0U : 10U};
                };
                nyav2::SubpelMatch const found = nyav2::subpel_search(
                    block,
                    plane,
                    {
                        .starts = starts,
                        .pattern = {},
                        .precision = MvPrecision::HalfPel,
                        .max_moves = 1,
                        .shape = nyav2::SubpelShape::Tree,
                    },
                    depth,
                    nyav2::each_mv_cost(rate),
                    kernels
                );
                CHECK(found.mv == (row < 0 && col < 0 ? corner : Mv{}));
            }
        }
    }
}

// A window that contains another never finds a higher cost; the window search never costs
// more than its centre.
void wider_window_is_never_worse(std::mt19937& rng) {
    std::uniform_int_distribution<int> centre(-60, 60);
    std::uniform_int_distribution<int> radius(0, 6);
    for (BitDepth const depth : depths) {
        Picture const ref = make_picture(160, 128, depth, Texture::Noise, rng);
        Picture const cur = make_picture(160, 128, depth, Texture::Noise, rng);
        SearchPlane const plane = nyav2::search_plane(ref, 0);
        nyav2::GridBlocks const blocks = nyav2::aligned_grid_blocks(4, 4, true);
        for (int i = 0; i < 40; ++i) {
            SearchWindow const narrow{
                .centre = {.row = centre(rng), .col = centre(rng)},
                .radius = {.x = radius(rng), .y = radius(rng)},
            };
            SearchWindow const wide{
                .centre = narrow.centre,
                .radius = {.x = narrow.radius.x + radius(rng), .y = narrow.radius.y + radius(rng)},
            };
            std::array const narrow_plan{narrow};
            std::array const wide_plan{wide};
            ConstPlaneView const source = cur.coded_plane(0).subview(40, 32, 32, 32);
            SearchBlock const block{.source = source, .x = 40, .y = 32};
            FullpelMatch const a = nyav2::fullpel_search(
                block,
                plane,
                {.windows = narrow_plan},
                length_rate,
                kernels
            );
            FullpelMatch const b =
                nyav2::fullpel_search(block, plane, {.windows = wide_plan}, length_rate, kernels);
            CHECK(b.cost <= a.cost);
            nyav2::FullpelBounds const bounds = nyav2::fullpel_bounds(plane, 40, 32, 32, 32);
            CHECK(bounds.contains(a.mv) && bounds.contains(b.mv));
            std::array const centre_only{SearchWindow{.centre = narrow.centre, .radius = {}}};
            CHECK(
                a.cost <= nyav2::fullpel_search(
                              block,
                              plane,
                              {.windows = centre_only},
                              length_rate,
                              kernels
                )
                              .cost
            );
            nyav2::GridMatches const ga =
                nyav2::multi_size_search(block, plane, {.windows = narrow_plan}, blocks, kernels);
            nyav2::GridMatches const gb =
                nyav2::multi_size_search(block, plane, {.windows = wide_plan}, blocks, kernels);
            for (size_t k = 0; k < blocks.size(); ++k) {
                CHECK(gb[k].cost <= ga[k].cost);
            }
        }
    }
}

// Windows far outside the reference: the result is the clamped centre, inside the bounds.
void windows_outside_the_bounds(std::mt19937& rng) {
    Picture const ref = make_picture(64, 64, BitDepth::Ten, Texture::Noise, rng);
    SearchPlane const plane = nyav2::search_plane(ref, 0);
    ConstPlaneView const source = ref.coded_plane(0).subview(8, 8, 16, 16);
    SearchBlock const block{.source = source, .x = 8, .y = 8};
    nyav2::FullpelBounds const bounds = nyav2::fullpel_bounds(plane, 8, 8, 16, 16);
    CHECK(bounds.min_col == -64 + 3 - 8 + 1);
    CHECK(bounds.max_col == 64 + 64 - 16 - 4 - 8);
    std::array const far{
        SearchWindow{.centre = {.row = -5000, .col = 7000}, .radius = {.x = 3, .y = 3}},
    };
    FullpelMatch const found =
        nyav2::fullpel_search(block, plane, {.windows = far}, zero_rate, kernels);
    CHECK((found.mv == FullpelMv{.row = bounds.min_row, .col = bounds.max_col}));
    nyav2::GridBlocks const blocks = nyav2::aligned_grid_blocks(2, 2, false);
    nyav2::GridMatches const grid =
        nyav2::multi_size_search(block, plane, {.windows = far}, blocks, kernels);
    CHECK((grid[0].mv == FullpelMv{.row = bounds.min_row, .col = bounds.max_col}));
    std::array const extreme{
        SearchWindow{
            .centre = {.row = INT32_MIN, .col = INT32_MAX},
            .radius = {.x = 1024, .y = 1024},
        },
    };
    CHECK(bounds.contains(
        nyav2::fullpel_search(block, plane, {.windows = extreme}, zero_rate, kernels).mv
    ));
    std::array const subpel_starts{Mv{.row = 65535, .col = -65535}};
    nyav2::SubpelMatch const sub = nyav2::subpel_search(
        block,
        plane,
        {.starts = subpel_starts, .pattern = nyav2::square_pattern, .max_moves = 3},
        BitDepth::Ten,
        nyav2::each_mv_cost(zero_rate),
        kernels
    );
    CHECK(bounds.contains(sub.mv));
}

void pyramid_levels(std::mt19937& rng) {
    Picture const pic = make_picture(96, 64, BitDepth::Ten, Texture::Noise, rng);
    nyav2::MotionPyramid pyramid = nyav2::MotionPyramid::create(96, 64, 3, test_border);
    pyramid.build(pic.coded_plane(0), kernels);
    auto const planes = pyramid.planes(nyav2::search_plane(pic, 0));
    CHECK(planes.size() == 3);
    ConstPlaneView const full = pic.coded_plane(0);
    for (int level = 1; level < 3; ++level) {
        SearchPlane const plane = planes[static_cast<size_t>(level)];
        SearchPlane const above = planes[static_cast<size_t>(level - 1)];
        CHECK(plane.width() == 96 / (1 << level));
        CHECK(plane.height() == 64 / (1 << level));
        CHECK(plane.border_x == std::max(test_border / (1 << level), 32));
        auto const at = [](SearchPlane p, int x, int y) {
            return p.padded.data[((y + p.border_y) * p.padded.stride) + x + p.border_x];
        };
        for (int y = 0; y < plane.height(); ++y) {
            for (int x = 0; x < plane.width(); ++x) {
                uint32_t const sum = uint32_t{at(above, 2 * x, 2 * y)}
                                     + at(above, (2 * x) + 1, 2 * y) + at(above, 2 * x, (2 * y) + 1)
                                     + at(above, (2 * x) + 1, (2 * y) + 1);
                CHECK(at(plane, x, y) == (sum + 2) / 4);
            }
        }
        // Border: copies of the nearest coded sample.
        int const b = plane.border_x;
        int const w = plane.width();
        int const h = plane.height();
        CHECK(at(plane, -b, -b) == at(plane, 0, 0));
        CHECK(at(plane, w + b - 1, -1) == at(plane, w - 1, 0));
        CHECK(at(plane, -1, h + b - 1) == at(plane, 0, h - 1));
        CHECK(at(plane, w + 3, h + 5) == at(plane, w - 1, h - 1));
        CHECK(at(plane, 5, -7) == at(plane, 5, 0));
    }
    CHECK(
        planes[0].padded.data + (planes[0].border_y * planes[0].padded.stride) + planes[0].border_x
        == full.data
    );
}

void default_policy() {
    std::array const hints{FullpelMv{.row = 1, .col = 1}, FullpelMv{.row = 2, .col = 2}};
    std::array const coarse{
        FullpelMatch{.mv = {.row = 2, .col = 2}, .cost = 5},
        FullpelMatch{.mv = {.row = 3, .col = 0}, .cost = 9},
    };
    std::array const predictors{FullpelMv{}, FullpelMv{.row = -1, .col = 4}};
    nyav2::MotionPriorInputs const inputs{
        .hints = hints,
        .coarse = coarse,
        .predictors = predictors,
    };
    nyav2::SearchWindows const windows = nyav2::default_search_windows(inputs, {});
    CHECK(windows.size() == 5);
    CHECK((windows[0].centre == FullpelMv{.row = 1, .col = 1}));
    CHECK(windows[0].radius.x == 8);
    CHECK((windows[1].centre == FullpelMv{.row = 2, .col = 2}));
    CHECK(windows[1].radius.x == 8);
    CHECK((windows[2].centre == FullpelMv{.row = 3, .col = 0}));
    CHECK(windows[2].radius.x == 16);
    CHECK((windows[3].centre == FullpelMv{}));
    CHECK(windows[3].radius.x == 4);
    CHECK((windows[4].centre == FullpelMv{.row = -1, .col = 4}));
    nyav2::SearchWindows const capped =
        nyav2::default_search_windows(inputs, {.hint_radius = -1, .max_windows = 2});
    CHECK(capped.size() == 2);
    CHECK((capped[0].centre == FullpelMv{.row = 2, .col = 2}));
    CHECK(capped[0].radius.x == 16);
}

// Everything one block's search returns, for the determinism check.
struct BlockResults {
    FullpelMatch window;
    FullpelMatch pattern;
    nyav2::SubpelMatch subpel;
    nyav2::HierarchicalMatches coarse;
    nyav2::GridMatches grid;

    friend bool operator==(BlockResults const&, BlockResults const&) = default;
};

struct Scene {
    Picture ref;
    Picture cur;
    nyav2::MotionPyramid ref_pyramid;
    nyav2::MotionPyramid cur_pyramid;
};

BlockResults search_block(Scene const& scene, int index) {
    int const x = (index % 4) * 64;
    int const y = (index / 4) * 64;
    SearchPlane const ref = nyav2::search_plane(scene.ref, 0);
    SearchPlane const cur = nyav2::search_plane(scene.cur, 0);
    auto const ref_planes = scene.ref_pyramid.planes(ref);
    auto const cur_planes = scene.cur_pyramid.planes(cur);
    SearchBlock const area{
        .source = scene.cur.coded_plane(0).subview(x, y, 64, 64),
        .x = x,
        .y = y,
    };
    std::array const seeds{FullpelMv{}, FullpelMv{.row = 4, .col = -4}};
    std::array const radii{
        SearchRadius{.x = 8, .y = 8},
        SearchRadius{.x = 2, .y = 2},
        SearchRadius{.x = 2, .y = 2},
    };
    BlockResults results;
    results.coarse = nyav2::hierarchical_search(
        {.x = x, .y = y, .width = 64, .height = 64},
        cur_planes,
        ref_planes,
        {.seeds = seeds, .radii = radii, .keep = 2},
        kernels
    );
    std::array const windows{
        SearchWindow{.centre = results.coarse[0].mv, .radius = {.x = 6, .y = 6}},
    };
    nyav2::GridBlocks const blocks = nyav2::aligned_grid_blocks(8, 8, true);
    results.grid = nyav2::multi_size_search(area, ref, {.windows = windows}, blocks, kernels);
    SearchBlock const block{
        .source = area.source.subview(16, 16, 16, 16),
        .x = x + 16,
        .y = y + 16,
    };
    results.window =
        nyav2::fullpel_search(block, ref, {.windows = windows}, length_rate, kernels);
    std::array const starts{results.window.mv, FullpelMv{}};
    constexpr std::array steps{4, 2, 1};
    results.pattern = nyav2::pattern_search(
        block,
        ref,
        {.starts = starts, .pattern = nyav2::diamond_pattern, .steps = steps, .max_moves = 3},
        length_rate,
        kernels
    );
    std::array const subpel_starts{nyav2::to_mv(results.pattern.mv)};
    results.subpel = nyav2::subpel_search(
        block,
        ref,
        {.starts = subpel_starts, .pattern = nyav2::square_pattern, .max_moves = 2},
        BitDepth::Ten,
        nyav2::each_mv_cost(length_rate),
        kernels
    );
    return results;
}

void results_do_not_depend_on_order_or_threads(std::mt19937& rng) {
    constexpr int count = 16;
    Scene scene{
        .ref = make_picture(256, 256, BitDepth::Ten, Texture::Smooth, rng),
        .cur = make_picture(256, 256, BitDepth::Ten, Texture::Smooth, rng),
        .ref_pyramid = nyav2::MotionPyramid::create(256, 256, 3, test_border),
        .cur_pyramid = nyav2::MotionPyramid::create(256, 256, 3, test_border),
    };
    scene.ref_pyramid.build(scene.ref.coded_plane(0), kernels);
    scene.cur_pyramid.build(scene.cur.coded_plane(0), kernels);

    std::vector<BlockResults> forward(count);
    for (int i = 0; i < count; ++i) {
        forward[static_cast<size_t>(i)] = search_block(scene, i);
    }
    std::vector<BlockResults> backward(count);
    for (int i = count - 1; i >= 0; --i) {
        backward[static_cast<size_t>(i)] = search_block(scene, i);
    }
    CHECK(forward == backward);
    for (int const threads : {2, 5}) {
        std::vector<BlockResults> parallel(count);
        {
            std::vector<std::jthread> workers;
            workers.reserve(static_cast<size_t>(threads));
            for (int t = 0; t < threads; ++t) {
                workers.emplace_back([&, t] {
                    for (int i = t; i < count; i += threads) {
                        parallel[static_cast<size_t>(i)] = search_block(scene, i);
                    }
                });
            }
        }
        CHECK(forward == parallel);
    }
}

// --- Micro-benchmark ---------------------------------------------------------------------------

template<typename Call>
double nanoseconds_per_call(int calls, Call call) {
    uint64_t sink = 0;
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        sink += call(i);
    }
    auto const elapsed = std::chrono::steady_clock::now() - start;
    if (sink == 1) {
        std::println("");
    }
    return std::chrono::duration<double, std::nano>(elapsed).count() / calls;
}

void benchmark_blocks(Picture const& ref, Picture const& cur) {
    SearchPlane const plane = nyav2::search_plane(ref, 0);
    std::println("block\tfullpel r16 ns\tns/position\tpattern ns\tsubpel 1/8 ns\tsubpel ns/eval");
    for (int const size : {4, 8, 16, 32, 64, 128}) {
        auto const block = [&](int i) {
            int const x = 128 + ((i % 8) * 32);
            int const y = 128 + (((i / 8) % 8) * 32);
            return SearchBlock{
                .source = cur.coded_plane(0).subview(x, y, size, size),
                .x = x,
                .y = y,
            };
        };
        std::array const windows{SearchWindow{.centre = {}, .radius = {.x = 16, .y = 16}}};
        int const calls = std::max(4, 20000 / ((size * size / 4) + 16));
        double const full = nanoseconds_per_call(calls, [&](int i) {
            return nyav2::fullpel_search(
                       block(i),
                       plane,
                       {.windows = windows},
                       length_rate,
                       kernels
            )
                .cost;
        });
        constexpr std::array steps{8, 4, 2, 1};
        std::array const starts{FullpelMv{.row = 3, .col = -2}};
        double const pattern = nanoseconds_per_call(calls * 20, [&](int i) {
            return nyav2::pattern_search(
                       block(i),
                       plane,
                       {
                           .starts = starts,
                           .pattern = nyav2::diamond_pattern,
                           .steps = steps,
                           .max_moves = 4,
                       },
                       length_rate,
                       kernels
            )
                .cost;
        });
        std::array const subpel_starts{Mv{.row = 8, .col = -16}};
        int evaluations = 0;
        auto const counted = [&](Mv mv) {
            ++evaluations;
            return length_rate(mv);
        };
        double const subpel = nanoseconds_per_call(calls * 10, [&](int i) {
            return nyav2::subpel_search(
                       block(i),
                       plane,
                       {
                           .starts = subpel_starts,
                           .pattern = nyav2::square_pattern,
                           .max_moves = 2,
                       },
                       BitDepth::Ten,
                       nyav2::each_mv_cost(counted),
                       kernels
            )
                .cost;
        });
        double const per_eval = subpel * (calls * 10) / evaluations;
        std::println(
            "{}x{}\t{:.0f}\t{:.1f}\t{:.0f}\t{:.0f}\t{:.0f}",
            size,
            size,
            full,
            full / (33 * 33),
            pattern,
            subpel,
            per_eval
        );
    }
}

void benchmark_areas(Picture const& ref, Picture const& cur) {
    SearchPlane const plane = nyav2::search_plane(ref, 0);
    // The kernels of one multi-size position, alone.
    {
        std::array<uint32_t, nyav2::sad_grid_max_cells> cells{};
        auto const area = [&](int i) {
            return cur.coded_plane(0)
                .subview(128 + ((i % 16) * 4), 128 + (((i / 16) % 16) * 4), 64, 64);
        };
        ConstPlaneView const fixed = ref.coded_plane(0).subview(200, 200, 64, 64);
        double const grid = nanoseconds_per_call(20000, [&](int i) {
            kernels.sad_grid(area(i), fixed, 8, cells);
            return uint64_t{cells[static_cast<size_t>(i % 64)]};
        });
        double const whole = nanoseconds_per_call(20000, [&](int i) {
            return uint64_t{kernels.sad(area(i), fixed)};
        });
        std::println("sad_grid 64x64 (64 cells): {:.0f} ns; sad 64x64: {:.0f} ns", grid, whole);
    }
    // Multi-size: one 64x64 area, every aligned square and half block, radius 16.
    nyav2::GridBlocks const blocks = nyav2::aligned_grid_blocks(8, 8, true);
    std::array const windows{SearchWindow{.centre = {}, .radius = {.x = 16, .y = 16}}};
    for (auto const rows : {nyav2::SadRows::All, nyav2::SadRows::Alternate}) {
        double const multi = nanoseconds_per_call(20, [&](int i) {
            int const x = 128 + ((i % 4) * 64);
            SearchBlock const area{
                .source = cur.coded_plane(0).subview(x, 128, 64, 64),
                .x = x,
                .y = 128,
            };
            return nyav2::multi_size_search(
                       area,
                       plane,
                       {.windows = windows, .rows = rows},
                       blocks,
                       kernels
            )[0]
                .cost;
        });
        std::println(
            "multi-size 64x64 {} blocks r16 {}: {:.0f} ns, {:.1f} ns/position",
            blocks.size(),
            rows == nyav2::SadRows::All ? "all rows" : "alternate rows",
            multi,
            multi / (33 * 33)
        );
    }
    nyav2::MotionPyramid ref_pyramid = nyav2::MotionPyramid::create(640, 512, 3, test_border);
    nyav2::MotionPyramid cur_pyramid = nyav2::MotionPyramid::create(640, 512, 3, test_border);
    double const build = nanoseconds_per_call(20, [&](int /*i*/) {
        ref_pyramid.build(ref.coded_plane(0), kernels);
        return uint64_t{1};
    });
    cur_pyramid.build(cur.coded_plane(0), kernels);
    std::println("pyramid build 640x512: {:.0f} ns", build);
    auto const ref_planes = ref_pyramid.planes(plane);
    auto const cur_planes = cur_pyramid.planes(nyav2::search_plane(cur, 0));
    std::array const seeds{FullpelMv{}};
    std::array const radii{
        SearchRadius{.x = 16, .y = 16},
        SearchRadius{.x = 4, .y = 4},
        SearchRadius{.x = 4, .y = 4},
    };
    double const hme = nanoseconds_per_call(50, [&](int i) {
        int const x = 128 + ((i % 4) * 64);
        return nyav2::hierarchical_search(
                   {.x = x, .y = 128, .width = 64, .height = 64},
                   cur_planes,
                   ref_planes,
                   {.seeds = seeds, .radii = radii},
                   kernels
        )[0]
            .cost;
    });
    std::println("hierarchical 64x64, radii 16/4/4 (= +-64 samples): {:.0f} ns", hme);
}

void benchmark(std::mt19937& rng) {
    Picture const ref = make_picture(640, 512, BitDepth::Ten, Texture::Smooth, rng);
    Picture const cur = make_picture(640, 512, BitDepth::Ten, Texture::Smooth, rng);
    benchmark_blocks(ref, cur);
    benchmark_areas(ref, cur);
}

} // namespace

int main() {
    std::mt19937 rng(59); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    window_search_finds_planted(rng);
    multi_size_finds_planted(rng);
    multi_size_equals_window_search(rng);
    square_search_matches_sums(rng);
    hierarchical_finds_planted(rng);
    hierarchical_seed_is_rounded(rng);
    pattern_finds_planted(rng);
    pattern_never_worse_than_starts(rng);
    subpel_finds_planted(rng);
    subpel_descent(rng);
    subpel_starts_are_lowered(rng);
    subpel_prediction_is_the_real_one(rng);
    subpel_equals_one_by_one(rng);
    tree_takes_the_first_of_equal_sides();
    wider_window_is_never_worse(rng);
    windows_outside_the_bounds(rng);
    pyramid_levels(rng);
    default_policy();
    results_do_not_depend_on_order_or_threads(rng);
    if (std::getenv("NYAV2_MOTION_BENCH") != nullptr) { // NOLINT(concurrency-mt-unsafe)
        benchmark(rng);
    }
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
