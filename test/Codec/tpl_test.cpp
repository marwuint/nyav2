#include "Codec/motion_estimation.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/temporal_search.hpp"
#include "Codec/tpl.hpp"
#include "Common/picture.hpp"
#include "Dsp/hadamard.hpp"
#include "Dsp/residual.hpp"
#include "Inter/warp.hpp"
#include "Intra/intra_predictors.hpp"
#include "Quant/quantizer.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

// The hashes and sample positions here shift non-negative values.
// NOLINTBEGIN(bugprone-signed-bitwise)

// What the temporal dependency model promises: credit follows motion back to the pictures that
// later pictures predict from, and stops where nothing predicts.
namespace {

using namespace nyav2;

constexpr int cols = 8;
constexpr int rows = 4;
constexpr uint32_t intra = 1000;

// A block no reference predicts.
TplBlock uncoded() {
    TplBlock block;
    block.intra_cost = intra;
    block.inter_cost = intra;
    return block;
}

// A picture of `cols` x `rows` blocks, each coded intra at `intra`.
TplStats layout() {
    TplStats stats;
    stats.width = cols * tpl_block_side;
    stats.height = rows * tpl_block_side;
    stats.cols = cols;
    stats.rows = rows;
    stats.blocks.assign(static_cast<size_t>(cols) * rows, uncoded());
    stats.analysed = true;
    return stats;
}

// A picture whose every block `reference` (display order) predicts perfectly, without motion.
TplStats predicted_from(int64_t reference) {
    TplStats stats = layout();
    stats.references.push_back(reference);
    for (TplBlock& block : stats.blocks) {
        block.inter_cost = 0;
        block.reference = 0;
    }
    return stats;
}

size_t index(int row, int col) {
    return (static_cast<size_t>(row) * cols) + static_cast<size_t>(col);
}

TplBlock& at(TplStats& stats, int row, int col) {
    return stats.blocks[index(row, col)];
}

int64_t sum(std::vector<int64_t> const& costs) {
    return std::accumulate(costs.begin(), costs.end(), int64_t{0});
}

std::vector<int64_t> inherited(std::vector<TplStats> const& pictures) {
    std::vector<TplWindowPicture> window;
    window.reserve(pictures.size());
    for (size_t i = 0; i < pictures.size(); ++i) {
        window.push_back({.display_order = static_cast<int64_t>(i), .stats = &pictures[i]});
    }
    // The stage hands over the buffers of the previous picture; what they hold must not count.
    std::vector<int64_t> workspace(pictures.size() * pictures[0].blocks.size(), 977);
    std::vector<int64_t> costs(3, -5);
    propagate_tpl(window, workspace, costs);
    return costs;
}

// A static scene in low delay, each picture predicted from the one before: every later
// picture's cost reaches the first, which then carries all of it.
void a_static_scene_makes_the_first_picture_carry_everything() {
    std::vector<TplStats> pictures{layout()};
    for (int64_t i = 1; i < 6; ++i) {
        pictures.push_back(predicted_from(i - 1));
    }
    std::vector<int64_t> const first = inherited(pictures);
    CHECK(sum(first) == int64_t{5} * cols * rows * intra);
    for (int64_t const cost : first) {
        CHECK(cost == int64_t{5} * intra);
    }
    std::vector<TplWindowPicture> window;
    window.reserve(3);
    for (size_t i = 0; i < 3; ++i) {
        window.push_back({.display_order = static_cast<int64_t>(i), .stats = &pictures[i]});
    }
    std::vector<int64_t> workspace;
    std::vector<int64_t> damped;
    propagate_tpl(window, workspace, damped, true);
    CHECK(sum(damped) == int64_t{cols} * rows * (intra + (intra / 2)));
    TplStats carrier = pictures[0];
    carrier.inherited = first;
    // r0 = 1/6 of the cost stays with the picture.
    CHECK(tpl_retained_q16(carrier) == 65536 / 6);
    // A picture nothing predicts from keeps all of its cost.
    TplStats last = pictures.back();
    last.inherited = inherited({pictures.back()});
    CHECK(tpl_retained_q16(last) == 65536);
}

// The pictures after a scene cut, a key and a picture predicted from it, give the pictures
// before the cut nothing.
void a_scene_cut_stops_propagation() {
    std::vector<TplStats> const before{layout(), predicted_from(0), predicted_from(1)};
    std::vector<TplStats> across = before;
    across.push_back(layout());
    across.push_back(predicted_from(3));
    CHECK(inherited(across) == inherited(before));
    CHECK(sum(inherited(before)) == int64_t{2} * cols * rows * intra);
}

// An object two blocks wide moves two blocks right between the pictures and covers background.
// The second picture predicts the object from where it was, codes the background it uncovers
// as intra, and predicts the rest in place: the background the object covers gets no credit,
// and the object gets its own.
void an_occluded_region_gets_no_credit() {
    std::vector<TplStats> pictures{layout(), predicted_from(0)};
    for (int row = 0; row < rows; ++row) {
        // Uncovered background.
        at(pictures[1], row, 0) = uncoded();
        at(pictures[1], row, 1) = uncoded();
        // The object.
        at(pictures[1], row, 2).mv = {.row = 0, .col = -2 * tpl_block_side};
        at(pictures[1], row, 3).mv = {.row = 0, .col = -2 * tpl_block_side};
    }
    std::vector<int64_t> const first = inherited(pictures);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            int64_t const cost = first[index(row, col)];
            CHECK(cost == (col == 2 || col == 3 ? 0 : int64_t{intra}));
        }
    }
}

// A vector between blocks splits the cost by area, and what lands outside the picture is lost.
void credit_splits_by_area() {
    std::vector<TplStats> pictures{layout(), layout()};
    pictures[1].references.push_back(0);
    TplBlock& block = at(pictures[1], 1, 1);
    block = {.intra_cost = intra, .inter_cost = 0, .mv = {.row = 8, .col = 4}, .reference = 0};
    TplBlock& edge = at(pictures[1], 0, 0);
    edge = {.intra_cost = intra, .inter_cost = 0, .mv = {.row = -8, .col = -8}, .reference = 0};
    std::vector<int64_t> const first = inherited(pictures);
    auto const cost = [&](int row, int col) {
        return first[index(row, col)];
    };
    // 12 x 8, 4 x 8, 12 x 8 and 4 x 8 of 256 samples.
    CHECK(cost(1, 1) == intra * 96 / 256);
    CHECK(cost(1, 2) == intra * 32 / 256);
    CHECK(cost(2, 1) == intra * 96 / 256);
    CHECK(cost(2, 2) == intra * 32 / 256);
    // Only the 8 x 8 corner of the edge block stays inside.
    CHECK(cost(0, 0) == intra * 64 / 256);
    CHECK(sum(first) == cost(1, 1) + cost(1, 2) + cost(2, 1) + cost(2, 2) + cost(0, 0));
}

// The picture's step is the leaf's times sqrt(r0): a quarter of the cost kept halves the step.
void the_picture_step_follows_the_square_root() {
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (int const leaf : {60, 150, 230}) {
            CHECK(tpl_picture_offset(65536, leaf, depth) == 0);
            int const offset = tpl_picture_offset(65536 / 4, leaf, depth);
            int64_t const half = ac_quant(leaf, 0, 0, depth) / 2;
            int64_t const step = ac_quant(leaf + offset, 0, 0, depth);
            int64_t const below = ac_quant(leaf + offset - 1, 0, 0, depth);
            int64_t const above = ac_quant(leaf + offset + 1, 0, 0, depth);
            CHECK(std::abs(step - half) <= std::abs(below - half));
            CHECK(std::abs(step - half) <= std::abs(above - half));
            int previous = 0;
            for (int retained = 65536; retained >= 64; retained /= 2) {
                int const less = tpl_picture_offset(retained, leaf, depth);
                CHECK(less <= previous);
                previous = less;
            }
        }
    }
}

void motion_windows_keep_the_coarsest_range() {
    for (int levels = 1; levels <= max_pyramid_levels; ++levels) {
        PictureFeatures speed;
        speed.motion_search_level = 3;
        speed.motion_search_radius = 8;
        MotionEstimationPlan const original = motion_estimation_plan(speed, levels);
        speed.motion_window_reduction = 1;
        MotionEstimationPlan const reduced = motion_estimation_plan(speed, levels);
        MotionEstimationPlan const analysis = lookahead_motion_plan(speed, levels);
        CHECK(original.radii.front().x == reduced.radii.front().x);
        CHECK(original.window_radius == 8);
        CHECK(reduced.window_radius == 4);
        CHECK(analysis.window_radius == 2);
        if (levels > 1) {
            CHECK(original.radii.back().x == 2);
            CHECK(reduced.radii.back().x == 1);
            CHECK(analysis.radii.back().x == 1);
        }
        if (levels == 3) {
            CHECK(original.radii[1].y == 3);
            CHECK(reduced.radii[1].y == 2);
            CHECK(analysis.radii[1].y == 2);
        }
    }
}

// Zero and the extra seed tie on one reference. On the other only the seed is exact.
// The final row and column of motion areas hold only some of the rectangles.
void motion_rectangles_keep_their_own_matches() {
    constexpr int stride = 160;
    constexpr int height = 128;
    std::vector<Sample> samples(static_cast<size_t>(stride) * height);
    std::vector<Sample> const zeros(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<Sample>((i % stride) + (2 * (i / stride)));
    }
    ConstPlaneView const texture(samples.data(), stride, stride, height);
    SearchPlane const source{.padded = texture.subview(5, 0, 144, 120)};
    SearchPlane const moved{.padded = texture.subview(0, 2, 144, 120)};
    SearchPlane const flat{.padded = ConstPlaneView(zeros.data(), stride, 144, 120)};
    constexpr FullpelMv shift{.row = -2, .col = 5};
    std::array const references{
        MotionReference{.ref = 3, .plane = moved, .pyramid = {moved}, .seed = shift},
        MotionReference{.ref = 1, .plane = flat, .pyramid = {flat}, .seed = shift},
    };
    constexpr PlaneRect rect{.x = 16, .y = 16, .width = 112, .height = 96};
    MotionEstimationPlan plan{.radii = {SearchRadius{}}, .window_radius = 0, .references = 2};
    SuperblockMotion motion;
    auto const estimate = [&] {
        motion.estimate(
            rect,
            source.padded,
            std::array{source},
            references,
            plan,
            scalar_motion_search_kernels
        );
    };
    estimate();
    CHECK(!motion.find_rectangle(1, 16, 16, 64, 32));
    plan.rectangles = true;
    estimate();
    for (int const side : {32, 64}) {
        for (int const w : {side, side / 2}) {
            int const h = w == side ? side / 2 : side;
            for (int y = rect.y; y + h <= rect.y + rect.height; y += h) {
                for (int x = rect.x; x + w <= rect.x + rect.width; x += w) {
                    auto const exact = checked_value(motion.find_rectangle(3, x, y, w, h));
                    CHECK(exact.mv == shift);
                    CHECK(exact.cost == 0);
                    auto const tied = checked_value(motion.find_rectangle(1, x, y, w, h));
                    CHECK(tied.mv == FullpelMv{});
                    CHECK(
                        tied.cost
                        == sad(source.padded.subview(x, y, w, h), flat.padded.subview(x, y, w, h))
                    );
                }
            }
        }
    }
    CHECK(!motion.find_rectangle(0, 16, 16, 64, 32));
    CHECK(!motion.find_rectangle(1, 24, 16, 64, 32));
    CHECK(!motion.find_rectangle(1, 16, 16, 32, 32));
    CHECK(!motion.find_rectangle(1, 80, 16, 64, 32));
    CHECK(!motion.find_rectangle(1, 16, 80, 32, 64));
    motion.clear();
    CHECK(!motion.find_rectangle(1, 16, 16, 64, 32));
    plan.lookahead = true;
    estimate();
    CHECK(!motion.find_rectangle(1, 16, 16, 64, 32));
}

// With tied SADs and zero radii the kept vectors reveal the distinct seeds in search order.
void global_motion_follows_the_area_centre() {
    std::vector<Sample> const samples(size_t{128} * 128);
    SearchPlane const plane{.padded = ConstPlaneView(samples.data(), 128, 128, 128)};
    constexpr PlaneRect rect{.x = 16, .y = 16, .width = 88, .height = 88};
    constexpr FullpelMv scroll{.row = 1, .col = -1};
    constexpr int one = warpedmodel_one;
    constexpr WarpModel turn = rot_zoom_model(one / 2, -one / 2, one, one / 16);
    constexpr WarpModel same = rot_zoom_model(-one, one, one, 0);
    constexpr WarpModel far = rot_zoom_model(128 * one, -128 * one, one, 0);
    SkipHistory const empty;
    SkipHistory first;
    SkipHistory stable;
    first.reset(128, 128);
    stable.reset(128, 128);
    for (int y = 16; y < 80; y += 16) {
        for (int x = 16; x < 80; x += 16) {
            first.update(x, y, empty, {}, true);
            stable.update(x, y, first, {}, true);
        }
    }
    auto const reference = [&](int ref, WarpModel const* global) {
        return MotionReference{
            .ref = ref,
            .plane = plane,
            .pyramid = {plane},
            .seed = scroll,
            .global = global,
        };
    };
    std::array const references{
        reference(0, &turn),
        reference(1, &same),
        reference(2, nullptr),
        reference(3, &far),
        MotionReference{
            .ref = 4,
            .plane = plane,
            .pyramid = {plane},
            .history = &stable,
            .global = &turn,
        },
    };
    SuperblockMotion motion;
    motion.estimate(
        rect,
        plane.padded,
        std::array{plane},
        references,
        {.radii = {SearchRadius{}}, .keep = 3, .window_radius = 0},
        scalar_motion_search_kernels
    );
    auto const matches = [&](int ref, int x, int y, auto const& expected) {
        auto const result = checked_value(motion.find(ref, x, y, 8, 8));
        return std::ranges::equal(result.area, expected, {}, &FullpelMatch::mv);
    };
    // The full and edge areas are centred at 47 and 91. A turn adds (y/16, -x/16)
    // to the half-sample translation.
    for (int const y : {16, 80}) {
        for (int const x : {16, 80}) {
            FullpelMv const mv{.row = x == 16 ? -3 : -6, .col = y == 16 ? 3 : 6};
            CHECK(matches(0, x, y, std::array{FullpelMv{}, scroll, mv}));
            CHECK(matches(1, x, y, std::array{FullpelMv{}, scroll}));
            CHECK(matches(2, x, y, std::array{FullpelMv{}, scroll}));
        }
    }
    FullpelMv const clipped{.row = -76, .col = 20};
    CHECK(matches(3, 80, 80, std::array{FullpelMv{}, scroll, clipped}));
    // A stable complete area verifies zero alone. Partial areas still search the model.
    CHECK(matches(4, 16, 16, std::array{FullpelMv{}}));
    CHECK(matches(4, 80, 80, std::array{FullpelMv{}, FullpelMv{.row = -6, .col = 6}}));
}

// Compare the shared transform with three predictions and three complete residual transforms.
// The tiles of a block can favour different predictors, especially on the last row or column.
void shared_intra_satd_matches_separate_predictions() {
    std::mt19937 rng(123); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve}) {
        std::uniform_int_distribution<int> sample(0, max_sample(depth));
        auto const next = [&] {
            return static_cast<Sample>(sample(rng));
        };
        for (int const width : {8, 16}) {
            for (int const height : {8, 16}) {
                std::array<Sample, 16> top{};
                std::array<Sample, 16> side{};
                ConstIntraEdge const above(top, 0);
                ConstIntraEdge const left(side, 0);
                std::array<Sample, 256> pixels{};
                std::array<Sample, 256> predicted{};
                std::array<Residual, 256> diff{};
                ConstPlaneView const source(pixels.data(), 16, width, height);
                PlaneView const prediction(predicted.data(), 16, width, height);
                ResidualView const residual(diff.data(), 16, width, height);
                for (int i = 0; i < 50; ++i) {
                    std::ranges::generate(top, next);
                    std::ranges::generate(side, next);
                    std::ranges::generate(pixels, next);
                    auto const cost = [&](IntraPredictFn predict) {
                        predict(prediction, above, left, depth);
                        compute_residual(source, prediction, residual);
                        return hadamard_satd(residual);
                    };
                    int64_t const constant = cost(predict_dc);
                    Sample const dc = predicted.front();
                    int64_t const expected = std::min({constant, cost(predict_v), cost(predict_h)});
                    CHECK(std::cmp_equal(min_dc_v_h_satd(source, dc, top, side), expected));
                }
            }
        }
    }
}

// The analysis on real samples: a textured picture and the same picture moved 8 samples right
// and 4 down. The moved picture finds the motion in its reference's source and predicts its
// inside blocks better than intra does.
void the_analysis_finds_motion_between_sources() {
    EncoderConfig config;
    config.width = 256;
    config.height = 128;
    config.thread_count = 1;
    config.lookahead = 4;
    config.lookahead_tools.tpl = true;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto const make = [&](int dx, int dy, int64_t display_order) {
        auto source =
            Picture::create(sequence->width, sequence->height, sequence->format, sequence->border);
        CHECK(source.has_value());
        PlaneView const luma = source->coded_plane(0);
        for (int y = 0; y < luma.height; ++y) {
            for (int x = 0; x < luma.width; ++x) {
                // A hash of the position the sample shows, smoothed a little.
                auto const u = static_cast<uint32_t>(x - dx);
                auto const v = static_cast<uint32_t>(y - dy);
                uint32_t hash = ((u / 2) * 2654435761U) ^ ((v / 2) * 0x85EBCA6BU);
                hash ^= hash >> 15;
                hash *= 0xC2B2AE35U;
                hash ^= hash >> 13;
                luma.row(y)[static_cast<size_t>(x)] =
                    static_cast<Sample>(64 + ((hash >> 12) & 127));
            }
        }
        PictureControl picture(*sequence, std::move(*source), 0);
        picture.display_order = display_order;
        extend_borders(picture.source);
        picture.source_pyramid.build(
            std::as_const(picture.source).coded_plane(0),
            motion_kernels(*sequence->kernels)
        );
        return picture;
    };
    PictureControl const reference = make(0, 0, 0);
    PictureControl moved = make(8, 4, 1);
    moved.lookahead_sources.push_back({.display_order = 0, .picture = &reference});
    moved.tpl.references.push_back(0);
    SuperblockMotion motion;
    for (int strip = 0; strip < tpl_strip_count(*sequence); ++strip) {
        analyse_tpl_strip(*sequence, moved, strip, motion);
    }
    // The scratch still holds the last complete area.
    CHECK(motion.find(0, 192, 64, 16, 16));
    CHECK(!motion.find(0, 192, 64, 8, 8));
    CHECK(!motion.find(0, 192, 64, 32, 32));
    int inside = 0;
    int found = 0;
    for (int row = 1; row + 1 < moved.tpl.rows; ++row) {
        for (int col = 1; col + 1 < moved.tpl.cols; ++col) {
            TplBlock const& block =
                moved.tpl.blocks
                    [(static_cast<size_t>(row) * static_cast<size_t>(moved.tpl.cols))
                     + static_cast<size_t>(col)];
            ++inside;
            if (block.reference == 0 && block.mv == TplMv{.row = -4, .col = -8}
                && block.inter_cost * 4 < block.intra_cost) {
                ++found;
            }
        }
    }
    CHECK(found == inside);
}

// Of two superblocks, the one the later pictures inherit from is coded finer and the one they
// do not coarser: by qindex offsets in steps of 4 with delta q, by lambda scales without. When
// the model sets only picture quantizers, or the picture is above the lowest layer, there are
// no priors.
void the_priors_favour_what_is_inherited() {
    struct Mode {
        bool delta_q;
        bool superblocks;
        bool bounded = false;
    };

    for (Mode const mode : {
             Mode{.delta_q = true, .superblocks = true},
             Mode{.delta_q = true, .superblocks = true, .bounded = true},
             Mode{.delta_q = false, .superblocks = true},
             Mode{.delta_q = true, .superblocks = false},
         }) {
        EncoderConfig config;
        config.width = 128;
        config.height = 64;
        config.thread_count = 1;
        config.superblock_size = 64;
        config.lookahead = 4;
        config.lookahead_tools.tpl = true;
        config.lookahead_tools.delta_q = mode.delta_q;
        config.lookahead_tools.tpl_superblocks = mode.superblocks && !mode.bounded;
        config.lookahead_tools.tpl_bounded = mode.bounded;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (!sequence) {
            return;
        }
        auto source =
            Picture::create(sequence->width, sequence->height, sequence->format, sequence->border);
        CHECK(source.has_value());
        PictureControl picture(*sequence, std::move(*source), 0);
        picture.qindex = 120;
        std::vector<SuperblockCell> priors(5, SuperblockCell{.lambda_scale_q4 = 3});
        tpl_superblock_priors(*sequence, picture, priors);
        // Not propagated yet: no priors.
        CHECK(priors.empty());
        TplStats& stats = picture.tpl;
        CHECK(stats.cols == 8);
        CHECK(stats.rows == 4);
        // The top three block rows of the left superblock hand on three times their cost; the
        // rest of the picture hands on nothing.
        stats.inherited.assign(stats.blocks.size(), 0);
        for (int row = 0; row < stats.rows; ++row) {
            for (int col = 0; col < stats.cols; ++col) {
                size_t const at = (static_cast<size_t>(row) * static_cast<size_t>(stats.cols))
                                  + static_cast<size_t>(col);
                stats.blocks[at].intra_cost = intra;
                stats.inherited[at] = col < 4 && row < 3 ? 3 * int64_t{intra} : 0;
            }
        }
        tpl_superblock_priors(*sequence, picture, priors);
        if (mode.bounded) {
            stats.damped = stats.inherited;
            // No filter matches, then a reliable prediction on both halves.
            tpl_superblock_priors(*sequence, picture, priors);
            CHECK(priors[0].qindex_offset == 0);
            CHECK(priors[1].qindex_offset == 0);
            stats.filter_error.assign(stats.blocks.size(), 31);
            tpl_superblock_priors(*sequence, picture, priors);
            CHECK(priors[0].qindex_offset == -4);
            CHECK(priors[1].qindex_offset == 4);
        }
        if (!mode.superblocks) {
            CHECK(priors.empty());
            continue;
        }
        CHECK(priors.size() == 2);
        if (priors.size() != 2) {
            return;
        }
        SuperblockCell const left = priors[static_cast<size_t>(sequence->superblock_index(0, 0))];
        SuperblockCell const right = priors[static_cast<size_t>(sequence->superblock_index(0, 1))];
        if (mode.delta_q) {
            CHECK(left.qindex_offset < 0);
            CHECK(right.qindex_offset > 0);
            // The step follows the fourth root of r_sb / r, 0.90 on the left and 1.21 on the
            // right: a third of a doubling of the step at most, where the square root of the
            // right's 2.1 would take more than half of one.
            CHECK(left.qindex_offset == -tpl_delta_q_step);
            CHECK(right.qindex_offset <= 2 * tpl_delta_q_step);
            CHECK(left.qindex_offset % tpl_delta_q_step == 0);
            CHECK(right.qindex_offset % tpl_delta_q_step == 0);
            CHECK(right.qindex_offset <= tpl_max_delta_q);
            CHECK(left.qindex_offset >= -tpl_max_delta_q);
        } else {
            // r is 32 / 68. r_sb / r is (16 / 52) / r on the left and 1 / r on the right: 10 and 34
            // sixteenths, the second clamped to 24.
            CHECK(left.lambda_scale_q4 == 10);
            CHECK(right.lambda_scale_q4 == 24);
            CHECK(left.qindex_offset == 0);
            CHECK(right.qindex_offset == 0);
        }
        // Only the lowest layer has priors.
        picture.temporal_layer = 1;
        tpl_superblock_priors(*sequence, picture, priors);
        CHECK(priors.empty());
    }
}

// A picture holds the model's arrays only when the sequence runs the model, and holds them from
// the start, so that analysing and propagating a picture allocates nothing.
void the_model_allocates_only_when_it_runs() {
    for (bool const tpl : {false, true}) {
        EncoderConfig config;
        config.width = 1920;
        config.height = 1080;
        config.thread_count = 1;
        config.lookahead = 16;
        config.lookahead_tools.tpl = tpl;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (!sequence) {
            return;
        }
        TplStats const stats = tpl_layout(*sequence);
        // 120 x 68 blocks of 16 bytes.
        CHECK(stats.blocks.size() == (tpl ? size_t{120} * 68 : 0));
        CHECK(stats.blocks.size() == (tpl ? tpl_block_count(*sequence) : 0));
        CHECK(stats.inherited.capacity() == stats.blocks.size());
        static_assert(sizeof(TplBlock) == 16);
    }
}

} // namespace

int main() {
    a_static_scene_makes_the_first_picture_carry_everything();
    a_scene_cut_stops_propagation();
    an_occluded_region_gets_no_credit();
    credit_splits_by_area();
    the_picture_step_follows_the_square_root();
    motion_windows_keep_the_coarsest_range();
    shared_intra_satd_matches_separate_predictions();
    motion_rectangles_keep_their_own_matches();
    global_motion_follows_the_area_centre();
    the_analysis_finds_motion_between_sources();
    the_priors_favour_what_is_inherited();
    the_model_allocates_only_when_it_runs();
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
