#include "Codec/candidate_policy.hpp"
#include "Codec/temporal_search.hpp"
#include "Codec/tpl.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::FullpelMv;
using nyav2::Mv;
using nyav2::projected_partition_support;
using nyav2::SkipHistory;
using nyav2::TplBlock;
using nyav2::translation_seed;

void lookahead_finds_coherent_boundaries() {
    nyav2::TplStats stats;
    stats.cols = 8;
    stats.rows = 4;
    stats.blocks.assign(32, TplBlock{.intra_cost = 32, .inter_cost = 1, .mv = {}, .reference = 0});
    nyav2::PlaneRect const left{.x = 0, .y = 0, .width = 64, .height = 64};
    nyav2::PlaneRect const right{.x = 64, .y = 0, .width = 64, .height = 64};
    CHECK(!has_motion_boundary(stats, right));
    stats.blocks[6].mv.col = 5;
    CHECK(!has_motion_boundary(stats, right));
    stats.blocks[14].mv.col = 6;
    CHECK(has_motion_boundary(stats, right));
    CHECK(!has_motion_boundary(stats, left));
    stats.blocks[14].inter_cost = 24;
    CHECK(!has_motion_boundary(stats, right));
    stats.blocks[16].reference = 1;
    stats.blocks[17].reference = 1;
    CHECK(has_motion_boundary(stats, left));
    CHECK(!has_motion_boundary(stats, {.x = 0, .y = 0, .width = 64, .height = 40}));
}

void translations_need_agreement() {
    std::array<TplBlock, 32> blocks{};
    CHECK(translation_seed(blocks, 0) == FullpelMv{});
    TplBlock const
        slide{.intra_cost = 100, .inter_cost = 4, .mv = {.row = -8, .col = 20}, .reference = 1};
    std::fill_n(blocks.begin(), 8, slide);
    FullpelMv const expected{.row = -8, .col = 20};
    CHECK(translation_seed(blocks, 1) == expected);
    CHECK(translation_seed(blocks, 0) == FullpelMv{});
    blocks[0].inter_cost = 51;
    CHECK(translation_seed(blocks, 1) == FullpelMv{});
    blocks[0] = slide;
    TplBlock other = slide;
    other.mv.row = 8;
    std::fill_n(blocks.begin() + 8, 8, other);
    CHECK(translation_seed(blocks, 1) == FullpelMv{});
    blocks[16] = slide;
    CHECK(translation_seed(blocks, 1) == expected);
    blocks.fill(slide);
    for (auto& block : blocks) {
        block.mv = {.col = 4};
    }
    CHECK(translation_seed(blocks, 1) == FullpelMv{});
}

void partition_history_tracks_the_chosen_vector() {
    // Five columns of 16x16 entries, including the partial right edge.
    std::array<uint8_t, 20> sides{};
    sides.fill(64);
    nyav2::SearchRect const block{.x = 16, .y = 0, .width = 32, .height = 32};
    auto const supported = [&](Mv mv) {
        return projected_partition_support(sides, 72, 64, block, mv);
    };
    CHECK(supported({}));
    CHECK(supported({.col = -128}));
    CHECK(!supported({.col = -129}));
    CHECK(!supported({.row = -1}));
    CHECK(supported({.col = 192}));
    CHECK(!supported({.col = 193}));
    CHECK(!projected_partition_support({}, 72, 64, block, {}));
    CHECK(!projected_partition_support(sides, 72, 64, {.width = 32, .height = 16}, {}));
    // The bottom right quadrant centre crosses from column 2 to 3 at +8 pixels.
    sides[8] = 16;
    CHECK(supported({.col = 63}));
    CHECK(!supported({.col = 64}));
    sides[8] = 32;
    CHECK(supported({.col = 64}));
    CHECK(!projected_partition_support(sides, 72, 64, {.width = 64, .height = 64}, {}));
    CHECK(projected_partition_support(sides, 72, 64, {.width = 16, .height = 16}, {}));
}

SkipHistory step(SkipHistory const& previous, bool skip, Mv mv = {}) {
    SkipHistory result;
    result.reset(72, 32);
    for (int y = 0; y < 32; y += 16) {
        for (int x = 0; x < 72; x += 16) {
            result.update(x, y, previous, mv, skip);
        }
    }
    return result;
}

void confidence_follows_the_reference() {
    auto const strong = [](SkipHistory const& map) {
        return map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {}, 1024, BitDepth::Eight);
    };
    SkipHistory const empty;
    CHECK(!strong(empty));
    SkipHistory const once = step(empty, true);
    CHECK(!strong(once));
    SkipHistory const twice = step(once, true);
    CHECK(strong(twice));
    CHECK(!strong(step(twice, false)));
    SkipHistory const saturated = step(step(twice, true), true);
    SkipHistory const decayed = step(saturated, false);
    CHECK(strong(decayed));
    CHECK(!strong(step(decayed, false)));
    CHECK(!strong(step(once, true, {.col = -65})));
    CHECK(strong(step(once, true, {.col = -64})));

    SkipHistory moved;
    moved.reset(72, 32);
    moved.update(16, 0, once, {.col = -128}, true);
    CHECK(
        moved.stable({.x = 0, .y = 0, .width = 16, .height = 16}, {.col = 128}, 0, BitDepth::Ten)
    );
    CHECK(
        !moved.stable({.x = 0, .y = 0, .width = 16, .height = 16}, {.col = 127}, 0, BitDepth::Ten)
    );
    CHECK(
        !moved.stable({.x = 0, .y = 0, .width = 16, .height = 16}, {.col = 129}, 0, BitDepth::Ten)
    );
    CHECK(!moved.stable({.x = 0, .y = 0, .width = 16, .height = 16}, {}, 0, BitDepth::Ten));
    moved.reset(72, 32);
    CHECK(
        !moved.stable({.x = 0, .y = 0, .width = 16, .height = 16}, {.col = 128}, 0, BitDepth::Ten)
    );
}

void stale_or_incomplete_matches_fall_back() {
    SkipHistory const map = step(step({}, true), true);
    CHECK(map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {}, 4096, BitDepth::Ten));
    CHECK(!map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {}, 4097, BitDepth::Ten));
    CHECK(!map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {}, 4096, BitDepth::Eight));
    CHECK(map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {}, 16384, BitDepth::Twelve));
    CHECK(!map.stable({.x = 0, .y = 0, .width = 32, .height = 16}, {}, 0, BitDepth::Eight));
    CHECK(!map.stable({.x = 16, .y = 0, .width = 32, .height = 32}, {}, 0, BitDepth::Eight));
    CHECK(!map.stable({.x = 0, .y = 0, .width = 8, .height = 8}, {}, 0, BitDepth::Eight));
    CHECK(!map.stable({.x = 64, .y = 0, .width = 16, .height = 16}, {}, 0, BitDepth::Eight));
    CHECK(
        !map.stable({.x = 32, .y = 0, .width = 32, .height = 32}, {.col = 1}, 0, BitDepth::Eight)
    );
    CHECK(
        !map.stable({.x = 0, .y = 0, .width = 32, .height = 32}, {.row = -1}, 0, BitDepth::Eight)
    );
}

void one_changed_cell_reopens_the_area() {
    using namespace nyav2;
    SkipHistory const empty;
    SkipHistory first;
    SkipHistory second;
    first.reset(80, 64);
    second.reset(80, 64);
    for (int y = 0; y < 64; y += 16) {
        for (int x = 0; x < 80; x += 16) {
            first.update(x, y, empty, {}, true);
            second.update(x, y, first, {}, true);
        }
    }
    std::vector<Sample> const source(size_t{80} * 64, 100);
    // Keep eight samples of filter padding on each side.
    std::vector<Sample> samples(size_t{96} * 80, 100);
    SearchPlane const plane{.padded = ConstPlaneView(source.data(), 80, 80, 64)};
    SearchPlane const ref{
        .padded = ConstPlaneView(samples.data(), 96, 96, 80),
        .border_x = 8,
        .border_y = 8,
    };
    FullpelMv const shift{.col = 16};
    std::array references{
        MotionReference{
            .ref = 0,
            .plane = ref,
            .pyramid = {ref},
            .seed = shift,
            .history = &second,
        },
    };
    MotionEstimationPlan plan{.radii = {SearchRadius{}}, .window_radius = 0, .rectangles = true};
    SuperblockMotion motion;
    auto const measure = [&] {
        motion.estimate(
            {.x = 0, .y = 0, .width = 64, .height = 64},
            plane.padded,
            std::array{plane},
            references,
            plan,
            scalar_motion_search_kernels
        );
        return checked_value(motion.find(0, 0, 0, 64, 64)).match;
    };
    // Normally zero wins ties. A trusted seed supplies all sizes in one pass.
    CHECK(measure().mv == shift);
    CHECK(checked_value(motion.find_rectangle(0, 0, 0, 64, 32)).mv == shift);
    references[0].history = &first;
    CHECK(measure().mv == FullpelMv{});
    references[0].history = &second;
    // The change is tiny as an area mean, but above the local 8x8 limit.
    for (size_t y = 0; y < 8; ++y) {
        for (size_t x = 64; x < 72; ++x) {
            samples[((y + 8) * 96) + x + 8] = 102;
        }
    }
    CHECK(measure().mv == FullpelMv{});
    CHECK(checked_value(motion.find_rectangle(0, 0, 0, 64, 32)).mv == FullpelMv{});
    plan.depth = BitDepth::Ten;
    auto const scaled = measure();
    CHECK(scaled.mv == shift);
    CHECK(scaled.cost == 128);
    CHECK(checked_value(motion.find(0, 48, 0, 8, 8)).match.cost == 128);
    CHECK(checked_value(motion.find(0, 48, 8, 8, 8)).match.cost == 0);
}

void only_the_best_reference_can_narrow_search() {
    nyav2::DecisionPicture picture;
    picture.speed.inter_reference_count = 3;
    picture.speed.inter_exact_count = 5;
    picture.speed.inter_predictor_count = 2;
    nyav2::InterFeatures request;
    request.block.picture = &picture;
    request.references = {
        {.ref = 0, .searched = true, .sad = 24},
        {.ref = 1, .searched = true, .sad = 16, .stable = true},
        {.ref = 2},
    };
    auto const answer = [&] {
        return nyav2::PresetPolicy{}.inter_references(request);
    };
    CHECK(answer().items.size() == 3);
    picture.speed.temporal_reuse = 1;
    auto const limited = answer();
    CHECK(limited.items.size() == 1);
    CHECK(limited.items.front() == 1);
    CHECK(limited.exact_count == 2);
    CHECK(limited.refine_count == 2);
    picture.speed.inter_exact_count = 1;
    CHECK(answer().exact_count == 1);
    request.references[0].sad = 12;
    CHECK(answer().items.size() == 3);
}

} // namespace

int main() {
    lookahead_finds_coherent_boundaries();
    translations_need_agreement();
    partition_history_tracks_the_chosen_vector();
    confidence_follows_the_reference();
    stale_or_incomplete_matches_fall_back();
    only_the_best_reference_can_narrow_search();
    one_changed_cell_reopens_the_area();
    return check_result();
}
