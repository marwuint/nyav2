#include "Codec/first_pass.hpp"
#include "Codec/scene_detection.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// What the scene detector promises: which pictures it names the first of a scene, which it
// explains as a flash or a fade, and what it leaves alone. The detector reads only the costs and
// the regions of each picture's first pass, so the pictures here are made by hand.
namespace {

using namespace nyav2;

constexpr uint32_t region_samples = 256;
constexpr int64_t intra = 10000;
// A picture that predicting from the one before it makes cheap (20% of its cost by itself), and
// one that it does not.
constexpr int64_t cheap_inter = 2000;
constexpr int64_t dear_inter = 9500;

using Means = std::array<uint8_t, scene_region_count>;

Means uniform(uint8_t level) {
    Means means;
    means.fill(level);
    return means;
}

// The first `count` regions at `moved`, the rest at `level`.
Means partly(int count, uint8_t level, uint8_t moved) {
    Means means = uniform(level);
    for (int region = 0; region < count; ++region) {
        means[static_cast<size_t>(region)] = moved;
    }
    return means;
}

// A picture each of whose regions is flat at the given level, with the given costs.
FirstPassPicture picture(Means const& means, int64_t intra_cost, int64_t inter_cost) {
    FirstPassPicture made;
    int64_t total = 0;
    for (size_t region = 0; region < means.size(); ++region) {
        RegionHistogram& histogram = made.regions[region];
        histogram.bins[means[region]] = region_samples;
        histogram.samples = region_samples;
        histogram.mean = means[region];
        total += means[region];
    }
    made.stats.blocks = 100;
    made.stats.intra_cost = intra_cost;
    made.stats.inter_cost = inter_cost;
    made.stats.intra_blocks = 100;
    made.stats.mean = static_cast<uint8_t>(total / scene_region_count);
    return made;
}

FirstPassPicture flat(uint8_t level, int64_t inter_cost = cheap_inter) {
    return picture(uniform(level), intra, inter_cost);
}

// What the detector says of each picture of `stream`, in order, each judged with the one after
// it and the last with none, as the encoder does it.
std::vector<SceneChange> judge_all(
    SceneConfig const& config,
    std::vector<FirstPassPicture> const& stream
) {
    SceneDetector detector(config);
    std::vector<SceneChange> changes;
    for (size_t index = 0; index < stream.size(); ++index) {
        FirstPassPicture const* const next =
            index + 1 < stream.size() ? &stream[index + 1] : nullptr;
        changes.push_back(detector.judge(stream[index], next));
    }
    return changes;
}

// A picture of a scene that predicting from the one before it makes free, which no threshold
// below 100 calls a cut.
FirstPassPicture quiet(uint8_t level) {
    return picture(uniform(level), 1000, 0);
}

using Changes = std::vector<SceneChange>;
constexpr SceneChange none = SceneChange::None;
constexpr SceneChange cut = SceneChange::Cut;
constexpr SceneChange flash = SceneChange::Flash;
constexpr SceneChange fade = SceneChange::Fade;

// --- Configuration ------------------------------------------------------------------------------

// The threshold is a percentage.
void the_threshold_is_a_percentage() {
    CHECK(is_valid(SceneConfig{}));
    CHECK(is_valid(SceneConfig{.threshold = 0}));
    CHECK(is_valid(SceneConfig{.threshold = 100}));
    CHECK(!is_valid(SceneConfig{.threshold = -1}));
    CHECK(!is_valid(SceneConfig{.threshold = 101}));
}

// --- Nothing happens ----------------------------------------------------------------------------

// The first picture of a stream is no change, however its costs look, with a picture after it or
// without.
void the_first_picture_is_no_change() {
    FirstPassPicture const first = flat(100, dear_inter);
    FirstPassPicture const second = flat(200, dear_inter);
    SceneDetector with_next(SceneConfig{});
    CHECK(with_next.judge(first, &second) == none);
    SceneDetector alone(SceneConfig{});
    CHECK(alone.judge(first, nullptr) == none);
}

// Content that stays as it is, and is predicted well, is never a change.
void steady_content_is_no_change() {
    std::vector<FirstPassPicture> const stream(8, flat(120));
    CHECK(judge_all({}, stream) == Changes(8, none));
}

// Content that moves a lot but whose brightness stays is predicted well enough, and its
// histograms stay: no change.
void well_predicted_content_is_no_change_even_when_the_costs_vary() {
    std::vector<FirstPassPicture> const stream{
        flat(120, 1000),
        flat(120, 4000),
        flat(120, 7900),
        flat(120, 500),
        flat(120, 7000),
    };
    CHECK(judge_all({}, stream) == Changes(5, none));
}

// --- The cost test
// ------------------------------------------------------------------------------------

// A picture whose prediction from the one before costs nearly what coding it by itself does,
// and whose brightness jumped, is the first of a scene.
void a_picture_that_prediction_does_not_help_is_a_cut() {
    std::vector<FirstPassPicture> const
        stream{flat(50), flat(200, dear_inter), flat(200), flat(200)};
    CHECK(judge_all({}, stream) == Changes({none, cut, none, none}));
}

// A cut needs inter_cost >= (100 - threshold)% of intra_cost, exactly: one unit under is no cut.
void the_cost_test_is_exact_at_the_threshold() {
    for (int const threshold : {10, 20, 50, 90}) {
        int64_t const needed = 1000 * (100 - threshold) / 100;
        SceneConfig const config{.threshold = threshold};
        auto const stream = [&](int64_t inter_cost) {
            return std::vector<FirstPassPicture>{
                flat(50),
                picture(uniform(200), 1000, inter_cost),
                quiet(200),
            };
        };
        CHECK(judge_all(config, stream(needed)) == Changes({none, cut, none}));
        CHECK(judge_all(config, stream(needed - 1)) == Changes({none, none, none}));
        CHECK(judge_all(config, stream(1000)) == Changes({none, cut, none}));
    }
}

// A mixture of black and white lets the mean move several levels while the histograms
// stay similar. Only the cost test can name a cut in these pictures.
FirstPassPicture mixed(uint8_t mean, int64_t intra_cost, int64_t inter_cost, int32_t intra_blocks) {
    FirstPassPicture made;
    made.stats = {
        .blocks = 1980,
        .intra_cost = intra_cost,
        .inter_cost = inter_cost,
        .intra_blocks = intra_blocks,
        .mean = mean,
    };
    for (RegionHistogram& region : made.regions) {
        region.samples = 255;
        region.mean = mean;
        region.bins[0] = 255U - mean;
        region.bins[255] = mean;
    }
    return made;
}

void a_duplicate_then_fast_motion_is_one_scene() {
    // The first five pictures of overgeared_vortex, with the measured costs and means.
    std::vector<FirstPassPicture> const stream{
        mixed(155, 17383804, 17383804, 1980),
        mixed(155, 17383804, 0, 0),
        mixed(150, 16791790, 15734068, 1549),
        mixed(139, 15999257, 14601546, 1476),
        mixed(138, 15609852, 7561915, 335),
    };
    CHECK(judge_all({}, stream) == Changes({none, none, cut, cut, none}));
    SceneDetector detector({});
    for (size_t i = 0; i < stream.size(); ++i) {
        FirstPassPicture const* next = i + 1 < stream.size() ? &stream[i + 1] : nullptr;
        CHECK(detector.judge(stream[i], next, {.distance = static_cast<int64_t>(i)}) == none);
    }
}

void the_cost_threshold_grows_from_the_last_key() {
    auto const check = [](SceneTiming timing, int64_t required) {
        for (int64_t const cost : {required - 1, required}) {
            SceneDetector detector({});
            FirstPassPicture const candidate = flat(200, cost);
            FirstPassPicture const after = flat(200);
            CHECK(detector.judge(flat(50), &candidate) == none);
            CHECK(detector.judge(candidate, &after, timing) == (cost == required ? cut : none));
        }
    };
    check({.distance = 2}, 9875);
    check({.distance = 10}, 9800);
    check({.distance = 25}, 9500);
    check({.distance = 100}, 9000);
    check({.distance = 250}, 8000);
    check({.distance = 8, .key_interval = 80}, 9500);
    check({.distance = 6, .min_key_interval = 12, .key_interval = 36}, 9750);
    check({.distance = 24, .min_key_interval = 12, .key_interval = 36}, 8750);
    check({.distance = 6, .min_key_interval = 12, .key_interval = 12}, 9000);
}

void a_hard_cut_can_follow_a_key_by_two_pictures() {
    FirstPassPicture const first = flat(50);
    FirstPassPicture const duplicate = flat(50, 0);
    FirstPassPicture const hard = flat(200, dear_inter);
    FirstPassPicture const after = flat(200);
    for (int const threshold : {0, 20}) {
        SceneDetector detector({.threshold = threshold});
        CHECK(detector.judge(first, &duplicate) == none);
        CHECK(detector.judge(duplicate, &hard, {.distance = 1}) == none);
        CHECK(detector.judge(hard, &after, {.distance = 2}) == cut);
    }
}

// Cost alone misses this early edit. Good prediction after the candidate can
// confirm it, while a return to the older reference argues against it.
void a_following_window_can_confirm_a_cut() {
    std::array<PassRecord, 16> records{};
    FirstPassPicture after = flat(200, 4500);
    after.stats.intra_blocks = 2;
    for (PassRecord& record : records) {
        record.stats = after.stats;
    }
    auto const result = [&](size_t count, int wins, int64_t cost) {
        SceneDetector detector({});
        FirstPassPicture candidate = flat(200, cost);
        candidate.second_ref_blocks = wins;
        CHECK(detector.judge(flat(50), &candidate) == none);
        return detector.judge(candidate, &after, {.distance = 5}, std::span(records).first(count));
    };
    CHECK(result(1, 0, 9800) == none);
    for (size_t const count : {3U, 8U, 16U}) {
        CHECK(result(count, 9, 9800) == cut);
        CHECK(result(count, 10, 9800) == none);
    }
    after.second_ref_blocks = 10;
    CHECK(result(16, 0, 9800) == none);
    after.second_ref_blocks = 0;
    records[2].stats.intra_blocks = 100;
    CHECK(result(16, 0, 9800) == none);
    // A hard cut into fast motion survives a failed boost test.
    CHECK(result(16, 0, 9950) == cut);
}

void a_flash_can_return_to_a_different_brightness() {
    FirstPassPicture const before = flat(100);
    FirstPassPicture const during = flat(210, intra);
    FirstPassPicture back = flat(110, intra);
    back.second_ref_blocks = 70;
    back.second_ref_cost = intra / 2;
    SceneDetector detector({});
    CHECK(!detector.needs_reference(before.stats, nullptr));
    CHECK(detector.needs_reference(before.stats, &during.stats));
    CHECK(detector.needs_reference(during.stats, nullptr));
    CHECK(!SceneDetector({.enabled = false}).needs_reference(during.stats, nullptr));
    CHECK(!SceneDetector({.threshold = 0}).needs_reference(during.stats, nullptr));
    CHECK(detector.judge(before, &during) == none);
    CHECK(detector.judge(during, &back, {.distance = 8}) == flash);
    CHECK(detector.judge(back, nullptr, {.distance = 9}) == none);
}

void two_pictures_of_flash_are_one_transition() {
    FirstPassPicture const before = flat(100);
    FirstPassPicture const during = flat(210, intra);
    FirstPassPicture const repeat = flat(210, 0);
    FirstPassPicture const back = flat(100, intra);
    std::array<PassRecord, 2> records{};
    records[0].stats = repeat.stats;
    records[1].stats = back.stats;
    SceneDetector detector({});
    CHECK(detector.judge(before, &during) == none);
    CHECK(detector.judge(during, &repeat, {.distance = 8}, records) == flash);
    CHECK(detector.judge(repeat, &back, {.distance = 9}) == flash);
    CHECK(detector.judge(back, nullptr, {.distance = 10}) == none);

    SceneDetector different({});
    records[0].stats.intra_cost = 0;
    FirstPassPicture const flat_next = picture(uniform(210), 0, 0);
    CHECK(different.judge(before, &during) == none);
    CHECK(different.judge(during, &flat_next, {.distance = 8}, records) == cut);
}

void motion_resuming_after_a_hold_is_no_cut() {
    FirstPassPicture const held = mixed(155, 17383804, 0, 0);
    FirstPassPicture const resumed = mixed(150, 16791790, 15734068, 1549);
    FirstPassPicture const after = mixed(139, 15999257, 14601546, 1476);
    std::array<PassRecord, 1> following{};
    following[0].stats = after.stats;
    SceneDetector detector({});
    CHECK(detector.judge(held, &resumed) == none);
    CHECK(detector.judge(resumed, &after, {.distance = 250}, following) == none);
}

void fading_texture_and_luma_together_clear_a_cut() {
    FirstPassPicture const black = picture(uniform(16), 0, 0);
    FirstPassPicture const first = picture(uniform(22), 1000, 1000);
    FirstPassPicture const second = picture(uniform(28), 2000, 2000);
    CHECK(judge_all({}, {black, first, second})[1] == fade);
    CHECK(judge_all({}, {second, first, black})[1] == fade);
}

// A higher threshold makes a cut easier to find: the same picture is a cut at 50 and not at 20.
void a_larger_threshold_finds_more_cuts() {
    std::vector<FirstPassPicture> const stream{
        flat(50),
        picture(uniform(200), 1000, 600),
        flat(200),
    };
    CHECK(judge_all({.threshold = 20}, stream) == Changes({none, none, none}));
    CHECK(judge_all({.threshold = 50}, stream) == Changes({none, cut, none}));
}

// A picture that costs less to predict than a cut needs is no cut, whatever its brightness does.
void a_cheap_prediction_is_no_cut() {
    std::vector<FirstPassPicture> const stream{flat(50), flat(200), flat(200), flat(200)};
    CHECK(judge_all({}, stream)[1] == none);
}

// --- The histogram test
// ------------------------------------------------------------------------------

// With the cost test off, a picture whose histograms leave their running average in half of the
// regions is a cut, found from the third picture on, after the first two have set the average.
void the_histogram_test_finds_a_cut_with_the_cost_test_off() {
    SceneConfig const config{.threshold = 0};
    std::vector<FirstPassPicture> const stream{
        flat(50, dear_inter),
        flat(50, dear_inter),
        flat(200, dear_inter),
        flat(200, dear_inter),
    };
    CHECK(judge_all(config, stream) == Changes({none, none, cut, none}));
}

// With the cost test off, costs mean nothing: a steady picture is no change, however dear its
// prediction.
void threshold_zero_ignores_the_costs() {
    SceneConfig const config{.threshold = 0};
    std::vector<FirstPassPicture> const stream(6, flat(90, intra));
    CHECK(judge_all(config, stream) == Changes(6, none));
}

// The histogram test needs half of the regions: 7 of 16 are no cut, 8 are one (here cleared as a
// fade, which is the test of what remains still in the other half) and 9 are.
void the_histogram_test_needs_half_of_the_regions() {
    SceneConfig const config{.threshold = 0};
    auto const result = [&](int moved) {
        std::vector<FirstPassPicture> const stream{
            flat(50, dear_inter),
            flat(50, dear_inter),
            picture(partly(moved, 50, 200), intra, dear_inter),
            picture(partly(moved, 50, 200), intra, dear_inter),
        };
        return judge_all(config, stream)[2];
    };
    CHECK(result(7) == none);
    CHECK(result(8) != none);
    CHECK(result(9) == cut);
    CHECK(result(16) == cut);
}

// --- Flash and fade ----------------------------------------------------------------------------

// A change the next picture takes back is a flash, not a cut; the picture after it is not judged,
// whatever its costs say, and the one after that is judged again.
void a_change_that_is_undone_is_a_flash() {
    std::vector<FirstPassPicture> const stream{
        flat(50),
        flat(50),
        flat(200, dear_inter),
        // Its costs compare it with the flash, so they say cut.
        flat(50, dear_inter),
        flat(50),
        flat(50),
    };
    CHECK(judge_all({}, stream) == Changes({none, none, flash, none, none, none}));
}

// A picture that is back to the level before the flash within 5 levels is a flash, and 5 or
// more away is another scene.
void a_flash_returns_to_within_five_levels() {
    auto const result = [](uint8_t after) {
        std::vector<FirstPassPicture> const stream{
            flat(50),
            flat(50),
            flat(200, dear_inter),
            flat(after),
            flat(after),
        };
        return judge_all({}, stream)[2];
    };
    CHECK(result(50) == flash);
    CHECK(result(46) == flash);
    CHECK(result(54) == flash);
    CHECK(result(55) == cut);
    CHECK(result(45) == cut);
    CHECK(result(120) == cut);
}

// A flash needs half of the regions: 8 of 16 flash, 7 do not (the other regions here change for
// good).
void a_flash_needs_half_of_the_regions() {
    auto const result = [](int flashed) {
        // `flashed` regions go 50 -> 200 -> 50; the others 50 -> 120 -> 120.
        Means const during = partly(flashed, 120, 200);
        Means const after = partly(flashed, 120, 50);
        std::vector<FirstPassPicture> const stream{
            flat(50),
            flat(50),
            picture(during, intra, dear_inter),
            picture(after, intra, cheap_inter),
        };
        return judge_all({}, stream)[2];
    };
    CHECK(result(16) == flash);
    CHECK(result(8) == flash);
    CHECK(result(7) == cut);
}

// A change of brightness that moves by less than 3 levels from one picture to the next is a
// fade, however dear the prediction.
void a_slow_change_of_brightness_is_a_fade() {
    std::vector<FirstPassPicture> const stream{
        flat(100),
        flat(102, dear_inter),
        flat(104, dear_inter),
        flat(106, dear_inter),
        flat(106),
    };
    CHECK(judge_all({}, stream) == Changes({none, fade, fade, fade, none}));
}

// A fade fades in either direction.
void a_fade_may_go_down() {
    std::vector<FirstPassPicture> const stream{
        flat(100),
        flat(98, dear_inter),
        flat(96, dear_inter),
        flat(96),
    };
    CHECK(judge_all({}, stream) == Changes({none, fade, fade, none}));
}

// A step of 3 levels is not slow: the picture is a cut.
void a_step_of_three_levels_is_a_cut() {
    std::vector<FirstPassPicture> const stream{
        flat(100),
        flat(103, dear_inter),
        flat(106, dear_inter),
    };
    auto const changes = judge_all({}, stream);
    CHECK(changes[1] == cut);
    // The next step is one too.
    CHECK(changes[2] == cut);
}

// A slow change that prediction follows well is no change at all.
void a_slow_change_that_is_predicted_is_no_change() {
    std::vector<FirstPassPicture> const
        stream{flat(100), flat(102), flat(104), flat(106), flat(106)};
    CHECK(judge_all({}, stream) == Changes(5, none));
}

// A fade is told by the pictures on both sides: the brightness that moves slowly out and then
// jumps is a cut, at the jump.
void a_fade_that_ends_in_a_jump_is_a_cut_at_the_jump() {
    std::vector<FirstPassPicture> const stream{
        flat(100),
        flat(102),
        flat(104),
        flat(220, dear_inter),
        flat(220),
    };
    CHECK(judge_all({}, stream) == Changes({none, none, none, cut, none}));
}

// --- The end of a stream
// ---------------------------------------------------------------------------

// The last picture is judged with no picture after it, and a cut on it is found.
void a_cut_on_the_last_picture_is_found() {
    std::vector<FirstPassPicture> const by_cost{flat(50), flat(50), flat(200, dear_inter)};
    CHECK(judge_all({}, by_cost) == Changes({none, none, cut}));

    std::vector<FirstPassPicture> const by_histogram{
        flat(50, dear_inter),
        flat(50, dear_inter),
        flat(200, dear_inter),
    };
    CHECK(judge_all({.threshold = 0}, by_histogram) == Changes({none, none, cut}));
}

// A stream that ends inside a fade ends with a fade: the last picture has no picture after it
// to be compared with, and the one before it tells.
void a_fade_that_ends_the_stream_is_a_fade() {
    std::vector<FirstPassPicture> const stream{
        flat(100),
        flat(102, dear_inter),
        flat(104, dear_inter),
    };
    CHECK(judge_all({}, stream) == Changes({none, fade, fade}));
}

// A last picture that is no change is no change, and a stream of one picture is no change.
void the_last_picture_may_be_no_change() {
    std::vector<FirstPassPicture> const stream{flat(50), flat(50), flat(50)};
    CHECK(judge_all({}, stream) == Changes(3, none));
    CHECK(judge_all({}, {flat(50, dear_inter)}) == Changes({none}));
}

// A detector can be given a null next picture at any time and goes on judging afterwards.
void a_null_next_picture_does_not_stop_the_detector() {
    SceneDetector detector(SceneConfig{});
    FirstPassPicture const a = flat(50);
    FirstPassPicture const b = flat(200, dear_inter);
    FirstPassPicture const c = flat(200);
    CHECK(detector.judge(a, nullptr) == none);
    CHECK(detector.judge(b, nullptr) == cut);
    CHECK(detector.judge(c, nullptr) == none);
}

void ramps_and_early_flashes() {
    SceneConfig const config{.transitions = true};
    // The last step has no successor. The cut between the ramps must survive.
    CHECK(
        judge_all(
            config,
            {flat(10),
             flat(19, dear_inter),
             flat(30, dear_inter),
             flat(200, dear_inter),
             flat(190, dear_inter),
             flat(179, dear_inter)}
        )
        == Changes({none, fade, fade, cut, fade, fade})
    );
    // The second picture has no running histogram distance yet. Flat pictures
    // can also have zero SATD.
    CHECK(
        judge_all(config, {quiet(80), quiet(200), quiet(80), quiet(80)})
        == Changes({none, flash, none, none})
    );
}

} // namespace

int main() {
    the_threshold_is_a_percentage();
    ramps_and_early_flashes();
    the_first_picture_is_no_change();
    steady_content_is_no_change();
    well_predicted_content_is_no_change_even_when_the_costs_vary();
    a_picture_that_prediction_does_not_help_is_a_cut();
    the_cost_test_is_exact_at_the_threshold();
    a_duplicate_then_fast_motion_is_one_scene();
    the_cost_threshold_grows_from_the_last_key();
    a_hard_cut_can_follow_a_key_by_two_pictures();
    a_following_window_can_confirm_a_cut();
    a_flash_can_return_to_a_different_brightness();
    two_pictures_of_flash_are_one_transition();
    motion_resuming_after_a_hold_is_no_cut();
    fading_texture_and_luma_together_clear_a_cut();
    a_larger_threshold_finds_more_cuts();
    a_cheap_prediction_is_no_cut();
    the_histogram_test_finds_a_cut_with_the_cost_test_off();
    threshold_zero_ignores_the_costs();
    the_histogram_test_needs_half_of_the_regions();
    a_change_that_is_undone_is_a_flash();
    a_flash_returns_to_within_five_levels();
    a_flash_needs_half_of_the_regions();
    a_slow_change_of_brightness_is_a_fade();
    a_fade_may_go_down();
    a_step_of_three_levels_is_a_cut();
    a_slow_change_that_is_predicted_is_no_change();
    a_fade_that_ends_in_a_jump_is_a_cut_at_the_jump();
    a_cut_on_the_last_picture_is_found();
    a_fade_that_ends_the_stream_is_a_fade();
    the_last_picture_may_be_no_change();
    a_null_next_picture_does_not_stop_the_detector();
    return check_result();
}
