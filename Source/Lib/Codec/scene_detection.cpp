#include "Codec/scene_detection.hpp"

#include <algorithm>
#include <cstdlib>

namespace nyav2 {

namespace {

// SVT-AV1's SCENE_TH: 3000 of the 4096 samples of a 64x64 block.
constexpr uint64_t histogram_threshold_num = 3000;
constexpr uint64_t histogram_threshold_den = 4096;
// SVT-AV1's FLASH_TH and FADE_TH, in 8-bit luma levels.
constexpr int flash_level = 5;
constexpr int fade_level = 3;
constexpr int region_majority = scene_region_count / 2;

// x264's scenecut_internal, in 1/256 of a percent. With no periodic keys, use a
// nominal 250-picture GOP so that the test eventually reaches full sensitivity.
// An unspecified minimum gives the ramp its first tenth, up to 25 pictures.
// Neither point changes the planner's key intervals.
constexpr int64_t percent = 256;

[[nodiscard]] int64_t cost_threshold(int threshold, SceneTiming timing) {
    int const end =
        timing.key_interval > 0 ? timing.key_interval : std::max(250, timing.min_key_interval);
    int const start = timing.min_key_interval > 0 ? std::min(timing.min_key_interval, end)
                                                  : std::clamp(end / 10, 1, 25);
    int64_t const full = threshold * percent;
    int64_t const distance = timing.distance;
    if (distance == 0 || distance >= end) {
        return full;
    }
    int64_t const low = start == end ? full : full / 4;
    if (distance <= start / 4) {
        return low / 4;
    }
    if (start == end || distance <= start) {
        return (low * distance) / start;
    }
    return low + (((full - low) * (distance - start)) / (end - start));
}

[[nodiscard]] uint32_t histogram_distance(
    std::array<uint32_t, scene_histogram_bins> const& a,
    std::array<uint32_t, scene_histogram_bins> const& b
) {
    uint32_t distance = 0;
    for (size_t bin = 0; bin < a.size(); ++bin) {
        distance += a[bin] > b[bin] ? a[bin] - b[bin] : b[bin] - a[bin];
    }
    return distance;
}

[[nodiscard]] int level_distance(uint8_t a, uint8_t b) {
    return std::abs(int{a} - int{b});
}

// A brightness ramp keeps its direction and roughly its speed. The bound prevents
// two large cuts in the same direction from looking like a fade.
[[nodiscard]] bool ramp(int step, int neighbour) {
    return step * neighbour > 0 && std::max(std::abs(step), std::abs(neighbour)) <= 24
           && std::abs(step - neighbour) <= std::min(std::abs(step), std::abs(neighbour));
}

[[nodiscard]] bool costly(FirstPassStats const& stats, int threshold) {
    return threshold > 0 && stats.blocks > 0 && stats.intra_cost > 0
           && stats.inter_cost * 100 >= stats.intra_cost * (100 - threshold);
}

// AVM's second-reference threshold rises from 8.5% to 12% over the first 32 pictures.
[[nodiscard]] bool uses_second(FirstPassPicture const& picture, int64_t distance) {
    int64_t const limit = (int64_t{85} * 31) + (35 * std::min<int64_t>(distance, 31));
    return picture.stats.blocks > 0
           && int64_t{picture.second_ref_blocks} * 31000 >= limit * picture.stats.blocks;
}

// AVM's relative error change, measured against the candidate. A held picture
// costs zero to predict, so compare texture alone when motion resumes.
[[nodiscard]] bool error_change(
    FirstPassStats const& before,
    FirstPassStats const& here,
    FirstPassStats const& after
) {
    return std::abs(before.intra_cost - here.intra_cost) * 5 > here.intra_cost * 2
           || (before.inter_cost > 0
               && std::abs(before.inter_cost - here.inter_cost) * 5 > here.inter_cost * 2)
           || after.intra_cost * 2 > after.inter_cost * 7;
}

// A fade from or to black changes the AC cost and brightness together. Require
// two large changes in texture as well as an even brightness ramp.
[[nodiscard]] bool texture_ramp(
    FirstPassStats const& before,
    FirstPassStats const& here,
    FirstPassStats const& after
) {
    int64_t const left = here.intra_cost - before.intra_cost;
    int64_t const right = after.intra_cost - here.intra_cost;
    return (left > 0) == (right > 0)
           && std::min(std::abs(left), std::abs(right)) * 5 > here.intra_cost * 2
           && ramp(int{here.mean} - before.mean, int{after.mean} - here.mean);
}

// A flash may last for two identical displays. A zero inter cost alone can
// also be caused by flat blocks. Check that the repeat has the same texture
// and brightness, then look for a return to the scene before the flash.
[[nodiscard]] bool repeated_flash(
    FirstPassStats const& before,
    FirstPassStats const& here,
    std::span<PassRecord const> following,
    int threshold
) {
    if (following.size() < 2) {
        return false;
    }
    FirstPassStats const& repeat = following[0].stats;
    FirstPassStats const& back = following[1].stats;
    return repeat.inter_cost == 0 && repeat.intra_cost == here.intra_cost
           && repeat.mean == here.mean && costly(back, threshold)
           && level_distance(here.mean, before.mean) >= flash_level
           && level_distance(back.mean, before.mean) < flash_level
           && std::abs(back.intra_cost - before.intra_cost) * 10 <= before.intra_cost;
}

// test_candidate_kf's decaying sum, with integer Q12 weights. A short window
// can confirm a cut after two good pictures, the full test needs four. The
// first pass caps each inter cost at intra, so the scaled ratio is always at
// least 12.5 and AVM's low-ratio and neutral-block exits cannot fire here.
[[nodiscard]] bool sustained_prediction(std::span<PassRecord const> following) {
    constexpr int64_t unit = 4096;
    int64_t decay = unit;
    int64_t score = 0;
    int predicted = 0;
    for (PassRecord const& record :
         following.first(std::min<size_t>(max_scene_horizon, following.size()))) {
        FirstPassStats const& stats = record.stats;
        int64_t const blocks = stats.blocks;
        int64_t const inter = blocks - stats.intra_blocks;
        if (blocks <= 0 || stats.intra_cost < 200 || inter * 20 < blocks) {
            break;
        }
        int64_t const weight = inter * 20 > blocks * 17 ? inter * 40 : (blocks * 17) + (inter * 20);
        decay = (decay * weight) / (blocks * 40);
        int64_t const ratio = std::min<int64_t>(
            128 * unit,
            (stats.intra_cost * (25 * unit / 2)) / std::max<int64_t>(stats.inter_cost, 1)
        );
        int64_t const gain = (decay * ratio) / unit;
        if (gain < 3 * unit) {
            break;
        }
        score += gain;
        ++predicted;
    }
    return predicted >= (following.size() <= 3 ? 2 : 4) && score > 30 * unit;
}

[[nodiscard]] bool cost_decision(
    FirstPassStats const& before,
    FirstPassPicture const& current,
    FirstPassPicture const* next,
    SceneTiming timing,
    int threshold,
    std::span<PassRecord const> following
) {
    FirstPassStats const& here = current.stats;
    int64_t const savings = here.intra_cost - here.inter_cost;
    bool const accepted =
        savings * (100 * percent) <= here.intra_cost * cost_threshold(threshold, timing);
    if (following.empty() || next == nullptr) {
        return accepted;
    }
    bool const strong = savings * 400 <= here.intra_cost * threshold;
    bool const changed = error_change(before, here, next->stats);
    if (accepted) {
        return strong || changed;
    }
    // Relax the distance bias only for a sharp, mostly intra discontinuity
    // followed by sustained prediction. A poor score never vetoes a strong cut.
    return strong && changed && int64_t{here.intra_blocks} * 3 > int64_t{here.blocks} * 2
           && !uses_second(current, timing.distance) && !uses_second(*next, timing.distance)
           && sustained_prediction(following);
}

} // namespace

SceneDetector::SceneDetector(SceneConfig const& config)
    : config_(config) {}

bool SceneDetector::needs_reference(
    FirstPassStats const& current,
    FirstPassStats const* following
) const {
    return config_.enabled
           && (costly(current, config_.threshold)
               || (following != nullptr && costly(*following, config_.threshold)));
}

void SceneDetector::remember(FirstPassPicture const& picture) {
    previous_stats_ = picture.stats;
    for (size_t region = 0; region < previous_.size(); ++region) {
        previous_[region].previous_step =
            first_ ? 0 : int{picture.regions[region].mean} - int{previous_[region].mean};
        previous_[region].bins = picture.regions[region].bins;
        previous_[region].mean = picture.regions[region].mean;
    }
}

SceneChange SceneDetector::judge(
    FirstPassPicture const& current,
    FirstPassPicture const* next,
    SceneTiming timing,
    std::span<PassRecord const> following
) {
    if (first_) {
        remember(current);
        first_ = false;
        return SceneChange::None;
    }
    if (repeated_flash_) {
        repeated_flash_ = false;
        return SceneChange::Flash;
    }
    int abrupt_regions = 0;
    int flash_regions = 0;
    int still_regions = 0;
    int rising = 0;
    int falling = 0;
    for (size_t index = 0; index < previous_.size(); ++index) {
        Region& before = previous_[index];
        RegionHistogram const& region = current.regions[index];
        uint32_t const distance = histogram_distance(region.bins, before.bins);
        if (restart_average_) {
            before.running_distance = distance;
        }
        uint32_t const departure = distance > before.running_distance
                                       ? distance - before.running_distance
                                       : before.running_distance - distance;
        bool const abrupt = uint64_t{departure} * histogram_threshold_den
                                > uint64_t{region.samples} * histogram_threshold_num
                            && distance >= departure;
        if (abrupt) {
            ++abrupt_regions;
        } else {
            before.running_distance = ((3 * before.running_distance) + distance) / 4;
        }
        int const to_before = level_distance(region.mean, before.mean);
        if (config_.transitions) {
            // At the last step of a fade (including at end of stream), use the step
            // before it. At the first step we have only the step after it.
            int const step = int{region.mean} - int{before.mean};
            if (ramp(step, before.previous_step)
                || (next != nullptr
                    && ramp(step, int{next->regions[index].mean} - int{region.mean}))) {
                if (step > 0) {
                    ++rising;
                } else {
                    ++falling;
                }
            }
        }
        if (next != nullptr) {
            uint8_t const after = next->regions[index].mean;
            int const to_after = level_distance(region.mean, after);
            if (level_distance(after, before.mean) < flash_level && to_after >= flash_level
                && to_before >= flash_level) {
                ++flash_regions;
            }
            if (to_after < fade_level && to_before < fade_level) {
                ++still_regions;
            }
        } else if (to_before < fade_level) {
            // The stream ends here: a fade is told by the picture before alone.
            ++still_regions;
        }
    }
    restart_average_ = abrupt_regions >= region_majority;

    FirstPassStats const& stats = current.stats;
    FirstPassStats const before = previous_stats_;
    bool const cost_cut = costly(stats, config_.threshold);
    bool const histogram_cut = abrupt_regions >= region_majority;
    bool const judged = !after_flash_;
    after_flash_ = false;
    bool const candidate = cost_cut || histogram_cut;
    // If the successor is also a candidate, test whether it predicts better
    // across this picture. Require an aggregate saving as well as block wins.
    bool const returns = cost_cut && next != nullptr && costly(next->stats, config_.threshold)
                         && uses_second(*next, timing.distance)
                         && next->second_ref_cost * 20 < next->stats.inter_cost * 19;
    repeated_flash_ =
        judged && cost_cut && repeated_flash(before, stats, following, config_.threshold);
    if (judged
        && (returns || repeated_flash_
            || (flash_regions >= region_majority && (candidate || config_.transitions)))) {
        // The next picture is compared with the one before the flash.
        after_flash_ = true;
        return SceneChange::Flash;
    }
    remember(current);
    if (!judged || !candidate) {
        return SceneChange::None;
    }
    bool const fading = std::max(rising, falling) >= (3 * scene_region_count) / 4;
    if (fading || still_regions >= region_majority
        || (cost_cut && next != nullptr && texture_ramp(before, stats, next->stats))) {
        return SceneChange::Fade;
    }
    // Apply key spacing only to cuts. A flash still masks the picture that follows it.
    if (timing.distance == 1) {
        return SceneChange::None;
    }
    if (!histogram_cut
        && !cost_decision(before, current, next, timing, config_.threshold, following)) {
        return SceneChange::None;
    }
    return SceneChange::Cut;
}

} // namespace nyav2
