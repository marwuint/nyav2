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

} // namespace

SceneDetector::SceneDetector(SceneConfig const& config)
    : config_(config) {}

void SceneDetector::remember(FirstPassPicture const& picture) {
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
    SceneTiming timing
) {
    if (first_) {
        remember(current);
        first_ = false;
        return SceneChange::None;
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
    bool const cost_cut = config_.threshold > 0 && stats.blocks > 0 && stats.intra_cost > 0
                          && stats.inter_cost * 100 >= stats.intra_cost * (100 - config_.threshold);
    bool const histogram_cut = abrupt_regions >= region_majority;
    bool const judged = !after_flash_;
    after_flash_ = false;
    bool const candidate = cost_cut || histogram_cut;
    if (judged && flash_regions >= region_majority && (candidate || config_.transitions)) {
        // The next picture is compared with the one before the flash.
        after_flash_ = true;
        return SceneChange::Flash;
    }
    remember(current);
    if (!judged || !candidate) {
        return SceneChange::None;
    }
    bool const fading = std::max(rising, falling) >= (3 * scene_region_count) / 4;
    if (fading || still_regions >= region_majority) {
        return SceneChange::Fade;
    }
    // Apply key spacing only to cuts. A flash still masks the picture that follows it.
    if (timing.distance == 1) {
        return SceneChange::None;
    }
    int64_t const savings = stats.intra_cost - stats.inter_cost;
    if (!histogram_cut
        && savings * (100 * percent)
               > stats.intra_cost * cost_threshold(config_.threshold, timing)) {
        return SceneChange::None;
    }
    return SceneChange::Cut;
}

} // namespace nyav2
