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

} // namespace

SceneDetector::SceneDetector(SceneConfig const& config)
    : config_(config) {}

void SceneDetector::remember(FirstPassPicture const& picture) {
    for (size_t region = 0; region < previous_.size(); ++region) {
        previous_[region].bins = picture.regions[region].bins;
        previous_[region].mean = picture.regions[region].mean;
    }
}

SceneChange SceneDetector::judge(FirstPassPicture const& current, FirstPassPicture const* next) {
    if (first_) {
        first_ = false;
        remember(current);
        return SceneChange::None;
    }
    int abrupt_regions = 0;
    int flash_regions = 0;
    int still_regions = 0;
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
    if (!judged || (!cost_cut && !histogram_cut)) {
        remember(current);
        return SceneChange::None;
    }
    if (flash_regions >= region_majority) {
        // The next picture is compared with the one before the flash.
        after_flash_ = true;
        return SceneChange::Flash;
    }
    remember(current);
    return still_regions >= region_majority ? SceneChange::Fade : SceneChange::Cut;
}

} // namespace nyav2
