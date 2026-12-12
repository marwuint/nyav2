#pragma once

#include "Codec/first_pass.hpp"

#include <array>
#include <cstdint>
#include <span>

// Scene cuts over the first pass, in display order. Either test suffices.
// x264 `scenecut_internal`: intra cost versus prediction from the previous picture; the allowed
// savings grow with the distance from the last key, and the picture after a key cannot start a
// scene. SVT-AV1 `scene_transition_detector`: half of the 4x4 regions have a luma-histogram
// distance above 3000/4096 of the region's samples from the running average.
// A flash (half the regions: the next picture matches the previous within 5/255 and this one
// differs) or a fade (the mean moves by less than 3 levels) clears the cut. A fade-in from
// black fails both for many pictures and is not a cut. The picture after a flash is not judged.

namespace nyav2 {

inline constexpr int max_scene_horizon = 16;

struct SceneConfig {
    // Whether the encoder acts on a cut. When it does not, no picture is named a scene cut.
    bool enabled = true;
    // Maximum savings in percent on x264's --scenecut scale. 0 turns the cost test off.
    int threshold = 20;
    // Track larger, sustained brightness ramps and keep flashes out of the reference set.
    bool transitions = false;
    // Following pictures to wait for in one-pass random access. SequenceControl
    // resolves this to one when there is no need to wait for more live inputs.
    int horizon = 3;
};

[[nodiscard]] constexpr bool is_valid(SceneConfig const& config) {
    return config.threshold >= 0 && config.threshold <= 100 && config.horizon >= 1
           && config.horizon <= max_scene_horizon;
}

enum class SceneChange : uint8_t {
    None,
    Cut,
    // An abrupt change that a flash or a fade explains.
    Flash,
    Fade,
};

// The planner supplies the distance in display order, including for forced and open keys.
// Without a known key (distance zero) the cost test uses the full threshold.
struct SceneTiming {
    int64_t distance = 0;
    int min_key_interval = 0;
    int key_interval = 0;
};

class SceneDetector {
  public:
    explicit SceneDetector(SceneConfig const& config);

    // The following picture needs a second search if either picture is a
    // candidate. A single live successor only reveals the first of those costs.
    [[nodiscard]] bool needs_reference(
        FirstPassStats const& current,
        FirstPassStats const* following
    ) const;

    // Judges `current`, the picture after the last one judged. `next` is the picture after it,
    // null when the stream ends with `current`. The first picture of a stream is no change.
    // The following records start at `next` in display order, from the live
    // window or the statistics file. Both may be short at the end of the stream.
    [[nodiscard]] SceneChange judge(
        FirstPassPicture const& current,
        FirstPassPicture const* next,
        SceneTiming timing = {},
        std::span<PassRecord const> following = {}
    );

  private:
    struct Region {
        std::array<uint32_t, scene_histogram_bins> bins{};
        uint32_t running_distance = 0;
        uint8_t mean = 0;
        int previous_step = 0;
    };

    void remember(FirstPassPicture const& picture);

    SceneConfig config_;
    FirstPassStats previous_stats_;
    bool first_ = true;
    bool after_flash_ = false;
    bool repeated_flash_ = false;
    // The running averages restart after an abrupt change, as they start.
    bool restart_average_ = true;
    // The last picture judged that was not a flash.
    std::array<Region, scene_region_count> previous_{};
};

} // namespace nyav2
