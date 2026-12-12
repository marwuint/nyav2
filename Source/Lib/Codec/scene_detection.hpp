#pragma once

#include "Codec/first_pass.hpp"

#include <array>
#include <cstdint>
#include <span>

// Scene-cut detection over the first pass (Codec/first_pass.hpp), in display order.
//
// Two tests name a picture the first of a scene, and either suffices:
// - x264's (slicetype.c, scenecut_internal): predicting the picture from the one before it
//   costs nearly what coding it by itself does. The allowed savings grow with the distance
//   from the last key. The picture immediately after a key cannot start a scene;
// - SVT-AV1's (pd_process.c, scene_transition_detector): in half of the 4x4 regions the
//   distance between the luma histograms of the picture and the one before it leaves its
//   running average by more than 3000/4096 of the region's samples.
// Two tests on the regions' mean luma, also SVT-AV1's, then clear it:
// - a flash: in half of the regions the picture after it is like the picture before it (within
//   5 levels of 255) and the picture differs from both;
// - a fade: in half of the regions the mean moves by less than 3 levels to either neighbour,
//   or to the picture before it when the stream ends with the picture.
//   A picture that fades in from black fails both tests above for many pictures in a row
//   (its texture grows faster than any prediction follows, and a dark histogram moves bins
//   with one level), and this is what tells it from a cut. It also clears a cut between two
//   scenes of the same brightness in half of the regions, which is then coded as inter.
// The picture after a flash is not judged: its costs compare it with the flash.
// The first pass also tests for a return to the picture two back around cost candidates.
// Following records can confirm a cut near a key even when the distance test alone would
// reject it. A poor following score cannot veto a strong cut into a moving scene.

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
