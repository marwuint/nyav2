#pragma once

#include "Globals/contracts.hpp"

#include <cstdint>

namespace nyav2 {

// Speed preset, 0 (slowest, best compression) to 13 (fastest), numbered as in SVT-AV1.
//
// Only `speed_features.cpp` and the code that parses the user's configuration may name this
// type; `lint` enforces it. Everything else reads the feature levels derived from it, so
// tuning a preset never means editing search code.
struct Preset {
    int value = 8;
};

inline constexpr int min_preset = 0;
inline constexpr int max_preset = 13;

[[nodiscard]] constexpr bool is_valid(Preset preset) {
    return preset.value >= min_preset && preset.value <= max_preset;
}

// Choices that hold for the whole sequence.
struct SequenceFeatures {
    // Temporal layers of the prediction structure; the mini-GOP has 2^(levels-1) pictures.
    uint8_t hierarchical_levels = 1;
    // Pictures the encoder may look at beyond the current one, in decode order.
    uint8_t lookahead = 0;
    // Superblock width in samples: 64, 128 or 256.
    uint16_t superblock_size = 128;
};

// What mode decision and the filter searches need to know about a picture's place in the
// prediction structure. This is the whole input of the per-picture derivation.
struct PictureTraits {
    bool is_intra = true;
    bool is_reference = true;
    uint8_t temporal_layer = 0;
};

// Feature levels of one picture. 0 turns a tool off. A higher level searches more. The
// meaning of each level belongs to the search code that reads it.
struct PictureFeatures {
    // Extended partition types to test: 0 none, 1 adds the 3-way types, 2 adds the 4-way types.
    uint8_t ext_partition_level = 0;
    // Depths below and above the predicted partition depth that are tested.
    uint8_t partition_depth_range = 0;
    uint8_t intra_mode_level = 1;
    uint8_t tx_search_level = 1;
    // Candidates kept between mode-decision stages.
    uint8_t candidate_level = 1;
    uint8_t motion_search_level = 1;
    uint8_t cdef_level = 1;
    uint8_t ccso_level = 1;
    uint8_t restoration_level = 1;
    uint8_t gdf_level = 1;

    friend constexpr bool operator==(PictureFeatures const&, PictureFeatures const&) = default;
};

[[nodiscard]] SequenceFeatures derive_sequence_features(Preset preset) NY_PRE(is_valid(preset));

[[nodiscard]] PictureFeatures derive_picture_features(Preset preset, PictureTraits traits) NY_PRE(
    is_valid(preset)
);

} // namespace nyav2
