#include "Codec/speed_features.hpp"

#include <algorithm>
#include <array>

namespace nyav2 {

namespace {

// The speed ladder: one line per feature, one column per preset. To tune a preset, edit its
// column. To add a feature, add a line here, a field in the header, and the search code that
// reads the field.
//
// The values are placeholders until milestone (d) measures them.
template<typename T>
using Ladder = std::array<T, max_preset + 1>;

// clang-format off
//                                              0    1    2    3    4    5    6    7    8    9   10   11   12   13
constexpr Ladder<uint8_t> hierarchical_levels_ladder{  6,   6,   6,   6,   5,   5,   5,   5,   5,   5,   4,   4,   4,   4};
constexpr Ladder<uint8_t> lookahead_ladder{           48,  48,  40,  40,  32,  32,  24,  24,  16,  16,   8,   8,   0,   0};
constexpr Ladder<uint16_t> superblock_size_ladder{   256, 256, 256, 256, 256, 128, 128, 128, 128, 128,  64,  64,  64,  64};

constexpr Ladder<uint8_t> ext_partition_ladder{        2,   2,   2,   2,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0};
constexpr Ladder<uint8_t> partition_depth_ladder{      3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   1,   0,   0,   0};
constexpr Ladder<uint8_t> intra_mode_ladder{           4,   4,   3,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1};
constexpr Ladder<uint8_t> tx_search_ladder{            4,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   0,   0};
constexpr Ladder<uint8_t> candidate_ladder{            4,   4,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   1};
constexpr Ladder<uint8_t> motion_search_ladder{        4,   4,   4,   3,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1};
constexpr Ladder<uint8_t> cdef_ladder{                 3,   3,   3,   3,   2,   2,   2,   2,   2,   1,   1,   1,   1,   0};
constexpr Ladder<uint8_t> ccso_ladder{                 3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   1,   1,   0,   0};
constexpr Ladder<uint8_t> restoration_ladder{          3,   3,   3,   3,   2,   2,   2,   2,   1,   1,   1,   0,   0,   0};
constexpr Ladder<uint8_t> gdf_ladder{                  2,   2,   2,   2,   2,   1,   1,   1,   1,   1,   0,   0,   0,   0};
// Subtracted from the search levels of pictures no other picture refers to, because their
// quality does not propagate.
constexpr Ladder<uint8_t> fast_picture_drop_ladder{    0,   0,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1};
// clang-format on

[[nodiscard]] uint8_t lowered(uint8_t level, uint8_t drop, uint8_t floor) {
    return static_cast<uint8_t>(std::max<int>(level - drop, floor));
}

} // namespace

SequenceFeatures derive_sequence_features(Preset preset) {
    auto const p = static_cast<size_t>(preset.value);
    return {
        .hierarchical_levels = hierarchical_levels_ladder[p],
        .lookahead = lookahead_ladder[p],
        .superblock_size = superblock_size_ladder[p],
    };
}

PictureFeatures derive_picture_features(Preset preset, PictureTraits traits) {
    auto const p = static_cast<size_t>(preset.value);
    PictureFeatures features{
        .ext_partition_level = ext_partition_ladder[p],
        .partition_depth_range = partition_depth_ladder[p],
        .intra_mode_level = intra_mode_ladder[p],
        .tx_search_level = tx_search_ladder[p],
        .candidate_level = candidate_ladder[p],
        .motion_search_level = motion_search_ladder[p],
        .cdef_level = cdef_ladder[p],
        .ccso_level = ccso_ladder[p],
        .restoration_level = restoration_ladder[p],
        .gdf_level = gdf_ladder[p],
    };
    if (traits.is_intra) {
        features.motion_search_level = 0;
    }
    if (!traits.is_reference) {
        uint8_t const drop = fast_picture_drop_ladder[p];
        features.partition_depth_range = lowered(features.partition_depth_range, drop, 0);
        features.intra_mode_level = lowered(features.intra_mode_level, drop, 1);
        features.tx_search_level = lowered(features.tx_search_level, drop, 0);
        features.candidate_level = lowered(features.candidate_level, drop, 1);
        features.motion_search_level = lowered(features.motion_search_level, drop, 0);
    }
    return features;
}

} // namespace nyav2
