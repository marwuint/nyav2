#include "Codec/speed_features.hpp"
#include "check.hpp"

#include <array>

namespace {

using nyav2::PictureFeatures;
using nyav2::PictureTraits;
using nyav2::Preset;

constexpr PictureTraits key{.is_intra = true, .is_reference = true, .temporal_layer = 0};
constexpr PictureTraits base{.is_intra = false, .is_reference = true, .temporal_layer = 0};
constexpr PictureTraits leaf{.is_intra = false, .is_reference = false, .temporal_layer = 4};

// A faster preset never searches more than a slower one.
void ladder_is_monotonic() {
    for (PictureTraits const traits : {key, base, leaf}) {
        for (int preset = nyav2::min_preset; preset < nyav2::max_preset; ++preset) {
            PictureFeatures const slow = nyav2::derive_picture_features(Preset{preset}, traits);
            PictureFeatures const fast =
                nyav2::derive_picture_features(Preset{preset + 1}, traits);
            CHECK(fast.ext_partition_level <= slow.ext_partition_level);
            CHECK(fast.partition_depth_range <= slow.partition_depth_range);
            CHECK(fast.intra_mode_level <= slow.intra_mode_level);
            CHECK(fast.tx_search_level <= slow.tx_search_level);
            CHECK(fast.candidate_level <= slow.candidate_level);
            CHECK(fast.motion_search_level <= slow.motion_search_level);
            CHECK(fast.cdef_level <= slow.cdef_level);
            CHECK(fast.ccso_level <= slow.ccso_level);
            CHECK(fast.restoration_level <= slow.restoration_level);
            CHECK(fast.gdf_level <= slow.gdf_level);
        }
    }
}

void sequence_features_are_valid() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        nyav2::SequenceFeatures const features =
            nyav2::derive_sequence_features(Preset{preset});
        CHECK(features.hierarchical_levels >= 1);
        CHECK(features.hierarchical_levels <= 6);
        bool const valid_size = features.superblock_size == 64 || features.superblock_size == 128
                                || features.superblock_size == 256;
        CHECK(valid_size);
    }
    CHECK(!nyav2::is_valid(Preset{-1}));
    CHECK(!nyav2::is_valid(Preset{14}));
}

void traits_change_the_levels() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        PictureFeatures const intra = nyav2::derive_picture_features(Preset{preset}, key);
        PictureFeatures const reference = nyav2::derive_picture_features(Preset{preset}, base);
        PictureFeatures const fast = nyav2::derive_picture_features(Preset{preset}, leaf);
        CHECK(intra.motion_search_level == 0);
        CHECK(reference.motion_search_level >= 1);
        CHECK(fast.candidate_level <= reference.candidate_level);
        CHECK(fast.intra_mode_level >= 1);
    }
}

} // namespace

int main() {
    ladder_is_monotonic();
    sequence_features_are_valid();
    traits_change_the_levels();
    return check_result();
}
