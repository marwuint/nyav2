#include "Codec/candidate_policy.hpp"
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
constexpr nyav2::IntraToolSet all_tools{.cfl = true, .mhccp = true, .mrls = true, .ist = true};

// The features of a picture of a sequence with every intra tool on.
PictureFeatures features(int preset, PictureTraits traits) {
    return nyav2::derive_picture_features(Preset{preset}, traits, all_tools);
}

// A faster preset never searches more than a slower one.
void ladder_is_monotonic() {
    for (PictureTraits const traits : {key, base, leaf}) {
        for (int preset = nyav2::min_preset; preset < nyav2::max_preset; ++preset) {
            PictureFeatures const slow = features(preset, traits);
            PictureFeatures const fast = features(preset + 1, traits);
            CHECK(fast.ext_partition_level <= slow.ext_partition_level);
            CHECK(fast.rect_partition_level <= slow.rect_partition_level);
            CHECK(fast.intra_angle_delta_level <= slow.intra_angle_delta_level);
            CHECK(fast.intra_luma_exact_count <= slow.intra_luma_exact_count);
            CHECK(fast.intra_luma_refine_count <= slow.intra_luma_refine_count);
            CHECK(fast.intra_chroma_level <= slow.intra_chroma_level);
            CHECK(fast.intra_chroma_exact_count <= slow.intra_chroma_exact_count);
            CHECK(fast.intra_cfl_level <= slow.intra_cfl_level);
            CHECK(fast.intra_cfl_exact_count <= slow.intra_cfl_exact_count);
            CHECK(fast.intra_mhccp_level <= slow.intra_mhccp_level);
            CHECK(fast.intra_mrl_level <= slow.intra_mrl_level);
            CHECK(fast.intra_ist_level <= slow.intra_ist_level);
            CHECK(fast.tx_partition_level <= slow.tx_partition_level);
            CHECK(fast.tx_type_level <= slow.tx_type_level);
            // The pruning rules only grow with speed.
            CHECK(fast.partition_early_exit >= slow.partition_early_exit);
            if (slow.partition_early_exit != 0) {
                // A higher level asks a cheaper PARTITION_NONE to end the search.
                CHECK(fast.partition_exit_cost <= slow.partition_exit_cost);
            }
            CHECK(fast.partition_depth_prediction >= slow.partition_depth_prediction);
            CHECK(fast.partition_depth_window >= slow.partition_depth_window);
            CHECK(fast.partition_none_skip >= slow.partition_none_skip);
            CHECK(fast.partition_rect_motion >= slow.partition_rect_motion);
            CHECK(fast.intra_gradient_pruning >= slow.intra_gradient_pruning);
            CHECK(fast.tx_type_early_exit >= slow.tx_type_early_exit);
            CHECK(fast.motion_search_level <= slow.motion_search_level);
            CHECK(fast.cdef_level <= slow.cdef_level);
            CHECK(fast.ccso_level <= slow.ccso_level);
            CHECK(fast.restoration_level <= slow.restoration_level);
            CHECK(fast.gdf_level <= slow.gdf_level);
            CHECK(fast.intra_after_inter >= slow.intra_after_inter);
            CHECK(fast.intra_mode_reduction >= slow.intra_mode_reduction);
            CHECK(fast.intra_refine_margin <= slow.intra_refine_margin);
            CHECK(fast.inter_exact_margin <= slow.inter_exact_margin);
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
        PictureFeatures const intra = features(preset, key);
        PictureFeatures const reference = features(preset, base);
        PictureFeatures const fast = features(preset, leaf);
        CHECK(intra.motion_search_level == 0);
        CHECK(reference.motion_search_level >= 1);
        CHECK(fast.tx_type_level <= reference.tx_type_level);
        CHECK(fast.intra_luma_exact_count >= 1);
        CHECK(fast.intra_luma_refine_count >= 1);
        CHECK(fast.intra_luma_refine_count <= fast.intra_luma_exact_count);
        CHECK(fast.intra_chroma_exact_count >= 1);
        CHECK(fast.intra_cfl_exact_count >= 1);
    }
}

// The intra rules of inter pictures leave intra pictures and the slow presets as they were, and
// a non-reference picture searches no more intra modes than a reference one.
void intra_rules_of_inter_pictures() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        for (PictureTraits const traits : {key, base, leaf}) {
            PictureFeatures const f = features(preset, traits);
            bool const off = traits.is_intra || preset <= 3;
            if (off) {
                CHECK(f.intra_after_inter == 0);
                CHECK(f.intra_mode_reduction == 0);
                CHECK(f.intra_refine_margin == nyav2::no_margin);
                CHECK(f.inter_exact_margin == nyav2::no_margin);
            }
            CHECK(f.intra_mode_reduction <= 2);
        }
        CHECK(
            features(preset, leaf).intra_mode_reduction
            >= features(preset, base).intra_mode_reduction
        );
    }
}

// A tool the sequence turns off is off in every picture; one it turns on is searched in every
// picture.
void sequence_tools_gate_the_levels() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        for (PictureTraits const traits : {key, base, leaf}) {
            PictureFeatures const off =
                nyav2::derive_picture_features(Preset{preset}, traits, nyav2::IntraToolSet{});
            CHECK(off.intra_cfl_level == 0);
            CHECK(off.intra_mhccp_level == 0);
            CHECK(off.intra_mrl_level == 0);
            CHECK(off.intra_ist_level == 0);
            CHECK(features(preset, traits).intra_cfl_level >= 1);
            CHECK(features(preset, traits).intra_mhccp_level >= 1);
            CHECK(features(preset, traits).intra_mrl_level >= 1);
            CHECK(features(preset, traits).intra_ist_level >= 1);
        }
    }
}

} // namespace

int main() {
    ladder_is_monotonic();
    sequence_features_are_valid();
    traits_change_the_levels();
    intra_rules_of_inter_pictures();
    sequence_tools_gate_the_levels();
    return check_result();
}
