#include "Codec/candidate_policy.hpp"
#include "Codec/speed_features.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

namespace {

using nyav2::PictureFeatures;
using nyav2::PictureTraits;
using nyav2::Preset;

constexpr PictureTraits key{.is_intra = true, .is_reference = true, .temporal_layer = 0};
constexpr PictureTraits base{.is_intra = false, .is_reference = true, .temporal_layer = 0};
constexpr PictureTraits leaf{.is_intra = false, .is_reference = false, .temporal_layer = 4};
constexpr nyav2::IntraToolSet
    all_tools{.cfl = true, .mhccp = true, .dip = true, .mrls = true, .ist = true};
constexpr nyav2::InterToolSet all_inter_tools{.cwp = true, .wedge = true, .refinemv = true};

// The features of a picture of a sequence with every intra tool on.
PictureFeatures features(int preset, PictureTraits traits) {
    return nyav2::derive_picture_features(Preset{preset}, traits, all_tools, all_inter_tools);
}

void inter_prediction_cost_and_margin() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        bool const calibrated = preset >= 6;
        for (PictureTraits const traits : {base, leaf}) {
            PictureFeatures const f = features(preset, traits);
            CHECK(nyav2::inter_rank_rate_scale(f.inter_rank_level, 8, 8) == (calibrated ? 8 : 4));
            CHECK(nyav2::inter_rank_rate_scale(f.inter_rank_level, 4, 8) == (calibrated ? 2 : 4));
            CHECK(nyav2::inter_rank_rate_scale(f.inter_rank_level, 8, 4) == (calibrated ? 2 : 4));
            CHECK(nyav2::inter_survivor_margin(f, 30, false) == (calibrated ? 8 : 30));
            CHECK(nyav2::inter_survivor_margin(f, 30, true) == 30);
            CHECK(f.inter_tx_refinement == (preset >= 6));
            CHECK(nyav2::inter_survivor_margin(f, 5, false) == 5);
            CHECK(nyav2::inter_survivor_margin(f, nyav2::no_margin, false) == nyav2::no_margin);
        }
    }
}

void multiple_reference_lines_follow_the_best_direction() {
    nyav2::PresetPolicy const policy;
    nyav2::DecisionPicture picture;
    picture.speed = features(8, key);
    nyav2::MrlFeatures request;
    request.block.picture = &picture;
    request.block.rect.size = nyav2::BlockSize::Block16x16;
    request.luma.mode = nyav2::PredictionMode::V;
    auto const lines = policy.mrl_lines(request);
    CHECK(lines.items.size() == 3);
    CHECK(lines.exact_count == 1);
    request.luma.angle_delta = 1;
    CHECK(policy.mrl_lines(request).items.empty());
    request.block.above_joint_mode = nyav2::joint_index(request.luma);
    CHECK(policy.mrl_lines(request).items.size() == 3);
    request.block.rect.size = nyav2::BlockSize::Block4x8;
    CHECK(policy.mrl_lines(request).items.empty());
    picture.speed = features(4, key);
    CHECK(policy.mrl_lines(request).exact_count == nyav2::all_candidates);
    CHECK(policy.mrl_lines(request).items.size() == 3);
}

// Compound and restoration searches have their own preset bands, checked below.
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
            CHECK(fast.intra_dip_level <= slow.intra_dip_level);
            CHECK(fast.intra_mrl_level <= slow.intra_mrl_level);
            CHECK(fast.intra_ist_level <= slow.intra_ist_level);
            CHECK(fast.cctx_level <= slow.cctx_level);
            CHECK(fast.inter_ist_level <= slow.inter_ist_level);
            CHECK(fast.inter_tx_partition_level <= slow.inter_tx_partition_level);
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
            CHECK(fast.deblock_level <= slow.deblock_level);
            CHECK(fast.cdef_level <= slow.cdef_level);
            CHECK(fast.ccso_level <= slow.ccso_level);
            CHECK(fast.gdf_level <= slow.gdf_level);
            CHECK(fast.intra_after_inter >= slow.intra_after_inter);
            CHECK(fast.intra_mode_reduction >= slow.intra_mode_reduction);
            CHECK(fast.intra_refine_margin <= slow.intra_refine_margin);
            CHECK(fast.inter_exact_margin <= slow.inter_exact_margin);
            CHECK(fast.inter_cwp_level <= slow.inter_cwp_level);
            CHECK(fast.inter_wedge_level <= slow.inter_wedge_level);
        }
    }
}

// The decision models prune from preset 4 up, and the stop after PARTITION_NONE in intra
// pictures only: the slow presets keep the whole search, of sub-sample vectors too.
void model_rules_spare_the_slow_presets() {
    for (PictureTraits const traits : {key, base, leaf}) {
        for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
            PictureFeatures const set = features(preset, traits);
            if (preset < 4) {
                CHECK(set.tx_type_net_inter == 0);
                CHECK(set.tx_type_net_intra == 0);
                CHECK(set.subpel_search_level == 0);
            }
            if (preset < 4 || !traits.is_intra) {
                CHECK(set.partition_none_stop == 0);
            }
            // The joint partition nets decide from preset 6 on: the likeliest partition alone
            // on inter pictures, where they also choose the shapes.
            bool const net = preset >= 6;
            CHECK(set.partition_model == (!net ? 0 : traits.is_intra ? 12 : 16));
            CHECK(set.partition_net == (!net ? 0 : traits.is_intra ? 2 : 3));
        }
    }
}

void sequence_features_are_valid() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        nyav2::SequenceFeatures const features = nyav2::derive_sequence_features(Preset{preset});
        CHECK(features.hierarchical_levels >= 1);
        CHECK(features.hierarchical_levels <= 6);
        bool const compound_search = preset >= 6 && preset <= 8;
        bool const refine = preset == 6;
        CHECK(features.inter_tools == nyav2::InterToolSet{.refinemv = refine});
        CHECK(!features.derived_tools.ref_mv_bank);
        CHECK(features.derived_tools.chroma_tx_types == (preset == 6));
        for (PictureTraits const traits : {key, base, leaf}) {
            PictureFeatures const picture = nyav2::derive_picture_features(
                Preset{preset},
                traits,
                features.intra_tools,
                features.inter_tools
            );
            bool const search = preset >= 6 && !traits.is_intra;
            bool const joint = compound_search && !traits.is_intra;
            CHECK(picture.inter_joint_search == (joint ? 2 : 0));
            CHECK(picture.single_new_mv == search);
            if (preset >= 6) {
                CHECK(picture.subpel_search_level == 3);
            }
            CHECK(picture.intra_inter_pruning == (search ? 2 : 0));
            CHECK(picture.inter_refinemv_level == (refine && !traits.is_intra ? 2 : 0));
            CHECK(picture.inter_frame_filter == 0);
            CHECK(picture.primary_ref_search == 0);
            CHECK(picture.partition_evidence == 0);
            CHECK(picture.temporal_reuse == 0);
            CHECK(picture.partition_refinement == (preset >= 6 && preset <= 11 ? 3 : 0));
            CHECK(picture.screen_scroll == (preset < 13 ? 1 : 0));
            int const tcq_start = preset < 6 ? 0 : 1;
            CHECK(picture.tcq_start_pruning == (preset > 6 ? 2 : tcq_start));
            CHECK(picture.single_tx_trellis == (preset > 6 ? 1 : 0));
        }
        bool const valid_size = features.superblock_size == 64 || features.superblock_size == 128
                                || features.superblock_size == 256;
        CHECK(valid_size);
        CHECK(features.screen_fsc);
    }
    CHECK(!nyav2::is_valid(Preset{-1}));
    CHECK(!nyav2::is_valid(Preset{14}));
}

void traits_change_the_levels() {
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        PictureFeatures const intra = features(preset, key);
        PictureFeatures const reference = features(preset, base);
        PictureFeatures const fast = features(preset, leaf);
        bool const calibrated = preset >= 6;
        CHECK(intra.restoration_level == (preset == 7 || preset == 8 ? 1 : 0));
        CHECK(reference.restoration_level == intra.restoration_level);
        CHECK(
            features(preset, {.is_intra = false, .temporal_layer = 1}).restoration_level
            == reference.restoration_level
        );
        CHECK(features(preset, {.is_intra = false, .temporal_layer = 2}).restoration_level == 0);
        CHECK(fast.restoration_level == 0);
        CHECK(intra.intra_rank_level == (calibrated ? 2 : 0));
        CHECK(reference.intra_rank_level == (calibrated ? 1 : 0));
        CHECK(fast.intra_rank_level == reference.intra_rank_level);
        CHECK(intra.motion_search_level == 0);
        CHECK(reference.motion_search_level >= 1);
        CHECK(reference.motion_window_reduction == (preset >= 6));
        CHECK(fast.motion_window_reduction == reference.motion_window_reduction);
        if (preset >= 6 && preset <= 9) {
            CHECK(intra.intra_luma_refine_count == (preset < 9 ? 2 : 1));
            CHECK(reference.motion_search_radius == (preset == 6 ? 8 : 4));
            CHECK(fast.motion_search_radius == reference.motion_search_radius);
            CHECK(reference.inter_reference_count == (preset == 9 ? 2 : 3));
            CHECK(
                features(preset, {.is_intra = false, .temporal_layer = 3}).inter_reference_count
                == 2
            );
            CHECK(fast.inter_reference_count == 2);
        }
        CHECK(intra.inter_frame_filter == 0);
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
            if (!off) {
                CHECK(f.intra_after_inter == (preset < 6 ? 1 : preset < 7 ? 2 : 3));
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
                nyav2::derive_picture_features(Preset{preset}, traits, nyav2::IntraToolSet{}, {});
            CHECK(off.inter_cwp_level == 0);
            CHECK(off.inter_wedge_level == 0);
            CHECK(off.inter_refinemv_level == 0);
            CHECK(off.intra_cfl_level == 0);
            CHECK(off.intra_mhccp_level == 0);
            CHECK(off.intra_dip_level == 0);
            CHECK(off.intra_mrl_level == 0);
            CHECK(off.intra_ist_level == 0);
            CHECK(features(preset, traits).intra_cfl_level >= 1);
            CHECK(features(preset, traits).intra_mhccp_level >= 1);
            CHECK(features(preset, traits).intra_dip_level >= 1);
            CHECK(features(preset, traits).intra_mrl_level >= 1);
            CHECK(features(preset, traits).intra_ist_level >= 1);
        }
    }
}

// A level set by hand replaces the preset's in the pictures it names, and text that names no
// settable feature or no level is not an override.
void subpel_levels_name_a_refinement() {
    using nyav2::SubpelRefinement;
    using nyav2::SubpelShape;
    constexpr std::array expected{
        SubpelRefinement{.shape = SubpelShape::Pattern, .max_moves = 2},
        SubpelRefinement{.shape = SubpelShape::Pattern, .max_moves = 1},
        SubpelRefinement{.shape = SubpelShape::Tree, .max_moves = 2},
        SubpelRefinement{.shape = SubpelShape::Tree, .max_moves = 1},
    };
    for (size_t level = 0; level < expected.size(); ++level) {
        PictureFeatures const speed{.subpel_search_level = static_cast<uint8_t>(level)};
        CHECK(nyav2::subpel_refinement(speed) == expected[level]);
    }
}

void joint_search_levels_name_a_plan() {
    struct Expected {
        uint8_t candidates;
        uint8_t margin;
        uint8_t rounds;
        bool near;
    };

    constexpr uint8_t all = nyav2::all_candidates;
    constexpr uint8_t any = nyav2::no_margin;
    constexpr std::array<Expected, 4> expected{
        {
            {.candidates = 0, .margin = any, .rounds = 1, .near = false},
            {.candidates = 1, .margin = 10, .rounds = 1, .near = false},
            {.candidates = 2, .margin = 25, .rounds = 1, .near = true},
            {.candidates = all, .margin = any, .rounds = 2, .near = true},
        },
    };
    for (size_t level = 0; level < expected.size(); ++level) {
        PictureFeatures const speed{.inter_joint_search = static_cast<uint8_t>(level)};
        nyav2::InterToolPlan const plan = nyav2::inter_tool_plan(speed);
        CHECK(plan.joint_candidates == expected[level].candidates);
        CHECK(plan.joint_margin == expected[level].margin);
        CHECK(plan.joint_rounds == expected[level].rounds);
        CHECK(plan.joint_near == expected[level].near);
        CHECK(plan.joint_best_list == (level == 1 || level == 2));
    }
    // Intra pictures search no vectors.
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        CHECK(features(preset, key).inter_joint_search == 0);
    }
}

// The compound weight levels: none, the best pair, the best two, then every pair and weight.
void cwp_levels_name_a_plan() {
    using nyav2::InterTool;
    auto const weighted = static_cast<size_t>(InterTool::Weighted);

    struct Expected {
        uint8_t pairs;
        bool all_weights;
        uint8_t budget;
    };

    constexpr std::array<Expected, 4> expected{
        {
            {.pairs = 0, .all_weights = false, .budget = 0},
            {.pairs = 1, .all_weights = false, .budget = 1},
            {.pairs = 2, .all_weights = false, .budget = 1},
            {.pairs = nyav2::all_candidates, .all_weights = true, .budget = 2},
        },
    };
    for (size_t level = 0; level < expected.size(); ++level) {
        PictureFeatures const speed{.inter_cwp_level = static_cast<uint8_t>(level)};
        nyav2::InterToolPlan const plan = nyav2::inter_tool_plan(speed);
        CHECK(plan.cwp_pairs == expected[level].pairs);
        CHECK(plan.cwp_all_weights == expected[level].all_weights);
        CHECK(plan.exact_budget[weighted] == expected[level].budget);
    }
    // The sequence's tool gates the level: at least 1 in inter pictures where it is on.
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        CHECK(features(preset, key).inter_cwp_level == 0);
        CHECK(features(preset, base).inter_cwp_level >= 1);
        CHECK(features(preset, leaf).inter_cwp_level >= 1);
    }
}

// The wedge levels: none, the best pair's best wedge, two pairs and two wedges each, then
// every pair with four.
void wedge_levels_name_a_plan() {
    auto const wedge = static_cast<size_t>(nyav2::InterTool::Wedge);

    struct Expected {
        uint8_t pairs;
        uint8_t scored;
        uint8_t budget;
    };

    constexpr std::array<Expected, 4> expected{
        {
            {.pairs = 0, .scored = 0, .budget = 0},
            {.pairs = 1, .scored = 1, .budget = 1},
            {.pairs = 2, .scored = 2, .budget = 1},
            {.pairs = nyav2::all_candidates, .scored = 4, .budget = 2},
        },
    };
    for (size_t level = 0; level < expected.size(); ++level) {
        PictureFeatures const speed{.inter_wedge_level = static_cast<uint8_t>(level)};
        nyav2::InterToolPlan const plan = nyav2::inter_tool_plan(speed);
        CHECK(plan.wedge_pairs == expected[level].pairs);
        CHECK(plan.wedges_scored == expected[level].scored);
        CHECK(plan.exact_budget[wedge] == expected[level].budget);
    }
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        CHECK(features(preset, key).inter_wedge_level == 0);
        CHECK(features(preset, base).inter_wedge_level >= 1);
        CHECK(features(preset, leaf).inter_wedge_level >= 1);
    }
}

// The refine MV levels: none; the blocks the syntax refines without a flag, which adds no
// candidates; then the best compound with a new vector tried refined, then every one.
void refinemv_levels_name_a_plan() {
    auto const refined = static_cast<size_t>(nyav2::InterTool::Refined);

    struct Expected {
        uint8_t candidates;
        uint8_t margin;
        uint8_t budget;
    };

    constexpr std::array<Expected, 4> expected{
        {
            {.candidates = 0, .margin = nyav2::no_margin, .budget = 0},
            {.candidates = 0, .margin = nyav2::no_margin, .budget = 0},
            {.candidates = 1, .margin = 10, .budget = 1},
            {.candidates = nyav2::all_candidates, .margin = nyav2::no_margin, .budget = 2},
        },
    };
    for (size_t level = 0; level < expected.size(); ++level) {
        PictureFeatures const speed{.inter_refinemv_level = static_cast<uint8_t>(level)};
        nyav2::InterToolPlan const plan = nyav2::inter_tool_plan(speed);
        CHECK(plan.refine_candidates == expected[level].candidates);
        CHECK(plan.refine_margin == expected[level].margin);
        CHECK(plan.exact_budget[refined] == expected[level].budget);
    }
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        CHECK(features(preset, key).inter_refinemv_level == 0);
        CHECK(features(preset, base).inter_refinemv_level >= 1);
        CHECK(features(preset, leaf).inter_refinemv_level >= 1);
    }
}

// Every option names a different level. Check the edges through both the text
// parser and the configuration API, then apply the override to just the named pictures.
void every_override_has_a_range() {
    auto const options = nyav2::feature_options();
    CHECK(!options.empty());
    CHECK(!nyav2::valid_feature_override({}));
    for (auto const& option : options) {
        CHECK(std::ranges::count(options, option.name, &nyav2::FeatureOption::name) == 1);
        CHECK(std::ranges::count(options, option.field, &nyav2::FeatureOption::field) == 1);
        CHECK(option.maximum > 0);
        auto const parse = [&](int level) {
            return nyav2::parse_feature_override(std::format("{}@inter={}", option.name, level));
        };
        CHECK(!parse(-1));
        CHECK(!parse(option.maximum + 1));
        if (option.maximum < 255) {
            CHECK(!nyav2::valid_feature_override({
                .field = option.field,
                .level = static_cast<uint8_t>(option.maximum + 1),
            }));
        }
        for (auto const level : {uint8_t{0}, option.maximum}) {
            auto const parsed = checked_value(parse(level));
            CHECK(parsed.field == option.field);
            CHECK(nyav2::valid_feature_override(parsed));
            if (parsed.field == nullptr) {
                continue;
            }
            for (PictureTraits const traits : {key, base, leaf}) {
                PictureFeatures set = features(8, traits);
                PictureFeatures expected = set;
                if (!traits.is_intra) {
                    expected.*option.field = level;
                }
                nyav2::apply_feature_overrides({&parsed, 1}, traits, set);
                CHECK(set == expected);
            }
        }
        for (int p = nyav2::min_preset; p <= nyav2::max_preset; ++p) {
            for (PictureTraits const traits : {key, base, leaf}) {
                CHECK(features(p, traits).*option.field <= option.maximum);
            }
        }
    }
}

void fitted_chroma_choices() {
    nyav2::DecisionPicture picture;
    picture.speed.intra_cfl_level = 1;
    picture.speed.intra_mhccp_level = 1;
    nyav2::CflFeatures request;
    request.block.picture = &picture;
    request.cfl_allowed = true;
    request.mhccp_allowed = true;
    request.fitted = {-8, 8};
    nyav2::PresetPolicy const policy;
    auto const corner = policy.cfl_choices(request);
    CHECK(corner.items.size() == 6);
    CHECK(corner.items[0].type == nyav2::CflType::DerivedAlpha);
    CHECK(corner.items[1].type == nyav2::CflType::MultiHypothesis);
    CHECK(corner.items[2].alpha_u == -8);
    CHECK(corner.items[2].alpha_v == 7);
    CHECK(corner.items.back().alpha_u == -7);
    CHECK(corner.items.back().alpha_v == 8);
    request.fitted = {};
    auto const centre = policy.cfl_choices(request);
    CHECK(centre.items.size() == 10);
    for (size_t i = 1; i < centre.items.size(); ++i) {
        CHECK(nyav2::is_valid(centre.items[i]));
        CHECK(
            nyav2::cfl_choice_index(centre.items[i - 1]) < nyav2::cfl_choice_index(centre.items[i])
        );
    }
    picture.speed.intra_cfl_level = 3;
    picture.speed.intra_mhccp_level = 2;
    CHECK(policy.cfl_choices(request).items == nyav2::FullPolicy{}.cfl_choices(request).items);
}

void luma_pruning_by_rank() {
    using nyav2::keep_luma_rank;
    CHECK(keep_luma_rank(500, 100, 2, nyav2::no_margin));
    CHECK(keep_luma_rank(0, 0, 0, 33));
    CHECK(!keep_luma_rank(0, 0, 1, 33));
    CHECK(keep_luma_rank(149, 100, 2, 100));
    CHECK(!keep_luma_rank(150, 100, 2, 100));
    CHECK(!keep_luma_rank(149, 100, 1, 33));
    CHECK(keep_luma_rank(nyav2::infeasible_cost, nyav2::infeasible_cost - 1, 1, 33));
    CHECK(!keep_luma_rank(nyav2::infeasible_cost, 1, 1, 100));
    nyav2::DecisionPicture picture;
    nyav2::LumaModeFeatures request;
    request.block.picture = &picture;
    picture.speed.intra_rank_pruning = 1;
    auto const answer = nyav2::PresetPolicy{}.luma_modes(request);
    CHECK(answer.exact_margin == 100);
    CHECK(answer.refine_margin == 30);
    picture.speed.intra_rank_pruning = 2;
    picture.speed.intra_refine_margin = 10;
    CHECK(nyav2::PresetPolicy{}.luma_modes(request).refine_margin == 10);
    picture.speed = features(8, key);
    auto const key_modes = nyav2::PresetPolicy{}.luma_modes(request);
    CHECK(key_modes.exact_margin == 33);
    CHECK(key_modes.refine_margin == 15);
    CHECK(features(8, base).intra_rank_pruning == 0);
}

void transform_bound_after_rounding() {
    nyav2::DecisionPicture picture;
    nyav2::TxTypeFeatures request;
    request.block.picture = &picture;
    request.legal = 3;
    auto const keep = [&](uint8_t level, nyav2::RdCost cost) {
        picture.speed.tx_bound_pruning = level;
        auto const answer = nyav2::PresetPolicy{}.tx_types(request);
        return nyav2::within_margin(cost, 100, answer.refine_margin);
    };
    CHECK(keep(0, 1000));
    CHECK(keep(1, 200));
    CHECK(!keep(1, 201));
    CHECK(keep(2, 114));
    CHECK(!keep(2, 115));
}

void shape_pruning_preserves_a_split() {
    using enum nyav2::PartitionType;
    nyav2::DecisionPicture picture;
    picture.speed.rect_partition_level = 4;
    picture.speed.ext_partition_level = 2;
    nyav2::PartitionFeatures request;
    request.block.picture = &picture;
    request.block.rect.size = nyav2::BlockSize::Block32x32;
    for (auto const p : {None, Horz, Vert, Horz3, Vert3}) {
        request.legal.insert(p);
    }
    auto const keeps = [&](nyav2::PartitionType p) {
        return std::ranges::contains(nyav2::PresetPolicy{}.partitions(request).items, p);
    };
    CHECK(keeps(Vert3));
    for (int p = nyav2::min_preset; p <= nyav2::max_preset; ++p) {
        CHECK(features(p, key).partition_shape_pruning == (p < 6 ? 0 : p < 9 ? 1 : 3));
        for (PictureTraits const traits : {base, leaf}) {
            CHECK(features(p, traits).partition_shape_pruning == (p >= 6 ? 1 : 0));
        }
    }
    picture.speed.partition_shape_pruning = features(8, base).partition_shape_pruning;
    CHECK(picture.speed.partition_shape_pruning == 1);
    CHECK(keeps(Horz));
    CHECK(keeps(Vert));
    CHECK(!keeps(Vert3));
    picture.speed.partition_shape_pruning = features(9, key).partition_shape_pruning;
    CHECK(picture.speed.partition_shape_pruning == 3);
    CHECK(keeps(Horz));
    CHECK(!keeps(Vert));
    request.block.luma.gradient_x = 100;
    request.block.luma.gradient_y = 90;
    CHECK(!keeps(Horz));
    CHECK(keeps(Vert));
    request.block.rect.size = nyav2::BlockSize::Block128x128;
    CHECK(keeps(Horz) && keeps(Vert));
    request.block.rect.size = nyav2::BlockSize::Block32x16;
    CHECK(keeps(None) && keeps(Vert));
    request.block.rect.size = nyav2::BlockSize::Block32x32;
    request.block.luma.gradient_x = 200;
    request.block.luma.gradient_y = 90;
    CHECK(!keeps(Horz));
    CHECK(keeps(Vert));
    CHECK(keeps(Vert3));
    picture.speed.partition_shape_pruning = 2;
    CHECK(keeps(None));
    CHECK(keeps(Vert));
    CHECK(!keeps(Vert3));
    request.block.rect.size = nyav2::BlockSize::Block32x16;
    CHECK(keeps(Vert));
    CHECK(!keeps(None));
    request.block.luma.gradient_y = 500;
    CHECK(keeps(Vert) && keeps(None));
    request.legal = {};
    request.legal.insert(Horz);
    CHECK(keeps(Horz));
}

void reference_pruning_by_presearch() {
    nyav2::DecisionPicture picture;
    picture.speed.inter_reference_count = 5;
    nyav2::InterFeatures request;
    request.block.picture = &picture;
    request.references = {
        {.ref = 0, .searched = true, .sad = 160},
        {.ref = 1, .searched = true, .sad = 110},
        {.ref = 2, .searched = true, .sad = 100},
        {.ref = 3, .searched = true, .sad = 109},
        {.ref = 4},
    };
    auto const refs = [&](uint8_t level) {
        picture.speed.ref_sad_pruning = level;
        return nyav2::PresetPolicy{}.inter_references(request).items;
    };
    CHECK(refs(0).size() == 5);
    CHECK(refs(1).size() == 4);
    CHECK(std::ranges::equal(refs(2), std::array{2, 3, 4}));
    request.references[1].sad = 1;
    request.references[2].sad = 0;
    CHECK(std::ranges::equal(refs(2), std::array{2, 1, 4}));
    request.references[0].sad = UINT32_MAX;
    CHECK(refs(2).size() == 3);
}

void depth_exit_needs_sparse_uniform_reconstruction() {
    nyav2::DecisionPicture picture;
    nyav2::PartitionFeatures request;
    request.block.picture = &picture;
    request.block.rect.size = nyav2::BlockSize::Block16x16;
    int64_t end = 499;
    auto const errors = [&] {
        return std::array<int64_t, 4>{0, 0, end, end};
    };
    nyav2::PartitionNoneResult none{.eob_sum = 38};
    none.quadrant_errors.emplace(errors);
    auto const stops = [&] {
        return nyav2::PresetPolicy{}.stop_after_none(request, none);
    };
    CHECK(!stops());
    picture.speed.partition_flat_exit = 1;
    CHECK(stops());
    end = 500;
    CHECK(!stops());
    picture.bit_depth = nyav2::BitDepth::Ten;
    CHECK(stops());
    none.eob_sum = 39;
    CHECK(!stops());
    picture.speed.partition_flat_exit = 2;
    CHECK(stops());
    none.eob_sum = 64;
    CHECK(!stops());
    none.eob_sum = 0;
    none.quadrant_errors.reset();
    CHECK(!stops());
}

void secondary_transform_groups() {
    using enum nyav2::TxType;
    using nyav2::try_secondary_group;
    nyav2::DecisionPicture picture;
    nyav2::TxTypeFeatures request;
    request.block.picture = &picture;
    picture.speed.intra_ist_level = 2;
    auto const answer = [&](uint8_t level) {
        picture.speed.ist_group_pruning = level;
        return nyav2::PresetPolicy{}.ist_choices(request);
    };
    CHECK(try_secondary_group(answer(0).exact_count, DctDct, AdstAdst, 0));
    CHECK(!try_secondary_group(answer(1).exact_count, DctDct, AdstAdst, 5));
    CHECK(!try_secondary_group(answer(1).exact_count, DctDct, DctDct, 1));
    CHECK(try_secondary_group(answer(1).exact_count, DctDct, DctDct, 2));
    CHECK(!try_secondary_group(answer(2).exact_count, AdstAdst, AdstAdst, 3));
    CHECK(try_secondary_group(answer(2).exact_count, AdstAdst, AdstAdst, 4));
    CHECK(answer(1).items.size() == size_t{3} * nyav2::ist_kernel_count);
    CHECK(answer(2).items.size() == nyav2::ist_kernel_count);
    picture.speed.intra_ist_level = 0;
    CHECK(answer(2).items.empty());
    request.is_inter = true;
    CHECK(answer(2).exact_count == nyav2::all_candidates);
}

void overrides_replace_levels() {
    using nyav2::FeatureOverride;
    using nyav2::FeaturePictures;
    using nyav2::parse_feature_override;
    CHECK(
        parse_feature_override("tx_type_level=1")
        == (FeatureOverride{.field = &PictureFeatures::tx_type_level, .level = 1})
    );
    CHECK(
        parse_feature_override("partition_none_stop@inter=9")
        == (FeatureOverride{
            .field = &PictureFeatures::partition_none_stop,
            .level = 9,
            .pictures = FeaturePictures::Inter,
        })
    );
    CHECK(
        checked_value(parse_feature_override("tx_type_net_intra@intra=255")).pictures
        == FeaturePictures::Intra
    );
    CHECK(
        parse_feature_override("subpel_search_level=3")
        == (FeatureOverride{.field = &PictureFeatures::subpel_search_level, .level = 3})
    );
    for (char const* const text : {
             "",
             "tx_type_level",
             "tx_type_level=",
             "tx_type_level=256",
             "tx_type_level=-1",
             "tx_type_level=1x",
             "tx_type_level@leaf=1",
             "no_such_feature=1",
             "=1",
         }) {
        CHECK(!parse_feature_override(text));
    }
    std::array const overrides{
        checked_value(parse_feature_override("tx_type_level=3")),
        checked_value(parse_feature_override("tx_type_net_inter@inter=2")),
        checked_value(parse_feature_override("partition_none_stop@intra=1")),
        checked_value(parse_feature_override("partition_none_stop@intra=4")),
    };
    for (PictureTraits const traits : {key, base, leaf}) {
        PictureFeatures const preset = features(8, traits);
        PictureFeatures set = preset;
        nyav2::apply_feature_overrides(overrides, traits, set);
        CHECK(set.tx_type_level == 3);
        CHECK(set.tx_type_net_inter == (traits.is_intra ? preset.tx_type_net_inter : 2));
        // The later override of a feature wins.
        CHECK(set.partition_none_stop == (traits.is_intra ? 4 : preset.partition_none_stop));
        // Nothing else moves.
        set.tx_type_level = preset.tx_type_level;
        set.tx_type_net_inter = preset.tx_type_net_inter;
        set.partition_none_stop = preset.partition_none_stop;
        CHECK(set == preset);
    }
    // `low` is the inter pictures of temporal layers 0 and 1, `high` those above.
    std::array const layered{
        checked_value(parse_feature_override("cdef_level@low=4")),
        checked_value(parse_feature_override("cdef_level@high=5")),
        checked_value(parse_feature_override("temporal_reuse@inter=1")),
        checked_value(parse_feature_override("temporal_reuse@high=2")),
        checked_value(parse_feature_override("partition_refinement@high=4")),
    };
    CHECK(layered[0].pictures == FeaturePictures::Low);
    CHECK(layered[1].pictures == FeaturePictures::High);
    for (uint8_t layer = 0; layer < 5; ++layer) {
        PictureTraits const traits{.is_intra = false, .temporal_layer = layer};
        PictureFeatures set = features(8, traits);
        nyav2::apply_feature_overrides(layered, traits, set);
        CHECK(set.cdef_level == (layer <= 1 ? 4 : 5));
        CHECK(set.temporal_reuse == (layer <= 1 ? 1 : 2));
        CHECK(set.partition_refinement == (layer <= 1 ? 3 : 4));
    }
    PictureFeatures intra = features(8, key);
    nyav2::apply_feature_overrides(layered, key, intra);
    CHECK(intra == features(8, key));
}

// The exact stage takes the cheapest candidates within the count and the margin, and of each
// tool no more than its budget; a candidate over its budget does not use up the count.
void the_exact_stage_keeps_within_budgets() {
    using nyav2::InterTool;
    using nyav2::InterToolPlan;

    struct Scored {
        nyav2::RdCost score = 0;
        InterTool tool = InterTool::Plain;
    };

    constexpr std::array<Scored, 7> sorted{
        {
            {.score = 100, .tool = InterTool::Weighted},
            {.score = 101, .tool = InterTool::Weighted},
            {.score = 102, .tool = InterTool::Plain},
            {.score = 103, .tool = InterTool::Wedge},
            {.score = 104, .tool = InterTool::Weighted},
            {.score = 120, .tool = InterTool::Plain},
            {.score = 200, .tool = InterTool::Plain},
        },
    };
    auto const taken = [&](size_t keep, uint8_t margin, InterToolPlan const& plan) {
        std::vector<size_t> out;
        nyav2::take_ranked(std::span<Scored const>(sorted), keep, margin, plan, [&](size_t i) {
            out.push_back(i);
        });
        return out;
    };
    using Indices = std::vector<size_t>;
    // No budget and no margin: the first `keep`, as before the tools.
    CHECK(taken(3, nyav2::no_margin, {}) == (Indices{0, 1, 2}));
    CHECK(taken(99, nyav2::no_margin, {}) == (Indices{0, 1, 2, 3, 4, 5, 6}));
    // One weighted candidate: the second and third are passed over without using the count.
    InterToolPlan one_weighted;
    one_weighted.exact_budget[static_cast<size_t>(InterTool::Weighted)] = 1;
    CHECK(taken(4, nyav2::no_margin, one_weighted) == (Indices{0, 2, 3, 5}));
    // The margin ends the list at the first candidate beyond it, whatever its tool.
    CHECK(taken(99, 10, one_weighted) == (Indices{0, 2, 3}));
    CHECK(taken(99, 0, {}) == (Indices{0}));
    // A budget of 0 leaves a tool out; plain candidates have no budget.
    InterToolPlan none;
    none.exact_budget.fill(0);
    CHECK(taken(99, nyav2::no_margin, none) == (Indices{2, 5, 6}));
    // No preset's plan limits the plain candidates.
    constexpr std::array<Scored, 3> plain{{{.score = 1}, {.score = 2}, {.score = 3}}};
    for (int preset = nyav2::min_preset; preset <= nyav2::max_preset; ++preset) {
        size_t count = 0;
        nyav2::take_ranked(
            std::span<Scored const>(plain),
            3,
            nyav2::no_margin,
            nyav2::inter_tool_plan(features(preset, base)),
            [&](size_t) {
                ++count;
            }
        );
        CHECK(count == 3);
    }
}

} // namespace

int main() {
    inter_prediction_cost_and_margin();
    the_exact_stage_keeps_within_budgets();
    every_override_has_a_range();
    fitted_chroma_choices();
    luma_pruning_by_rank();
    transform_bound_after_rounding();
    shape_pruning_preserves_a_split();
    reference_pruning_by_presearch();
    depth_exit_needs_sparse_uniform_reconstruction();
    secondary_transform_groups();
    overrides_replace_levels();
    subpel_levels_name_a_refinement();
    multiple_reference_lines_follow_the_best_direction();
    joint_search_levels_name_a_plan();
    cwp_levels_name_a_plan();
    wedge_levels_name_a_plan();
    refinemv_levels_name_a_plan();
    ladder_is_monotonic();
    model_rules_spare_the_slow_presets();
    sequence_features_are_valid();
    traits_change_the_levels();
    intra_rules_of_inter_pictures();
    sequence_tools_gate_the_levels();
    return check_result();
}
