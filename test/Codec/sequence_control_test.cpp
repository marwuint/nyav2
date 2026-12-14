#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Common/reproducibility.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using nyav2::ConfigError;
using nyav2::EncoderConfig;
using nyav2::PlaneRect;
using nyav2::SequenceControl;

EncoderConfig valid() {
    return {.width = 1920, .height = 1080, .preset = 8, .thread_count = 4};
}

void derives_the_block_grid() {
    EncoderConfig config = valid();
    config.superblock_size = 256;
    config.intra_period = 1;
    config.tile_columns = 2;
    config.tile_rows = 2;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    // 1080 is a multiple of 8, so the coded size is the picture size.
    CHECK(sequence->mi_cols == 480);
    CHECK(sequence->mi_rows == 270);
    // The header signals 256x256 superblocks; intra frames are coded in 128x128 ones.
    CHECK(sequence->sequence_superblock_size == nyav2::BlockSize::Block256x256);
    CHECK(sequence->superblock_size == nyav2::BlockSize::Block128x128);
    CHECK(sequence->superblock_size_mi == 32);
    CHECK(sequence->sb_cols == 15);
    CHECK(sequence->sb_rows == 9);
    CHECK(sequence->superblock_count() == 135);
    CHECK(sequence->kernels != nullptr);

    // The tiles cover every superblock once.
    CHECK(sequence->tiles.size() == 4);
    int covered = 0;
    for (nyav2::TileRect const& tile : sequence->tiles) {
        CHECK(tile.sb_row_begin < tile.sb_row_end);
        CHECK(tile.sb_col_begin < tile.sb_col_end);
        covered += (tile.sb_row_end - tile.sb_row_begin) * (tile.sb_col_end - tile.sb_col_begin);
    }
    CHECK(covered == 135);

    // The last superblock row and column are cut at the coded size, in luma and in chroma.
    PlaneRect const luma = sequence->superblock_rect(0, 8, 14);
    CHECK(luma.x == 1792);
    CHECK(luma.y == 1024);
    CHECK(luma.width == 128);
    CHECK(luma.height == 56);
    PlaneRect const chroma = sequence->superblock_rect(1, 8, 14);
    CHECK(chroma.x == 896);
    CHECK(chroma.y == 512);
    CHECK(chroma.width == 64);
    CHECK(chroma.height == 28);
}

void reference_budget_follows_the_configured_levels() {
    for (int levels = 1; levels <= 6; ++levels) {
        EncoderConfig config = valid();
        config.hierarchical_levels = levels;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (!sequence) {
            continue;
        }
        for (int layer = 0; layer < levels; ++layer) {
            auto const features = sequence->picture_features({
                .is_intra = false,
                .is_reference = layer == 0 || layer + 1 < levels,
                .temporal_layer = static_cast<uint8_t>(layer),
            });
            bool const upper = layer != 0 && layer >= levels - 2;
            CHECK(features.inter_reference_count == (upper ? 2 : 3));
        }
    }
}

void fixed_restoration_disables_the_preset_search() {
    EncoderConfig config = valid();
    for (bool const enabled : {false, true}) {
        config.filters.restoration = enabled;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (sequence) {
            CHECK(sequence->picture_features({}).restoration_level == 0);
        }
    }
}

// The pools are large enough for the stages that hold pictures back.
void pool_sizes_cover_the_structure() {
    for (int levels = 1; levels <= 6; ++levels) {
        for (int const lookahead : {0, 16}) {
            EncoderConfig config = valid();
            config.hierarchical_levels = levels;
            config.lookahead = lookahead;
            auto const sequence = SequenceControl::create(config);
            CHECK(sequence.has_value());
            if (!sequence) {
                continue;
            }
            CHECK(sequence->structure.levels == levels);
            CHECK(sequence->coding_state_count >= 2);
            CHECK(
                std::cmp_greater(
                    sequence->picture_count,
                    nyav2::mini_gop_size(sequence->structure) + lookahead
                )
            );
            // The picture manager's window holds every coding state busy and as many waiting.
            CHECK(sequence->decode_window >= 2 * sequence->coding_state_count);
            CHECK(
                std::cmp_equal(
                    sequence->reconstruction_count,
                    nyav2::reference_slot_count + sequence->decode_window
                )
            );
            CHECK(sequence->reference_entry_count == sequence->reconstruction_count);
        }
    }
    // All intra needs no mini-GOP.
    EncoderConfig config = valid();
    config.intra_period = 1;
    config.hierarchical_levels = 5;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    CHECK(sequence->structure.levels == 1);
    CHECK(!sequence->scene.enabled);
    CHECK(sequence->scene.horizon == 1);
}

void random_access_tpl_covers_both_sides_of_the_anchor() {
    EncoderConfig config = valid();
    for (int const preset : {6, 7, 8}) {
        config.preset = preset;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        CHECK(sequence->lookahead == 2 * nyav2::mini_gop_size(sequence->structure));
        CHECK(sequence->rate_control.min_tpl_retained_q16 == 65536 / 16);
    }
    for (int const preset : {4, 5}) {
        config.preset = preset;
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence->lookahead == 32);
        CHECK(sequence->rate_control.min_tpl_retained_q16 == 1);
    }

    config = valid();
    config.lookahead = 16;
    auto const shorter = SequenceControl::create(config);
    CHECK(shorter->lookahead == 16);
    CHECK(shorter->rate_control.min_tpl_retained_q16 == 1);

    config.lookahead = 24;
    auto const explicit_window = SequenceControl::create(config);
    CHECK(explicit_window->lookahead == 24);
    CHECK(explicit_window->rate_control.min_tpl_retained_q16 == 65536 / 16);

    config = valid();
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    auto const low_delay = SequenceControl::create(config);
    CHECK(low_delay->lookahead == 16);
    CHECK(low_delay->rate_control.min_tpl_retained_q16 == 1);

    config = valid();
    config.lookahead_tools.tpl = false;
    CHECK(SequenceControl::create(config)->lookahead == 16);
}

void only_live_random_access_needs_extra_pictures() {
    EncoderConfig config = valid();
    config.scene.horizon = 1;
    auto const original = SequenceControl::create(config);
    CHECK(original.has_value());
    for (int const horizon : {1, 2, 3, 8, 16}) {
        config.scene.horizon = horizon;
        auto const seq = SequenceControl::create(config);
        CHECK(seq.has_value());
        CHECK(seq->scene.horizon == horizon);
        CHECK(seq->picture_count == original->picture_count + static_cast<size_t>(horizon - 1));
        CHECK(seq->reconstruction_count == original->reconstruction_count);
        CHECK(seq->coding_state_count == original->coding_state_count);
    }
    config.scene.enabled = false;
    CHECK(SequenceControl::create(config)->picture_count == original->picture_count);
    config.scene.enabled = true;
    config.scene.threshold = 0;
    CHECK(SequenceControl::create(config)->scene.horizon == 1);
    config.scene.threshold = 20;
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    auto const low_delay = SequenceControl::create(config);
    CHECK(low_delay->scene.horizon == 1);
    config.scene.horizon = 1;
    CHECK(SequenceControl::create(config)->picture_count == low_delay->picture_count);
}

// Each wrong setting is reported as itself, with its own message.
void rejects(
    void (*spoil)(EncoderConfig&),
    ConfigError expected,
    std::vector<std::string_view>& seen
) {
    EncoderConfig config = valid();
    spoil(config);
    auto const sequence = SequenceControl::create(config);
    CHECK(!sequence.has_value());
    CHECK(sequence.error() == expected);
    std::string_view const message = nyav2::config_error_message(expected);
    CHECK(!message.empty());
    CHECK(!std::ranges::contains(seen, message));
    seen.push_back(message);
}

void rejects_each_bad_setting() {
    std::vector<std::string_view> seen;
    rejects(
        [](EncoderConfig& c) {
            c.width = 8;
        },
        ConfigError::PictureSize,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.bit_depth = nyav2::BitDepth::Twelve;
        },
        ConfigError::BitDepth,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.frame_rate_den = 0;
        },
        ConfigError::FrameRate,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.color_primaries = 256;
        },
        ConfigError::ColorInfo,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.preset = 14;
        },
        ConfigError::Preset,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.decisions.offsets.u_ac = 64;
        },
        ConfigError::QuantizerOffsets,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.qp = 256;
        },
        ConfigError::Qp,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.intra_period = -1;
        },
        ConfigError::IntraPeriod,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.hierarchical_levels = 7;
        },
        ConfigError::HierarchicalLevels,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.lookahead = 500;
        },
        ConfigError::Lookahead,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.thread_count = -2;
        },
        ConfigError::ThreadCount,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.superblock_size = 32;
        },
        ConfigError::SuperblockSize,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.tile_columns = 500;
        },
        ConfigError::TileCount,
        seen
    );
    CHECK(nyav2::config_error_message(ConfigError::OutOfMemory) == "out of memory");
}

void expects_error(EncoderConfig const& config, ConfigError expected) {
    auto const sequence = SequenceControl::create(config);
    CHECK(!sequence.has_value());
    if (!sequence) {
        CHECK(sequence.error() == expected);
    }
}

// Scene detection and rate control settings out of range are reported as their own errors,
// with messages of their own.
void rejects_bad_scene_and_rate_settings() {
    std::vector<std::string_view> seen;
    rejects(
        [](EncoderConfig& c) {
            c.scene.threshold = 101;
        },
        ConfigError::SceneDetection,
        seen
    );
    rejects(
        [](EncoderConfig& c) {
            c.rate_control_mode = nyav2::RateControlMode::Vbr;
        },
        ConfigError::RateControl,
        seen
    );

    // The scene cut threshold is a percentage; the minimum key interval a count of pictures.
    EncoderConfig config = valid();
    config.scene.threshold = -1;
    expects_error(config, ConfigError::SceneDetection);
    config.scene.threshold = 101;
    expects_error(config, ConfigError::SceneDetection);
    config = valid();
    for (int const horizon : {0, 17}) {
        config.scene.horizon = horizon;
        expects_error(config, ConfigError::SceneDetection);
    }
    config = valid();
    config.min_key_interval = -1;
    expects_error(config, ConfigError::SceneDetection);
    for (int const threshold : {0, 20, 100}) {
        config = valid();
        config.scene.threshold = threshold;
        config.min_key_interval = threshold;
        CHECK(SequenceControl::create(config).has_value());
    }
    config = valid();
    config.scene.enabled = false;
    CHECK(SequenceControl::create(config).has_value());

    // A bitrate mode needs a bitrate of 1 kbps to 4 Gbps.
    for (auto const mode : {
             nyav2::RateControlMode::Vbr,
             nyav2::RateControlMode::CappedCrf,
             nyav2::RateControlMode::Cbr,
         }) {
        for (int64_t const bitrate :
             {int64_t{0}, int64_t{-1}, int64_t{999}, int64_t{4'000'000'001}}) {
            config = valid();
            config.rate_control_mode = mode;
            config.bitrate = bitrate;
            config.prediction_structure = nyav2::StructureKind::LowDelay;
            expects_error(config, ConfigError::RateControl);
        }
        for (int64_t const bitrate : {int64_t{1000}, int64_t{5'000'000}, int64_t{4'000'000'000}}) {
            config = valid();
            config.rate_control_mode = mode;
            config.bitrate = bitrate;
            config.prediction_structure = nyav2::StructureKind::LowDelay;
            CHECK(SequenceControl::create(config).has_value());
        }
    }

    // Constant bitrate is low delay only.
    config = valid();
    config.rate_control_mode = nyav2::RateControlMode::Cbr;
    config.bitrate = 2'000'000;
    expects_error(config, ConfigError::RateControl);
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    CHECK(SequenceControl::create(config).has_value());

    // The decoder buffer of Cbr: 20 to 10000 ms, its levels from 20 ms up to its size.
    constexpr auto bad_buffers = std::to_array<nyav2::BufferConfig>({
        {.size_ms = 10001, .initial_ms = 600, .optimal_ms = 600},
        {.size_ms = 19, .initial_ms = 19, .optimal_ms = 19},
        {.size_ms = 1000, .initial_ms = 1001, .optimal_ms = 600},
        {.size_ms = 1000, .initial_ms = 19, .optimal_ms = 600},
        {.size_ms = 1000, .initial_ms = 600, .optimal_ms = 1001},
        {.size_ms = 1000, .initial_ms = 600, .optimal_ms = 19},
    });
    for (nyav2::BufferConfig const& buffer : bad_buffers) {
        config = valid();
        config.rate_control_mode = nyav2::RateControlMode::Cbr;
        config.prediction_structure = nyav2::StructureKind::LowDelay;
        config.bitrate = 2'000'000;
        config.buffer = buffer;
        expects_error(config, ConfigError::RateControl);
    }
    constexpr auto good_buffers = std::to_array<nyav2::BufferConfig>({
        {.size_ms = 10000, .initial_ms = 10000, .optimal_ms = 20},
        {.size_ms = 20, .initial_ms = 20, .optimal_ms = 20},
        {.size_ms = 1000, .initial_ms = 600, .optimal_ms = 600},
    });
    for (nyav2::BufferConfig const& buffer : good_buffers) {
        config = valid();
        config.rate_control_mode = nyav2::RateControlMode::Cbr;
        config.prediction_structure = nyav2::StructureKind::LowDelay;
        config.bitrate = 2'000'000;
        config.buffer = buffer;
        CHECK(SequenceControl::create(config).has_value());
    }

    // The picture count is 0 when unknown, never negative.
    config = valid();
    config.picture_count = -1;
    expects_error(config, ConfigError::RateControl);
    config.picture_count = 0;
    CHECK(SequenceControl::create(config).has_value());
    config.picture_count = 100000;
    CHECK(SequenceControl::create(config).has_value());
}

// The sequence hands the rate controller the mode and targets of the configuration, with a
// lookahead of one mini-GOP for the modes that plan ahead and none for the others.
void carries_the_rate_control_settings() {
    struct Case {
        nyav2::RateControlMode mode;
        nyav2::StructureKind structure;
        bool plans_ahead;
    };

    for (Case const& c : {
             Case{
                 .mode = nyav2::RateControlMode::Crf,
                 .structure = nyav2::StructureKind::RandomAccess,
                 .plans_ahead = false,
             },
             Case{
                 .mode = nyav2::RateControlMode::Crf,
                 .structure = nyav2::StructureKind::LowDelay,
                 .plans_ahead = false,
             },
             Case{
                 .mode = nyav2::RateControlMode::Vbr,
                 .structure = nyav2::StructureKind::RandomAccess,
                 .plans_ahead = true,
             },
             Case{
                 .mode = nyav2::RateControlMode::Vbr,
                 .structure = nyav2::StructureKind::LowDelay,
                 .plans_ahead = true,
             },
             Case{
                 .mode = nyav2::RateControlMode::CappedCrf,
                 .structure = nyav2::StructureKind::RandomAccess,
                 .plans_ahead = true,
             },
             Case{
                 .mode = nyav2::RateControlMode::CappedCrf,
                 .structure = nyav2::StructureKind::LowDelay,
                 .plans_ahead = true,
             },
             Case{
                 .mode = nyav2::RateControlMode::Cbr,
                 .structure = nyav2::StructureKind::LowDelay,
                 .plans_ahead = false,
             },
         }) {
        for (int const levels : {3, 4}) {
            EncoderConfig config = valid();
            config.hierarchical_levels = levels;
            config.prediction_structure = c.structure;
            config.rate_control_mode = c.mode;
            config.bitrate = 3'500'000;
            config.buffer = {.size_ms = 2000, .initial_ms = 1500, .optimal_ms = 1200};
            config.frame_rate_num = 24000;
            config.frame_rate_den = 1001;
            config.picture_count = 240;
            auto const sequence = SequenceControl::create(config);
            CHECK(sequence.has_value());
            if (!sequence) {
                continue;
            }
            nyav2::RateControlConfig const& rate = sequence->rate_control;
            CHECK(rate.mode == c.mode);
            CHECK(rate.bitrate == 3'500'000);
            CHECK(rate.buffer.size_ms == 2000);
            CHECK(rate.buffer.initial_ms == 1500);
            CHECK(rate.buffer.optimal_ms == 1200);
            CHECK(rate.frame_rate_num == 24000);
            CHECK(rate.frame_rate_den == 1001);
            CHECK(rate.picture_count == 240);
            if (c.plans_ahead) {
                CHECK(rate.lookahead == nyav2::mini_gop_size(sequence->structure));
                CHECK(
                    rate.lookahead
                    == (c.structure == nyav2::StructureKind::LowDelay
                            ? 1
                            : static_cast<int>(1U << static_cast<unsigned>(levels - 1)))
                );
            } else {
                CHECK(rate.lookahead == 0);
            }
            // The pools hold the pictures the controller waits for.
            CHECK(
                std::cmp_greater(
                    sequence->picture_count,
                    nyav2::mini_gop_size(sequence->structure) + rate.lookahead
                )
            );
        }
    }
    // Constant quality is the default, and takes no bitrate.
    auto const sequence = SequenceControl::create(valid());
    CHECK(sequence.has_value());
    if (sequence) {
        CHECK(sequence->rate_control.mode == nyav2::RateControlMode::Crf);
        CHECK(sequence->rate_control.lookahead == 0);
        CHECK(sequence->rate_control.picture_count == 0);
    }
}

// A tuning value replaces the measured one of its class of pictures and no other, and one out
// of range is an error.
void tuning_replaces_single_table_values() {
    for (auto const kind : {nyav2::StructureKind::RandomAccess, nyav2::StructureKind::LowDelay}) {
        EncoderConfig config = valid();
        config.prediction_structure = kind;
        auto const measured = SequenceControl::create(config);
        config.tuning.qp_offsets[0] = -40;
        config.tuning.qp_offsets[3] = 5;
        config.tuning.lambda_mode[2] = 200;
        config.tuning.lambda_motion[0] = 64;
        config.tuning.lambda_trellis_luma[6] = 140;
        config.tuning.lambda_trellis_chroma[1] = 80;
        auto const tuned = SequenceControl::create(config);
        CHECK(measured.has_value() && tuned.has_value());
        if (!measured || !tuned) {
            continue;
        }
        nyav2::LayerOffsets offsets = measured->rate_control.offsets;
        offsets.key = -40;
        offsets.layers[2] = 5;
        CHECK(tuned->rate_control.offsets.key == offsets.key);
        CHECK(tuned->rate_control.offsets.layers == offsets.layers);
        nyav2::LambdaTable lambda = measured->lambda;
        CHECK(lambda == nyav2::LambdaTable{});
        lambda.mode[2] = 200;
        lambda.motion[0] = 64;
        lambda.trellis_luma[6] = 140;
        lambda.trellis_chroma[1] = 80;
        CHECK(tuned->lambda == lambda);
    }
    for (int const bad : {15, 1025, -128}) {
        EncoderConfig config = valid();
        config.tuning.lambda_trellis_chroma[4] = bad;
        CHECK(SequenceControl::create(config).error() == ConfigError::Tuning);
    }
    for (int const bad : {-129, 128}) {
        EncoderConfig config = valid();
        config.tuning.qp_offsets[1] = bad;
        CHECK(SequenceControl::create(config).error() == ConfigError::Tuning);
    }
    CHECK(nyav2::config_error_message(ConfigError::Tuning).contains("lambda factor"));
}

// The joint partition nets are float inference: a run whose pictures ask one is not
// reproducible, as the presets from 6 on are unless an override turns the nets off.
void a_partition_net_makes_a_run_non_reproducible() {
    auto const reproducible = [](int preset, std::initializer_list<std::string_view> features) {
        EncoderConfig config = valid();
        config.preset = preset;
        for (std::string_view const feature : features) {
            auto const parsed = nyav2::parse_feature_override(feature);
            CHECK(parsed.has_value());
            if (parsed) {
                config.decisions.feature_overrides.push_back(*parsed);
            }
        }
        auto const sequence = SequenceControl::create(config);
        CHECK(sequence.has_value());
        if (!sequence) {
            return false;
        }
        CHECK(sequence->partition_nets != nullptr);
        return sequence->reproducibility() == nyav2::Reproducibility::Reproducible;
    };
    CHECK(reproducible(5, {}));
    for (int const preset : {6, 8, 13}) {
        CHECK(!reproducible(preset, {}));
        CHECK(reproducible(preset, {"partition_net=0"}));
        CHECK(reproducible(preset, {"partition_model=0"}));
        // One kind of pictures is enough.
        CHECK(!reproducible(preset, {"partition_net@intra=0"}));
        CHECK(!reproducible(preset, {"partition_net=0", "partition_net@inter=1"}));
    }
    CHECK(!reproducible(5, {"partition_model=12", "partition_net=1"}));
    CHECK(reproducible(5, {"partition_net=3"}));
}

} // namespace

int main() {
    derives_the_block_grid();
    reference_budget_follows_the_configured_levels();
    fixed_restoration_disables_the_preset_search();
    pool_sizes_cover_the_structure();
    random_access_tpl_covers_both_sides_of_the_anchor();
    only_live_random_access_needs_extra_pictures();
    rejects_each_bad_setting();
    rejects_bad_scene_and_rate_settings();
    carries_the_rate_control_settings();
    tuning_replaces_single_table_values();
    a_partition_net_makes_a_run_non_reproducible();
    return check_result();
}
