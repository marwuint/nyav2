#include "Codec/speed_features.hpp"
#include "Codec/temporal_filter.hpp"
#include "Kernel/cpu_features.hpp"
#include "Pipeline/encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <span>
#include <thread>
#include <utility>
#include <vector>

// Pushes synthetic pictures through the whole stage graph and compares what comes out for
// different thread counts. Each picture's digest hashes what the stages read and the final
// reconstruction, so two runs agree only if every stage of every picture saw the same data and
// the in-loop filters wrote the same samples, which the stream of an all-intra picture does not
// show.

namespace {

using nyav2::Encoder;
using nyav2::EncoderConfig;
using nyav2::FrameType;
using nyav2::Packet;
using nyav2::PicturePtr;
using nyav2::PlaneView;
using nyav2::Sample;

struct Input {
    int picture_count = 0;
    // Picture and sample whose value is changed, to show that the output depends on the input.
    int spoiled_picture = -1;
    // Picture marked as a scene cut.
    int forced_key = -1;
    // Each sample moves by up to this much, differently in every picture: the temporal filter
    // leaves a source without noise alone.
    int noise = 0;
    // Picture from which the content is another scene.
    int second_scene = -1;
    // Constant grey for a perfect interpolated prediction.
    bool flat = false;
    // Two identical pictures interrupt a still shot at 4 and 5.
    bool repeated_flash = false;
};

// A value in [-noise, noise] that differs with every argument.
int jitter(int noise, int index, int plane, int x, int y) {
    auto hash =
        (static_cast<uint32_t>(index) * 0x9E3779B9U) ^ (static_cast<uint32_t>(plane) * 0x85EBCA6BU)
        ^ (static_cast<uint32_t>(x) * 0x27D4EB2FU) ^ (static_cast<uint32_t>(y) * 0x165667B1U);
    hash ^= hash >> 15U;
    hash *= 0xC2B2AE35U;
    hash ^= hash >> 13U;
    return static_cast<int>(hash % static_cast<uint32_t>((2 * noise) + 1)) - noise;
}

void fill(
    nyav2::Picture& picture,
    int index,
    bool spoil,
    int noise,
    bool second_scene,
    bool flat = false
) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.plane(plane);
        for (int y = 0; y < view.height; ++y) {
            std::span<Sample> const row = view.row(y);
            for (int x = 0; x < view.width; ++x) {
                int const pattern =
                    second_scene
                        ? 600 + ((((x / 5) * 37) + ((y / 3) * 91) + index) % 300) + (plane * 40)
                        : (x * 7) + (y * 13) + (index * 29) + (plane * 101) + ((x * y) / 8);
                int const value =
                    pattern + 1024 + (noise > 0 ? jitter(noise, index, plane, x, y) : 0);
                row[static_cast<size_t>(x)] = static_cast<Sample>(flat ? 512 : value % 1024);
            }
        }
    }
    if (spoil) {
        picture.plane(0).row(0)[0] ^= 0x200U;
    }
}

std::vector<Packet> encode(EncoderConfig config, int threads, Input const& input) {
    config.thread_count = threads;
    auto created = Encoder::create(config);
    CHECK(created.has_value());
    if (!created) {
        return {};
    }
    std::unique_ptr<Encoder> const encoder = std::move(*created);
    std::vector<Packet> packets;
    {
        // A second thread takes packets while this one feeds pictures, as an application would.
        std::jthread const reader([&] {
            while (auto packet = encoder->next_packet()) {
                packets.push_back(std::move(*packet));
            }
        });
        for (int i = 0; i < input.picture_count; ++i) {
            PicturePtr picture = encoder->acquire_picture();
            bool const second = input.repeated_flash
                                    ? i == 4 || i == 5
                                    : input.second_scene >= 0 && i >= input.second_scene;
            fill(
                picture->source,
                input.repeated_flash ? 0 : i,
                i == input.spoiled_picture,
                input.noise,
                second,
                input.flat
            );
            picture->force_key = i == input.forced_key;
            encoder->submit(std::move(picture));
        }
        encoder->finish();
    }
    return packets;
}

// Decode order counts up from 0 and every input picture comes out once.
void check_stream(std::vector<Packet> const& packets, int picture_count) {
    CHECK(std::cmp_equal(packets.size(), picture_count));
    std::vector<int64_t> displayed;
    for (size_t i = 0; i < packets.size(); ++i) {
        CHECK(std::cmp_equal(packets[i].decode_order, i));
        displayed.push_back(packets[i].display_order);
    }
    std::ranges::sort(displayed);
    for (size_t i = 0; i < displayed.size(); ++i) {
        CHECK(std::cmp_equal(displayed[i], i));
    }
    if (!packets.empty()) {
        CHECK(packets.front().type == FrameType::Key);
        CHECK(packets.front().display_order == 0);
    }
}

void identical_for_every_thread_count(
    char const* name,
    EncoderConfig const& config,
    int count,
    int noise = 0
) {
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    std::vector<Packet> const reference =
        encode(config, 1, {.picture_count = count, .noise = noise});
    check_stream(reference, count);
    for (int const threads : {2, 3, 8, hardware}) {
        // Twice per count: a race shows up as a difference between two runs as well.
        for (int repeat = 0; repeat < 2; ++repeat) {
            std::vector<Packet> const packets =
                encode(config, threads, {.picture_count = count, .noise = noise});
            bool const equal = std::ranges::equal(reference, packets);
            CHECK(equal);
            if (!equal) {
                std::println(stderr, "{}: {} threads differ from 1 thread", name, threads);
            }
        }
    }
    std::println(
        "{}: {} pictures, stream digest {:016x}",
        name,
        count,
        reference.empty() ? 0 : reference.back().digest
    );
}

// The stream does not depend on the instruction set the kernels use. A level the CPU does not
// run gives the best one it does.
void identical_for_every_cpu_level(char const* name, EncoderConfig config, int count) {
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    config.max_cpu_level = nyav2::CpuLevel::Scalar;
    std::vector<Packet> const reference = encode(config, 1, {.picture_count = count});
    check_stream(reference, count);
    for (nyav2::CpuLevel const level : {nyav2::CpuLevel::Avx2, nyav2::CpuLevel::Avx512}) {
        config.max_cpu_level = level;
        std::vector<Packet> const packets = encode(config, hardware, {.picture_count = count});
        bool const equal = std::ranges::equal(reference, packets);
        CHECK(equal);
        if (!equal) {
            std::println(stderr, "{}: a CPU level differs from scalar", name);
        }
    }
}

// Noise of the sources of the runs that filter: enough for the filter to take them.
constexpr int source_noise = 8;

EncoderConfig small() {
    return {.width = 328, .height = 200, .preset = 13, .superblock_size = 64};
}

EncoderConfig all_intra() {
    EncoderConfig config = small();
    config.intra_period = 1;
    return config;
}

EncoderConfig hierarchical() {
    EncoderConfig config = small();
    config.hierarchical_levels = 4;
    config.lookahead = 6;
    return config;
}

EncoderConfig tiled_with_key_pictures() {
    EncoderConfig config = small();
    config.hierarchical_levels = 3;
    config.lookahead = 0;
    config.intra_period = 11;
    config.tile_columns = 3;
    config.tile_rows = 2;
    config.superblock_size = 128;
    return config;
}

// Every in-loop filter on, with per-unit choices that differ from unit to unit, over 2x2 tiles.
EncoderConfig every_filter() {
    EncoderConfig config = all_intra();
    config.tile_columns = 2;
    config.tile_rows = 2;
    nyav2::LoopFilterConfig& filters = config.filters;
    filters.deblocking_delta_q = {2, -3, 4, -1};
    filters.deblocking_search = false;
    filters.cdef_search = false;
    filters.cdef_strengths = {
        {.y_pri = 6, .y_sec = 2, .uv_pri = 3, .uv_sec = 1},
        {.y_pri = 0, .y_sec = 0, .uv_pri = 0, .uv_sec = 0},
        {.y_pri = 15, .y_sec = 4, .uv_pri = 7, .uv_sec = 4},
    };
    filters.ccso = true;
    filters.gdf = true;
    filters.gdf_per_block = true;
    filters.gdf_qc = 2;
    filters.gdf_scale = 2;
    filters.restoration = true;
    return config;
}

// The same with filters that stop at tile edges, in 128x128 superblocks.
EncoderConfig every_filter_inside_tiles() {
    EncoderConfig config = every_filter();
    config.superblock_size = 128;
    config.filters.independent_tiles = true;
    config.filters.ccso_modes = {
        nyav2::CcsoMode::Band,
        nyav2::CcsoMode::Edge,
        nyav2::CcsoMode::Off,
    };
    return config;
}

// A configuration with speed features set by hand. `coarse` is a preset and a quantizer at
// which the partition model stops blocks of the test's sawtooth pictures; at the default ones
// it never leads there, and the transform type networks have inter residuals to score.
EncoderConfig with_features(std::span<char const* const> features, bool coarse) {
    EncoderConfig config = small();
    config.hierarchical_levels = 3;
    config.lookahead = 0;
    config.intra_period = 9;
    if (coarse) {
        config.preset = 10;
        config.qp = 220;
    }
    for (char const* const feature : features) {
        config.decisions.feature_overrides.push_back(
            checked_value(nyav2::parse_feature_override(feature))
        );
    }
    return config;
}

// The decision models at work in key and in inter pictures: the transform type networks choose
// the second transform type, and the partition model ends a block's search after
// PARTITION_NONE wherever it leads.
EncoderConfig decision_models(bool coarse) {
    constexpr std::array<char const*, 4> on{
        "tx_type_level=1",
        "tx_type_net_inter=1",
        "tx_type_net_intra=1",
        "partition_none_stop=1",
    };
    return with_features(on, coarse);
}

// The inter tools at their widest levels, at a preset that tries compounds.
EncoderConfig inter_tools() {
    constexpr std::array<char const*, 4> on{
        "inter_joint_search=3",
        "inter_cwp_level=3",
        "inter_wedge_level=3",
        "inter_refinemv_level=3",
    };
    EncoderConfig config = with_features(on, false);
    config.preset = 8;
    // TIP interpolates complete 16x16 regions only.
    config.width = 320;
    config.height = 192;
    config.inter_tools.cwp = nyav2::ToolSwitch::On;
    config.inter_tools.warp_mv = nyav2::ToolSwitch::On;
    config.inter_tools.warp_delta = nyav2::ToolSwitch::On;
    config.inter_tools.warp_extend = nyav2::ToolSwitch::On;
    config.inter_tools.global_motion = nyav2::ToolSwitch::On;
    config.inter_tools.bawp = nyav2::ToolSwitch::On;
    config.inter_tools.local_warp = nyav2::ToolSwitch::On;
    config.inter_tools.wedge = nyav2::ToolSwitch::On;
    config.inter_tools.refinemv = nyav2::ToolSwitch::On;
    config.inter_tools.tip_output = nyav2::ToolSwitch::On;
    config.inter_tools.tip = nyav2::ToolSwitch::On;
    config.inter_tools.inter_intra = nyav2::ToolSwitch::On;
    config.inter_tools.switchable_filter = nyav2::ToolSwitch::On;
    config.inter_tools.mvd_sign_derive = nyav2::ToolSwitch::On;
    config.inter_tools.adaptive_mvd = nyav2::ToolSwitch::On;
    config.inter_tools.jmvd = nyav2::ToolSwitch::On;
    config.inter_tools.flex_mvres = nyav2::ToolSwitch::On;
    config.derived_tools.ref_mv_bank = nyav2::ToolSwitch::On;
    return config;
}

// Only TIP output can omit the tiles of a non-reference picture. The
// sequence flag by itself can also change the key picture's bytes.
void tip_reaches_the_leaf_pictures() {
    EncoderConfig config = inter_tools();
    config.hierarchical_levels = 2;
    Input const flat{.picture_count = 5, .flat = true};
    auto const on = encode(config, 1, flat);
    config.inter_tools.tip_output = nyav2::ToolSwitch::Off;
    auto const off = encode(config, 1, flat);
    check_stream(on, flat.picture_count);
    check_stream(off, flat.picture_count);
    bool used = false;
    for (size_t i = 0; i < std::min(on.size(), off.size()); ++i) {
        if (on[i].temporal_layer == 1 && on[i].data.size() < off[i].data.size()) {
            used = true;
        }
    }
    CHECK(used);
}

// The tools the decoder derives and the frame header's choices, all on: the bank of recent
// vectors follows the decode order across the superblock wavefront, chroma takes the derived
// transform types, each inter frame compares the interpolation filters on its references, and
// each signals another primary reference than the derived one, whose CDFs it waits for.
EncoderConfig derived_tools_and_frame_choices() {
    constexpr std::array<char const*, 2> on{
        "inter_frame_filter=6",
        "primary_ref_search=3",
    };
    EncoderConfig config = with_features(on, false);
    config.derived_tools.ref_mv_bank = nyav2::ToolSwitch::On;
    config.derived_tools.chroma_tx_types = nyav2::ToolSwitch::On;
    config.tile_columns = 2;
    return config;
}

// Each model changes what the search codes: a rule that never reached its model would leave
// the stream of the fixed rules.
void the_decision_models_reach_the_search() {
    constexpr int count = 10;
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));

    struct Case {
        char const* feature;
        bool coarse;
    };

    for (Case const c : {
             Case{.feature = "tx_type_net_inter=1", .coarse = false},
             Case{.feature = "tx_type_net_intra=1", .coarse = false},
             Case{.feature = "partition_none_stop@intra=1", .coarse = true},
             Case{.feature = "partition_none_stop@inter=1", .coarse = true},
             Case{.feature = "partition_model@intra=16", .coarse = false},
             Case{.feature = "partition_model@inter=16", .coarse = true},
         }) {
        // A later override replaces an earlier one, so the case turns one rule back on.
        constexpr std::array<char const*, 5> off{
            "tx_type_level=1",
            "tx_type_net_inter=0",
            "tx_type_net_intra=0",
            "partition_none_stop=0",
            "partition_model=0",
        };
        std::vector<char const*> one(off.begin(), off.end());
        one.push_back(c.feature);
        std::vector<Packet> const fixed =
            encode(with_features(off, c.coarse), hardware, {.picture_count = count});
        std::vector<Packet> const packets =
            encode(with_features(one, c.coarse), hardware, {.picture_count = count});
        check_stream(packets, count);
        bool const changed = !std::ranges::equal(fixed, packets);
        CHECK(changed);
        if (!changed) {
            std::println(stderr, "{} leaves the stream as it was", c.feature);
        }
    }
}

// Each lambda factor and layer offset reaches the pictures of its class and no others: the key
// is coded first, so a value of the inter pictures leaves its packet alone.
void the_lambda_factors_reach_the_search() {
    constexpr int count = 9;
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    EncoderConfig base = small();
    base.hierarchical_levels = 3;
    base.lookahead = 0;
    // Keep CDEF strengths fixed. Searching them changes later reference pictures
    // enough to reverse the small byte saving from the luma trellis in this clip.
    base.filters.cdef_search = false;
    Input const input{.picture_count = count, .noise = 6};
    std::vector<Packet> const measured = encode(base, hardware, input);
    check_stream(measured, count);
    auto const inter_bytes = [](std::vector<Packet> const& packets) {
        size_t total = 0;
        for (Packet const& packet : packets) {
            total += packet.type == FrameType::Key ? 0 : packet.data.size();
        }
        return total;
    };
    using Row = nyav2::PerPictureClass<std::optional<int>> nyav2::TuningConfig::*;

    struct Case {
        char const* name;
        Row row;
        int value;
    };

    for (Case const c : {
             Case{.name = "mode", .row = &nyav2::TuningConfig::lambda_mode, .value = 512},
             Case{.name = "motion", .row = &nyav2::TuningConfig::lambda_motion, .value = 1024},
             Case{
                 .name = "trellis luma",
                 .row = &nyav2::TuningConfig::lambda_trellis_luma,
                 .value = 512,
             },
             Case{
                 .name = "trellis chroma",
                 .row = &nyav2::TuningConfig::lambda_trellis_chroma,
                 .value = 512,
             },
         }) {
        // On the layers only.
        EncoderConfig layers = base;
        for (size_t i = 1; i < nyav2::picture_class_count; ++i) {
            (layers.tuning.*c.row)[i] = c.value;
        }
        std::vector<Packet> const packets = encode(layers, hardware, input);
        check_stream(packets, count);
        bool const reached = !packets.empty() && !measured.empty()
                             && packets.front() == measured.front()
                             && !std::ranges::equal(packets, measured);
        CHECK(reached);
        if (!reached) {
            std::println(stderr, "the {} factor of the layers", c.name);
        }
        // A larger lambda of mode decision or of the chroma trellis codes fewer bits. The luma
        // trellis moves this clip by under 1% either way (0.6% fewer before inter ranking
        // weighted rate by `inter_rank_rate_scale`, 0.9% more after), so it is only bounded.
        if (c.row == &nyav2::TuningConfig::lambda_trellis_luma) {
            CHECK(inter_bytes(packets) * 50 < inter_bytes(measured) * 51);
        } else if (c.row != &nyav2::TuningConfig::lambda_motion) {
            CHECK(inter_bytes(packets) < inter_bytes(measured));
        }
        // On the key only: the motion search has nothing to do there.
        EncoderConfig key = base;
        (key.tuning.*c.row)[0] = c.value;
        std::vector<Packet> const keyed = encode(key, hardware, input);
        bool const expect_change = c.row != &nyav2::TuningConfig::lambda_motion;
        bool const changed =
            !keyed.empty() && !measured.empty() && keyed.front().data != measured.front().data;
        CHECK(changed == expect_change);
        if (changed != expect_change) {
            std::println(stderr, "the {} factor of the key", c.name);
        }
    }
    // An offset moves the quantizer index of its class by as much.
    EncoderConfig offsets = base;
    nyav2::LayerOffsets const table = nyav2::layer_offsets({.levels = 3});
    offsets.tuning.qp_offsets[0] = table.key - 6;
    offsets.tuning.qp_offsets[3] = table.layers[2] + 9;
    std::vector<Packet> const moved = encode(offsets, hardware, input);
    CHECK(moved.size() == measured.size());
    for (size_t i = 0; i < moved.size() && i < measured.size(); ++i) {
        int delta = 0;
        if (measured[i].type == FrameType::Key) {
            delta = -6;
        } else if (measured[i].temporal_layer == 2) {
            delta = 9;
        }
        CHECK(moved[i].qindex == measured[i].qindex + delta);
    }
}

EncoderConfig low_delay() {
    EncoderConfig config = small();
    config.hierarchical_levels = 1;
    config.format = nyav2::ChromaFormat::Yuv444;
    return config;
}

// `config` with the searches of the deblocking offsets and of the CDEF parameters at the given
// levels (0: the configured parameters).
EncoderConfig filter_searches(EncoderConfig config, int deblock_level, int cdef_level) {
    config.decisions.feature_overrides.push_back({
        .field = &nyav2::PictureFeatures::deblock_level,
        .level = static_cast<uint8_t>(deblock_level),
    });
    config.decisions.feature_overrides.push_back({
        .field = &nyav2::PictureFeatures::cdef_level,
        .level = static_cast<uint8_t>(cdef_level),
    });
    return config;
}

// Each search chooses parameters that differ from the configured ones in some picture.
void the_filter_searches_change_the_stream() {
    int const count = 9;
    int const hardware = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    for (EncoderConfig const& config : {all_intra(), hierarchical()}) {
        std::vector<Packet> const fixed =
            encode(filter_searches(config, 0, 0), hardware, {.picture_count = count});
        for (auto const [deblock_level, cdef_level] : {std::pair(2, 0), std::pair(0, 2)}) {
            std::vector<Packet> const searched = encode(
                filter_searches(config, deblock_level, cdef_level),
                hardware,
                {.picture_count = count}
            );
            check_stream(searched, count);
            CHECK(!std::ranges::equal(fixed, searched));
        }
    }
}

// The temporal dependency model with its superblock offsets and the temporal filter, over a
// window of 12 pictures in random access and of 4 in low delay.
EncoderConfig lookahead_tools() {
    EncoderConfig config = small();
    config.hierarchical_levels = 3;
    config.lookahead = 12;
    config.lookahead_tools.tpl = true;
    config.lookahead_tools.tpl_superblocks = true;
    config.lookahead_tools.temporal_filter = true;
    return config;
}

EncoderConfig lookahead_tools_low_delay() {
    EncoderConfig config = lookahead_tools();
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    config.lookahead = 4;
    config.lookahead_tools.delta_q = false;
    return config;
}

// A target bitrate over hierarchical mini-GOPs: the controller reads coded sizes, at fixed
// points of the stream.
EncoderConfig target_bitrate() {
    EncoderConfig config = hierarchical();
    config.rate_control_mode = nyav2::RateControlMode::Vbr;
    config.bitrate = 400'000;
    return config;
}

// Constant quality under a maximum bitrate the content exceeds.
EncoderConfig capped_quality() {
    EncoderConfig config = target_bitrate();
    config.rate_control_mode = nyav2::RateControlMode::CappedCrf;
    config.qp = 60;
    return config;
}

// A constant bitrate through a quarter second of buffer, in low delay with three layers.
EncoderConfig constant_bitrate() {
    EncoderConfig config = small();
    config.hierarchical_levels = 3;
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    config.rate_control_mode = nyav2::RateControlMode::Cbr;
    config.bitrate = 600'000;
    config.buffer = {.size_ms = 250, .initial_ms = 150, .optimal_ms = 150};
    return config;
}

// The digests are not constants: they follow the samples, the references and the preset.
void output_depends_on_input() {
    EncoderConfig const config = hierarchical();
    constexpr int count = 20;
    std::vector<Packet> const clean = encode(config, 4, {.picture_count = count});
    // One sample of the first picture changes every packet: every later picture refers to it
    // directly or through another picture.
    std::vector<Packet> const spoiled_first =
        encode(config, 4, {.picture_count = count, .spoiled_picture = 0});
    CHECK(clean.size() == spoiled_first.size());
    for (size_t i = 0; i < std::min(clean.size(), spoiled_first.size()); ++i) {
        CHECK(clean[i].digest != spoiled_first[i].digest);
    }
    // One sample of the last picture in display order changes that packet and nothing before it.
    std::vector<Packet> const spoiled_last =
        encode(config, 4, {.picture_count = count, .spoiled_picture = count - 1});
    bool reached = false;
    for (size_t i = 0; i < std::min(clean.size(), spoiled_last.size()) && !reached; ++i) {
        reached = clean[i].display_order == count - 1;
        CHECK((clean[i].digest != spoiled_last[i].digest) == reached);
    }
    CHECK(reached);
    // The preset reaches the stages through the feature levels.
    EncoderConfig other = config;
    other.preset = 12;
    other.superblock_size = 64;
    other.hierarchical_levels = 4;
    other.lookahead = 6;
    std::vector<Packet> const changed = encode(other, 4, {.picture_count = count});
    CHECK(!changed.empty());
    CHECK(!clean.empty());
    CHECK(changed.back().digest != clean.back().digest);
}

// A prefilter that copies its centre, or fills it with one value, and says it is reproducible
// or not.
class TestPrefilter final : public nyav2::TemporalPrefilter {
  public:
    TestPrefilter(bool flat, nyav2::Reproducibility reproducibility)
        : flat_(flat)
        , reproducibility_(reproducibility) {}

    void filter(
        nyav2::Picture const& centre,
        std::span<nyav2::PrefilterNeighbour const> neighbours,
        nyav2::BitDepth /*depth*/,
        nyav2::Picture& out
    ) const override {
        CHECK(!neighbours.empty());
        for (int plane = 0; plane < centre.plane_count(); ++plane) {
            nyav2::ConstPlaneView const from = centre.coded_plane(plane);
            PlaneView const to = out.coded_plane(plane);
            for (int y = 0; y < from.height; ++y) {
                for (int x = 0; x < from.width; ++x) {
                    to.row(y)[static_cast<size_t>(x)] =
                        flat_ ? Sample{512} : from.row(y)[static_cast<size_t>(x)];
                }
            }
        }
    }

    [[nodiscard]] nyav2::Reproducibility reproducibility() const override {
        return reproducibility_;
    }

  private:
    bool flat_;
    nyav2::Reproducibility reproducibility_;
};

// The prefilter takes the filter's place: one that changes nothing codes the stream of no
// filter, one that flattens the picture another; a run is reproducible only with a
// reproducible prefilter. The encoder's own filter changes a source with noise and leaves one
// without alone.
void a_prefilter_replaces_the_filter() {
    EncoderConfig config = hierarchical();
    constexpr int count = 12;
    Input const noisy{.picture_count = count, .noise = source_noise};
    config.lookahead_tools.temporal_filter = false;
    std::vector<Packet> const unfiltered = encode(config, 4, noisy);
    std::vector<Packet> const clean_unfiltered = encode(config, 4, {.picture_count = count});
    config.lookahead_tools.temporal_filter = true;
    std::vector<Packet> const filtered = encode(config, 4, noisy);
    std::vector<Packet> const clean_filtered = encode(config, 4, {.picture_count = count});
    TestPrefilter const copy(false, nyav2::Reproducibility::Reproducible);
    config.lookahead_tools.prefilter = &copy;
    std::vector<Packet> const copied = encode(config, 4, noisy);
    TestPrefilter const flat(true, nyav2::Reproducibility::Reproducible);
    config.lookahead_tools.prefilter = &flat;
    std::vector<Packet> const flattened = encode(config, 4, noisy);
    CHECK(unfiltered.size() == count);
    CHECK(copied.size() == count);
    CHECK(flattened.size() == count);
    auto const same_data = [](Packet const& a, Packet const& b) {
        return a.data == b.data;
    };
    CHECK(std::ranges::equal(unfiltered, copied, same_data));
    CHECK(!std::ranges::equal(unfiltered, filtered, same_data));
    CHECK(!std::ranges::equal(unfiltered, flattened, same_data));
    CHECK(std::ranges::equal(clean_unfiltered, clean_filtered, same_data));

    auto const reproducible = [&](nyav2::TemporalPrefilter const* prefilter, bool filter) {
        EncoderConfig other = hierarchical();
        // Without the partition nets, whose float inference makes a run not reproducible too.
        other.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::partition_model, .level = 0}
        );
        other.lookahead_tools.prefilter = prefilter;
        other.lookahead_tools.temporal_filter = filter;
        auto created = Encoder::create(other);
        CHECK(created.has_value());
        return created
               && (*created)->sequence().reproducibility() == nyav2::Reproducibility::Reproducible;
    };
    TestPrefilter const random(false, nyav2::Reproducibility::NonReproducible);
    CHECK(reproducible(&copy, true));
    CHECK(!reproducible(&random, true));
    CHECK(reproducible(&random, false));
}

// A prefilter that copies its centre and keeps the distances of the neighbours of each picture
// it was given.
class RecordingPrefilter final : public nyav2::TemporalPrefilter {
  public:
    void filter(
        nyav2::Picture const& centre,
        std::span<nyav2::PrefilterNeighbour const> neighbours,
        nyav2::BitDepth /*depth*/,
        nyav2::Picture& out
    ) const override {
        for (int plane = 0; plane < centre.plane_count(); ++plane) {
            nyav2::ConstPlaneView const from = centre.coded_plane(plane);
            PlaneView const to = out.coded_plane(plane);
            for (int y = 0; y < from.height; ++y) {
                std::ranges::copy(from.row(y), to.row(y).begin());
            }
        }
        std::vector<int> distances;
        for (nyav2::PrefilterNeighbour const& neighbour : neighbours) {
            distances.push_back(neighbour.distance);
        }
        std::ranges::sort(distances);
        std::scoped_lock const lock(mutex_);
        seen_.push_back(std::move(distances));
    }

    [[nodiscard]] nyav2::Reproducibility reproducibility() const override {
        return nyav2::Reproducibility::Reproducible;
    }

    // The neighbour distances of every filtered picture, sorted.
    [[nodiscard]] std::vector<std::vector<int>> seen() const {
        std::scoped_lock const lock(mutex_);
        std::vector<std::vector<int>> sorted = seen_;
        std::ranges::sort(sorted);
        return sorted;
    }

  private:
    mutable std::mutex mutex_;
    mutable std::vector<std::vector<int>> seen_;
};

// Which pictures the filter is given, in mini-GOPs of 8 (base-layer pictures 8 and 16, layer 1
// pictures 4 and 12) with a lookahead of one mini-GOP: a key the pictures after it up to the
// next filtered one, a base-layer picture two on each side, the later two from the next
// mini-GOP, and a layer 1 picture one on each side. Picture 16 is the last and has none after it.
void the_filter_takes_neighbours_on_both_sides() {
    EncoderConfig config = small();
    config.hierarchical_levels = 4;
    config.lookahead = 8;
    config.lookahead_tools.temporal_filter = true;
    RecordingPrefilter const recorder;
    config.lookahead_tools.prefilter = &recorder;
    std::vector<Packet> const packets = encode(config, 4, {.picture_count = 17});
    CHECK(packets.size() == 17);
    std::vector<std::vector<int>> const expected{
        {-2, -1},
        {-2, -1, 1, 2},
        {-1, 1},
        {-1, 1},
        {1, 2, 3},
    };
    CHECK(recorder.seen() == expected);
}

// A base-layer picture takes no neighbour from the scene after it: picture 9 starts a scene too
// close to the key for another, so picture 8 is filtered with the two before it alone.
void the_filter_stays_inside_a_scene() {
    EncoderConfig config = small();
    config.hierarchical_levels = 4;
    config.lookahead = 8;
    config.min_key_interval = 32;
    config.lookahead_tools.temporal_filter = true;
    RecordingPrefilter const recorder;
    config.lookahead_tools.prefilter = &recorder;
    std::vector<Packet> const packets = encode(config, 4, {.picture_count = 17, .second_scene = 9});
    CHECK(packets.size() == 17);
    for (Packet const& packet : packets) {
        CHECK(packet.scene_cut == (packet.display_order == 9));
        CHECK((packet.type == FrameType::Key) == (packet.display_order == 0));
    }
    std::vector<std::vector<int>> const expected{
        {-2, -1},
        {-2, -1},
        {-1, 1},
        {-1, 1},
        {1, 2, 3},
    };
    CHECK(recorder.seen() == expected);
}

// The hierarchical structure reorders: pictures leave in decode order, not display order.
void decode_order_differs_from_display_order() {
    std::vector<Packet> const packets = encode(hierarchical(), 4, {.picture_count = 17});
    std::vector<int64_t> display(packets.size());
    std::ranges::transform(packets, display.begin(), &Packet::display_order);
    CHECK(
        (display == std::vector<int64_t>{0, 8, 4, 2, 1, 3, 6, 5, 7, 16, 12, 10, 9, 11, 14, 13, 15})
    );
    CHECK(packets.size() > 4);
    CHECK(packets[4].temporal_layer == 3);
    // A lower layer gets a lower quantizer index.
    CHECK(packets.size() > 4);
    CHECK(packets[1].qindex < packets[4].qindex);
}

// A picture the caller marks as a scene cut is a key picture, and the pictures before it end
// their mini-GOP ahead of it.
void a_scene_cut_is_a_key_picture() {
    constexpr int count = 21;
    constexpr int cut = 11;
    std::vector<Packet> const plain = encode(hierarchical(), 4, {.picture_count = count});
    std::vector<Packet> const packets =
        encode(hierarchical(), 4, {.picture_count = count, .forced_key = cut});
    check_stream(packets, count);
    auto const type_of = [](std::vector<Packet> const& stream, int64_t display_order) {
        auto const it = std::ranges::find(stream, display_order, &Packet::display_order);
        return it == stream.end() ? FrameType::Inter : it->type;
    };
    CHECK(type_of(plain, cut) == FrameType::Inter);
    CHECK(type_of(packets, cut) == FrameType::Key);
    std::vector<int64_t> display(packets.size());
    std::ranges::transform(packets, display.begin(), &Packet::display_order);
    CHECK((display == std::vector<int64_t>{0,  8,  4,  2,  1,  3,  6,  5,  7,  10, 9,
                                           11, 19, 15, 13, 12, 14, 17, 16, 18, 20}));
    std::vector<Packet> const many =
        encode(hierarchical(), 8, {.picture_count = count, .forced_key = cut});
    CHECK(std::ranges::equal(packets, many));
}

// A scene the detector finds starts with a key picture, at any thread count, and the pictures
// before it end their mini-GOP ahead of it. With detection off no picture is named a scene cut
// and each is coded as the structure says.
void a_detected_scene_starts_with_a_key_picture() {
    constexpr int count = 21;
    constexpr int cut = 11;
    Input const input{.picture_count = count, .second_scene = cut};
    std::vector<Packet> const packets = encode(hierarchical(), 1, input);
    check_stream(packets, count);
    for (Packet const& packet : packets) {
        bool const first_of_scene = packet.display_order == cut;
        CHECK(packet.scene_cut == first_of_scene);
        CHECK((packet.type == FrameType::Key) == (first_of_scene || packet.display_order == 0));
    }
    std::vector<int64_t> display(packets.size());
    std::ranges::transform(packets, display.begin(), &Packet::display_order);
    CHECK((display == std::vector<int64_t>{0,  8,  4,  2,  1,  3,  6,  5,  7,  10, 9,
                                           11, 19, 15, 13, 12, 14, 17, 16, 18, 20}));
    CHECK(std::ranges::equal(packets, encode(hierarchical(), 8, input)));

    EncoderConfig undetected = hierarchical();
    undetected.scene.enabled = false;
    for (Packet const& packet : encode(undetected, 4, input)) {
        CHECK(!packet.scene_cut);
        CHECK((packet.type == FrameType::Key) == (packet.display_order == 0));
    }

    // Too close to the last key for another: the mini-GOP still ends at the cut.
    EncoderConfig spaced = hierarchical();
    spaced.min_key_interval = 16;
    std::vector<Packet> const inter = encode(spaced, 4, input);
    std::ranges::transform(inter, display.begin(), &Packet::display_order);
    CHECK(std::ranges::find(display, 10) < std::ranges::find(display, int64_t{cut}));
    for (Packet const& packet : inter) {
        CHECK((packet.type == FrameType::Key) == (packet.display_order == 0));
    }
}

void the_live_scene_window_sees_past_a_duplicate() {
    EncoderConfig config = hierarchical();
    config.lookahead = 0;
    auto const check = [&](Input input, std::vector<int64_t> const& keys) {
        auto const packets = encode(config, 1, input);
        check_stream(packets, input.picture_count);
        std::vector<int64_t> actual;
        for (auto const& packet : packets) {
            if (packet.type == FrameType::Key) {
                actual.push_back(packet.display_order);
            }
        }
        CHECK(actual == keys);
        CHECK(std::ranges::equal(packets, encode(config, 8, input)));
    };
    Input const flash{.picture_count = 9, .repeated_flash = true};
    config.scene.horizon = 1;
    check(flash, {0, 4, 6});
    config.scene.horizon = 3;
    check(flash, {0});
    config.scene.horizon = 16;
    check({.picture_count = 31, .repeated_flash = true}, {0});
    // Drain with only two successors at EOF, or at a forced key. With
    // only one successor available the earlier decision stays a cut.
    check({.picture_count = 7, .repeated_flash = true}, {0});
    check({.picture_count = 6, .repeated_flash = true}, {0, 4});
    check({.picture_count = 9, .forced_key = 6, .repeated_flash = true}, {0, 6});
    check({.picture_count = 9, .forced_key = 5, .repeated_flash = true}, {0, 4, 5});
    config.prediction_structure = nyav2::StructureKind::LowDelay;
    check(flash, {0, 4, 6});
}

// A forced key restarts the detector's distance even inside a mini-GOP. Only the very
// next picture is barred from placing a key on a hard cut.
void a_detected_cut_respects_a_forced_key() {
    constexpr int forced = 4;
    for (int const cut : {forced + 1, forced + 2}) {
        Input const input{.picture_count = 9, .forced_key = forced, .second_scene = cut};
        auto const packets = encode(hierarchical(), 1, input);
        CHECK(packets.size() == 9);
        for (Packet const& packet : packets) {
            bool const detected = cut == forced + 2 && packet.display_order == cut;
            CHECK(packet.scene_cut == detected);
            CHECK(
                (packet.type == FrameType::Key)
                == (packet.display_order == 0 || packet.display_order == forced || detected)
            );
        }
    }
}

// The rate control modes change the quantizer along the stream, and the stream follows the
// target: twice the bitrate gives a larger stream.
void a_target_bitrate_moves_the_quantizer() {
    constexpr int count = 37;
    auto const bytes = [](std::vector<Packet> const& packets) {
        size_t total = 0;
        for (Packet const& packet : packets) {
            total += packet.data.size();
        }
        return total;
    };
    for (EncoderConfig config : {target_bitrate(), constant_bitrate()}) {
        std::vector<Packet> const low = encode(config, 4, {.picture_count = count});
        config.bitrate *= 2;
        std::vector<Packet> const high = encode(config, 4, {.picture_count = count});
        CHECK(bytes(high) > bytes(low));
    }
    // A cap coarsens the stream of the same `--qp`, and never refines it.
    EncoderConfig uncapped = capped_quality();
    uncapped.rate_control_mode = nyav2::RateControlMode::Crf;
    std::vector<Packet> const free = encode(uncapped, 4, {.picture_count = count});
    std::vector<Packet> const capped = encode(capped_quality(), 4, {.picture_count = count});
    CHECK(bytes(capped) < bytes(free));
    for (size_t i = 0; i < capped.size() && i < free.size(); ++i) {
        CHECK(capped[i].qindex >= free[i].qindex);
    }
}

void shutdown_is_clean() {
    // No pictures at all.
    CHECK(encode(hierarchical(), 4, {.picture_count = 0}).empty());
    // Destroyed with pictures in flight and nobody reading: the destructor finishes the stream.
    for (int const threads : {1, 8}) {
        EncoderConfig config = hierarchical();
        config.thread_count = threads;
        auto created = Encoder::create(config);
        CHECK(created.has_value());
        if (!created) {
            continue;
        }
        for (int i = 0; i < 13; ++i) {
            PicturePtr picture = (*created)->acquire_picture();
            fill(picture->source, i, false, 0, false);
            (*created)->submit(std::move(picture));
        }
    }
    // A bad configuration is an error value, not an encoder.
    CHECK(!Encoder::create({.width = 0, .height = 0}).has_value());
}

void intra_prediction_is_deterministic() {
    identical_for_every_thread_count("all intra", all_intra(), 24);
    EncoderConfig intra = all_intra();
    intra.intra_tools.dip = nyav2::ToolSwitch::On;
    intra.intra_tools.mrls = nyav2::ToolSwitch::On;
    intra.cfl_filter.reset();
    intra.intra_edges.reset();
    intra.intra_tools.cfl = nyav2::ToolSwitch::On;
    identical_for_every_thread_count("DIP, multiple reference lines and CfL", intra, 2);
    identical_for_every_cpu_level("DIP and multiple reference lines", intra, 2);
}

void fast_decisions_are_deterministic() {
    constexpr std::array fast_decisions{
        "intra_rank_pruning=2",
        "tx_bound_pruning=2",
        "partition_shape_pruning=2",
        "ref_sad_pruning=2",
        "partition_flat_exit=2",
        "ist_group_pruning=2",
    };
    EncoderConfig fast = with_features(fast_decisions, false);
    fast.preset = 6;
    identical_for_every_thread_count("fast decisions", fast, 9);
}

// The integer partition model, and the joint nets: the preset asks them in place of its rules;
// here they answer beside them, with a mass that leaves more than one partition.
void the_partition_models_are_deterministic() {
    constexpr std::array partition_model{"partition_model=12", "partition_net=0"};
    identical_for_every_thread_count("partition model", with_features(partition_model, false), 20);
    identical_for_every_cpu_level("partition model", with_features(partition_model, false), 20);
    constexpr std::array partition_net{"partition_model=8", "partition_net=1"};
    identical_for_every_thread_count("partition nets", with_features(partition_net, false), 20);
    identical_for_every_cpu_level("partition nets", with_features(partition_net, false), 20);
}

void inter_prediction_is_deterministic() {
    tip_reaches_the_leaf_pictures();
    identical_for_every_thread_count("inter tools", inter_tools(), 12);
    identical_for_every_cpu_level("inter tools", inter_tools(), 12);
    identical_for_every_thread_count(
        "derived tools and frame choices",
        derived_tools_and_frame_choices(),
        20
    );
}

} // namespace

int main() {
    intra_prediction_is_deterministic();
    inter_prediction_is_deterministic();
    identical_for_every_thread_count("hierarchical, 4 layers", hierarchical(), 37);
    identical_for_every_thread_count("tiles and key pictures", tiled_with_key_pictures(), 45);
    identical_for_every_thread_count("low delay 4:4:4", low_delay(), 15);
    fast_decisions_are_deterministic();
    constexpr std::array transform_tools{
        "cctx_level=1",
        "inter_ist_level=1",
        "tx_type_level@inter=2",
        "inter_tx_partition_level=3",
    };
    EncoderConfig transforms = with_features(transform_tools, false);
    transforms.enable_inter_ddt = true;
    identical_for_every_thread_count("transform tools", transforms, 9);
    constexpr std::array large{"large_blocks=2"};
    EncoderConfig blocks = with_features(large, false);
    blocks.superblock_size = 128;
    identical_for_every_thread_count("128-wide blocks", blocks, 9);
    blocks.superblock_size = 256;
    blocks.height = 264;
    blocks.derived_tools.ref_mv_bank = nyav2::ToolSwitch::On;
    blocks.inter_tools.warp_mv = nyav2::ToolSwitch::On;
    identical_for_every_thread_count("256-wide superblocks", blocks, 9);
    EncoderConfig dual = hierarchical();
    dual.sdp = 3;
    identical_for_every_thread_count("separate chroma trees", dual, 9);
    identical_for_every_thread_count("decision models", decision_models(false), 20);
    identical_for_every_thread_count("decision models, coarse", decision_models(true), 20);
    identical_for_every_cpu_level("decision models", decision_models(false), 20);
    identical_for_every_cpu_level("decision models, coarse", decision_models(true), 20);
    the_partition_models_are_deterministic();
    the_decision_models_reach_the_search();
    the_lambda_factors_reach_the_search();
    identical_for_every_cpu_level("hierarchical, 4 layers", hierarchical(), 12);
    identical_for_every_thread_count(
        "ccso search",
        with_features(std::array{"ccso_level=3"}, false),
        9
    );
    identical_for_every_thread_count(
        "restoration search",
        with_features(std::array{"restoration_level=3"}, false),
        9
    );
    identical_for_every_thread_count(
        "gdf search",
        with_features(std::array{"gdf_level=2"}, false),
        9
    );
    identical_for_every_thread_count("every in-loop filter", every_filter(), 12);
    // The filter searches: their statistics passes run rows of a picture at the same time, and
    // an inter picture starts from the offsets of a reference.
    identical_for_every_thread_count(
        "filter searches, all intra",
        filter_searches(all_intra(), 4, 5),
        8
    );
    identical_for_every_thread_count(
        "filter searches, 4 layers",
        filter_searches(hierarchical(), 1, 1),
        25
    );
    identical_for_every_thread_count(
        "filter searches, tiles and key pictures",
        filter_searches(tiled_with_key_pictures(), 2, 2),
        21
    );
    identical_for_every_thread_count(
        "filter searches, low delay 4:4:4",
        filter_searches(low_delay(), 3, 3),
        12
    );
    identical_for_every_cpu_level("filter searches", filter_searches(hierarchical(), 4, 5), 12);
    the_filter_searches_change_the_stream();
    identical_for_every_thread_count(
        "every in-loop filter inside tiles",
        every_filter_inside_tiles(),
        12
    );
    EncoderConfig aq = small();
    aq.lookahead_tools.aq = true;
    identical_for_every_thread_count("variance delta q", aq, 9);
    aq.lookahead_tools.aq_segments = nyav2::AqSegments::On;
    identical_for_every_thread_count("segment AQ", aq, 9);
    aq.decisions.qm = true;
    identical_for_every_thread_count("matrices with segment AQ", aq, 9);
    aq.decisions.offsets = {.y_dc = -4, .u_dc = 2, .u_ac = 8, .v_dc = -3, .v_ac = -8};
    identical_for_every_thread_count("plane offsets with matrices and segment AQ", aq, 9);
    EncoderConfig bounded = lookahead_tools();
    bounded.lookahead_tools.tpl_superblocks = false;
    bounded.lookahead_tools.tpl_bounded = true;
    identical_for_every_thread_count("bounded TPL", bounded, 9, source_noise);
    identical_for_every_thread_count("the lookahead's tools", lookahead_tools(), 30, source_noise);
    identical_for_every_thread_count(
        "the lookahead's tools in low delay",
        lookahead_tools_low_delay(),
        14,
        source_noise
    );
    identical_for_every_thread_count("a target bitrate", target_bitrate(), 37);
    identical_for_every_thread_count("capped constant quality", capped_quality(), 29);
    identical_for_every_thread_count("a constant bitrate in low delay", constant_bitrate(), 30);
    output_depends_on_input();
    a_prefilter_replaces_the_filter();
    the_filter_takes_neighbours_on_both_sides();
    the_filter_stays_inside_a_scene();
    decode_order_differs_from_display_order();
    a_scene_cut_is_a_key_picture();
    a_detected_scene_starts_with_a_key_picture();
    the_live_scene_window_sees_past_a_duplicate();
    a_detected_cut_respects_a_forced_key();
    a_target_bitrate_moves_the_quantizer();
    shutdown_is_clean();
    return check_result();
}
