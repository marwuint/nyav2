#include "Codec/prediction_structure.hpp"
#include "Codec/rate_control.hpp"
#include "Common/qindex.hpp"
#include "Common/sample.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <print>
#include <span>
#include <vector>

// The quantizer of each picture of a structure: what the per-layer table promises its users.
namespace {

using namespace nyav2;

constexpr std::array<StructureKind, 2> kinds{StructureKind::RandomAccess, StructureKind::LowDelay};
constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};

int qindex(RateControlConfig const& config, FrameType type, int layer, BitDepth depth) {
    return assign_qp(
               config,
               {
                   .type = type,
                   .temporal_layer = static_cast<uint8_t>(layer),
                   .bit_depth = depth,
                   .retained_q16 = std::nullopt,
               }
    )
        .qindex;
}

// Pictures that more pictures predict from get a quantizer at most as high: a key at most its
// base layer, each layer at most the one above. The top layer sits at the `--qp` base.
void lower_layers_get_lower_quantizers() {
    for (StructureKind const kind : kinds) {
        for (int levels = 1; levels <= max_hierarchical_levels; ++levels) {
            RateControlConfig const config{
                .qp = 150,
                .offsets = layer_offsets({.kind = kind, .levels = levels}),
            };
            int const base = qindex(config, FrameType::Inter, 0, BitDepth::Eight);
            CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) <= base);
            for (int layer = 1; layer < levels; ++layer) {
                CHECK(
                    qindex(config, FrameType::Inter, layer - 1, BitDepth::Eight)
                    <= qindex(config, FrameType::Inter, layer, BitDepth::Eight)
                );
            }
            CHECK(qindex(config, FrameType::Inter, levels - 1, BitDepth::Eight) == 150);
            if (levels > 1) {
                CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) < 150);
            }
        }
    }
}

// With every picture a key there is no layer to favour: each is coded at the `--qp` base.
void intra_only_streams_use_the_base() {
    RateControlConfig const config{
        .qp = 150,
        .offsets =
            layer_offsets({.kind = StructureKind::RandomAccess, .levels = 1, .key_interval = 1}),
    };
    CHECK(qindex(config, FrameType::Key, 0, BitDepth::Eight) == 150);
    CHECK(qindex(config, FrameType::Key, 0, BitDepth::Ten) == 150 + 48);
}

// Every `--qp` gives a valid quantizer index at every depth, a lossy one at the lowest.
void every_qp_gives_a_valid_index() {
    for (StructureKind const kind : kinds) {
        for (int levels = 1; levels <= max_hierarchical_levels; ++levels) {
            for (int qp = 0; qp <= max_qp; ++qp) {
                RateControlConfig const config{
                    .qp = qp,
                    .offsets = layer_offsets({.kind = kind, .levels = levels}),
                };
                for (BitDepth const depth : depths) {
                    for (int layer = 0; layer < levels; ++layer) {
                        int const q = qindex(config, FrameType::Inter, layer, depth);
                        CHECK(q > min_qindex);
                        CHECK(q <= max_qindex(depth));
                    }
                    int const key = qindex(config, FrameType::Key, 0, depth);
                    CHECK(key > min_qindex);
                    CHECK(key <= max_qindex(depth));
                }
            }
        }
    }
}

// Where the dependency model has data, it may code a picture finer than the table and never
// coarser: the step of the `--qp` base times the square root of the share no later picture
// inherits, or the layer's quantizer when that is finer.
void the_model_refines_the_table() {
    RateControlConfig const config{
        .qp = 150,
        .offsets = layer_offsets({.kind = StructureKind::RandomAccess, .levels = 4}),
    };
    for (BitDepth const depth : depths) {
        // `--qp` is on the 8-bit scale: 24 indices more for every bit beyond.
        int const base = 150 + ((bit_count(depth) - 8) * 24);
        for (int const layer : {0, 3}) {
            int const table = qindex(config, FrameType::Inter, layer, depth);
            auto const at = [&](int retained) {
                return assign_qp(
                           config,
                           {
                               .type = FrameType::Inter,
                               .temporal_layer = static_cast<uint8_t>(layer),
                               .bit_depth = depth,
                               .retained_q16 = retained,
                           }
                )
                    .qindex;
            };
            CHECK(at(65536) == table);
            // A quarter retained halves the step: one doubling, 24 indices, finer than either
            // layer's table.
            CHECK(at(16384) == base - 24);
            CHECK(at(1) >= min_qindex + 1);
            CHECK(at(1) < table);
        }
    }
}

void a_long_window_limits_the_picture_boost() {
    for (BitDepth const depth : depths) {
        RateControlConfig config{
            .qp = 150,
            .offsets = layer_offsets({.levels = 5}),
            .min_tpl_retained_q16 = 65536 / 16,
        };
        int const leaf = config.qp + ((bit_count(depth) - 8) * 24);
        auto const index = [&](int retained) {
            return assign_qp(
                       config,
                       {.type = FrameType::Inter, .bit_depth = depth, .retained_q16 = retained}
            )
                .qindex;
        };
        CHECK(index(1) == leaf - 48);
        CHECK(index(65536 / 16) == leaf - 48);
        CHECK(index(65536 / 4) == leaf - 24);
        CHECK(index(65536) == leaf - 16);
        config.offsets.layers[0] = -60;
        CHECK(index(1) == leaf - 60);
    }
}

// ---- The rate controller against a model coder ---------------------------------------------

constexpr int32_t model_blocks = 1980;

// A stream as the pipeline hands it to the controller: the pictures in decode order, and for
// each the index one past the last picture planned in the same release.
struct ModelStream {
    std::vector<RatePicture> pictures;
    std::vector<size_t> batch_end;
    std::vector<int64_t> display;
};

// `count` pictures planned by `structure`, with a key forced at each of `keys` and a scene that
// starts at each of `cuts`. Every picture costs `intra` per block alone and `inter` per block
// from the picture before, in 8-bit units.
ModelStream model_stream(
    StructureConfig const& structure,
    int64_t count,
    int64_t intra,
    int64_t inter,
    std::span<int64_t const> keys = {},
    std::span<int64_t const> cuts = {}
) {
    StructurePlanner planner(structure);
    std::vector<PicturePlan> plans;
    ModelStream stream;
    auto const take = [&] {
        for (size_t i = stream.pictures.size(); i < plans.size(); ++i) {
            PicturePlan const& plan = plans[i];
            // Costs move a little from picture to picture, as a real clip's do.
            int64_t const wobble = 16 + (plan.display_order * 7 % 5);
            stream.pictures.push_back({
                .decode_order = plan.decode_order,
                .display_order = plan.display_order,
                .type = plan.is_key() ? FrameType::Key : FrameType::Inter,
                .temporal_layer = plan.temporal_layer,
                .intra_cost = int64_t{4} * model_blocks * intra * wobble / 18,
                .inter_cost =
                    int64_t{4} * model_blocks * (plan.is_key() ? intra : inter) * wobble / 18,
                .scene_cut = std::ranges::contains(cuts, plan.display_order),
            });
            stream.display.push_back(plan.display_order);
        }
        stream.batch_end.resize(plans.size(), plans.size());
    };
    for (int64_t display = 0; display < count; ++display) {
        KeyRequest request = KeyRequest::None;
        if (std::ranges::contains(cuts, display)) {
            request = KeyRequest::SceneCut;
        } else if (std::ranges::contains(keys, display)) {
            request = KeyRequest::Forced;
        }
        planner.push(display, request, plans);
        take();
    }
    planner.finish(plans);
    take();
    return stream;
}

// A coder whose pictures cost `overhead + cost * 2^(level - slope * qindex)` bits, with the
// level lower by `layer_step` for each temporal layer: the measured shape, with the
// constants of one clip.
struct ModelCoder {
    double key_level = 2.0;
    double inter_level = 3.8;
    double layer_step = 0.0;
    // Halvings of the bits per doubling of the quantizer step (24 indices).
    double slope = 1.3;
    // Noise that inter pictures code only where the step is fine enough, as measured
    // on a noisy clip: the quantizer index at the middle of the rise, its width in indices and
    // its height in doublings of the bits. Keys keep the one slope.
    int rise_middle = 0;
    int rise_width = 1;
    double rise_height = 0.0;

    [[nodiscard]] int64_t bits(RatePicture const& picture, int qindex8) const {
        bool const key = picture.type == FrameType::Key;
        double const level = key ? key_level : inter_level - (layer_step * picture.temporal_layer);
        double exponent = level - (slope * qindex8 / 24);
        if (!key) {
            double const into = (rise_middle + (rise_width / 2.0) - qindex8) / rise_width;
            exponent += rise_height * std::clamp(into, 0.0, 1.0);
        }
        double const cost = static_cast<double>(key ? picture.intra_cost : picture.inter_cost) / 4;
        return 600 + static_cast<int64_t>(cost * std::exp2(exponent));
    }
};

// A stream of two scenes: the pictures from decode order `second_from` on are coded by
// `second`.
struct TwoSceneCoder {
    ModelCoder first;
    ModelCoder second;
    int64_t second_from = 0;

    [[nodiscard]] int64_t bits(RatePicture const& picture, int qindex8) const {
        return (picture.decode_order < second_from ? first : second).bits(picture, qindex8);
    }
};

struct Outcome {
    int64_t bits = 0;
    std::vector<int> bases;
    std::vector<int64_t> sizes;
    RateStatus status;
};

RateControlConfig model_config(
    RateControlMode mode,
    StructureConfig const& structure,
    int64_t bitrate,
    int64_t picture_count
) {
    return {
        .mode = mode,
        .qp = 120,
        .offsets = layer_offsets(structure),
        .bitrate = bitrate,
        .frame_rate_num = 50,
        .frame_rate_den = 1,
        .picture_count = picture_count,
        .structure = structure,
        .lookahead = mode == RateControlMode::Cbr ? 0 : mini_gop_size(structure),
        .first_pass_blocks = model_blocks,
    };
}

// Codes `stream` as the pipeline does: the controller decides at the pictures
// `rate_decision_at` names, sees the pictures planned with that one and those the lookahead
// holds, and has every earlier size by then. `eager` reports each size as soon as
// the picture is coded, which the pipeline may or may not do between decisions.
template<typename Coder>
Outcome code(
    RateControlConfig const& config,
    ModelStream const& stream,
    Coder const& coder,
    bool eager = false
) {
    RateController controller(config, BitDepth::Ten);
    Outcome outcome;
    std::vector<int64_t> unreported;
    auto const report = [&] {
        for (int64_t const bits : unreported) {
            controller.finish(bits);
        }
        unreported.clear();
    };
    for (size_t i = 0; i < stream.pictures.size(); ++i) {
        RatePicture const& picture = stream.pictures[i];
        std::span<RatePicture const> horizon;
        if (rate_decision_at(config, picture.temporal_layer)) {
            report();
            size_t const end = std::min(
                std::max(stream.batch_end[i], i + 1 + static_cast<size_t>(config.lookahead)),
                stream.pictures.size()
            );
            horizon = std::span(stream.pictures).subspan(i, end - i);
        }
        std::optional<int> const base = controller.start(picture, horizon, std::nullopt);
        int const index = assign_qp(
                              config,
                              {
                                  .base_qp = base,
                                  .type = picture.type,
                                  .temporal_layer = picture.temporal_layer,
                                  .bit_depth = BitDepth::Ten,
                                  .retained_q16 = std::nullopt,
                              }
        )
                              .qindex;
        int64_t const bits = coder.bits(picture, index - 48);
        outcome.bases.push_back(base.value_or(config.qp));
        outcome.sizes.push_back(bits);
        outcome.bits += bits;
        unreported.push_back(bits);
        if (eager) {
            report();
        }
    }
    report();
    outcome.status = controller.status();
    return outcome;
}

[[nodiscard]] double percent_off(Outcome const& outcome, RateControlConfig const& config) {
    auto const pictures = static_cast<double>(outcome.sizes.size());
    double const target = static_cast<double>(config.bitrate) * pictures * config.frame_rate_den
                          / config.frame_rate_num;
    return ((static_cast<double>(outcome.bits) / target) - 1) * 100;
}

// Whether `outcome` is within `limit` percent of the bitrate; says how far it is when not.
[[nodiscard]] bool near_target(
    Outcome const& outcome,
    RateControlConfig const& config,
    double limit,
    size_t coder
) {
    double const off = percent_off(outcome, config);
    if (std::abs(off) < limit) {
        return true;
    }
    std::println(
        stderr,
        "coder {}, {} levels, {} bit/s, key interval {}: {:+.1f}% from the target",
        coder,
        config.structure.levels,
        config.bitrate,
        config.structure.key_interval,
        off
    );
    return false;
}

// Coders as far apart as the measured clips: half and twice the bits the model
// starts from, bits that halve once and twice per doubling of the step, and one whose inter
// pictures cost eight times as much once the step is fine enough to code their noise.
constexpr std::array<ModelCoder, 5> model_coders{
    ModelCoder{},
    ModelCoder{.key_level = 1.0, .inter_level = 3.1, .layer_step = 0.2, .slope = 1.0},
    ModelCoder{.key_level = 3.0, .inter_level = 5.0, .layer_step = 0.1, .slope = 2.0},
    ModelCoder{.key_level = 2.5, .inter_level = 3.5, .layer_step = -0.1, .slope = 1.6},
    ModelCoder{
        .inter_level = 3.1,
        .slope = 1.2,
        .rise_middle = 100,
        .rise_width = 40,
        .rise_height = 3.0,
    },
};

// Constant quality asks nothing of the controller, which only counts.
void constant_quality_leaves_the_base_alone() {
    StructureConfig const structure{.levels = 4};
    RateControlConfig const config = model_config(RateControlMode::Crf, structure, 0, 0);
    Outcome const outcome = code(config, model_stream(structure, 33, 300, 60), ModelCoder{});
    CHECK(std::ranges::all_of(outcome.bases, [&](int base) {
        return base == config.qp;
    }));
    CHECK(outcome.status.pictures == 33);
    CHECK(outcome.status.bits == outcome.bits);
}

// `Vbr` spends what it was asked to: within 5% over 96 pictures, for mini-GOPs of 8 and 16, at
// targets a factor of 20 apart, on every model coder.
void vbr_meets_its_target() {
    for (int const levels : {4, 5}) {
        StructureConfig const structure{.levels = levels};
        ModelStream const stream = model_stream(structure, 96, 300, 60);
        for (int64_t const bitrate : {1'000'000, 3'000'000, 8'000'000, 20'000'000}) {
            RateControlConfig const config =
                model_config(RateControlMode::Vbr, structure, bitrate, 96);
            for (size_t coder = 0; coder < model_coders.size(); ++coder) {
                Outcome const outcome = code(config, stream, model_coders[coder]);
                CHECK(near_target(outcome, config, 5, coder));
            }
        }
    }
}

// Without the stream's length the target holds over a moving window: a long stream still
// lands on it, and so does one with a key every second.
void vbr_holds_its_target_without_a_length() {
    for (int const key_interval : {0, 50}) {
        StructureConfig const structure{.levels = 4, .key_interval = key_interval};
        ModelStream const stream = model_stream(structure, 400, 300, 60);
        RateControlConfig const config =
            model_config(RateControlMode::Vbr, structure, 4'000'000, 0);
        for (size_t coder = 0; coder < model_coders.size(); ++coder) {
            Outcome const outcome = code(config, stream, model_coders[coder]);
            CHECK(near_target(outcome, config, 5, coder));
        }
    }
}

// A scene cut starts the model again: what one scene taught it says nothing of the next. A
// scene whose bits rise steeply below a quantizer is followed by a plain one that costs a
// quarter, and a scene that costs twice what the model starts from by the steep one. Both
// streams still meet their target.
void a_scene_cut_starts_the_model_again() {
    struct Scenes {
        size_t first;
        size_t second;
        int64_t second_divisor;
    };

    StructureConfig const structure{.levels = 4};
    constexpr int64_t scene = 48;
    constexpr std::array<int64_t, 1> cuts{scene};
    for (Scenes const& scenes : {
             Scenes{.first = 4, .second = 0, .second_divisor = 4},
             Scenes{.first = 2, .second = 4, .second_divisor = 1},
         }) {
        ModelStream stream = model_stream(structure, 2 * scene, 300, 60, {}, cuts);
        TwoSceneCoder coder{
            .first = model_coders[scenes.first],
            .second = model_coders[scenes.second],
        };
        for (size_t i = 0; i < stream.pictures.size(); ++i) {
            if (stream.display[i] >= scene) {
                stream.pictures[i].intra_cost /= scenes.second_divisor;
                stream.pictures[i].inter_cost /= scenes.second_divisor;
            }
            if (stream.pictures[i].scene_cut) {
                coder.second_from = stream.pictures[i].decode_order;
            }
        }
        CHECK(coder.second_from == scene);
        for (int64_t const bitrate : {1'000'000, 3'000'000, 8'000'000, 20'000'000}) {
            RateControlConfig const config =
                model_config(RateControlMode::Vbr, structure, bitrate, 2 * scene);
            CHECK(near_target(code(config, stream, coder), config, 5, scenes.second));
        }
    }
}

// Inside the minimum key interval the first displayed picture of a scene
// can be a leaf. Restart at its mini-GOP's first decode, exactly once.
void a_reordered_cut_restarts_at_the_anchor() {
    for (int levels = 2; levels <= max_hierarchical_levels; ++levels) {
        StructureConfig const structure{.levels = levels, .min_key_interval = 100};
        auto const size = static_cast<size_t>(mini_gop_size(structure));
        size_t const anchor = size + 1;
        std::array<int64_t, 1> const cuts{static_cast<int64_t>(anchor)};
        int64_t const count = (2 * cuts.front()) - 1;
        ModelStream stream = model_stream(structure, count, 300, 60, {}, cuts);
        auto const cut = std::ranges::find(stream.pictures, true, &RatePicture::scene_cut);
        CHECK(cut != stream.pictures.end());
        if (cut == stream.pictures.end()) {
            continue;
        }
        CHECK(stream.pictures[anchor].temporal_layer == 0);
        CHECK(cut->temporal_layer == levels - 1);
        auto const config = model_config(RateControlMode::Vbr, structure, 3'000'000, count);
        ModelCoder const coder{.inter_level = 2.5};
        auto const actual = code(config, stream, coder);
        cut->scene_cut = false;
        auto const continuous = code(config, stream, coder);
        stream.pictures[anchor].scene_cut = true;
        auto const expected = code(config, stream, coder);
        CHECK(expected.bases[anchor] != continuous.bases[anchor]);
        CHECK(actual.bases == expected.bases);
    }
}

// Even when the lookahead sees only the cheap scene, the expensive one changes the first
// decision. A target equal to the first pass should reproduce its split between scenes.
void two_pass_divides_by_complexity() {
    StructureConfig const structure{.levels = 4};
    constexpr std::array<int64_t, 1> cuts{16};
    ModelStream stream = model_stream(structure, 33, 300, 60, {}, cuts);
    for (RatePicture& picture : std::span(stream.pictures).subspan(16)) {
        picture.intra_cost *= 6;
        picture.inter_cost *= 6;
    }
    RateControlConfig config = model_config(RateControlMode::Crf, structure, 0, 33);
    Outcome const first = code(config, stream, ModelCoder{});
    std::vector<PassRecord> records;
    for (size_t i = 0; i < stream.pictures.size(); ++i) {
        RatePicture const& picture = stream.pictures[i];
        records.push_back({
            .display_order = stream.display[i],
            .decode_order = picture.decode_order,
            .frame_type = picture.type == FrameType::Key ? 0 : 1,
            .temporal_layer = picture.temporal_layer,
            .scene_cut = picture.scene_cut,
            .qindex = qindex(config, picture.type, picture.temporal_layer, BitDepth::Ten),
            .bits = (first.sizes[i] / 8) * 8,
            .stats = {.blocks = model_blocks},
        });
    }
    config.mode = RateControlMode::Vbr;
    config.bitrate = (first.bits * 50) / 33;
    std::ranges::sort(records, {}, &PassRecord::display_order);
    config.first_pass = records;
    CHECK(valid_first_pass(config, BitDepth::Ten));
    Outcome const second = code(config, stream, ModelCoder{});
    CHECK(near_target(second, config, 5, 0));
    CHECK(std::abs(second.bases.front() - config.qp) <= 1);
    CHECK(second.bases == code(config, stream, ModelCoder{}, true).bases);
    for (PassRecord& record : std::span(records).subspan(16)) {
        record.bits *= 4;
    }
    CHECK(code(config, stream, ModelCoder{}).bases.front() > second.bases.front());
    records.back().display_order = 0;
    CHECK(!valid_first_pass(config, BitDepth::Ten));
    records.back().display_order = 32;
    records.back().stats.intra_cost = INT64_MAX;
    CHECK(!valid_first_pass(config, BitDepth::Ten));
    records.back().stats.intra_cost = 0;
    records.back().stats.intra_blocks = model_blocks + 1;
    CHECK(!valid_first_pass(config, BitDepth::Ten));
    records.back().stats.intra_blocks = 0;
    records.back().bits = -8;
    CHECK(!valid_first_pass(config, BitDepth::Ten));
}

// The choice of a base depends on the sizes of the pictures before the decision, not on when
// between two decisions the pipeline reported them.
void decisions_do_not_depend_on_when_sizes_arrive() {
    StructureConfig const structure{.levels = 5};
    ModelStream const stream = model_stream(structure, 96, 300, 60);
    RateControlConfig const config = model_config(RateControlMode::Vbr, structure, 3'000'000, 96);
    for (ModelCoder const& coder : model_coders) {
        CHECK(code(config, stream, coder, false).bases == code(config, stream, coder, true).bases);
    }
}

// Capped constant quality never codes finer than `--qp`. A maximum far above what the stream
// spends changes nothing, and one it would exceed is kept within 5%.
void a_cap_only_coarsens() {
    StructureConfig const structure{.levels = 4};
    ModelStream const stream = model_stream(structure, 96, 300, 60);
    for (ModelCoder const& coder : model_coders) {
        RateControlConfig const crf = model_config(RateControlMode::Crf, structure, 0, 96);
        Outcome const free = code(crf, stream, coder);
        double const free_rate = static_cast<double>(free.bits) * 50 / 96;

        RateControlConfig const loose = model_config(
            RateControlMode::CappedCrf,
            structure,
            static_cast<int64_t>(free_rate * 8),
            96
        );
        CHECK(code(loose, stream, coder).sizes == free.sizes);

        RateControlConfig const tight = model_config(
            RateControlMode::CappedCrf,
            structure,
            static_cast<int64_t>(free_rate / 3),
            96
        );
        Outcome const capped = code(tight, stream, coder);
        CHECK(std::ranges::all_of(capped.bases, [&](int base) {
            return base >= tight.qp;
        }));
        CHECK(percent_off(capped, tight) < 5);
    }
}

// A peak is a decode-order limit. The first key must fit the initial level and
// successive pictures must fit even when several share a quantizer decision.
void vbv_limits_bursts() {
    StructureConfig const structure{.levels = 4};
    ModelStream const stream = model_stream(structure, 33, 300, 60);
    for (RateControlMode const mode : {RateControlMode::CappedCrf, RateControlMode::Vbr}) {
        RateControlConfig config = model_config(mode, structure, 3'000'000, 33);
        if (mode == RateControlMode::Vbr) {
            config.buffer.max_rate = 4'000'000;
        }
        Outcome const loose = code(config, stream, ModelCoder{});
        config.buffer.size_ms = 200;
        config.buffer.initial_ms = 80;
        config.buffer.optimal_ms = 80;
        Outcome const tight = code(config, stream, ModelCoder{});
        CHECK(tight.bases.front() > loose.bases.front());
        CHECK(tight.status.underflows == 0);
        CHECK(tight.bases == code(config, stream, ModelCoder{}, true).bases);
        int64_t const rate = mode == RateControlMode::Vbr ? config.buffer.max_rate : config.bitrate;
        int64_t level = (rate * config.buffer.initial_ms) / 1000;
        for (int64_t const size : tight.sizes) {
            CHECK(size <= level);
            level = std::min((rate * config.buffer.size_ms) / 1000, level - size + (rate / 50));
        }
        CHECK(level == tight.status.buffer_level);
    }
}

// `Cbr` keeps the decoder's buffer from running empty: through the first key, a key in the
// middle of the stream and a scene three times as costly, and it still spends the bitrate
// within 10% once the stream is long.
void cbr_never_empties_the_buffer() {
    for (int const levels : {1, 3}) {
        StructureConfig const structure{.kind = StructureKind::LowDelay, .levels = levels};
        std::array<int64_t, 1> const keys{150};
        ModelStream stream = model_stream(structure, 300, 300, 60, keys);
        for (size_t i = 0; i < stream.pictures.size(); ++i) {
            if (stream.display[i] >= 150) {
                stream.pictures[i].intra_cost *= 3;
                stream.pictures[i].inter_cost *= 3;
            }
        }
        for (int64_t const bitrate : {1'000'000, 6'000'000, 20'000'000}) {
            RateControlConfig const config =
                model_config(RateControlMode::Cbr, structure, bitrate, 0);
            for (size_t coder = 0; coder < model_coders.size(); ++coder) {
                Outcome const outcome = code(config, stream, model_coders[coder]);
                CHECK(outcome.status.underflows == 0);
                CHECK(near_target(outcome, config, 10, coder));
            }
        }
    }
}

// A smaller buffer is honoured too: a tenth of a second, starting half full. The first picture
// of a class takes a quarter of the buffer on the model's word alone, so this holds for coders
// within a factor of four of the model there, which leaves out the one with the noise.
void cbr_fits_a_small_buffer() {
    StructureConfig const structure{.kind = StructureKind::LowDelay, .levels = 1};
    ModelStream const stream = model_stream(structure, 200, 300, 60);
    RateControlConfig config = model_config(RateControlMode::Cbr, structure, 6'000'000, 0);
    config.buffer = {.size_ms = 100, .initial_ms = 50, .optimal_ms = 50};
    for (ModelCoder const& coder : std::span(model_coders).first(4)) {
        CHECK(code(config, stream, coder).status.underflows == 0);
    }
}

// A large key followed by cheap pictures. The channel runs at a fractional
// number of bytes per tick for long enough to expose drift or a lost carry.
void cbr_pads_only_the_cumulative_deficit() {
    StructureConfig const structure{.kind = StructureKind::LowDelay};
    RateControlConfig config = model_config(RateControlMode::Cbr, structure, 810'000, 0);
    config.buffer.padding = true;
    config.frame_rate_num = 30000;
    config.frame_rate_den = 1001;
    RateController controller(config, BitDepth::Ten);
    int64_t sent = 0;
    for (RatePicture const& picture : model_stream(structure, 1001, 0, 0).pictures) {
        CHECK(controller.start(picture, std::span(&picture, 1), std::nullopt).has_value());
        std::vector<uint8_t> unit(picture.decode_order == 0 ? 18000 : 100);
        controller.finish(8 * std::ssize(unit));
        pad_cbr(config, picture.decode_order, sent, unit);
        sent += 8 * std::ssize(unit);
        CHECK(sent == controller.status().bits);
        if (picture.decode_order > 5) {
            int64_t const expected = (config.bitrate * (picture.decode_order + 1) * 1001) / 30000;
            CHECK(sent <= expected);
            CHECK(expected - sent < 16);
        } else if (picture.decode_order < 5) {
            CHECK(controller.status().padding_bits == 0);
        }
    }
    CHECK(controller.status().underflows == 0);
    CHECK(controller.status().overflows == 0);
    CHECK(controller.status().padding_bits > 0);
}

// A leb128 size field can grow by one byte exactly where the remaining payload
// shrinks below its boundary. Two padding OBUs fill those lengths exactly.
void cbr_padding_handles_leb_boundaries() {
    StructureConfig const structure{.kind = StructureKind::LowDelay};
    for (int const bytes : {1, 2, 3, 127, 128, 129, 130, 16385, 16386, 16387, 2097155}) {
        RateControlConfig config =
            model_config(RateControlMode::Cbr, structure, int64_t{bytes} * 400, 0);
        config.buffer.padding = true;
        std::vector<uint8_t> unit;
        pad_cbr(config, 0, 0, unit);
        CHECK(std::ssize(unit) == (bytes == 1 ? 0 : bytes));
        if (bytes > 2) {
            CHECK(unit.back() == 0x80);
        }
    }
}

// The arithmetic holds at the largest bitrate and a fractional frame rate.
void large_targets_do_not_overflow() {
    StructureConfig const structure{.levels = 4};
    ModelStream const stream = model_stream(structure, 64, 3000, 2000);
    RateControlConfig config = model_config(RateControlMode::Vbr, structure, 4'000'000'000, 64);
    config.frame_rate_num = 240000;
    config.frame_rate_den = 1001;
    Outcome const outcome = code(config, stream, ModelCoder{.inter_level = 8.0});
    CHECK(outcome.status.bits == outcome.bits);
    CHECK(std::ranges::all_of(outcome.bases, [](int base) {
        return base >= 0 && base <= max_base_qp;
    }));
}

} // namespace

int main() {
    lower_layers_get_lower_quantizers();
    intra_only_streams_use_the_base();
    every_qp_gives_a_valid_index();
    the_model_refines_the_table();
    a_long_window_limits_the_picture_boost();
    constant_quality_leaves_the_base_alone();
    vbr_meets_its_target();
    vbr_holds_its_target_without_a_length();
    a_scene_cut_starts_the_model_again();
    a_reordered_cut_restarts_at_the_anchor();
    two_pass_divides_by_complexity();
    decisions_do_not_depend_on_when_sizes_arrive();
    a_cap_only_coarsens();
    vbv_limits_bursts();
    cbr_never_empties_the_buffer();
    cbr_fits_a_small_buffer();
    cbr_pads_only_the_cumulative_deficit();
    cbr_padding_handles_leb_boundaries();
    large_targets_do_not_overflow();
    return check_result();
}
