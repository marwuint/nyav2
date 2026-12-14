#include "Codec/candidate_policy.hpp"
#include "Codec/decision_log.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/mode_decision.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/tile_writer.hpp"
#include "Intra/sample_sums.hpp"
#include "Pipeline/encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <print>
#include <span>
#include <utility>
#include <vector>

namespace {
std::atomic<size_t> allocations{0};
} // namespace

// Count allocations during mode decision, including standard library scratch buffers.
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    std::abort();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t /*size*/) noexcept {
    std::free(p);
}

// Properties of the mode decision search, observed through the encoder and its decision sink:
// a candidate costs the same whatever was tried before it, the search keeps the cheapest, a
// wider candidate set never costs more, the rates the search counts agree with what the tile
// writer writes, recorded decision maps replay the same stream, garbage answers still code a
// stream, superblocks are sampled for a full search as configured, and the search takes every
// kind of choice.

namespace {

using nyav2::BlockRect;
using nyav2::BlockSize;
using nyav2::CandidatePolicy;
using nyav2::ChromaModeCandidates;
using nyav2::ChromaModeFeatures;
using nyav2::CoefficientTool;
using nyav2::DecisionAnswer;
using nyav2::DecisionCell;
using nyav2::DecisionConfig;
using nyav2::DecisionEntry;
using nyav2::DecisionKind;
using nyav2::DecisionMap;
using nyav2::DecisionRecord;
using nyav2::DecisionSink;
using nyav2::EarlyExit;
using nyav2::Encoder;
using nyav2::EncoderConfig;
using nyav2::FullPolicy;
using nyav2::infeasible_cost;
using nyav2::LumaMode;
using nyav2::LumaModeCandidates;
using nyav2::LumaModeFeatures;
using nyav2::Packet;
using nyav2::PartitionCandidates;
using nyav2::PartitionFeatures;
using nyav2::PartitionType;
using nyav2::PictureDecisions;
using nyav2::PictureMap;
using nyav2::PicturePtr;
using nyav2::PlaneView;
using nyav2::PolicyKind;
using nyav2::PredictionMode;
using nyav2::QuantizerChoice;
using nyav2::RateModelKind;
using nyav2::RdCost;
using nyav2::Reproducibility;
using nyav2::Sample;
using nyav2::StoredDecisionMaps;
using nyav2::SuperblockCell;
using nyav2::SuperblockFeatures;
using nyav2::SuperblockPrior;
using nyav2::SuperblockRates;
using nyav2::TxPartitionCandidates;
using nyav2::TxPartitionFeatures;
using nyav2::TxTypeCandidates;
using nyav2::TxTypeFeatures;
using nyav2::UvPredictionMode;

[[nodiscard]] uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Edges, ramps and blocky texture, different for each seed.
void fill(nyav2::Picture& picture, uint64_t seed) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.plane(plane);
        for (int y = 0; y < view.height; ++y) {
            std::span<Sample> const row = view.row(y);
            for (int x = 0; x < view.width; ++x) {
                uint64_t const noise =
                    mix(seed ^ (static_cast<uint64_t>(plane) << 40U)
                        ^ (static_cast<uint64_t>(y / 4) << 20U) ^ static_cast<uint64_t>(x / 4));
                int const ramp = ((x * 5) + (y * 3) + static_cast<int>(seed % 97)) % 256;
                int const edge = ((x / 16) + (y / 16)) % 2 == 0 ? 0 : 300;
                int const value = 200 + ramp + edge + static_cast<int>(noise % 64);
                row[static_cast<size_t>(x)] = static_cast<Sample>(std::clamp(value, 0, 1023));
            }
        }
    }
}

// Rings about a point near the top left: a triangle wave of the squared distance, which no
// directional mode follows for long, so every block leaves a curved residual.
void fill_rings(nyav2::Picture& picture, uint64_t /*seed*/) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.plane(plane);
        int const scale = plane == 0 ? 1 : 2;
        for (int y = 0; y < view.height; ++y) {
            std::span<Sample> const row = view.row(y);
            for (int x = 0; x < view.width; ++x) {
                int const dx = (x * scale) - 40;
                int const dy = (y * scale) - 20;
                int const phase = (((dx * dx) + (dy * dy)) / 24) % 64;
                row[static_cast<size_t>(x)] =
                    static_cast<Sample>(256 + (std::abs(phase - 32) * 16));
            }
        }
    }
}

// fill()'s luma; each chroma sample a function of the sum of the 2x2 luma it sits on: a line,
// falling for U and rising for V, as CfL predicts it, or with `curve` a parabola, as MHCCP
// predicts it.
void fill_chroma_of_luma(nyav2::Picture& picture, uint64_t seed, bool curve) {
    fill(picture, seed);
    PlaneView const luma = picture.plane(0);
    for (int plane = 1; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.plane(plane);
        for (int y = 0; y < view.height; ++y) {
            for (int x = 0; x < view.width; ++x) {
                int sum = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int const column = (2 * x) + dx;
                        sum += luma.row((2 * y) + dy)[static_cast<size_t>(column)];
                    }
                }
                int value = plane == 1 ? 900 - (sum / 8) : 100 + (sum / 8);
                if (curve) {
                    value = plane == 1 ? 150 + (sum * sum / 20000)
                                       : 850 - (sum / 16) - (sum * sum / 40000);
                }
                view.row(y)[static_cast<size_t>(x)] =
                    static_cast<Sample>(std::clamp(value, 0, 1023));
            }
        }
    }
}

void fill_chroma_from_luma(nyav2::Picture& picture, uint64_t seed) {
    fill_chroma_of_luma(picture, seed, false);
}

void fill_chroma_curve_of_luma(nyav2::Picture& picture, uint64_t seed) {
    fill_chroma_of_luma(picture, seed, true);
}

// Vertical stripes, with the last row of every eight noise: a block on the 8x8 grid sees
// noise in its nearest reference line above and the stripes one line further out.
void fill_stripes_behind_noise(nyav2::Picture& picture, uint64_t seed) {
    for (int plane = 0; plane < picture.plane_count(); ++plane) {
        PlaneView const view = picture.plane(plane);
        for (int y = 0; y < view.height; ++y) {
            std::span<Sample> const row = view.row(y);
            for (int x = 0; x < view.width; ++x) {
                int value = 300 + (40 * (x % 16));
                if (plane == 0 && y % 8 == 7) {
                    uint64_t const noise =
                        mix(seed ^ (static_cast<uint64_t>(y) << 20U) ^ static_cast<uint64_t>(x));
                    value += static_cast<int>(noise % 241) - 120;
                }
                row[static_cast<size_t>(x)] = static_cast<Sample>(value);
            }
        }
    }
}

class Collector final : public DecisionSink {
  public:
    void picture(PictureDecisions&& decisions) override {
        pictures.push_back(std::move(decisions));
    }

    std::vector<PictureDecisions> pictures;
};

struct Run {
    std::vector<Packet> packets;
    std::vector<PictureDecisions> decisions;
};

// Encodes `count` pictures, each painted by `paint`. The decisions come back when the
// configuration asks for any.
// Paints a source picture from a seed.
using Paint = void (*)(nyav2::Picture&, uint64_t);

Run encode(EncoderConfig config, int count, uint64_t seed = 1, Paint paint = fill) {
    Collector collector;
    config.decisions.sink = &collector;
    auto created = Encoder::create(config);
    CHECK(created.has_value());
    if (!created) {
        return {};
    }
    std::unique_ptr<Encoder> const encoder = std::move(*created);
    for (int i = 0; i < count; ++i) {
        PicturePtr picture = encoder->acquire_picture();
        paint(picture->source, seed + static_cast<uint64_t>(i));
        encoder->submit(std::move(picture));
    }
    encoder->finish();
    Run run;
    while (auto packet = encoder->next_packet()) {
        run.packets.push_back(std::move(*packet));
    }
    run.decisions = std::move(collector.pictures);
    return run;
}

[[nodiscard]] bool same_stream(Run const& a, Run const& b) {
    return std::ranges::equal(a.packets, b.packets, [](Packet const& x, Packet const& y) {
        return x.data == y.data && x.digest == y.digest;
    });
}

EncoderConfig all_intra(int width, int height) {
    EncoderConfig config;
    config.width = width;
    config.height = height;
    config.intra_period = 1;
    config.thread_count = 1;
    config.superblock_size = 64;
    config.qp = 120;
    config.filters.deblocking = false;
    config.filters.cdef = false;
    config.filters.restoration = false;
    return config;
}

// ---- A policy narrowed around one superblock.

// The probe: the second superblock of a 128x64 picture, whose left neighbour is coded.
constexpr BlockRect probe{.mi_row = 0, .mi_col = 16, .size = BlockSize::Block64x64};

[[nodiscard]] bool in_probe(BlockRect const& rect) {
    return rect.mi_col >= probe.mi_col;
}

// The full policy's transform partitions and types everywhere. In the probe superblock: the
// `root` partitions at its root, `luma` and `chroma` modes at its blocks, every one exact.
// Elsewhere PARTITION_NONE where it is legal and DC_PRED.
class ProbePolicy final : public CandidatePolicy {
  public:
    ProbePolicy(
        std::vector<PartitionType> root,
        std::vector<LumaMode> luma,
        std::vector<UvPredictionMode> chroma
    )
        : root_(std::move(root))
        , luma_(std::move(luma))
        , chroma_(std::move(chroma)) {}

    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override {
        return full_.superblock(features);
    }

    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override {
        PartitionCandidates out;
        BlockRect const& rect = features.block.rect;
        if (rect.mi_row == probe.mi_row && rect.mi_col == probe.mi_col && rect.size == probe.size) {
            std::ranges::copy(root_, std::back_inserter(out.items));
            return out;
        }
        if (features.legal.contains(PartitionType::None)) {
            out.items.push_back(PartitionType::None);
            return out;
        }
        return full_.partitions(features);
    }

    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& /*features*/,
        nyav2::PartitionNoneResult const& /*none*/
    ) const override {
        return false;
    }

    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override {
        // At the bottom right the block view has the same gradient boundary
        // as the whole picture. Check the four-corner sums against a direct scan.
        auto const& block = features.block;
        auto const source = block.source[0];
        if ((block.rect.mi_col * 4) + source.width == block.picture->mi_cols * 4
            && (block.rect.mi_row * 4) + source.height == block.picture->mi_rows * 4) {
            auto const sums = nyav2::sample_sums(source, 0, 0, source.width, source.height);
            auto const expected = nyav2::source_statistics(sums, source.width * source.height);
            CHECK(block.luma.mean == expected.mean);
            CHECK(block.luma.variance == expected.variance);
            CHECK(block.luma.gradient_x == expected.gradient_x);
            CHECK(block.luma.gradient_y == expected.gradient_y);
            CHECK(block.luma.gradient_histogram == expected.gradient_histogram);
        }
        LumaModeCandidates out;
        if (in_probe(features.block.rect)) {
            std::ranges::copy(luma_, std::back_inserter(out.items));
        } else {
            out.items.push_back({});
        }
        return out;
    }

    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override {
        ChromaModeCandidates out;
        if (in_probe(features.block.rect)) {
            std::ranges::copy(chroma_, std::back_inserter(out.items));
        } else {
            out.items.push_back(UvPredictionMode::Dc);
        }
        return out;
    }

    [[nodiscard]] nyav2::CflCandidates cfl_choices(
        nyav2::CflFeatures const& features
    ) const override {
        return full_.cfl_choices(features);
    }

    [[nodiscard]] nyav2::MrlCandidates mrl_lines(
        nyav2::MrlFeatures const& features
    ) const override {
        return full_.mrl_lines(features);
    }

    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override {
        return full_.tx_partitions(features);
    }

    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override {
        return full_.tx_types(features);
    }

    [[nodiscard]] nyav2::IstCandidates ist_choices(TxTypeFeatures const& features) const override {
        return full_.ist_choices(features);
    }

    [[nodiscard]] nyav2::InterReferenceCandidates inter_references(
        nyav2::InterFeatures const& features
    ) const override {
        return full_.inter_references(features);
    }

    [[nodiscard]] nyav2::MotionCentres motion_centres(
        nyav2::MotionFeatures const& features
    ) const override {
        return full_.motion_centres(features);
    }

    [[nodiscard]] nyav2::CompoundCandidates compound_references(
        nyav2::CompoundFeatures const& features
    ) const override {
        return full_.compound_references(features);
    }

  private:
    FullPolicy full_;
    std::vector<PartitionType> root_;
    std::vector<LumaMode> luma_;
    std::vector<UvPredictionMode> chroma_;
};

[[nodiscard]] Run probe_run(ProbePolicy const& policy) {
    EncoderConfig config = all_intra(128, 64);
    config.decisions.custom_policy = &policy;
    config.decisions.log = true;
    return encode(config, 1);
}

// The record of the decision `kind` at the probe's root block.
[[nodiscard]] DecisionRecord const* probe_record(Run const& run, DecisionKind kind) {
    if (run.decisions.size() != 1) {
        return nullptr;
    }
    for (DecisionRecord const& record : run.decisions.front().log) {
        if (record.key.kind == kind && record.key.size == probe.size
            && record.key.mi_row == probe.mi_row && record.key.mi_col == probe.mi_col) {
            return &record;
        }
    }
    return nullptr;
}

// The cost of the one candidate of `record`.
[[nodiscard]] RdCost only_cost(DecisionRecord const* record) {
    CHECK(record != nullptr);
    if (record == nullptr) {
        return -1;
    }
    CHECK(record->candidates.size() == 1);
    return record->candidates.empty() ? -1 : record->candidates.front().cost;
}

std::vector<LumaMode> every_luma_mode() {
    std::vector<LumaMode> out;
    out.reserve(nyav2::luma_joint_mode_count);
    for (int joint = 0; joint < nyav2::luma_joint_mode_count; ++joint) {
        out.push_back(nyav2::luma_mode_of_joint(joint));
    }
    return out;
}

std::vector<UvPredictionMode> every_chroma_mode() {
    std::vector<UvPredictionMode> out;
    out.reserve(nyav2::intra_mode_count);
    for (size_t uv = 0; uv < nyav2::intra_mode_count; ++uv) {
        out.push_back(static_cast<UvPredictionMode>(uv));
    }
    return out;
}

// `costs[i]` is what candidate i costs when it is the only one. Tried in `order` with each
// candidate bounded by the best before it, candidate i costs `costs[i]` when that is below the
// bound and is infeasible otherwise, and the cheapest is chosen, the first of equals.
void check_against_alone(
    DecisionRecord const& record,
    std::vector<RdCost> const& costs,
    std::vector<size_t> const& order
) {
    CHECK(record.candidates.size() == order.size());
    if (record.candidates.size() != order.size()) {
        return;
    }
    RdCost best = infeasible_cost;
    int chosen = -1;
    int mismatches = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        RdCost const alone = costs[order[i]];
        RdCost const expected = alone < best ? alone : infeasible_cost;
        RdCost const logged = record.candidates[i].cost;
        if (logged != expected) {
            ++mismatches;
            std::println(
                stderr,
                "candidate {}: logged {} alone {} bound {}",
                i,
                logged,
                alone,
                best
            );
        }
        if (alone < best) {
            best = alone;
            chosen = static_cast<int>(i);
        }
    }
    CHECK(mismatches == 0);
    CHECK(record.chosen == chosen);
    CHECK(best == std::ranges::min(costs));
}

// Each luma mode alone, then all of them in reverse order: every mode costs the same as alone
// (the search puts back everything a mode changed before it tries the next), and the search
// keeps the cheapest of the 61, which the runs with one mode each find by brute force.
void luma_modes_cost_the_same_whatever_came_before() {
    std::vector<LumaMode> const modes = every_luma_mode();
    std::vector<RdCost> alone;
    for (LumaMode const luma : modes) {
        ProbePolicy const policy({PartitionType::None}, {luma}, {UvPredictionMode::Dc});
        Run const run = probe_run(policy);
        alone.push_back(only_cost(probe_record(run, DecisionKind::LumaMode)));
    }
    std::vector<size_t> order(modes.size());
    std::vector<LumaMode> reversed;
    for (size_t i = 0; i < modes.size(); ++i) {
        order[i] = modes.size() - 1 - i;
        reversed.push_back(modes[order[i]]);
    }
    ProbePolicy const policy({PartitionType::None}, reversed, {UvPredictionMode::Dc});
    Run const run = probe_run(policy);
    DecisionRecord const* const record = probe_record(run, DecisionKind::LumaMode);
    CHECK(record != nullptr);
    if (record != nullptr) {
        check_against_alone(*record, alone, order);
    }
}

// The same for the chroma modes of a block whose luma mode is fixed.
void chroma_modes_cost_the_same_whatever_came_before() {
    std::vector<UvPredictionMode> const modes = every_chroma_mode();
    LumaMode const luma{.mode = PredictionMode::D45, .angle_delta = 0};
    std::vector<RdCost> alone;
    for (UvPredictionMode const uv : modes) {
        ProbePolicy const policy({PartitionType::None}, {luma}, {uv});
        Run const run = probe_run(policy);
        alone.push_back(only_cost(probe_record(run, DecisionKind::ChromaMode)));
    }
    std::vector<size_t> order(modes.size());
    std::vector<UvPredictionMode> reversed;
    for (size_t i = 0; i < modes.size(); ++i) {
        order[i] = modes.size() - 1 - i;
        reversed.push_back(modes[order[i]]);
    }
    ProbePolicy const policy({PartitionType::None}, {luma}, reversed);
    Run const run = probe_run(policy);
    DecisionRecord const* const record = probe_record(run, DecisionKind::ChromaMode);
    CHECK(record != nullptr);
    if (record != nullptr) {
        check_against_alone(*record, alone, order);
    }
}

// More partitions at the probe's root: PARTITION_NONE, tried first in both runs, costs the same,
// and the wider set never chooses a dearer tree. The superblock costs what its root chose.
void a_wider_partition_set_never_costs_more() {
    std::vector<LumaMode> const luma{
        {.mode = PredictionMode::Dc},
        {.mode = PredictionMode::V},
        {.mode = PredictionMode::H},
        {.mode = PredictionMode::Paeth},
    };
    std::vector<UvPredictionMode> const chroma{UvPredictionMode::Dc, UvPredictionMode::Paeth};
    std::vector<PartitionType> wide;
    wide.reserve(nyav2::partition_type_count);
    for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
        wide.push_back(static_cast<PartitionType>(p));
    }
    std::vector<RdCost> chosen;
    std::vector<RdCost> none;
    for (std::vector<PartitionType> const& root : {std::vector{PartitionType::None}, wide}) {
        ProbePolicy const policy(root, luma, chroma);
        Run const run = probe_run(policy);
        DecisionRecord const* const record = probe_record(run, DecisionKind::Partition);
        CHECK(record != nullptr);
        if (record == nullptr) {
            return;
        }
        CHECK(record->chosen >= 0);
        if (record->chosen < 0) {
            return;
        }
        CHECK(record->candidates.front().value == static_cast<uint8_t>(PartitionType::None));
        none.push_back(record->candidates.front().cost);
        chosen.push_back(record->candidates[static_cast<size_t>(record->chosen)].cost);
        std::vector<SuperblockRates> const& superblocks = run.decisions.front().superblocks;
        CHECK(superblocks.size() == 2);
        if (superblocks.size() == 2) {
            CHECK(superblocks[1].cost == chosen.back());
        }
    }
    CHECK(none[0] == none[1]);
    CHECK(chosen[1] <= chosen[0]);
}

// ---- Rates.

// |a - b| <= share_q8 / 256 of `of`, plus `bits`.
[[nodiscard]] bool within(int64_t a, int64_t b, int64_t of, int64_t share_q8, int64_t bits) {
    // `bits` in 1/512 bit, times 256.
    return std::abs(a - b) * 256 <= (of * share_q8) + (bits * nyav2::rate_per_bit * 256);
}

// Whether some mrl decision chose a line past the nearest.
[[nodiscard]] bool far_line_chosen(Run const& run) {
    return std::ranges::any_of(run.decisions, [&](PictureDecisions const& picture) {
        return std::ranges::any_of(picture.log, [&](DecisionRecord const& record) {
            return record.key.kind == DecisionKind::Mrl && record.chosen >= 0
                   && record.candidates[static_cast<size_t>(record.chosen)].value > 0;
        });
    });
}

// Whether some ist decision chose a secondary transform.
[[nodiscard]] bool secondary_transform_chosen(Run const& run) {
    return std::ranges::any_of(run.decisions, [&](PictureDecisions const& picture) {
        return std::ranges::any_of(picture.log, [&](DecisionRecord const& record) {
            return record.key.kind == DecisionKind::Ist && record.chosen >= 0
                   && record.candidates[static_cast<size_t>(record.chosen)].value
                          != nyav2::no_ist_log_value;
        });
    });
}

// Three rates per superblock: what the search estimated with the entropy state the superblock
// started from, what the final pass committed symbol by symbol with the adapting state, and what
// the tile writer wrote (in-loop filters are off, so it writes nothing more). The final pass
// codes each query into a fresh range coder, whose start-up rounding the continuous writer does
// not pay, so the committed rate runs about 0.7% above the written one. The bounds, measured on
// these pictures at presets 4, 8 and 13 with margin, and at preset 8 with chroma from luma on
// a picture that needs it:
//   written vs committed: within 1.5% per picture; within 4% + 9 bits per superblock;
//   estimated vs committed: within 3% per picture; within 16% + 8 bits per superblock.
// The MRLS and IST point checks that some block codes a reference line past the nearest and
// some a secondary transform.
void the_rates_agree_with_the_writer() {
    struct Point {
        int preset;
        bool cfl;
        bool mhccp;
        bool mrls = false;
        bool ist = false;
    };

    auto const tool = [](bool on) {
        return on ? nyav2::ToolSwitch::On : nyav2::ToolSwitch::Off;
    };
    for (Point const point : {
             Point{.preset = 4, .cfl = false, .mhccp = false},
             Point{.preset = 8, .cfl = false, .mhccp = false},
             Point{.preset = 13, .cfl = false, .mhccp = false},
             Point{.preset = 8, .cfl = true, .mhccp = false},
             Point{.preset = 8, .cfl = true, .mhccp = true},
             Point{.preset = 8, .cfl = true, .mhccp = true, .mrls = true, .ist = true},
         }) {
        EncoderConfig config = all_intra(328, 200);
        config.preset = point.preset;
        config.thread_count = 3;
        config.intra_tools.cfl = tool(point.cfl);
        config.intra_tools.mhccp = tool(point.mhccp);
        config.intra_tools.mrls = tool(point.mrls);
        config.intra_tools.ist = tool(point.ist);
        config.decisions.log = point.mrls || point.ist;
        Paint paint = fill;
        if (point.mhccp) {
            paint = fill_chroma_curve_of_luma;
        } else if (point.cfl) {
            paint = fill_chroma_from_luma;
        }
        Run const run = encode(config, 2, 1, paint);
        CHECK(run.decisions.size() == 2);
        if (point.mrls) {
            CHECK(far_line_chosen(run));
        }
        if (point.ist) {
            CHECK(secondary_transform_chosen(run));
        }
        for (PictureDecisions const& picture : run.decisions) {
            int64_t estimated = 0;
            int64_t committed = 0;
            int64_t written = 0;
            int outliers = 0;
            for (SuperblockRates const& superblock : picture.superblocks) {
                int64_t const c = superblock.committed.value;
                estimated += superblock.estimated.value;
                committed += c;
                written += superblock.written.value;
                bool const close = within(superblock.written.value, c, c, 10, 9)
                                   && within(superblock.estimated.value, c, c, 41, 8);
                outliers += close ? 0 : 1;
            }
            CHECK(!picture.superblocks.empty());
            CHECK(outliers == 0);
            CHECK(within(written, committed, committed, 4, 0));
            CHECK(within(estimated, committed, committed, 8, 0));
        }
    }
}

// The estimator against the exact model, both on the entropy state the superblock started
// from, over the chosen tree. Measured on these pictures at presets 4, 8 and 13 and QPs 60, 120
// and 200: within 0.23% per picture and 2% + 2.7 bits per superblock, 2% alone with IST off.
// The estimate costs sec_tx_type and the kernel set on the CDFs the superblock started from,
// and a superblock of a few bits at QP 200 codes several of them while they adapt. Bounds,
// checked at presets 8 and 13 and QPs 60 and 200: 0.3% per picture; 2% + 4 bits per
// superblock. With the exact model the two are the same number.
void the_estimator_agrees_with_the_exact_model() {
    struct Point {
        RateModelKind model;
        int preset;
        int qp;
    };

    constexpr std::array points{
        Point{.model = RateModelKind::Estimated, .preset = 8, .qp = 60},
        Point{.model = RateModelKind::Estimated, .preset = 8, .qp = 200},
        Point{.model = RateModelKind::Estimated, .preset = 13, .qp = 60},
        Point{.model = RateModelKind::Estimated, .preset = 13, .qp = 200},
        Point{.model = RateModelKind::Exact, .preset = 13, .qp = 120},
    };
    for (Point const& point : points) {
        EncoderConfig config = all_intra(328, 200);
        config.preset = point.preset;
        config.qp = point.qp;
        config.thread_count = 3;
        config.decisions.rate_model = point.model;
        Run const run = encode(config, 2);
        CHECK(run.decisions.size() == 2);
        for (PictureDecisions const& picture : run.decisions) {
            int64_t estimated = 0;
            int64_t exact = 0;
            int outliers = 0;
            for (SuperblockRates const& superblock : picture.superblocks) {
                int64_t const e = superblock.exact.value;
                estimated += superblock.estimated.value;
                exact += e;
                bool const close = point.model == RateModelKind::Exact
                                       ? superblock.estimated.value == e
                                       : within(superblock.estimated.value, e, e, 5, 4);
                outliers += close ? 0 : 1;
            }
            CHECK(!picture.superblocks.empty());
            CHECK(outliers == 0);
            CHECK(std::abs(estimated - exact) * 1000 <= exact * 3);
        }
    }
}

// ---- Quantizers.

// PARTITION_NONE wherever it is legal, `luma` modes and DC_PRED chroma; the full policy's
// transform partitions and types (the trellis on every type).
class WholeSuperblockPolicy final : public CandidatePolicy {
  public:
    explicit WholeSuperblockPolicy(std::vector<LumaMode> luma)
        : luma_(std::move(luma)) {}

    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override {
        return full_.superblock(features);
    }

    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override {
        if (!features.legal.contains(PartitionType::None)) {
            return full_.partitions(features);
        }
        PartitionCandidates out;
        out.items.push_back(PartitionType::None);
        return out;
    }

    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& /*features*/,
        nyav2::PartitionNoneResult const& /*none*/
    ) const override {
        return false;
    }

    [[nodiscard]] LumaModeCandidates
    luma_modes(LumaModeFeatures const& /*features*/) const override {
        LumaModeCandidates out;
        std::ranges::copy(luma_, std::back_inserter(out.items));
        return out;
    }

    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& /*features*/
    ) const override {
        ChromaModeCandidates out;
        out.items.push_back(UvPredictionMode::Dc);
        return out;
    }

    [[nodiscard]] nyav2::CflCandidates cfl_choices(
        nyav2::CflFeatures const& features
    ) const override {
        return full_.cfl_choices(features);
    }

    [[nodiscard]] nyav2::MrlCandidates mrl_lines(
        nyav2::MrlFeatures const& features
    ) const override {
        return full_.mrl_lines(features);
    }

    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override {
        return full_.tx_partitions(features);
    }

    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override {
        return full_.tx_types(features);
    }

    [[nodiscard]] nyav2::IstCandidates ist_choices(TxTypeFeatures const& features) const override {
        return full_.ist_choices(features);
    }

    [[nodiscard]] nyav2::InterReferenceCandidates inter_references(
        nyav2::InterFeatures const& features
    ) const override {
        return full_.inter_references(features);
    }

    [[nodiscard]] nyav2::MotionCentres motion_centres(
        nyav2::MotionFeatures const& features
    ) const override {
        return full_.motion_centres(features);
    }

    [[nodiscard]] nyav2::CompoundCandidates compound_references(
        nyav2::CompoundFeatures const& features
    ) const override {
        return full_.compound_references(features);
    }

  private:
    FullPolicy full_;
    std::vector<LumaMode> luma_;
};

// A 16x16 picture: its one block, coded whole. The first transform block of each transform
// partition sees the same entropy state, neighbours and prediction whatever the quantizer.
// There every transform type costs no more with the trellis than with plain rounding alone,
// on the exact rate model and with each coefficient tool: the search keeps the cheaper of the
// two quantizations. The trellis must also win often. The type costs in the log are those the
// search noted, and the chosen type is the cheapest of them; the cost of PARTITION_NONE of the
// transform partition decision (one 16x16 transform block, tried first, so never cut short)
// is what the block search kept over every type, and it must not be higher either. One luma
// mode per run, so no other mode's cost bounds the block.
void the_trellis_never_costs_more_than_rounding() {
    // The records of the first transform blocks and of the transform partitions.
    auto const first_blocks = [](Run const& run) {
        std::map<nyav2::DecisionKey, DecisionRecord const*> out;
        for (DecisionRecord const& record : run.decisions.front().log) {
            bool const first_tx =
                record.key.kind == DecisionKind::TxType && record.features.tx_index == 0;
            if ((first_tx || record.key.kind == DecisionKind::TxPartition) && record.key.mi_row == 0
                && record.key.mi_col == 0) {
                out.emplace(record.key, &record);
            }
        }
        return out;
    };
    for (CoefficientTool const tool :
         {CoefficientTool::None, CoefficientTool::ParityHiding, CoefficientTool::Tcq}) {
        int compared = 0;
        int cheaper = 0;
        int dearer = 0;
        int whole_blocks = 0;
        int modes = 0;
        for (int joint = 0; joint < nyav2::luma_joint_mode_count; joint += 6) {
            WholeSuperblockPolicy const policy({nyav2::luma_mode_of_joint(joint)});
            std::array<Run, 2> runs;
            for (size_t i = 0; i < runs.size(); ++i) {
                EncoderConfig config = all_intra(16, 16);
                config.qp = 100;
                config.decisions.custom_policy = &policy;
                config.decisions.log = true;
                config.decisions.rate_model = RateModelKind::Exact;
                config.decisions.coefficient_tool = tool;
                config.decisions.quantizer =
                    i == 0 ? QuantizerChoice::Rounding : QuantizerChoice::Trellis;
                runs[i] = encode(config, 1);
                CHECK(runs[i].decisions.size() == 1);
                if (runs[i].decisions.size() != 1) {
                    return;
                }
            }
            ++modes;
            auto const rounded = first_blocks(runs[0]);
            for (auto const& [key, record] : first_blocks(runs[1])) {
                auto const found = rounded.find(key);
                if (found == rounded.end()) {
                    continue;
                }
                bool const partition = key.kind == DecisionKind::TxPartition;
                if (!partition && record->chosen >= 0) {
                    RdCost cheapest = infeasible_cost;
                    for (nyav2::LoggedCandidate const& candidate : record->candidates) {
                        if (candidate.cost >= 0) {
                            cheapest = std::min(cheapest, candidate.cost);
                        }
                    }
                    CHECK(record->candidates[static_cast<size_t>(record->chosen)].cost == cheapest);
                }
                for (nyav2::LoggedCandidate const& candidate : record->candidates) {
                    if (partition
                        && candidate.value != static_cast<uint8_t>(nyav2::TxPartition::None)) {
                        continue;
                    }
                    auto const same = std::ranges::find(
                        found->second->candidates,
                        candidate.value,
                        &nyav2::LoggedCandidate::value
                    );
                    if (same == found->second->candidates.end() || same->cost < 0
                        || same->cost >= infeasible_cost) {
                        continue;
                    }
                    whole_blocks += partition ? 1 : 0;
                    ++compared;
                    cheaper += candidate.cost < same->cost ? 1 : 0;
                    dearer += candidate.cost > same->cost ? 1 : 0;
                }
            }
        }
        CHECK(compared > 200);
        CHECK(whole_blocks == modes);
        CHECK(dearer == 0);
        CHECK(cheaper * 4 > compared);
    }
}

// ---- Decision maps.

[[nodiscard]] std::vector<PictureMap> recorded_maps(Run const& run) {
    std::vector<PictureMap> out;
    for (PictureDecisions const& picture : run.decisions) {
        CHECK(picture.map.has_value());
        if (picture.map) {
            out.push_back({.display_order = picture.display_order, .map = *picture.map});
        }
    }
    return out;
}

// The preset's answers, recorded and replayed through the map policy, code the same stream at
// any thread count, and the replay never asks the fallback (a full fallback would change it).
// The second configuration has the decision models on, at a quantizer where the partition
// model ends searches after PARTITION_NONE: a recorded answer ends where the search stopped.
void a_recorded_map_replays_the_same_stream() {
    for (bool const models : {false, true}) {
        auto const configured = [&](bool stop) {
            EncoderConfig config = all_intra(202, 118);
            config.preset = 6;
            if (models) {
                config.qp = 220;
                for (char const* const feature : {
                         "tx_type_net_intra=1",
                         stop ? "partition_none_stop=1" : "partition_none_stop=0",
                     }) {
                    config.decisions.feature_overrides.push_back(
                        checked_value(nyav2::parse_feature_override(feature))
                    );
                }
            }
            return config;
        };
        EncoderConfig config = configured(true);
        config.decisions.record = true;
        Run const recorded = encode(config, 3);
        if (models) {
            // The stop took part in the recorded search.
            CHECK(!same_stream(encode(configured(false), 3), recorded));
        }
        StoredDecisionMaps const maps(recorded_maps(recorded));
        for (int const threads : {1, 3}) {
            for (PolicyKind const fallback : {PolicyKind::Preset, PolicyKind::Full}) {
                EncoderConfig replay = configured(true);
                replay.thread_count = threads;
                replay.decisions.policy = PolicyKind::Map;
                replay.decisions.map_fallback = fallback;
                replay.decisions.maps = &maps;
                CHECK(same_stream(encode(replay, 3), recorded));
            }
        }
    }
}

// Every answer of a recorded map replaced by hashed bytes, and a coarse layer of hashed bytes.
[[nodiscard]] std::vector<PictureMap> garbled(std::vector<PictureMap> maps, uint64_t seed) {
    uint64_t state = seed;
    auto const next = [&state] {
        state = mix(state);
        return state;
    };
    for (PictureMap& picture : maps) {
        DecisionMap& map = picture.map;
        for (DecisionEntry& entry : map.entries) {
            DecisionAnswer& answer = entry.answer;
            answer.candidates.clear();
            uint64_t const count = next() % 9;
            for (uint64_t i = 0; i < count; ++i) {
                answer.candidates.push_back(static_cast<uint8_t>(next()));
            }
            answer.exact_count = static_cast<uint8_t>(next() % 4);
            answer.refine_count = static_cast<uint8_t>(next() % 4);
            answer.early_exit = static_cast<EarlyExit>(next() % 2);
            answer.exact_margin = static_cast<uint8_t>(next());
            answer.refine_margin = static_cast<uint8_t>(next());
        }
        map.cells.resize(
            static_cast<size_t>(map.cell_rows()) * static_cast<size_t>(map.cell_cols())
        );
        for (DecisionCell& cell : map.cells) {
            cell.block_log2 = static_cast<uint8_t>(next() % 9);
            for (uint8_t& mode : cell.luma_modes) {
                mode = static_cast<uint8_t>(next());
            }
            for (uint8_t& type : cell.tx_types) {
                type = static_cast<uint8_t>(next());
            }
        }
        map.superblocks.resize(
            static_cast<size_t>(map.sb_rows()) * static_cast<size_t>(map.sb_cols())
        );
        for (SuperblockCell& cell : map.superblocks) {
            cell.lambda_scale_q4 = static_cast<uint8_t>(next());
            cell.qindex_offset = static_cast<int8_t>(static_cast<uint8_t>(next()));
        }
    }
    return maps;
}

// Hashed bytes for every answer: values the syntax has no meaning for, repeats, empty lists, and
// stage counts of 0. The search keeps what the syntax can carry and falls back where nothing is
// left, so it still codes a stream, the same at any thread count.
class GarbagePolicy final : public CandidatePolicy {
  public:
    explicit GarbagePolicy(uint64_t seed)
        : seed_(seed) {}

    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override {
        return {.lambda_scale_q4 = static_cast<uint8_t>(hash(features.rect, 0, 0))};
    }

    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override {
        return answer<PartitionCandidates>(features.block.rect, 1, 0, [](uint64_t h) {
            return static_cast<PartitionType>(h % 16);
        });
    }

    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& features,
        nyav2::PartitionNoneResult const& none
    ) const override {
        return (features.block.rect.mi_row + features.block.rect.mi_col + none.cost) / 4 % 2 != 0;
    }

    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override {
        return answer<LumaModeCandidates>(features.block.rect, 2, 0, [](uint64_t h) {
            return LumaMode{
                .mode = static_cast<PredictionMode>(h % 24),
                .angle_delta = static_cast<int8_t>(static_cast<int>((h >> 8U) % 9) - 4),
                .mrl_index = static_cast<uint8_t>((h >> 16U) % 5),
            };
        });
    }

    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override {
        return answer<ChromaModeCandidates>(features.block.rect, 3, 0, [](uint64_t h) {
            return static_cast<UvPredictionMode>(h % 20);
        });
    }

    // Types past the three, alphas past 8, both alphas zero, directions past 2.
    [[nodiscard]] nyav2::CflCandidates cfl_choices(
        nyav2::CflFeatures const& features
    ) const override {
        return answer<nyav2::CflCandidates>(features.block.rect, 21, 0, [](uint64_t h) {
            return nyav2::CflChoice{
                .type = static_cast<nyav2::CflType>(h % 4),
                .alpha_u = static_cast<int8_t>(static_cast<int>((h >> 8U) % 21) - 10),
                .alpha_v = static_cast<int8_t>(static_cast<int>((h >> 16U) % 21) - 10),
                .mh_dir = static_cast<uint8_t>((h >> 24U) % 5),
            };
        });
    }

    // Lines past the three.
    [[nodiscard]] nyav2::MrlCandidates mrl_lines(
        nyav2::MrlFeatures const& features
    ) const override {
        return answer<nyav2::MrlCandidates>(
            features.block.rect,
            22,
            static_cast<uint64_t>(joint(features.luma)),
            [](uint64_t h) {
                return static_cast<uint8_t>(h % 6);
            }
        );
    }

    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override {
        return answer<TxPartitionCandidates>(
            features.block.rect,
            4,
            static_cast<uint64_t>(joint(features.luma)),
            [](uint64_t h) {
                return static_cast<nyav2::TxPartition>(h % 20);
            }
        );
    }

    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override {
        return answer<TxTypeCandidates>(
            features.block.rect,
            5,
            (static_cast<uint64_t>(joint(features.luma)) << 16U)
                ^ static_cast<uint64_t>(features.index),
            [](uint64_t h) {
                return static_cast<nyav2::TxType>(h % 20);
            }
        );
    }

    // Kernels past the three and sets past the seven, and sets an ADST_ADST block lacks.
    [[nodiscard]] nyav2::IstCandidates ist_choices(TxTypeFeatures const& features) const override {
        return answer<nyav2::IstCandidates>(
            features.block.rect,
            23,
            (static_cast<uint64_t>(joint(features.luma)) << 16U)
                ^ static_cast<uint64_t>(features.index),
            [](uint64_t h) {
                return nyav2::IstChoice{
                    .sec_tx_type = static_cast<uint8_t>(h % 5),
                    .stx_set = static_cast<uint8_t>((h >> 8U) % 9),
                };
            }
        );
    }

    // References past the frame's, repeated or missing: the search keeps those it has.
    [[nodiscard]] nyav2::InterReferenceCandidates inter_references(
        nyav2::InterFeatures const& features
    ) const override {
        return answer<nyav2::InterReferenceCandidates>(features.block.rect, 6, 0, [](uint64_t h) {
            return static_cast<uint8_t>(h % 10);
        });
    }

    // Vectors anywhere in the coded range, far outside the picture too: the search clamps them.
    [[nodiscard]] nyav2::MotionCentres motion_centres(
        nyav2::MotionFeatures const& features
    ) const override {
        nyav2::MotionCentres out;
        uint64_t const count = hash(features.block.rect, 7, features.reference.ref) % 7;
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t const h = hash(features.block.rect, 8 + i, features.reference.ref);
            out.push_back({
                .row = static_cast<int32_t>(h % 131071) - 65535,
                .col = static_cast<int32_t>((h >> 20U) % 131071) - 65535,
            });
        }
        return out;
    }

    // Pairs of references past the frame's, of one reference twice, out of order or repeated:
    // the search keeps those the syntax codes.
    [[nodiscard]] nyav2::CompoundCandidates compound_references(
        nyav2::CompoundFeatures const& features
    ) const override {
        return answer<nyav2::CompoundCandidates>(features.block.rect, 20, 0, [](uint64_t h) {
            return nyav2::CompoundPair{
                .first = static_cast<uint8_t>(h % 9),
                .second = static_cast<uint8_t>((h >> 8U) % 9),
            };
        });
    }

  private:
    [[nodiscard]] static int joint(LumaMode luma) {
        return nyav2::is_valid(luma) ? nyav2::joint_index(luma) : 0;
    }

    [[nodiscard]] uint64_t hash(BlockRect const& rect, uint64_t kind, uint64_t sub) const {
        return mix(
            seed_ ^ (kind << 56U) ^ (static_cast<uint64_t>(rect.size) << 48U)
            ^ (static_cast<uint64_t>(rect.mi_row) << 32U)
            ^ (static_cast<uint64_t>(rect.mi_col) << 16U) ^ mix(sub)
        );
    }

    template<typename Answer, typename Make>
    [[nodiscard]] Answer answer(
        BlockRect const& rect,
        uint64_t kind,
        uint64_t sub,
        Make make
    ) const {
        uint64_t h = hash(rect, kind, sub);
        Answer out;
        out.exact_count = static_cast<uint8_t>(h % 4);
        out.refine_count = static_cast<uint8_t>((h >> 8U) % 4);
        out.early_exit = static_cast<EarlyExit>((h >> 16U) % 2);
        size_t const count = (h >> 24U) % 7;
        for (size_t i = 0; i < count && out.items.size() < out.items.capacity(); ++i) {
            h = mix(h);
            out.items.push_back(make(h));
        }
        return out;
    }

    uint64_t seed_;
};

void garbage_answers_still_code_a_stream() {
    for (uint64_t const seed : {1U, 2U, 3U}) {
        GarbagePolicy const policy(seed);
        EncoderConfig config = all_intra(202, 118);
        config.decisions.custom_policy = &policy;
        config.intra_tools.cfl = nyav2::ToolSwitch::On;
        config.intra_tools.mrls = nyav2::ToolSwitch::On;
        config.intra_tools.ist = nyav2::ToolSwitch::On;
        Run const one = encode(config, 2, seed);
        config.thread_count = 3;
        Run const three = encode(config, 2, seed);
        CHECK(one.packets.size() == 2);
        CHECK(same_stream(one, three));
    }
    EncoderConfig config = all_intra(202, 118);
    config.decisions.record = true;
    config.intra_tools.cfl = nyav2::ToolSwitch::On;
    config.intra_tools.mrls = nyav2::ToolSwitch::On;
    config.intra_tools.ist = nyav2::ToolSwitch::On;
    Run const recorded = encode(config, 2);
    for (uint64_t const seed : {7U, 8U}) {
        StoredDecisionMaps const maps(garbled(recorded_maps(recorded), seed));
        EncoderConfig replay = all_intra(202, 118);
        replay.intra_tools.cfl = nyav2::ToolSwitch::On;
        replay.intra_tools.mrls = nyav2::ToolSwitch::On;
        replay.intra_tools.ist = nyav2::ToolSwitch::On;
        replay.decisions.policy = PolicyKind::Map;
        replay.decisions.maps = &maps;
        Run const one = encode(replay, 2);
        replay.thread_count = 3;
        Run const three = encode(replay, 2);
        CHECK(one.packets.size() == 2);
        CHECK(same_stream(one, three));
        // A map of another picture size is ignored as a whole.
        EncoderConfig other = all_intra(200, 118);
        other.decisions.policy = PolicyKind::Map;
        other.decisions.maps = &maps;
        CHECK(encode(other, 2).packets.size() == 2);
    }
}

// ---- Intra blocks of inter pictures.

// A stage keeps what lies within the margin of its best, and everything without one.
void margins_keep_what_lies_within() {
    CHECK(nyav2::within_margin(110, 100, 10));
    CHECK(!nyav2::within_margin(111, 100, 10));
    CHECK(nyav2::within_margin(100, 100, 0));
    CHECK(!nyav2::within_margin(101, 100, 0));
    CHECK(nyav2::within_margin(infeasible_cost, 1, nyav2::no_margin));
    CHECK(nyav2::within_margin(infeasible_cost - 1, infeasible_cost - 1, 254));
}

// A repeated texture has a good inter predictor. The inter margin can reject all
// intra transforms. A cheap inter skip can also save the prediction scores.
void inter_prediction_can_stop_intra_before_transforms() {
    for (int const preset : {6, 8}) {
        EncoderConfig config = all_intra(128, 64);
        config.intra_period = 32;
        config.preset = preset;
        config.decisions.log = true;
        config.decisions.feature_overrides.push_back(
            {.field = &nyav2::PictureFeatures::intra_inter_pruning, .level = 0}
        );
        Run const run = encode(config, 2, 1, fill_rings);
        CHECK(run.decisions.size() == 2);
        CHECK(std::ranges::any_of(run.decisions.back().log, [](DecisionRecord const& record) {
            return record.key.kind == DecisionKind::LumaMode && !record.candidates.empty()
                   && std::ranges::all_of(
                       record.candidates,
                       [](nyav2::LoggedCandidate const& mode) {
                           return mode.prediction_cost != nyav2::not_evaluated
                                  && mode.plain_cost == nyav2::not_evaluated
                                  && mode.cost == nyav2::not_evaluated;
                       }
                   );
        }));
        config.decisions.feature_overrides.back().level = 2;
        Run const pruned = encode(config, 2, 1, fill_rings);
        CHECK(same_stream(run, pruned));
        auto const luma_trials = [](Run const& result) {
            return std::ranges::count_if(
                result.decisions.back().log,
                [](DecisionRecord const& record) {
                    return record.key.kind == DecisionKind::LumaMode && !record.candidates.empty();
                }
            );
        };
        CHECK(luma_trials(pruned) < luma_trials(run));
    }
}

// The preset's luma modes of a block of an inter picture: fewer at each step of the reduction,
// down to DC_PRED alone, and the picture's refine margin.
void the_preset_policy_reduces_the_luma_modes() {
    nyav2::PresetPolicy const policy;
    nyav2::DecisionPicture picture;
    picture.speed = nyav2::derive_picture_features(
        nyav2::Preset{8},
        {.is_intra = false, .is_reference = true, .temporal_layer = 1},
        {},
        {}
    );
    LumaModeFeatures features;
    features.block.picture = &picture;
    features.block.rect = {.mi_row = 4, .mi_col = 4, .size = BlockSize::Block16x16};
    picture.speed.intra_mode_reduction = 0;
    CHECK(policy.luma_modes(features).items.size() > 4);
    picture.speed.intra_mode_reduction = 1;
    CHECK(policy.luma_modes(features).items.size() == 4);
    picture.speed.intra_mode_reduction = 2;
    LumaModeCandidates const dc = policy.luma_modes(features);
    CHECK(dc.items.size() == 1);
    CHECK(dc.items.front().mode == PredictionMode::Dc);
    picture.speed.intra_refine_margin = 7;
    CHECK(policy.luma_modes(features).refine_margin == 7);
}

// What a file of maps holds reads back as it was; a cut or garbled file is an error.
void map_files_round_trip() {
    EncoderConfig config = all_intra(202, 118);
    config.decisions.record = true;
    std::vector<PictureMap> const maps = garbled(recorded_maps(encode(config, 2)), 11);
    std::vector<uint8_t> bytes = nyav2::decision_map_file_header();
    for (PictureMap const& picture : maps) {
        nyav2::append_picture_map(bytes, picture);
    }
    auto const parsed = nyav2::parse_decision_maps(bytes);
    CHECK(parsed.has_value());
    if (parsed) {
        CHECK(*parsed == maps);
    }
    // The header alone holds no maps.
    auto const empty = nyav2::parse_decision_maps(std::span{bytes}.first(8));
    CHECK(empty.has_value());
    if (empty) {
        CHECK(empty->empty());
    }
    for (size_t const cut : {size_t{3}, size_t{30}, bytes.size() - 1}) {
        CHECK(!nyav2::parse_decision_maps(std::span{bytes}.first(cut)).has_value());
    }
}

// ---- Sampled full searches.

// The sample is close to the asked share, depends on the seed, and is all or nothing at the ends.
void full_search_samples_the_asked_share() {
    for (int const per_mille : {0, 50, 300, 1000}) {
        int sampled = 0;
        int differ = 0;
        for (int64_t picture = 0; picture < 200; ++picture) {
            for (int sb = 0; sb < 500; ++sb) {
                DecisionConfig const config{
                    .full_search_per_mille = per_mille,
                    .full_search_seed = 5,
                };
                DecisionConfig const other{
                    .full_search_per_mille = per_mille,
                    .full_search_seed = 6,
                };
                bool const in = nyav2::full_search_sampled(config, picture, sb);
                sampled += in ? 1 : 0;
                differ += in != nyav2::full_search_sampled(other, picture, sb) ? 1 : 0;
            }
        }
        int const expected = per_mille * 100;
        CHECK(std::abs(sampled - expected) * 10 <= expected);
        CHECK((per_mille == 0 || per_mille == 1000) == (differ == 0));
    }
}

// A superblock sampled for a full search is searched with the full policy, and its log records
// say so: its luma decisions list all 61 modes.
void the_log_marks_sampled_superblocks() {
    // A seed that samples exactly one of the two superblocks.
    uint64_t seed = 0;
    while (
        nyav2::full_search_sampled({.full_search_per_mille = 500, .full_search_seed = seed}, 0, 0)
        == nyav2::full_search_sampled(
            {.full_search_per_mille = 500, .full_search_seed = seed},
            0,
            1
        )) {
        ++seed;
    }
    EncoderConfig config = all_intra(72, 16);
    config.preset = 13;
    config.decisions.full_search_per_mille = 500;
    config.decisions.full_search_seed = seed;
    config.decisions.log = true;
    Run const run = encode(config, 1);
    CHECK(run.decisions.size() == 1);
    if (run.decisions.size() != 1) {
        return;
    }
    int lumas = 0;
    int wrong = 0;
    for (DecisionRecord const& record : run.decisions.front().log) {
        int const sb = record.key.mi_col < 16 ? 0 : 1;
        bool const sampled = nyav2::full_search_sampled(config.decisions, 0, sb);
        wrong += record.full_search == sampled ? 0 : 1;
        if (record.key.kind == DecisionKind::LumaMode) {
            ++lumas;
            wrong +=
                std::cmp_equal(record.candidates.size(), nyav2::luma_joint_mode_count) == sampled
                    ? 0
                    : 1;
        }
    }
    CHECK(lumas > 0);
    CHECK(wrong == 0);
}

// ---- Coverage.

[[nodiscard]] bool has(uint64_t set, auto value) {
    return ((set >> static_cast<unsigned>(value)) & 1U) != 0;
}

// A slow preset on a textured picture takes every kind of choice somewhere: PARTITION_NONE,
// HORZ, VERT, a 3-way and a 4-way partition (below 128x128 a block does not split), non-
// directional and directional luma modes with and without an angle delta, a uv mode besides DC,
// a transform partition besides none, and transform types besides DCT_DCT. A search that never
// reached one of these would still pass the tests above.
void the_search_takes_every_kind_of_choice() {
    EncoderConfig config = all_intra(64, 64);
    config.preset = 3;
    config.qp = 60;
    config.decisions.log = true;
    Run const run = encode(config, 1);
    CHECK(run.decisions.size() == 1);
    if (run.decisions.size() != 1) {
        return;
    }
    // Per kind, a bit per chosen value.
    std::array<uint64_t, nyav2::decision_kind_count> chosen{};
    for (DecisionRecord const& record : run.decisions.front().log) {
        if (record.chosen >= 0 && record.key.kind != DecisionKind::Cfl) {
            uint16_t const value = record.candidates[static_cast<size_t>(record.chosen)].value;
            chosen[nyav2::to_index(record.key.kind)] |= uint64_t{1} << value;
        }
    }
    uint64_t const partitions = chosen[nyav2::to_index(DecisionKind::Partition)];
    CHECK(has(partitions, PartitionType::None));
    CHECK(has(partitions, PartitionType::Horz));
    CHECK(has(partitions, PartitionType::Vert));
    CHECK(has(partitions, PartitionType::Horz3) || has(partitions, PartitionType::Vert3));
    CHECK(
        has(partitions, PartitionType::Horz4A) || has(partitions, PartitionType::Horz4B)
        || has(partitions, PartitionType::Vert4A) || has(partitions, PartitionType::Vert4B)
    );
    bool non_directional = false;
    bool directional = false;
    bool angle_delta = false;
    for (int joint = 0; joint < nyav2::luma_joint_mode_count; ++joint) {
        if (has(chosen[nyav2::to_index(DecisionKind::LumaMode)], joint)) {
            LumaMode const luma = nyav2::luma_mode_of_joint(joint);
            non_directional = non_directional || !nyav2::is_directional_mode(luma.mode);
            directional = directional || nyav2::is_directional_mode(luma.mode);
            angle_delta = angle_delta || luma.angle_delta != 0;
        }
    }
    CHECK(non_directional);
    CHECK(directional);
    CHECK(angle_delta);
    uint64_t const uv = chosen[nyav2::to_index(DecisionKind::ChromaMode)];
    CHECK(uv != 0);
    CHECK(uv != uint64_t{1} << static_cast<unsigned>(UvPredictionMode::Dc));
    uint64_t const tx_partitions = chosen[nyav2::to_index(DecisionKind::TxPartition)];
    CHECK(has(tx_partitions, nyav2::TxPartition::None));
    CHECK(tx_partitions != uint64_t{1} << static_cast<unsigned>(nyav2::TxPartition::None));
    uint64_t const tx_types = chosen[nyav2::to_index(DecisionKind::TxType)];
    CHECK(has(tx_types, nyav2::TxType::DctDct));
    CHECK(tx_types != uint64_t{1} << static_cast<unsigned>(nyav2::TxType::DctDct));
}

// ---- Intra tools: each is picked on content built to need it.

[[nodiscard]] bool chroma_mode_chosen(Run const& run, UvPredictionMode uv) {
    return std::ranges::any_of(run.decisions, [&](PictureDecisions const& picture) {
        return std::ranges::any_of(picture.log, [&](DecisionRecord const& record) {
            return record.key.kind == DecisionKind::ChromaMode && record.chosen >= 0
                   && record.candidates[static_cast<size_t>(record.chosen)].value
                          == nyav2::to_index(uv);
        });
    });
}

// Whether some cfl decision chose a multi-hypothesis direction (cfl_choice_index 1 to 3).
[[nodiscard]] bool mhccp_chosen(Run const& run) {
    return std::ranges::any_of(run.decisions, [&](PictureDecisions const& picture) {
        return std::ranges::any_of(picture.log, [&](DecisionRecord const& record) {
            if (record.key.kind != DecisionKind::Cfl || record.chosen < 0) {
                return false;
            }
            uint16_t const value = record.candidates[static_cast<size_t>(record.chosen)].value;
            return value >= 1 && value <= nyav2::mhccp_direction_count;
        });
    });
}

// D + lambda * R over every picture's chosen trees.
[[nodiscard]] RdCost total_cost(Run const& run) {
    RdCost total = 0;
    for (PictureDecisions const& picture : run.decisions) {
        for (nyav2::SuperblockRates const& superblock : picture.superblocks) {
            total += superblock.cost;
        }
    }
    return total;
}

[[nodiscard]] size_t stream_bytes(Run const& run) {
    size_t bytes = 0;
    for (Packet const& packet : run.packets) {
        bytes += packet.data.size();
    }
    return bytes;
}

// With chroma a line through luma and MHCCP off, the search codes CfL, and the stream is much
// smaller than without it. IST stays off so that only the chroma decisions differ.
void the_search_picks_cfl_where_chroma_follows_luma() {
    EncoderConfig config = all_intra(128, 64);
    config.decisions.log = true;
    config.intra_tools.ist = nyav2::ToolSwitch::Off;
    config.intra_tools.mhccp = nyav2::ToolSwitch::Off;
    config.intra_tools.cfl = nyav2::ToolSwitch::Off;
    Run const off = encode(config, 1, 1, fill_chroma_from_luma);
    config.intra_tools.cfl = nyav2::ToolSwitch::On;
    Run const on = encode(config, 1, 1, fill_chroma_from_luma);
    CHECK(!chroma_mode_chosen(off, UvPredictionMode::Cfl));
    CHECK(chroma_mode_chosen(on, UvPredictionMode::Cfl));
    CHECK(stream_bytes(on) * 10 < stream_bytes(off) * 9);
}

// With chroma a parabola of luma and CfL on, the search codes MHCCP, and the stream is smaller
// than with CfL alone. IST stays off so that only the chroma decisions differ: with it on, the
// luma of the two encodes trades rate for distortion differently and the bytes no longer
// compare (608 and 649 bytes with IST off, 625 and 633 with it on). The trellis keeps its full
// options for the same reason: with the fast options that the block search's level gives chroma,
// the cost still falls by 3.8% but the bytes are 629 and 649.
void the_search_picks_mhccp_where_chroma_is_a_curve_of_luma() {
    EncoderConfig config = all_intra(128, 64);
    // Keep the partitions, ranking, survivors and pixel comparison of the two
    // quantizers used for the byte comparison.
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::single_tx_trellis, .level = 0}
    );
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::intra_rank_pruning, .level = 0}
    );
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::intra_rank_level, .level = 0}
    );
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::partition_shape_pruning, .level = 0}
    );
    config.decisions.feature_overrides.push_back(
        {.field = &nyav2::PictureFeatures::partition_model, .level = 0}
    );
    config.decisions.log = true;
    config.decisions.quantizer = QuantizerChoice::Trellis;
    config.intra_tools.ist = nyav2::ToolSwitch::Off;
    config.intra_tools.cfl = nyav2::ToolSwitch::On;
    config.intra_tools.mhccp = nyav2::ToolSwitch::Off;
    Run const off = encode(config, 1, 1, fill_chroma_curve_of_luma);
    config.intra_tools.mhccp = nyav2::ToolSwitch::On;
    Run const on = encode(config, 1, 1, fill_chroma_curve_of_luma);
    CHECK(!mhccp_chosen(off));
    CHECK(mhccp_chosen(on));
    CHECK(stream_bytes(on) * 20 < stream_bytes(off) * 19);
}

// With the nearest reference line noise and the stripes behind it, the search predicts from a
// farther line, and the picture costs less than with MRLS off. Preset 5 has no zero-residual
// partition exit, which on this content stops the splits once a whole block predicts from the
// far line without residual.
void the_search_picks_a_far_line_behind_a_noisy_one() {
    EncoderConfig config = all_intra(128, 64);
    config.preset = 5;
    config.decisions.log = true;
    config.intra_tools.mrls = nyav2::ToolSwitch::Off;
    Run const off = encode(config, 1, 1, fill_stripes_behind_noise);
    config.intra_tools.mrls = nyav2::ToolSwitch::On;
    Run const on = encode(config, 1, 1, fill_stripes_behind_noise);
    CHECK(!far_line_chosen(off));
    CHECK(far_line_chosen(on));
    CHECK(total_cost(on) * 10 < total_cost(off) * 9);
}

// On rings the search codes secondary transforms, and the picture costs at least 2% less than
// with IST off (3.9% at preset 8, 6.7% at preset 5).
void the_search_picks_secondary_transforms_on_rings() {
    EncoderConfig config = all_intra(128, 64);
    config.decisions.log = true;
    config.intra_tools.ist = nyav2::ToolSwitch::Off;
    Run const off = encode(config, 1, 1, fill_rings);
    config.intra_tools.ist = nyav2::ToolSwitch::On;
    Run const on = encode(config, 1, 1, fill_rings);
    CHECK(!secondary_transform_chosen(off));
    CHECK(secondary_transform_chosen(on));
    CHECK(total_cost(on) * 50 < total_cost(off) * 49);
}

// Inspect the leaves the writer receives. A decodable stream alone would
// also pass if the search silently stopped trying 128x128 blocks.
void large_leaves_follow_the_picture_grid() {
    for (int const side : {64, 128, 256}) {
        for (int const tiles : {1, 2}) {
            int const extent = tiles == 1 ? 128 : 264;
            for (uint8_t const level : {uint8_t{0}, uint8_t{2}}) {
                EncoderConfig config = all_intra(extent, extent);
                config.intra_period = 0;
                config.preset = 12;
                config.superblock_size = side;
                config.tile_columns = tiles;
                config.tile_rows = tiles;
                config.decisions.feature_overrides.push_back({
                    .field = &nyav2::PictureFeatures::large_blocks,
                    .level = level,
                });
                Run const run = encode(config, 2);
                CHECK(run.decisions.size() == 2);
                for (auto const& picture : run.decisions) {
                    int const sb = picture.display_order == 0 ? std::min(side, 128) : side;
                    int const rows = (extent + sb - 1) / sb;
                    CHECK(picture.superblocks.size() == static_cast<size_t>(rows * rows));
                    auto const large = std::ranges::count(
                        picture.blocks,
                        BlockSize::Block128x128,
                        &nyav2::BlockModeInfo::size
                    );
                    ptrdiff_t const whole = level == 2 && side >= 128 ? extent / 128 : 0;
                    CHECK(large == whole * whole);
                }
            }
        }
    }
}

void check_intra_superblock(int sdp) {
    EncoderConfig config = all_intra(64, 64);
    config.sdp = sdp;
    config.preset = 12;
    config.intra_tools.cfl = nyav2::ToolSwitch::On;
    auto const sequence = nyav2::SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto make = [&](int border) {
        auto picture = nyav2::Picture::create(64, 64, sequence->format, border);
        CHECK(picture.has_value());
        return std::move(*picture);
    };
    nyav2::ObjectPool<nyav2::CodingState> states(1, [&](size_t) {
        return nyav2::CodingState(*sequence, make(0));
    });
    nyav2::ObjectPool<nyav2::Picture> buffers(1, [&](size_t) {
        return make(sequence->border);
    });
    nyav2::PictureControl picture(*sequence, make(sequence->border), 0);
    picture.coding = states.try_acquire();
    picture.reconstruction = buffers.try_acquire();
    picture.qindex = 120;
    picture.features = sequence->picture_features({});
    // Exercise both luma ranking passes, chroma and CfL ranking and the trellis.
    picture.features.intra_mode_reduction = 1;
    picture.features.intra_luma_exact_count = 3;
    picture.features.intra_luma_refine_count = 2;
    picture.features.intra_chroma_level = 1;
    picture.features.intra_chroma_exact_count = 2;
    picture.features.intra_cfl_level = 2;
    picture.features.intra_cfl_exact_count = 2;
    picture.features.quantizer_level = 2;
    picture.features.tx_type_level = 2;
    fill_chroma_from_luma(picture.source, 1);
    nyav2::MotionFieldScratch field;
    nyav2::ModeDecisionScratch scratch(*sequence);
    load_frame_cdfs(*sequence, picture);
    prepare_mode_decision(*sequence, picture, field);
    prepare_superblock_quantizers(*sequence, picture);
    // Let the quantized block cache grow once, then reuse the same scratch.
    decide_superblock(*sequence, picture, scratch, 0, 0);
    picture.coding->recycle();
    load_frame_cdfs(*sequence, picture);
    auto const before = allocations.load();
    decide_superblock(*sequence, picture, scratch, 0, 0);
    CHECK(allocations.load() == before);

    // A primary-reference trial must leave the committed rate alone on both tree walks.
    auto const& sb = picture.coding->superblocks.front();
    CHECK(sb.sdp_nodes.empty() == (sdp == 0));
    size_t const bytes = tile_bytes(*sequence, picture, 0, {});
    CHECK(sb.written_rate.value == 0);
    write_tile(*sequence, picture, 0);
    CHECK(sb.written_rate.value > 0);
    CHECK(bytes == picture.coding->tiles.front().size());
}

void motion_banks_follow_the_inter_grid() {
    EncoderConfig config;
    config.width = 640;
    config.height = 288;
    config.superblock_size = 256;
    config.tile_columns = 2;
    config.derived_tools.ref_mv_bank = nyav2::ToolSwitch::On;
    config.inter_tools.warp_mv = nyav2::ToolSwitch::On;
    auto const sequence = nyav2::SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (sequence) {
        nyav2::DecisionContexts const contexts(*sequence);
        // Three intra rows need two entropy states per tile column. Only
        // the two inter rows need the shared motion and warp banks.
        CHECK(contexts.entropy.size() == 12);
        CHECK(contexts.banks.size() == 4);
    }
}

} // namespace

int main() {
    large_leaves_follow_the_picture_grid();
    for (int sdp = 0; sdp <= 3; ++sdp) {
        check_intra_superblock(sdp);
    }
    motion_banks_follow_the_inter_grid();
    luma_modes_cost_the_same_whatever_came_before();
    chroma_modes_cost_the_same_whatever_came_before();
    a_wider_partition_set_never_costs_more();
    the_rates_agree_with_the_writer();
    the_estimator_agrees_with_the_exact_model();
    the_trellis_never_costs_more_than_rounding();
    a_recorded_map_replays_the_same_stream();
    garbage_answers_still_code_a_stream();
    map_files_round_trip();
    margins_keep_what_lies_within();
    inter_prediction_can_stop_intra_before_transforms();
    the_preset_policy_reduces_the_luma_modes();
    full_search_samples_the_asked_share();
    the_log_marks_sampled_superblocks();
    the_search_takes_every_kind_of_choice();
    the_search_picks_cfl_where_chroma_follows_luma();
    the_search_picks_mhccp_where_chroma_is_a_curve_of_luma();
    the_search_picks_a_far_line_behind_a_noisy_one();
    the_search_picks_secondary_transforms_on_rings();
    return check_result();
}
