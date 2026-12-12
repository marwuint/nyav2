// nyav2-model-score: scores the embedded decision models (Nn/avm_models.hpp) against the
// search, before any of them is wired into a policy.
//
// It encodes like nyav2enc, with one thread and its own candidate policy: the `preset`
// policy everywhere but in the sampled superblocks of each picture, where the kinds named by
// --exhaustive take the `full` policy's candidates. For every partition, luma mode and
// transform type decision of a sampled superblock it keeps what a model would have seen (the
// features of Codec/learned_features.hpp) and, once the decision log of the picture arrives,
// counts for each pruning rule how often the rule would have kept the candidate the search
// chose, how many of the candidates the search tried it would have left, and what the
// cheapest candidate it kept cost when it dropped the chosen one. The `preset` policy's own
// candidate lists are scored on the same decisions.
//
// A kind has one of two baselines. Exhaustive: the search tried every candidate, so a rule is
// measured against the best choice there is. Preset (--exhaustive without the kind): the
// search is the preset's own, with its lists, stages and exits, so a rule is measured on what
// the preset still tries and against what it chose; a model has to save work there to be
// worth wiring. With --exhaustive none the encode is the preset's, bit for bit, and every
// superblock can be sampled. Luma modes are scored against the exhaustive search only: the
// log of a staged search does not say what another list would have taken to the last stage.
//
// The costs of a miss are estimates: the search cuts a partition or a luma mode once it costs
// as much as the best so far and logs no cost for it. A miss is costed only when the cheapest
// candidate the rule kept is certain (`tally`); the others are counted and left to the report
// to scale. In an exhaustive superblock, transform types and the partitions after
// PARTITION_NONE are tried in a hashed order, so which misses can be costed does not depend
// on the candidates.
//
// A dropped partition counts as one candidate, whatever lies under it. For the rules that
// stop the search of a block after PARTITION_NONE the tool also walks the log's partition
// tree and counts the transform type candidates of the blocks the search would no longer
// reach: the search those rules save.
//
// Output: tab-separated rows, one per decision kind, class (key picture, intra or inter block
// of an inter picture), size and rule; tools/model_score.py runs the clips and qps and prints
// the tables. --features-out writes the recorded model inputs as tensors, which
// `tools/nn_export.py avm-models --recorded` calibrates the embedded models on.

#include "Codec/candidate_policy.hpp"
#include "Codec/decision_log.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/learned_features.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/speed_features.hpp"
#include "Kernel/kernel_table.hpp"
#include "Nn/avm_models.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/tensor_file.hpp"
#include "encode_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace nyav2;
using Clock = std::chrono::steady_clock;

constexpr int tx_levels = 4;
// The presets whose luma mode lists are scored.
constexpr std::array<int, 5> presets{4, 6, 8, 10, 12};
// One logit in the scale of `LearnedModels::run`.
constexpr int64_t logit = int64_t{1} << learned_score_bits;

// The refine margin of a sampled superblock's luma answer: only a mode whose plain-transform
// cost is more than three and a half times the best one's is not searched.
constexpr uint8_t plain_stage_margin = 254;

constexpr uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

constexpr uint64_t key_hash(DecisionKey const& key, uint64_t more) {
    return mix(
        (uint64_t{key.mi_row} << 48U) ^ (uint64_t{key.mi_col} << 32U)
        ^ (static_cast<uint64_t>(key.size) << 24U) ^ (uint64_t{key.sub} << 4U)
        ^ static_cast<uint64_t>(key.kind) ^ mix(more)
    );
}

template<typename Items>
void shuffle(Items& items, size_t first, uint64_t seed) {
    for (size_t i = items.size(); i > first + 1; --i) {
        seed = mix(seed);
        std::swap(items[i - 1], items[first + (seed % (i - first))]);
    }
}

struct Options {
    int intra_superblocks = 2;
    int inter_superblocks = 1;
    int pictures_per_mille = 1000;
    uint64_t seed = 1;
    bool full_partition = true;
    bool full_luma = true;
    bool full_tx = true;
    bool full_others = true;
    std::string exhaustive = "all";
    std::string report_path;
    std::string features_path;
    std::string label = "run";
    size_t feature_rows = 6000;
};

// --- The rules -----------------------------------------------------------------------------

constexpr auto tx_rules = std::to_array<std::string_view>({
    "preset_tx0",
    "preset_tx1",
    "preset_tx2",
    "preset_tx3",
    "nn_top1",
    "nn_top2",
    "nn_top4",
    "nn_dct_top1",
    "nn_dct_top3",
    "nn_dct_margin0",
    "nn_dct_margin2",
    "nn_margin1",
    "nn_margin2",
    "nn_margin4",
    "avm_prune1",
    "avm_prune2",
    "avm_prune3",
});

constexpr auto luma_rules = std::to_array<std::string_view>({
    "preset4",
    "preset6",
    "preset8",
    "preset10",
    "preset12",
    "pred_top2",
    "pred_top4",
    "pred_top6",
    "mlp3",
    "mlp5",
    "mlp7",
    "mlp5_pred_top2",
    "mlp5_pred_top4",
    "mlp5_pred_top6",
    "preset6_mlp5",
    "preset8_mlp5",
    "preset10_mlp5",
});

constexpr auto partition_rules = std::to_array<std::string_view>({
    "preset4_list",
    "preset6_list",
    "preset8_list",
    "preset10_list",
    "preset12_list",
    "pre_avm_enc",
    "pre_skip_none_2.5",
    "pre_top1",
    "pre_drop_weaker_rect",
    "post_avm_enc",
    "post_none_only_0",
    "post_none_only_1",
    "post_none_only_2",
    "post_none_only_2.5",
    "post_drop_weaker_rect",
});

// Whether a picture's features are those of a reference picture. From preset 3 on a picture
// nothing refers to is searched less, and each preset's lists have to be those of the picture
// at hand. The encoder's preset is not known here: a picture is not a reference when its
// features are those some preset gives such a picture and no preset gives a reference.
[[nodiscard]] bool is_reference(
    PictureFeatures const& speed,
    bool is_intra,
    IntraToolSet const& tools,
    InterToolSet const& inter_tools
) {
    bool unreferenced = false;
    for (int p = min_preset; p <= max_preset; ++p) {
        if (derive_picture_features(
                Preset{p},
                {.is_intra = is_intra, .is_reference = true},
                tools,
                inter_tools
            )
            == speed) {
            return true;
        }
        unreferenced = unreferenced
                       || derive_picture_features(
                              Preset{p},
                              {.is_intra = is_intra, .is_reference = false},
                              tools,
                              inter_tools
                          ) == speed;
    }
    return !unreferenced;
}

// The leads of PARTITION_NONE, in half logits, at which the `post_none_only` rules stop the
// search of a block after it: 0, 1, 2 and 2.5 logits (avm-enc's threshold).
constexpr std::array<int64_t, 4> none_stop_half_logits{0, 2, 4, 5};

[[noreturn]] void unknown_rule() {
    std::abort();
}

template<size_t N>
consteval size_t rule(std::array<std::string_view, N> const& names, std::string_view name) {
    for (size_t i = 0; i < N; ++i) {
        if (names[i] == name) {
            return i;
        }
    }
    // Not a constant expression: a misspelt rule fails to compile.
    unknown_rule();
    return N;
}

// AVM prune_2D_adaptive_thresholds (av2/encoder/tx_search.c): the softmax share under which
// a transform type is dropped, by aggressiveness.
struct TxThresholds {
    int width;
    int height;
    std::array<float, 14> values;
};

constexpr auto tx_thresholds = std::to_array<TxThresholds>({
    {4,
     4,
     {.00549F,
      .01306F,
      .02039F,
      .02747F,
      .03406F,
      .04065F,
      .04724F,
      .05383F,
      .06067F,
      .06799F,
      .07605F,
      .08533F,
      .09778F,
      .11780F}},
    {8,
     8,
     {.00037F,
      .00183F,
      .00525F,
      .01038F,
      .01697F,
      .02502F,
      .03381F,
      .04333F,
      .05286F,
      .06287F,
      .07434F,
      .08850F,
      .10803F,
      .14124F}},
    {16,
     16,
     {.01404F,
      .02000F,
      .04211F,
      .05164F,
      .05798F,
      .06335F,
      .06897F,
      .07629F,
      .08875F,
      .11169F,
      .11169F,
      .11169F,
      .11169F,
      .11169F}},
    {4,
     8,
     {.00183F,
      .00745F,
      .01428F,
      .02185F,
      .02966F,
      .03723F,
      .04456F,
      .05188F,
      .05920F,
      .06702F,
      .07605F,
      .08704F,
      .10168F,
      .12585F}},
    {8,
     4,
     {.00085F,
      .00476F,
      .01135F,
      .01892F,
      .02698F,
      .03528F,
      .04358F,
      .05164F,
      .05994F,
      .06848F,
      .07849F,
      .09021F,
      .10583F,
      .13123F}},
    {8,
     16,
     {.00037F,
      .00232F,
      .00671F,
      .01257F,
      .01965F,
      .02722F,
      .03552F,
      .04382F,
      .05237F,
      .06189F,
      .07336F,
      .08728F,
      .10730F,
      .14221F}},
    {16,
     8,
     {.00061F,
      .00330F,
      .00818F,
      .01453F,
      .02185F,
      .02966F,
      .03772F,
      .04578F,
      .05383F,
      .06262F,
      .07288F,
      .08582F,
      .10339F,
      .13464F}},
    {4,
     16,
     {.00232F,
      .00671F,
      .01257F,
      .01941F,
      .02673F,
      .03430F,
      .04211F,
      .04968F,
      .05750F,
      .06580F,
      .07507F,
      .08655F,
      .10242F,
      .12878F}},
    {16,
     4,
     {.00110F,
      .00525F,
      .01208F,
      .01990F,
      .02795F,
      .03601F,
      .04358F,
      .05115F,
      .05896F,
      .06702F,
      .07629F,
      .08752F,
      .10217F,
      .12610F}},
});

// AVM prune_aggr_table: the threshold index of TX_TYPE_PRUNE_1 to 3, for the set of all 16
// types and for the smaller sets.
constexpr std::array<std::array<int, 2>, 3> tx_aggressiveness{{{4, 1}, {6, 3}, {9, 6}}};

// --- What the policy keeps of a decision ------------------------------------------------------

struct TxCapture {
    DecisionKey key{};
    int64_t sse = 0;
    uint16_t legal = 0;
    bool covered = false;
    bool is_inter = false;
    TxSize size = TxSize::Tx4x4;
    std::array<uint16_t, tx_levels> preset{};
    std::array<int32_t, tx_type_count> scores{};
};

struct PresetLumaList {
    uint64_t joints = 0;
    uint8_t exact = all_candidates;
    uint8_t refine = all_candidates;
    uint8_t margin = no_margin;
};

struct LumaCapture {
    DecisionKey key{};
    std::array<int32_t, intra_mode_mlp_inputs> features{};
    std::array<PresetLumaList, presets.size()> preset{};
};

struct PartitionCapture {
    DecisionKey key{};
    std::array<int32_t, partition_mlp_inputs> features{};
    std::array<uint16_t, presets.size()> preset{};
};

struct SuperblockCapture {
    int index = 0;
    BlockRect rect{};
    std::vector<TxCapture> tx{};
    std::vector<LumaCapture> luma{};
    std::vector<PartitionCapture> partition{};
};

struct PictureCapture {
    bool inter = false;
    BitDepth depth = BitDepth::Ten;
    int mi_rows = 0;
    int mi_cols = 0;
    int sb_mi = 0;
    int sb_cols = 0;
    // The speed features each of `presets` gives a picture of this kind.
    std::array<PictureFeatures, presets.size()> speed{};
    std::vector<SuperblockCapture> superblocks{};
};

struct Stat {
    int64_t decisions = 0;
    int64_t applied = 0;
    int64_t candidates = 0;
    int64_t listed = 0;
    int64_t kept = 0;
    int64_t hits = 0;
    int64_t miss_known = 0;
    int64_t miss_unknown = 0;
    double delta = 0;
    double chosen_cost = 0;
    // The same over the decisions the coded tree took, each weighted by its share of them.
    double final_weight = 0;
    double final_miss = 0;
    double final_miss_known = 0;
    double final_delta = 0;
};

enum class Kind : uint8_t {
    Partition,
    Luma,
    Tx,
};

enum class Class : uint8_t {
    Key,
    Intra,
    Inter,
};

struct Group {
    Kind kind = Kind::Partition;
    Class cls = Class::Key;
    uint8_t size = 0;

    friend constexpr auto operator<=>(Group const&, Group const&) = default;
};

struct Timing {
    int64_t calls = 0;
    int64_t feature_ns = 0;
    int64_t inference_ns = 0;
};

struct Reservoir {
    size_t width = 0;
    size_t seen = 0;
    uint64_t random = 0;
    std::vector<int32_t> rows;
};

struct Session {
    Options options;
    LearnedModels models;
    // The policy runs on the encoder's worker and the sink where the encoder delivers a
    // picture: each has its own scratch, and `mutex` guards the queue between them.
    LearnedScratch scratch;
    LearnedScratch sink_scratch;
    // The inference kernels of this machine's level, as the encoder would select them.
    NnKernels kernels = nn_kernels(select_kernel_table());
    std::mutex mutex;
    FullPolicy full;
    PresetPolicy preset;
    std::thread::id thread;
    std::deque<PictureCapture> pictures;
    // The picture the policy is in, and its sampled superblock if it is in one.
    PictureCapture* current = nullptr;
    SuperblockCapture* sampled = nullptr;
    int64_t picture_count = 0;

    std::map<Group, std::vector<Stat>> stats;
    std::array<Timing, 3> timing{};
    std::array<Reservoir, avm_model_count> reservoirs{};
    int64_t sampled_superblocks = 0;
    double sampled_cost = 0;
    std::array<int64_t, 3> joined{};
    std::array<int64_t, 3> unmatched_captures{};
    std::array<int64_t, 3> no_choice{};
    int64_t walk_failures = 0;

    // Per picture class (key, inter): the transform type candidates the search tried, and
    // those of them in blocks it no longer reaches when a `post_none_only` rule stops at its
    // blocks (`ScoringSink::reach`): the search the rule saves.
    struct NestedWork {
        int64_t tried = 0;
        // Those in blocks `reach` finds without a rule: all but the blocks under a chain of
        // forced partitions at the picture's edge.
        int64_t reached = 0;
        std::array<int64_t, none_stop_half_logits.size()> saved{};
    };

    std::array<NestedWork, 2> nested{};
    std::atomic<bool> failed = false;

    Session(Options o, LearnedModels m)
        : options(std::move(o))
        , models(std::move(m))
        , scratch(models.scratch_size())
        , sink_scratch(models.scratch_size()) {}

    void record_features(AvmModel model, std::span<int32_t const> row) {
        if (options.features_path.empty()) {
            return;
        }
        Reservoir& r = reservoirs[to_index(model)];
        r.width = row.size();
        ++r.seen;
        if (r.rows.size() < options.feature_rows * r.width) {
            r.rows.insert(r.rows.end(), row.begin(), row.end());
            return;
        }
        r.random = mix(r.random ^ options.seed);
        size_t const slot = r.random % r.seen;
        if (slot < options.feature_rows) {
            std::ranges::copy(row, r.rows.begin() + static_cast<ptrdiff_t>(slot * r.width));
        }
    }
};

int64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

uint16_t mi16(int v) {
    return static_cast<uint16_t>(v);
}

// --- The policy -------------------------------------------------------------------------------

class ScoringPolicy final : public CandidatePolicy {
  public:
    explicit ScoringPolicy(Session& session)
        : s_(&session) {}

    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override {
        Session& s = *s_;
        // One worker: what the policy keeps of a call is in call order.
        if (s.thread == std::thread::id{}) {
            s.thread = std::this_thread::get_id();
        }
        if (std::this_thread::get_id() != s.thread) {
            std::println(stderr, "nyav2-model-score: the search ran on more than one thread");
            s.failed = true;
        }
        if (features.sb_row == 0 && features.sb_col == 0) {
            begin_picture(features);
        }
        PictureCapture& picture = *s.current;
        int const index = (features.sb_row * picture.sb_cols) + features.sb_col;
        s.sampled = nullptr;
        for (SuperblockCapture& sb : picture.superblocks) {
            if (sb.index == index) {
                sb.rect = features.rect;
                s.sampled = &sb;
            }
        }
        return s.preset.superblock(features);
    }

    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override {
        Session& s = *s_;
        if (s.sampled == nullptr) {
            return s.preset.partitions(features);
        }
        BlockRect const rect = features.block.rect;
        PartitionCapture capture{
            .key = {
                .kind = DecisionKind::Partition,
                .size = rect.size,
                .mi_row = mi16(rect.mi_row),
                .mi_col = mi16(rect.mi_col),
            },
        };
        PictureCapture const& picture = *s.current;
        Clock::time_point const start = Clock::now();
        partition_mlp_features(features.block, {.inter_picture = picture.inter}, capture.features);
        s.timing[static_cast<size_t>(Kind::Partition)].feature_ns += ns_since(start);
        for (size_t i = 0; i < presets.size(); ++i) {
            DecisionPicture other = *features.block.picture;
            other.speed = picture.speed[i];
            PartitionFeatures asked = features;
            asked.block.picture = &other;
            for (PartitionType const p : s.preset.partitions(asked).items) {
                if (features.legal.contains(p)) {
                    capture.preset[i] |= static_cast<uint16_t>(1U << to_index(p));
                }
            }
        }
        s.sampled->partition.push_back(capture);
        if (!s.options.full_partition) {
            return s.preset.partitions(features);
        }
        // PARTITION_NONE first, as a search that asks a model after it would try it; the rest
        // in a hashed order.
        PartitionCandidates answer = s.full.partitions(features);
        auto const none = std::ranges::find(answer.items, PartitionType::None);
        size_t first = 0;
        if (none != answer.items.end()) {
            std::rotate(answer.items.begin(), none, none + 1);
            first = 1;
        }
        shuffle(answer.items, first, key_hash(capture.key, s.options.seed));
        return answer;
    }

    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& features,
        PartitionNoneResult const& none
    ) const override {
        // An exhaustive partition search tries every candidate: its costs are the labels.
        bool const exhaustive = s_->sampled != nullptr && s_->options.full_partition;
        return !exhaustive && s_->preset.stop_after_none(features, none);
    }

    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override {
        Session& s = *s_;
        if (s.sampled == nullptr || !s.options.full_luma) {
            return s.preset.luma_modes(features);
        }
        BlockRect const rect = features.block.rect;
        PictureCapture const& picture = *s.current;
        LumaCapture capture{
            .key = {
                .kind = DecisionKind::LumaMode,
                .size = rect.size,
                .mi_row = mi16(rect.mi_row),
                .mi_col = mi16(rect.mi_col),
            },
        };
        Clock::time_point const start = Clock::now();
        intra_mode_mlp_features(features.block, {.inter_picture = picture.inter}, capture.features);
        s.timing[static_cast<size_t>(Kind::Luma)].feature_ns += ns_since(start);
        for (size_t i = 0; i < presets.size(); ++i) {
            DecisionPicture other = *features.block.picture;
            other.speed = picture.speed[i];
            LumaModeFeatures asked = features;
            asked.block.picture = &other;
            LumaModeCandidates const answer = s.preset.luma_modes(asked);
            for (LumaMode const luma : answer.items) {
                capture.preset[i].joints |= uint64_t{1} << static_cast<unsigned>(joint_index(luma));
            }
            capture.preset[i].exact = answer.exact_count;
            capture.preset[i].refine = answer.refine_count;
            capture.preset[i].margin = answer.refine_margin;
        }
        s.sampled->luma.push_back(capture);
        // A margin that prunes next to nothing makes the search run its plain-transform stage,
        // whose costs the rules with a refine count need.
        LumaModeCandidates answer = s.full.luma_modes(features);
        answer.refine_margin = plain_stage_margin;
        return answer;
    }

    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override {
        Session& s = *s_;
        if (s.sampled == nullptr) {
            return s.preset.tx_types(features);
        }
        BlockRect const rect = features.block.rect;
        TxCapture capture{
            .key =
                {
                    .kind = DecisionKind::TxType,
                    .size = rect.size,
                    .mi_row = mi16(rect.mi_row),
                    .mi_col = mi16(rect.mi_col),
                    .sub = tx_type_sub(
                        features.luma,
                        features.partition,
                        features.index,
                        features.is_inter
                    ),
                },
            .sse = features.residual_sse,
            .legal = features.legal,
            .is_inter = features.is_inter,
            .size = features.tx_size,
        };
        Timing& timing = s.timing[static_cast<size_t>(Kind::Tx)];
        if (std::optional<TxTypeNets> const nets = avm_tx_type_nets(features.tx_size)) {
            Clock::time_point const start = Clock::now();
            TxTypeNetInputs const inputs = tx_type_net_inputs(features.residual);
            Clock::time_point const middle = Clock::now();
            tx_type_scores(s.models, s.kernels, *nets, inputs, s.scratch, capture.scores);
            timing.feature_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(middle - start).count();
            timing.inference_ns += ns_since(middle);
            ++timing.calls;
            capture.covered = true;
            s.record_features(
                nets->horizontal,
                std::span{inputs.horizontal}.first(static_cast<size_t>(inputs.horizontal_count))
            );
            s.record_features(
                nets->vertical,
                std::span{inputs.vertical}.first(static_cast<size_t>(inputs.vertical_count))
            );
        }
        for (int level = 0; level < tx_levels; ++level) {
            DecisionPicture other = *features.block.picture;
            other.speed.tx_type_level = static_cast<uint8_t>(level);
            TxTypeFeatures asked = features;
            asked.block.picture = &other;
            for (TxType const type : s.preset.tx_types(asked).items) {
                capture.preset[static_cast<size_t>(level)] |=
                    static_cast<uint16_t>(features.legal & (1U << to_index(type)));
            }
        }
        s.sampled->tx.push_back(capture);
        if (!s.options.full_tx) {
            return s.preset.tx_types(features);
        }
        TxTypeCandidates answer = s.full.tx_types(features);
        shuffle(
            answer.items,
            0,
            key_hash(capture.key, static_cast<uint64_t>(capture.sse) ^ s.options.seed)
        );
        return answer;
    }

    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override {
        return other().chroma_modes(features);
    }

    [[nodiscard]] CflCandidates cfl_choices(CflFeatures const& features) const override {
        return other().cfl_choices(features);
    }

    [[nodiscard]] MrlCandidates mrl_lines(MrlFeatures const& features) const override {
        return other().mrl_lines(features);
    }

    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override {
        return other().tx_partitions(features);
    }

    [[nodiscard]] IstCandidates ist_choices(TxTypeFeatures const& features) const override {
        return other().ist_choices(features);
    }

    [[nodiscard]] InterReferenceCandidates inter_references(
        InterFeatures const& features
    ) const override {
        return other().inter_references(features);
    }

    [[nodiscard]] MotionCentres motion_centres(MotionFeatures const& features) const override {
        return other().motion_centres(features);
    }

    [[nodiscard]] CompoundCandidates compound_references(
        CompoundFeatures const& features
    ) const override {
        return other().compound_references(features);
    }

  private:
    // The policy of the kinds no model here scores.
    [[nodiscard]] CandidatePolicy const& other() const {
        if (s_->sampled != nullptr && s_->options.full_others) {
            return s_->full;
        }
        return s_->preset;
    }

    void begin_picture(SuperblockFeatures const& features) const {
        Session& s = *s_;
        DecisionPicture const& decision = *features.picture;
        PictureCapture picture{
            .inter = decision.speed.motion_search_level != 0,
            .depth = decision.bit_depth,
            .mi_rows = decision.mi_rows,
            .mi_cols = decision.mi_cols,
            .sb_mi = block_width_mi(features.rect.size),
        };
        picture.sb_cols = (picture.mi_cols + picture.sb_mi - 1) / picture.sb_mi;
        int const sb_rows = (picture.mi_rows + picture.sb_mi - 1) / picture.sb_mi;
        IntraToolSet const tools{
            .cfl = decision.speed.intra_cfl_level != 0,
            .mhccp = decision.speed.intra_mhccp_level != 0,
            .mrls = decision.speed.intra_mrl_level != 0,
            .ist = decision.speed.intra_ist_level != 0,
        };
        InterToolSet const inter_tools{
            .cwp = decision.speed.inter_cwp_level != 0,
            .wedge = decision.speed.inter_wedge_level != 0,
            .refinemv = decision.speed.inter_refinemv_level != 0,
        };
        PictureTraits const traits{
            .is_intra = !picture.inter,
            .is_reference = is_reference(decision.speed, !picture.inter, tools, inter_tools),
        };
        for (size_t i = 0; i < presets.size(); ++i) {
            picture.speed[i] = derive_picture_features(Preset{presets[i]}, traits, tools, inter_tools);
        }
        uint64_t const hash = mix(s.options.seed ^ mix(static_cast<uint64_t>(s.picture_count)));
        ++s.picture_count;
        int count = picture.inter ? s.options.inter_superblocks : s.options.intra_superblocks;
        if (picture.inter && hash % 1000U >= static_cast<uint64_t>(s.options.pictures_per_mille)) {
            count = 0;
        }
        // Whole superblocks where the picture has them: the picture's edge forces partitions.
        std::vector<int> whole;
        std::vector<int> all;
        for (int row = 0; row < sb_rows; ++row) {
            for (int col = 0; col < picture.sb_cols; ++col) {
                all.push_back((row * picture.sb_cols) + col);
                if ((row + 1) * picture.sb_mi <= picture.mi_rows
                    && (col + 1) * picture.sb_mi <= picture.mi_cols) {
                    whole.push_back(all.back());
                }
            }
        }
        std::vector<int>& pool = whole.empty() ? all : whole;
        shuffle(pool, 0, hash);
        for (int i = 0; i < count && std::cmp_less(i, pool.size()); ++i) {
            picture.superblocks.push_back({.index = pool[static_cast<size_t>(i)]});
        }
        std::scoped_lock const lock(s.mutex);
        s.pictures.push_back(std::move(picture));
        s.current = &s.pictures.back();
    }

    Session* s_;
};

// --- Scoring ----------------------------------------------------------------------------------

[[nodiscard]] bool known(RdCost cost) {
    return cost >= 0 && cost < infeasible_cost;
}

// The candidates the search took to its last stage. A rule is scored on these: what the
// search's own exits and stages left out stays left out.
[[nodiscard]] uint64_t searched(DecisionRecord const& record) {
    uint64_t mask = 0;
    for (size_t i = 0; i < record.candidates.size(); ++i) {
        if (record.candidates[i].cost != not_evaluated) {
            mask |= uint64_t{1} << i;
        }
    }
    return mask;
}

// What a candidate the search tried without getting a cost says about that cost.
enum class Uncosted : uint8_t {
    // It cannot be coded: a transform type the syntax rejects for these levels.
    Never,
    // A partition, tried in the listed order and cut when it reached the best cost before it.
    AboveBest,
    // A luma mode, cut at the best cost before it or at a bound from the partition search:
    // all that is known is that it costs no less than the choice.
    AboveChoice,
};

// A miss has a known cost when the cheapest candidate the rule kept is known: one of them
// has a cost and no kept candidate without a cost can be below it.
void tally(
    Stat& stat,
    DecisionRecord const& record,
    uint64_t keep,
    bool applied,
    int listed,
    double weight,
    Uncosted uncosted
) {
    auto const chosen = static_cast<size_t>(record.chosen);
    RdCost const chosen_cost = record.candidates[chosen].cost;
    uint64_t const base = searched(record);
    keep &= base;
    ++stat.decisions;
    stat.applied += applied ? 1 : 0;
    stat.candidates += std::popcount(base);
    stat.kept += std::popcount(keep);
    stat.listed += listed;
    stat.chosen_cost += static_cast<double>(chosen_cost);
    stat.final_weight += weight;
    if (((keep >> chosen) & 1U) != 0) {
        ++stat.hits;
        return;
    }
    RdCost best = infeasible_cost;
    RdCost floor = infeasible_cost;
    RdCost before = infeasible_cost;
    for (size_t i = 0; i < record.candidates.size(); ++i) {
        RdCost const cost = record.candidates[i].cost;
        bool const kept = ((keep >> i) & 1U) != 0;
        if (known(cost)) {
            best = kept ? std::min(best, cost) : best;
            before = std::min(before, cost);
        } else if (kept && uncosted == Uncosted::AboveBest) {
            floor = std::min(floor, before);
        } else if (kept && uncosted == Uncosted::AboveChoice) {
            floor = std::min(floor, chosen_cost);
        }
    }
    stat.final_miss += weight;
    if (best >= infeasible_cost || floor < best) {
        ++stat.miss_unknown;
        return;
    }
    auto const delta = static_cast<double>(std::max<RdCost>(best - chosen_cost, 0));
    ++stat.miss_known;
    stat.delta += delta;
    stat.final_miss_known += weight;
    stat.final_delta += weight * delta;
}

// The `count` positions of `eligible` with the highest scores; the lower position wins a tie.
[[nodiscard]] uint64_t top_mask(std::span<int64_t const> scores, uint64_t eligible, size_t count) {
    size_t const size = scores.size();
    uint64_t out = 0;
    for (size_t taken = 0; taken < count; ++taken) {
        size_t best = size;
        for (size_t i = 0; i < size; ++i) {
            if (((eligible >> i) & 1U) != 0 && ((out >> i) & 1U) == 0
                && (best == size || scores[i] > scores[best])) {
                best = i;
            }
        }
        if (best == size) {
            break;
        }
        out |= uint64_t{1} << best;
    }
    return out;
}

[[nodiscard]] uint64_t all_of(size_t count) {
    return count >= 64 ? ~uint64_t{0} : (uint64_t{1} << count) - 1;
}

// A rule that left nothing keeps everything, as the search does with an empty answer.
[[nodiscard]] uint64_t or_all(uint64_t keep, size_t count) {
    return keep == 0 ? all_of(count) : keep;
}

void score_tx(
    Session& s,
    PictureCapture const& picture,
    DecisionRecord const& record,
    TxCapture const& capture,
    double weight
) {
    Class const cls = !picture.inter ? Class::Key : capture.is_inter ? Class::Inter : Class::Intra;
    std::vector<Stat>& stats = s.stats[{Kind::Tx, cls, static_cast<uint8_t>(capture.size)}];
    stats.resize(tx_rules.size());
    size_t const count = record.candidates.size();
    uint64_t const everything = all_of(count);
    auto const each = [&](auto const& wanted) {
        uint64_t mask = 0;
        for (size_t i = 0; i < count; ++i) {
            if (wanted(record.candidates[i].value)) {
                mask |= uint64_t{1} << i;
            }
        }
        return mask;
    };
    auto const add = [&](size_t rule_index, uint64_t keep, bool applied) {
        keep = or_all(keep, count);
        tally(
            stats[rule_index],
            record,
            keep,
            applied,
            std::popcount(keep),
            weight,
            Uncosted::Never
        );
    };
    for (size_t level = 0; level < tx_levels; ++level) {
        add(level,
            each([&](uint16_t v) {
                return ((capture.preset[level] >> v) & 1U) != 0;
            }),
            true);
    }
    constexpr size_t first_model_rule = rule(tx_rules, "nn_top1");
    if (!capture.covered) {
        for (size_t r = first_model_rule; r < tx_rules.size(); ++r) {
            add(r, everything, false);
        }
        return;
    }
    std::array<int64_t, tx_type_count> scores{};
    int64_t highest = INT64_MIN;
    for (size_t i = 0; i < count; ++i) {
        scores[i] = capture.scores[record.candidates[i].value];
        highest = std::max(highest, scores[i]);
    }
    uint64_t const dct = each([](uint16_t v) {
        return v == to_index(TxType::DctDct);
    });
    add(rule(tx_rules, "nn_top1"), top_mask(std::span{scores}.first(count), everything, 1), true);
    add(rule(tx_rules, "nn_top2"), top_mask(std::span{scores}.first(count), everything, 2), true);
    add(rule(tx_rules, "nn_top4"), top_mask(std::span{scores}.first(count), everything, 4), true);
    add(rule(tx_rules, "nn_dct_top1"),
        dct | top_mask(std::span{scores}.first(count), everything & ~dct, 1),
        true);
    add(rule(tx_rules, "nn_dct_top3"),
        dct | top_mask(std::span{scores}.first(count), everything & ~dct, 3),
        true);
    // DCT_DCT and the types the network scores above it, or less than two logits under it.
    constexpr std::array<int64_t, 2> dct_margins{0, 2};
    for (size_t m = 0; m < dct_margins.size(); ++m) {
        int64_t const least = capture.scores[to_index(TxType::DctDct)] - (dct_margins[m] * logit);
        uint64_t keep = dct;
        for (size_t i = 0; i < count; ++i) {
            if (scores[i] >= least) {
                keep |= uint64_t{1} << i;
            }
        }
        add(rule(tx_rules, "nn_dct_margin0") + m, keep, true);
    }
    constexpr std::array<int64_t, 3> margins{1, 2, 4};
    for (size_t m = 0; m < margins.size(); ++m) {
        uint64_t keep = 0;
        for (size_t i = 0; i < count; ++i) {
            if (scores[i] >= highest - (margins[m] * logit)) {
                keep |= uint64_t{1} << i;
            }
        }
        add(rule(tx_rules, "nn_margin1") + m, keep, true);
    }
    // AVM's rule: the softmax over all 16 scores, the types under the threshold dropped, the
    // best one always kept.
    TxThresholds const* table = nullptr;
    for (TxThresholds const& t : tx_thresholds) {
        if (t.width == tx_width(capture.size) && t.height == tx_height(capture.size)) {
            table = &t;
        }
    }
    std::array<float, tx_type_count> shares{};
    int32_t const top = std::ranges::max(capture.scores);
    float sum = 0;
    for (size_t t = 0; t < tx_type_count; ++t) {
        float const x = std::max(static_cast<float>(capture.scores[t] - top) / 1024.0F, -10.0F);
        shares[t] = std::exp(x);
        sum += shares[t];
    }
    size_t const column = std::popcount(capture.legal) == 16 ? 0 : 1;
    for (size_t level = 0; level < tx_aggressiveness.size(); ++level) {
        float const threshold =
            table->values[static_cast<size_t>(tx_aggressiveness[level][column])];
        uint64_t keep = top_mask(std::span{scores}.first(count), everything, 1);
        for (size_t i = 0; i < count; ++i) {
            if (shares[record.candidates[i].value] / sum >= threshold) {
                keep |= uint64_t{1} << i;
            }
        }
        add(rule(tx_rules, "avm_prune1") + level, keep, true);
    }
}

// A decision's block, whatever the kind of the decision and its place in the block.
[[nodiscard]] uint64_t block_id(DecisionKey const& key) {
    return (uint64_t{key.mi_row} << 40U) | (uint64_t{key.mi_col} << 24U)
           | (static_cast<uint64_t>(key.size) << 16U);
}

[[nodiscard]] uint64_t pack(DecisionKey const& key) {
    return (uint64_t{key.mi_row} << 40U) | (uint64_t{key.mi_col} << 24U)
           | (static_cast<uint64_t>(key.size) << 16U) | key.sub;
}

// The final blocks of a picture and what each position belongs to.
struct FinalBlocks {
    std::span<BlockModeInfo const> blocks;
    std::vector<int32_t> grid;

    int mi_rows = 0;
    int mi_cols = 0;

    FinalBlocks(std::span<BlockModeInfo const> all, int rows, int cols)
        : blocks(all)
        , grid(static_cast<size_t>(rows) * static_cast<size_t>(cols), -1)
        , mi_rows(rows)
        , mi_cols(cols) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            BlockModeInfo const& b = blocks[i];
            int const row_end = std::min(mi_rows, b.mi_row + block_height_mi(b.size));
            int const col_end = std::min(mi_cols, b.mi_col + block_width_mi(b.size));
            for (int row = b.mi_row; row < row_end; ++row) {
                for (int col = b.mi_col; col < col_end; ++col) {
                    grid[at(row, col)] = static_cast<int32_t>(i);
                }
            }
        }
    }

    [[nodiscard]] size_t at(int row, int col) const {
        return (static_cast<size_t>(row) * static_cast<size_t>(mi_cols)) + static_cast<size_t>(col);
    }

    // The block that covers a position, null outside the picture.
    [[nodiscard]] BlockModeInfo const* covering(int row, int col) const {
        if (row < 0 || col < 0 || row >= mi_rows || col >= mi_cols || grid[at(row, col)] < 0) {
            return nullptr;
        }
        return &blocks[static_cast<size_t>(grid[at(row, col)])];
    }

    // The block with exactly this place and size, null when the tree has none.
    [[nodiscard]] BlockModeInfo const* leaf(DecisionKey const& key) const {
        BlockModeInfo const* const b = covering(key.mi_row, key.mi_col);
        return b != nullptr && b->mi_row == key.mi_row && b->mi_col == key.mi_col
                       && b->size == key.size
                   ? b
                   : nullptr;
    }
};

void score_luma(
    Session& s,
    PictureCapture const& picture,
    FinalBlocks const& final_blocks,
    DecisionRecord const& record,
    LumaCapture const& capture,
    double weight
) {
    Class const cls = picture.inter ? Class::Intra : Class::Key;
    std::vector<Stat>& stats =
        s.stats[{Kind::Luma, cls, static_cast<uint8_t>(to_index(record.key.size))}];
    stats.resize(luma_rules.size());
    size_t const count = record.candidates.size();
    uint64_t const everything = all_of(count);

    // The neighbours AVM's model reads as "not an intra block": layout of
    // Nn/avm_intra_mode_mlp.hpp, above at 64 and 65, left at 66 and 67.
    std::array<int32_t, intra_mode_mlp_inputs> features = capture.features;
    BlockModeInfo const* const above =
        final_blocks.covering(record.key.mi_row - 1, record.key.mi_col);
    BlockModeInfo const* const left =
        final_blocks.covering(record.key.mi_row, record.key.mi_col - 1);
    if (above != nullptr && above->is_inter) {
        features[64] = 13;
        features[65] = 0;
    }
    if (left != nullptr && left->is_inter) {
        features[66] = 13;
        features[67] = 0;
    }
    std::array<int32_t, 13> scores{};
    Timing& timing = s.timing[static_cast<size_t>(Kind::Luma)];
    Clock::time_point const start = Clock::now();
    s.models.run(AvmModel::IntraModeMlp, s.kernels, features, s.sink_scratch, scores);
    timing.inference_ns += ns_since(start);
    ++timing.calls;

    // avm-enc falls back to its other rules for the smallest blocks and when no mode has a
    // positive score.
    int const area = block_width(record.key.size) * block_height(record.key.size);
    bool const applies = area > 32 && std::ranges::max(scores) >= 0;
    std::array<size_t, luma_joint_mode_count> mode_class{};
    std::array<int64_t, luma_joint_mode_count> by_prediction{};
    std::array<int64_t, luma_joint_mode_count> by_plain{};
    bool plain_known = true;
    for (size_t i = 0; i < count; ++i) {
        mode_class[i] = to_index(luma_mode_of_joint(record.candidates[i].value).mode);
        RdCost const cost = record.candidates[i].prediction_cost;
        by_prediction[i] = cost >= 0 ? -cost : INT64_MIN;
        RdCost const plain = record.candidates[i].plain_cost;
        by_plain[i] = -plain;
        plain_known = plain_known && plain != not_evaluated;
    }
    // The modes a staged search takes to the transform search (`Candidates`): the `exact` of
    // `list` cheapest to predict, then the `refine` of those cheapest with the plain transform
    // that are within `margin` of the cheapest. The best inter cost, which also competes in an
    // inter picture, is not in the log.
    auto const staged = [&](uint64_t list, PresetLumaList const& stages) {
        size_t const exact =
            stages.exact == all_candidates ? count : std::max<size_t>(stages.exact, 1);
        uint64_t const first = top_mask(std::span{by_prediction}.first(count), list, exact);
        bool const prunes = stages.refine < std::popcount(first) || stages.margin != no_margin;
        if (!plain_known || !prunes) {
            return first;
        }
        size_t const refine = std::max<size_t>(stages.refine, 1);
        RdCost best = infeasible_cost;
        for (size_t i = 0; i < count; ++i) {
            if (((first >> i) & 1U) != 0) {
                best = std::min(best, record.candidates[i].plain_cost);
            }
        }
        uint64_t const refined = top_mask(std::span{by_plain}.first(count), first, refine);
        uint64_t keep = 0;
        for (size_t i = 0; i < count; ++i) {
            if (((refined >> i) & 1U) != 0
                && within_margin(record.candidates[i].plain_cost, best, stages.margin)) {
                keep |= uint64_t{1} << i;
            }
        }
        return keep;
    };
    std::array<int64_t, 13> class_scores{};
    std::ranges::copy(scores, class_scores.begin());
    auto const mlp = [&](size_t top) {
        if (!applies) {
            return everything;
        }
        uint64_t const classes = top_mask(class_scores, all_of(class_scores.size()), top);
        uint64_t mask = 0;
        for (size_t i = 0; i < count; ++i) {
            mask |= ((classes >> mode_class[i]) & 1U) << i;
        }
        return mask;
    };
    auto const listed = [&](size_t preset) {
        uint64_t mask = 0;
        for (size_t i = 0; i < count; ++i) {
            mask |= ((capture.preset[preset].joints >> record.candidates[i].value) & 1U) << i;
        }
        return or_all(mask, count);
    };
    auto const add =
        [&](size_t rule_index, uint64_t list, PresetLumaList const& stages, bool applied) {
            list = or_all(list, count);
            tally(
                stats[rule_index],
                record,
                staged(list, stages),
                applied,
                std::popcount(list),
                weight,
                Uncosted::AboveChoice
            );
        };
    auto const top = [](uint8_t exact) {
        return PresetLumaList{.exact = exact};
    };
    for (size_t p = 0; p < presets.size(); ++p) {
        add(p, listed(p), capture.preset[p], true);
    }
    add(rule(luma_rules, "pred_top2"), everything, top(2), true);
    add(rule(luma_rules, "pred_top4"), everything, top(4), true);
    add(rule(luma_rules, "pred_top6"), everything, top(6), true);
    add(rule(luma_rules, "mlp3"), mlp(3), top(all_candidates), applies);
    add(rule(luma_rules, "mlp5"), mlp(5), top(all_candidates), applies);
    add(rule(luma_rules, "mlp7"), mlp(7), top(all_candidates), applies);
    add(rule(luma_rules, "mlp5_pred_top2"), mlp(5), top(2), applies);
    add(rule(luma_rules, "mlp5_pred_top4"), mlp(5), top(4), applies);
    add(rule(luma_rules, "mlp5_pred_top6"), mlp(5), top(6), applies);
    // The preset's list cut to the model's five best classes, with the preset's stages.
    constexpr std::array<size_t, 3> combined{1, 2, 3};
    for (size_t i = 0; i < combined.size(); ++i) {
        size_t const p = combined[i];
        uint64_t const both = listed(p) & mlp(5);
        add(rule(luma_rules, "preset6_mlp5") + i,
            both == 0 ? listed(p) : both,
            capture.preset[p],
            applies);
    }
}

// Returns the `post_none_only` rules, one bit each, that dropped a partition the search tried.
uint8_t score_partition(
    Session& s,
    PictureCapture const& picture,
    DecisionRecord const& record,
    PartitionCapture const& capture,
    double weight
) {
    Class const cls = picture.inter ? Class::Inter : Class::Key;
    std::vector<Stat>& stats =
        s.stats[{Kind::Partition, cls, static_cast<uint8_t>(to_index(record.key.size))}];
    stats.resize(partition_rules.size());
    size_t const count = record.candidates.size();
    uint64_t const everything = all_of(count);
    auto const position = [&](PartitionType p) {
        for (size_t i = 0; i < count; ++i) {
            if (record.candidates[i].value == to_index(p)) {
                return i;
            }
        }
        return count;
    };
    auto const add = [&](size_t rule_index, uint64_t keep, bool applied) {
        keep = or_all(keep & everything, count);
        tally(
            stats[rule_index],
            record,
            keep,
            applied,
            std::popcount(keep),
            weight,
            Uncosted::AboveBest
        );
    };
    // Each preset's candidate list; the exits its search takes on top are not in a list.
    for (size_t p = 0; p < presets.size(); ++p) {
        uint64_t keep = 0;
        for (size_t i = 0; i < count; ++i) {
            keep |= ((uint64_t{capture.preset[p]} >> record.candidates[i].value) & 1U) << i;
        }
        add(p, keep, true);
    }
    constexpr size_t first_model_rule = rule(partition_rules, "pre_avm_enc");
    // avm-enc asks its model for blocks at least 32 samples wide and high.
    if (block_width(record.key.size) < 32 || block_height(record.key.size) < 32) {
        for (size_t r = first_model_rule; r < partition_rules.size(); ++r) {
            add(r, everything, false);
        }
        return 0;
    }
    size_t const none = position(PartitionType::None);
    size_t const horz = position(PartitionType::Horz);
    size_t const vert = position(PartitionType::Vert);
    size_t const split = position(PartitionType::Split);
    std::array<size_t, 4> const places{none, horz, vert, split};
    // The candidates the model has a score for.
    uint64_t scored = 0;
    for (size_t const place : places) {
        if (place < count) {
            scored |= uint64_t{1} << place;
        }
    }

    AvmModel const model = picture.inter ? AvmModel::PartitionMlpInter : AvmModel::PartitionMlpKey;
    Timing& timing = s.timing[static_cast<size_t>(Kind::Partition)];
    RdCost const none_cost = none < count ? record.candidates[none].cost : not_evaluated;
    uint8_t stopped = 0;
    for (int pass = 0; pass < 2; ++pass) {
        bool const post = pass == 1;
        if (post && !known(none_cost)) {
            // No cost of PARTITION_NONE to ask the model with: the rules keep everything.
            for (size_t r = rule(partition_rules, "post_avm_enc"); r < partition_rules.size();
                 ++r) {
                add(r, everything, false);
            }
            break;
        }
        std::array<int32_t, partition_mlp_inputs> features = capture.features;
        partition_mlp_none_cost(post ? none_cost : -1, picture.depth, features);
        s.record_features(model, features);
        std::array<int32_t, 4> logits{};
        Clock::time_point const start = Clock::now();
        s.models.run(model, s.kernels, features, s.sink_scratch, logits);
        timing.inference_ns += ns_since(start);
        ++timing.calls;

        // The scores by candidate position; a candidate the model does not know is never
        // dropped.
        std::array<int64_t, partition_candidate_capacity> scores{};
        for (size_t c = 0; c < places.size(); ++c) {
            if (places[c] < count) {
                scores[places[c]] = logits[c];
            }
        }
        int64_t const rival = std::max({logits[1], logits[2], logits[3]});
        bool const none_leads = none < count && logits[0] > rival;
        int64_t const lead = int64_t{logits[0]} - rival;
        // The weaker of HORZ and VERT, where both are candidates.
        uint64_t weaker = 0;
        if (horz < count && vert < count) {
            weaker = uint64_t{1} << (logits[1] < logits[2] ? horz : vert);
        }
        uint64_t const only_none = none < count ? uint64_t{1} << none : everything;
        if (!post) {
            add(rule(partition_rules, "pre_avm_enc"),
                none_leads && lead * 2 > 5 * logit ? everything & ~weaker : everything,
                true);
            add(rule(partition_rules, "pre_skip_none_2.5"),
                none < count && -lead * 2 > 5 * logit ? everything & ~only_none : everything,
                true);
            add(rule(partition_rules, "pre_top1"),
                (everything & ~scored) | top_mask(std::span{scores}.first(count), scored, 1),
                true);
            add(rule(partition_rules, "pre_drop_weaker_rect"), everything & ~weaker, true);
        } else {
            add(rule(partition_rules, "post_avm_enc"),
                none_leads && lead * 2 > 5 * logit ? everything & ~weaker : everything,
                true);
            for (size_t i = 0; i < none_stop_half_logits.size(); ++i) {
                bool const stops = none_leads && lead * 2 > none_stop_half_logits[i] * logit;
                add(rule(partition_rules, "post_none_only_0") + i,
                    stops ? only_none : everything,
                    true);
                if (stops && (searched(record) & ~only_none) != 0) {
                    stopped = static_cast<uint8_t>(stopped | (1U << i));
                }
            }
            add(rule(partition_rules, "post_drop_weaker_rect"), everything & ~weaker, true);
        }
    }
    return stopped;
}

class ScoringSink final : public DecisionSink {
  public:
    explicit ScoringSink(Session& session)
        : s_(&session) {}

    void picture(PictureDecisions&& decisions) override {
        Session& s = *s_;
        PictureCapture picture;
        {
            std::scoped_lock const lock(s.mutex);
            if (s.pictures.empty()) {
                std::println(stderr, "nyav2-model-score: a picture's decisions without its search");
                s.failed = true;
                return;
            }
            // A deque keeps the other pictures where they are, so the policy's pointer into
            // the newest one stays good.
            picture = std::move(s.pictures.front());
            s.pictures.pop_front();
        }
        if (picture.superblocks.empty()) {
            return;
        }
        FinalBlocks const final_blocks(decisions.blocks, picture.mi_rows, picture.mi_cols);

        // Each record of a sampled superblock with what the policy kept of the same call: the
        // records are the calls in order, less the calls the search did not note.
        struct Pair {
            DecisionRecord const* record;
            size_t capture;
            SuperblockCapture const* superblock;
        };

        std::vector<Pair> pairs;
        std::unordered_map<uint64_t, DecisionRecord const*> partition_records;
        std::unordered_map<uint64_t, int> tx_count;
        std::vector<std::array<size_t, 3>> cursors(picture.superblocks.size());
        for (DecisionRecord const& record : decisions.log) {
            DecisionKind const kind = record.key.kind;
            if (kind != DecisionKind::Partition && kind != DecisionKind::LumaMode
                && kind != DecisionKind::TxType) {
                continue;
            }
            if (kind == DecisionKind::Partition) {
                partition_records[pack(record.key)] = &record;
            }
            int const index = ((record.key.mi_row / picture.sb_mi) * picture.sb_cols)
                              + (record.key.mi_col / picture.sb_mi);
            size_t which = 0;
            while (which < picture.superblocks.size()
                   && picture.superblocks[which].index != index) {
                ++which;
            }
            if (which == picture.superblocks.size()) {
                continue;
            }
            SuperblockCapture const& sb = picture.superblocks[which];
            std::array<size_t, 3>& cursor = cursors[which];
            size_t found = 0;
            bool matched = false;
            if (kind == DecisionKind::Partition) {
                matched =
                    advance(sb.partition, cursor[0], Kind::Partition, found, [&](auto const& c) {
                        return c.key == record.key;
                    });
            } else if (kind == DecisionKind::LumaMode && s.options.full_luma) {
                matched = advance(sb.luma, cursor[1], Kind::Luma, found, [&](auto const& c) {
                    return c.key == record.key;
                });
            } else if (kind == DecisionKind::TxType) {
                matched = advance(sb.tx, cursor[2], Kind::Tx, found, [&](auto const& c) {
                    return c.key == record.key && c.sse == record.features.residual_sse;
                });
                ++tx_count[pack(record.key)];
            } else {
                continue;
            }
            if (!matched) {
                std::println(
                    stderr,
                    "nyav2-model-score: no call for the record of kind {} at {},{}",
                    static_cast<int>(kind),
                    record.key.mi_row,
                    record.key.mi_col
                );
                s.failed = true;
                return;
            }
            pairs.push_back({&record, found, &sb});
        }

        // The blocks of the coded tree, from the root of each sampled superblock down.
        std::unordered_set<uint64_t> final_nodes;
        for (SuperblockCapture const& sb : picture.superblocks) {
            ++s.sampled_superblocks;
            s.sampled_cost +=
                static_cast<double>(decisions.superblocks[static_cast<size_t>(sb.index)].cost);
            walk(sb.rect, final_blocks, partition_records, final_nodes);
        }

        // The blocks each `post_none_only` rule stops at.
        std::array<std::unordered_set<uint64_t>, none_stop_half_logits.size()> stops;
        for (Pair const& pair : pairs) {
            DecisionRecord const& record = *pair.record;
            Kind const kind = record.key.kind == DecisionKind::Partition  ? Kind::Partition
                              : record.key.kind == DecisionKind::LumaMode ? Kind::Luma
                                                                          : Kind::Tx;
            if (record.chosen < 0
                || !known(record.candidates[static_cast<size_t>(record.chosen)].cost)) {
                ++s.no_choice[static_cast<size_t>(kind)];
                continue;
            }
            ++s.joined[static_cast<size_t>(kind)];
            BlockModeInfo const* const leaf = final_blocks.leaf(record.key);
            if (kind == Kind::Partition) {
                double const weight = final_nodes.contains(pack(record.key)) ? 1.0 : 0.0;
                uint8_t const rules = score_partition(
                    s,
                    picture,
                    record,
                    pair.superblock->partition[pair.capture],
                    weight
                );
                for (size_t i = 0; i < stops.size(); ++i) {
                    if (((rules >> i) & 1U) != 0) {
                        stops[i].insert(pack(record.key));
                    }
                }
            } else if (kind == Kind::Luma) {
                double const weight = leaf != nullptr && !leaf->is_inter ? 1.0 : 0.0;
                score_luma(
                    s,
                    picture,
                    final_blocks,
                    record,
                    pair.superblock->luma[pair.capture],
                    weight
                );
            } else {
                score_tx(
                    s,
                    picture,
                    record,
                    pair.superblock->tx[pair.capture],
                    tx_weight(record, leaf, tx_count)
                );
            }
        }

        // What each rule saves: the transform type candidates of the blocks the search
        // reaches without the rule and not with it.
        std::unordered_set<uint64_t> known;
        for (Pair const& pair : pairs) {
            known.insert(block_id(pair.record->key));
        }
        std::unordered_set<uint64_t> reached;
        std::array<std::unordered_set<uint64_t>, none_stop_half_logits.size()> still_reached;
        for (SuperblockCapture const& sb : picture.superblocks) {
            reach(sb.rect, picture, partition_records, known, nullptr, reached);
            for (size_t i = 0; i < stops.size(); ++i) {
                reach(sb.rect, picture, partition_records, known, &stops[i], still_reached[i]);
            }
        }
        Session::NestedWork& work = s.nested[picture.inter ? 1 : 0];
        for (Pair const& pair : pairs) {
            DecisionRecord const& record = *pair.record;
            if (record.key.kind != DecisionKind::TxType) {
                continue;
            }
            int64_t const tried = std::popcount(searched(record));
            work.tried += tried;
            if (!reached.contains(block_id(record.key))) {
                continue;
            }
            work.reached += tried;
            for (size_t i = 0; i < stops.size(); ++i) {
                work.saved[i] += still_reached[i].contains(block_id(record.key)) ? 0 : tried;
            }
        }
    }

  private:
    using Records = std::unordered_map<uint64_t, DecisionRecord const*>;

    // Marks the blocks the search reaches from `rect` down: under a block with a partition
    // record the parts of every partition it tried, and none where `stops` has the block (the
    // search stops there after PARTITION_NONE). A block without a record has one legal
    // partition: the one whose parts the log knows, or none when the block is a leaf.
    // NOLINTNEXTLINE(misc-no-recursion)
    void reach(
        BlockRect const& rect,
        PictureCapture const& picture,
        Records const& records,
        std::unordered_set<uint64_t> const& known,
        std::unordered_set<uint64_t> const* stops,
        std::unordered_set<uint64_t>& reached
    ) {
        if (rect.mi_row >= picture.mi_rows || rect.mi_col >= picture.mi_cols) {
            return;
        }
        DecisionKey const key{
            .kind = DecisionKind::Partition,
            .size = rect.size,
            .mi_row = mi16(rect.mi_row),
            .mi_col = mi16(rect.mi_col),
        };
        if (!reached.insert(pack(key)).second || (stops != nullptr && stops->contains(pack(key)))) {
            return;
        }
        auto const child_rect = [&](PartitionChild const& child) {
            return BlockRect{
                .mi_row = rect.mi_row + child.row_offset_mi,
                .mi_col = rect.mi_col + child.col_offset_mi,
                .size = child.size,
            };
        };
        auto const descend = [&](PartitionType partition) {
            for (PartitionChild const& child : partition_children(partition, rect.size)) {
                reach(child_rect(child), picture, records, known, stops, reached);
            }
        };
        if (auto const found = records.find(pack(key)); found != records.end()) {
            for (auto const& candidate : found->second->candidates) {
                if (candidate.cost != not_evaluated
                    && candidate.value != to_index(PartitionType::None)) {
                    descend(static_cast<PartitionType>(candidate.value));
                }
            }
            return;
        }
        for (size_t p = 1; p < partition_type_count; ++p) {
            auto const partition = static_cast<PartitionType>(p);
            PartitionChildren const children = partition_children(partition, rect.size);
            if (!children.empty() && std::ranges::all_of(children, [&](auto const& child) {
                    BlockRect const part = child_rect(child);
                    return part.mi_row >= picture.mi_rows || part.mi_col >= picture.mi_cols
                           || known.contains(pack(
                               {.kind = DecisionKind::Partition,
                                .size = part.size,
                                .mi_row = mi16(part.mi_row),
                                .mi_col = mi16(part.mi_col)}
                           ));
                })) {
                descend(partition);
            }
        }
    }

    // Moves `cursor` to the next capture `matches` accepts.
    template<typename Captures, typename Matches>
    bool advance(
        Captures const& captures,
        size_t& cursor,
        Kind kind,
        size_t& found,
        Matches const& matches
    ) {
        while (cursor < captures.size() && !matches(captures[cursor])) {
            ++cursor;
            ++s_->unmatched_captures[static_cast<size_t>(kind)];
        }
        if (cursor == captures.size()) {
            return false;
        }
        found = cursor++;
        return true;
    }

    // The share of a transform type record in the coded tree: 1 when it is the record of the
    // coded block's luma mode and transform partition. The candidates of an inter block share
    // one key, so each of their records counts as one of that many.
    [[nodiscard]] static double tx_weight(
        DecisionRecord const& record,
        BlockModeInfo const* leaf,
        std::unordered_map<uint64_t, int> const& counts
    ) {
        if (leaf == nullptr) {
            return 0.0;
        }
        unsigned const sub = record.key.sub;
        unsigned const mode = sub & 0xFFU;
        unsigned const wanted =
            leaf->is_inter
                ? inter_joint_sub
                : static_cast<unsigned>(
                      luma_joint_mode(static_cast<PredictionMode>(leaf->mode), leaf->angle_delta)
                  ) | (unsigned{leaf->mrl_index} << 6U);
        if (mode != wanted || ((sub >> 8U) & 0xFU) != leaf->tx_partition) {
            return 0.0;
        }
        return 1.0 / counts.at(pack(record.key));
    }

    // NOLINTNEXTLINE(misc-no-recursion)
    void walk(
        BlockRect const& rect,
        FinalBlocks const& final_blocks,
        std::unordered_map<uint64_t, DecisionRecord const*> const& records,
        std::unordered_set<uint64_t>& nodes
    ) {
        if (rect.mi_row >= final_blocks.mi_rows || rect.mi_col >= final_blocks.mi_cols) {
            return;
        }
        DecisionKey const key{
            .kind = DecisionKind::Partition,
            .size = rect.size,
            .mi_row = mi16(rect.mi_row),
            .mi_col = mi16(rect.mi_col),
        };
        nodes.insert(pack(key));
        auto const exists = [&](BlockRect const& child) {
            DecisionKey const child_key{
                .kind = DecisionKind::Partition,
                .size = child.size,
                .mi_row = mi16(child.mi_row),
                .mi_col = mi16(child.mi_col),
            };
            return child.mi_row >= final_blocks.mi_rows || child.mi_col >= final_blocks.mi_cols
                   || records.contains(pack(child_key)) || final_blocks.leaf(child_key) != nullptr;
        };
        auto const child_rect = [&](PartitionChild const& child) {
            return BlockRect{
                .mi_row = rect.mi_row + child.row_offset_mi,
                .mi_col = rect.mi_col + child.col_offset_mi,
                .size = child.size,
            };
        };
        PartitionType partition = PartitionType::Invalid;
        if (auto const found = records.find(pack(key)); found != records.end()) {
            DecisionRecord const& record = *found->second;
            if (record.chosen < 0) {
                ++s_->walk_failures;
                return;
            }
            partition = static_cast<PartitionType>(
                record.candidates[static_cast<size_t>(record.chosen)].value
            );
        } else if (final_blocks.leaf(key) != nullptr) {
            return;
        } else {
            // A block with one legal partition has no record: the one whose parts exist.
            for (size_t p = 1; p < partition_type_count && partition == PartitionType::Invalid;
                 ++p) {
                auto const candidate = static_cast<PartitionType>(p);
                PartitionChildren const children = partition_children(candidate, rect.size);
                if (!children.empty() && std::ranges::all_of(children, [&](auto const& c) {
                        return exists(child_rect(c));
                    })) {
                    partition = candidate;
                }
            }
            if (partition == PartitionType::Invalid) {
                ++s_->walk_failures;
                return;
            }
        }
        if (partition == PartitionType::None) {
            return;
        }
        for (PartitionChild const& child : partition_children(partition, rect.size)) {
            walk(child_rect(child), final_blocks, records, nodes);
        }
    }

    Session* s_;
};

// --- Output -----------------------------------------------------------------------------------

[[nodiscard]] std::string size_label(Group const& group) {
    if (group.kind == Kind::Tx) {
        auto const size = static_cast<TxSize>(group.size);
        return std::format("{}x{}", tx_width(size), tx_height(size));
    }
    auto const size = static_cast<BlockSize>(group.size);
    return std::format("{}x{}", block_width(size), block_height(size));
}

[[nodiscard]] bool write_report(Session const& s, EncodeOptions const& encode) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> const file(
        std::fopen(s.options.report_path.c_str(), "w"),
        std::fclose
    );
    if (file == nullptr) {
        return false;
    }
    constexpr std::array<std::string_view, 3> kinds{"partition", "luma", "tx"};
    constexpr std::array<std::string_view, 3> classes{"key", "intra", "inter"};
    // What a rule's candidates are: the exhaustive search's, or the ones the preset searched.
    std::array<std::string_view, 3> const baseline{
        s.options.full_partition ? "exhaustive" : "preset",
        "exhaustive",
        s.options.full_tx ? "exhaustive" : "preset",
    };
    std::string const prefix = std::format(
        "{}\t{}\t{}\t{}",
        s.options.label,
        encode.config.qp,
        encode.config.preset,
        s.options.exhaustive
    );
    std::println(
        file.get(),
        "label\tqp\tpreset\texhaustive\trow\tkind\tbaseline\tclass\tsize\trule\tdecisions\tapplied"
        "\t"
        "candidates\tlisted\tkept\thits\tmiss_known\tmiss_unknown\tdelta\tchosen_cost\t"
        "final_weight\tfinal_miss\tfinal_miss_known\tfinal_delta"
    );
    for (auto const& [group, stats] : s.stats) {
        std::span<std::string_view const> const names =
            group.kind == Kind::Tx     ? std::span<std::string_view const>{tx_rules}
            : group.kind == Kind::Luma ? std::span<std::string_view const>{luma_rules}
                                       : std::span<std::string_view const>{partition_rules};
        for (size_t r = 0; r < stats.size(); ++r) {
            Stat const& stat = stats[r];
            std::println(
                file.get(),
                "{}\trule\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.0f}\t{:.0f}\t{:."
                "3f}\t"
                "{:.3f}\t{:.3f}\t{:.0f}",
                prefix,
                kinds[static_cast<size_t>(group.kind)],
                baseline[static_cast<size_t>(group.kind)],
                classes[static_cast<size_t>(group.cls)],
                size_label(group),
                names[r],
                stat.decisions,
                stat.applied,
                stat.candidates,
                stat.listed,
                stat.kept,
                stat.hits,
                stat.miss_known,
                stat.miss_unknown,
                stat.delta,
                stat.chosen_cost,
                stat.final_weight,
                stat.final_miss,
                stat.final_miss_known,
                stat.final_delta
            );
        }
    }
    // The totals a table needs: `decisions` holds the count and `delta` the sum.
    auto const total = [&](std::string_view row, std::string_view kind, int64_t count, double sum) {
        std::println(
            file.get(),
            "{}\t{}\t{}\t\t\t\t\t{}\t0\t0\t0\t0\t0\t0\t0\t{:.0f}\t0\t0\t0\t0\t0",
            prefix,
            row,
            kind,
            count,
            sum
        );
    };
    total("superblocks", "", s.sampled_superblocks, s.sampled_cost);
    for (size_t k = 0; k < kinds.size(); ++k) {
        total("joined", kinds[k], s.joined[k], 0);
        total("unmatched_calls", kinds[k], s.unmatched_captures[k], 0);
        total("no_choice", kinds[k], s.no_choice[k], 0);
        total(
            "feature_ns",
            kinds[k],
            s.timing[k].calls,
            static_cast<double>(s.timing[k].feature_ns)
        );
        total(
            "inference_ns",
            kinds[k],
            s.timing[k].calls,
            static_cast<double>(s.timing[k].inference_ns)
        );
    }
    total("walk_failures", "partition", s.walk_failures, 0);
    // `decisions` holds the candidates the rule saves, `applied` all of them and `candidates`
    // those in the blocks `reach` finds.
    for (size_t c = 0; c < s.nested.size(); ++c) {
        for (size_t i = 0; i < none_stop_half_logits.size(); ++i) {
            std::println(
                file.get(),
                "{}\tnested\tpartition\t{}\t{}\t\t{}\t{}\t{}\t{}\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0",
                prefix,
                baseline[static_cast<size_t>(Kind::Partition)],
                c == 0 ? "key" : "inter",
                partition_rules[rule(partition_rules, "post_none_only_0") + i],
                s.nested[c].saved[i],
                s.nested[c].tried,
                s.nested[c].reached
            );
        }
    }
    return true;
}

[[nodiscard]] std::expected<void, std::string> write_features(Session const& s) {
    auto writer = TensorFileWriter::create(s.options.features_path, "nyav2-model-score");
    if (!writer) {
        return std::unexpected(writer.error());
    }
    PictureTensors record;
    for (size_t m = 0; m < avm_model_count; ++m) {
        Reservoir const& r = s.reservoirs[m];
        if (r.rows.empty()) {
            continue;
        }
        record.tensors.push_back({
            .name = std::string(avm_model_name(static_cast<AvmModel>(m))),
            .shape = {static_cast<int>(r.rows.size() / r.width), static_cast<int>(r.width)},
            .data = r.rows,
        });
    }
    if (record.tensors.empty()) {
        return {};
    }
    return writer->write(record);
}

constexpr std::string_view tool_usage =
    "usage: nyav2-model-score --report <out.tsv> [tool options] <nyav2enc options>\n"
    "  --report <path>              the scores, tab-separated\n"
    "  --label <text>               first column of every row (the clip)\n"
    "  --exhaustive <kinds>         what a sampled superblock searches in full: all (default),\n"
    "                               none, or a list of partition, luma, tx. A kind left out is\n"
    "                               searched as the preset does, and its rules are scored on\n"
    "                               what the preset searched (luma modes: exhaustive only)\n"
    "  --intra-superblocks <n>      superblocks sampled in an intra picture (default 2)\n"
    "  --inter-superblocks <n>      superblocks sampled in an inter picture (default 1)\n"
    "  --pictures-per-mille <n>     inter pictures sampled, per thousand (default 1000)\n"
    "  --sample-seed <n>            seed of the sampling and of the candidate order\n"
    "  --features-out <path>        write the recorded model inputs as tensors\n"
    "  --feature-rows <n>           rows kept per model (default 6000)\n";

[[nodiscard]] bool parse_number(std::string_view text, auto& out) {
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
    return error == std::errc{} && end == text.data() + text.size();
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    std::vector<char const*> rest;
    std::span<char const* const> const arguments(argv + 1, static_cast<size_t>(argc - 1));
    for (size_t i = 0; i < arguments.size(); ++i) {
        std::string_view const name = arguments[i];
        bool const has_value = i + 1 < arguments.size();
        std::string_view const value = has_value ? arguments[i + 1] : "";
        bool ok = true;
        if (name == "--report" && has_value) {
            options.report_path = value;
        } else if (name == "--label" && has_value) {
            options.label = value;
        } else if (name == "--features-out" && has_value) {
            options.features_path = value;
        } else if (name == "--feature-rows" && has_value) {
            ok = parse_number(value, options.feature_rows);
        } else if (name == "--intra-superblocks" && has_value) {
            ok = parse_number(value, options.intra_superblocks);
        } else if (name == "--inter-superblocks" && has_value) {
            ok = parse_number(value, options.inter_superblocks);
        } else if (name == "--pictures-per-mille" && has_value) {
            ok = parse_number(value, options.pictures_per_mille);
        } else if (name == "--sample-seed" && has_value) {
            ok = parse_number(value, options.seed);
        } else if (name == "--exhaustive" && has_value) {
            options.exhaustive = value;
            if (value != "all") {
                options.full_partition = value.contains("partition");
                options.full_luma = value.contains("luma");
                options.full_tx = value.contains("tx");
                options.full_others = false;
                ok = value == "none" || options.full_partition || options.full_luma
                     || options.full_tx;
            }
        } else {
            rest.push_back(arguments[i]);
            continue;
        }
        if (!ok) {
            std::println(stderr, "nyav2-model-score: bad value for {}\n{}", name, tool_usage);
            return EXIT_FAILURE;
        }
        ++i;
    }
    if (options.report_path.empty()) {
        std::print(stderr, "{}{}", tool_usage, usage());
        return EXIT_FAILURE;
    }
    auto encode = parse_options(rest);
    if (!encode) {
        std::println(stderr, "nyav2-model-score: {}\n{}{}", encode.error(), tool_usage, usage());
        return EXIT_FAILURE;
    }
    auto models = LearnedModels::load();
    if (!models) {
        std::println(stderr, "nyav2-model-score: {}", models.error());
        return EXIT_FAILURE;
    }
    Session session(options, std::move(*models));
    ScoringPolicy const policy(session);
    ScoringSink sink(session);
    // One thread: the policy keeps what it saw of each call in call order.
    encode->config.thread_count = 1;
    encode->config.decisions.custom_policy = &policy;
    encode->config.decisions.sink = &sink;
    encode->config.decisions.log = true;
    auto const summary = encode_file(*encode);
    if (!summary) {
        std::println(stderr, "nyav2-model-score: {}", summary.error());
        return EXIT_FAILURE;
    }
    if (session.failed) {
        std::println(stderr, "nyav2-model-score: the decision log and the policy's calls disagree");
        return EXIT_FAILURE;
    }
    if (!write_report(session, *encode)) {
        std::println(stderr, "nyav2-model-score: cannot write {}", options.report_path);
        return EXIT_FAILURE;
    }
    if (!options.features_path.empty()) {
        if (auto const written = write_features(session); !written) {
            std::println(stderr, "nyav2-model-score: {}", written.error());
            return EXIT_FAILURE;
        }
    }
    std::println(
        "{} pictures in {:.1f} s, {} sampled superblocks, decisions scored: {} partition, {} luma "
        "mode, {} transform type; stream digest {:016x}",
        summary->pictures,
        summary->seconds,
        session.sampled_superblocks,
        session.joined[0],
        session.joined[1],
        session.joined[2],
        summary->stream_digest
    );
    return EXIT_SUCCESS;
}
