// The preset policy's two rules that ask a decision model: the transform type networks choose
// the types tried after DCT_DCT (`tx_type_net_inter`, `tx_type_net_intra`), and the partition
// MLP ends a block's search after PARTITION_NONE (`partition_none_stop`). Each rule at level 0,
// without models, or outside the sizes its model covers answers as the fixed rules do. Then
// the partition model trained on this encoder (`partition_model`) and its inputs.

#include "Codec/candidate_policy.hpp"
#include "Codec/learned_features.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/learned_partition.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Kernel/kernel_table.hpp"
#include "Nn/avm_models.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <random>
#include <span>
#include <vector>

namespace {

using namespace nyav2;

// The models, a scratch, and a picture that carries them with `speed`.
struct Runtime {
    LearnedModels models;
    LearnedScratch scratch;

    Runtime()
        : models(*LearnedModels::load())
        , scratch(models.scratch_size()) {}

    [[nodiscard]] DecisionPicture picture(PictureFeatures const& speed, bool inter) {
        return {
            .speed = speed,
            .learned = {.models = &models, .kernels = nn_kernels_scalar, .scratch = &scratch},
            .inter_picture = inter,
            .qindex = 145,
            .bit_depth = BitDepth::Ten,
            .mi_rows = 270,
            .mi_cols = 480,
        };
    }
};

// A residual of `width` by `height` whose energy lies in its left columns and whose rows
// repeat, with a little noise: a block the horizontal and the vertical network score apart.
std::vector<Residual> structured_residual(int width, int height, uint64_t seed) {
    std::mt19937_64 rng(seed); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::vector<Residual> out(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int const ramp = ((width - x) * 240) / width;
            int const noise = static_cast<int>(rng() % 9) - 4;
            out[(static_cast<size_t>(y) * static_cast<size_t>(width)) + static_cast<size_t>(x)] =
                static_cast<Residual>(ramp + noise);
        }
    }
    return out;
}

constexpr uint16_t every_type = 0xFFFF;

// 2^bits as a cost.
[[nodiscard]] constexpr RdCost two_to(int bits) {
    return static_cast<RdCost>(uint64_t{1} << static_cast<unsigned>(bits));
}

TxTypeFeatures tx_features(
    DecisionPicture const& picture,
    TxSize size,
    std::span<Residual const> residual,
    bool inter,
    uint16_t legal = every_type
) {
    TxTypeFeatures features;
    features.block.picture = &picture;
    features.block.rect.size = BlockSize::Block16x16;
    features.is_inter = inter;
    features.tx_size = size;
    features.legal = legal;
    features.residual =
        ConstResidualView(residual.data(), tx_width(size), tx_width(size), tx_height(size));
    features.residual_sse = 1;
    return features;
}

bool has(TxTypeCandidates const& candidates, TxType type) {
    return std::ranges::find(candidates.items, type) != candidates.items.end();
}

// The legal types other than DCT_DCT, the networks' best first, ties to the lower type.
std::vector<TxType> ranked_by_the_networks(Runtime& runtime, TxTypeFeatures const& features) {
    std::array<int32_t, tx_type_count> scores{};
    CHECK(tx_type_scores(
        runtime.models,
        nn_kernels_scalar,
        features.tx_size,
        features.residual,
        runtime.scratch,
        scores
    ));
    std::vector<TxType> order;
    for (size_t t = 0; t < tx_type_count; ++t) {
        auto const type = static_cast<TxType>(t);
        if (type != TxType::DctDct && ((static_cast<unsigned>(features.legal) >> t) & 1U) != 0) {
            order.push_back(type);
        }
    }
    std::ranges::stable_sort(order, [&](TxType a, TxType b) {
        return scores[to_index(a)] > scores[to_index(b)];
    });
    return order;
}

void the_networks_choose_the_types_after_dct() {
    Runtime runtime;
    PresetPolicy const policy;
    for (TxSize const size : {TxSize::Tx4x4, TxSize::Tx8x8, TxSize::Tx16x8, TxSize::Tx16x16}) {
        std::vector<Residual> const residual =
            structured_residual(tx_width(size), tx_height(size), 7);
        for (bool const inter : {false, true}) {
            for (int count = 1; count <= 3; ++count) {
                PictureFeatures speed;
                speed.tx_type_level = 3;
                (inter ? speed.tx_type_net_inter : speed.tx_type_net_intra) =
                    static_cast<uint8_t>(count);
                DecisionPicture const picture = runtime.picture(speed, inter);
                TxTypeFeatures const features = tx_features(picture, size, residual, inter);
                TxTypeCandidates const answer = policy.tx_types(features);
                std::vector<TxType> const ranked = ranked_by_the_networks(runtime, features);
                CHECK(std::cmp_equal(answer.items.size(), count + 1));
                CHECK(answer.items.front() == TxType::DctDct);
                for (int i = 0; i < count && std::cmp_less(i + 1, answer.items.size()); ++i) {
                    CHECK(
                        answer.items[static_cast<size_t>(i) + 1] == ranked[static_cast<size_t>(i)]
                    );
                }
                // The count of the other kind of block does not reach this one.
                PictureFeatures other;
                other.tx_type_level = 3;
                (inter ? other.tx_type_net_intra : other.tx_type_net_inter) = 1;
                DecisionPicture const other_picture = runtime.picture(other, inter);
                CHECK(
                    policy.tx_types(tx_features(other_picture, size, residual, inter)).items.size()
                    == tx_type_count
                );
            }
        }
    }
}

// The residual decides: a block whose energy lies in its top rows gets another list than the
// same block turned on its side.
void the_list_follows_the_residual() {
    Runtime runtime;
    PresetPolicy const policy;
    PictureFeatures speed;
    speed.tx_type_level = 1;
    speed.tx_type_net_inter = 1;
    DecisionPicture const picture = runtime.picture(speed, true);
    constexpr int side = 8;
    std::vector<Residual> const across = structured_residual(side, side, 3);
    std::vector<Residual> down(across.size());
    for (size_t y = 0; y < side; ++y) {
        for (size_t x = 0; x < side; ++x) {
            down[(x * side) + y] = across[(y * side) + x];
        }
    }
    TxTypeCandidates const a = policy.tx_types(tx_features(picture, TxSize::Tx8x8, across, true));
    TxTypeCandidates const b = policy.tx_types(tx_features(picture, TxSize::Tx8x8, down, true));
    CHECK(a.items.size() == 2);
    CHECK(b.items.size() == 2);
    CHECK(a.items[1] != b.items[1]);
    // The same residual gives the same list.
    CHECK(a == policy.tx_types(tx_features(picture, TxSize::Tx8x8, across, true)));
}

void the_fixed_list_bounds_and_replaces_the_networks() {
    Runtime runtime;
    PresetPolicy const policy;
    std::vector<Residual> const residual = structured_residual(64, 64, 11);
    auto const fixed = [&](int level, TxSize size, bool inter, uint16_t legal = every_type) {
        PictureFeatures speed;
        speed.tx_type_level = static_cast<uint8_t>(level);
        DecisionPicture const picture = runtime.picture(speed, inter);
        return policy.tx_types(tx_features(picture, size, residual, inter, legal));
    };
    auto const with_nets = [&](int level, int count, TxSize size, uint16_t legal = every_type) {
        PictureFeatures speed;
        speed.tx_type_level = static_cast<uint8_t>(level);
        speed.tx_type_net_inter = static_cast<uint8_t>(count);
        DecisionPicture const picture = runtime.picture(speed, true);
        return policy.tx_types(tx_features(picture, size, residual, true, legal));
    };
    // Never more types than the fixed list has: DCT_DCT alone at level 0, a pair at level 1,
    // four at level 2.
    CHECK(with_nets(0, 3, TxSize::Tx8x8) == fixed(0, TxSize::Tx8x8, true));
    CHECK(with_nets(1, 3, TxSize::Tx8x8).items.size() == 2);
    CHECK(with_nets(2, 3, TxSize::Tx8x8).items.size() == 4);
    CHECK(with_nets(2, 7, TxSize::Tx8x8).items.size() == 4);
    // No network for a transform with a side above 16: the fixed list.
    for (TxSize const size : {TxSize::Tx32x32, TxSize::Tx16x32, TxSize::Tx64x64}) {
        CHECK(with_nets(2, 1, size) == fixed(2, size, true));
    }
    // Only legal types, and the early exit and the trellis count of the fixed answer.
    auto const legal = static_cast<uint16_t>(
        (1U << to_index(TxType::DctDct)) | (1U << to_index(TxType::Idtx))
        | (1U << to_index(TxType::AdstAdst))
    );
    TxTypeCandidates const narrow = with_nets(2, 3, TxSize::Tx8x8, legal);
    CHECK(narrow.items.size() == 3);
    CHECK(has(narrow, TxType::DctDct));
    CHECK(has(narrow, TxType::Idtx));
    CHECK(has(narrow, TxType::AdstAdst));
    TxTypeCandidates const reference = fixed(2, TxSize::Tx8x8, true);
    CHECK(narrow.early_exit == reference.early_exit);
    CHECK(narrow.refine_count == reference.refine_count);
    // Without models the feature is its level 0.
    PictureFeatures speed;
    speed.tx_type_level = 2;
    speed.tx_type_net_inter = 1;
    DecisionPicture const bare{.speed = speed, .qindex = 145};
    CHECK(
        policy.tx_types(tx_features(bare, TxSize::Tx8x8, residual, true))
        == fixed(2, TxSize::Tx8x8, true)
    );
}

// A 64x64 luma source: flat, or a texture that changes every sample.
std::vector<Sample> source(bool busy) {
    std::mt19937_64 rng(5); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::vector<Sample> out(size_t{64} * 64);
    for (Sample& sample : out) {
        sample = static_cast<Sample>(busy ? 200 + (rng() % 600) : 512);
    }
    return out;
}

PartitionFeatures partition_features(
    DecisionPicture const& picture,
    BlockSize size,
    std::span<Sample const> luma
) {
    PartitionSet legal;
    for (PartitionType const p : {PartitionType::None, PartitionType::Horz, PartitionType::Vert}) {
        legal.insert(p);
    }
    PartitionFeatures features;
    features.block.picture = &picture;
    features.block.rect = {.mi_row = 16, .mi_col = 16, .size = size};
    features.block.left_size = BlockSize::Block64x64;
    features.block.above_size = BlockSize::Block64x64;
    features.legal = legal;
    features.rdmult = 576000;
    features.block.source[0] =
        ConstPlaneView(luma.data(), 64, block_width(size), block_height(size));
    features.block.luma.variance = luma.front() == luma.back() ? 0 : 30000;
    return features;
}

// The lead of NONE over the best other partition, as the policy's rule defines it.
int64_t none_lead(Runtime& runtime, PartitionFeatures const& features, RdCost cost, bool inter) {
    std::array<int32_t, partition_mlp_inputs> inputs{};
    partition_mlp_features(features.block, {.inter_picture = inter, .none_cost = cost}, inputs);
    std::array<int32_t, 4> scores{};
    runtime.models.run(
        inter ? AvmModel::PartitionMlpInter : AvmModel::PartitionMlpKey,
        nn_kernels_scalar,
        inputs,
        runtime.scratch,
        scores
    );
    return int64_t{scores[0]} - std::max({scores[1], scores[2], scores[3]});
}

void the_partition_model_stops_after_none() {
    Runtime runtime;
    PresetPolicy const policy;
    std::vector<Sample> const flat = source(false);
    std::vector<Sample> const busy = source(true);
    int stops = 0;
    int goes_on = 0;
    for (bool const inter : {false, true}) {
        for (std::vector<Sample> const* const luma : {&flat, &busy}) {
            for (BlockSize const size :
                 {BlockSize::Block32x32, BlockSize::Block64x32, BlockSize::Block64x64}) {
                for (RdCost const cost : {two_to(10), two_to(22), two_to(34)}) {
                    PartitionNoneResult const none{.cost = cost, .has_coefficients = true};
                    PictureFeatures const speed;
                    DecisionPicture picture = runtime.picture(speed, inter);
                    PartitionFeatures const features = partition_features(picture, size, *luma);
                    int64_t const lead = none_lead(runtime, features, cost, inter);
                    // Level 0 never stops; level n stops where NONE leads by more than n - 1
                    // eighths of a logit.
                    CHECK(!policy.stop_after_none(features, none));
                    for (int const level : {1, 2, 5, 9, 17}) {
                        picture.speed.partition_none_stop = static_cast<uint8_t>(level);
                        bool const want = lead > 0 && lead * 8 > int64_t{level - 1} * 1024;
                        bool const stop = policy.stop_after_none(features, none);
                        CHECK(stop == want);
                        stops += stop ? 1 : 0;
                        goes_on += stop ? 0 : 1;
                    }
                }
            }
        }
    }
    // The cases cover both answers.
    CHECK(stops > 0);
    CHECK(goes_on > 0);
}

void the_stop_needs_a_model_and_a_block_it_covers() {
    Runtime runtime;
    PresetPolicy const policy;
    std::vector<Sample> const flat = source(false);
    PictureFeatures speed;
    speed.partition_none_stop = 1;
    // A cost at which the model stops the 32x32 block of the flat source.
    DecisionPicture const picture = runtime.picture(speed, false);
    RdCost stopping = -1;
    for (int shift = 4; shift < 40 && stopping < 0; ++shift) {
        RdCost const cost = two_to(shift);
        if (none_lead(
                runtime,
                partition_features(picture, BlockSize::Block32x32, flat),
                cost,
                false
            )
            > 0) {
            stopping = cost;
        }
    }
    CHECK(stopping > 0);
    PartitionNoneResult const none{.cost = stopping, .has_coefficients = false};
    CHECK(policy.stop_after_none(partition_features(picture, BlockSize::Block32x32, flat), none));
    // avm-enc asks its model for blocks at least 32 samples wide and high.
    for (BlockSize const size : {
             BlockSize::Block16x16,
             BlockSize::Block32x16,
             BlockSize::Block16x32,
             BlockSize::Block8x8,
         }) {
        CHECK(!policy.stop_after_none(partition_features(picture, size, flat), none));
    }
    DecisionPicture const bare{.speed = speed, .qindex = 145, .bit_depth = BitDepth::Ten};
    CHECK(!policy.stop_after_none(partition_features(bare, BlockSize::Block32x32, flat), none));
    CHECK(!FullPolicy{}
               .stop_after_none(partition_features(picture, BlockSize::Block32x32, flat), none));
}

// The search state of a block after PARTITION_NONE cost `none` and, with `split`, after
// PARTITION_SPLIT cost less.
PartitionProgress progress_after(RdCost none, bool split) {
    PartitionProgress progress{
        .none_cost = none,
        .none_has_coefficients = true,
        .none_eob_sum = 40,
        .none_sse = {900, 100, 100, 100},
        .best = PartitionType::None,
        .best_cost = none,
        .static_inputs = {},
    };
    if (split) {
        progress.splits_tried = 1;
        progress.best = PartitionType::Split;
        progress.best_cost = none / 2;
        progress.best_children_split = 3;
    }
    return progress;
}

// The answers do not depend on the CPU level of the inference kernels.
void every_cpu_level_answers_alike() {
    Runtime runtime;
    PresetPolicy const policy;
    std::vector<Sample> const busy = source(true);
    std::mt19937_64 rng(9); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    // A level the CPU does not run gives the best one it does.
    for (CpuLevel const level : {CpuLevel::Avx2, CpuLevel::Avx512}) {
        NnKernels const kernels = nn_kernels(select_kernel_table(level));
        for (int trial = 0; trial < 200; ++trial) {
            PictureFeatures speed;
            speed.tx_type_level = 2;
            speed.tx_type_net_inter = 3;
            speed.partition_none_stop = static_cast<uint8_t>(1 + (trial % 9));
            DecisionPicture const scalar = runtime.picture(speed, true);
            DecisionPicture simd = scalar;
            simd.learned.kernels = kernels;
            constexpr std::array
                sizes{TxSize::Tx4x4, TxSize::Tx8x8, TxSize::Tx16x16, TxSize::Tx4x16};
            TxSize const size = sizes[static_cast<size_t>(trial) % sizes.size()];
            std::vector<Residual> const residual =
                structured_residual(tx_width(size), tx_height(size), rng());
            CHECK(
                policy.tx_types(tx_features(scalar, size, residual, true))
                == policy.tx_types(tx_features(simd, size, residual, true))
            );
            PartitionNoneResult const none{.cost = two_to(8 + (trial % 28))};
            CHECK(
                policy
                    .stop_after_none(partition_features(scalar, BlockSize::Block64x64, busy), none)
                == policy
                       .stop_after_none(partition_features(simd, BlockSize::Block64x64, busy), none)
            );
            speed.partition_model = static_cast<uint8_t>(1 + (trial % 16));
            DecisionPicture const asked = runtime.picture(speed, trial % 2 == 0);
            DecisionPicture asked_simd = asked;
            asked_simd.learned.kernels = kernels;
            PartitionProgress const progress =
                progress_after(two_to(8 + (trial % 28)), trial % 3 == 0);
            PartitionType const next = partition_model_types[static_cast<size_t>(trial) % 4];
            CHECK(
                policy.try_partition(
                    partition_features(asked, BlockSize::Block64x64, busy),
                    progress,
                    next
                )
                == policy.try_partition(
                    partition_features(asked_simd, BlockSize::Block64x64, busy),
                    progress,
                    next
                )
            );
        }
    }
}

void the_logarithm_counts_sixteenths_of_an_octave() {
    CHECK(log2_q4(0) == 0);
    CHECK(log2_q4(1) == 16);
    CHECK(log2_q4(3) == 32);
    CHECK(log2_q4((uint64_t{1} << 40U) - 1) == 640);
    // 16 * log2(3) = 25.36.
    CHECK(log2_q4(2) == 25);
    int32_t last = 0;
    for (uint64_t v = 0; v < 5000; ++v) {
        CHECK(log2_q4(v) >= last);
        last = log2_q4(v);
    }
}

// Whether `all` holds `want` from `at` on.
bool holds(std::span<int32_t const> all, size_t at, std::initializer_list<int32_t> want) {
    return std::ranges::equal(all.subspan(at, want.size()), want);
}

void the_inputs_follow_the_block_and_the_search() {
    Runtime runtime;
    PictureFeatures const speed;
    DecisionPicture const picture = runtime.picture(speed, true);
    std::vector<Sample> const busy = source(true);
    PartitionFeatures features = partition_features(picture, BlockSize::Block64x32, busy);
    features.rect_depth = 1;
    features.temporal_layer = 3;
    features.block.above_size = BlockSize::Invalid;
    features.source = {.quadrant_variance = {1, 3, 7, 15}, .samples = 64 * 32};
    std::array<int32_t, partition_static_inputs> inputs{};
    partition_static_features(features, inputs);
    CHECK(holds(inputs, 0, {6, 5, 1, 145}));
    CHECK(inputs[5] == 3);
    CHECK(inputs[6] == log2_q4(30000));
    CHECK(holds(inputs, 7, {16, 32, 48, 64}));
    // The left neighbour is 64x64, twice the block; there is none above.
    CHECK(holds(inputs, 13, {1, 1, 0, 0}));
    // No reference block and no motion estimation here.
    for (size_t i = 17; i < partition_static_inputs; ++i) {
        CHECK(inputs[i] == 0);
    }

    std::array<int32_t, partition_progress_inputs> before{};
    partition_progress_features(BlockSize::Block32x32, 576000, {}, PartitionType::None, before);
    for (size_t i = 0; i < partition_progress_inputs; ++i) {
        CHECK(before[i] == (i == 17 ? 1 : 0));
    }
    std::array<int32_t, partition_progress_inputs> after{};
    partition_progress_features(
        BlockSize::Block32x32,
        576000,
        progress_after(two_to(24), true),
        PartitionType::Vert,
        after
    );
    CHECK(holds(after, 0, {1, after[1], 1, log2_q4(10), 0, 0}));
    CHECK(after[6] > after[7]);
    CHECK(holds(after, 7, {after[9], after[9], after[9], 1, 1}));
    // The best costs half of NONE: one octave less.
    CHECK(after[12] == -16);
    CHECK(holds(after, 13, {0, 0, 1, 3, 0, 0, 1, 0}));
}

int32_t partition_score(
    Runtime& runtime,
    PartitionFeatures const& features,
    PartitionProgress const& progress,
    PartitionType next,
    bool inter
) {
    std::array<int32_t, partition_model_inputs> inputs{};
    std::span const all{inputs};
    partition_static_features(features, all.first<partition_static_inputs>());
    partition_progress_features(
        features.block.rect.size,
        features.rdmult,
        progress,
        next,
        all.last<partition_progress_inputs>()
    );
    std::array<int32_t, 1> score{};
    runtime.models.run(
        inter ? SearchModel::PartitionInter : SearchModel::PartitionIntra,
        nn_kernels_scalar,
        inputs,
        runtime.scratch,
        score
    );
    return score[0];
}

void the_partition_model_leaves_partitions_out() {
    Runtime runtime;
    PresetPolicy const policy;
    std::vector<Sample> const flat = source(false);
    std::vector<Sample> const busy = source(true);
    int tried = 0;
    int left_out = 0;
    for (bool const inter : {false, true}) {
        for (std::vector<Sample> const* const luma : {&flat, &busy}) {
            for (BlockSize const size : {BlockSize::Block16x16, BlockSize::Block64x64}) {
                for (int const shift : {12, 20, 28}) {
                    for (bool const split : {false, true}) {
                        PictureFeatures const speed;
                        DecisionPicture picture = runtime.picture(speed, inter);
                        PartitionFeatures const features = partition_features(picture, size, *luma);
                        PartitionProgress const progress = progress_after(two_to(shift), split);
                        PartitionType const next =
                            split ? PartitionType::Horz : PartitionType::Split;
                        int32_t const score =
                            partition_score(runtime, features, progress, next, inter);
                        CHECK(policy.try_partition(features, progress, next));
                        bool last = true;
                        for (int level = 1; level <= 16; ++level) {
                            picture.speed.partition_model = static_cast<uint8_t>(level);
                            bool const tries = policy.try_partition(features, progress, next);
                            CHECK(
                                tries
                                == (score >= partition_model_threshold(static_cast<size_t>(level)))
                            );
                            // Inputs the search computed once give the same answer.
                            std::array<int32_t, partition_static_inputs> computed{};
                            partition_static_features(features, computed);
                            PartitionProgress cached = progress;
                            cached.static_inputs = computed;
                            CHECK(policy.try_partition(features, cached, next) == tries);
                            // A higher level leaves out everything a lower one does.
                            if (tries) {
                                CHECK(last);
                            }
                            last = tries;
                            tried += tries ? 1 : 0;
                            left_out += tries ? 0 : 1;
                            // The model has no say on the partitions it does not score.
                            CHECK(policy.try_partition(features, progress, PartitionType::Horz3));
                        }
                    }
                }
            }
        }
    }
    CHECK(tried > 0);
    CHECK(left_out > 0);
}

void the_partition_model_needs_models() {
    std::vector<Sample> const busy = source(true);
    PictureFeatures speed;
    speed.partition_model = 16;
    DecisionPicture const bare{.speed = speed, .qindex = 145, .bit_depth = BitDepth::Ten};
    PartitionFeatures const features = partition_features(bare, BlockSize::Block64x64, busy);
    for (PartitionType const next : partition_model_types) {
        CHECK(PresetPolicy{}.try_partition(features, progress_after(two_to(12), true), next));
    }
    Runtime runtime;
    DecisionPicture const picture = runtime.picture(speed, true);
    PartitionFeatures const with = partition_features(picture, BlockSize::Block64x64, busy);
    for (PartitionType const next : partition_model_types) {
        CHECK(FullPolicy{}.try_partition(with, progress_after(two_to(12), true), next));
    }
}

} // namespace

int main() {
    the_networks_choose_the_types_after_dct();
    the_list_follows_the_residual();
    the_fixed_list_bounds_and_replaces_the_networks();
    the_partition_model_stops_after_none();
    the_stop_needs_a_model_and_a_block_it_covers();
    every_cpu_level_answers_alike();
    the_logarithm_counts_sixteenths_of_an_octave();
    the_inputs_follow_the_block_and_the_search();
    the_partition_model_leaves_partitions_out();
    the_partition_model_needs_models();
    return check_result();
}
