// The integer features of the learned decision models (Codec/learned_features.hpp) against
// float transcriptions of the AVM code each follows, and the scores of the embedded models
// through `LearnedModels`.

#include "Codec/candidate_policy.hpp"
#include "Codec/learned_features.hpp"
#include "Codec/learned_models.hpp"
#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Nn/avm_models.hpp"
#include "Nn/nn_kernels.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numbers>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace {

using namespace nyav2;

void test_integer_math() {
    for (uint64_t const v : {
             uint64_t{0},
             uint64_t{1},
             uint64_t{2},
             uint64_t{3},
             uint64_t{4},
             uint64_t{99},
             uint64_t{100},
             uint64_t{1} << 40U,
             (uint64_t{1} << 62U) + 12345,
             UINT64_MAX,
         }) {
        uint64_t const root = integer_sqrt(v);
        CHECK(root * root <= v);
        bool const saturated = root == UINT32_MAX;
        bool const above = (root + 1) * (root + 1) > v;
        CHECK(saturated || above);
    }
    std::mt19937_64 rng(1); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    for (int trial = 0; trial < 2000; ++trial) {
        uint64_t const v = (rng() >> (rng() % 63)) | 1U;
        double const want = std::log2(static_cast<double>(v));
        CHECK(std::abs((learned_log2(v) / 65536.0) - want) < 3.0 / 65536.0);
        if (v < UINT64_MAX) {
            double const want_ln = std::log1p(static_cast<double>(v));
            CHECK(std::abs((log1p_q16(v) / 65536.0) - want_ln) < 6.0 / 65536.0);
        }
    }
    CHECK(learned_log2(1) == 0);
    CHECK(learned_log2(1024) == 10 * learned_one);
    CHECK(log1p_q16(0) == 0);
    CHECK(qindex_at_8_bits(150, BitDepth::Ten) == 102);
    CHECK(qindex_at_8_bits(20, BitDepth::Ten) == 0);
    CHECK(qindex_at_8_bits(300, BitDepth::Eight) == 255);
}

// compute_hog of avm-enc's partition_mlp.c and intra_mode_mlp.c.
std::array<float, 32> avm_hog(std::span<Sample const> src, int stride, int width, int height) {
    std::array<float, 32> hog{};
    float total = 0.1F;
    auto const at = [&](int row, int col) {
        return static_cast<int>(
            src[(static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col)]
        );
    };
    for (int r = 1; r < height - 1; ++r) {
        for (int c = 1; c < width - 1; ++c) {
            int const dx = at(r - 1, c + 1) + (2 * at(r, c + 1)) + at(r + 1, c + 1)
                           - at(r - 1, c - 1) - (2 * at(r, c - 1)) - at(r + 1, c - 1);
            int const dy = at(r + 1, c - 1) + (2 * at(r + 1, c)) + at(r + 1, c + 1)
                           - at(r - 1, c - 1) - (2 * at(r - 1, c)) - at(r - 1, c + 1);
            if (dx == 0 && dy == 0) {
                continue;
            }
            int const magnitude = std::abs(dx) + std::abs(dy);
            total += static_cast<float>(magnitude);
            if (dx == 0) {
                hog[0] += static_cast<float>(magnitude) / 2.0F;
                hog[31] += static_cast<float>(magnitude) / 2.0F;
                continue;
            }
            float angle = std::atan2(static_cast<float>(dy), static_cast<float>(dx));
            if (angle < 0) {
                angle += std::numbers::pi_v<float>;
            }
            int const bin =
                std::clamp(static_cast<int>(angle * 32.0F / std::numbers::pi_v<float>), 0, 31);
            hog[static_cast<size_t>(bin)] += static_cast<float>(magnitude);
        }
    }
    for (float& bin : hog) {
        bin /= total;
    }
    return hog;
}

// A block of 10-bit samples: a ramp in a random direction under noise.
std::vector<Sample> random_block(std::mt19937& rng, int width, int height) {
    std::vector<Sample> samples(static_cast<size_t>(width) * static_cast<size_t>(height));
    int const slope_x = static_cast<int>(rng() % 41) - 20;
    int const slope_y = static_cast<int>(rng() % 41) - 20;
    int const noise = static_cast<int>(rng() % 60);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int const value =
                512 + (slope_x * x) + (slope_y * y)
                + (noise == 0 ? 0
                              : static_cast<int>(rng() % static_cast<unsigned>(2 * noise)) - noise);
            samples
                [(static_cast<size_t>(y) * static_cast<size_t>(width)) + static_cast<size_t>(x)] =
                    static_cast<Sample>(std::clamp(value, 0, 1023));
        }
    }
    return samples;
}

void test_orientation_histogram() {
    std::mt19937 rng(2); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::array<int32_t, orientation_bins> bins{};
    constexpr std::array<int, 5> sides{4, 8, 16, 32, 64};
    for (int trial = 0; trial < 300; ++trial) {
        int const width = sides[static_cast<size_t>(trial) % sides.size()];
        int const height = sides[(static_cast<size_t>(trial) / 5) % sides.size()];
        std::vector<Sample> const samples = random_block(rng, width, height);
        orientation_histogram(ConstPlaneView(samples.data(), width, width, height), bins);
        std::array<float, 32> const want = avm_hog(samples, width, width, height);
        // A sample within rounding of a bin edge may fall on the other side of it, so the
        // histograms are compared as distributions: little weight moves, and only between
        // neighbouring bins.
        double moved = 0;
        double running = 0;
        for (size_t i = 0; i < orientation_bins; ++i) {
            running += (bins[i] / 65536.0) - double{want[i]};
            moved = std::max(moved, std::abs(running));
        }
        CHECK(moved < 0.02);
        int64_t total = 0;
        for (int32_t const bin : bins) {
            CHECK(bin >= 0);
            CHECK(bin <= learned_one);
            total += bin;
        }
        bool const empty = total == 0;
        bool const near_one =
            std::abs(total - learned_one) <= static_cast<int64_t>(orientation_bins);
        CHECK(empty || near_one);
    }
    // A flat block and a block too small for a Sobel window have no orientation.
    std::vector<Sample> const flat(64, Sample{300});
    orientation_histogram(ConstPlaneView(flat.data(), 8, 8, 8), bins);
    CHECK(std::ranges::all_of(bins, [](int32_t b) {
        return b == 0;
    }));
    orientation_histogram(ConstPlaneView(flat.data(), 2, 2, 8), bins);
    CHECK(std::ranges::all_of(bins, [](int32_t b) {
        return b == 0;
    }));
    // Columns that brighten to the right: a horizontal gradient, the first bin. Rows that
    // brighten downwards: dx is 0, which AVM splits between the first and the last bin.
    std::vector<Sample> ramp(64);
    for (size_t i = 0; i < 64; ++i) {
        ramp[i] = static_cast<Sample>(100 + (10 * (i % 8)));
    }
    orientation_histogram(ConstPlaneView(ramp.data(), 8, 8, 8), bins);
    CHECK(bins[0] == learned_one);
    for (size_t i = 0; i < 64; ++i) {
        ramp[i] = static_cast<Sample>(100 + (10 * (i / 8)));
    }
    orientation_histogram(ConstPlaneView(ramp.data(), 8, 8, 8), bins);
    CHECK(bins[0] == learned_one / 2);
    CHECK(bins[31] == learned_one / 2);
}

// get_energy_distribution_finer of AVM's tx_search.c.
void avm_energy(
    std::span<Residual const> diff,
    int width,
    int height,
    std::span<float> hor,
    std::span<float> ver
) {
    int const w_div = width <= 8 ? 1 : 2;
    int const h_div = height <= 8 ? 1 : 2;
    int const esq_w = width / w_div;
    int const esq_h = height / h_div;
    std::array<double, 64> esq{};
    double total = 0;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            double const v = diff
                [(static_cast<size_t>(i) * static_cast<size_t>(width)) + static_cast<size_t>(j)];
            esq[(static_cast<size_t>(i / h_div) * static_cast<size_t>(esq_w))
                + static_cast<size_t>(j / w_div)] += v * v;
            total += v * v;
        }
    }
    for (int j = 0; j + 1 < esq_w; ++j) {
        double sum = 0;
        for (int i = 0; i < esq_h; ++i) {
            sum +=
                esq[(static_cast<size_t>(i) * static_cast<size_t>(esq_w)) + static_cast<size_t>(j)];
        }
        hor[static_cast<size_t>(j)] = static_cast<float>(total > 0 ? sum / total : 1.0 / esq_w);
    }
    for (int i = 0; i + 1 < esq_h; ++i) {
        double sum = 0;
        for (int j = 0; j < esq_w; ++j) {
            sum +=
                esq[(static_cast<size_t>(i) * static_cast<size_t>(esq_w)) + static_cast<size_t>(j)];
        }
        ver[static_cast<size_t>(i)] = static_cast<float>(total > 0 ? sum / total : 1.0 / esq_h);
    }
}

void test_tx_type_inputs() {
    std::mt19937 rng(3); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    constexpr std::array<int, 3> sides{4, 8, 16};
    std::array<Residual, 256> block{};
    for (int trial = 0; trial < 450; ++trial) {
        int const width = sides[static_cast<size_t>(trial) % 3];
        int const height = sides[(static_cast<size_t>(trial) / 3) % 3];
        int const range = trial % 50 == 49 ? 0 : 1 + static_cast<int>(rng() % 1023);
        for (int i = 0; i < width * height; ++i) {
            block[static_cast<size_t>(i)] = static_cast<Residual>(
                range == 0
                    ? 0
                    : static_cast<int>(rng() % static_cast<unsigned>((2 * range) + 1)) - range
            );
        }
        ConstResidualView const view(block.data(), width, width, height);
        CHECK(tx_type_net_args_valid(view));
        TxTypeNetInputs const inputs = tx_type_net_inputs(view);
        CHECK(inputs.horizontal_count == (width == 4 ? 4 : 8));
        CHECK(inputs.vertical_count == (height == 4 ? 4 : 8));
        std::array<float, 8> hor{};
        std::array<float, 8> ver{};
        avm_energy(
            std::span(block).first(static_cast<size_t>(width) * static_cast<size_t>(height)),
            width,
            height,
            hor,
            ver
        );
        for (int i = 0; i + 1 < inputs.horizontal_count; ++i) {
            auto const n = static_cast<size_t>(i);
            CHECK(std::abs((inputs.horizontal[n] / 65536.0) - double{hor[n]}) < 2.0 / 65536.0);
        }
        for (int i = 0; i + 1 < inputs.vertical_count; ++i) {
            auto const n = static_cast<size_t>(i);
            CHECK(std::abs((inputs.vertical[n] / 65536.0) - double{ver[n]}) < 2.0 / 65536.0);
        }
        int32_t const h_corr = inputs.horizontal[static_cast<size_t>(inputs.horizontal_count) - 1];
        int32_t const v_corr = inputs.vertical[static_cast<size_t>(inputs.vertical_count) - 1];
        CHECK(h_corr >= 0);
        CHECK(h_corr <= learned_one);
        CHECK(v_corr >= 0);
        CHECK(v_corr <= learned_one);
        if (range == 0) {
            // No variance: AVM's correlation is 1.
            CHECK(h_corr == learned_one);
            CHECK(v_corr == learned_one);
        }
    }
    CHECK(tx_type_net_covers(TxSize::Tx16x4));
    CHECK(!tx_type_net_covers(TxSize::Tx32x32));
}

// A block's features over random samples. The members are set in their initializers: the
// analyzer takes an assignment in the constructor of a const object for a write to it.
struct Block {
    std::vector<Sample> samples;
    DecisionPicture picture;
    BlockFeatures features;

    Block(std::mt19937& rng, BlockSize size)
        : samples(random_block(rng, block_width(size), block_height(size)))
        , picture(test_picture())
        , features(test_features(&picture, samples, size)) {}

    [[nodiscard]] static DecisionPicture test_picture() {
        DecisionPicture picture;
        picture.qindex = 150;
        picture.bit_depth = BitDepth::Ten;
        return picture;
    }

    [[nodiscard]] static BlockFeatures test_features(
        DecisionPicture const* picture,
        std::span<Sample const> samples,
        BlockSize size
    ) {
        int const width = block_width(size);
        BlockFeatures features;
        features.picture = picture;
        features.rect = {.mi_row = 0, .mi_col = 0, .size = size};
        features.luma.variance = 1600;
        features.left_joint_mode = joint_index({.mode = PredictionMode::V});
        features.above_joint_mode = joint_index({.mode = PredictionMode::D45, .angle_delta = -2});
        features.left_size = size;
        features.above_size = BlockSize::Invalid;
        features.source[0] = ConstPlaneView(samples.data(), width, width, block_height(size));
        return features;
    }
};

void test_model_features() {
    std::mt19937 rng(4); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    Block const block(rng, BlockSize::Block32x16);
    std::array<int32_t, intra_mode_mlp_inputs> intra{};
    intra_mode_mlp_features(block.features, {.inter_picture = true}, intra);
    // The corners of the block at 8x8, then the neighbours, the size, the quantizer and the
    // picture type (Nn/avm_intra_mode_mlp.hpp).
    CHECK(std::cmp_equal(intra[0], block.samples[0]));
    CHECK(std::cmp_equal(intra[63], block.samples[(14 * 32) + 28]));
    CHECK(intra[64] == 13);
    CHECK(intra[65] == 0);
    CHECK(std::cmp_equal(intra[66], to_index(PredictionMode::V)));
    CHECK(intra[67] == 0);
    CHECK(intra[68] == 32);
    CHECK(intra[69] == 16);
    CHECK(intra[70] == 102);
    CHECK(intra[71] == 1);
    std::array<int32_t, orientation_bins> bins{};
    orientation_histogram(block.features.source[0], bins);
    CHECK(std::ranges::equal(std::span(intra).subspan(72), bins));
    std::array<int32_t, intra_mode_mlp_inputs> other{};
    intra_mode_mlp_features(block.features, {.left_intra = false}, other);
    CHECK(other[66] == 13);
    CHECK(other[71] == 0);

    std::array<int32_t, partition_mlp_inputs> partition{};
    partition_mlp_features(block.features, {}, partition);
    CHECK(std::ranges::equal(std::span(partition).first(orientation_bins), bins));
    // The variance and the cost of 10-bit video in the units of 8-bit video.
    CHECK(partition[32] == log1p_q16(100));
    CHECK(std::cmp_equal(partition[33], to_index(BlockSize::Block32x16)));
    CHECK(partition[34] == 102);
    // The block has a left neighbour and none above.
    CHECK(partition[35] == 0);
    CHECK(partition[36] == 0);
    CHECK(partition[37] == 1);
    std::array<int32_t, partition_mlp_inputs> after = partition;
    partition_mlp_none_cost(16000, BitDepth::Ten, after);
    CHECK(after[35] == log1p_q16(1000));
    after[35] = partition[35];
    CHECK(after == partition);
    partition_mlp_none_cost(16000, BitDepth::Ten, after);
    std::array<int32_t, partition_mlp_inputs> whole{};
    partition_mlp_features(block.features, {.none_cost = 16000}, whole);
    CHECK(whole == after);
}

void test_scores() {
    std::expected<LearnedModels, std::string> const models = LearnedModels::load();
    CHECK(models.has_value());
    if (!models) {
        return;
    }
    LearnedScratch scratch(models->scratch_size());
    std::mt19937 rng(5); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::array<Residual, 64> residual{};
    for (Residual& r : residual) {
        r = static_cast<Residual>(static_cast<int>(rng() % 401) - 200);
    }
    ConstResidualView const view(residual.data(), 8, 8, 8);
    std::array<int32_t, tx_type_count> scores{};
    std::array<int32_t, tx_type_count> again{};
    CHECK(tx_type_scores(*models, nn_kernels_scalar, TxSize::Tx8x8, view, scratch, scores));
    CHECK(tx_type_scores(*models, nn_kernels_scalar, TxSize::Tx8x8, view, scratch, again));
    CHECK(scores == again);
    // The score of a 2-D type is the product of the scores of its two 1-D transforms.
    TxTypeNetInputs const inputs = tx_type_net_inputs(view);
    std::array<int32_t, 4> horizontal{};
    std::array<int32_t, 4> vertical{};
    models->run(AvmModel::TxType8x8Hor, nn_kernels_scalar, inputs.horizontal, scratch, horizontal);
    models->run(AvmModel::TxType8x8Ver, nn_kernels_scalar, inputs.vertical, scratch, vertical);
    constexpr auto score_one =
        static_cast<int64_t>(uint64_t{1} << static_cast<unsigned>(learned_score_bits));
    int64_t const dct = (int64_t{vertical[0]} * horizontal[0]) / score_one;
    CHECK(std::abs(scores[to_index(TxType::DctDct)] - dct) <= 1);
    int64_t const idtx = (int64_t{vertical[3]} * horizontal[3]) / score_one;
    CHECK(std::abs(scores[to_index(TxType::Idtx)] - idtx) <= 1);
    again.fill(7);
    ConstResidualView const large(residual.data(), 8, 8, 8);
    CHECK(!tx_type_scores(*models, nn_kernels_scalar, TxSize::Tx32x32, large, scratch, again));
    CHECK(again[0] == 7);

    Block const block(rng, BlockSize::Block64x64);
    std::array<int32_t, partition_mlp_inputs> features{};
    partition_mlp_features(block.features, {}, features);
    std::array<int32_t, 4> key{};
    std::array<int32_t, 4> inter{};
    models->run(AvmModel::PartitionMlpKey, nn_kernels_scalar, features, scratch, key);
    models->run(AvmModel::PartitionMlpInter, nn_kernels_scalar, features, scratch, inter);
    CHECK(key != inter);
}

} // namespace

int main() {
    test_integer_math();
    test_orientation_histogram();
    test_tx_type_inputs();
    test_model_features();
    test_scores();
    return check_result();
}
