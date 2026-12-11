// The transform type networks against AVM itself: `av2_nn_predict_c` with the weights of AVM's
// tx_prune_model_weights.h gives the float scores the exporter recorded in the test vectors
// (so the exporter transcribes AVM's inference and reads AVM's weights), the embedded integer
// models follow it, and the correlation input of the networks equals AVM's
// `av2_get_horver_correlation_full_c`.

#include "Codec/learned_features.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Nn/avm_models.hpp"
#include "Nn/nn_integer.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"
#include "Nn/tensor_file.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <vector>

extern "C" {
#include "av2/encoder/ml.h"
#include "av2/encoder/tx_prune_model_weights.h"
#include "config/av2_rtcd.h"
}

namespace {

using namespace nyav2;

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t vectors[] = {
#embed "vectors/avm_models.svnt"
};

PictureTensors const* record_named(TensorFile const& file, std::string_view wanted) {
    for (PictureTensors const& record : file.records) {
        Tensor const* const name = record.find("name");
        if (name != nullptr && std::ranges::equal(name->values<uint8_t>(), wanted)) {
            return &record;
        }
    }
    return nullptr;
}

void check_network(TensorFile const& file, AvmModel which, NN_CONFIG const* config) {
    PictureTensors const* const record = record_named(file, avm_model_name(which));
    std::expected<Model, std::string> const model =
        load_model(avm_model_bytes(which), avm_model_signature(which));
    CHECK(record != nullptr && model.has_value() && config != nullptr);
    if (record == nullptr || !model || config == nullptr) {
        return;
    }
    auto const inputs = static_cast<size_t>(config->num_inputs);
    auto const outputs = static_cast<size_t>(config->num_outputs);
    CHECK(config->num_inputs == model->signature().feature_count);
    CHECK(config->num_outputs == model->signature().output_count);
    std::span<int32_t const> const features = record->find("features")->values<int32_t>();
    std::span<float const> const recorded = record->find("avm_scores")->values<float>();
    std::span<uint8_t const> const realistic = record->find("realistic")->values<uint8_t>();
    std::vector<int16_t> activations(model->scratch_size().activations());
    std::vector<int32_t> accumulators(model->scratch_size().accumulators());
    std::array<int16_t, 4> scores{};
    std::array<float, 8> input{};
    std::array<float, 4> avm{};
    double const unit = std::ldexp(1.0, -model->output_frac_bits());
    double error = 0;
    int counted = 0;
    for (size_t n = 0; n < realistic.size(); ++n) {
        std::span<int32_t const> const row = features.subspan(n * inputs, inputs);
        for (size_t i = 0; i < inputs; ++i) {
            input[i] = static_cast<float>(row[i]) / static_cast<float>(learned_one);
        }
        // prune_tx_2D asks for the reduced precision.
        av2_nn_predict_c(input.data(), config, 1, avm.data());
        for (size_t i = 0; i < outputs; ++i) {
            CHECK(std::abs(avm[i] - recorded[(n * outputs) + i]) < 1e-4F);
        }
        if (realistic[n] == 0) {
            continue;
        }
        run_integer(
            *model,
            nn_kernels_scalar,
            {.features = row, .patch = {}, .bit_depth = BitDepth::Ten},
            {.activations = activations, .accumulators = accumulators},
            std::span(scores).first(outputs)
        );
        ++counted;
        for (size_t i = 0; i < outputs; ++i) {
            error += std::abs((scores[i] * unit) - double{avm[i]});
        }
    }
    CHECK(counted > 0);
    CHECK(error < 0.02 * counted * static_cast<double>(outputs));
}

void test_networks() {
    // Clang cannot evaluate the digest at compile time. A stale embedded file after a re-export
    // fails here.
    CHECK(embedded_digest(vectors) == avm_model_vectors_digest);
    std::expected<TensorFile, std::string> const file = parse_tensor_file(vectors);
    CHECK(file.has_value());
    if (!file) {
        return;
    }
    for (size_t i = 0; i < tx_size_count; ++i) {
        auto const size = static_cast<TxSize>(i);
        std::optional<TxTypeNets> const nets = avm_tx_type_nets(size);
        // TxSize follows AVM's TX_SIZE, which indexes AVM's tables.
        CHECK(nets.has_value() == (av2_tx_type_nnconfig_map_hor[i] != nullptr));
        CHECK(nets.has_value() == (av2_tx_type_nnconfig_map_ver[i] != nullptr));
        if (nets) {
            check_network(*file, nets->horizontal, av2_tx_type_nnconfig_map_hor[i]);
            check_network(*file, nets->vertical, av2_tx_type_nnconfig_map_ver[i]);
        }
    }
}

void test_correlation() {
    std::mt19937 rng(89);
    std::array<Residual, 16 * 16> block{};
    constexpr std::array<int, 3> sides{4, 8, 16};
    double largest = 0;
    for (int trial = 0; trial < 600; ++trial) {
        int const width = sides[static_cast<size_t>(trial) % 3];
        int const height = sides[(static_cast<size_t>(trial) / 3) % 3];
        // Residuals of 10-bit video with more or less of a gradient under the noise, so the
        // correlations cover their range; every sixth block is flat in one direction.
        int const noise = 1 + static_cast<int>(rng() % 400);
        int const slope_x = static_cast<int>(rng() % 61) - 30;
        int const slope_y = static_cast<int>(rng() % 61) - 30;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int value = (slope_x * x) + (slope_y * y)
                            + (static_cast<int>(rng() % 2001) - 1000) * noise / 400;
                if (trial % 6 == 5) {
                    value = slope_y * y;
                }
                block[static_cast<size_t>((y * width) + x)] =
                    static_cast<Residual>(std::clamp(value, -1023, 1023));
            }
        }
        float horizontal = 0;
        float vertical = 0;
        av2_get_horver_correlation_full_c(
            block.data(),
            width,
            width,
            height,
            &horizontal,
            &vertical
        );
        TxTypeNetInputs const inputs =
            tx_type_net_inputs(ConstResidualView(block.data(), width, width, height));
        double const ours_h =
            inputs.horizontal[static_cast<size_t>(inputs.horizontal_count) - 1] / 65536.0;
        double const ours_v =
            inputs.vertical[static_cast<size_t>(inputs.vertical_count) - 1] / 65536.0;
        largest = std::max(
            {largest, std::abs(ours_h - double{horizontal}), std::abs(ours_v - double{vertical})}
        );
    }
    if (largest >= 1e-3) {
        std::println(stderr, "largest correlation difference {:.6f}", largest);
    }
    CHECK(largest < 1e-3);
}

} // namespace

int main() {
    test_networks();
    test_correlation();
    return check_result();
}
