// The embedded decision models of AVM (Nn/avm_models.hpp): every model loads with the signature
// of its feature set, its integer scores on recorded inputs equal the exporter's NumPy reference
// bit for bit, and they agree with AVM's float inference as tools/nn_export.py transcribes it
// (test/Nn/avm_models_oracle.cpp runs AVM's own). Regenerate the vectors with
// `tools/nn_export.py avm-models --recorded ... --write`.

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
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace nyav2;

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t vectors[] = {
#embed "vectors/avm_models.svnt"
};

std::optional<AvmModel> model_named(std::string_view name) {
    for (size_t i = 0; i < avm_model_count; ++i) {
        if (avm_model_name(static_cast<AvmModel>(i)) == name) {
            return static_cast<AvmModel>(i);
        }
    }
    return std::nullopt;
}

void test_registry() {
    for (size_t i = 0; i < avm_model_count; ++i) {
        auto const which = static_cast<AvmModel>(i);
        CHECK(!avm_model_name(which).empty());
        CHECK(model_named(avm_model_name(which)) == which);
        std::expected<Model, std::string> const model =
            load_model(avm_model_bytes(which), avm_model_signature(which));
        if (!model) {
            std::println(stderr, "{}: {}", avm_model_name(which), model.error());
        }
        CHECK(model.has_value());
        CHECK(model->numeric() == Numeric::Integer);
    }
    // A model does not load as another feature set.
    CHECK(!load_model(
               avm_model_bytes(AvmModel::TxType8x8Hor),
               avm_model_signature(AvmModel::PartitionMlpKey)
    )
               .has_value());
}

void test_tx_type_nets() {
    int covered = 0;
    for (size_t i = 0; i < tx_size_count; ++i) {
        auto const size = static_cast<TxSize>(i);
        std::optional<TxTypeNets> const nets = avm_tx_type_nets(size);
        bool const small = tx_width(size) <= 16 && tx_height(size) <= 16;
        CHECK(nets.has_value() == small);
        if (!nets) {
            continue;
        }
        ++covered;
        // A side of 4 has 4 inputs, of 8 or 16 has 8.
        CHECK(avm_model_signature(nets->horizontal).feature_count == (tx_width(size) == 4 ? 4 : 8));
        CHECK(avm_model_signature(nets->vertical).feature_count == (tx_height(size) == 4 ? 4 : 8));
        // AVM has one network for both directions of 16x16 and two for every other size.
        CHECK((nets->horizontal == nets->vertical) == (size == TxSize::Tx16x16));
    }
    CHECK(covered == 9);
}

void test_vectors() {
    // Clang cannot evaluate the digest at compile time. A stale embedded file after a re-export
    // fails here.
    CHECK(embedded_digest(vectors) == avm_model_vectors_digest);
    std::expected<TensorFile, std::string> const file = parse_tensor_file(vectors);
    CHECK(file.has_value());
    if (!file) {
        return;
    }
    // Every model but the intra mode MLP, whose vectors test/Nn/nn_runtime_test.cpp checks.
    CHECK(file->records.size() == avm_model_count - 1);
    std::vector<bool> seen(avm_model_count);
    for (PictureTensors const& record : file->records) {
        Tensor const* const name = record.find("name");
        Tensor const* const features = record.find("features");
        Tensor const* const want = record.find("int_scores");
        Tensor const* const avm = record.find("avm_scores");
        Tensor const* const realistic = record.find("realistic");
        CHECK(name != nullptr);
        CHECK(features != nullptr);
        CHECK(want != nullptr);
        CHECK(avm != nullptr);
        CHECK(realistic != nullptr);
        if (name == nullptr || features == nullptr || want == nullptr || avm == nullptr
            || realistic == nullptr) {
            continue;
        }
        std::span<uint8_t const> const letters = name->values<uint8_t>();
        std::string const text(letters.begin(), letters.end());
        std::optional<AvmModel> const which = model_named(text);
        CHECK(which.has_value());
        if (!which) {
            continue;
        }
        seen[to_index(*which)] = true;
        std::expected<Model, std::string> const model =
            load_model(avm_model_bytes(*which), avm_model_signature(*which));
        if (!model) {
            continue;
        }
        auto const inputs = static_cast<size_t>(model->signature().feature_count);
        auto const outputs = static_cast<size_t>(model->signature().output_count);
        size_t const rows = realistic->element_count();
        CHECK(features->element_count() == rows * inputs);
        CHECK(want->element_count() == rows * outputs);
        std::vector<int16_t> activations(model->scratch_size().activations());
        std::vector<int32_t> accumulators(model->scratch_size().accumulators());
        std::vector<int16_t> scores(outputs);
        double const unit = std::ldexp(1.0, -model->output_frac_bits());
        double error = 0;
        double largest = 0;
        int counted = 0;
        int same_best = 0;
        for (size_t n = 0; n < rows; ++n) {
            run_integer(
                *model,
                nn_kernels_scalar,
                {
                    .features = features->values<int32_t>().subspan(n * inputs, inputs),
                    .patch = {},
                    .bit_depth = BitDepth::Ten,
                },
                {.activations = activations, .accumulators = accumulators},
                scores
            );
            std::span<int16_t const> const expected =
                want->values<int16_t>().subspan(n * outputs, outputs);
            CHECK(std::ranges::equal(scores, expected));
            if (realistic->values<uint8_t>()[n] == 0) {
                continue;
            }
            std::span<float const> const reference =
                avm->values<float>().subspan(n * outputs, outputs);
            ++counted;
            for (size_t i = 0; i < outputs; ++i) {
                double const difference = std::abs((scores[i] * unit) - double{reference[i]});
                error += difference;
                largest = std::max(largest, difference);
            }
            same_best += std::ranges::max_element(scores) - scores.begin()
                                 == std::ranges::max_element(reference) - reference.begin()
                             ? 1
                             : 0;
        }
        // Recorded inputs: the quantised model follows AVM's float one to a few hundredths of
        // a logit and ranks the same output first.
        CHECK(counted > 0);
        if (counted > 0) {
            double const mean = error / (counted * static_cast<double>(outputs));
            if (mean >= 0.02 || largest >= 0.5 || same_best * 100 < counted * 95) {
                std::println(
                    stderr,
                    "{}: mean |error| {:.4f}, largest {:.4f}, same best {} of {}",
                    text,
                    mean,
                    largest,
                    same_best,
                    counted
                );
            }
            CHECK(mean < 0.02);
            CHECK(largest < 0.5);
            CHECK(same_best * 100 >= counted * 95);
        }
    }
    for (size_t i = 1; i < avm_model_count; ++i) {
        CHECK(seen[i]);
    }
}

} // namespace

int main() {
    test_registry();
    test_tx_type_nets();
    test_vectors();
    return check_result();
}
