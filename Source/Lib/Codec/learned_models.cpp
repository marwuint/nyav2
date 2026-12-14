#include "Codec/learned_models.hpp"

#include "Nn/nn_integer.hpp"

#include <algorithm>
#include <format>
#include <utility>

// Shifts here are rounding shifts of products of scores, arithmetic on a signed value.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// The largest output any embedded model has.
constexpr size_t max_outputs = 16;

// round(value / 2^shift), halves toward +infinity; a negative shift multiplies.
[[nodiscard]] int64_t rescale(int64_t value, int shift) {
    if (shift <= 0) {
        return value << -shift;
    }
    return (value + (int64_t{1} << (shift - 1))) >> shift;
}

// The index of a 1-D transform among a network's four outputs: DCT, ADST, FLIPADST,
// identity, which is the order of `TxType1d`.
[[nodiscard]] size_t net_class(TxType1d type) {
    return static_cast<size_t>(type);
}

// Parses one embedded model into `models` and widens `scratch` to hold it.
[[nodiscard]] std::expected<void, std::string> add_model(
    std::span<uint8_t const> bytes,
    ModelSignature const& signature,
    std::string_view name,
    std::vector<Model>& models,
    ScratchSize& scratch
) {
    auto model = load_model(bytes, signature);
    if (!model) {
        return std::unexpected(std::format("{}: {}", name, model.error()));
    }
    if (model->numeric() != Numeric::Integer
        || std::cmp_greater(model->signature().output_count, max_outputs)) {
        return std::unexpected(std::format("{}: not an integer model of at most 16 outputs", name));
    }
    ScratchSize const size = model->scratch_size();
    scratch.tensor = std::max(scratch.tensor, size.tensor);
    scratch.padded = std::max(scratch.padded, size.padded);
    scratch.row = std::max(scratch.row, size.row);
    models.push_back(std::move(*model));
    return {};
}

void run_model(
    Model const& net,
    NnKernels const& kernels,
    std::span<int32_t const> features,
    LearnedScratch& scratch,
    std::span<int32_t> scores
) {
    std::array<int16_t, max_outputs> raw{};
    std::span<int16_t> const out = std::span(raw).first(scores.size());
    run_integer(
        net,
        kernels,
        {.features = features, .patch = {}, .bit_depth = BitDepth::Ten},
        {.activations = scratch.activations, .accumulators = scratch.accumulators},
        out
    );
    int const shift = net.output_frac_bits() - learned_score_bits;
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = static_cast<int32_t>(rescale(out[i], shift));
    }
}

} // namespace

std::expected<LearnedModels, std::string> LearnedModels::load() {
    LearnedModels out;
    out.models_.reserve(avm_model_count);
    for (size_t i = 0; i < avm_model_count; ++i) {
        auto const which = static_cast<AvmModel>(i);
        auto const added = add_model(
            avm_model_bytes(which),
            avm_model_signature(which),
            avm_model_name(which),
            out.models_,
            out.scratch_
        );
        if (!added) {
            return std::unexpected(added.error());
        }
    }
    out.search_models_.reserve(search_model_count);
    for (size_t i = 0; i < search_model_count; ++i) {
        auto const which = static_cast<SearchModel>(i);
        auto const added = add_model(
            search_model_bytes(which),
            search_model_signature(which),
            search_model_name(which),
            out.search_models_,
            out.scratch_
        );
        if (!added) {
            return std::unexpected(added.error());
        }
    }
    return out;
}

void LearnedModels::run(
    AvmModel which,
    NnKernels const& kernels,
    std::span<int32_t const> features,
    LearnedScratch& scratch,
    std::span<int32_t> scores
) const {
    run_model(model(which), kernels, features, scratch, scores);
}

void LearnedModels::run(
    SearchModel which,
    NnKernels const& kernels,
    std::span<int32_t const> features,
    LearnedScratch& scratch,
    std::span<int32_t> scores
) const {
    run_model(model(which), kernels, features, scratch, scores);
}

void tx_type_scores(
    LearnedModels const& models,
    NnKernels const& kernels,
    TxTypeNets nets,
    TxTypeNetInputs const& inputs,
    LearnedScratch& scratch,
    std::span<int32_t, tx_type_count> scores
) {
    std::array<int32_t, 4> horizontal{};
    std::array<int32_t, 4> vertical{};
    models.run(
        nets.horizontal,
        kernels,
        std::span(inputs.horizontal).first(static_cast<size_t>(inputs.horizontal_count)),
        scratch,
        horizontal
    );
    models.run(
        nets.vertical,
        kernels,
        std::span(inputs.vertical).first(static_cast<size_t>(inputs.vertical_count)),
        scratch,
        vertical
    );
    for (size_t i = 0; i < tx_type_count; ++i) {
        auto const type = static_cast<TxType>(i);
        int64_t const product = int64_t{vertical[net_class(vertical_kernel(type))]}
                                * horizontal[net_class(horizontal_kernel(type))];
        scores[i] = static_cast<int32_t>(rescale(product, learned_score_bits));
    }
}

bool tx_type_scores(
    LearnedModels const& models,
    NnKernels const& kernels,
    TxSize size,
    ConstResidualView residual,
    LearnedScratch& scratch,
    std::span<int32_t, tx_type_count> scores
) {
    std::optional<TxTypeNets> const nets = avm_tx_type_nets(size);
    if (!nets) {
        return false;
    }
    tx_type_scores(models, kernels, *nets, tx_type_net_inputs(residual), scratch, scores);
    return true;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
