#pragma once

#include "Codec/learned_features.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Nn/avm_models.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"
#include "Nn/search_models.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

// The embedded decision models (Nn/avm_models.hpp, Nn/search_models.hpp), loaded once, and their
// scores at a decision point in one fixed-point scale. Integer inference only: a policy that prunes
// by these scores is reproducible.

namespace nyav2 {

// A score is a logit with this many fractional bits, whatever the model's own scale.
inline constexpr int learned_score_bits = 10;
// One logit as a score.
inline constexpr int32_t learned_score_one =
    static_cast<int32_t>(1U << static_cast<unsigned>(learned_score_bits));

// The buffers one thread's inferences use. Nothing in a call allocates.
struct LearnedScratch {
    std::vector<int16_t> activations;
    std::vector<int32_t> accumulators;

    LearnedScratch() = default;

    explicit LearnedScratch(ScratchSize size)
        : activations(size.activations())
        , accumulators(size.accumulators()) {}

    // Grows the buffers to `size`; nothing once they hold it.
    void fit(ScratchSize size) {
        if (activations.size() < size.activations()) {
            activations.resize(size.activations());
        }
        if (accumulators.size() < size.accumulators()) {
            accumulators.resize(size.accumulators());
        }
    }
};

class LearnedModels {
  public:
    // Parses every embedded model and checks it against its feature set. The message names
    // the model that failed.
    [[nodiscard]] static std::expected<LearnedModels, std::string> load();

    [[nodiscard]] Model const& model(AvmModel which) const NY_PRE(is_valid(which)) {
        return models_[to_index(which)];
    }

    [[nodiscard]] Model const& model(SearchModel which) const NY_PRE(is_valid(which)) {
        return search_models_[to_index(which)];
    }

    // Enough scratch for any of the models.
    [[nodiscard]] ScratchSize scratch_size() const {
        return scratch_;
    }

    // The model's scores with `learned_score_bits` fractional bits.
    void run(
        AvmModel which,
        NnKernels const& kernels,
        std::span<int32_t const> features,
        LearnedScratch& scratch,
        std::span<int32_t> scores
    ) const NY_PRE(is_valid(which));

    void run(
        SearchModel which,
        NnKernels const& kernels,
        std::span<int32_t const> features,
        LearnedScratch& scratch,
        std::span<int32_t> scores
    ) const NY_PRE(is_valid(which));

  private:
    LearnedModels() = default;

    std::vector<Model> models_;
    std::vector<Model> search_models_;
    ScratchSize scratch_;
};

// AVM's score of each primary transform type of a transform block (prune_tx_2D): the score
// of its vertical 1-D transform times the score of its horizontal one, indexed by `TxType`.
// AVM takes the softmax of these; the order and the differences are what a rule needs.
// False, with `scores` untouched, for a size AVM has no networks for.
[[nodiscard]] bool tx_type_scores(
    LearnedModels const& models,
    NnKernels const& kernels,
    TxSize size,
    ConstResidualView residual,
    LearnedScratch& scratch,
    std::span<int32_t, tx_type_count> scores
) NY_PRE(is_valid(size));

// The same from inputs already worked out.
void tx_type_scores(
    LearnedModels const& models,
    NnKernels const& kernels,
    TxTypeNets nets,
    TxTypeNetInputs const& inputs,
    LearnedScratch& scratch,
    std::span<int32_t, tx_type_count> scores
);

} // namespace nyav2
