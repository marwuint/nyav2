#pragma once

#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"

#include <cstddef>
#include <span>

namespace nyav2 {

// Float inference of a float model: the same layers as the integer runtime in float32 on the CPU.
// Not reproducible: rounding can differ between compilers, flags and machines, so a policy built
// on it reports `Reproducibility::NonReproducible`. Its scores are real values, never mixed with
// the fixed-point scores of `run_integer`: each runtime takes only its own kind of model.
//
// Nothing allocates; the caller owns the scratch, sized from `Model::scratch_size()`.
struct FloatScratch {
    std::span<float> activations;
    std::span<float> accumulators;
};

// O(patch channels): a float model, an input of its shape, enough scratch, one score per output.
[[nodiscard]] bool float_run_args_valid(
    Model const& model,
    ModelInput const& input,
    FloatScratch scratch,
    size_t score_count
);

// `kernels` are the inner loops: a level's (`nn_kernels` in Kernel/kernel_table.hpp) for speed.
void run_float(
    Model const& model,
    ModelInput const& input,
    FloatScratch scratch,
    std::span<float> scores,
    NnKernels const& kernels = nn_kernels_scalar
) NY_PRE(float_run_args_valid(model, input, scratch, scores.size()));

} // namespace nyav2
