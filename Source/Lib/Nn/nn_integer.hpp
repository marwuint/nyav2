#pragma once

#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Exact integer inference: the reproducible runtime. Same input, same scores, on every machine,
// compiler and thread count. The arithmetic is specified in Nn/nn_model.hpp; the NumPy
// reference `run_integer` in tools/nn_export.py gives the same scores bit for bit.
//
// Nothing allocates: the caller owns the scratch, sized from `Model::scratch_size()`, and may
// reuse it for any number of calls. One scratch per thread.
struct IntegerScratch {
    std::span<int16_t> activations;
    std::span<int32_t> accumulators;
};

// O(patch channels): an integer model, an input of its shape, enough scratch, and one score per
// output.
[[nodiscard]] bool integer_run_args_valid(
    Model const& model,
    ModelInput const& input,
    IntegerScratch scratch,
    size_t score_count
);

// Scores, int16 with `model.output_frac_bits()` fractional bits.
void run_integer(
    Model const& model,
    NnKernels const& kernels,
    ModelInput const& input,
    IntegerScratch scratch,
    std::span<int16_t> scores
) NY_PRE(integer_run_args_valid(model, input, scratch, scores.size()));

} // namespace nyav2
