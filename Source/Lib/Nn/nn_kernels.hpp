#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Inner loops of integer inference. A SIMD variant must give the same int32 results: the model
// loader proves that no partial sum of a layer leaves int32 (see Nn/nn_model.hpp), so integer
// addition is exact in any order and `pmaddwd`-style pairing is allowed.
//
// Data range: activations and weights are int16, and |a[i] * b[i]| summed over a call fits
// int32 for every model that loaded.

// True when `nn_dot` accepts these lengths: two vectors of the same length.
[[nodiscard]] constexpr bool nn_dot_args_valid(size_t a_length, size_t b_length) {
    return a_length == b_length;
}

// Sum of a[i] * b[i].
[[nodiscard]] int32_t nn_dot(std::span<int16_t const> a, std::span<int16_t const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

// True when `nn_conv_row` accepts these lengths: every tap of every output reads inside the
// input row, (outputs - 1) * stride + taps <= input.
[[nodiscard]] constexpr bool nn_conv_row_args_valid(
    size_t outputs,
    size_t input_length,
    size_t taps,
    int stride
) {
    return outputs > 0 && taps > 0 && stride > 0
           && ((outputs - 1) * static_cast<size_t>(stride)) + taps <= input_length;
}

// One kernel row of a convolution: acc[x] += sum over k of taps[k] * input[x * stride + k].
void nn_conv_row(
    std::span<int32_t> acc,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    int stride
) NY_PRE(nn_conv_row_args_valid(acc.size(), input.size(), taps.size(), stride));

// The AVX2 and AVX-512 variants (nn_kernels_avx2.cpp, nn_kernels_avx512.cpp): the same
// contracts and results, for every length.
namespace avx2 {

[[nodiscard]] int32_t nn_dot(std::span<int16_t const> a, std::span<int16_t const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

void nn_conv_row(
    std::span<int32_t> acc,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    int stride
) NY_PRE(nn_conv_row_args_valid(acc.size(), input.size(), taps.size(), stride));

} // namespace avx2

namespace avx512 {

[[nodiscard]] int32_t nn_dot(std::span<int16_t const> a, std::span<int16_t const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

void nn_conv_row(
    std::span<int32_t> acc,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    int stride
) NY_PRE(nn_conv_row_args_valid(acc.size(), input.size(), taps.size(), stride));

} // namespace avx512

// The inference kernels a runtime calls. `nn_kernels_scalar` is the specification; a level's
// kernels are the `nn_dot` and `nn_conv_row` entries of its `KernelTable` (`nn_kernels` in
// Kernel/kernel_table.hpp).
struct NnKernels {
    int32_t (*dot)(std::span<int16_t const> a, std::span<int16_t const> b);
    void (*conv_row)(
        std::span<int32_t> acc,
        std::span<int16_t const> input,
        std::span<int16_t const> taps,
        int stride
    );
};

inline constexpr NnKernels nn_kernels_scalar = {
    .dot = nn_dot,
    .conv_row = nn_conv_row,
};

} // namespace nyav2
