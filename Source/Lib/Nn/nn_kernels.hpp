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

[[nodiscard]] constexpr bool nn_dot_args_valid(size_t a_length, size_t b_length) {
    return a_length == b_length;
}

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

// The inner loop of float inference. A float sum depends on its order, so the order is part of
// the kernel: thirty-two sums, product i fused into sum i % 32 (one rounding for the product and
// the addition), then sum j added to sum j + 16, the sixteen left folded the same way, down to
// one. Every variant gives these bits, so a float model answers alike at every level of one
// machine.
[[nodiscard]] float nn_dot_f32(std::span<float const> a, std::span<float const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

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

[[nodiscard]] float nn_dot_f32(std::span<float const> a, std::span<float const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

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

[[nodiscard]] float nn_dot_f32(std::span<float const> a, std::span<float const> b) NY_PRE(
    nn_dot_args_valid(a.size(), b.size())
);

} // namespace avx512

// The inference kernels a runtime calls. `nn_kernels_scalar` is the specification; a level's
// kernels are the `nn_` entries of its `KernelTable` (`nn_kernels` in Kernel/kernel_table.hpp).
struct NnKernels {
    int32_t (*dot)(std::span<int16_t const> a, std::span<int16_t const> b);
    void (*conv_row)(
        std::span<int32_t> acc,
        std::span<int16_t const> input,
        std::span<int16_t const> taps,
        int stride
    );
    float (*dot_f32)(std::span<float const> a, std::span<float const> b);
};

inline constexpr NnKernels nn_kernels_scalar = {
    .dot = nn_dot,
    .conv_row = nn_conv_row,
    .dot_f32 = nn_dot_f32,
};

} // namespace nyav2
