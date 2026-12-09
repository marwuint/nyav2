#pragma once

#include "Globals/contracts.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace nyav2 {

// AV2 pipelines are high-bitdepth only (as in AVM): every sample is 16 bits wide,
// whatever the stream's bit depth.
using Sample = uint16_t;

enum class BitDepth : uint8_t {
    Eight = 8,
    Ten = 10,
    Twelve = 12,
};

[[nodiscard]] constexpr int bit_count(BitDepth depth) {
    return static_cast<int>(depth);
}

[[nodiscard]] constexpr Sample max_sample(BitDepth depth) {
    return static_cast<Sample>((1U << static_cast<unsigned>(depth)) - 1U);
}

// Non-owning view of a rectangle of samples (or residuals, coefficients) with a row
// stride. This is the argument type of every pixel kernel.
template<typename T>
struct BasicPlaneView {
    T* data = nullptr;
    ptrdiff_t stride = 0;
    int width = 0;
    int height = 0;

    constexpr BasicPlaneView() = default;

    constexpr BasicPlaneView(T* data_in, ptrdiff_t stride_in, int width_in, int height_in)
        : data(data_in)
        , stride(stride_in)
        , width(width_in)
        , height(height_in) {}

    // View of mutable data converts to a view of const data.
    template<typename U>
        requires std::is_const_v<T> && std::same_as<U const, T>
    constexpr BasicPlaneView(BasicPlaneView<U> other) // NOLINT(misc-explicit-constructor)
        : data(other.data)
        , stride(other.stride)
        , width(other.width)
        , height(other.height) {}

    [[nodiscard]] constexpr std::span<T> row(int y) const NY_PRE(y >= 0 && y < height) {
        return {data + (y * stride), static_cast<size_t>(width)};
    }

    [[nodiscard]] constexpr BasicPlaneView
    subview(int x, int y, int sub_width, int sub_height) const NY_PRE(
        x >= 0 && y >= 0 && sub_width >= 0 && sub_height >= 0
    ) NY_PRE(x + sub_width <= width && y + sub_height <= height) {
        return {data + (y * stride) + x, stride, sub_width, sub_height};
    }
};

using PlaneView = BasicPlaneView<Sample>;
using ConstPlaneView = BasicPlaneView<Sample const>;

// Prediction residual, original minus prediction. AVM stores it as int16 at every bit depth;
// a residual lies in [-max_sample, max_sample].
using Residual = int16_t;
using ResidualView = BasicPlaneView<Residual>;
using ConstResidualView = BasicPlaneView<Residual const>;

// A transform coefficient, a quantized level or a dequantized value. AVM's `tran_low_t` is
// 32 bits wide in every build, so the width is fixed here and not left to `int`.
using Coeff = int32_t;

// Number of samples in a `width` by `height` block.
[[nodiscard]] constexpr size_t area(int const width, int const height) {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
}

} // namespace nyav2
