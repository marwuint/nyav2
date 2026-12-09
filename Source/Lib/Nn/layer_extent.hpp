#pragma once

#include "Nn/nn_model.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace nyav2 {

// The sizes of a layer as size_t, for the index arithmetic both runtimes share.
struct LayerExtent {
    size_t channels = 0;
    size_t height = 0;
    size_t width = 0;
    size_t padded_height = 0;
    size_t padded_width = 0;
    size_t pad_top = 0;
    size_t pad_left = 0;
    size_t out_channels = 0;
    size_t out_height = 0;
    size_t out_width = 0;
    size_t kernel_height = 0;
    size_t kernel_width = 0;
    size_t stride_y = 0;
    size_t stride_x = 0;
    bool padded = false;
};

[[nodiscard]] constexpr LayerExtent layer_extent(Layer const& layer) {
    auto const size = [](int v) {
        return static_cast<size_t>(v);
    };
    return {
        .channels = size(layer.input.channels),
        .height = size(layer.input.height),
        .width = size(layer.input.width),
        .padded_height = size(layer.input.height) + size(layer.pad_top) + size(layer.pad_bottom),
        .padded_width = size(layer.input.width) + size(layer.pad_left) + size(layer.pad_right),
        .pad_top = size(layer.pad_top),
        .pad_left = size(layer.pad_left),
        .out_channels = size(layer.output.channels),
        .out_height = size(layer.output.height),
        .out_width = size(layer.output.width),
        .kernel_height = size(layer.kernel_height),
        .kernel_width = size(layer.kernel_width),
        .stride_y = size(layer.stride_y),
        .stride_x = size(layer.stride_x),
        .padded = layer.pad_top != 0 || layer.pad_left != 0 || layer.pad_bottom != 0
                  || layer.pad_right != 0,
    };
}

// The input with its zero border, written into `scratch`; the input itself when the layer does
// not pad.
template<typename T>
[[nodiscard]] std::span<T const> zero_padded(
    LayerExtent const& e,
    std::span<T const> in,
    std::span<T> scratch
) {
    if (!e.padded) {
        return in;
    }
    std::span<T> const out = scratch.first(e.channels * e.padded_height * e.padded_width);
    std::ranges::fill(out, T{});
    for (size_t c = 0; c < e.channels; ++c) {
        for (size_t y = 0; y < e.height; ++y) {
            size_t const to =
                (((c * e.padded_height) + y + e.pad_top) * e.padded_width) + e.pad_left;
            std::ranges::copy(
                in.subspan(((c * e.height) + y) * e.width, e.width),
                out.subspan(to).begin()
            );
        }
    }
    return out;
}

// Calls `visit(value)` for each input value under the pooling window of output (c, y, x).
template<typename T, typename Visit>
void for_each_in_window(
    LayerExtent const& e,
    std::span<T const> in,
    size_t c,
    size_t y,
    size_t x,
    Visit&& visit
) {
    for (size_t ky = 0; ky < e.kernel_height; ++ky) {
        size_t const row = (((c * e.height) + (y * e.stride_y) + ky) * e.width) + (x * e.stride_x);
        for (T const v : in.subspan(row, e.kernel_width)) {
            visit(v);
        }
    }
}

} // namespace nyav2
