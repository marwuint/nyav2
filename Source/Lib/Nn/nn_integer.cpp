#include "Nn/nn_integer.hpp"

#include "Nn/layer_extent.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace nyav2 {

namespace {

// (v + 2^(shift-1)) >> shift on an arithmetic shift: halves round toward +infinity.
[[nodiscard]] constexpr int64_t nn_round_shift(int64_t v, int shift) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise): the arithmetic shift is the specified rounding.
    return shift == 0 ? v : (v + (int64_t{1} << (shift - 1))) >> shift;
}

[[nodiscard]] constexpr int16_t clamp16(int64_t v, int16_t lo, int16_t hi) {
    return static_cast<int16_t>(std::clamp<int64_t>(v, lo, hi));
}

[[nodiscard]] constexpr int64_t floor_div(int64_t a, int64_t b) {
    int64_t const q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

class IntegerRun {
  public:
    IntegerRun(
        Model const& model,
        NnKernels const& kernels,
        ModelInput const& input,
        IntegerScratch scratch
    )
        : model_(model)
        , kernels_(kernels)
        , input_(input)
        , accumulators_(scratch.accumulators) {
        ScratchSize const size = model.scratch_size();
        buffers_[0] = scratch.activations.first(size.tensor);
        buffers_[1] = scratch.activations.subspan(size.tensor, size.tensor);
        padded_ = scratch.activations.subspan(2 * size.tensor, size.padded);
    }

    void run(std::span<int16_t> scores) {
        if (model_.signature().patch_channels > 0) {
            quantise_patch(buffers_[0]);
        } else {
            quantise_features(buffers_[0].first(input_.features.size()));
        }
        for (Layer const& layer : model_.layers()) {
            std::span<int16_t const> const in = buffers_[current_].first(layer.input.size());
            std::span<int16_t> const out = buffers_[current_ ^ 1U].first(layer.output.size());
            switch (layer.kind) {
            case LayerKind::Dense:
                dense(layer, in, out);
                break;
            case LayerKind::Conv2d:
            case LayerKind::DepthwiseConv2d:
                convolve(layer, in, out);
                break;
            case LayerKind::MaxPool:
            case LayerKind::AvgPool:
                pool(layer, in, out);
                break;
            case LayerKind::Concat:
                // In place: the features follow the flattened tensor.
                quantise_features(buffers_[current_].subspan(in.size(), input_.features.size()));
                continue;
            }
            current_ ^= 1U;
        }
        std::ranges::copy(buffers_[current_].first(scores.size()), scores.begin());
    }

  private:
    [[nodiscard]] int16_t quantise(int64_t x, InputQuant q) const {
        return clamp16(
            nn_round_shift((x * q.mul) + q.add, q.shift),
            model_.input_min(),
            model_.input_max()
        );
    }

    void quantise_features(std::span<int16_t> out) const {
        std::span<Normalisation const> const norm = model_.normalisation();
        std::span<InputQuant const> const quant = model_.input_quant();
        for (size_t i = 0; i < out.size(); ++i) {
            int64_t const x = widen_input(input_.features[i], norm[i].kind, input_.bit_depth);
            out[i] = quantise(x, quant[i]);
        }
    }

    void quantise_patch(std::span<int16_t> out) const {
        size_t const first = input_.features.size();
        size_t at = 0;
        for (size_t c = 0; c < input_.patch.size(); ++c) {
            ConstPlaneView const& view = input_.patch[c];
            InputKind const kind = model_.normalisation()[first + c].kind;
            InputQuant const q = model_.input_quant()[first + c];
            for (int y = 0; y < view.height; ++y) {
                std::span<Sample const> const row = view.row(y);
                for (Sample const sample : row) {
                    out[at++] = quantise(widen_input(sample, kind, input_.bit_depth), q);
                }
            }
        }
    }

    [[nodiscard]] static int16_t requantise(int32_t acc, Layer const& layer, size_t channel) {
        Requant const r = layer.requant[channel];
        return clamp16(
            nn_round_shift(int64_t{acc} * r.mul, r.shift),
            layer.output_min,
            layer.output_max
        );
    }

    void dense(Layer const& layer, std::span<int16_t const> in, std::span<int16_t> out) const {
        size_t const k = in.size();
        for (size_t o = 0; o < out.size(); ++o) {
            int32_t const acc = layer.bias[o] + kernels_.dot(in, layer.weights.subspan(o * k, k));
            out[o] = requantise(acc, layer, o);
        }
    }

    void convolve(Layer const& layer, std::span<int16_t const> in, std::span<int16_t> out) const {
        LayerExtent const e = layer_extent(layer);
        std::span<int16_t const> const src = zero_padded(e, in, padded_);
        bool const depthwise = layer.kind == LayerKind::DepthwiseConv2d;
        size_t const in_per_out = depthwise ? 1 : e.channels;
        std::span<int32_t> const acc = accumulators_.first(e.out_width);
        for (size_t co = 0; co < e.out_channels; ++co) {
            for (size_t y = 0; y < e.out_height; ++y) {
                std::ranges::fill(acc, layer.bias[co]);
                for (size_t i = 0; i < in_per_out; ++i) {
                    size_t const ci = depthwise ? co : i;
                    for (size_t ky = 0; ky < e.kernel_height; ++ky) {
                        size_t const row = (ci * e.padded_height) + (y * e.stride_y) + ky;
                        size_t const tap =
                            ((((co * in_per_out) + i) * e.kernel_height) + ky) * e.kernel_width;
                        kernels_.conv_row(
                            acc,
                            src.subspan(row * e.padded_width, e.padded_width),
                            layer.weights.subspan(tap, e.kernel_width),
                            layer.stride_x
                        );
                    }
                }
                std::span<int16_t> const line =
                    out.subspan(((co * e.out_height) + y) * e.out_width, e.out_width);
                for (size_t x = 0; x < e.out_width; ++x) {
                    line[x] = requantise(acc[x], layer, co);
                }
            }
        }
    }

    static void pool(Layer const& layer, std::span<int16_t const> in, std::span<int16_t> out) {
        LayerExtent const e = layer_extent(layer);
        auto const n = static_cast<int64_t>(e.kernel_height * e.kernel_width);
        size_t at = 0;
        for (size_t c = 0; c < e.out_channels; ++c) {
            for (size_t y = 0; y < e.out_height; ++y) {
                for (size_t x = 0; x < e.out_width; ++x) {
                    int64_t sum = 0;
                    int16_t peak = std::numeric_limits<int16_t>::min();
                    for_each_in_window(e, in, c, y, x, [&](int16_t v) {
                        sum += v;
                        peak = std::max(peak, v);
                    });
                    out[at++] = layer.kind == LayerKind::MaxPool
                                    ? peak
                                    : static_cast<int16_t>(floor_div((2 * sum) + n, 2 * n));
                }
            }
        }
    }

    Model const& model_;
    NnKernels const& kernels_;
    ModelInput const& input_;
    std::array<std::span<int16_t>, 2> buffers_;
    std::span<int16_t> padded_;
    std::span<int32_t> accumulators_;
    size_t current_ = 0;
};

} // namespace

bool integer_run_args_valid(
    Model const& model,
    ModelInput const& input,
    IntegerScratch scratch,
    size_t score_count
) {
    ScratchSize const size = model.scratch_size();
    return model.numeric() == Numeric::Integer && model_input_valid(model, input)
           && scratch.activations.size() >= size.activations()
           && scratch.accumulators.size() >= size.accumulators()
           && std::cmp_equal(score_count, model.signature().output_count);
}

void run_integer(
    Model const& model,
    NnKernels const& kernels,
    ModelInput const& input,
    IntegerScratch scratch,
    std::span<int16_t> scores
) {
    IntegerRun(model, kernels, input, scratch).run(scores);
}

} // namespace nyav2
