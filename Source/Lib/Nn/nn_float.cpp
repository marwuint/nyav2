#include "Nn/nn_float.hpp"

#include "Nn/layer_extent.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] float real_input(int32_t x, Normalisation n, BitDepth bit_depth) {
    return (static_cast<float>(widen_input(x, n.kind, bit_depth)) * n.scale) + n.offset;
}

[[nodiscard]] float activate(float v, Layer const& layer) {
    switch (layer.activation) {
    case Activation::None:
        return v;
    case Activation::Relu:
        return std::max(v, 0.0F);
    case Activation::ClippedRelu:
        return std::clamp(v, 0.0F, layer.clip);
    }
    return v;
}

class FloatRun {
  public:
    FloatRun(
        Model const& model,
        ModelInput const& input,
        FloatScratch scratch,
        NnKernels const& kernels
    )
        : model_(model)
        , input_(input)
        , kernels_(kernels)
        , accumulators_(scratch.accumulators) {
        ScratchSize const size = model.scratch_size();
        buffers_[0] = scratch.activations.first(size.tensor);
        buffers_[1] = scratch.activations.subspan(size.tensor, size.tensor);
        padded_ = scratch.activations.subspan(2 * size.tensor, size.padded);
    }

    void run(std::span<float> scores) {
        if (model_.signature().patch_channels > 0) {
            normalise_patch(buffers_[0]);
        } else {
            normalise_features(buffers_[0].first(input_.features.size()));
        }
        for (Layer const& layer : model_.layers()) {
            std::span<float const> const in = buffers_[current_].first(layer.input.size());
            std::span<float> const out = buffers_[current_ ^ 1U].first(layer.output.size());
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
                normalise_features(buffers_[current_].subspan(in.size(), input_.features.size()));
                continue;
            }
            current_ ^= 1U;
        }
        std::ranges::copy(buffers_[current_].first(scores.size()), scores.begin());
    }

  private:
    void normalise_features(std::span<float> out) const {
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = real_input(input_.features[i], model_.normalisation()[i], input_.bit_depth);
        }
    }

    void normalise_patch(std::span<float> out) const {
        size_t const first = input_.features.size();
        size_t at = 0;
        for (size_t c = 0; c < input_.patch.size(); ++c) {
            ConstPlaneView const& view = input_.patch[c];
            Normalisation const n = model_.normalisation()[first + c];
            for (int y = 0; y < view.height; ++y) {
                std::span<Sample const> const row = view.row(y);
                for (Sample const sample : row) {
                    out[at++] = real_input(sample, n, input_.bit_depth);
                }
            }
        }
    }

    void dense(Layer const& layer, std::span<float const> in, std::span<float> out) const {
        size_t const k = in.size();
        for (size_t o = 0; o < out.size(); ++o) {
            std::span<float const> const w = layer.float_weights.subspan(o * k, k);
            out[o] = activate(layer.float_bias[o] + kernels_.dot_f32(w, in), layer);
        }
    }

    void convolve(Layer const& layer, std::span<float const> in, std::span<float> out) const {
        LayerExtent const e = layer_extent(layer);
        std::span<float const> const src = zero_padded(e, in, padded_);
        bool const depthwise = layer.kind == LayerKind::DepthwiseConv2d;
        size_t const in_per_out = depthwise ? 1 : e.channels;
        std::span<float> const acc = accumulators_.first(e.out_width);
        for (size_t co = 0; co < e.out_channels; ++co) {
            for (size_t y = 0; y < e.out_height; ++y) {
                std::ranges::fill(acc, layer.float_bias[co]);
                for (size_t i = 0; i < in_per_out; ++i) {
                    size_t const ci = depthwise ? co : i;
                    for (size_t ky = 0; ky < e.kernel_height; ++ky) {
                        size_t const row = (ci * e.padded_height) + (y * e.stride_y) + ky;
                        size_t const tap =
                            ((((co * in_per_out) + i) * e.kernel_height) + ky) * e.kernel_width;
                        std::span<float const> const line =
                            src.subspan(row * e.padded_width, e.padded_width);
                        std::span<float const> const taps =
                            layer.float_weights.subspan(tap, e.kernel_width);
                        for (size_t x = 0; x < e.out_width; ++x) {
                            for (size_t k = 0; k < e.kernel_width; ++k) {
                                acc[x] += taps[k] * line[(x * e.stride_x) + k];
                            }
                        }
                    }
                }
                std::span<float> const line =
                    out.subspan(((co * e.out_height) + y) * e.out_width, e.out_width);
                for (size_t x = 0; x < e.out_width; ++x) {
                    line[x] = activate(acc[x], layer);
                }
            }
        }
    }

    static void pool(Layer const& layer, std::span<float const> in, std::span<float> out) {
        LayerExtent const e = layer_extent(layer);
        auto const n = static_cast<float>(e.kernel_height * e.kernel_width);
        size_t at = 0;
        for (size_t c = 0; c < e.out_channels; ++c) {
            for (size_t y = 0; y < e.out_height; ++y) {
                for (size_t x = 0; x < e.out_width; ++x) {
                    float sum = 0.0F;
                    float peak = -std::numeric_limits<float>::infinity();
                    for_each_in_window(e, in, c, y, x, [&](float v) {
                        sum += v;
                        peak = std::max(peak, v);
                    });
                    out[at++] = layer.kind == LayerKind::MaxPool ? peak : sum / n;
                }
            }
        }
    }

    Model const& model_;
    ModelInput const& input_;
    NnKernels const& kernels_;
    std::array<std::span<float>, 2> buffers_;
    std::span<float> padded_;
    std::span<float> accumulators_;
    size_t current_ = 0;
};

} // namespace

bool float_run_args_valid(
    Model const& model,
    ModelInput const& input,
    FloatScratch scratch,
    size_t score_count
) {
    ScratchSize const size = model.scratch_size();
    return model.numeric() == Numeric::Float && model_input_valid(model, input)
           && scratch.activations.size() >= size.activations()
           && scratch.accumulators.size() >= size.accumulators()
           && std::cmp_equal(score_count, model.signature().output_count);
}

void run_float(
    Model const& model,
    ModelInput const& input,
    FloatScratch scratch,
    std::span<float> scores,
    NnKernels const& kernels
) {
    FloatRun(model, input, scratch, kernels).run(scores);
}

} // namespace nyav2
