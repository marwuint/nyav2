#pragma once

#include "Common/sample.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// A decision model: its file format, and the loaded description the runtimes execute.
//
// Model file, version 1. Little-endian, no alignment, no padding beyond the fields below.
//
//   Header, 16 bytes:
//     "SVNN" | u16 version | u8 numeric (0 Integer, 1 Float, 2 External) | u8 0
//     | u32 file size | u32 FNV-1a of every byte after the header
//   Signature, what the model reads and writes:
//     char feature_set[32] (NUL-padded) | u16 feature_count | u16 patch_channels
//     | u16 patch_height | u16 patch_width | u16 output_count | u16 layer_count
//     then per feature, then per patch channel, 12 bytes:
//       u8 kind (0 Value, 1 Pixel) | u8 0[3] | f32 scale | f32 offset
//   Numeric section:
//     Integer:  i16 input_min | i16 input_max | i8 output_frac_bits | u8 0[3]
//               then per feature, then per patch channel, 16 bytes:
//                 i32 mul | u8 shift | u8 0[3] | i64 add
//     Float:    nothing
//     External: char runner[32] | u32 payload size | payload; layer_count is 0
//   Layers, each a 12-byte header:
//     u8 kind | u8 activation | u16 out_channels | u8 kernel_height | u8 kernel_width
//     | u8 stride_y | u8 stride_x | u8 pad_top | u8 pad_left | u8 pad_bottom | u8 pad_right
//   then, for Dense, Conv2d and DepthwiseConv2d:
//     Integer: i16 output_min | i16 output_max | i16 weights[n] | i32 bias[c]
//              | c x (i32 mul | u8 shift | u8 0[3])
//     Float:   f32 clip | f32 weights[n] | f32 bias[c]
//   The file ends after the last layer.
//
// Inputs. A feature is an int32 from the decision point's feature struct. A Pixel feature (and
// every patch sample) is a sample of the stream's bit depth, first brought to 12 bits:
// x' = x << (12 - bit_depth); a Value feature is x' = x. Its real value is scale * x' + offset.
// The integer runtime instead quantises x' to clamp(round_shift(x' * mul + add, shift),
// input_min, input_max), which the exporter derives from the same scale and offset.
//
// Tensors are channels x height x width, row-major. With a patch the network starts on the
// patch and one Concat appends the feature vector to the flattened tensor; without one it
// starts on the features as a C x 1 x 1 tensor. Dense flattens its input. Weights are
// [out][in] for Dense, [out][in][kh][kw] for Conv2d and [channel][kh][kw] for depthwise.
// Convolution pads with zeros; pooling does not pad.
//
// Integer arithmetic. Activations are int16, weights int16, bias and accumulators int32. A
// linear layer's output is clamp(round_shift(acc * mul, shift), output_min, output_max), with
// round_shift(v, s) = (v + 2^(s-1)) >> s on an arithmetic shift: halves round toward +infinity.
// The clamp is the activation (ReLU and clipped ReLU are a lower bound of 0). The loader rejects
// a layer whose worst case |bias| + sum |weight| * max |input| exceeds int32, so no partial sum
// can overflow in any order of summation and every implementation gives the same result.
// AvgPool is floor((2 * sum + n) / (2 * n)) over n = kernel_height * kernel_width samples.
// The scores are int16 with output_frac_bits fractional bits.

namespace nyav2 {

inline constexpr uint16_t model_format_version = 1;
inline constexpr size_t model_header_size = 16;
inline constexpr size_t model_name_size = 32;

// Limits the loader enforces, so scratch sizes and index arithmetic stay small.
inline constexpr int model_max_dimension = 8192;
inline constexpr size_t model_max_tensor_size = size_t{1} << 24U;
inline constexpr int model_max_layers = 256;
inline constexpr int model_max_inputs = 4096;

// How a model computes. Integer models are exact; float models are not reproducible across
// machines; an external model names a runner outside the library and is not run here.
enum class Numeric : uint8_t {
    Integer = 0,
    Float = 1,
    External = 2,
};

// Whether the same input gives the same scores on every machine and at every thread count.
enum class Reproducibility : uint8_t {
    Reproducible,
    NonReproducible,
};

[[nodiscard]] constexpr Reproducibility reproducibility_of(Numeric numeric) {
    return numeric == Numeric::Integer ? Reproducibility::Reproducible
                                       : Reproducibility::NonReproducible;
}

enum class LayerKind : uint8_t {
    Dense = 1,
    Conv2d = 2,
    DepthwiseConv2d = 3,
    MaxPool = 4,
    AvgPool = 5,
    Concat = 6,
};

enum class Activation : uint8_t {
    None = 0,
    Relu = 1,
    ClippedRelu = 2,
};

enum class InputKind : uint8_t {
    Value = 0,
    Pixel = 1,
};

[[nodiscard]] constexpr bool is_linear(LayerKind kind) {
    return kind == LayerKind::Dense || kind == LayerKind::Conv2d
           || kind == LayerKind::DepthwiseConv2d;
}

struct Shape {
    int channels = 0;
    int height = 0;
    int width = 0;

    [[nodiscard]] constexpr size_t size() const {
        return static_cast<size_t>(channels) * static_cast<size_t>(height)
               * static_cast<size_t>(width);
    }

    bool operator==(Shape const&) const = default;
};

// What a model reads and writes. A decision point states the signature of its feature struct,
// and loading fails when the model's differs.
struct ModelSignature {
    std::string feature_set;
    int feature_count = 0;
    int patch_channels = 0;
    int patch_height = 0;
    int patch_width = 0;
    int output_count = 0;

    bool operator==(ModelSignature const&) const = default;
};

// Real value of an input: scale * x' + offset, x' as in the file comment above.
struct Normalisation {
    InputKind kind = InputKind::Value;
    float scale = 0.0F;
    float offset = 0.0F;
};

// x' of an input: a Pixel input brought to 12 bits, a Value input as it is.
[[nodiscard]] constexpr int64_t widen_input(int32_t x, InputKind kind, BitDepth bit_depth) {
    if (kind == InputKind::Value) {
        return x;
    }
    switch (bit_depth) {
    case BitDepth::Eight:
        return int64_t{x} * 16;
    case BitDepth::Ten:
        return int64_t{x} * 4;
    case BitDepth::Twelve:
        return x;
    }
    return x;
}

// Integer quantisation of an input: clamp(round_shift(x' * mul + add, shift), min, max).
struct InputQuant {
    int32_t mul = 0;
    int64_t add = 0;
    int shift = 0;
};

// Integer rescale of one output channel: round_shift(acc * mul, shift).
struct Requant {
    int32_t mul = 0;
    int shift = 0;
};

struct Layer {
    LayerKind kind = LayerKind::Dense;
    Activation activation = Activation::None;
    int kernel_height = 0;
    int kernel_width = 0;
    int stride_y = 0;
    int stride_x = 0;
    int pad_top = 0;
    int pad_left = 0;
    int pad_bottom = 0;
    int pad_right = 0;
    Shape input;
    Shape output;

    // Integer models.
    int16_t output_min = 0;
    int16_t output_max = 0;
    std::span<int16_t const> weights;
    std::span<int32_t const> bias;
    std::span<Requant const> requant;

    // Float models. `clip` is the upper bound of ClippedRelu.
    float clip = 0.0F;
    std::span<float const> float_weights;
    std::span<float const> float_bias;
};

// Scratch a model needs, in elements. A runtime takes `activations()` int16 (integer) or float
// values and `accumulators()` int32 or float values: two tensors of the largest size, the
// largest zero-padded convolution input, and the widest convolution output row.
struct ScratchSize {
    size_t tensor = 0;
    size_t padded = 0;
    size_t row = 0;

    [[nodiscard]] constexpr size_t activations() const {
        return (2 * tensor) + padded;
    }

    [[nodiscard]] constexpr size_t accumulators() const {
        return row;
    }
};

// A validated model. Immutable once parsed; spans in its layers point into its own storage, so
// it can be moved but not copied.
class Model {
  public:
    // Parses and validates a model file. The message names the first problem found.
    [[nodiscard]] static std::expected<Model, std::string> parse(std::span<uint8_t const> bytes);

    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    Model(Model const&) = delete;
    Model& operator=(Model const&) = delete;
    ~Model() = default;

    [[nodiscard]] Numeric numeric() const {
        return numeric_;
    }

    [[nodiscard]] Reproducibility reproducibility() const {
        return reproducibility_of(numeric_);
    }

    [[nodiscard]] ModelSignature const& signature() const {
        return signature_;
    }

    // One entry per feature, then one per patch channel.
    [[nodiscard]] std::span<Normalisation const> normalisation() const {
        return normalisation_;
    }

    // Integer models: one entry per feature, then one per patch channel.
    [[nodiscard]] std::span<InputQuant const> input_quant() const {
        return input_quant_;
    }

    [[nodiscard]] int16_t input_min() const {
        return input_min_;
    }

    [[nodiscard]] int16_t input_max() const {
        return input_max_;
    }

    // Integer models: a score s stands for s / 2^output_frac_bits.
    [[nodiscard]] int output_frac_bits() const {
        return output_frac_bits_;
    }

    [[nodiscard]] std::span<Layer const> layers() const {
        return layers_;
    }

    [[nodiscard]] Shape input_shape() const;

    [[nodiscard]] ScratchSize scratch_size() const {
        return scratch_;
    }

    // External models: the runner's name and the bytes it reads. Empty otherwise.
    [[nodiscard]] std::string_view runner() const {
        return runner_;
    }

    [[nodiscard]] std::span<uint8_t const> payload() const {
        return payload_;
    }

  private:
    Model() = default;

    friend class ModelParser;

    Numeric numeric_ = Numeric::Integer;
    ModelSignature signature_;
    std::vector<Normalisation> normalisation_;
    std::vector<InputQuant> input_quant_;
    int16_t input_min_ = 0;
    int16_t input_max_ = 0;
    int output_frac_bits_ = 0;
    std::vector<Layer> layers_;
    ScratchSize scratch_;
    std::string runner_;
    std::vector<uint8_t> payload_;
    std::vector<int16_t> weights_;
    std::vector<int32_t> bias_;
    std::vector<Requant> requant_;
    std::vector<float> float_values_;
};

// Fails with a message naming both signatures when they differ.
[[nodiscard]] std::expected<void, std::string> check_signature(
    Model const& model,
    ModelSignature const& expected
);

// Parses a model and checks it against the signature of the decision point that will use it.
[[nodiscard]] std::expected<Model, std::string> load_model(
    std::span<uint8_t const> bytes,
    ModelSignature const& expected
);

[[nodiscard]] std::expected<Model, std::string> load_model_file(
    std::string const& path,
    ModelSignature const& expected
);

// What a runtime reads: the features (one per feature of the signature), the patch (one view
// per channel, each patch_width x patch_height) and the bit depth of the samples. A Pixel
// feature and every patch sample lie in [0, max_sample(bit_depth)].
struct ModelInput {
    std::span<int32_t const> features;
    std::span<ConstPlaneView const> patch;
    BitDepth bit_depth = BitDepth::Ten;
};

// O(patch channels): the input has the model's shape.
[[nodiscard]] bool model_input_valid(Model const& model, ModelInput const& input);

// Indices of the `indices.size()` largest scores, largest first; ties go to the lower index.
void top_k(std::span<int16_t const> scores, std::span<int> indices) NY_PRE(
    indices.size() <= scores.size()
);

void top_k(std::span<float const> scores, std::span<int> indices) NY_PRE(
    indices.size() <= scores.size()
);

} // namespace nyav2
