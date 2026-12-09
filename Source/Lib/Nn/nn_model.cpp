#include "Nn/nn_model.hpp"

#include "Nn/byte_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <memory>
#include <utility>

namespace nyav2 {

namespace {

using Status = std::expected<void, std::string>;

// Bounds that keep x' * mul + add + 2^(shift-1) inside int64 for any int32 x'.
constexpr int64_t max_input_mul = int64_t{1073741824}; // 2^30
constexpr int64_t max_input_add = int64_t{2305843009213693952}; // 2^61

constexpr std::array<uint8_t, 4> model_magic = {'S', 'V', 'N', 'N'};

[[nodiscard]] std::string describe(Shape s) {
    return std::format("{}x{}x{}", s.channels, s.height, s.width);
}

[[nodiscard]] std::string_view layer_name(LayerKind kind) {
    switch (kind) {
    case LayerKind::Dense:
        return "dense";
    case LayerKind::Conv2d:
        return "conv2d";
    case LayerKind::DepthwiseConv2d:
        return "depthwise conv2d";
    case LayerKind::MaxPool:
        return "max pool";
    case LayerKind::AvgPool:
        return "average pool";
    case LayerKind::Concat:
        return "concat";
    }
    return "unknown";
}

} // namespace

class ModelParser {
  private:
    // Range of the int16 values a tensor can hold in an integer model.
    struct ValueRange {
        int32_t min = 0;
        int32_t max = 0;

        [[nodiscard]] int64_t magnitude() const {
            return std::max(-int64_t{min}, int64_t{max});
        }
    };

    // Where a layer's values sit in the model's storage until the storage stops growing.
    struct LayerOffsets {
        size_t weights = 0;
        size_t weight_count = 0;
        size_t per_channel = 0;
        size_t bias = 0;
        size_t requant = 0;
        size_t float_weights = 0;
        size_t float_bias = 0;
        size_t channels = 0;
    };

  public:
    explicit ModelParser(std::span<uint8_t const> bytes)
        : bytes_(bytes)
        , reader_(bytes) {}

    std::expected<Model, std::string> run() {
        if (Status const status = header(); !status) {
            return parse_error(status.error());
        }
        if (Status const status = signature(); !status) {
            return parse_error(status.error());
        }
        if (Status const status = numeric_section(); !status) {
            return parse_error(status.error());
        }
        if (model_.numeric_ != Numeric::External) {
            if (Status const status = layers(); !status) {
                return parse_error(status.error());
            }
        }
        if (!reader_.ok()) {
            return parse_error("model file ends inside a field");
        }
        if (reader_.remaining() != 0) {
            return parse_error(std::format("{} bytes after the last layer", reader_.remaining()));
        }
        bind_spans();
        return std::move(model_);
    }

  private:
    Status header() {
        if (bytes_.size() < model_header_size) {
            return parse_error(
                std::format("model file is {} bytes, shorter than its header", bytes_.size())
            );
        }
        std::span<uint8_t const> const magic = reader_.bytes(4);
        if (!std::ranges::equal(magic, model_magic)) {
            return parse_error("not a model file: the magic is not SVNN");
        }
        auto const version = reader_.read<uint16_t>();
        if (version != model_format_version) {
            return parse_error(
                std::format(
                    "model format version {}; this build reads version {}",
                    version,
                    model_format_version
                )
            );
        }
        auto const numeric = reader_.read<uint8_t>();
        if (numeric > 2) {
            return parse_error(std::format("unknown numeric kind {}", numeric));
        }
        model_.numeric_ = static_cast<Numeric>(numeric);
        reader_.skip(1);
        auto const size = reader_.read<uint32_t>();
        auto const checksum = reader_.read<uint32_t>();
        if (size != bytes_.size()) {
            return parse_error(
                std::format("model file is {} bytes, its header says {}", bytes_.size(), size)
            );
        }
        if (fnv1a(bytes_.subspan(model_header_size)) != checksum) {
            return parse_error("model file checksum does not match: the file is corrupt");
        }
        return {};
    }

    Status signature() {
        ModelSignature& s = model_.signature_;
        if (!reader_.name(model_name_size, s.feature_set)) {
            return parse_error("feature set name is not NUL-terminated printable ASCII");
        }
        s.feature_count = reader_.read<uint16_t>();
        s.patch_channels = reader_.read<uint16_t>();
        s.patch_height = reader_.read<uint16_t>();
        s.patch_width = reader_.read<uint16_t>();
        s.output_count = reader_.read<uint16_t>();
        layer_count_ = reader_.read<uint16_t>();
        if (!reader_.ok()) {
            return parse_error("model file ends inside the signature");
        }
        if (s.feature_count > model_max_inputs || s.patch_channels > model_max_inputs) {
            return parse_error(std::format("more than {} inputs", model_max_inputs));
        }
        bool const has_patch = s.patch_channels > 0;
        if (has_patch != (s.patch_height > 0) || has_patch != (s.patch_width > 0)) {
            return parse_error(
                std::format(
                    "patch {}x{}x{} has some dimensions zero and some not",
                    s.patch_channels,
                    s.patch_height,
                    s.patch_width
                )
            );
        }
        if (s.patch_height > model_max_dimension || s.patch_width > model_max_dimension) {
            return parse_error(std::format("patch larger than {}", model_max_dimension));
        }
        if (!has_patch && s.feature_count == 0) {
            return parse_error("model reads no features and no patch");
        }
        if (s.output_count == 0) {
            return parse_error("model has no outputs");
        }
        if (layer_count_ > model_max_layers) {
            return parse_error(
                std::format("{} layers; at most {}", layer_count_, model_max_layers)
            );
        }
        return normalisation();
    }

    Status normalisation() {
        int const inputs = model_.signature_.feature_count + model_.signature_.patch_channels;
        for (int i = 0; i < inputs; ++i) {
            auto const kind = reader_.read<uint8_t>();
            reader_.skip(3);
            Normalisation n;
            n.scale = reader_.read<float>();
            n.offset = reader_.read<float>();
            if (kind > 1) {
                return parse_error(std::format("input {} has unknown kind {}", i, kind));
            }
            n.kind = static_cast<InputKind>(kind);
            if (!std::isfinite(n.scale) || !std::isfinite(n.offset)) {
                return parse_error(
                    std::format("input {} has a scale or offset that is not finite", i)
                );
            }
            model_.normalisation_.push_back(n);
        }
        return {};
    }

    Status numeric_section() {
        if (model_.numeric_ == Numeric::Integer) {
            return integer_inputs();
        }
        if (model_.numeric_ == Numeric::External) {
            if (!reader_.name(model_name_size, model_.runner_) || model_.runner_.empty()) {
                return parse_error("external runner name is empty or not NUL-terminated ASCII");
            }
            auto const size = reader_.read<uint32_t>();
            std::span<uint8_t const> const payload = reader_.bytes(size);
            if (!reader_.ok()) {
                return parse_error("model file ends inside the external payload");
            }
            model_.payload_.assign(payload.begin(), payload.end());
            if (layer_count_ != 0) {
                return parse_error("an external model lists layers");
            }
        }
        return {};
    }

    Status integer_inputs() {
        model_.input_min_ = reader_.read<int16_t>();
        model_.input_max_ = reader_.read<int16_t>();
        int const frac_bits = reader_.read<uint8_t>();
        model_.output_frac_bits_ = frac_bits >= 128 ? frac_bits - 256 : frac_bits;
        reader_.skip(3);
        if (model_.input_min_ > model_.input_max_) {
            return parse_error("input range is empty");
        }
        if (model_.output_frac_bits_ < -15 || model_.output_frac_bits_ > 30) {
            return parse_error(
                std::format("output_frac_bits {} outside [-15, 30]", model_.output_frac_bits_)
            );
        }
        size_t const inputs = model_.normalisation_.size();
        for (size_t i = 0; i < inputs; ++i) {
            InputQuant q;
            q.mul = reader_.read<int32_t>();
            q.shift = reader_.read<uint8_t>();
            reader_.skip(3);
            q.add = reader_.read<int64_t>();
            // |x'| < 2^31 and these bounds keep x' * mul + add + 2^(shift-1) inside int64.
            if (q.shift > 61 || q.mul < -max_input_mul || q.mul > max_input_mul
                || q.add < -max_input_add || q.add > max_input_add) {
                return parse_error(
                    std::format(
                        "input {} quantisation (mul {}, add {}, shift {}) out of range",
                        i,
                        q.mul,
                        q.add,
                        q.shift
                    )
                );
            }
            model_.input_quant_.push_back(q);
        }
        return {};
    }

    Status layers() {
        ModelSignature const& s = model_.signature_;
        bool const has_patch = s.patch_channels > 0;
        Shape shape = model_.input_shape();
        range_ = {.min = model_.input_min_, .max = model_.input_max_};
        note_tensor(shape);
        int concats = 0;
        for (int i = 0; i < layer_count_; ++i) {
            Layer layer;
            if (Status const status = layer_header(i, shape, layer); !status) {
                return status;
            }
            if (layer.kind == LayerKind::Concat) {
                ++concats;
                if (!has_patch || s.feature_count == 0) {
                    return parse_error(
                        std::format("layer {}: concat needs both a patch and features", i)
                    );
                }
                range_.min = std::min<int32_t>(range_.min, model_.input_min_);
                range_.max = std::max<int32_t>(range_.max, model_.input_max_);
            }
            if (is_linear(layer.kind)) {
                if (Status const status = linear_payload(i, layer); !status) {
                    return status;
                }
            }
            offsets_.push_back(pending_);
            pending_ = {};
            shape = layer.output;
            note_tensor(shape);
            model_.layers_.push_back(layer);
        }
        if (has_patch && s.feature_count > 0 && concats != 1) {
            return parse_error(
                std::format("a model with a patch and features needs one concat, not {}", concats)
            );
        }
        if (shape.size() != static_cast<size_t>(s.output_count)) {
            return parse_error(
                std::format(
                    "the last layer gives {} values ({}); the signature says {} outputs",
                    shape.size(),
                    describe(shape),
                    s.output_count
                )
            );
        }
        model_.scratch_.tensor = max_tensor_;
        model_.scratch_.padded = max_padded_;
        return {};
    }

    void note_tensor(Shape shape) {
        max_tensor_ = std::max(max_tensor_, shape.size());
    }

    Status layer_header(int index, Shape in, Layer& layer) {
        auto const kind = reader_.read<uint8_t>();
        auto const activation = reader_.read<uint8_t>();
        int const out_channels = reader_.read<uint16_t>();
        layer.kernel_height = reader_.read<uint8_t>();
        layer.kernel_width = reader_.read<uint8_t>();
        layer.stride_y = reader_.read<uint8_t>();
        layer.stride_x = reader_.read<uint8_t>();
        layer.pad_top = reader_.read<uint8_t>();
        layer.pad_left = reader_.read<uint8_t>();
        layer.pad_bottom = reader_.read<uint8_t>();
        layer.pad_right = reader_.read<uint8_t>();
        if (!reader_.ok()) {
            return parse_error(std::format("layer {}: model file ends inside its header", index));
        }
        if (kind < 1 || kind > 6) {
            return parse_error(std::format("layer {}: unknown kind {}", index, kind));
        }
        if (activation > 2) {
            return parse_error(std::format("layer {}: unknown activation {}", index, activation));
        }
        layer.kind = static_cast<LayerKind>(kind);
        layer.activation = static_cast<Activation>(activation);
        layer.input = in;
        std::string const where = std::format("layer {} ({})", index, layer_name(layer.kind));
        if (!is_linear(layer.kind) && layer.activation != Activation::None) {
            return parse_error(
                std::format("{}: only dense and convolution layers have an activation", where)
            );
        }
        if (Status const status = geometry(where, out_channels, layer); !status) {
            return status;
        }
        if (layer.output.channels > model_max_inputs
            || layer.output.size() > model_max_tensor_size) {
            return parse_error(
                std::format("{}: output {} too large", where, describe(layer.output))
            );
        }
        return {};
    }

    Status geometry(std::string const& where, int out_channels, Layer& layer) {
        Shape const in = layer.input;
        bool const pooled = layer.kind == LayerKind::MaxPool || layer.kind == LayerKind::AvgPool;
        bool const windowed =
            pooled || layer.kind == LayerKind::Conv2d || layer.kind == LayerKind::DepthwiseConv2d;
        bool const padded = layer.pad_top != 0 || layer.pad_left != 0 || layer.pad_bottom != 0
                            || layer.pad_right != 0;
        bool const has_window = layer.kernel_height != 0 || layer.kernel_width != 0
                                || layer.stride_y != 0 || layer.stride_x != 0;
        if (!windowed) {
            if (has_window || padded) {
                return parse_error(
                    std::format("{}: kernel, stride and padding must be zero", where)
                );
            }
            if (layer.kind == LayerKind::Dense) {
                if (out_channels == 0) {
                    return parse_error(std::format("{}: no outputs", where));
                }
                layer.output = {.channels = out_channels, .height = 1, .width = 1};
            } else {
                if (out_channels != 0) {
                    return parse_error(std::format("{}: out_channels must be zero", where));
                }
                auto const total = in.size() + static_cast<size_t>(model_.signature_.feature_count);
                layer.output = {
                    .channels = static_cast<int>(std::min(total, model_max_tensor_size + 1)),
                    .height = 1,
                    .width = 1,
                };
            }
            return {};
        }
        if (layer.kernel_height == 0 || layer.kernel_width == 0 || layer.stride_y == 0
            || layer.stride_x == 0) {
            return parse_error(std::format("{}: kernel and stride must be at least 1", where));
        }
        if (pooled && (padded || out_channels != 0)) {
            return parse_error(
                std::format("{}: pooling has no padding and no out_channels", where)
            );
        }
        if (layer.pad_top >= layer.kernel_height || layer.pad_bottom >= layer.kernel_height
            || layer.pad_left >= layer.kernel_width || layer.pad_right >= layer.kernel_width) {
            return parse_error(std::format("{}: padding must be smaller than the kernel", where));
        }
        int const height = in.height + layer.pad_top + layer.pad_bottom;
        int const width = in.width + layer.pad_left + layer.pad_right;
        if (height < layer.kernel_height || width < layer.kernel_width) {
            return parse_error(
                std::format(
                    "{}: kernel {}x{} larger than its padded input {}",
                    where,
                    layer.kernel_height,
                    layer.kernel_width,
                    describe(in)
                )
            );
        }
        int channels = in.channels;
        if (layer.kind == LayerKind::Conv2d) {
            channels = out_channels;
        }
        if (layer.kind == LayerKind::DepthwiseConv2d && out_channels != in.channels) {
            return parse_error(
                std::format(
                    "{}: {} out_channels for {} input channels",
                    where,
                    out_channels,
                    in.channels
                )
            );
        }
        if (channels == 0) {
            return parse_error(std::format("{}: no outputs", where));
        }
        layer.output = {
            .channels = channels,
            .height = ((height - layer.kernel_height) / layer.stride_y) + 1,
            .width = ((width - layer.kernel_width) / layer.stride_x) + 1,
        };
        if (!pooled) {
            if (padded) {
                max_padded_ = std::max(
                    max_padded_,
                    Shape{.channels = in.channels, .height = height, .width = width}.size()
                );
            }
            model_.scratch_.row =
                std::max(model_.scratch_.row, static_cast<size_t>(layer.output.width));
        }
        return {};
    }

    [[nodiscard]] static size_t weight_count(Layer const& layer) {
        auto const taps =
            static_cast<size_t>(layer.kernel_height) * static_cast<size_t>(layer.kernel_width);
        auto const out = static_cast<size_t>(layer.output.channels);
        switch (layer.kind) {
        case LayerKind::Dense:
            return out * layer.input.size();
        case LayerKind::Conv2d:
            return out * static_cast<size_t>(layer.input.channels) * taps;
        case LayerKind::DepthwiseConv2d:
            return out * taps;
        default:
            return 0;
        }
    }

    Status linear_payload(int index, Layer& layer) {
        std::string const where = std::format("layer {} ({})", index, layer_name(layer.kind));
        size_t const count = weight_count(layer);
        if (count > reader_.remaining()) {
            return parse_error(
                std::format("{}: model file ends inside its {} weights", where, count)
            );
        }
        pending_.weight_count = count;
        pending_.per_channel = count / static_cast<size_t>(layer.output.channels);
        pending_.channels = static_cast<size_t>(layer.output.channels);
        if (model_.numeric_ == Numeric::Float) {
            return float_payload(where, layer);
        }
        return integer_payload(where, layer);
    }

    Status float_payload(std::string const& where, Layer& layer) {
        layer.clip = reader_.read<float>();
        if (layer.activation == Activation::ClippedRelu
                ? (layer.clip <= 0.0F || !std::isfinite(layer.clip))
                : layer.clip != 0.0F) {
            return parse_error(
                std::format("{}: clip {} does not suit the activation", where, layer.clip)
            );
        }
        pending_.float_weights = model_.float_values_.size();
        for (size_t i = 0; i < pending_.weight_count + pending_.channels; ++i) {
            if (i == pending_.weight_count) {
                pending_.float_bias = model_.float_values_.size();
            }
            auto const value = reader_.read<float>();
            if (!std::isfinite(value)) {
                return parse_error(std::format("{}: weight or bias {} is not finite", where, i));
            }
            model_.float_values_.push_back(value);
        }
        if (!reader_.ok()) {
            return parse_error(std::format("{}: model file ends inside its weights", where));
        }
        return {};
    }

    Status integer_payload(std::string const& where, Layer& layer) {
        layer.output_min = reader_.read<int16_t>();
        layer.output_max = reader_.read<int16_t>();
        if (layer.output_min > layer.output_max) {
            return parse_error(std::format("{}: output range is empty", where));
        }
        if (layer.activation != Activation::None && layer.output_min < 0) {
            return parse_error(std::format("{}: a ReLU output range starts below zero", where));
        }
        pending_.weights = model_.weights_.size();
        for (size_t i = 0; i < pending_.weight_count; ++i) {
            model_.weights_.push_back(reader_.read<int16_t>());
        }
        pending_.bias = model_.bias_.size();
        for (size_t i = 0; i < pending_.channels; ++i) {
            model_.bias_.push_back(reader_.read<int32_t>());
        }
        pending_.requant = model_.requant_.size();
        for (size_t c = 0; c < pending_.channels; ++c) {
            Requant r;
            r.mul = reader_.read<int32_t>();
            r.shift = reader_.read<uint8_t>();
            reader_.skip(3);
            // |acc| < 2^31 and mul < 2^31 keep acc * mul + 2^(shift-1) inside int64.
            if (r.mul < 0 || r.shift > 62) {
                return parse_error(
                    std::format(
                        "{}: channel {} rescale (mul {}, shift {}) out of range",
                        where,
                        c,
                        r.mul,
                        r.shift
                    )
                );
            }
            model_.requant_.push_back(r);
        }
        if (!reader_.ok()) {
            return parse_error(std::format("{}: model file ends inside its weights", where));
        }
        if (Status const status = check_overflow(where); !status) {
            return status;
        }
        range_ = {.min = layer.output_min, .max = layer.output_max};
        return {};
    }

    // Every partial sum of every output is bounded by |bias| + sum |w| * max |input|, so when
    // that fits int32 no order of summation overflows.
    Status check_overflow(std::string const& where) const {
        size_t const per_channel = pending_.per_channel;
        int64_t const magnitude = range_.magnitude();
        for (size_t c = 0; c < pending_.channels; ++c) {
            int64_t sum = 0;
            for (size_t i = 0; i < per_channel; ++i) {
                sum += std::abs(int64_t{model_.weights_[pending_.weights + (c * per_channel) + i]});
            }
            int64_t const bound =
                std::abs(int64_t{model_.bias_[pending_.bias + c]}) + (sum * magnitude);
            if (bound > std::numeric_limits<int32_t>::max()) {
                return parse_error(
                    std::format(
                        "{}: channel {} can overflow int32 (worst case {}, input range [{}, {}])",
                        where,
                        c,
                        bound,
                        range_.min,
                        range_.max
                    )
                );
            }
        }
        return {};
    }

    void bind_spans() {
        for (size_t i = 0; i < model_.layers_.size(); ++i) {
            Layer& layer = model_.layers_[i];
            LayerOffsets const& o = offsets_[i];
            if (!is_linear(layer.kind)) {
                continue;
            }
            if (model_.numeric_ == Numeric::Integer) {
                layer.weights =
                    std::span<int16_t const>(model_.weights_).subspan(o.weights, o.weight_count);
                layer.bias = std::span<int32_t const>(model_.bias_).subspan(o.bias, o.channels);
                layer.requant =
                    std::span<Requant const>(model_.requant_).subspan(o.requant, o.channels);
            } else {
                std::span<float const> const values(model_.float_values_);
                layer.float_weights = values.subspan(o.float_weights, o.weight_count);
                layer.float_bias = values.subspan(o.float_bias, o.channels);
            }
        }
    }

    std::span<uint8_t const> bytes_;
    ByteReader reader_;
    Model model_;
    int layer_count_ = 0;
    ValueRange range_;
    LayerOffsets pending_;
    std::vector<LayerOffsets> offsets_;
    size_t max_tensor_ = 0;
    size_t max_padded_ = 0;
};

std::expected<Model, std::string> Model::parse(std::span<uint8_t const> bytes) {
    return ModelParser(bytes).run();
}

Shape Model::input_shape() const {
    if (signature_.patch_channels > 0) {
        return {
            .channels = signature_.patch_channels,
            .height = signature_.patch_height,
            .width = signature_.patch_width,
        };
    }
    return {.channels = signature_.feature_count, .height = 1, .width = 1};
}

namespace {

[[nodiscard]] std::string describe(ModelSignature const& s) {
    return std::format(
        "feature set '{}' with {} features, a {}x{}x{} patch and {} outputs",
        s.feature_set,
        s.feature_count,
        s.patch_channels,
        s.patch_height,
        s.patch_width,
        s.output_count
    );
}

} // namespace

std::expected<void, std::string> check_signature(
    Model const& model,
    ModelSignature const& expected
) {
    if (model.signature() != expected) {
        return parse_error(
            std::format(
                "model reads {}; the decision point provides {}",
                describe(model.signature()),
                describe(expected)
            )
        );
    }
    return {};
}

std::expected<Model, std::string> load_model(
    std::span<uint8_t const> bytes,
    ModelSignature const& expected
) {
    std::expected<Model, std::string> model = Model::parse(bytes);
    if (!model) {
        return model;
    }
    if (std::expected<void, std::string> const checked = check_signature(*model, expected);
        !checked) {
        return parse_error(checked.error());
    }
    return model;
}

std::expected<Model, std::string> load_model_file(
    std::string const& path,
    ModelSignature const& expected
) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> const file(
        std::fopen(path.c_str(), "rb"),
        std::fclose
    );
    if (!file) {
        return parse_error(std::format("cannot open model file {}", path));
    }
    std::vector<uint8_t> bytes;
    std::array<uint8_t, 65536> chunk{};
    while (std::feof(file.get()) == 0 && std::ferror(file.get()) == 0) {
        size_t const got = std::fread(chunk.data(), 1, chunk.size(), file.get());
        bytes.insert(bytes.end(), chunk.begin(), chunk.begin() + static_cast<ptrdiff_t>(got));
    }
    if (std::ferror(file.get()) != 0) {
        return parse_error(std::format("cannot read model file {}", path));
    }
    std::expected<Model, std::string> model = load_model(bytes, expected);
    if (!model) {
        return parse_error(std::format("{}: {}", path, model.error()));
    }
    return model;
}

bool model_input_valid(Model const& model, ModelInput const& input) {
    ModelSignature const& s = model.signature();
    if (input.features.size() != static_cast<size_t>(s.feature_count)
        || input.patch.size() != static_cast<size_t>(s.patch_channels)) {
        return false;
    }
    return std::ranges::all_of(input.patch, [&](ConstPlaneView const& view) {
        return view.width == s.patch_width && view.height == s.patch_height;
    });
}

namespace {

template<typename T>
void top_k_of(std::span<T const> scores, std::span<int> indices) {
    // Insertion into a short sorted list: k is a handful of candidates.
    size_t filled = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
        size_t at = filled;
        while (at > 0 && scores[i] > scores[static_cast<size_t>(indices[at - 1])]) {
            --at;
        }
        if (at >= indices.size()) {
            continue;
        }
        size_t const last = std::min(filled, indices.size() - 1);
        for (size_t j = last; j > at; --j) {
            indices[j] = indices[j - 1];
        }
        indices[at] = static_cast<int>(i);
        filled = std::min(filled + 1, indices.size());
    }
}

} // namespace

void top_k(std::span<int16_t const> scores, std::span<int> indices) {
    top_k_of(scores, indices);
}

void top_k(std::span<float const> scores, std::span<int> indices) {
    top_k_of(scores, indices);
}

} // namespace nyav2
