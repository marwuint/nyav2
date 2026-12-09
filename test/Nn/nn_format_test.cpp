// The model loader rejects every malformed file with a message naming the problem, and accepts
// the models it should. Files are built here field by field, or taken from the embedded model
// and broken in one place.

#include "Nn/avm_intra_mode_mlp.hpp"
#include "Nn/byte_io.hpp"
#include "Nn/nn_model.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <functional>
#include <limits>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace nyav2;

// True when `result` is an error whose message contains `fragment`.
template<typename T>
bool failed_with(std::expected<T, std::string> const& result, std::string_view fragment) {
    return !result.has_value() && result.error().contains(fragment);
}

struct LayerSpec {
    uint8_t kind = 1;
    uint8_t activation = 0;
    uint16_t out_channels = 2;
    std::array<uint8_t, 8> geometry{}; // kh, kw, sy, sx, top, left, bottom, right
    int16_t output_min = -32767;
    int16_t output_max = 32767;
    size_t weights = 0; // Count; every weight is `weight`.
    int16_t weight = 1;
    int32_t bias = 0;
    int32_t mul = 1073741824; // 2^30
    uint8_t shift = 30;
    float float_value = 0.5F;
    float clip = 0.0F;
};

struct ModelSpec {
    uint8_t numeric = 0;
    std::string feature_set = "test";
    uint16_t features = 2;
    uint16_t patch_channels = 0;
    uint16_t patch_height = 0;
    uint16_t patch_width = 0;
    uint16_t outputs = 2;
    uint8_t input_kind = 0;
    int16_t input_min = -32767;
    int16_t input_max = 32767;
    int8_t frac_bits = 8;
    int32_t input_mul = 1048576; // 2^20
    uint8_t input_shift = 20;
    int64_t input_add = 0;
    std::string runner = "onnx";
    std::vector<uint8_t> payload = {1, 2, 3};
    std::vector<LayerSpec> layers = {LayerSpec{.weights = 4}};
    bool reseal = true;
};

// The bytes of a model; `edit` may change the body before the header is sealed.
std::vector<uint8_t> build(
    ModelSpec const& m,
    std::function<void(std::vector<uint8_t>&)> const& edit = {}
) {
    std::vector<uint8_t> out;
    ByteWriter w(out);
    w.bytes(std::array<uint8_t, 4>{'S', 'V', 'N', 'N'});
    w.write(uint16_t{1});
    w.write(m.numeric);
    w.write(uint8_t{0});
    w.write(uint32_t{0});
    w.write(uint32_t{0});
    w.name(m.feature_set, 32);
    for (uint16_t const v : {
             m.features,
             m.patch_channels,
             m.patch_height,
             m.patch_width,
             m.outputs,
             static_cast<uint16_t>(m.layers.size()),
         }) {
        w.write(v);
    }
    for (int i = 0; i < m.features + m.patch_channels; ++i) {
        w.write(m.input_kind);
        w.bytes(std::array<uint8_t, 3>{});
        w.write(1.0F);
        w.write(0.0F);
    }
    if (m.numeric == 0) {
        w.write(m.input_min);
        w.write(m.input_max);
        w.write(m.frac_bits);
        w.bytes(std::array<uint8_t, 3>{});
        for (int i = 0; i < m.features + m.patch_channels; ++i) {
            w.write(m.input_mul);
            w.write(m.input_shift);
            w.bytes(std::array<uint8_t, 3>{});
            w.write(m.input_add);
        }
    }
    if (m.numeric == 2) {
        w.name(m.runner, 32);
        w.write(static_cast<uint32_t>(m.payload.size()));
        w.bytes(m.payload);
    }
    for (LayerSpec const& l : m.layers) {
        w.write(l.kind);
        w.write(l.activation);
        w.write(l.out_channels);
        w.bytes(l.geometry);
        if (l.kind > 3) {
            continue;
        }
        if (m.numeric == 1) {
            w.write(l.clip);
            for (size_t i = 0; i < l.weights + l.out_channels; ++i) {
                w.write(l.float_value);
            }
            continue;
        }
        w.write(l.output_min);
        w.write(l.output_max);
        for (size_t i = 0; i < l.weights; ++i) {
            w.write(l.weight);
        }
        for (size_t i = 0; i < l.out_channels; ++i) {
            w.write(l.bias);
        }
        for (size_t i = 0; i < l.out_channels; ++i) {
            w.write(l.mul);
            w.write(l.shift);
            w.bytes(std::array<uint8_t, 3>{});
        }
    }
    if (edit) {
        edit(out);
    }
    if (m.reseal) {
        auto const size = static_cast<uint32_t>(out.size());
        uint32_t const sum = fnv1a(std::span<uint8_t const>(out).subspan(16));
        for (size_t i = 0; i < 4; ++i) {
            out[8 + i] = static_cast<uint8_t>(size >> (8 * i));
            out[12 + i] = static_cast<uint8_t>(sum >> (8 * i));
        }
    }
    return out;
}

// Writes the size and checksum of an edited file again.
void reseal(std::vector<uint8_t>& bytes) {
    auto const size = static_cast<uint32_t>(bytes.size());
    uint32_t const sum = fnv1a(std::span<uint8_t const>(bytes).subspan(16));
    for (size_t i = 0; i < 4; ++i) {
        bytes[8 + i] = static_cast<uint8_t>(size >> (8 * i));
        bytes[12 + i] = static_cast<uint8_t>(sum >> (8 * i));
    }
}

int rejected = 0;

void expect_rejected(std::vector<uint8_t> const& bytes, std::string const& fragment) {
    std::expected<Model, std::string> const model = Model::parse(bytes);
    if (model) {
        std::println(stderr, "accepted a model that should fail with '{}'", fragment);
        CHECK(false);
        return;
    }
    if (!model.error().contains(fragment)) {
        std::println(stderr, "message '{}' does not contain '{}'", model.error(), fragment);
        CHECK(false);
    }
    ++rejected;
}

void expect_accepted(std::vector<uint8_t> const& bytes) {
    std::expected<Model, std::string> const model = Model::parse(bytes);
    if (!model) {
        std::println(stderr, "rejected a good model: {}", model.error());
    }
    CHECK(model.has_value());
}

LayerSpec conv(uint8_t kind, uint16_t out, std::array<uint8_t, 8> geometry, size_t weights) {
    return LayerSpec{.kind = kind, .out_channels = out, .geometry = geometry, .weights = weights};
}

LayerSpec pool(uint8_t kind, std::array<uint8_t, 8> geometry) {
    return LayerSpec{.kind = kind, .out_channels = 0, .geometry = geometry};
}

LayerSpec dense(uint16_t out, size_t weights) {
    return LayerSpec{.out_channels = out, .weights = weights};
}

void test_good_models() {
    expect_accepted(build({}));
    // A 1x6x6 patch: conv 3x3 pad 1 -> 2x6x6, depthwise stride 2 -> 2x2x2, max pool -> 2x1x1,
    // concat 2 features -> 4, dense -> 2.
    ModelSpec m{.patch_channels = 1, .patch_height = 6, .patch_width = 6, .input_kind = 1};
    m.layers = {
        conv(2, 2, {3, 3, 1, 1, 1, 1, 1, 1}, 18),
        conv(3, 2, {3, 3, 2, 2, 0, 0, 0, 0}, 18),
        pool(4, {2, 2, 1, 1, 0, 0, 0, 0}),
        pool(6, {}),
        dense(2, 8),
    };
    std::vector<uint8_t> const bytes = build(m);
    std::expected<Model, std::string> const model = Model::parse(bytes);
    CHECK(model.has_value());
    if (model) {
        CHECK((model->layers()[0].output == Shape{2, 6, 6}));
        CHECK((model->layers()[1].output == Shape{2, 2, 2}));
        CHECK((model->layers()[2].output == Shape{2, 1, 1}));
        CHECK((model->layers()[3].output == Shape{4, 1, 1}));
        ScratchSize const s = model->scratch_size();
        CHECK(s.tensor == 72);
        CHECK(s.padded == 64);
        CHECK(s.row == 6);
        CHECK(s.activations() == 208);
    }
    m.numeric = 1;
    expect_accepted(build(m));
    expect_accepted(build({.numeric = 2, .layers = {}}));
}

void test_header() {
    expect_rejected({}, "shorter than its header");
    expect_rejected(
        build(
            {},
            [](auto& b) {
                b[0] = 'X';
            }
        ),
        "magic"
    );
    expect_rejected(
        build(
            {},
            [](auto& b) {
                b[4] = 2;
            }
        ),
        "version 2"
    );
    expect_rejected(
        build(
            {},
            [](auto& b) {
                b[6] = 3;
            }
        ),
        "unknown numeric kind 3"
    );
    std::vector<uint8_t> bytes = build({});
    bytes[8] ^= 1U;
    expect_rejected(bytes, "header says");
    bytes = build({});
    bytes.back() ^= 0x40U;
    expect_rejected(bytes, "checksum");
    bytes = build({});
    bytes.pop_back();
    reseal(bytes);
    expect_rejected(bytes, "ends inside");
    bytes = build({});
    bytes.push_back(0);
    reseal(bytes);
    expect_rejected(bytes, "1 bytes after the last layer");
}

void test_signature() {
    expect_rejected(build({.feature_set = std::string(32, 'a')}), "feature set name");
    expect_rejected(
        build(
            {},
            [](auto& b) {
                b[20] = 0x07;
            }
        ),
        "feature set name"
    );
    expect_rejected(build({.features = 0, .layers = {}}), "no features and no patch");
    expect_rejected(build({.patch_channels = 1, .patch_height = 4}), "some dimensions zero");
    expect_rejected(build({.outputs = 0}), "no outputs");
    expect_rejected(build({.outputs = 3}), "the signature says 3 outputs");
    expect_rejected(build({.features = 5000, .layers = {}}), "more than 4096 inputs");
    expect_rejected(build({.input_kind = 2}), "unknown kind 2");
    expect_rejected(build({.input_min = 5, .input_max = 4}), "input range is empty");
    expect_rejected(build({.frac_bits = 31}), "output_frac_bits 31");
    expect_rejected(build({.input_shift = 62}), "quantisation");
    expect_rejected(build({.input_mul = 1073741825}), "quantisation");
    expect_rejected(build({.input_add = 2305843009213693953}), "quantisation"); // 2^61 + 1
    std::vector<LayerSpec> const many(257, dense(2, 4));
    expect_rejected(build({.layers = many}), "257 layers");
}

void test_layers() {
    expect_rejected(build({.layers = {LayerSpec{.kind = 9}}}), "unknown kind 9");
    expect_rejected(
        build({.layers = {LayerSpec{.activation = 3, .weights = 4}}}),
        "unknown activation 3"
    );
    expect_rejected(build({.layers = {dense(0, 0)}}), "no outputs");
    expect_rejected(build({.layers = {conv(1, 2, {1, 1, 1, 1, 0, 0, 0, 0}, 4)}}), "must be zero");
    expect_rejected(
        build({.layers = {LayerSpec{.output_min = 3, .output_max = 2, .weights = 4}}}),
        "output range is empty"
    );
    expect_rejected(
        build({.layers = {LayerSpec{.activation = 1, .output_min = -1, .weights = 4}}}),
        "ReLU output range"
    );
    expect_rejected(build({.layers = {LayerSpec{.weights = 4, .shift = 63}}}), "rescale");
    expect_rejected(build({.layers = {LayerSpec{.weights = 4, .mul = -1}}}), "rescale");
    // Two inputs of up to 32767 and two weights of 32767 reach 2147352578; a bias of 131070
    // more passes 2^31 - 1 = 2147483647, one of 131069 stays within it.
    expect_rejected(
        build({.layers = {LayerSpec{.weights = 4, .weight = 32767, .bias = 131070}}}),
        "can overflow int32"
    );
    expect_accepted(build({.layers = {LayerSpec{.weights = 4, .weight = 32767, .bias = 131069}}}));
    expect_accepted(build({.layers = {LayerSpec{.weights = 4, .weight = 32767, .bias = -131069}}}));
    // With inputs clamped to [-100, 100] the same weights are safe.
    expect_accepted(build({
        .input_min = -100,
        .input_max = 100,
        .layers = {LayerSpec{.weights = 4, .weight = 32767, .bias = 131070}},
    }));

    ModelSpec patch{
        .features = 0,
        .patch_channels = 2,
        .patch_height = 4,
        .patch_width = 4,
        .outputs = 2,
        .input_kind = 1,
    };
    auto const with = [&](std::vector<LayerSpec> layers) {
        ModelSpec m = patch;
        m.layers = std::move(layers);
        return build(m);
    };
    expect_rejected(
        with({conv(2, 2, {0, 3, 1, 1, 0, 0, 0, 0}, 0)}),
        "kernel and stride must be at least 1"
    );
    expect_rejected(
        with({conv(2, 2, {3, 3, 1, 0, 0, 0, 0, 0}, 0)}),
        "kernel and stride must be at least 1"
    );
    expect_rejected(
        with({conv(2, 2, {5, 3, 1, 1, 0, 0, 0, 0}, 60)}),
        "larger than its padded input"
    );
    expect_rejected(with({conv(2, 2, {3, 3, 1, 1, 3, 0, 0, 0}, 36)}), "smaller than the kernel");
    expect_rejected(
        with({conv(3, 3, {3, 3, 1, 1, 0, 0, 0, 0}, 27)}),
        "3 out_channels for 2 input channels"
    );
    expect_rejected(with({pool(4, {2, 2, 2, 2, 1, 0, 0, 0})}), "no padding");
    expect_rejected(
        with({
            LayerSpec{
                .kind = 5,
                .activation = 1,
                .out_channels = 0,
                .geometry = {2, 2, 2, 2, 0, 0, 0, 0},
            },
        }),
        "only dense and convolution"
    );
    expect_rejected(with({pool(6, {}), dense(2, 64)}), "concat needs both");
    // A patch with features and no concat, and with two.
    ModelSpec both = patch;
    both.features = 1;
    both.layers = {dense(2, 64)};
    expect_rejected(build(both), "needs one concat, not 0");
    both.layers = {pool(6, {}), pool(6, {}), dense(2, 68)};
    expect_rejected(build(both), "needs one concat, not 2");
    // Weights missing at the end of the file.
    expect_rejected(build({.layers = {dense(2, 3)}}), "ends inside");
}

void test_float_and_external() {
    expect_rejected(
        build({
            .numeric = 1,
            .layers =
                {LayerSpec{.weights = 4, .float_value = std::numeric_limits<float>::quiet_NaN()}},
        }),
        "not finite"
    );
    expect_rejected(
        build({.numeric = 1, .layers = {LayerSpec{.activation = 2, .weights = 4, .clip = 0.0F}}}),
        "clip"
    );
    expect_rejected(
        build({.numeric = 1, .layers = {LayerSpec{.weights = 4, .clip = 1.0F}}}),
        "clip"
    );
    expect_accepted(
        build({.numeric = 1, .layers = {LayerSpec{.activation = 2, .weights = 4, .clip = 6.0F}}})
    );
    expect_rejected(build({.numeric = 2}), "external model lists layers");
    expect_rejected(build({.numeric = 2, .runner = "", .layers = {}}), "runner name");
    expect_rejected(
        build(
            {.numeric = 2, .layers = {}},
            [](auto& b) {
                b.resize(b.size() - 1);
            }
        ),
        "ends inside the external payload"
    );
}

void test_embedded_and_files() {
    std::span<uint8_t const> const embedded = avm_intra_mode_mlp_model();
    std::vector<uint8_t> bytes(embedded.begin(), embedded.end());
    expect_accepted(bytes);
    // Every single-byte truncation of the real model is rejected (checked on a stride).
    for (size_t size = 0; size < bytes.size(); size += 97) {
        std::vector<uint8_t> cut(bytes.begin(), bytes.begin() + static_cast<ptrdiff_t>(size));
        if (size >= 16) {
            reseal(cut);
        }
        CHECK(!Model::parse(cut).has_value());
    }

    std::string const path = "nn_format_test.nynn";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f != nullptr) {
        CHECK(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        CHECK(std::fclose(f) == 0);
        CHECK(load_model_file(path, avm_intra_mode_mlp_signature()).has_value());
        ModelSignature wrong = avm_intra_mode_mlp_signature();
        wrong.output_count = 12;
        std::expected<Model, std::string> const mismatch = load_model_file(path, wrong);
        CHECK(failed_with(mismatch, path));
        CHECK(failed_with(mismatch, "13 outputs"));
        CHECK(std::remove(path.c_str()) == 0);
    }
    std::expected<Model, std::string> const missing = load_model_file("no/such/model.nynn", {});
    CHECK(failed_with(missing, "cannot open"));
}

} // namespace

int main() {
    test_good_models();
    test_header();
    test_signature();
    test_layers();
    test_float_and_external();
    test_embedded_and_files();
    std::println("{} malformed models rejected", rejected);
    return check_result();
}
