// Integer inference equals the NumPy reference of tools/nn_export.py bit for bit, on random
// models of every layer kind and on AVM's intra mode MLP; float inference agrees within float
// rounding; neither allocates. Regenerate the vectors with `tools/nn_export.py vectors` and
// `tools/nn_export.py avm-intra-mlp --write`.

#include "Kernel/kernel_table.hpp"
#include "Nn/avm_intra_mode_mlp.hpp"
#include "Nn/nn_float.hpp"
#include "Nn/nn_integer.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"
#include "Nn/tensor_file.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <new>
#include <print>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::atomic<size_t> allocations{0};

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t random_models[] = {
#embed "vectors/random_models.svnt"
};

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t avm_vectors[] = {
#embed "vectors/avm_intra_mode_mlp.svnt"
};

} // namespace

// Counting allocator: every allocation of the process passes here. GCC cannot see that the
// replaced new and delete pair malloc with free.
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    std::abort();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t /*size*/) noexcept {
    std::free(p);
}

namespace {

using namespace nyav2;

// True when `result` is an error whose message contains `fragment`.
template<typename T>
bool failed_with(std::expected<T, std::string> const& result, std::string_view fragment) {
    return !result.has_value() && result.error().contains(fragment);
}

// A tensor every record of the vectors has.
Tensor const& need(PictureTensors const& record, std::string_view name) {
    Tensor const* tensor = record.find(name);
    if (tensor == nullptr) {
        std::println(stderr, "vector record {} has no tensor '{}'", record.picture, name);
        std::abort();
    }
    return *tensor;
}

// Inputs of row `n` of a vector record, as a runtime reads them.
class RowInput {
  public:
    RowInput(PictureTensors const& record, Model const& model, size_t n) {
        ModelSignature const& s = model.signature();
        if (Tensor const* f = record.find("features")) {
            auto const count = static_cast<size_t>(s.feature_count);
            features_ = f->values<int32_t>().subspan(n * count, count);
        }
        if (Tensor const* p = record.find("patch")) {
            auto const plane =
                static_cast<size_t>(s.patch_height) * static_cast<size_t>(s.patch_width);
            std::span<uint16_t const> const all = p->values<uint16_t>();
            auto const channels = static_cast<size_t>(s.patch_channels);
            for (size_t c = 0; c < channels; ++c) {
                size_t const at = ((n * channels) + c) * plane;
                views_.emplace_back(
                    all.subspan(at, plane).data(),
                    s.patch_width,
                    s.patch_width,
                    s.patch_height
                );
            }
        }
        depth_ = static_cast<BitDepth>(need(record, "bit_depth").values<uint8_t>()[n]);
    }

    [[nodiscard]] ModelInput input() const {
        return {.features = features_, .patch = views_, .bit_depth = depth_};
    }

  private:
    std::span<int32_t const> features_;
    std::vector<ConstPlaneView> views_;
    BitDepth depth_ = BitDepth::Ten;
};

struct Runner {
    std::vector<int16_t> activations;
    std::vector<int32_t> accumulators;
    std::vector<float> float_activations;
    std::vector<float> float_accumulators;

    explicit Runner(ScratchSize size)
        : activations(size.activations())
        , accumulators(size.accumulators())
        , float_activations(size.activations())
        , float_accumulators(size.accumulators()) {}

    void integer(
        Model const& model,
        ModelInput const& input,
        std::span<int16_t> scores,
        NnKernels const& kernels = nn_kernels_scalar
    ) {
        run_integer(
            model,
            kernels,
            input,
            {.activations = activations, .accumulators = accumulators},
            scores
        );
    }

    void real(Model const& model, ModelInput const& input, std::span<float> scores) {
        run_float(
            model,
            input,
            {.activations = float_activations, .accumulators = float_accumulators},
            scores
        );
    }
};

// The inference kernels of every SIMD level this CPU runs: the scores must equal the scalar ones
// (the vectors') bit for bit. A level the CPU lacks is skipped with a message.
[[nodiscard]] std::vector<std::pair<std::string_view, NnKernels>> simd_kernels() {
    std::vector<std::pair<std::string_view, NnKernels>> levels;
    CpuDescription const cpu = detect_cpu();
    for (CpuLevelInfo const& info : cpu_levels) {
        if (info.level == CpuLevel::Scalar) {
            continue;
        }
        if (cpu_runs(cpu, info.level)) {
            levels.emplace_back(info.name, nn_kernels(kernel_table(info.level)));
        } else {
            std::println("nn kernels: {} skipped, this machine lacks the level", info.name);
        }
    }
    return levels;
}

[[nodiscard]] Model parse_ok(Tensor const& bytes) {
    std::expected<Model, std::string> model = Model::parse(bytes.values<uint8_t>());
    if (!model) {
        std::println(stderr, "model of the vectors does not load: {}", model.error());
        std::abort();
    }
    return std::move(*model);
}

[[nodiscard]] bool close(float a, float b) {
    return std::abs(a - b) <= 1e-3F * (1.0F + std::abs(b));
}

// What the random models exercised; a branch never reached fails the test.
struct Coverage {
    std::array<int, 7> kinds{};
    std::array<int, 3> activations{};
    int strided = 0;
    int padded = 0;
    int asymmetric_padding = 0;
    int pixel_features = 0;
    std::array<int, 13> bit_depths{};

    void note(Model const& model) {
        for (Layer const& layer : model.layers()) {
            ++kinds[static_cast<size_t>(layer.kind)];
            ++activations[static_cast<size_t>(layer.activation)];
            strided += static_cast<int>(layer.stride_y > 1 || layer.stride_x > 1);
            padded += static_cast<int>(
                layer.pad_top + layer.pad_left + layer.pad_bottom + layer.pad_right > 0
            );
            asymmetric_padding += static_cast<int>(
                layer.pad_top != layer.pad_bottom || layer.pad_left != layer.pad_right
            );
        }
        auto const features = static_cast<size_t>(model.signature().feature_count);
        for (Normalisation const n : model.normalisation().first(features)) {
            pixel_features += static_cast<int>(n.kind == InputKind::Pixel);
        }
    }

    void check() const {
        for (size_t k = 1; k < kinds.size(); ++k) {
            if (kinds[k] == 0) {
                std::println(stderr, "no random model has a layer of kind {}", k);
            }
            CHECK(kinds[k] > 0);
        }
        CHECK(std::ranges::all_of(activations, [](int n) {
            return n > 0;
        }));
        CHECK(strided > 0);
        CHECK(padded > 0);
        CHECK(asymmetric_padding > 0);
        CHECK(pixel_features > 0);
        CHECK(bit_depths[8] > 0);
        CHECK(bit_depths[10] > 0);
        CHECK(bit_depths[12] > 0);
    }
};

void test_random_models() {
    std::expected<TensorFile, std::string> const file = parse_tensor_file(random_models);
    CHECK(file.has_value());
    if (!file) {
        return;
    }
    Coverage coverage;
    auto const levels = simd_kernels();
    int compared = 0;
    for (PictureTensors const& record : file->records) {
        if (record.find("int_model") == nullptr) {
            continue;
        }
        Model const int_model = parse_ok(need(record, "int_model"));
        Model const float_model = parse_ok(need(record, "float_model"));
        CHECK(int_model.numeric() == Numeric::Integer);
        CHECK(int_model.reproducibility() == Reproducibility::Reproducible);
        CHECK(float_model.numeric() == Numeric::Float);
        CHECK(float_model.reproducibility() == Reproducibility::NonReproducible);
        CHECK(int_model.signature() == float_model.signature());
        Runner runner(int_model.scratch_size());
        auto const outputs = static_cast<size_t>(int_model.signature().output_count);
        std::span<int16_t const> const want = need(record, "int_scores").values<int16_t>();
        std::span<float const> const want_float = need(record, "float_scores").values<float>();
        std::vector<int16_t> scores(outputs);
        std::vector<float> real(outputs);
        size_t const rows = need(record, "bit_depth").element_count();
        for (size_t n = 0; n < rows; ++n) {
            RowInput const row(record, int_model, n);
            ModelInput const input = row.input();
            ++coverage.bit_depths[static_cast<size_t>(bit_count(input.bit_depth))];
            CHECK(integer_run_args_valid(
                int_model,
                input,
                {runner.activations, runner.accumulators},
                outputs
            ));
            CHECK(!integer_run_args_valid(
                float_model,
                input,
                {runner.activations, runner.accumulators},
                outputs
            ));
            size_t const before = allocations.load();
            runner.integer(int_model, input, scores);
            runner.real(float_model, input, real);
            CHECK(allocations.load() == before);
            for (auto const& [level, kernels] : levels) {
                std::vector<int16_t> simd(outputs);
                runner.integer(int_model, input, simd, kernels);
                if (!std::ranges::equal(simd, scores)) {
                    std::println(
                        stderr,
                        "model {} row {}: {} scores differ from scalar",
                        record.picture,
                        n,
                        level
                    );
                    CHECK(false);
                }
            }
            std::span<int16_t const> const expected = want.subspan(n * outputs, outputs);
            if (!std::ranges::equal(scores, expected)) {
                std::println(
                    stderr,
                    "model {} row {}: integer scores differ from NumPy",
                    record.picture,
                    n
                );
                CHECK(false);
            }
            for (size_t i = 0; i < outputs; ++i) {
                if (!close(real[i], want_float[(n * outputs) + i])) {
                    std::println(
                        stderr,
                        "model {} row {} output {}: float {} vs NumPy {}",
                        record.picture,
                        n,
                        i,
                        real[i],
                        want_float[(n * outputs) + i]
                    );
                    CHECK(false);
                }
            }
            coverage.note(int_model);
            ++compared;
        }
    }
    CHECK(compared >= 24 * 24);
    coverage.check();
}

void test_external_model() {
    std::expected<TensorFile, std::string> const file = parse_tensor_file(random_models);
    Tensor const* bytes = file->records.back().find("external_model");
    CHECK(bytes != nullptr);
    if (bytes == nullptr) {
        return;
    }
    // The library validates and describes it, and hands the payload to whoever runs it.
    std::expected<Model, std::string> const model = Model::parse(bytes->values<uint8_t>());
    CHECK(model.has_value());
    CHECK(model->numeric() == Numeric::External);
    CHECK(model->reproducibility() == Reproducibility::NonReproducible);
    CHECK(model->runner() == "onnx");
    CHECK(
        std::string_view(
            reinterpret_cast<char const*>(model->payload().data()),
            model->payload().size()
        )
        == "opaque bytes for an external runner"
    );
    CHECK((model->signature() == ModelSignature{"external_example", 1, 1, 64, 64, 256}));
    CHECK(model->layers().empty());
    std::array<int32_t, 1> const features = {0};
    std::vector<Sample> const samples(size_t{64} * 64);
    std::array<ConstPlaneView, 1> const patch = {ConstPlaneView(samples.data(), 64, 64, 64)};
    ModelInput const input{.features = features, .patch = patch, .bit_depth = BitDepth::Ten};
    CHECK(model_input_valid(*model, input));
    CHECK(!integer_run_args_valid(*model, input, {}, 256));
    CHECK(!float_run_args_valid(*model, input, {}, 256));
}

// A model written by hand, checked against arithmetic done by hand: the rounding of the input
// quantisation, of the rescale (halves toward +infinity) and the clamps.
void test_hand_model() {
    std::vector<uint8_t> bytes;
    auto const put = [&](auto v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            bytes.push_back(static_cast<uint8_t>(static_cast<uint64_t>(v) >> (8 * i)));
        }
    };
    bytes.insert(bytes.end(), {'S', 'V', 'N', 'N'});
    put(1, 2);
    put(0, 2);
    put(0, 4);
    put(0, 4);
    std::string const name = "hand";
    for (size_t i = 0; i < 32; ++i) {
        bytes.push_back(i < name.size() ? static_cast<uint8_t>(name[i]) : 0);
    }
    for (int const v : {2, 0, 0, 0, 3, 1}) {
        put(v, 2);
    }
    for (int i = 0; i < 2; ++i) {
        put(0, 4);
        put(0x3F800000, 4); // scale 1.0
        put(0, 4);
    }
    put(-100, 2); // input_min
    put(100, 2); // input_max
    put(0, 4); // output_frac_bits 0
    // Input 0: round_shift(x * 3 + 0, 1); input 1: round_shift(x * 1 - 4, 2).
    put(3, 4);
    put(1, 4);
    put(0, 8);
    put(1, 4);
    put(2, 4);
    put(-4, 8);
    // Dense 2 -> 3, output range [-5, 200].
    for (int const v : {1, 0}) {
        put(v, 1);
    }
    put(3, 2);
    put(0, 8);
    put(-5, 2);
    put(200, 2);
    for (int const w : {1, 2, -3, 4, 5, 6}) {
        put(w, 2);
    }
    for (int const b : {10, -10, 0}) {
        put(b, 4);
    }
    for (int const shift : {1, 1, 0}) {
        put(1, 4);
        put(shift, 4);
    }
    auto const size = static_cast<uint32_t>(bytes.size());
    for (size_t i = 0; i < 4; ++i) {
        bytes[8 + i] = static_cast<uint8_t>(size >> (8 * i));
    }
    uint32_t hash = 0x811C9DC5U;
    for (size_t i = 16; i < bytes.size(); ++i) {
        hash = (hash ^ bytes[i]) * 0x01000193U;
    }
    for (size_t i = 0; i < 4; ++i) {
        bytes[12 + i] = static_cast<uint8_t>(hash >> (8 * i));
    }
    std::expected<Model, std::string> const model = Model::parse(bytes);
    if (!model) {
        std::println(stderr, "hand model: {}", model.error());
    }
    CHECK(model.has_value());
    if (!model) {
        return;
    }
    // x = (7, 1): q0 = round_shift(21, 1) = 11 (10.5 up), q1 = round_shift(-3, 2) = -1 (-0.75).
    // acc = (10 + 11 - 2, -10 - 33 - 4, 0 + 55 - 6) = (19, -47, 49)
    // out = (round_shift(19, 1) = 10, round_shift(-47, 1) = -23 -> clamp -5, 49)
    std::array<int32_t, 2> const features = {7, 1};
    Runner runner(model->scratch_size());
    std::array<int16_t, 3> scores{};
    runner.integer(*model, {.features = features, .patch = {}, .bit_depth = BitDepth::Ten}, scores);
    CHECK((scores == std::array<int16_t, 3>{10, -5, 49}));
    // x = (-7, 1000): q0 = round_shift(-21, 1) = -10 (-10.5 up), q1 = 249 -> clamp 100.
    // acc = (10 - 10 + 200, -10 + 30 + 400, -50 + 600) = (200, 420, 550) -> (100, 210, 550),
    // and the last two clamp to 200.
    std::array<int32_t, 2> const other = {-7, 1000};
    runner.integer(*model, {.features = other, .patch = {}, .bit_depth = BitDepth::Ten}, scores);
    CHECK((scores == std::array<int16_t, 3>{100, 200, 200}));
}

void test_avm_intra_mode_mlp() {
    std::expected<Model, std::string> const model =
        load_model(avm_intra_mode_mlp_model(), avm_intra_mode_mlp_signature());
    CHECK(model.has_value());
    std::expected<TensorFile, std::string> const file = parse_tensor_file(avm_vectors);
    CHECK(file.has_value());
    if (!model || !file) {
        return;
    }
    PictureTensors const& record = file->records.front();
    Model const float_model = parse_ok(need(record, "float_model"));
    CHECK(check_signature(float_model, avm_intra_mode_mlp_signature()).has_value());
    Runner runner(model->scratch_size());
    auto const levels = simd_kernels();
    std::span<int16_t const> const want = need(record, "int_scores").values<int16_t>();
    std::span<float const> const want_float = need(record, "float_scores").values<float>();
    size_t const rows = need(record, "bit_depth").element_count();
    std::span<uint8_t const> const realistic = need(record, "realistic").values<uint8_t>();
    int realistic_rows = 0;
    int top1_same = 0;
    int float_top1_kept = 0;
    std::array<int16_t, 13> scores{};
    std::array<float, 13> real{};
    for (size_t n = 0; n < rows; ++n) {
        RowInput const row(record, *model, n);
        runner.integer(*model, row.input(), scores);
        runner.real(float_model, row.input(), real);
        CHECK(std::ranges::equal(scores, want.subspan(n * 13, 13)));
        for (auto const& [level, kernels] : levels) {
            std::array<int16_t, 13> simd{};
            runner.integer(*model, row.input(), simd, kernels);
            CHECK(std::ranges::equal(simd, scores));
        }
        for (size_t i = 0; i < 13; ++i) {
            CHECK(close(real[i], want_float[(n * 13) + i]));
        }
        std::array<int, 5> int_top{};
        std::array<int, 1> float_top{};
        top_k(std::span<int16_t const>(scores), int_top);
        top_k(std::span<float const>(real), float_top);
        if (realistic[n] != 0) {
            ++realistic_rows;
            top1_same += static_cast<int>(int_top[0] == float_top[0]);
            float_top1_kept += static_cast<int>(std::ranges::contains(int_top, float_top[0]));
        }
    }
    std::println(
        "avm intra mode mlp: integer top-1 equals float top-1 on {} of {} clip blocks; float top-1 "
        "in integer top-5 on {}",
        top1_same,
        realistic_rows,
        float_top1_kept
    );
    CHECK(realistic_rows >= 90);
    CHECK(top1_same * 100 >= realistic_rows * 95);
    CHECK(float_top1_kept == realistic_rows);

    ModelSignature wrong = avm_intra_mode_mlp_signature();
    wrong.feature_count = 103;
    std::expected<Model, std::string> const mismatch =
        load_model(avm_intra_mode_mlp_model(), wrong);
    CHECK(failed_with(mismatch, "decision point provides"));
    wrong = avm_intra_mode_mlp_signature();
    wrong.feature_set = "avm_intra_mode_mlp_v2";
    CHECK(!load_model(avm_intra_mode_mlp_model(), wrong).has_value());

    // Inference time, single thread, scalar kernels.
    RowInput const row(record, *model, 0);
    constexpr int runs = 20000;
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) {
        runner.integer(*model, row.input(), scores);
    }
    auto const middle = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) {
        runner.real(float_model, row.input(), real);
    }
    auto const end = std::chrono::steady_clock::now();
    std::println(
        "avm intra mode mlp: integer {:.0f} ns, float {:.0f} ns per inference",
        std::chrono::duration<double, std::nano>(middle - start).count() / runs,
        std::chrono::duration<double, std::nano>(end - middle).count() / runs
    );
}

void test_top_k() {
    std::array<int16_t, 6> const scores = {3, 7, 7, -1, 9, 3};
    std::array<int, 4> top{};
    top_k(std::span<int16_t const>(scores), top);
    CHECK((top == std::array<int, 4>{4, 1, 2, 0}));
    std::array<float, 3> const real = {0.5F, 0.5F, 0.25F};
    std::array<int, 3> all{};
    top_k(std::span<float const>(real), all);
    CHECK((all == std::array<int, 3>{0, 1, 2}));
}

// The kernels at the int16 extremes: each product is exact and the sum stays in int32.
void test_kernels() {
    std::array<int16_t, 2> const a = {-32768, 32767};
    std::array<int16_t, 2> const b = {-32767, 32767};
    CHECK(nn_dot(a, b) == (32768 * 32767) + (32767 * 32767));
    std::array<int16_t, 7> const row = {1, -2, 3, -4, 5, -6, 7};
    std::array<int16_t, 3> const taps = {1, 10, 100};
    std::array<int32_t, 3> acc = {1000, 0, 0};
    nn_conv_row(acc, row, taps, 2);
    CHECK((acc == std::array<int32_t, 3>{1000 + 1 - 20 + 300, 3 - 40 + 500, 5 - 60 + 700}));
    CHECK(nn_conv_row_args_valid(3, 7, 3, 2));
    CHECK(!nn_conv_row_args_valid(3, 6, 3, 2));
    CHECK(!nn_dot_args_valid(2, 3));
}

} // namespace

int main() {
    test_kernels();
    test_top_k();
    test_hand_model();
    test_random_models();
    test_external_model();
    test_avm_intra_mode_mlp();
    return check_result();
}
