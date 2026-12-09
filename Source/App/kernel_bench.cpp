// Times calls of scalar kernels through the dispatch table. `tools/bench_contracts.py` builds
// this program once per contract semantic and compares the results; see Docs/architecture.md.
//
// Output: one line per case, "<name>\t<nanoseconds per call, median of the repeats>\t<lowest>\t
// <highest>\t<checksum>". The checksum folds every result, so a build that skipped the work
// or computed something else shows up as a different checksum.

#include "Common/tx_size.hpp"
#include "Kernel/kernel_table.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::ConstResidualView;
using nyav2::KernelTable;
using nyav2::PlaneView;
using nyav2::Residual;
using nyav2::Sample;

constexpr BitDepth depth = BitDepth::Ten;
constexpr int plane_size = 128;
// Coefficients of the largest transform, 64x64.
constexpr size_t max_coeff_count = 4096;

// The body of `nyav2::sad`, twice, with no contract: once with the two views passed by
// value, as the kernels take them today, and once with every field passed on its own. The
// difference between the two is the cost of the argument-passing convention.
[[gnu::noinline]] uint32_t sad_views(ConstPlaneView a, ConstPlaneView b) {
    uint32_t total = 0;
    for (int y = 0; y < a.height; ++y) {
        Sample const* const row_a = a.data + (y * a.stride);
        Sample const* const row_b = b.data + (y * b.stride);
        for (int x = 0; x < a.width; ++x) {
            total += static_cast<uint32_t>(std::abs(row_a[x] - row_b[x]));
        }
    }
    return total;
}

struct Block {
    Sample const* a;
    Sample const* b;
    ptrdiff_t stride;
    int width;
    int height;
};

// NOLINTNEXTLINE(readability-function-size): six scalar arguments are the point of this one.
[[gnu::noinline]] uint32_t sad_scalars(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    int width,
    int height
) {
    uint32_t total = 0;
    for (int y = 0; y < height; ++y) {
        Sample const* const row_a = a + (y * a_stride);
        Sample const* const row_b = b + (y * b_stride);
        for (int x = 0; x < width; ++x) {
            total += static_cast<uint32_t>(std::abs(row_a[x] - row_b[x]));
        }
    }
    return total;
}

// The compiler must not see through these pointers, or it would inline the two functions.
uint32_t (*volatile sad_views_entry)(ConstPlaneView, ConstPlaneView) = sad_views;
uint32_t (*volatile sad_scalars_entry)(
    Sample const*,
    ptrdiff_t,
    Sample const*,
    ptrdiff_t,
    int,
    int
) = sad_scalars;

struct Data {
    std::vector<Sample> a;
    std::vector<Sample> b;
    std::vector<Sample> out;
    std::vector<Residual> residual;
    std::array<int, max_coeff_count> coeffs{};
    std::array<int32_t, 64> hadamard{};
};

Data make_data() {
    Data data;
    // A fixed seed: every build must time the same inputs.
    std::mt19937 rng(17); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::uniform_int_distribution<int> sample(0, nyav2::max_sample(depth));
    std::uniform_int_distribution<int> difference(-255, 255);
    auto const count = static_cast<size_t>(plane_size) * plane_size;
    data.a.resize(count);
    data.b.resize(count);
    data.out.resize(count);
    data.residual.resize(count);
    std::ranges::generate(data.a, [&] {
        return static_cast<Sample>(sample(rng));
    });
    std::ranges::generate(data.b, [&] {
        return static_cast<Sample>(sample(rng));
    });
    std::ranges::generate(data.residual, [&] {
        return static_cast<Residual>(difference(rng));
    });
    return data;
}

// Top left corner of the block for call `i`. Sixty-four positions, so consecutive calls read
// different addresses, as a search does.
struct Position {
    int x;
    int y;
};

constexpr Position position(int64_t i) {
    return {.x = static_cast<int>(i % 8) * 4, .y = static_cast<int>((i / 8) % 8) * 4};
}

// Where the sample at `at` lies in a plane of the test data.
constexpr ptrdiff_t offset(Position at) {
    return (static_cast<ptrdiff_t>(at.y) * plane_size) + at.x;
}

struct Timing {
    double median = 0.0;
    double lowest = 0.0;
    double highest = 0.0;
    uint64_t checksum = 0;
};

// Runs `call(i)` `iterations` times, `repeats` times over, and reports nanoseconds per call.
template<typename Call>
Timing measure(int repeats, int64_t iterations, Call call) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(repeats));
    uint64_t checksum = 0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        auto const start = std::chrono::steady_clock::now();
        uint64_t sum = 0;
        for (int64_t i = 0; i < iterations; ++i) {
            sum += call(i);
        }
        std::chrono::duration<double, std::nano> const elapsed =
            std::chrono::steady_clock::now() - start;
        samples.push_back(elapsed.count() / static_cast<double>(iterations));
        checksum = sum;
    }
    std::ranges::sort(samples);
    return {
        .median = samples[samples.size() / 2],
        .lowest = samples.front(),
        .highest = samples.back(),
        .checksum = checksum,
    };
}

void report(std::string_view name, Timing const& timing) {
    std::println(
        "{}\t{:.3f}\t{:.3f}\t{:.3f}\t{:016x}",
        name,
        timing.median,
        timing.lowest,
        timing.highest,
        timing.checksum
    );
}

struct Bench {
    KernelTable const& kernels;
    Data& data;
    int repeats;

    [[nodiscard]] ConstPlaneView block_a(int64_t i, int size) const {
        Position const at = position(i);
        return {data.a.data() + offset(at), plane_size, size, size};
    }

    [[nodiscard]] ConstPlaneView block_b(int64_t i, int size) const {
        Position const at = position(i + 5);
        return {data.b.data() + offset(at), plane_size, size, size};
    }

    void distortion(int size, int64_t iterations) const {
        report(std::format("sad_{0}x{0}", size), measure(repeats, iterations, [&](int64_t i) {
                   return kernels.sad(block_a(i, size), block_b(i, size));
               }));
        report(std::format("sse_{0}x{0}", size), measure(repeats, iterations, [&](int64_t i) {
                   return static_cast<uint64_t>(kernels.sse(block_a(i, size), block_b(i, size)));
               }));
        report(std::format("variance_{0}x{0}", size), measure(repeats, iterations, [&](int64_t i) {
                   return kernels.variance(block_a(i, size), block_b(i, size), depth).variance;
               }));
    }

    // The same SAD body without a contract, under the two argument conventions.
    void conventions(int size, int64_t iterations) const {
        report(
            std::format("sad_{0}x{0}_views_no_contract", size),
            measure(repeats, iterations, [&](int64_t i) {
                return sad_views_entry(block_a(i, size), block_b(i, size));
            })
        );
        report(
            std::format("sad_{0}x{0}_scalars_no_contract", size),
            measure(repeats, iterations, [&](int64_t i) {
                ConstPlaneView const a = block_a(i, size);
                ConstPlaneView const b = block_b(i, size);
                return sad_scalars_entry(a.data, a.stride, b.data, b.stride, size, size);
            })
        );
    }

    void intra(int size, int64_t iterations) const {
        PlaneView const dst(data.out.data(), plane_size, size, size);
        report(
            std::format("predict_dc_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                nyav2::ConstIntraEdge const above(
                    std::span<Sample const>(data.a.data() + at.x, static_cast<size_t>(size) + 1),
                    0
                );
                nyav2::ConstIntraEdge const left(
                    std::span<Sample const>(data.b.data() + at.y, static_cast<size_t>(size) + 1),
                    0
                );
                kernels.intra_predictor(nyav2::IntraPredictor::Dc)(dst, above, left, depth);
                return dst.data[0];
            })
        );
    }

    void transform(nyav2::TxSize tx_size, int size, int64_t iterations) {
        nyav2::ForwardTransformParams const params{
            .tx_size = tx_size,
            .tx_type = nyav2::TxType::DctDct,
            .bit_depth = depth,
            .lossless = false,
            .use_ddt = false,
        };
        report(
            std::format("forward_transform_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstResidualView const
                    residual(data.residual.data() + offset(at), plane_size, size, size);
                kernels.forward_transform_2d(residual, data.coeffs, params);
                return static_cast<uint64_t>(static_cast<uint32_t>(data.coeffs[1]));
            })
        );
    }

    // A 16x16 compound block: both sub-pixel passes, a warp, then the two combinations.
    void inter(int64_t iterations) {
        constexpr int side = 16;
        constexpr int source_side = side + nyav2::subpel_taps - 1;
        constexpr auto count = static_cast<size_t>(side) * side;
        std::vector<nyav2::InterIntermediate> im(static_cast<size_t>(side) * source_side);
        std::vector<nyav2::InterPred> pred0(count);
        std::vector<nyav2::InterPred> pred1(count);
        std::vector<nyav2::MaskWeight> mask(count);
        nyav2::InterIntermediateView const im_view(im.data(), side, side, source_side);
        nyav2::InterPredView const view0(pred0.data(), side, side, side);
        nyav2::InterPredView const view1(pred1.data(), side, side, side);
        nyav2::MaskView const mask_view(mask.data(), side, side, side);
        nyav2::wedge_mask(nyav2::BlockSize::Block16x16, 5, 0, mask_view);
        PlaneView const dst(data.out.data(), plane_size, side, side);
        nyav2::SubpelKernel const kernel =
            nyav2::subpel_kernel(nyav2::InterpFilter::EightTap, side, 5);
        auto const source = [&](int64_t i) {
            Position const at = position(i);
            return ConstPlaneView(data.a.data() + offset(at), plane_size, source_side, source_side);
        };
        report("convolve_compound_16x16", measure(repeats, iterations, [&](int64_t i) {
                   kernels.convolve_horizontal(source(i), kernel, im_view, depth);
                   kernels.convolve_vertical_compound(im_view, kernel, view0, depth);
                   return static_cast<uint64_t>(
                       static_cast<uint32_t>(pred0[static_cast<size_t>(i) % count])
                   );
               }));
        nyav2::WarpModel model;
        model.params = {32768, -16384, 66000, 300, -500, 65000};
        nyav2::InterRounding const rounding = nyav2::inter_rounding(depth, true);
        ConstPlaneView const ref(data.b.data(), plane_size, plane_size, plane_size);
        report("warp_affine_16x16", measure(repeats, iterations, [&](int64_t i) {
                   Position const at = position(i);
                   nyav2::WarpTarget const target{.pred = view1, .x = at.x, .y = at.y, .sub = {}};
                   kernels.warp_affine(ref, model, target, rounding);
                   return static_cast<uint64_t>(
                       static_cast<uint32_t>(pred1[static_cast<size_t>(i) % count])
                   );
               }));
        report("compound_average_16x16", measure(repeats, iterations, [&](int64_t i) {
                   kernels.compound_average(view0, view1, 4 + static_cast<int>(i % 9), dst, depth);
                   return static_cast<uint64_t>(dst.data[i % side]);
               }));
        report("blend_compound_16x16", measure(repeats, iterations, [&](int64_t i) {
                   kernels.blend_compound(dst, view0, view1, mask_view, {}, depth);
                   return static_cast<uint64_t>(dst.data[i % side]);
               }));
    }

    void others(int64_t iterations) {
        report(
            "hadamard_8x8",
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstResidualView const diff(data.residual.data() + offset(at), plane_size, 8, 8);
                kernels.hadamard_8x8(diff, data.hadamard);
                return static_cast<uint64_t>(kernels.satd(data.hadamard));
            })
        );
        report("cdef_find_dir_8x8", measure(repeats, iterations, [&](int64_t i) {
                   return static_cast<uint64_t>(kernels.cdef_find_dir(block_a(i, 8), depth).dir);
               }));
    }
};

} // namespace

int main(int argc, char** argv) {
    int repeats = 7;
    int64_t scale = 100;
    std::span<char const* const> const arguments(argv + 1, static_cast<size_t>(argc - 1));
    for (size_t i = 0; i + 1 < arguments.size(); i += 2) {
        std::string_view const name = arguments[i];
        std::string_view const value = arguments[i + 1];
        if (name == "--repeats") {
            std::from_chars(value.data(), value.data() + value.size(), repeats);
        } else if (name == "--scale") {
            // Percent of the default iteration counts.
            std::from_chars(value.data(), value.data() + value.size(), scale);
        }
    }
    repeats = std::max(repeats, 1);
    Data data = make_data();
    Bench bench{
        .kernels = nyav2::kernel_table(nyav2::CpuLevel::Scalar),
        .data = data,
        .repeats = repeats,
    };
    constexpr int64_t base = 40'000;
    for (int const size : {8, 16, 32, 64}) {
        // The same number of samples per case, so every case runs for a similar time.
        int64_t const iterations =
            std::max<int64_t>((base * scale * 64) / (static_cast<int64_t>(size) * size), 1000);
        bench.distortion(size, iterations);
        bench.conventions(size, iterations);
    }
    bench.intra(8, base * scale);
    bench.intra(16, base * scale / 2);
    bench.transform(nyav2::TxSize::Tx8x8, 8, base * scale / 8);
    bench.transform(nyav2::TxSize::Tx16x16, 16, base * scale / 32);
    bench.others(base * scale / 4);
    bench.inter(base * scale / 16);
    return EXIT_SUCCESS;
}
