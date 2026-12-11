// Times calls of kernels through the dispatch table. `tools/bench_contracts.py` builds this
// program once per contract semantic and compares the results; see Docs/architecture.md.
//
//     nyav2-kernel-bench [--repeats N] [--scale PERCENT] [--level NAME | --tuning NAME]
//     nyav2-kernel-bench --compare [--repeats N] [--scale PERCENT]
//
// Output: one line per case, "<name>\t<nanoseconds per call, median of the repeats>\t<lowest>\t
// <highest>\t<checksum>", for the table of `--level` (default scalar) or of the tuning that
// `--tuning` names (Kernel/kernel_table.hpp). The checksum folds every result, so a build that
// skipped the work or computed something else shows up as a different checksum. `--compare`
// times every level this machine runs and prints, per case, "<name>\t<scalar ns>" and then
// "\t<level ns>\t<scalar / level>" per level, and "same" or "DIFFERENT" for the checksums: a
// variant that computes something else than the scalar kernel says so.

#include "Codec/candidate_policy.hpp"
#include "Codec/learned_features.hpp"
#include "Codec/learned_models.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/level_map_rate.hpp"
#include "Quant/rounding.hpp"
#include "Quant/tcq_block_search.hpp"
#include "Quant/tcq_search.hpp"
#include "Transform/secondary.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::ConstResidualView;
using nyav2::KernelTable;
using nyav2::PlaneView;
using nyav2::Residual;
using nyav2::ResidualView;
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

// The name part of a transform type in a case name.
std::string transform_type_name(nyav2::TxType type) {
    switch (type) {
    case nyav2::TxType::AdstAdst:
        return "_adst";
    case nyav2::TxType::Idtx:
        return "_idtx";
    default:
        return std::format("_type{}", static_cast<int>(type));
    }
}

// Inputs of the in-loop filter kernels: a CDEF input window of 64x64 samples with its border.
struct FilterData {
    std::vector<Sample> cdef;
    std::array<int16_t, 20> wiener_filter{};
    std::vector<uint8_t> pc_classes;
    // The sums of a 64x64 area of the temporal filter.
    std::vector<uint16_t> filter_count;
    std::vector<uint32_t> filter_total;
    // A smooth plane for the deblocking edges, so that the filter choice reaches long filters.
    std::vector<Sample> deblock;
};

constexpr int cdef_window_side = 64;
constexpr int deblock_plane_side = 128;

FilterData make_filter_data() {
    FilterData data;
    std::mt19937 rng(74); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::uniform_int_distribution<int> sample(0, nyav2::max_sample(depth));
    data.cdef.resize(
        static_cast<size_t>(nyav2::cdef_bstride)
        * static_cast<size_t>(cdef_window_side + (2 * nyav2::cdef_vborder))
    );
    std::ranges::generate(data.cdef, [&] {
        return static_cast<Sample>(sample(rng));
    });
    // A filter of the size of the signalled ones, and the classes of a 16x16 region.
    constexpr std::array<int16_t, 20> wiener{
        -9, 12, 3, -2, 4, -5, 1, 0, -3, 2, 1, -1, 0, 2, -2, 1, 7, 0, 5, -4,
    };
    data.wiener_filter = wiener;
    data.filter_count.assign(size_t{64} * 64, 96);
    data.filter_total.resize(size_t{64} * 64);
    std::ranges::generate(data.filter_total, [&] {
        return static_cast<uint32_t>(96 * sample(rng));
    });
    data.pc_classes.resize(16);
    std::ranges::generate(data.pc_classes, [&] {
        return static_cast<uint8_t>(rng() % 256);
    });
    std::uniform_int_distribution<int> noise(-3, 3);
    data.deblock.resize(size_t{deblock_plane_side} * deblock_plane_side);
    for (size_t i = 0; i < data.deblock.size(); ++i) {
        auto const x = static_cast<int>(i % deblock_plane_side);
        auto const y = static_cast<int>(i / deblock_plane_side);
        data.deblock[i] = static_cast<Sample>(300 + (2 * x) + y + noise(rng));
    }
    return data;
}

struct Data {
    std::vector<Sample> a;
    std::vector<Sample> b;
    std::vector<Sample> out;
    std::vector<Residual> residual;
    std::vector<Residual> residual_out;
    std::array<int, max_coeff_count> coeffs{};
    std::array<int32_t, 64> hadamard{};
    // Transform coefficients of a moderate quantizer: levels, steps and the coefficients the
    // steps divide, eight blocks of a 32x32 transform.
    std::vector<int32_t> levels;
    std::vector<int32_t> steps;
    std::vector<int32_t> transformed;
    std::vector<int32_t> dequantized;
    std::vector<int64_t> scaled;
    // The decision models' layers (Nn): eight rows of 128 activations and of weights, and the
    // accumulators a convolution row starts from.
    std::vector<int16_t> nn_activations;
    std::vector<int16_t> nn_weights;
    std::vector<int32_t> nn_start;
    // The in-loop filters' inputs (ticket 74).
    FilterData filters;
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
    data.residual_out.resize(count);
    std::ranges::generate(data.a, [&] {
        return static_cast<Sample>(sample(rng));
    });
    std::ranges::generate(data.b, [&] {
        return static_cast<Sample>(sample(rng));
    });
    std::ranges::generate(data.residual, [&] {
        return static_cast<Residual>(difference(rng));
    });
    constexpr size_t quant_count = size_t{8} * 1024;
    std::uniform_int_distribution<int> level(-40, 40);
    std::uniform_int_distribution<int> step(200, 4000);
    std::uniform_int_distribution<int> coefficient(-60000, 60000);
    data.filters = make_filter_data();
    data.levels.resize(quant_count);
    data.steps.resize(quant_count);
    data.transformed.resize(quant_count);
    data.dequantized.resize(quant_count);
    data.scaled.resize(quant_count);
    std::ranges::generate(data.levels, [&] {
        return level(rng);
    });
    std::ranges::generate(data.steps, [&] {
        return step(rng);
    });
    std::ranges::generate(data.transformed, [&] {
        return coefficient(rng);
    });
    constexpr size_t nn_rows = 8;
    std::uniform_int_distribution<int> activation(-2000, 2000);
    std::uniform_int_distribution<int> weight(-1500, 1500);
    data.nn_activations.resize(nn_rows * 128);
    data.nn_weights.resize(nn_rows * 128);
    data.nn_start.resize(nn_rows * 32);
    std::ranges::generate(data.nn_activations, [&] {
        return static_cast<int16_t>(activation(rng));
    });
    std::ranges::generate(data.nn_weights, [&] {
        return static_cast<int16_t>(weight(rng));
    });
    std::ranges::generate(data.nn_start, [&] {
        return coefficient(rng);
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
    if (samples.empty()) {
        return {};
    }
    std::ranges::sort(samples);
    return {
        .median = samples[samples.size() / 2],
        .lowest = samples.front(),
        .highest = samples.back(),
        .checksum = checksum,
    };
}

void print_timing(std::string_view name, Timing const& timing) {
    std::println(
        "{}\t{:.3f}\t{:.3f}\t{:.3f}\t{:016x}",
        name,
        timing.median,
        timing.lowest,
        timing.highest,
        timing.checksum
    );
}

using Results = std::vector<std::pair<std::string, Timing>>;

struct Bench {
    KernelTable const& kernels;
    Data& data;
    int repeats;
    Results& results;

    void report(std::string_view name, Timing const& timing) const {
        results.emplace_back(name, timing);
    }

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

    // The residual of a block, with its SSE, and the sum of a residual's absolute values.
    void residual(int width, int height, int64_t iterations) const {
        report(
            std::format("compute_residual_{}x{}", width, height),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ResidualView const
                    out(data.residual_out.data() + offset(at), plane_size, width, height);
                kernels.compute_residual(
                    {data.a.data() + offset(at), plane_size, width, height},
                    {data.b.data() + offset(position(i + 5)), plane_size, width, height},
                    out
                );
                return static_cast<uint64_t>(out.row(height - 1)[static_cast<size_t>(width - 1)]);
            })
        );
        report(
            std::format("compute_residual_sse_{}x{}", width, height),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ResidualView const
                    out(data.residual_out.data() + offset(at), plane_size, width, height);
                return static_cast<uint64_t>(kernels.compute_residual_sse(
                    {data.a.data() + offset(at), plane_size, width, height},
                    {data.b.data() + offset(position(i + 5)), plane_size, width, height},
                    out
                ));
            })
        );
        report(
            std::format("residual_abs_sum_{}x{}", width, height),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                return static_cast<uint64_t>(kernels.residual_abs_sum(
                    {data.residual.data() + offset(at), plane_size, width, height}
                ));
            })
        );
    }

    // The SATD of a block of 8x8 tiles in one call, against a Hadamard and a SATD per tile.
    void hadamard_block(int size, int64_t iterations) const {
        report(
            std::format("hadamard_satd_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                return static_cast<uint64_t>(kernels.hadamard_satd(
                    {data.residual.data() + offset(at), plane_size, size, size}
                ));
            })
        );
        report(
            std::format("hadamard_8x8_satd_tiles_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstResidualView const
                    block(data.residual.data() + offset(at), plane_size, size, size);
                uint64_t sum = 0;
                for (int y = 0; y < size; y += 8) {
                    for (int x = 0; x < size; x += 8) {
                        kernels.hadamard_8x8(block.subview(x, y, 8, 8), data.hadamard);
                        sum += static_cast<uint64_t>(kernels.satd(data.hadamard));
                    }
                }
                return sum;
            })
        );
    }

    // The refinement kernels of ticket 81, on the blocks the refinement runs them on.
    void refinement(int64_t iterations) const {
        constexpr int side = 16;
        constexpr size_t area = static_cast<size_t>(side) * static_cast<size_t>(side);
        std::array<Residual, area> tmp{};
        std::array<Residual, area> pdiff{};
        std::array<Residual, area> gx{};
        std::array<Residual, area> gy{};
        for (int const size : {16, 8, 4}) {
            report(
                std::format("opfl_difference_{0}x{0}", size),
                measure(repeats, iterations, [&](int64_t i) {
                    kernels.opfl_difference(
                        {data.a.data() + offset(position(i)), plane_size, size, size},
                        {data.b.data() + offset(position(i + 5)), plane_size, size, size},
                        {.d0 = 1, .d1 = 2},
                        {tmp.data(), size, size, size},
                        {pdiff.data(), size, size, size},
                        depth
                    );
                    return static_cast<uint64_t>(tmp[static_cast<size_t>(size) + 1])
                           + static_cast<uint64_t>(pdiff[static_cast<size_t>(size) + 2]);
                })
            );
        }
        std::ranges::generate(tmp, [n = 0] mutable {
            return static_cast<Residual>(((n++ * 37) % 1537) - 768);
        });
        for (int const size : {16, 8, 4}) {
            report(
                std::format("opfl_gradients_{0}x{0}", size),
                measure(repeats, iterations, [&](int64_t) {
                    kernels.opfl_gradients(
                        {tmp.data(), size, size, size},
                        {gx.data(), size, size, size},
                        {gy.data(), size, size, size}
                    );
                    return static_cast<uint64_t>(gx[static_cast<size_t>(size) + 1])
                           + static_cast<uint64_t>(gy[static_cast<size_t>(size) + 2]);
                })
            );
        }
        for (int const size : {12, 20}) {
            report(
                std::format("refinemv_sad_{0}x{0}", size),
                measure(repeats, iterations, [&](int64_t i) {
                    return static_cast<uint64_t>(kernels.refinemv_sad(
                        {data.a.data() + offset(position(i)), plane_size, size, size},
                        {data.b.data() + offset(position(i + 5)), plane_size, size, size},
                        depth
                    ));
                })
            );
        }
        // BAWP reads its destination. Discard what the previous CPU level left there.
        std::ranges::copy(data.a, data.out.begin());
        for (int const size : {8, 16, 32, 64}) {
            report(
                std::format("apply_bawp_{0}x{0}", size),
                measure(repeats, iterations / (std::max(size, 16) / 16), [&](int64_t i) {
                    PlaneView const
                        block(data.out.data() + offset(position(i)), plane_size, size, size);
                    // The identity model, so that the block is the same on every call.
                    kernels.apply_bawp(block, {.alpha = 256, .beta = 0}, depth);
                    return static_cast<uint64_t>(
                        block.row(size - 1)[static_cast<size_t>(size) - 1]
                    );
                })
            );
        }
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

    // The intra predictors, the directional zones and the IBP blends of a `size` x `size` block,
    // the edge filter and the CfL and statistics kernels of ticket 72.
    // A sample inside the block: what the checksum folds.
    [[nodiscard]] static uint64_t centre(PlaneView block) {
        return block
            .data[(static_cast<ptrdiff_t>(block.height / 2) * block.stride) + (block.width / 2)];
    }

    void intra_wave(int size, int64_t iterations) const {
        PlaneView const dst(data.out.data(), plane_size, size, size);
        // The codec's edges have the rest of their buffer before them; a masked load whose masked
        // lanes lie in an unmapped page (an edge at the start of an allocation) takes a 300 cycle
        // assist, so the edges here start inside the test data.
        constexpr int edge_margin = 64;
        auto const edge_at = [&](std::vector<Sample> const& from, int offset_in, int lead) {
            return nyav2::ConstIntraEdge(
                std::span<Sample const>(
                    from.data() + edge_margin + offset_in,
                    static_cast<size_t>(3 * size) + 8
                ),
                lead
            );
        };
        constexpr std::array<std::pair<nyav2::IntraPredictor, char const*>, 9> predictors{
            {
                {nyav2::IntraPredictor::DcTop, "dc_top"},
                {nyav2::IntraPredictor::DcLeft, "dc_left"},
                {nyav2::IntraPredictor::V, "v"},
                {nyav2::IntraPredictor::H, "h"},
                {nyav2::IntraPredictor::Paeth, "paeth"},
                {nyav2::IntraPredictor::Smooth, "smooth"},
                {nyav2::IntraPredictor::SmoothV, "smooth_v"},
                {nyav2::IntraPredictor::SmoothH, "smooth_h"},
                {nyav2::IntraPredictor::Dc128, "dc_128"},
            },
        };
        for (auto const& [predictor, name] : predictors) {
            report(
                std::format("predict_{}_{}x{}", name, size, size),
                measure(repeats, iterations, [&](int64_t i) {
                    Position const at = position(i);
                    kernels.intra_predictor(predictor)(
                        dst,
                        edge_at(data.a, at.x, 1),
                        edge_at(data.b, at.y, 1),
                        depth
                    );
                    return centre(dst);
                })
            );
        }
        report(
            std::format("predict_z1_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                kernels.predict_directional_z1_idif(
                    dst,
                    edge_at(data.a, at.x, 1),
                    nyav2::directional_dx(40),
                    0,
                    depth
                );
                return centre(dst);
            })
        );
        report(
            std::format("predict_z2_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                kernels.predict_directional_z2_idif(
                    dst,
                    edge_at(data.a, at.x, 2),
                    edge_at(data.b, at.y, 2),
                    {.dx = nyav2::directional_dx(120), .dy = nyav2::directional_dy(120)},
                    0,
                    depth
                );
                return centre(dst);
            })
        );
        report(
            std::format("predict_z3_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                kernels.predict_directional_z3_idif(
                    dst,
                    edge_at(data.b, at.y, 1),
                    nyav2::directional_dy(230),
                    0,
                    depth
                );
                return centre(dst);
            })
        );
        report(
            std::format("blend_ibp_z1_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_ibp_z1(nyav2::ibp_weights(), 3, dst, block_b(i, size));
                return centre(dst);
            })
        );
        report(
            std::format("blend_ibp_z3_{0}x{0}", size),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_ibp_z3(nyav2::ibp_weights(), 3, dst, block_b(i, size));
                return centre(dst);
            })
        );
    }

    void edge_filter(int64_t iterations) const {
        std::vector<Sample> edge(nyav2::intra_edge_max_samples);
        for (int const length : {17, 65, 129}) {
            for (int const strength : {1, 3}) {
                report(
                    std::format("filter_intra_edge_{}_strength{}", length, strength),
                    measure(repeats, iterations, [&](int64_t i) {
                        Position const at = position(i);
                        std::ranges::copy_n(data.a.data() + at.x, length, edge.begin());
                        kernels.filter_intra_edge(
                            std::span<Sample>(edge).first(static_cast<size_t>(length)),
                            strength
                        );
                        return static_cast<uint64_t>(edge[static_cast<size_t>(length) / 2]);
                    })
                );
            }
        }
    }

    // CfL for a `chroma` x `chroma` block of 4:2:0, and the statistics of a `size` block.
    void cfl_and_sums(int chroma, int64_t iterations) {
        int const luma_size = 2 * chroma;
        std::vector<int16_t> ac(static_cast<size_t>(chroma) * static_cast<size_t>(chroma));
        nyav2::CflAcView const ac_view(ac.data(), chroma, chroma, chroma);
        PlaneView const q3(data.out.data(), plane_size, chroma, chroma);
        for (auto const& [filter, name] : {
                 std::pair{nyav2::CflFilter::Default, "default"},
                 std::pair{nyav2::CflFilter::Filter121, "121"},
                 std::pair{nyav2::CflFilter::Colocated, "colocated"},
             }) {
            report(
                std::format("subsample_luma_420_{}_{}x{}", name, chroma, chroma),
                measure(repeats, iterations, [&](int64_t i) {
                    kernels.subsample_luma(
                        block_a(i, luma_size),
                        q3,
                        nyav2::ChromaFormat::Yuv420,
                        filter
                    );
                    return centre(q3);
                })
            );
        }
        report(
            std::format("subtract_luma_average_{0}x{0}", chroma),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.subtract_luma_average(block_a(i, chroma), ac_view, 1000);
                return static_cast<uint64_t>(static_cast<uint16_t>(ac[ac.size() / 2]));
            })
        );
        std::ranges::generate(ac, [n = 0] mutable {
            return static_cast<int16_t>(((n++ * 37) % 2001) - 1000);
        });
        // `predict_cfl` adds to the block: every level starts from the same one.
        for (int y = 0; y < chroma; ++y) {
            std::ranges::copy_n(
                data.b.data() + (static_cast<ptrdiff_t>(y) * plane_size),
                chroma,
                q3.data + (static_cast<ptrdiff_t>(y) * plane_size)
            );
        }
        report(
            std::format("predict_cfl_{0}x{0}", chroma),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.predict_cfl(ac_view, q3, static_cast<int>(i % 41) - 20, depth);
                return centre(q3);
            })
        );
        report(
            std::format("sample_sums_{0}x{0}", chroma),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstPlaneView const plane(data.a.data(), plane_size, plane_size, plane_size);
                nyav2::SampleSums const sums =
                    kernels.sample_sums(plane, at.x, at.y, chroma, chroma);
                return sums.sum_squares + sums.gradient_histogram[2];
            })
        );
        // MHCCP: the luma reference of the picture's own samples, 2 neighbours above and left,
        // with parameters of both the plain and general forms of the fixed-point product.
        auto reference = std::make_unique<nyav2::MhccpReference>();
        reference->above = 2;
        reference->left = 2;
        int const sample_limit = nyav2::max_sample(depth);
        for (size_t y = 0; y < reference->luma.size(); ++y) {
            for (size_t x = 0; x < reference->luma[y].size(); ++x) {
                reference->luma[y][x] = static_cast<uint16_t>(
                    data.a[(y * static_cast<size_t>(plane_size)) + x] % (sample_limit + 1)
                );
            }
        }
        for (auto const& [parameters, name] : {
                 std::pair{nyav2::MhccpParameters{70000, -30000, 40000}, "plain"},
                 std::pair{nyav2::MhccpParameters{1500000, -9000000, 40000}, "general"},
             }) {
            report(
                std::format("predict_mhccp_{}_{}x{}", name, chroma, chroma),
                measure(repeats, iterations, [&](int64_t i) {
                    kernels
                        .predict_mhccp(*reference, parameters, static_cast<int>(i % 3), q3, depth);
                    return centre(q3);
                })
            );
        }
    }

    // The forward and inverse transforms of one size and type, named
    // `<direction>_transform[_<type>]_<width>x<height>`.
    void transform(
        nyav2::TxSize tx_size,
        nyav2::TxType type,
        int width,
        int height,
        int64_t iterations
    ) {
        std::string const kind = type == nyav2::TxType::DctDct ? "" : transform_type_name(type);
        nyav2::ForwardTransformParams const params{
            .tx_size = tx_size,
            .tx_type = type,
            .bit_depth = depth,
            .lossless = false,
            .use_ddt = false,
        };
        report(
            std::format("forward_transform{2}_{0}x{1}", width, height, kind),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstResidualView const
                    residual(data.residual.data() + offset(at), plane_size, width, height);
                kernels.forward_transform_2d(residual, data.coeffs, params);
                return static_cast<uint64_t>(static_cast<uint32_t>(data.coeffs[1]));
            })
        );
        nyav2::Inverse2dParams const inverse_params{
            .tx_size = tx_size,
            .tx_type = type,
            .bit_depth = depth,
            .eob = 1,
            .lossless = false,
            .use_ddt = false,
        };
        auto const coded = static_cast<size_t>(nyav2::coded_tx_width(tx_size))
                           * static_cast<size_t>(nyav2::coded_tx_height(tx_size));
        report(
            std::format("inverse_transform{2}_add_{0}x{1}", width, height, kind),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                // A block of a moderate quantizer: the first coefficients of the data.
                std::span<int32_t const> const coeffs =
                    std::span{data.transformed}.subspan(static_cast<size_t>(i % 8) * 1024, coded);
                PlaneView const dest(data.out.data() + offset(at), plane_size, width, height);
                kernels.inverse_transform_2d_add(coeffs, dest, inverse_params);
                return static_cast<uint64_t>(dest.data[1]);
            })
        );
    }

    // The secondary transform of one kernel shape: the 16 inputs of 4xN blocks, the 48 inputs
    // of 8x8 and larger ones.
    void secondary(int size_class, int64_t iterations) {
        auto const inputs = static_cast<size_t>(nyav2::stx_input_count(size_class));
        auto const outputs = static_cast<size_t>(nyav2::stx_output_count(size_class));
        std::array<int32_t, nyav2::ist_8x8_width> result{};
        report(
            std::format("forward_secondary_class{}", size_class),
            measure(repeats, iterations, [&](int64_t i) {
                auto const at = static_cast<size_t>(i % 64) * 64;
                kernels.forward_secondary_transform(
                    std::span{data.transformed}.subspan(at, inputs),
                    result,
                    static_cast<int>(i % 7),
                    static_cast<int>(i % 3),
                    size_class,
                    depth
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(result[1]));
            })
        );
        report(
            std::format("inverse_secondary_class{}", size_class),
            measure(repeats, iterations, [&](int64_t i) {
                auto const at = static_cast<size_t>(i % 64) * 64;
                kernels.inverse_secondary_transform(
                    std::span{data.transformed}.subspan(at, outputs),
                    result,
                    static_cast<int>(i % 7),
                    static_cast<int>(i % 3),
                    size_class,
                    depth
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(result[1]));
            })
        );
    }

    // Weights 0 to 64 in a fixed pattern.
    static void fill_mask(std::vector<nyav2::MaskWeight>& mask) {
        for (size_t i = 0; i < mask.size(); ++i) {
            mask[i] = static_cast<nyav2::MaskWeight>((i * 5) % 65);
        }
    }

    // A `side` x `side` compound block: both sub-pixel passes, a warp, then the two combinations.
    void inter(int side, int64_t iterations) {
        int const source_side = side + nyav2::subpel_taps - 1;
        auto const count = static_cast<size_t>(side) * static_cast<size_t>(side);
        std::vector<nyav2::InterIntermediate> im(
            static_cast<size_t>(side) * static_cast<size_t>(source_side)
        );
        std::vector<nyav2::InterPred> pred0(count);
        std::vector<nyav2::InterPred> pred1(count);
        std::vector<nyav2::MaskWeight> mask(count);
        nyav2::InterIntermediateView const im_view(im.data(), side, side, source_side);
        nyav2::InterPredView const view0(pred0.data(), side, side, side);
        nyav2::InterPredView const view1(pred1.data(), side, side, side);
        nyav2::MaskView const mask_view(mask.data(), side, side, side);
        // Wedge masks exist for 16x16 and the smaller blocks; the wider ones get a pattern that
        // has every weight.
        if (side == 16) {
            nyav2::wedge_mask(nyav2::BlockSize::Block16x16, 5, 0, mask_view);
        } else {
            fill_mask(mask);
        }
        PlaneView const dst(data.out.data(), plane_size, side, side);
        nyav2::SubpelKernel const kernel =
            nyav2::subpel_kernel(nyav2::InterpFilter::EightTap, side, 5);
        auto const source = [&](int64_t i) {
            Position const at = position(i);
            return ConstPlaneView(data.a.data() + offset(at), plane_size, source_side, source_side);
        };
        report(
            std::format("convolve_compound_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.convolve_horizontal(source(i), kernel, im_view, depth);
                kernels.convolve_vertical_compound(im_view, kernel, view0, depth);
                return static_cast<uint64_t>(
                    static_cast<uint32_t>(pred0[static_cast<size_t>(i) % count])
                );
            })
        );
        nyav2::WarpModel model;
        model.params = {32768, -16384, 66000, 300, -500, 65000};
        nyav2::InterRounding const rounding = nyav2::inter_rounding(depth, true);
        ConstPlaneView const ref(data.b.data(), plane_size, plane_size, plane_size);
        report(
            std::format("warp_affine_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                nyav2::WarpTarget const target{.pred = view1, .x = at.x, .y = at.y, .sub = {}};
                kernels.warp_affine(ref, model, target, rounding);
                return static_cast<uint64_t>(
                    static_cast<uint32_t>(pred1[static_cast<size_t>(i) % count])
                );
            })
        );
        report(
            std::format("compound_average_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.compound_average(view0, view1, 4 + static_cast<int>(i % 9), dst, depth);
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        report(
            std::format("blend_compound_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_compound(dst, view0, view1, mask_view, {}, depth);
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        // A chroma block of a 4:2:0 stream: the mask covers twice the plane's samples.
        std::vector<nyav2::MaskWeight> luma_mask(count * 4);
        int const luma_side = side * 2;
        nyav2::MaskView const luma_mask_view(luma_mask.data(), luma_side, luma_side, luma_side);
        if (side == 16) {
            nyav2::wedge_mask(nyav2::BlockSize::Block32x32, 5, 0, luma_mask_view);
        } else {
            fill_mask(luma_mask);
        }
        report(
            std::format("blend_compound_{0}x{0}_420", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_compound(dst, view0, view1, luma_mask_view, {.x = 1, .y = 1}, depth);
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        ConstPlaneView const intra(data.b.data(), plane_size, side, side);
        report(
            std::format("blend_inter_intra_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_inter_intra(dst, intra, mask_view, {});
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        // The extended filter: a block of 16x16 with four boxes, each the whole plane.
        std::vector<nyav2::WarpBox> const boxes(
            nyav2::warp_box_count(side, side),
            nyav2::WarpBox{
                .first_x = 0,
                .first_y = 0,
                .last_x = plane_size - 1,
                .last_y = plane_size - 1,
            }
        );
        report(
            std::format("warp_extended_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                nyav2::WarpTarget const target{.pred = view1, .x = at.x, .y = at.y, .sub = {}};
                kernels.warp_extended(ref, model, target, {}, boxes, rounding);
                return static_cast<uint64_t>(
                    static_cast<uint32_t>(pred1[static_cast<size_t>(i) % count])
                );
            })
        );
    }

    // The two sub-pixel passes of one `side` x `side` block, each on its own.
    void subpel(int side, int64_t iterations) {
        int const source_side = side + nyav2::subpel_taps - 1;
        auto const count = static_cast<size_t>(side) * static_cast<size_t>(side);
        std::vector<nyav2::InterIntermediate> im(
            static_cast<size_t>(side) * static_cast<size_t>(source_side)
        );
        std::vector<nyav2::InterPred> pred(count);
        nyav2::InterIntermediateView const im_view(im.data(), side, side, source_side);
        PlaneView const dst(data.out.data(), plane_size, side, side);
        nyav2::InterPredView const pred_view(pred.data(), side, side, side);
        nyav2::SubpelKernel const kernel =
            nyav2::subpel_kernel(nyav2::InterpFilter::EightTap, side, 5);
        auto const source = [&](int64_t i) {
            Position const at = position(i);
            return ConstPlaneView(data.a.data() + offset(at), plane_size, source_side, side);
        };
        // The vertical passes read an intermediate array of real values.
        kernels.convolve_horizontal(
            ConstPlaneView(data.a.data(), plane_size, source_side, source_side),
            kernel,
            im_view,
            depth
        );
        report(
            std::format("convolve_horizontal_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                nyav2::InterIntermediateView const rows(im.data(), side, side, side);
                kernels.convolve_horizontal(source(i), kernel, rows, depth);
                return static_cast<uint64_t>(
                    static_cast<uint16_t>(im[static_cast<size_t>(i) % count])
                );
            })
        );
        report(
            std::format("convolve_vertical_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.convolve_vertical(im_view, kernel, dst, depth);
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        report(
            std::format("convolve_vertical_compound_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                kernels.convolve_vertical_compound(im_view, kernel, pred_view, depth);
                return static_cast<uint64_t>(
                    static_cast<uint32_t>(pred[static_cast<size_t>(i) % count])
                );
            })
        );
    }

    // One motion search grid of 8x8 cells over a 64x64 area, and the 2x2 downsampling of it.
    void block_match(int64_t iterations) {
        std::array<uint32_t, nyav2::sad_grid_max_cells> sads{};
        for (int const rows : {8, 4}) {
            report(
                std::format("sad_grid_64x64_rows{}", rows),
                measure(repeats, iterations, [&](int64_t i) {
                    Position const at = position(i);
                    Position const other = position(i + 5);
                    int const height = 64 / (8 / rows);
                    ConstPlaneView const a(data.a.data() + offset(at), plane_size, 64, height);
                    ConstPlaneView const b(data.b.data() + offset(other), plane_size, 64, height);
                    kernels.sad_grid(a, b, rows, sads);
                    return uint64_t{sads[static_cast<size_t>(i) % 64]};
                })
            );
        }
        constexpr int positions = nyav2::sad_grid_row_max_positions;
        constexpr auto row_cells =
            static_cast<size_t>(positions) * static_cast<size_t>(nyav2::sad_grid_max_cells);
        std::array<uint32_t, row_cells> row_sads{};
        for (int const rows : {8, 4}) {
            report(
                std::format("sad_grid_row_64x64_rows{}_x{}", rows, positions),
                measure(repeats, iterations, [&](int64_t i) {
                    Position const at = position(i);
                    Position const other = position(i + 5);
                    int const height = 64 / (8 / rows);
                    ConstPlaneView const a(data.a.data() + offset(at), plane_size, 64, height);
                    ConstPlaneView const
                        b(data.b.data() + offset(other), plane_size, 64 + positions - 1, height);
                    kernels.sad_grid_row(a, b, rows, positions, row_sads);
                    return uint64_t{row_sads[static_cast<size_t>(i) % 64]};
                })
            );
        }
        report("downsample_2x2_64x64", measure(repeats, iterations, [&](int64_t i) {
                   PlaneView const half(data.out.data(), plane_size, 32, 32);
                   kernels.downsample_2x2(block_a(i, 64), half);
                   return static_cast<uint64_t>(half.data[i % 32]);
               }));
    }

    // The dequantizer, the scaling the trellis quantizers start from and the reconstruction
    // error they are judged by, for one transform of `count` coefficients (the TCQ shifts of a
    // 32x32 transform).
    void quant(int count, int64_t iterations) const {
        auto const n = static_cast<size_t>(count);
        auto const block = [n](int64_t i) {
            return (static_cast<size_t>(i) % 8) * n;
        };
        std::array<int32_t, 2> const dequant{1200, 1500};
        report(
            std::format("dequantize_block_{}", count),
            measure(repeats, iterations, [&](int64_t i) {
                size_t const at = block(i);
                std::span<nyav2::Coeff> const out = std::span{data.dequantized}.subspan(at, n);
                kernels.dequantize_block(
                    std::span{data.levels}.subspan(at, n),
                    dequant,
                    {},
                    2,
                    depth,
                    out
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(out[n / 2]));
            })
        );
        report(
            std::format("scale_coefficients_{}", count),
            measure(repeats, iterations, [&](int64_t i) {
                size_t const at = block(i);
                std::span<int64_t> const out = std::span{data.scaled}.subspan(at, n);
                kernels.scale_coefficients(
                    std::span{data.transformed}.subspan(at, n),
                    std::span{data.steps}.subspan(at, n),
                    14,
                    out
                );
                return static_cast<uint64_t>(out[n / 2]);
            })
        );
        report(std::format("coeff_error_{}", count), measure(repeats, iterations, [&](int64_t i) {
                   size_t const at = block(i);
                   nyav2::CoeffError const e = kernels.coeff_error(
                       std::span{data.transformed}.subspan(at, n),
                       std::span{data.dequantized}.subspan(at, n)
                   );
                   return static_cast<uint64_t>(e.error) + static_cast<uint64_t>(e.energy);
               }));
    }

    // The plain rounding passes of the quantizers (Quant/rounding.hpp) for one transform of
    // `count` coefficients: scaled values that lie where a moderate quantizer's do (most below
    // one level, a few far above), a random scan and the uniform dead-zone offset.
    void rounding(int count, int64_t iterations) const {
        auto const n = static_cast<size_t>(count);
        constexpr size_t total = size_t{8} * 1024;
        std::mt19937 rng(23); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
        std::vector<int64_t> scaled(total);
        std::ranges::generate(scaled, [&] {
            auto const v = static_cast<int64_t>(rng() % 100'000);
            return (rng() % 4) == 0 ? v * 20 : v / 100;
        });
        std::vector<int16_t> iscan(total);
        for (size_t i = 0; i < total; ++i) {
            iscan[i] = static_cast<int16_t>(i % n);
        }
        std::vector<int32_t> level0(total);
        std::vector<int32_t> level1(total);
        std::vector<uint8_t> quantizer(total);
        std::ranges::generate(quantizer, [&] {
            return static_cast<uint8_t>(rng() % 2);
        });
        nyav2::RoundingOffsets const offsets{.per_position = {}, .uniform = 85};
        auto const block = [n](int64_t i) {
            return (static_cast<size_t>(i) % 8) * n;
        };
        report(
            std::format("scan_end_scaled_{}", count),
            measure(repeats, iterations, [&](int64_t i) {
                size_t const at = block(i);
                return static_cast<uint64_t>(kernels.scan_end_scaled(
                    std::span{scaled}.subspan(at, n),
                    std::span{iscan}.subspan(at, n),
                    256 - 85
                ));
            })
        );
        report(
            std::format("round_plain_levels_{}", count),
            measure(repeats, iterations, [&](int64_t i) {
                size_t const at = block(i);
                std::span<int32_t> const out = std::span{level0}.subspan(at, n);
                kernels.round_plain_levels(
                    std::span{data.transformed}.subspan(at, n),
                    std::span{scaled}.subspan(at, n),
                    offsets,
                    out
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(out[n / 2]));
            })
        );
        report(
            std::format("round_tcq_levels_{}", count),
            measure(repeats, iterations, [&](int64_t i) {
                size_t const at = block(i);
                kernels.round_tcq_levels(
                    std::span{scaled}.subspan(at, n),
                    offsets,
                    std::span{level0}.subspan(at, n),
                    std::span{level1}.subspan(at, n)
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(level1[at + (n / 2)]));
            })
        );
        report(std::format("tcq_indices_{}", count), measure(repeats, iterations, [&](int64_t i) {
                   size_t const at = block(i);
                   std::span<int32_t> const out = std::span{level1}.subspan(at, n);
                   kernels.tcq_indices(
                       std::span{data.levels}.subspan(at, n),
                       std::span{quantizer}.subspan(at, n),
                       out
                   );
                   return static_cast<uint64_t>(static_cast<uint32_t>(out[n / 2]));
               }));
    }

    // The exact rate of the levels of a 32x32 luma TCQ block whose first `count` scan positions
    // hold them, half of them zero and the others falling from six at the start of the scan to
    // one at its end, as a moderate quantizer leaves them. `level_map_rate` is the kernel
    // alone (Entropy/level_map_rate.hpp), `coeff_rate_map` the whole rate with it and
    // `coeff_rate_scan` the rate by the walk along the scan, which is the same code at every
    // CPU level and is what a short block takes.
    void level_rates(int count, int64_t iterations) const {
        auto const fc = std::make_unique<nyav2::FrameContext>();
        nyav2::init_default(*fc, 120, false);
        auto const tables = std::make_unique<nyav2::CoeffRateTables>();
        static_cast<void>(tables->refresh(*fc));
        std::array<uint8_t, 16> const neighbours{};
        // A fixed seed: every build must time the same inputs.
        std::mt19937 rng(41); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
        std::vector<nyav2::Coeff> coeff(size_t{32} * 32);
        nyav2::CoeffBlock const block{
            .coeffs = coeff,
            .tx_size = nyav2::TxSize::Tx32x32,
            .tx_type = nyav2::TxType::DctDct,
            .plane = 0,
            .plane_bsize = nyav2::BlockSize::Block64x64,
            .neighbours =
                {.above = std::span{neighbours}.first(8), .left = std::span{neighbours}.first(8)},
            .flags = {.allow_tcq = true},
        };
        nyav2::CoeffRateContext const ctx = nyav2::coeff_rate_context(*tables, block);
        std::span<int16_t const> const scan = ctx.scan.scan;
        for (int c = 0; c < count; ++c) {
            int const top = std::max(1, 6 - ((6 * c) / count));
            int level =
                rng() % 2 != 0 ? 1 + static_cast<int>(rng() % static_cast<unsigned>(top)) : 0;
            if (c == count - 1) {
                level = 1;
            }
            coeff[static_cast<size_t>(scan[static_cast<size_t>(c)])] =
                rng() % 2 != 0 ? -level : level;
        }
        // The quantizer of each position: bit 1 of the decoder's state before it.
        std::vector<uint8_t> quantizer(coeff.size());
        int state = 0;
        for (int c = count - 1; c >= 0; --c) {
            auto const pos = static_cast<size_t>(scan[static_cast<size_t>(c)]);
            quantizer[pos] = static_cast<uint8_t>((state / 2) % 2);
            state = nyav2::next_tcq_state(state, std::abs(coeff[pos]));
        }
        int const last_pos = scan[static_cast<size_t>(count - 1)];
        int const diagonals = (last_pos / 32) + (last_pos % 32) + 1;
        int const rows = std::min(32, diagonals);
        auto const& base = tables->base[static_cast<size_t>(ctx.txs_ctx)];
        auto const& base_lf = tables->base_lf[static_cast<size_t>(ctx.txs_ctx)];
        nyav2::LevelMapArgs const args{
            .coeff = coeff,
            .scan = ctx.scan,
            .quantizer = quantizer,
            .base = {base[0][0].data(), base.size() * 2 * nyav2::level_map_symbols},
            .br = {tables->br[0].data(), tables->br.size() * nyav2::level_map_symbols},
            .base_lf = {base_lf[0][0].data(), base_lf.size() * 2 * nyav2::level_map_lf_symbols},
            .br_lf = {tables->br_lf[0].data(), tables->br_lf.size() * nyav2::level_map_symbols},
            .bwl = ctx.bwl,
            .height = ctx.height,
            .plane = 0,
            .tcq = true,
            .rows = rows,
            .cols = rows,
            .last = count - 1,
        };
        std::vector<uint8_t> levels(nyav2::level_map_extent(ctx.bwl, rows));
        std::array<uint32_t, 32> escapes{};
        report(std::format("level_map_rate_{}", count), measure(repeats, iterations, [&](int64_t) {
                   std::ranges::fill(levels, uint8_t{0});
                   nyav2::LevelMapRate const rate = kernels.level_map_rate(args, levels, escapes);
                   return static_cast<uint64_t>(rate.rate) + static_cast<uint64_t>(rate.nonzero)
                          + escapes[0];
               }));
        nyav2::NonZeroRange const range{.first = 0, .end = count};
        report(std::format("coeff_rate_map_{}", count), measure(repeats, iterations, [&](int64_t) {
                   return static_cast<uint64_t>(
                       nyav2::coeff_rate(ctx, block, range, kernels.level_map_rate, quantizer)
                           .total()
                           .value
                   );
               }));
        report(std::format("coeff_rate_scan_{}", count), measure(repeats, iterations, [&](int64_t) {
                   return static_cast<uint64_t>(
                       nyav2::coeff_rate(ctx, block, range).total().value
                   );
               }));
    }

    // The inference kernels of the decision models: a dense layer's dot product of `length`
    // inputs, and a convolution row of 32 outputs with 3 taps at stride 1 and at stride 2 (each
    // call starts from fresh accumulators, copied in, so that they cannot overflow).
    void nn(int length, int64_t iterations) const {
        auto const n = static_cast<size_t>(length);
        report(std::format("nn_dot_{}", length), measure(repeats, iterations, [&](int64_t i) {
                   size_t const at = static_cast<size_t>(i % 8) * 128;
                   return static_cast<uint64_t>(static_cast<uint32_t>(kernels.nn_dot(
                       std::span{data.nn_activations}.subspan(at, n),
                       std::span{data.nn_weights}.subspan(at, n)
                   )));
               }));
    }

    void nn_conv_row(int stride, int64_t iterations) const {
        constexpr size_t outputs = 32;
        constexpr size_t taps = 3;
        report(
            std::format("nn_conv_row_{}x{}_s{}", outputs, taps, stride),
            measure(repeats, iterations, [&](int64_t i) {
                auto const row = static_cast<size_t>(i % 8);
                std::array<int32_t, outputs> acc{};
                std::copy_n(data.nn_start.data() + (row * outputs), outputs, acc.begin());
                kernels.nn_conv_row(
                    acc,
                    std::span{data.nn_activations}
                        .subspan(row * 128, ((outputs - 1) * static_cast<size_t>(stride)) + taps),
                    std::span{data.nn_weights}.subspan(row * 128, taps),
                    stride
                );
                return static_cast<uint64_t>(static_cast<uint32_t>(acc[outputs / 2]));
            })
        );
    }

    // The decision models whole (Codec/learned_models.hpp), as a policy would call them per
    // block: the integer features of a block, and the inference on them with this table's
    // kernels. The transform type rows cover both of a size's networks and the 16 products.
    void learned_tx(
        nyav2::LearnedModels const& models,
        nyav2::TxSize size,
        int64_t iterations
    ) const {
        int const width = nyav2::tx_width(size);
        int const height = nyav2::tx_height(size);
        auto const view = [&](int64_t i) {
            return ConstResidualView(
                data.residual.data() + offset(position(i)),
                plane_size,
                width,
                height
            );
        };
        report(
            std::format("learned_tx_inputs_{}x{}", width, height),
            measure(repeats, iterations, [&](int64_t i) {
                nyav2::TxTypeNetInputs const inputs = nyav2::tx_type_net_inputs(view(i));
                return static_cast<uint64_t>(static_cast<uint32_t>(inputs.horizontal[0]))
                       + static_cast<uint32_t>(inputs.vertical[1]);
            })
        );
        nyav2::LearnedScratch scratch(models.scratch_size());
        std::optional<nyav2::TxTypeNets> const covered = nyav2::avm_tx_type_nets(size);
        if (!covered.has_value()) {
            return;
        }
        nyav2::TxTypeNets const& nets = *covered;
        std::array<nyav2::TxTypeNetInputs, 8> inputs{};
        for (size_t i = 0; i < inputs.size(); ++i) {
            inputs[i] = nyav2::tx_type_net_inputs(view(static_cast<int64_t>(i * 9)));
        }
        nyav2::NnKernels const nn = nyav2::nn_kernels(kernels);
        report(
            std::format("learned_tx_scores_{}x{}", width, height),
            measure(repeats, iterations, [&](int64_t i) {
                std::array<int32_t, nyav2::tx_type_count> scores{};
                nyav2::tx_type_scores(
                    models,
                    nn,
                    nets,
                    inputs[static_cast<size_t>(i % 8)],
                    scratch,
                    scores
                );
                return static_cast<uint64_t>(
                    static_cast<uint32_t>(scores[0]) ^ static_cast<uint32_t>(scores[15])
                );
            })
        );
    }

    void learned_block(nyav2::LearnedModels const& models, int side, int64_t iterations) const {
        nyav2::DecisionPicture picture;
        picture.qindex = 150;
        picture.bit_depth = depth;
        nyav2::BlockFeatures block;
        block.picture = &picture;
        block.luma.variance = 1600;
        block.rect.size = nyav2::BlockSize::Block8x8;
        if (side == 64) {
            block.rect.size = nyav2::BlockSize::Block64x64;
        } else if (side == 32) {
            block.rect.size = nyav2::BlockSize::Block32x32;
        } else if (side == 16) {
            block.rect.size = nyav2::BlockSize::Block16x16;
        }
        nyav2::LearnedScratch scratch(models.scratch_size());
        nyav2::NnKernels const nn = nyav2::nn_kernels(kernels);
        std::array<int32_t, nyav2::partition_mlp_inputs> partition{};
        std::array<int32_t, nyav2::intra_mode_mlp_inputs> intra{};
        report(
            std::format("learned_partition_features_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                block.source[0] = block_a(i, side);
                nyav2::partition_mlp_features(block, {}, partition);
                return static_cast<uint64_t>(static_cast<uint32_t>(partition[3] + partition[32]));
            })
        );
        report(
            std::format("learned_intra_features_{0}x{0}", side),
            measure(repeats, iterations, [&](int64_t i) {
                block.source[0] = block_a(i, side);
                nyav2::intra_mode_mlp_features(block, {}, intra);
                return static_cast<uint64_t>(static_cast<uint32_t>(intra[3] + intra[40]));
            })
        );
        if (side != 32) {
            return;
        }
        // The inferences do not depend on the block size: once.
        report("learned_partition_mlp", measure(repeats, iterations, [&](int64_t i) {
                   partition[nyav2::partition_mlp_none_cost_input] =
                       static_cast<int32_t>(static_cast<uint64_t>(i) & 0xFFFFU);
                   std::array<int32_t, 4> scores{};
                   models.run(nyav2::AvmModel::PartitionMlpKey, nn, partition, scratch, scores);
                   return static_cast<uint64_t>(
                       static_cast<uint32_t>(scores[0]) ^ static_cast<uint32_t>(scores[3])
                   );
               }));
        report("learned_intra_mode_mlp", measure(repeats, iterations, [&](int64_t i) {
                   intra[0] = static_cast<int32_t>(static_cast<uint64_t>(i) & 0xFFFU);
                   std::array<int32_t, 13> scores{};
                   models.run(nyav2::AvmModel::IntraModeMlp, nn, intra, scratch, scores);
                   return static_cast<uint64_t>(
                       static_cast<uint32_t>(scores[0]) ^ static_cast<uint32_t>(scores[12])
                   );
               }));
    }

    // The TCQ search over the first `count` scan positions of a 32x32 luma transform, on
    // synthetic coefficients: levels that fall off along the scan, both quantizers' points
    // around each and zero, and a start (a last coefficient) at every non-zero position.
    void trellis(int count, int64_t iterations) const {
        auto const fc = std::make_unique<nyav2::FrameContext>();
        nyav2::init_default(*fc, 120, false);
        auto const tables = std::make_unique<nyav2::CoeffRateTables>();
        static_cast<void>(tables->refresh(*fc));
        auto const trellis = std::make_unique<nyav2::TcqTrellis>();
        auto const scratch = std::make_unique<nyav2::TcqScratch>();
        std::vector<nyav2::Coeff> const zeros(size_t{32} * 32);
        std::array<uint8_t, 16> const neighbours{};
        nyav2::CoeffBlock const syntax{
            .coeffs = zeros,
            .tx_size = nyav2::TxSize::Tx32x32,
            .tx_type = nyav2::TxType::DctDct,
            .plane = 0,
            .plane_bsize = nyav2::BlockSize::Block64x64,
            .neighbours =
                {.above = std::span{neighbours}.first(8), .left = std::span{neighbours}.first(8)},
            .flags = {.allow_tcq = true},
        };
        nyav2::CoeffRateContext const ctx = nyav2::coeff_rate_context(*tables, syntax);
        std::vector<nyav2::TcqCoefficient> coeffs(static_cast<size_t>(count));
        // A fixed seed: every build must time the same inputs.
        std::mt19937 rng(29); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
        constexpr int64_t delta_range = 4'194'304; // 2^22
        auto const in = [&](int64_t const low, int64_t const high) {
            return std::uniform_int_distribution<int64_t>(low, high)(rng);
        };
        for (int c = 0; c < count; ++c) {
            auto& k = coeffs[static_cast<size_t>(c)];
            int const pos = ctx.scan.scan[static_cast<size_t>(c)];
            auto const width = static_cast<int>(1U << static_cast<unsigned>(ctx.bwl));
            int const max_level = nyav2::coeff_max_level(
                nyav2::lf_limits(pos / width, pos % width, ctx.cls, 0),
                0
            );
            int32_t const base =
                static_cast<int32_t>(in(0, std::max<int64_t>(1, 12 - ((12 * c) / count))));
            k.pos = static_cast<int16_t>(pos);
            k.sign = 512;
            for (size_t q = 0; q < 2; ++q) {
                std::array<int32_t, 3> const levels{0, base + 1, base + 2};
                k.count[q] = 3;
                for (size_t i = 0; i < 3; ++i) {
                    nyav2::SplitLevel const split =
                        nyav2::split_level(levels[i], max_level, true);
                    k.level[i][q] = levels[i];
                    k.coded[i][q] = static_cast<uint8_t>(split.coded);
                    k.escape[i][q] = levels[i] != 0 ? split.escape : -1;
                    k.delta[i][q] = levels[i] == 0 ? 0 : -in(0, delta_range);
                }
            }
            k.start_count = 2;
            for (size_t i = 0; i < 2; ++i) {
                int32_t const level = base + 1 + static_cast<int32_t>(i);
                k.start_level[i] = level;
                k.start_coded[i] =
                    static_cast<uint8_t>(nyav2::split_level(level, max_level, true).coded);
                k.start_rate[i] = static_cast<int32_t>(in(2048, 6144));
                k.start_hr[i] = 0;
                k.start_cost[i] = in(-delta_range, delta_range);
            }
            k.start_bound = std::min(k.start_cost[0], k.start_cost[1]) - 1;
        }
        nyav2::TcqSearchArgs const args{
            .rate = &ctx,
            .coeffs = coeffs,
            .rdmult = 3000,
            .exact_contexts = true,
        };
        report(std::format("tcq_search_{}", count), measure(repeats, iterations, [&](int64_t) {
                   nyav2::TcqSearchResult const r = kernels.tcq_search(args, *trellis, *scratch);
                   return static_cast<uint64_t>(r.best_state) + static_cast<uint64_t>(r.rate);
               }));
    }

    // The two kernels of the whole-block TCQ search (Quant/tcq_block_search.hpp) over the first
    // `count` scan positions of a 32x32 luma transform, on levels that fall off along the
    // scan as a moderate quantizer leaves them. `tcq_search_<count>` is the exact trellis on
    // the same number of positions, without the pass that fills its coefficients.
    void block_walk(int count, int64_t iterations) const {
        auto const fc = std::make_unique<nyav2::FrameContext>();
        nyav2::init_default(*fc, 120, false);
        auto const tables = std::make_unique<nyav2::CoeffRateTables>();
        static_cast<void>(tables->refresh(*fc));
        auto const scratch = std::make_unique<nyav2::TcqBlockScratch>();
        std::vector<nyav2::Coeff> const zeros(size_t{32} * 32);
        std::array<uint8_t, 16> const neighbours{};
        nyav2::CoeffBlock const syntax{
            .coeffs = zeros,
            .tx_size = nyav2::TxSize::Tx32x32,
            .tx_type = nyav2::TxType::DctDct,
            .plane = 0,
            .plane_bsize = nyav2::BlockSize::Block64x64,
            .neighbours =
                {.above = std::span{neighbours}.first(8), .left = std::span{neighbours}.first(8)},
            .flags = {.allow_tcq = true},
        };
        nyav2::CoeffRateContext const ctx = nyav2::coeff_rate_context(*tables, syntax);
        // A fixed seed: every build must time the same inputs.
        std::mt19937 rng(37); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
        constexpr std::array<int32_t, 2> dequant{160, 200};
        constexpr int log_scale = 1; // `tx_scale` of a 32x32 transform
        constexpr int64_t level_units = 16;
        std::vector<nyav2::Coeff> coeff(size_t{32} * 32);
        std::vector<int32_t> steps(size_t{32} * 32, dequant[1]);
        steps[0] = dequant[0];
        std::vector<int64_t> scaled(size_t{32} * 32);
        for (int c = 0; c < count; ++c) {
            // Up to six levels at the start of the scan, one at the end of the search: a
            // level is 2^(3 + log_scale) coefficient units per step.
            int64_t const top =
                (dequant[1] * std::max<int64_t>(1, 6 - ((6 * c) / count))) / level_units;
            coeff[static_cast<size_t>(ctx.scan.scan[static_cast<size_t>(c)])] =
                static_cast<nyav2::Coeff>(std::uniform_int_distribution<int64_t>(-top, top)(rng));
        }
        nyav2::scale_coefficients(
            coeff,
            steps,
            nyav2::quant_table_bits + log_scale + 1 + nyav2::rounding_bits,
            scaled
        );
        nyav2::TcqBlockArgs const args{
            .rate = &ctx,
            .coeff = coeff,
            .scaled = scaled,
            .dequant = dequant,
            .step = {},
            .log_scale = log_scale,
            .depth = nyav2::BitDepth::Ten,
            .end = count,
            .rdmult = 1'500'000,
            .dc_only = true,
        };
        // A search first: each kernel is then timed alone on the scratch it left.
        std::vector<int32_t> levels(size_t{32} * 32);
        std::vector<uint8_t> states(size_t{32} * 32);
        static_cast<void>(
            nyav2::tcq_block_search(args, {}, *scratch, {.level = levels, .state = states})
        );
        report(
            std::format("tcq_block_candidates_{}", count),
            measure(repeats, iterations, [&](int64_t) {
                kernels.tcq_block_candidates(args, *scratch);
                return static_cast<uint64_t>(scratch->zero[0]) + scratch->fixed[0][2];
            })
        );
        report(std::format("tcq_block_walk_{}", count), measure(repeats, iterations, [&](int64_t) {
                   kernels.tcq_block_walk(args, *scratch);
                   return static_cast<uint64_t>(scratch->cost[0]) + scratch->from[0][0];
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

    // The block `i` of the CDEF input window, `size` square, with its border around it.
    [[nodiscard]] ConstPlaneView cdef_block(int64_t i, int size) const {
        int const per_row = cdef_window_side / size;
        auto const column = static_cast<ptrdiff_t>(i % per_row);
        auto const row = static_cast<ptrdiff_t>((i / per_row) % per_row);
        ptrdiff_t const origin = nyav2::cdef_hborder + (column * size)
                                 + ((nyav2::cdef_vborder + (row * size)) * nyav2::cdef_bstride);
        return {data.filters.cdef.data() + origin, nyav2::cdef_bstride, size, size};
    }

    void temporal_filter(int64_t iterations) const {
        // A 16x16 block of the filter, 10 bit, at its usual strength, and the mean of a 64x64
        // area.
        auto& count = data.filters.filter_count;
        auto& total = data.filters.filter_total;
        report("filter_add_16x16", measure(repeats, iterations, [&](int64_t i) {
                   nyav2::FilterCountView const sums_count(count.data(), 64, 16, 16);
                   nyav2::FilterTotalView const sums_total(total.data(), 64, 16, 16);
                   kernels.filter_add(block_a(i, 16), block_b(i, 16), sums_count, sums_total, 2, 7);
                   return static_cast<uint64_t>(count[0]) + total[255];
               }));
        PlaneView const target(data.out.data(), plane_size, 64, 64);
        report("filter_finish_64x64", measure(repeats, iterations / 16, [&](int64_t) {
                   kernels.filter_finish(
                       nyav2::ConstFilterCountView(count.data(), 64, 64, 64),
                       nyav2::ConstFilterTotalView(total.data(), 64, 64, 64),
                       target
                   );
                   return static_cast<uint64_t>(target.data[0])
                          + target.data[(64 * plane_size) - 1];
               }));
    }

    void restoration(int64_t iterations) const {
        auto const& filter = data.filters.wiener_filter;
        // A block of the 10 bit plane with the four samples around it that a luma tap reads.
        auto const source = [&](int64_t i, int size) {
            Position const at = position(i);
            return ConstPlaneView(
                data.a.data() + offset(at) + (4 * static_cast<ptrdiff_t>(plane_size)) + 4,
                plane_size,
                size,
                size
            );
        };
        for (int const size : {8, 4}) {
            PlaneView const dst(data.out.data(), plane_size, size, size);
            nyav2::NonsepFilterConfig const luma = nyav2::wienerns_filter_config(false);
            report(
                std::format("convolve_nonsep_luma_{0}x{0}", size),
                measure(repeats, iterations, [&](int64_t i) {
                    kernels.convolve_nonsep(dst, source(i, size), luma, filter, depth);
                    return static_cast<uint64_t>(dst.data[0]) + dst.data[size - 1];
                })
            );
            nyav2::NonsepFilterConfig const chroma = nyav2::wienerns_filter_config(true);
            report(
                std::format("convolve_nonsep_dual_chroma_{0}x{0}", size),
                measure(repeats, iterations, [&](int64_t i) {
                    kernels.convolve_nonsep_dual(
                        dst,
                        source(i, size),
                        source(i + 3, size),
                        chroma,
                        filter,
                        depth
                    );
                    return static_cast<uint64_t>(dst.data[0]) + dst.data[size - 1];
                })
            );
        }
        // The classifier of a 64x64 region, with the transform skip of every 4x4 block set.
        auto const lut = nyav2::make_pc_wiener_qval_lut(5000, depth);
        std::vector<uint8_t> tskip(256, 1);
        std::vector<uint8_t> found(256);
        report("pc_wiener_classify_64x64", measure(repeats, iterations / 16, [&](int64_t i) {
                   Position const at = position(i);
                   ConstPlaneView const region(
                       data.a.data() + offset(at) + (2 * static_cast<ptrdiff_t>(plane_size)) + 2,
                       plane_size,
                       64,
                       64
                   );
                   kernels.pc_wiener_classify(
                       nyav2::ByteView(found.data(), 16, 16, 16),
                       region,
                       nyav2::ConstByteView(tskip.data(), 16, 16, 16),
                       lut,
                       depth
                   );
                   return static_cast<uint64_t>(found[0]) + found[255];
               }));
        PlaneView const region(data.out.data(), plane_size, 16, 16);
        nyav2::ConstByteView const classes(data.filters.pc_classes.data(), 4, 4, 4);
        report("pc_wiener_filter_16x16", measure(repeats, iterations / 4, [&](int64_t i) {
                   kernels.pc_wiener_filter(region, source(i, 16), classes, 1, depth);
                   return static_cast<uint64_t>(region.data[0]) + region.data[15];
               }));
    }

    void deblocking(int64_t iterations) const {
        // Edges of a smooth 10 bit plane at a mid quantizer, so the long filters run. The edges
        // are filtered in place again and again; the plane stays smooth.
        std::vector<Sample> plane_copy;
        for (int const length : {8, 14}) {
            for (auto const dir :
                 {nyav2::EdgeDirection::Vertical, nyav2::EdgeDirection::Horizontal}) {
                nyav2::DeblockEdgeParams const params{
                    .filt_width_neg = length,
                    .filt_width_pos = length,
                    .q_thresh = 40,
                    .side_thresh = 400,
                    .depth = depth,
                };
                bool const vertical = dir == nyav2::EdgeDirection::Vertical;
                plane_copy = data.filters.deblock;
                auto* const plane = plane_copy.data();
                report(
                    std::format("deblock_edge_{}_len{}", vertical ? "v" : "h", length),
                    measure(repeats, iterations, [&](int64_t i) {
                        // An edge on the 8-sample grid with a margin of 16, a segment of four.
                        ptrdiff_t const across = 16 + (8 * (i % 12));
                        ptrdiff_t const along = 4 * ((i / 12) % 28);
                        ptrdiff_t const at = vertical ? (along * deblock_plane_side) + across
                                                      : (across * deblock_plane_side) + along;
                        PlaneView const edge(
                            plane + at,
                            deblock_plane_side,
                            vertical ? 1 : 4,
                            vertical ? 4 : 1
                        );
                        kernels.deblock_edge(dir, edge, params);
                        return static_cast<uint64_t>(plane[at]);
                    })
                );
            }
        }
    }

    void ccso(int64_t iterations) const {
        // A 64x64 luma block and a 32x32 chroma block of a 4:2:0 picture at 10 bits, with a
        // classifier of a mid step and eight bands (the luma of the plane `a` is the source,
        // with the border the classifier reaches).
        nyav2::CcsoOffsets offsets{};
        for (size_t i = 0; i < offsets.size(); ++i) {
            offsets[i] = static_cast<int8_t>(((i * 7) % 11) - 5);
        }
        for (int const sub : {0, 1}) {
            int const size = 64 / (1 + sub);
            nyav2::CcsoBlockParams const params{
                .quant_step = 16,
                .filter_support = 2,
                .max_band_log2 = 3,
                .edge_clf = 0,
                .bo_only = false,
                .depth = depth,
                .sub_x = sub,
                .sub_y = sub,
            };
            PlaneView const dst(data.out.data(), plane_size, size, size);
            report(
                std::format("ccso_filter_{0}x{0}_sub{1}", size, sub),
                measure(repeats, iterations / 4, [&](int64_t i) {
                    Position const at = position(i);
                    ConstPlaneView const luma(
                        data.a.data() + offset(at) + (2 * static_cast<ptrdiff_t>(plane_size)) + 2,
                        plane_size,
                        64,
                        64
                    );
                    kernels.ccso_filter_block(dst, luma, offsets, params);
                    return static_cast<uint64_t>(dst.data[0]) + dst.data[size - 1];
                })
            );
        }
    }

    void gdf(int64_t iterations) const {
        // A 64x16 unit (the window with its border of six) of a 10 bit picture at a mid
        // quantizer, an inter network with its features from the window.
        constexpr int unit_width = 64;
        constexpr int unit_height = 16;
        auto const features_of = [&](int64_t i,
                                     std::vector<Sample>& laps,
                                     std::vector<uint8_t>& cls) {
            Position const at = position(i);
            ConstPlaneView const window(
                data.a.data() + offset(at),
                plane_size,
                nyav2::gdf_window_extent(unit_width),
                nyav2::gdf_window_extent(unit_height)
            );
            nyav2::GdfFeatures features;
            size_t const groups = size_t{unit_width / 2} * (unit_height / 2);
            laps.resize(groups * nyav2::gdf_num_dirs);
            cls.resize(groups);
            for (size_t dir = 0; dir < nyav2::gdf_num_dirs; ++dir) {
                features.lap.at(dir) = PlaneView(
                    laps.data() + (dir * groups),
                    unit_width / 2,
                    unit_width / 2,
                    unit_height / 2
                );
            }
            features.cls =
                nyav2::GdfClassView(cls.data(), unit_width / 2, unit_width / 2, unit_height / 2);
            return std::pair{window, features};
        };
        std::vector<Sample> laps;
        std::vector<uint8_t> classes;
        report("gdf_lap_and_cls_64x16", measure(repeats, iterations / 4, [&](int64_t i) {
                   auto const [window, features] = features_of(i, laps, classes);
                   kernels.gdf_set_lap_and_cls_unit(window, depth, features);
                   return static_cast<uint64_t>(laps[0]) + classes[0];
               }));
        auto const [window, features] = features_of(0, laps, classes);
        kernels.gdf_set_lap_and_cls_unit(window, depth, features);
        std::vector<Residual> errors(size_t{unit_width} * unit_height);
        nyav2::ResidualView const err(errors.data(), unit_width, unit_width, unit_height);
        report("gdf_inference_64x16", measure(repeats, iterations / 64, [&](int64_t i) {
                   Position const at = position(i);
                   ConstPlaneView const
                       moved(data.a.data() + offset(at), plane_size, window.width, window.height);
                   kernels.gdf_inference_unit(moved, depth, 2, 2, features, err);
                   return static_cast<uint64_t>(static_cast<uint16_t>(errors[0]))
                          + static_cast<uint16_t>(errors.back());
               }));
        PlaneView const rec(data.out.data(), plane_size, unit_width, unit_height);
        report("gdf_compensation_64x16", measure(repeats, iterations, [&](int64_t) {
                   kernels.gdf_compensation_unit(rec, err, depth, 2);
                   return static_cast<uint64_t>(rec.data[0]) + rec.data[unit_width - 1];
               }));
    }

    void filters(int64_t iterations) const {
        // Strengths and damping of a 10 bit picture at a mid quantizer.
        for (int const size : {8, 4}) {
            for (auto const kind : {
                     nyav2::CdefFilterKind::PrimaryAndSecondary,
                     nyav2::CdefFilterKind::PrimaryOnly,
                     nyav2::CdefFilterKind::SecondaryOnly,
                 }) {
                nyav2::CdefFilterParams params{
                    .pri_strength = kind == nyav2::CdefFilterKind::SecondaryOnly ? 0 : 32,
                    .sec_strength = kind == nyav2::CdefFilterKind::PrimaryOnly ? 0 : 8,
                    .dir = 0,
                    .pri_damping = 8,
                    .sec_damping = 8,
                    .depth = depth,
                };
                PlaneView const dst(data.out.data(), plane_size, size, size);
                report(
                    std::format("cdef_filter_{0}x{0}_kind{1}", size, static_cast<int>(kind)),
                    measure(repeats, iterations, [&](int64_t i) {
                        params.dir = static_cast<int>(i % 8);
                        kernels.cdef_filter_block(kind, dst, cdef_block(i, size), params);
                        return static_cast<uint64_t>(dst.data[0]) + dst.data[size - 1];
                    })
                );
            }
        }
    }
};

// The quantizer's cases (`scaled` is the default iteration count of a case, in the scale given).
void quant_cases(Bench const& bench, int64_t const scaled) {
    for (int const count : {16, 64, 256, 1024}) {
        bench.quant(count, std::max<int64_t>((scaled * 4) / count, 1000));
    }
    for (int const count : {16, 64, 256, 1024}) {
        bench.rounding(count, std::max<int64_t>((scaled * 4) / count, 1000));
    }
    for (int const count : {3, 6, 9, 12, 24, 64, 256, 1024}) {
        bench.level_rates(count, std::max<int64_t>((scaled / 4) / count, 1000));
    }
    for (int const count : {16, 64, 256, 1024}) {
        bench.trellis(count, std::max<int64_t>((scaled / 32) / count, 100));
        bench.block_walk(count, std::max<int64_t>((scaled / 32) / count, 100));
    }
}

// Every case, on `kernels`.
Results run_cases(nyav2::KernelTable const& kernels, Data& data, int repeats, int64_t scale) {
    Results results;
    Bench bench{
        .kernels = kernels,
        .data = data,
        .repeats = repeats,
        .results = results,
    };
    constexpr int64_t base = 40'000;
    for (int const size : {8, 16, 32, 64}) {
        // The same number of samples per case, so every case runs for a similar time.
        int64_t const iterations =
            std::max<int64_t>((base * scale * 64) / (static_cast<int64_t>(size) * size), 1000);
        bench.distortion(size, iterations);
        bench.conventions(size, iterations);
    }
    for (auto const [width, height] : {
             std::pair{4, 4},
             std::pair{8, 4},
             std::pair{8, 8},
             std::pair{16, 16},
             std::pair{32, 32},
             std::pair{64, 64},
         }) {
        bench.residual(
            width,
            height,
            std::max<int64_t>((base * scale * 64) / (int64_t{width} * height), 1000)
        );
    }
    for (int const size : {8, 16, 32, 64}) {
        bench.hadamard_block(
            size,
            std::max<int64_t>((base * scale * 16) / (int64_t{size} * size), 500)
        );
    }
    bench.refinement(base * scale / 4);
    bench.intra(8, base * scale);
    bench.intra(16, base * scale / 2);
    bench.intra_wave(8, base * scale / 4);
    bench.intra_wave(16, base * scale / 8);
    bench.intra_wave(32, base * scale / 32);
    bench.intra_wave(64, base * scale / 128);
    bench.edge_filter(base * scale);
    bench.cfl_and_sums(8, base * scale / 4);
    bench.cfl_and_sums(16, base * scale / 8);
    bench.cfl_and_sums(32, base * scale / 32);
    for (auto const [tx_size, size] : {
             std::pair{nyav2::TxSize::Tx4x4, 4},
             std::pair{nyav2::TxSize::Tx8x8, 8},
             std::pair{nyav2::TxSize::Tx16x16, 16},
             std::pair{nyav2::TxSize::Tx32x32, 32},
             std::pair{nyav2::TxSize::Tx64x64, 64},
         }) {
        bench.transform(
            tx_size,
            nyav2::TxType::DctDct,
            size,
            size,
            std::max<int64_t>((base * scale * 8) / (static_cast<int64_t>(size) * size), 500)
        );
    }
    // The rectangles, which pair a 512-bit pass with a 256-bit one or with a 4-point one.
    for (auto const [tx_size, width, height] : {
             std::tuple{nyav2::TxSize::Tx16x8, 16, 8},
             std::tuple{nyav2::TxSize::Tx8x16, 8, 16},
             std::tuple{nyav2::TxSize::Tx32x8, 32, 8},
             std::tuple{nyav2::TxSize::Tx16x32, 16, 32},
             std::tuple{nyav2::TxSize::Tx32x16, 32, 16},
             std::tuple{nyav2::TxSize::Tx64x32, 64, 32},
             std::tuple{nyav2::TxSize::Tx16x4, 16, 4},
         }) {
        bench.transform(
            tx_size,
            nyav2::TxType::DctDct,
            width,
            height,
            std::max<int64_t>((base * scale * 8) / (static_cast<int64_t>(width) * height), 500)
        );
    }
    bench.transform(nyav2::TxSize::Tx8x8, nyav2::TxType::AdstAdst, 8, 8, base * scale / 8);
    bench.transform(nyav2::TxSize::Tx16x16, nyav2::TxType::AdstAdst, 16, 16, base * scale / 32);
    bench.transform(nyav2::TxSize::Tx16x16, nyav2::TxType::Idtx, 16, 16, base * scale / 32);
    for (int const size_class :
         {nyav2::stx_size_4x4, nyav2::stx_size_8x8_dct, nyav2::stx_size_large_dct}) {
        bench.secondary(size_class, base * scale / 8);
    }
    bench.others(base * scale / 4);
    for (int const side : {16, 32, 64}) {
        bench.inter(side, base * scale * 16 / (static_cast<int64_t>(side) * side));
    }
    bench.filters(base * scale / 4);
    bench.deblocking(base * scale / 4);
    bench.ccso(base * scale / 4);
    bench.gdf(base * scale / 4);
    bench.restoration(base * scale / 16);
    bench.temporal_filter(base * scale / 8);
    for (int const side : {4, 8, 16, 32, 64}) {
        int64_t const iterations =
            std::max<int64_t>((base * scale * 4) / (static_cast<int64_t>(side) * side), 1000);
        bench.subpel(side, iterations);
    }
    bench.block_match(base * scale / 64);
    quant_cases(bench, base * scale);
    for (int const length : {4, 8, 16, 38, 64, 104, 128}) {
        bench.nn(length, base * scale * 4);
    }
    for (int const stride : {1, 2}) {
        bench.nn_conv_row(stride, base * scale * 4);
    }
    if (auto const models = nyav2::LearnedModels::load()) {
        using enum nyav2::TxSize;
        for (nyav2::TxSize const size : {Tx4x4, Tx8x8, Tx16x8, Tx16x16}) {
            bench.learned_tx(*models, size, base * scale / 2);
        }
        for (int const side : {8, 16, 32, 64}) {
            bench.learned_block(*models, side, std::max<int64_t>(base * scale * 4 / side, 500));
        }
    }
    return results;
}

// One line per case: the scalar time, then each other level's time and the ratio.
void compare(Data& data, int repeats, int64_t scale) {
    std::vector<Results> levels;
    std::vector<nyav2::CpuLevel> names;
    for (size_t i = 0; i < nyav2::cpu_level_count; ++i) {
        auto const level = static_cast<nyav2::CpuLevel>(i);
        if (nyav2::cpu_runs(nyav2::detect_cpu(), level)) {
            levels.push_back(run_cases(nyav2::kernel_table(level), data, repeats, scale));
            names.push_back(level);
        }
    }
    std::string header = "case\tscalar ns";
    for (size_t l = 1; l < names.size(); ++l) {
        header += std::format("\t{0} ns\tscalar / {0}", nyav2::cpu_level_name(names[l]));
    }
    std::println("{}\tchecksums", header);
    for (size_t c = 0; c < levels[0].size(); ++c) {
        auto const& [name, scalar] = levels[0][c];
        std::string line = std::format("{}\t{:.1f}", name, scalar.median);
        bool same = true;
        for (size_t l = 1; l < levels.size(); ++l) {
            Timing const& t = levels[l][c].second;
            line += std::format("\t{:.1f}\t{:.2f}", t.median, scalar.median / t.median);
            same = same && t.checksum == scalar.checksum;
        }
        std::println("{}\t{}", line, same ? "same" : "DIFFERENT");
    }
}

} // namespace

int main(int argc, char** argv) {
    int repeats = 7;
    int64_t scale = 100;
    bool comparing = false;
    nyav2::KernelTable const* kernels = &nyav2::kernel_table(nyav2::CpuLevel::Scalar);
    std::span<char const* const> const arguments(argv + 1, static_cast<size_t>(argc - 1));
    for (size_t i = 0; i < arguments.size(); ++i) {
        std::string_view const name = arguments[i];
        if (name == "--compare") {
            comparing = true;
            continue;
        }
        if (i + 1 >= arguments.size()) {
            break;
        }
        std::string_view const value = arguments[++i];
        if (name == "--repeats") {
            std::from_chars(value.data(), value.data() + value.size(), repeats);
        } else if (name == "--scale") {
            // Percent of the default iteration counts.
            std::from_chars(value.data(), value.data() + value.size(), scale);
        } else if (name == "--level") {
            std::optional<nyav2::CpuLevel> const named = nyav2::cpu_level_from_name(value);
            if (!named.has_value() || !nyav2::cpu_runs(nyav2::detect_cpu(), *named)) {
                std::println(stderr, "level {} is unknown or not supported here", value);
                return EXIT_FAILURE;
            }
            kernels = &nyav2::kernel_table(*named);
        } else if (name == "--tuning") {
            // A tuning's table, on a CPU that runs its level whatever the tuning matches.
            auto const tunings = nyav2::kernel_tunings();
            auto const found = std::ranges::find(tunings, value, &nyav2::KernelTuning::name);
            if (found == tunings.end() || !nyav2::cpu_runs(nyav2::detect_cpu(), found->level)) {
                std::println(stderr, "tuning {} is unknown or its level not supported here", value);
                return EXIT_FAILURE;
            }
            kernels = found->table;
        }
    }
    repeats = std::max(repeats, 1);
    Data data = make_data();
    if (comparing) {
        compare(data, repeats, scale);
        return EXIT_SUCCESS;
    }
    for (auto const& [name, timing] : run_cases(*kernels, data, repeats, scale)) {
        print_timing(name, timing);
    }
    return EXIT_SUCCESS;
}
