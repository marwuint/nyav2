// Times calls of kernels through the dispatch table. `tools/bench_contracts.py` builds this
// program once per contract semantic and compares the results; see Docs/architecture.md.
//
//     nyav2-kernel-bench [--repeats N] [--scale PERCENT] [--level NAME]
//     nyav2-kernel-bench --compare [--repeats N] [--scale PERCENT]
//
// Output: one line per case, "<name>\t<nanoseconds per call, median of the repeats>\t<lowest>\t
// <highest>\t<checksum>", for the table of `--level` (default scalar). The checksum folds every
// result, so a build that skipped the work or computed something else shows up as a different
// checksum. `--compare` times every level this machine runs and prints, per case, "<name>\t
// <scalar ns>" and then "\t<level ns>\t<scalar / level>" per level, and "same" or "DIFFERENT"
// for the checksums: a variant that computes something else than the scalar kernel says so.

#include "Common/tx_size.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"
#include "Transform/secondary.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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

struct Data {
    std::vector<Sample> a;
    std::vector<Sample> b;
    std::vector<Sample> out;
    std::vector<Residual> residual;
    std::array<int, max_coeff_count> coeffs{};
    std::array<int32_t, 64> hadamard{};
    // Transform coefficients of a moderate quantizer: levels, steps and the coefficients the
    // steps divide, eight blocks of a 32x32 transform.
    std::vector<int32_t> levels;
    std::vector<int32_t> steps;
    std::vector<int32_t> transformed;
    std::vector<int32_t> dequantized;
    std::vector<int64_t> scaled;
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
    constexpr size_t quant_count = size_t{8} * 1024;
    std::uniform_int_distribution<int> level(-40, 40);
    std::uniform_int_distribution<int> step(200, 4000);
    std::uniform_int_distribution<int> coefficient(-60000, 60000);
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
        auto const edge_at = [&](std::vector<Sample> const& from, int offset_in, int lead) {
            return nyav2::ConstIntraEdge(
                std::span<Sample const>(from.data() + offset_in, static_cast<size_t>(3 * size) + 8),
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
    }

    // The forward and inverse transforms of one square size and type, named
    // `<direction>_transform[_<type>]_<size>x<size>`.
    void transform(nyav2::TxSize tx_size, nyav2::TxType type, int size, int64_t iterations) {
        std::string const kind = type == nyav2::TxType::DctDct ? "" : transform_type_name(type);
        nyav2::ForwardTransformParams const params{
            .tx_size = tx_size,
            .tx_type = type,
            .bit_depth = depth,
            .lossless = false,
            .use_ddt = false,
        };
        report(
            std::format("forward_transform{1}_{0}x{0}", size, kind),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                ConstResidualView const
                    residual(data.residual.data() + offset(at), plane_size, size, size);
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
            std::format("inverse_transform{1}_add_{0}x{0}", size, kind),
            measure(repeats, iterations, [&](int64_t i) {
                Position const at = position(i);
                // A block of a moderate quantizer: the first coefficients of the data.
                std::span<int32_t const> const coeffs =
                    std::span{data.transformed}.subspan(static_cast<size_t>(i % 8) * 1024, coded);
                PlaneView const dest(data.out.data() + offset(at), plane_size, size, size);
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
        // A chroma block of a 4:2:0 stream: the mask covers twice the plane's samples.
        std::vector<nyav2::MaskWeight> luma_mask(count * 4);
        constexpr int luma_side = side * 2;
        nyav2::MaskView const luma_mask_view(luma_mask.data(), luma_side, luma_side, luma_side);
        nyav2::wedge_mask(nyav2::BlockSize::Block32x32, 5, 0, luma_mask_view);
        report(
            "blend_compound_16x16_420",
            measure(repeats, iterations, [&](int64_t i) {
                kernels.blend_compound(dst, view0, view1, luma_mask_view, {.x = 1, .y = 1}, depth);
                return static_cast<uint64_t>(dst.data[i % side]);
            })
        );
        ConstPlaneView const intra(data.b.data(), plane_size, side, side);
        report("blend_inter_intra_16x16", measure(repeats, iterations, [&](int64_t i) {
                   kernels.blend_inter_intra(dst, intra, mask_view, {});
                   return static_cast<uint64_t>(dst.data[i % side]);
               }));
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
        report("warp_extended_16x16", measure(repeats, iterations, [&](int64_t i) {
                   Position const at = position(i);
                   nyav2::WarpTarget const target{.pred = view1, .x = at.x, .y = at.y, .sub = {}};
                   kernels.warp_extended(ref, model, target, {}, boxes, rounding);
                   return static_cast<uint64_t>(
                       static_cast<uint32_t>(pred1[static_cast<size_t>(i) % count])
                   );
               }));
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
        report("downsample_2x2_64x64", measure(repeats, iterations, [&](int64_t i) {
                   PlaneView const half(data.out.data(), plane_size, 32, 32);
                   kernels.downsample_2x2(block_a(i, 64), half);
                   return static_cast<uint64_t>(half.data[i % 32]);
               }));
    }

    // The dequantizer and the scaling the trellis quantizers start from, for one transform of
    // `count` coefficients (the TCQ shifts of a 32x32 transform).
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

// Every case, on the table of `level`.
Results run_cases(nyav2::CpuLevel level, Data& data, int repeats, int64_t scale) {
    Results results;
    Bench bench{
        .kernels = nyav2::kernel_table(level),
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
    bench.intra(8, base * scale);
    bench.intra(16, base * scale / 2);
    bench.intra_wave(8, base * scale / 4);
    bench.intra_wave(16, base * scale / 8);
    bench.intra_wave(32, base * scale / 32);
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
            std::max<int64_t>((base * scale * 8) / (static_cast<int64_t>(size) * size), 500)
        );
    }
    bench.transform(nyav2::TxSize::Tx8x8, nyav2::TxType::AdstAdst, 8, base * scale / 8);
    bench.transform(nyav2::TxSize::Tx16x16, nyav2::TxType::AdstAdst, 16, base * scale / 32);
    bench.transform(nyav2::TxSize::Tx16x16, nyav2::TxType::Idtx, 16, base * scale / 32);
    for (int const size_class :
         {nyav2::stx_size_4x4, nyav2::stx_size_8x8_dct, nyav2::stx_size_large_dct}) {
        bench.secondary(size_class, base * scale / 8);
    }
    bench.others(base * scale / 4);
    bench.inter(base * scale / 16);
    for (int const side : {4, 8, 16, 32, 64}) {
        int64_t const iterations =
            std::max<int64_t>((base * scale * 4) / (static_cast<int64_t>(side) * side), 1000);
        bench.subpel(side, iterations);
    }
    bench.block_match(base * scale / 64);
    for (int const count : {16, 64, 256, 1024}) {
        bench.quant(count, std::max<int64_t>((base * scale * 4) / count, 1000));
    }
    return results;
}

// One line per case: the scalar time, then each other level's time and the ratio.
void compare(Data& data, int repeats, int64_t scale) {
    std::vector<Results> levels;
    std::vector<nyav2::CpuLevel> names;
    for (size_t i = 0; i < nyav2::cpu_level_count; ++i) {
        auto const level = static_cast<nyav2::CpuLevel>(i);
        if (level <= nyav2::detect_cpu_level()) {
            levels.push_back(run_cases(level, data, repeats, scale));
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
    nyav2::CpuLevel level = nyav2::CpuLevel::Scalar;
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
            if (!named.has_value() || *named > nyav2::detect_cpu_level()) {
                std::println(stderr, "level {} is unknown or not supported here", value);
                return EXIT_FAILURE;
            }
            level = *named;
        }
    }
    repeats = std::max(repeats, 1);
    Data data = make_data();
    if (comparing) {
        compare(data, repeats, scale);
        return EXIT_SUCCESS;
    }
    for (auto const& [name, timing] : run_cases(level, data, repeats, scale)) {
        print_timing(name, timing);
    }
    return EXIT_SUCCESS;
}
