#pragma once

#include "Common/bit_math.hpp"
#include "Intra/cfl.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_edge.hpp"
#include "Intra/intra_predictors.hpp"
#include "Intra/sample_sums.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <print>
#include <random>
#include <span>

// Variant tests of the intra kernels: every block size, bit depth and sample pattern, the
// edges and the output in guarded buffers (variant_check.hpp), so that a read past the end of
// an edge or a write outside the block faults.

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> intra_depths{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

inline constexpr std::array<int, 5> intra_sides{4, 8, 16, 32, 64};

inline void check_dip_matrix(KernelTable const& table, std::mt19937& rng) {
    for (Flush const flush : {Flush::End, Flush::Start}) {
        for (Sample const guard : guard_values<Sample>) {
            Guarded<Sample> const input(11, 1, 0, flush, guard);
            Guarded<Sample> const output(64, 1, 0, flush, guard);
            for (BitDepth const depth : intra_depths) {
                for (Fill const pattern : every_fill) {
                    fill(input, pattern, 0, max_sample(depth), rng);
                    DipFeatures const features(input.cview().data, 11);
                    for (unsigned mode = 0; mode < dip_matrices; ++mode) {
                        std::array<Sample, 64> expected{};
                        dip_matrix(features, expected, mode, depth);
                        table.dip_matrix(features, DipOutput(output.view().data, 64), mode, depth);
                        CHECK(std::ranges::equal(expected, output.cview().row(0)));
                        CHECK(input.intact() && output.intact());
                    }
                }
            }
        }
    }
}

// One reference edge held in a guarded buffer: `lead` samples before index 0 and `length`
// from it on, no more.
class GuardedEdge {
  public:
    GuardedEdge(int lead, int length, Flush flush, Sample guard)
        : lead_(lead)
        , samples_(lead + length, 1, 0, flush, guard) {}

    [[nodiscard]] Guarded<Sample> const& samples() const {
        return samples_;
    }

    [[nodiscard]] ConstIntraEdge edge() const {
        auto const view = samples_.cview();
        return {std::span<Sample const>(view.data, static_cast<size_t>(view.width)), lead_};
    }

    [[nodiscard]] IntraEdge mutable_edge() const {
        auto const view = samples_.view();
        return {std::span<Sample>(view.data, static_cast<size_t>(view.width)), lead_};
    }

  private:
    int lead_;
    Guarded<Sample> samples_;
};

// One predictor, one size.
struct IntraCase {
    IntraPredictor predictor = IntraPredictor::Dc;
    int width = 4;
    int height = 4;
    BitDepth depth = BitDepth::Ten;
    Fill fill = Fill::Random;
    int pad = 0;
};

inline void report(IntraCase const& c) {
    std::println(
        stderr,
        "  predict_intra[{}]: {}x{}, {} bits, fill {}, pad {}",
        static_cast<int>(c.predictor),
        c.width,
        c.height,
        bit_count(c.depth),
        static_cast<int>(c.fill),
        c.pad
    );
}

// Runs `variant` and `scalar` on the same edges and compares the blocks, with the edges and the
// block against both ends of their pages and two guard values in the padding.
inline void check_intra_case(
    IntraPredictFn variant,
    IntraPredictFn scalar,
    IntraCase const& c,
    std::mt19937& rng
) {
    IntraEdgeUse const use = intra_edge_use(c.predictor);
    int const above_length = c.width + use.above_extra;
    int const left_length = c.height + use.left_extra;
    for (Flush const flush : {Flush::End, Flush::Start}) {
        GuardedEdge const above_in(1, above_length, flush, 0);
        GuardedEdge const left_in(1, left_length, flush, 0);
        fill(above_in.samples(), c.fill, 0, max_sample(c.depth), rng);
        fill(left_in.samples(), c.fill, 0, max_sample(c.depth), rng);
        Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
        PlaneView const want_view = want.view();
        scalar(want_view, above_in.edge(), left_in.edge(), c.depth);
        for (Sample const guard : guard_values<Sample>) {
            GuardedEdge const above(1, above_length, flush, guard);
            GuardedEdge const left(1, left_length, flush, guard);
            above.samples().copy_from(above_in.samples());
            left.samples().copy_from(left_in.samples());
            Guarded<Sample> const got(c.width, c.height, c.pad, flush, guard);
            // An edge the predictor does not use is not given: a read would fault.
            ConstIntraEdge const above_edge = use.above ? above.edge() : ConstIntraEdge{};
            ConstIntraEdge const left_edge = use.left ? left.edge() : ConstIntraEdge{};
            variant(got.view(), above_edge, left_edge, c.depth);
            bool const ok = got.same_samples(want) && got.intact();
            CHECK(ok);
            if (!ok) {
                report(c);
            }
        }
    }
}

// Every predictor of the table against the scalar one.
inline void check_predict_intra(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (size_t i = 0; i < intra_predictor_count; ++i) {
        for (BitDepth const depth : intra_depths) {
            for (int const w : intra_sides) {
                for (int const h : intra_sides) {
                    if (!is_intra_block_size(w, h)) {
                        continue;
                    }
                    for (Fill const how : every_fill) {
                        check_intra_case(
                            table.predict_intra[i],
                            scalar_intra_predictors[i],
                            {
                                .predictor = static_cast<IntraPredictor>(i),
                                .width = w,
                                .height = h,
                                .depth = depth,
                                .fill = how,
                                .pad = pad(rng),
                            },
                            rng
                        );
                    }
                }
            }
        }
    }
}

// ---- Directional predictors

// One directional prediction: its size, the step of its angle and the reference line.
struct DirectionalCase {
    int width = 4;
    int height = 4;
    int angle = 45;
    int mrl_index = 0;
    BitDepth depth = BitDepth::Ten;
    Fill fill = Fill::Random;
    int pad = 0;
};

inline void report(char const* kernel, DirectionalCase const& c) {
    std::println(
        stderr,
        "  {}: {}x{}, angle {}, mrl {}, {} bits, fill {}, pad {}",
        kernel,
        c.width,
        c.height,
        c.angle,
        c.mrl_index,
        bit_count(c.depth),
        static_cast<int>(c.fill),
        c.pad
    );
}

// The block sizes, depths and reference lines of the directional tests, with the angles of the
// zone: every angle on a few shapes and a random few on every shape.
template<typename F>
void for_each_directional_case(int first_angle, int last_angle, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> angle(first_angle, last_angle);
    std::uniform_int_distribution<int> mrl(0, max_mrl_index);
    std::uniform_int_distribution<int> fill_pick(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : intra_depths) {
        for (int const w : intra_sides) {
            for (int const h : intra_sides) {
                if (!is_intra_block_size(w, h)) {
                    continue;
                }
                // The AVX-512 variants take 32 samples a step: zone 2 from 32 by 32, zones 1 and 3
                // from 32 wide and 32 tall.
                bool const sweep = (w == h && (w == 4 || w == 16 || w == 32 || w == 64))
                                   || (w == 64 && h == 16) || (w == 8 && h == 32)
                                   || (w == 32 && h == 4) || (w == 32 && h == 64);
                int const count = sweep ? last_angle - first_angle + 1 : 10;
                for (int i = 0; i < count; ++i) {
                    f(DirectionalCase{
                        .width = w,
                        .height = h,
                        .angle = sweep ? first_angle + i : angle(rng),
                        .mrl_index = mrl(rng),
                        .depth = depth,
                        .fill = every_fill[static_cast<size_t>(fill_pick(rng))],
                        .pad = pad(rng),
                    });
                }
            }
        }
        // Extreme samples on the largest blocks and the smallest.
        for (Fill const how : {Fill::Max, Fill::Alternate, Fill::Extremes, Fill::Zero}) {
            for (int const side : {4, 64}) {
                f(DirectionalCase{
                    .width = side,
                    .height = side,
                    .angle = angle(rng),
                    .mrl_index = mrl(rng),
                    .depth = depth,
                    .fill = how,
                    .pad = pad(rng),
                });
            }
        }
    }
}

// The edges of a directional prediction: samples -lead to length - 1 from index 0.
inline void fill_edge(GuardedEdge const& edge, DirectionalCase const& c, std::mt19937& rng) {
    fill(edge.samples(), c.fill, 0, max_sample(c.depth), rng);
}

inline void check_predict_directional_z1_idif(KernelTable const& table, std::mt19937& rng) {
    for_each_directional_case(1, 89, rng, [&](DirectionalCase const& c) {
        int const dx = directional_dx(c.angle);
        int const length = directional_max_base(c.width, c.height, c.mrl_index) + 3;
        for (Flush const flush : {Flush::End, Flush::Start}) {
            GuardedEdge const above_in(1, length, flush, 0);
            fill_edge(above_in, c, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            predict_directional_z1_idif(want.view(), above_in.edge(), dx, c.mrl_index, c.depth);
            for (Sample const guard : guard_values<Sample>) {
                GuardedEdge const above(1, length, flush, guard);
                above.samples().copy_from(above_in.samples());
                Guarded<Sample> const got(c.width, c.height, c.pad, flush, guard);
                table.predict_directional_z1_idif(
                    got.view(),
                    above.edge(),
                    dx,
                    c.mrl_index,
                    c.depth
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("predict_directional_z1_idif", c);
                }
            }
        }
    });
}

inline void check_predict_directional_z3_idif(KernelTable const& table, std::mt19937& rng) {
    for_each_directional_case(181, 269, rng, [&](DirectionalCase const& c) {
        int const dy = directional_dy(c.angle);
        int const length = directional_max_base(c.width, c.height, c.mrl_index) + 3;
        for (Flush const flush : {Flush::End, Flush::Start}) {
            GuardedEdge const left_in(1, length, flush, 0);
            fill_edge(left_in, c, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            predict_directional_z3_idif(want.view(), left_in.edge(), dy, c.mrl_index, c.depth);
            for (Sample const guard : guard_values<Sample>) {
                GuardedEdge const left(1, length, flush, guard);
                left.samples().copy_from(left_in.samples());
                Guarded<Sample> const got(c.width, c.height, c.pad, flush, guard);
                table
                    .predict_directional_z3_idif(got.view(), left.edge(), dy, c.mrl_index, c.depth);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("predict_directional_z3_idif", c);
                }
            }
        }
    });
}

inline void check_predict_directional_z2_idif(KernelTable const& table, std::mt19937& rng) {
    for_each_directional_case(91, 179, rng, [&](DirectionalCase const& c) {
        DirectionalStep const step{.dx = directional_dx(c.angle), .dy = directional_dy(c.angle)};
        int const lead = c.mrl_index + 2;
        for (Flush const flush : {Flush::End, Flush::Start}) {
            GuardedEdge const above_in(lead, c.width + 1, flush, 0);
            GuardedEdge const left_in(lead, c.height + 1, flush, 0);
            fill_edge(above_in, c, rng);
            fill_edge(left_in, c, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            predict_directional_z2_idif(
                want.view(),
                above_in.edge(),
                left_in.edge(),
                step,
                c.mrl_index,
                c.depth
            );
            for (Sample const guard : guard_values<Sample>) {
                GuardedEdge const above(lead, c.width + 1, flush, guard);
                GuardedEdge const left(lead, c.height + 1, flush, guard);
                above.samples().copy_from(above_in.samples());
                left.samples().copy_from(left_in.samples());
                Guarded<Sample> const got(c.width, c.height, c.pad, flush, guard);
                table.predict_directional_z2_idif(
                    got.view(),
                    above.edge(),
                    left.edge(),
                    step,
                    c.mrl_index,
                    c.depth
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("predict_directional_z2_idif", c);
                }
            }
        }
    });
}

// ---- IBP blends

// A table of random weights, at most 128 as the real one has.
inline IbpWeights random_ibp_weights(std::mt19937& rng) {
    std::uniform_int_distribution<int> weight(0, ibp_weight_max);
    IbpWeights weights{};
    for (auto& row : weights) {
        for (auto& cell : row) {
            for (auto& w : cell) {
                w = static_cast<uint16_t>(weight(rng));
            }
        }
    }
    return weights;
}

template<typename Scalar, typename Variant>
void check_ibp_blend(char const* name, Scalar scalar, Variant variant, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> mode(0, ibp_mode_count - 1);
    IbpWeights const random_weights = random_ibp_weights(rng);
    for (BitDepth const depth : intra_depths) {
        for (int const w : intra_sides) {
            for (int const h : intra_sides) {
                if (!is_intra_block_size(w, h)) {
                    continue;
                }
                for (Fill const how : every_fill) {
                    IbpWeights const& weights =
                        how == Fill::Random ? random_weights : ibp_weights();
                    int const m = mode(rng);
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        int const p = pad(rng);
                        Guarded<Sample> const dst_in(w, h, p, flush, 0);
                        Guarded<Sample> const second(w, h, p, flush, 0x5A5A);
                        fill(dst_in, how, 0, max_sample(depth), rng);
                        fill(second, how, 0, max_sample(depth), rng);
                        Guarded<Sample> const want(w, h, p, flush, 0);
                        want.copy_from(dst_in);
                        scalar(weights, m, want.view(), second.cview());
                        for (Sample const guard : guard_values<Sample>) {
                            Guarded<Sample> const got(w, h, p, flush, guard);
                            got.copy_from(dst_in);
                            variant(weights, m, got.view(), second.cview());
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  {}: {}x{}, mode {}, {} bits, fill {}",
                                    name,
                                    w,
                                    h,
                                    m,
                                    bit_count(depth),
                                    static_cast<int>(how)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_blend_ibp_z1(KernelTable const& table, std::mt19937& rng) {
    check_ibp_blend("blend_ibp_z1", blend_ibp_z1, table.blend_ibp_z1, rng);
}

inline void check_blend_ibp_z3(KernelTable const& table, std::mt19937& rng) {
    check_ibp_blend("blend_ibp_z3", blend_ibp_z3, table.blend_ibp_z3, rng);
}

// ---- Edge filter

// Every strength on every edge length (0 to the longest an edge has, with the sizes around the
// vector widths) and every bit depth, in a guarded buffer exactly as long as the edge.
inline void check_filter_intra_edge(KernelTable const& table, std::mt19937& rng) {
    for (BitDepth const depth : intra_depths) {
        for (int strength = 0; strength <= 3; ++strength) {
            for (size_t length = 0; length <= intra_edge_max_samples; ++length) {
                for (Fill const how : every_fill) {
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        Guarded<Sample> const input(static_cast<int>(length), 1, 0, flush, 0);
                        if (length > 0) {
                            fill(input, how, 0, max_sample(depth), rng);
                        }
                        Guarded<Sample> const want(static_cast<int>(length), 1, 0, flush, 0);
                        want.copy_from(input);
                        filter_intra_edge(std::span<Sample>(want.view().data, length), strength);
                        for (Sample const guard : guard_values<Sample>) {
                            Guarded<Sample> const got(static_cast<int>(length), 1, 3, flush, guard);
                            got.copy_from(input);
                            table.filter_intra_edge(
                                std::span<Sample>(got.view().data, length),
                                strength
                            );
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  filter_intra_edge: length {}, strength {}, {} bits, fill {}",
                                    length,
                                    strength,
                                    bit_count(depth),
                                    static_cast<int>(how)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- Chroma from luma helpers

inline constexpr std::array<int, 19> cfl_widths{
    1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 24, 32, 34, 40, 64, 66, 96, 128,
};
inline constexpr std::array<int, 9> cfl_heights{1, 2, 3, 4, 6, 8, 64, 66, 128};

// Every luma size the format allows (the luma sides are multiples of the subsampling; the
// sizes past 64 cross the 64 sample boundary where the filters stop reading to the left and
// above), every filter and sample pattern, the luma and the output in guarded buffers.
inline void check_subsample_luma(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (ChromaFormat const format :
         {ChromaFormat::Yuv420, ChromaFormat::Yuv422, ChromaFormat::Yuv444}) {
        int const ssx = subsampling_x(format);
        int const ssy = subsampling_y(format);
        for (CflFilter const filter :
             {CflFilter::Default, CflFilter::Filter121, CflFilter::Colocated}) {
            for (BitDepth const depth : {BitDepth::Eight, BitDepth::Twelve}) {
                for (int const w : cfl_widths) {
                    for (int const h : cfl_heights) {
                        if (w % (1 + ssx) != 0 || h % (1 + ssy) != 0) {
                            continue;
                        }
                        for (Fill const how : every_fill) {
                            for (Flush const flush : {Flush::End, Flush::Start}) {
                                Guarded<Sample> const luma(w, h, pad(rng), flush, 0);
                                fill(luma, how, 0, max_sample(depth), rng);
                                int const ow = w / (1 + ssx);
                                int const oh = h / (1 + ssy);
                                Guarded<Sample> const want(ow, oh, 0, flush, 0);
                                subsample_luma(luma.cview(), want.view(), format, filter);
                                for (Sample const guard : guard_values<Sample>) {
                                    Guarded<Sample> const got(ow, oh, pad(rng), flush, guard);
                                    table.subsample_luma(luma.cview(), got.view(), format, filter);
                                    bool const ok = got.same_samples(want) && got.intact();
                                    CHECK(ok);
                                    if (!ok) {
                                        std::println(
                                            stderr,
                                            "  subsample_luma: {}x{}, format {}, filter {}, {} "
                                            "bits, fill {}",
                                            w,
                                            h,
                                            static_cast<int>(format),
                                            static_cast<int>(filter),
                                            bit_count(depth),
                                            static_cast<int>(how)
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_subtract_luma_average(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> any_average(0, cfl_max_luma_q3);
    for (int const w : cfl_widths) {
        for (int const h : cfl_heights) {
            for (Fill const how : every_fill) {
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    for (int const average : {0, cfl_max_luma_q3, any_average(rng)}) {
                        Guarded<Sample> const src(w, h, pad(rng), flush, 0);
                        fill(src, how, 0, cfl_max_luma_q3, rng);
                        Guarded<int16_t> const want(w, h, 0, flush, 0);
                        subtract_luma_average(src.cview(), want.view(), average);
                        for (int16_t const guard : guard_values<int16_t>) {
                            Guarded<int16_t> const got(w, h, pad(rng), flush, guard);
                            table.subtract_luma_average(src.cview(), got.view(), average);
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  subtract_luma_average: {}x{}, average {}, fill {}",
                                    w,
                                    h,
                                    average,
                                    static_cast<int>(how)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_predict_cfl(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> any_alpha(-cfl_max_alpha, cfl_max_alpha);
    for (BitDepth const depth : intra_depths) {
        for (int const w : cfl_widths) {
            for (int const h : cfl_heights) {
                if (w > 64 || h > 64) {
                    continue;
                }
                for (Fill const how : every_fill) {
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        for (int const alpha :
                             {0, 1, -1, cfl_max_alpha, -cfl_max_alpha, any_alpha(rng)}) {
                            Guarded<int16_t> const ac(w, h, pad(rng), flush, 0);
                            fill(ac, how, -cfl_max_luma_q3, cfl_max_luma_q3, rng);
                            Guarded<Sample> const base(w, h, 0, flush, 0);
                            fill(base, how, 0, max_sample(depth), rng);
                            Guarded<Sample> const want(w, h, 0, flush, 0);
                            want.copy_from(base);
                            predict_cfl(ac.cview(), want.view(), alpha, depth);
                            for (Sample const guard : guard_values<Sample>) {
                                Guarded<Sample> const got(w, h, pad(rng), flush, guard);
                                got.copy_from(base);
                                table.predict_cfl(ac.cview(), got.view(), alpha, depth);
                                bool const ok = got.same_samples(want) && got.intact();
                                CHECK(ok);
                                if (!ok) {
                                    std::println(
                                        stderr,
                                        "  predict_cfl: {}x{}, alpha {}, {} bits, fill {}",
                                        w,
                                        h,
                                        alpha,
                                        bit_count(depth),
                                        static_cast<int>(how)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- Multi-hypothesis chroma prediction

// Parameters of every size class of mul_fixed32_adapt: the plain form (at most 17 bits, where the
// products need no dropped bits), the boundary, and the general form with bits dropped, in both
// signs. Never INT32_MIN, which the function negates.
[[nodiscard]] inline int32_t any_mhccp_parameter(std::mt19937& rng) {
    constexpr std::array<int32_t, 12> fixed{
        0,
        1,
        -1,
        pow2(16),
        -pow2(16),
        pow2(17) - 1,
        -(pow2(17) - 1),
        pow2(17),
        -pow2(17),
        std::numeric_limits<int32_t>::max(),
        -std::numeric_limits<int32_t>::max(),
        pow2(29) + 12345,
    };
    std::uniform_int_distribution<int> kind(0, 3);
    switch (kind(rng)) {
    case 0:
        return fixed[std::uniform_int_distribution<size_t>(0, fixed.size() - 1)(rng)];
    case 1:
        return std::uniform_int_distribution<int32_t>(-pow2(17) + 1, pow2(17) - 1)(rng);
    case 2: {
        int const bits = std::uniform_int_distribution<int>(1, 30)(rng);
        int32_t const magnitude = std::uniform_int_distribution<int32_t>(0, pow2(bits) - 1)(rng);
        return std::bernoulli_distribution()(rng) ? magnitude : -magnitude;
    }
    default:
        return std::uniform_int_distribution<int32_t>(-pow2(20), pow2(20))(rng);
    }
}

// The reference, with luma at most the bit depth's maximum as a picture's filtered luma is, in a
// guarded buffer whose end is the end of the last row.
inline void check_predict_mhccp(KernelTable const& table, std::mt19937& rng) {
    constexpr std::array<int, 10> widths{1, 3, 4, 8, 15, 16, 17, 24, 31, 32};
    constexpr std::array<int, 6> heights{1, 2, 4, 5, 16, 32};
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> neighbours(0, 2);
    for (BitDepth const depth : intra_depths) {
        for (int const direction : {0, 1, 2}) {
            for (int const w : widths) {
                for (int const h : heights) {
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        for (int round = 0; round < 6; ++round) {
                            Guarded<uint8_t> const
                                holder(static_cast<int>(sizeof(MhccpReference)), 1, 0, flush, 0);
                            // The bytes are a page's end or start, 4-aligned as the type is.
                            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
                            auto* const place =
                                reinterpret_cast<MhccpReference*>(holder.view().data);
                            MhccpReference& r = *std::construct_at(place);
                            r.above = round % 2 == 0 ? neighbours(rng) : 0;
                            r.left = round % 3 == 0 ? neighbours(rng) : 0;
                            std::uniform_int_distribution<int> value(0, max_sample(depth));
                            std::bernoulli_distribution coin;
                            // Every sample the maximum, 0 or the maximum, or any.
                            auto const luma_sample = [&](int pattern) -> int {
                                if (pattern == 1) {
                                    return max_sample(depth);
                                }
                                if (pattern == 2) {
                                    return coin(rng) ? max_sample(depth) : 0;
                                }
                                return value(rng);
                            };
                            for (auto& line : r.luma) {
                                for (uint16_t& v : line) {
                                    v = static_cast<uint16_t>(luma_sample(round));
                                }
                            }
                            MhccpParameters parameters{};
                            for (int32_t& p : parameters) {
                                p = any_mhccp_parameter(rng);
                            }
                            Guarded<Sample> const want(w, h, 0, flush, 0);
                            predict_mhccp(r, parameters, direction, want.view(), depth);
                            for (Sample const guard : guard_values<Sample>) {
                                Guarded<Sample> const got(w, h, pad(rng), flush, guard);
                                table.predict_mhccp(r, parameters, direction, got.view(), depth);
                                bool const ok = got.same_samples(want) && got.intact();
                                CHECK(ok);
                                if (!ok) {
                                    std::println(
                                        stderr,
                                        "  predict_mhccp: {}x{}, direction {}, {} bits, "
                                        "above {}, left {}, parameters {} {} {}",
                                        w,
                                        h,
                                        direction,
                                        bit_count(depth),
                                        r.above,
                                        r.left,
                                        parameters[0],
                                        parameters[1],
                                        parameters[2]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- Source statistics

[[nodiscard]] inline bool same_sums(SampleSums const& a, SampleSums const& b) {
    return a.sum == b.sum && a.sum_squares == b.sum_squares && a.gradient_x == b.gradient_x
           && a.gradient_y == b.gradient_y && a.gradient_histogram == b.gradient_histogram;
}

// Rectangles of every width and height around the vector width, anywhere in a plane, and the
// ones that end on the plane's right and bottom edge, whose neighbours repeat.
inline void check_sample_sums(KernelTable const& table, std::mt19937& rng) {
    struct PlaneSize {
        int width;
        int height;
    };

    constexpr std::array<PlaneSize, 7> planes{
        {
            {.width = 4, .height = 4},
            {.width = 8, .height = 8},
            {.width = 17, .height = 9},
            {.width = 33, .height = 17},
            {.width = 64, .height = 64},
            {.width = 130, .height = 5},
            {.width = 1, .height = 7},
        },
    };
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : intra_depths) {
        for (PlaneSize const size : planes) {
            for (Fill const how : every_fill) {
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    Guarded<Sample> const plane(size.width, size.height, pad(rng), flush, 0);
                    fill(plane, how, 0, max_sample(depth), rng);
                    for (int round = 0; round < 24; ++round) {
                        int x = 0;
                        int y = 0;
                        int w = size.width;
                        int h = size.height;
                        if (round > 0) {
                            w = std::uniform_int_distribution<int>(1, size.width)(rng);
                            h = std::uniform_int_distribution<int>(1, size.height)(rng);
                            x = std::uniform_int_distribution<int>(0, size.width - w)(rng);
                            y = std::uniform_int_distribution<int>(0, size.height - h)(rng);
                            if (round % 3 == 1) {
                                x = size.width - w;
                            }
                            if (round % 3 == 2) {
                                y = size.height - h;
                            }
                        }
                        SampleSums const want = sample_sums(plane.cview(), x, y, w, h);
                        SampleSums const got = table.sample_sums(plane.cview(), x, y, w, h);
                        bool const ok = same_sums(got, want);
                        CHECK(ok);
                        if (!ok) {
                            std::println(
                                stderr,
                                "  sample_sums: plane {}x{}, rect {}x{} at ({}, {}), {} bits, fill "
                                "{}",
                                size.width,
                                size.height,
                                w,
                                h,
                                x,
                                y,
                                bit_count(depth),
                                static_cast<int>(how)
                            );
                        }
                    }
                }
            }
        }
    }
}

} // namespace nyav2::test
