#pragma once

#include "Dsp/distortion.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
#include "Inter/motion_search.hpp"
#include "Inter/warp.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <print>
#include <random>
#include <vector>

// Variant tests of the sub-pixel filter passes: every block side, every bit depth, every
// filter and phase, random and extreme inputs, with guarded buffers (variant_check.hpp).

// Test inputs shift and mask signed values freely.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> every_depth{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

// The reference against the definition, then every variant against the reference.
inline void check_cell_bounds(KernelTable const& table, std::mt19937& rng) {
    constexpr int width = 15 + ((bound_cells - 1) * cell_sum_side) + 1;
    constexpr int height = ((bound_cells - 1) * cell_sum_side) + 1;
    constexpr int full = 0xffff;
    for (Flush const flush : {Flush::End, Flush::Start}) {
        for (Fill const pattern : every_fill) {
            for (Fill const own : every_fill) {
                Guarded<Sample> const sums(width, height, 5, flush, 0);
                Guarded<Sample> const source(16, 1, 0, flush, 0);
                fill(sums, pattern, 0, full, rng);
                fill(source, own, 0, full, rng);
                std::span<uint16_t const, 16> const cells(source.cview().data, 16);
                std::array<uint16_t, 16> want{};
                for (uint32_t const limit : {0U, 1U, 4000U, 0xffffU, 0x10000U}) {
                    uint32_t const below = cell_bounds(sums.cview(), cells, limit, want);
                    for (int p = 0; p < 16; ++p) {
                        uint32_t sum = 0;
                        for (int cell = 0; cell < 16; ++cell) {
                            int const column = p + ((cell % 4) * 4);
                            int const theirs =
                                sums.cview().row((cell / 4) * 4)[static_cast<size_t>(column)];
                            sum += static_cast<uint32_t>(
                                std::abs(theirs - int{cells[static_cast<size_t>(cell)]})
                            );
                        }
                        uint32_t const bound = std::min<uint32_t>(sum, full);
                        CHECK(want[static_cast<size_t>(p)] == bound);
                        CHECK(
                            ((below >> static_cast<unsigned>(p)) & 1U) == (bound < limit ? 1U : 0U)
                        );
                    }
                    for (uint16_t const guard : guard_values<uint16_t>) {
                        Guarded<Sample> const x(width, height, 5, flush, guard);
                        x.copy_from(sums);
                        Guarded<uint16_t> const got(16, 1, 0, flush, guard);
                        uint32_t const theirs = table.cell_bounds(
                            x.cview(),
                            cells,
                            limit,
                            std::span<uint16_t, 16>(got.view().data, 16)
                        );
                        CHECK(theirs == below);
                        CHECK(std::ranges::equal(want, got.cview().row(0)));
                        CHECK(got.intact() && x.intact());
                    }
                }
            }
        }
    }
}

inline void check_sad_row_16(KernelTable const& table, std::mt19937& rng) {
    for (BitDepth const depth : every_depth) {
        for (int height = 1; height <= 16; ++height) {
            for (Flush const flush : {Flush::End, Flush::Start}) {
                for (Fill const pattern : every_fill) {
                    Guarded<Sample> const src(16, height, 3, flush, 0);
                    Guarded<Sample> const ref(31, height, 1, flush, 0);
                    fill(src, pattern, 0, max_sample(depth), rng);
                    fill(
                        ref,
                        pattern == Fill::Max ? Fill::Zero : pattern,
                        0,
                        max_sample(depth),
                        rng
                    );
                    std::array<uint32_t, 16> want{};
                    sad_row_16(src.cview(), ref.cview(), want);
                    for (uint32_t const guard : guard_values<uint32_t>) {
                        Guarded<Sample> const x(16, height, 3, flush, static_cast<Sample>(guard));
                        Guarded<Sample> const y(31, height, 1, flush, static_cast<Sample>(guard));
                        x.copy_from(src);
                        y.copy_from(ref);
                        Guarded<uint32_t> const got(16, 1, 0, flush, guard);
                        table.sad_row_16(
                            x.cview(),
                            y.cview(),
                            std::span<uint32_t, 16>(got.view().data, 16)
                        );
                        CHECK(std::ranges::equal(want, got.cview().row(0)));
                        CHECK(got.intact() && x.intact() && y.intact());
                    }
                }
            }
        }
    }
}

inline constexpr std::array<InterpFilter, 4> every_interp_filter{
    InterpFilter::EightTap,
    InterpFilter::EightTapSmooth,
    InterpFilter::EightTapSharp,
    InterpFilter::Bilinear,
};

// The range of an intermediate value, the input of the vertical pass (convolve.hpp).
inline constexpr int intermediate_min = -7166;
inline constexpr int intermediate_max = 23546;

// One shape and kernel of a sub-pixel pass.
struct PassCase {
    int width = 0;
    int height = 0;
    InterpFilter filter = InterpFilter::EightTap;
    int phase = 0;
    BitDepth depth = BitDepth::Ten;
    Fill fill = Fill::Random;
    int pad = 0;
};

inline void report(char const* kernel, PassCase const& c) {
    std::println(
        stderr,
        "  {}: {}x{}, filter {}, phase {}, {} bits, fill {}, pad {}",
        kernel,
        c.width,
        c.height,
        static_cast<int>(c.filter),
        c.phase,
        bit_count(c.depth),
        static_cast<int>(c.fill),
        c.pad
    );
}

// The cases of a pass: every width (or height) from 1 to 128 with a random other side (the
// vertical passes both ways), and every filter and phase on a few shapes, each with a random
// fill.
template<typename F>
void for_each_pass_case(bool vertical, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> small(1, 20);
    std::uniform_int_distribution<int> phase(0, subpel_phases - 1);
    std::uniform_int_distribution<int> filter(0, static_cast<int>(every_interp_filter.size()) - 1);
    std::uniform_int_distribution<int> fill(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : every_depth) {
        for (int side = 1; side <= max_inter_block_size; ++side) {
            PassCase const c{
                .width = vertical ? small(rng) : side,
                .height = vertical ? side : small(rng),
                .filter = every_interp_filter[static_cast<size_t>(filter(rng))],
                .phase = phase(rng),
                .depth = depth,
                .fill = every_fill[static_cast<size_t>(fill(rng))],
                .pad = pad(rng),
            };
            f(c);
            if (vertical) {
                // The vertical passes also run in strips along a row (the AVX-512 ones, 32
                // columns wide): every width as well.
                f(PassCase{
                    .width = side,
                    .height = small(rng),
                    .filter = every_interp_filter[static_cast<size_t>(filter(rng))],
                    .phase = phase(rng),
                    .depth = depth,
                    .fill = every_fill[static_cast<size_t>(fill(rng))],
                    .pad = pad(rng),
                });
            }
        }
        for (InterpFilter const kind : every_interp_filter) {
            for (int p = 0; p < subpel_phases; ++p) {
                for (auto const [w, h] :
                     {std::pair{4, 4}, std::pair{8, 2}, std::pair{2, 8}, std::pair{37, 19}}) {
                    for (Fill const how : every_fill) {
                        f(PassCase{
                            .width = w,
                            .height = h,
                            .filter = kind,
                            .phase = p,
                            .depth = depth,
                            .fill = how,
                            .pad = pad(rng),
                        });
                    }
                }
            }
        }
        // The largest shapes, with extreme samples.
        for (Fill const how : {Fill::Max, Fill::Alternate, Fill::Extremes}) {
            f(PassCase{
                .width = max_inter_block_size,
                .height = max_inter_block_size,
                .filter = InterpFilter::EightTapSharp,
                .phase = phase(rng),
                .depth = depth,
                .fill = how,
                .pad = 3,
            });
        }
    }
}

// The horizontal pass: `dst` is `width` x `height`, the source `width + 7` wide.
inline void check_convolve_horizontal(KernelTable const& table, std::mt19937& rng) {
    for_each_pass_case(false, rng, [&](PassCase const& c) {
        SubpelKernel const kernel = subpel_kernel(c.filter, c.width, c.phase);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<Sample> const src(c.width + subpel_taps - 1, c.height, c.pad, flush, 0x5A5A);
            fill(src, c.fill, 0, max_sample(c.depth), rng);
            Guarded<InterIntermediate> const want(c.width, c.height, c.pad, flush, 0);
            convolve_horizontal(src.cview(), kernel, want.view(), c.depth);
            for (InterIntermediate const guard : guard_values<InterIntermediate>) {
                Guarded<Sample> const in(
                    c.width + subpel_taps - 1,
                    c.height,
                    c.pad,
                    flush,
                    static_cast<Sample>(guard)
                );
                in.copy_from(src);
                Guarded<InterIntermediate> const got(c.width, c.height, c.pad, flush, guard);
                table.convolve_horizontal(in.cview(), kernel, got.view(), c.depth);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("convolve_horizontal", c);
                }
            }
        }
    });
}

// The vertical passes: `src` is the intermediate array, `height + 7` rows.
template<typename Out, typename Scalar, typename Variant>
void check_vertical(char const* name, Scalar scalar, Variant variant, std::mt19937& rng) {
    for_each_pass_case(true, rng, [&](PassCase const& c) {
        SubpelKernel const kernel = subpel_kernel(c.filter, c.height, c.phase);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<InterIntermediate> const
                src(c.width, c.height + inter_extra_rows, c.pad, flush, 0x5A5A);
            fill(src, c.fill, intermediate_min, intermediate_max, rng);
            Guarded<Out> const want(c.width, c.height, c.pad, flush, 0);
            scalar(src.cview(), kernel, want.view(), c.depth);
            for (Out const guard : guard_values<Out>) {
                Guarded<InterIntermediate> const in(
                    c.width,
                    c.height + inter_extra_rows,
                    c.pad,
                    flush,
                    static_cast<InterIntermediate>(guard)
                );
                in.copy_from(src);
                Guarded<Out> const got(c.width, c.height, c.pad, flush, guard);
                variant(in.cview(), kernel, got.view(), c.depth);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report(name, c);
                }
            }
        }
    });
}

inline void check_convolve_vertical(KernelTable const& table, std::mt19937& rng) {
    check_vertical<Sample>("convolve_vertical", convolve_vertical, table.convolve_vertical, rng);
}

inline void check_convolve_vertical_distortion(KernelTable const& table, std::mt19937& rng) {
    auto const check = [&](PassCase const& c) {
        SubpelKernel const kernel = subpel_kernel(c.filter, c.height, c.phase);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<InterIntermediate> const
                src(c.width, c.height + inter_extra_rows, c.pad, flush, 0x5A5A);
            fill(src, c.fill, intermediate_min, intermediate_max, rng);
            Guarded<Sample> const original(c.width, c.height, 3, flush, 0x5555);
            fill(original, c.fill == Fill::Max ? Fill::Zero : c.fill, 0, max_sample(c.depth), rng);
            Guarded<Sample> const pred(c.width, c.height, 0, flush, 0);
            convolve_vertical(src.cview(), kernel, pred.view(), c.depth);
            for (SubpelMetric const metric : {SubpelMetric::Sad, SubpelMetric::Sse}) {
                uint64_t const want =
                    metric == SubpelMetric::Sad
                        ? sad(original.cview(), pred.cview())
                        : static_cast<uint64_t>(sse(original.cview(), pred.cview()));
                CHECK(
                    convolve_vertical_distortion(
                        src.cview(),
                        kernel,
                        original.cview(),
                        c.depth,
                        metric
                    )
                    == want
                );
                CHECK(
                    table.convolve_vertical_distortion(
                        src.cview(),
                        kernel,
                        original.cview(),
                        c.depth,
                        metric
                    )
                    == want
                );
            }
            CHECK(src.intact() && original.intact());
        }
    };
    for_each_pass_case(true, rng, check);
    // Whole strips, including the worst-case 64x64 SSE and the one-tap phase.
    for (BitDepth const depth : every_depth) {
        for (InterpFilter const filter : every_interp_filter) {
            for (int phase = 0; phase < subpel_phases; ++phase) {
                for (int const side : {16, 64}) {
                    check({
                        .width = side,
                        .height = side,
                        .filter = filter,
                        .phase = phase,
                        .depth = depth,
                        .fill = Fill::Random,
                        .pad = 1,
                    });
                }
            }
        }
        check({.width = 64, .height = 64, .depth = depth, .fill = Fill::Max});
    }
}

inline void check_convolve_vertical_compound(KernelTable const& table, std::mt19937& rng) {
    check_vertical<InterPred>(
        "convolve_vertical_compound",
        convolve_vertical_compound,
        table.convolve_vertical_compound,
        rng
    );
}

// --- The combinations of two predictions ----------------------------------------------------
//
// Every width and every height from 1 to 256 (the other side small and random), every bit
// depth, the extreme values of the predictions and of the mask, and for the mask blends every
// subsampling the mask can have.

// One shape of a combination.
struct CombineCase {
    int width = 0;
    int height = 0;
    PlaneSubsampling sub;
    BitDepth depth = BitDepth::Ten;
    Fill fill = Fill::Random;
    int pad = 0;
    int weight = 0;
};

inline void report(char const* kernel, CombineCase const& c) {
    std::println(
        stderr,
        "  {}: {}x{}, subsampling {}{}, {} bits, fill {}, pad {}, weight {}",
        kernel,
        c.width,
        c.height,
        c.sub.x,
        c.sub.y,
        bit_count(c.depth),
        static_cast<int>(c.fill),
        c.pad,
        c.weight
    );
}

inline constexpr std::array<PlaneSubsampling, 3> every_mask_subsampling{
    PlaneSubsampling{.x = 0, .y = 0},
    PlaneSubsampling{.x = 1, .y = 0},
    PlaneSubsampling{.x = 1, .y = 1},
};

template<typename F>
void for_each_combine_case(bool subsampled, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> small(1, 24);
    std::uniform_int_distribution<int> fill(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> weight(cwp_weight_min, cwp_weight_max);
    std::uniform_int_distribution<int> sub(0, static_cast<int>(every_mask_subsampling.size()) - 1);
    auto const make = [&](int width, int height, BitDepth depth, Fill how, int w) {
        return CombineCase{
            .width = width,
            .height = height,
            .sub = subsampled ? every_mask_subsampling[static_cast<size_t>(sub(rng))]
                              : PlaneSubsampling{},
            .depth = depth,
            .fill = how,
            .pad = pad(rng),
            .weight = w,
        };
    };
    for (BitDepth const depth : every_depth) {
        for (int side = 1; side <= max_inter_block_size; ++side) {
            f(make(
                side,
                small(rng),
                depth,
                every_fill[static_cast<size_t>(fill(rng))],
                weight(rng)
            ));
            f(make(
                small(rng),
                side,
                depth,
                every_fill[static_cast<size_t>(fill(rng))],
                weight(rng)
            ));
        }
        // The extreme weights and every fill on shapes of each step width.
        for (int const w : {cwp_weight_min, 0, cwp_weight_max}) {
            for (Fill const how : every_fill) {
                for (int const width : {4, 8, 12, 16, 23, 32, 40, 64}) {
                    f(make(width, 5, depth, how, w));
                }
            }
        }
    }
}

// Runs `scalar` and the variant on guarded copies of the inputs `inputs` describes, and
// compares the destinations. `Dst` is the destination's element type.
inline void check_compound_average(KernelTable const& table, std::mt19937& rng) {
    for_each_combine_case(false, rng, [&](CombineCase const& c) {
        InterPredRange const range = compound_pred_range(c.depth);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<InterPred> const pred0(c.width, c.height, c.pad, flush, 0x5A5A5A5A);
            Guarded<InterPred> const pred1(c.width, c.height, c.pad, flush, 0x5A5A5A5A);
            fill(pred0, c.fill, range.min, range.max, rng);
            fill(
                pred1,
                c.fill == Fill::Alternate ? Fill::Extremes : c.fill,
                range.min,
                range.max,
                rng
            );
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            compound_average(pred0.cview(), pred1.cview(), c.weight, want.view(), c.depth);
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<InterPred> const in0(c.width, c.height, c.pad, flush, guard);
                Guarded<InterPred> const in1(c.width, c.height, c.pad, flush, guard);
                in0.copy_from(pred0);
                in1.copy_from(pred1);
                Guarded<Sample> const
                    got(c.width, c.height, c.pad, flush, static_cast<Sample>(guard));
                table.compound_average(in0.cview(), in1.cview(), c.weight, got.view(), c.depth);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("compound_average", c);
                }
            }
        }
    });
}

// A mask that covers `c`'s block at its subsampling, with weights in [0, 64].
inline void check_blend_compound(KernelTable const& table, std::mt19937& rng) {
    for_each_combine_case(true, rng, [&](CombineCase const& c) {
        InterPredRange const range = compound_pred_range(c.depth);
        int const mask_width = mask_extent(c.width, c.sub.x);
        int const mask_height = mask_extent(c.height, c.sub.y);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<InterPred> const pred0(c.width, c.height, c.pad, flush, 0x5A5A5A5A);
            Guarded<InterPred> const pred1(c.width, c.height, c.pad, flush, 0x5A5A5A5A);
            Guarded<MaskWeight> const mask(mask_width, mask_height, c.pad, flush, 0x5A);
            fill(pred0, c.fill, range.min, range.max, rng);
            fill(pred1, c.fill, range.min, range.max, rng);
            fill(mask, c.fill, 0, mask_weight_max, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            blend_compound(want.view(), pred0.cview(), pred1.cview(), mask.cview(), c.sub, c.depth);
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<InterPred> const in0(c.width, c.height, c.pad, flush, guard);
                Guarded<InterPred> const in1(c.width, c.height, c.pad, flush, guard);
                Guarded<MaskWeight> const
                    in_mask(mask_width, mask_height, c.pad, flush, static_cast<MaskWeight>(guard));
                in0.copy_from(pred0);
                in1.copy_from(pred1);
                in_mask.copy_from(mask);
                Guarded<Sample> const
                    got(c.width, c.height, c.pad, flush, static_cast<Sample>(guard));
                table.blend_compound(
                    got.view(),
                    in0.cview(),
                    in1.cview(),
                    in_mask.cview(),
                    c.sub,
                    c.depth
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("blend_compound", c);
                }
            }
        }
    });
}

// `dst` is read and written: the test runs both kernels on equal copies of it.
inline void check_blend_inter_intra(KernelTable const& table, std::mt19937& rng) {
    for_each_combine_case(true, rng, [&](CombineCase const& c) {
        int const mask_width = mask_extent(c.width, c.sub.x);
        int const mask_height = mask_extent(c.height, c.sub.y);
        int const top = max_sample(c.depth);
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<Sample> const inter(c.width, c.height, c.pad, flush, 0x5A5A);
            Guarded<Sample> const intra(c.width, c.height, c.pad, flush, 0x5A5A);
            Guarded<MaskWeight> const mask(mask_width, mask_height, c.pad, flush, 0x5A);
            fill(inter, c.fill, 0, top, rng);
            fill(intra, c.fill == Fill::Alternate ? Fill::Extremes : c.fill, 0, top, rng);
            fill(mask, c.fill, 0, mask_weight_max, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            want.copy_from(inter);
            blend_inter_intra(want.view(), intra.cview(), mask.cview(), c.sub);
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<Sample> const
                    in_intra(c.width, c.height, c.pad, flush, static_cast<Sample>(guard));
                Guarded<MaskWeight> const
                    in_mask(mask_width, mask_height, c.pad, flush, static_cast<MaskWeight>(guard));
                in_intra.copy_from(intra);
                in_mask.copy_from(mask);
                Guarded<Sample> const
                    got(c.width, c.height, c.pad, flush, static_cast<Sample>(guard));
                got.copy_from(inter);
                table.blend_inter_intra(got.view(), in_intra.cview(), in_mask.cview(), c.sub);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("blend_inter_intra", c);
                }
            }
        }
    });
}

// --- The warp filters -----------------------------------------------------------------------
//
// Models of every shear shape (each of alpha, beta, gamma and delta zero or not), blocks of
// every size class, the reference planes small enough that the filters cross every edge, all
// four subsamplings, every bit depth with both roundings, and extreme reference samples.

struct WarpCase {
    WarpModel model;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    PlaneSubsampling sub;
    int ref_width = 0;
    int ref_height = 0;
    BitDepth depth = BitDepth::Ten;
    bool compound = false;
    Fill fill = Fill::Random;
    int pad = 0;
    RefScale scale;
    std::vector<WarpBox> boxes;
};

inline void report(char const* kernel, WarpCase const& c) {
    auto const& p = c.model.params;
    std::println(
        stderr,
        "  {}: {}x{} at ({}, {}), subsampling {}{}, reference {}x{}, {} bits, compound {}, fill "
        "{}, pad {}, model {} {} {} {} {} {}, scale {} {}",
        kernel,
        c.width,
        c.height,
        c.x,
        c.y,
        c.sub.x,
        c.sub.y,
        c.ref_width,
        c.ref_height,
        bit_count(c.depth),
        c.compound,
        static_cast<int>(c.fill),
        c.pad,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        c.scale.x,
        c.scale.y
    );
}

// A model whose four shear parameters are zero or not as `shape` says (bit 0 alpha, bit 1
// beta, bit 2 gamma, bit 3 delta) when the shear allows it; any other model falls back to a
// gentler one. The translation moves the luma position (centre_x, centre_y) to (target_x,
// target_y); `range` is the largest shear parameter in units of 64.
struct WarpModelSpec {
    int shape = 0;
    int range = 0;
    int centre_x = 0;
    int centre_y = 0;
    int target_x = 0;
    int target_y = 0;
};

inline WarpModel random_warp_model(std::mt19937& rng, WarpModelSpec const& spec) {
    int const shape = spec.shape;
    int const range = spec.range;
    int const centre_x = spec.centre_x;
    int const centre_y = spec.centre_y;
    int const target_x = spec.target_x;
    int const target_y = spec.target_y;
    std::uniform_int_distribution<int> magnitude(1, range);
    std::uniform_int_distribution<int> sign(0, 1);
    auto const draw = [&](bool nonzero) {
        if (!nonzero) {
            return 0;
        }
        return (sign(rng) != 0 ? 1 : -1) * magnitude(rng) * (1 << warp_param_reduce_bits);
    };
    WarpModel model;
    for (int attempt = 0; attempt < 16; ++attempt) {
        int const scaled = std::max(range >> attempt, 1);
        magnitude = std::uniform_int_distribution<int>(1, scaled);
        // p[3] = beta, p[4] = gamma * p[2] / one (about gamma), p[2] = one + alpha, p[5] = one
        // + delta + the product term.
        int const alpha = draw((shape & 1) != 0);
        int const beta = draw((shape & 2) != 0);
        int const gamma = draw((shape & 4) != 0);
        int const delta = draw((shape & 8) != 0);
        model.params[2] = warpedmodel_one + alpha;
        model.params[3] = beta;
        model.params[4] = gamma;
        model.params[5] = warpedmodel_one + delta;
        if (warp_model_in_range(model) && setup_shear(model).valid) {
            break;
        }
        model = WarpModel{};
    }
    // The translation puts the target position at the block centre's image.
    int64_t const projected_x = int64_t{target_x} * warpedmodel_one;
    int64_t const projected_y = int64_t{target_y} * warpedmodel_one;
    model.params[0] = static_cast<int32_t>(
        projected_x - (int64_t{model.params[2]} * centre_x) - (int64_t{model.params[3]} * centre_y)
    );
    model.params[1] = static_cast<int32_t>(
        projected_y - (int64_t{model.params[4]} * centre_x) - (int64_t{model.params[5]} * centre_y)
    );
    return model;
}

template<typename F>
void for_each_warp_case(bool extended, std::mt19937& rng, F const& f) {
    constexpr std::array<int, 8> affine_sides{8, 12, 16, 20, 24, 32, 64, 128};
    constexpr std::array<int, 8> extended_sides{4, 8, 12, 16, 20, 24, 32, 64};
    constexpr std::array<PlaneSubsampling, 4> subsamplings{
        PlaneSubsampling{.x = 0, .y = 0},
        PlaneSubsampling{.x = 1, .y = 1},
        PlaneSubsampling{.x = 1, .y = 0},
        PlaneSubsampling{.x = 0, .y = 1},
    };
    auto const& sides = extended ? extended_sides : affine_sides;
    std::uniform_int_distribution<int> side(0, static_cast<int>(sides.size()) - 1);
    std::uniform_int_distribution<int> plane_side(1, 90);
    std::uniform_int_distribution<int> fill(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> shape(0, 15);
    std::uniform_int_distribution<int> subsampling(0, 3);
    std::uniform_int_distribution<int> position(0, 200);
    std::uniform_int_distribution<int> scale_factor(1 << 10, 1 << 15);
    std::bernoulli_distribution coin;
    int const count = 600;
    for (BitDepth const depth : every_depth) {
        for (bool const compound : {false, true}) {
            for (int n = 0; n < count; ++n) {
                WarpCase c;
                c.width = sides[static_cast<size_t>(side(rng))];
                c.height = sides[static_cast<size_t>(side(rng))];
                c.sub = subsamplings[static_cast<size_t>(subsampling(rng))];
                c.depth = depth;
                c.compound = compound;
                c.fill = every_fill[static_cast<size_t>(fill(rng))];
                c.pad = pad(rng);
                c.ref_width = plane_side(rng);
                c.ref_height = plane_side(rng);
                c.x = position(rng) & ~3;
                c.y = position(rng) & ~3;
                // Where the centre of the block lands in the reference plane: from well outside
                // each edge to well inside the opposite one.
                std::uniform_int_distribution<int> land_x(-24, c.ref_width + 24);
                std::uniform_int_distribution<int> land_y(-24, c.ref_height + 24);
                int const centre_x = (c.x + (c.width / 2)) << c.sub.x;
                int const centre_y = (c.y + (c.height / 2)) << c.sub.y;
                constexpr std::array<int, 3> ranges{4, 40, 400};
                c.model = random_warp_model(
                    rng,
                    WarpModelSpec{
                        .shape = n % 17 < 16 ? shape(rng) : 0,
                        .range = ranges[static_cast<size_t>(n % 3)],
                        .centre_x = centre_x,
                        .centre_y = centre_y,
                        .target_x = land_x(rng) << c.sub.x,
                        .target_y = land_y(rng) << c.sub.y,
                    }
                );
                if (extended && n % 5 == 0) {
                    c.scale = RefScale{.x = scale_factor(rng), .y = scale_factor(rng)};
                }
                for (size_t b = 0; b < warp_box_count(c.width, c.height); ++b) {
                    if (coin(rng)) {
                        c.boxes.push_back(
                            WarpBox{
                                .first_x = 0,
                                .first_y = 0,
                                .last_x = c.ref_width - 1,
                                .last_y = c.ref_height - 1,
                            }
                        );
                        continue;
                    }
                    std::uniform_int_distribution<int> x0(0, c.ref_width - 1);
                    std::uniform_int_distribution<int> y0(0, c.ref_height - 1);
                    int const first_x = x0(rng);
                    int const first_y = y0(rng);
                    c.boxes.push_back(
                        WarpBox{
                            .first_x = first_x,
                            .first_y = first_y,
                            .last_x =
                                std::uniform_int_distribution<int>(first_x, c.ref_width - 1)(rng),
                            .last_y =
                                std::uniform_int_distribution<int>(first_y, c.ref_height - 1)(rng),
                        }
                    );
                }
                f(c);
            }
        }
    }
}

// Runs the scalar kernel and the variant, which `call` runs on a reference and a target,
// and compares the predictions.
template<typename Call>
void check_warp(char const* name, bool extended, Call call, std::mt19937& rng) {
    for_each_warp_case(extended, rng, [&](WarpCase const& c) {
        InterRounding const rounding = inter_rounding(c.depth, c.compound);
        if (!extended && !setup_shear(c.model).valid) {
            return;
        }
        if (extended && !warp_model_in_range(c.model)) {
            return;
        }
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<Sample> const ref(c.ref_width, c.ref_height, c.pad, flush, 0x5A5A);
            fill(ref, c.fill, 0, max_sample(c.depth), rng);
            Guarded<InterPred> const want(c.width, c.height, c.pad, flush, 0);
            call(false, ref.cview(), c, want.view(), rounding);
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<Sample> const
                    in(c.ref_width, c.ref_height, c.pad, flush, static_cast<Sample>(guard));
                in.copy_from(ref);
                Guarded<InterPred> const got(c.width, c.height, c.pad, flush, guard);
                call(true, in.cview(), c, got.view(), rounding);
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report(name, c);
                }
            }
        }
    });
}

inline void check_warp_affine(KernelTable const& table, std::mt19937& rng) {
    check_warp(
        "warp_affine",
        false,
        [&](bool variant,
            ConstPlaneView ref,
            WarpCase const& c,
            InterPredView dst,
            InterRounding r) {
            WarpTarget const target{.pred = dst, .x = c.x, .y = c.y, .sub = c.sub};
            if (variant) {
                table.warp_affine(ref, c.model, target, r);
            } else {
                warp_affine(ref, c.model, target, r);
            }
        },
        rng
    );
}

inline void check_warp_extended(KernelTable const& table, std::mt19937& rng) {
    check_warp(
        "warp_extended",
        true,
        [&](bool variant,
            ConstPlaneView ref,
            WarpCase const& c,
            InterPredView dst,
            InterRounding r) {
            WarpTarget const target{.pred = dst, .x = c.x, .y = c.y, .sub = c.sub};
            if (variant) {
                table.warp_extended(ref, c.model, target, c.scale, c.boxes, r);
            } else {
                warp_extended(ref, c.model, target, c.scale, c.boxes, r);
            }
        },
        rng
    );
}

} // namespace nyav2::test

// NOLINTEND(bugprone-signed-bitwise)
