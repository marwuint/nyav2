#pragma once

#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <print>
#include <random>

// Variant tests of the sub-pixel filter passes: every block side, every bit depth, every
// filter and phase, random and extreme inputs, with guarded buffers (variant_check.hpp).

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> every_depth{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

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

// The cases of a pass: every width (or height) from 1 to 256 with a random other side, and
// every filter and phase on a few shapes, each with a random fill.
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
            f(make(side, small(rng), depth, every_fill[static_cast<size_t>(fill(rng))], weight(rng))
            );
            f(make(small(rng), side, depth, every_fill[static_cast<size_t>(fill(rng))], weight(rng))
            );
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
            fill(pred1, c.fill == Fill::Alternate ? Fill::Extremes : c.fill, range.min, range.max, rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            compound_average(pred0.cview(), pred1.cview(), c.weight, want.view(), c.depth);
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<InterPred> const in0(c.width, c.height, c.pad, flush, guard);
                Guarded<InterPred> const in1(c.width, c.height, c.pad, flush, guard);
                in0.copy_from(pred0);
                in1.copy_from(pred1);
                Guarded<Sample> const got(
                    c.width,
                    c.height,
                    c.pad,
                    flush,
                    static_cast<Sample>(guard)
                );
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
            blend_compound(
                want.view(),
                pred0.cview(),
                pred1.cview(),
                mask.cview(),
                c.sub,
                c.depth
            );
            for (InterPred const guard : guard_values<InterPred>) {
                Guarded<InterPred> const in0(c.width, c.height, c.pad, flush, guard);
                Guarded<InterPred> const in1(c.width, c.height, c.pad, flush, guard);
                Guarded<MaskWeight> const in_mask(
                    mask_width,
                    mask_height,
                    c.pad,
                    flush,
                    static_cast<MaskWeight>(guard)
                );
                in0.copy_from(pred0);
                in1.copy_from(pred1);
                in_mask.copy_from(mask);
                Guarded<Sample> const got(
                    c.width,
                    c.height,
                    c.pad,
                    flush,
                    static_cast<Sample>(guard)
                );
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
                Guarded<Sample> const in_intra(
                    c.width,
                    c.height,
                    c.pad,
                    flush,
                    static_cast<Sample>(guard)
                );
                Guarded<MaskWeight> const in_mask(
                    mask_width,
                    mask_height,
                    c.pad,
                    flush,
                    static_cast<MaskWeight>(guard)
                );
                in_intra.copy_from(intra);
                in_mask.copy_from(mask);
                Guarded<Sample> const got(
                    c.width,
                    c.height,
                    c.pad,
                    flush,
                    static_cast<Sample>(guard)
                );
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

} // namespace nyav2::test
