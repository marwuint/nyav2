#pragma once

#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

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

inline void check_convolve_vertical_compound(KernelTable const& table, std::mt19937& rng) {
    check_vertical<InterPred>(
        "convolve_vertical_compound",
        convolve_vertical_compound,
        table.convolve_vertical_compound,
        rng
    );
}

} // namespace nyav2::test
