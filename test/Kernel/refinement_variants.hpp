#pragma once

#include "Inter/refinement.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <print>
#include <random>

// Variant tests of the refinement kernels (optical flow, refine-MV) and BAWP: every side from 1
// up, every bit depth, every pair of optical flow distances, random and extreme inputs, with
// guarded buffers (variant_check.hpp).

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> refinement_depths{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

// Every pair of reduced optical flow distances (7.13.3.9): signs free, magnitudes 1 and 1, 1
// and 2, or 2 and 1.
inline constexpr std::array<OpflDistances, 12> every_opfl_distances{
    {
        {.d0 = 1, .d1 = 1},
        {.d0 = 1, .d1 = -1},
        {.d0 = -1, .d1 = 1},
        {.d0 = -1, .d1 = -1},
        {.d0 = 1, .d1 = 2},
        {.d0 = 1, .d1 = -2},
        {.d0 = -1, .d1 = 2},
        {.d0 = -1, .d1 = -2},
        {.d0 = 2, .d1 = 1},
        {.d0 = 2, .d1 = -1},
        {.d0 = -2, .d1 = 1},
        {.d0 = -2, .d1 = -1},
    },
};

// The shapes the kernels of this family take: every side to `side` against a few random ones,
// and the largest, with a random fill each.
template<typename F>
void for_each_refinement_shape(int side, int largest, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> small(1, side);
    std::uniform_int_distribution<int> fill(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : refinement_depths) {
        for (int s = 1; s <= side; ++s) {
            f(s, small(rng), depth, every_fill[static_cast<size_t>(fill(rng))], pad(rng));
            f(small(rng), s, depth, every_fill[static_cast<size_t>(fill(rng))], pad(rng));
        }
        for (Fill const how : every_fill) {
            f(largest, largest, depth, how, 1);
        }
    }
}

inline void check_opfl_difference(KernelTable const& table, std::mt19937& rng) {
    for_each_refinement_shape(
        40,
        64,
        rng,
        [&](int width, int height, BitDepth depth, Fill how, int pad) {
            OpflDistances const dist = every_opfl_distances[static_cast<size_t>(
                (width + (3 * height)) % static_cast<int>(every_opfl_distances.size())
            )];
            for (Flush const flush : {Flush::End, Flush::Start}) {
                Guarded<Sample> const a(width, height, pad, flush, 0x5A5A);
                Guarded<Sample> const b(width, height, pad + 1, flush, 0x5A5A);
                fill(a, how, 0, max_sample(depth), rng);
                fill(b, how == Fill::Max ? Fill::Zero : how, 0, max_sample(depth), rng);
                Guarded<OpflValue> const want_tmp(width, height, pad + 2, flush, 0);
                Guarded<OpflValue> const want_diff(width, height, pad + 3, flush, 0);
                opfl_difference(
                    a.cview(),
                    b.cview(),
                    dist,
                    want_tmp.view(),
                    want_diff.view(),
                    depth
                );
                for (OpflValue const guard : guard_values<OpflValue>) {
                    Guarded<Sample> const x(width, height, pad, flush, static_cast<Sample>(guard));
                    Guarded<Sample> const
                        y(width, height, pad + 1, flush, static_cast<Sample>(guard));
                    x.copy_from(a);
                    y.copy_from(b);
                    Guarded<OpflValue> const tmp(width, height, pad + 2, flush, guard);
                    Guarded<OpflValue> const diff(width, height, pad + 3, flush, guard);
                    table.opfl_difference(
                        x.cview(),
                        y.cview(),
                        dist,
                        tmp.view(),
                        diff.view(),
                        depth
                    );
                    bool const ok = tmp.same_samples(want_tmp) && tmp.intact()
                                    && diff.same_samples(want_diff) && diff.intact();
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  opfl_difference: {}x{}, d {} {}, {} bits, fill {}, pad {}",
                            width,
                            height,
                            dist.d0,
                            dist.d1,
                            bit_count(depth),
                            static_cast<int>(how),
                            pad
                        );
                    }
                }
            }
        }
    );
}

// The values `opfl_difference` makes, |tmp| <= 768, up to the extremes.
inline void check_opfl_gradients(KernelTable const& table, std::mt19937& rng) {
    for_each_refinement_shape(
        40,
        48,
        rng,
        [&](int width, int height, BitDepth depth, Fill how, int pad) {
            for (Flush const flush : {Flush::End, Flush::Start}) {
                Guarded<OpflValue> const tmp(width, height, pad, flush, 0x5A5A);
                fill(tmp, how, -768, 768, rng);
                Guarded<OpflValue> const want_x(width, height, pad + 1, flush, 0);
                Guarded<OpflValue> const want_y(width, height, pad + 2, flush, 0);
                opfl_gradients(tmp.cview(), want_x.view(), want_y.view());
                for (OpflValue const guard : guard_values<OpflValue>) {
                    Guarded<OpflValue> const in(width, height, pad, flush, guard);
                    in.copy_from(tmp);
                    Guarded<OpflValue> const x(width, height, pad + 1, flush, guard);
                    Guarded<OpflValue> const y(width, height, pad + 2, flush, guard);
                    table.opfl_gradients(in.cview(), x.view(), y.view());
                    bool const ok = x.same_samples(want_x) && x.intact() && y.same_samples(want_y)
                                    && y.intact();
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  opfl_gradients: {}x{}, fill {}, pad {} ({} bits unused)",
                            width,
                            height,
                            static_cast<int>(how),
                            pad,
                            bit_count(depth)
                        );
                    }
                }
            }
        }
    );
}

// The blocks the refine-MV search scores: sides to the tile and its search margin.
inline void check_refinemv_sad(KernelTable const& table, std::mt19937& rng) {
    constexpr int largest = refinemv_tile_side + (2 * refinemv_search_range);
    for_each_refinement_shape(
        largest,
        largest,
        rng,
        [&](int width, int height, BitDepth depth, Fill how, int pad) {
            for (Flush const flush : {Flush::End, Flush::Start}) {
                Guarded<Sample> const a(width, height, pad, flush, 0x5A5A);
                Guarded<Sample> const b(width, height, pad + 1, flush, 0x5A5A);
                fill(a, how, 0, max_sample(depth), rng);
                fill(b, how == Fill::Max ? Fill::Zero : how, 0, max_sample(depth), rng);
                int const want = refinemv_sad(a.cview(), b.cview(), depth);
                for (Sample const guard : guard_values<Sample>) {
                    Guarded<Sample> const x(width, height, pad, flush, guard);
                    Guarded<Sample> const y(width, height, pad + 1, flush, guard);
                    x.copy_from(a);
                    y.copy_from(b);
                    bool const ok = table.refinemv_sad(x.cview(), y.cview(), depth) == want;
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  refinemv_sad: {}x{}, {} bits, fill {}, pad {}",
                            width,
                            height,
                            bit_count(depth),
                            static_cast<int>(how),
                            pad
                        );
                    }
                }
            }
        }
    );
}

// Every side to 40 and the largest blocks, with the model's extremes and typical values.
inline void check_apply_bawp(KernelTable const& table, std::mt19937& rng) {
    constexpr std::array<BawpParams, 7> models{
        {
            {.alpha = 256, .beta = -128},
            {.alpha = 511, .beta = max_bawp_beta},
            {.alpha = -511, .beta = -max_bawp_beta},
            {.alpha = 511, .beta = -max_bawp_beta},
            {.alpha = -511, .beta = max_bawp_beta},
            {.alpha = 0, .beta = 3000},
            {.alpha = 300, .beta = -70000},
        },
    };
    for_each_refinement_shape(
        40,
        128,
        rng,
        [&](int width, int height, BitDepth depth, Fill how, int pad) {
            BawpParams const params =
                models[static_cast<size_t>(width + (5 * height)) % models.size()];
            for (Flush const flush : {Flush::End, Flush::Start}) {
                Guarded<Sample> const start(width, height, pad, flush, 0x5A5A);
                fill(start, how, 0, max_sample(depth), rng);
                Guarded<Sample> const want(width, height, pad, flush, 0x5A5A);
                want.copy_from(start);
                apply_bawp(want.view(), params, depth);
                for (Sample const guard : guard_values<Sample>) {
                    Guarded<Sample> const got(width, height, pad, flush, guard);
                    got.copy_from(start);
                    table.apply_bawp(got.view(), params, depth);
                    bool const ok = got.same_samples(want) && got.intact();
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  apply_bawp: {}x{}, alpha {}, beta {}, {} bits, fill {}, pad {}",
                            width,
                            height,
                            params.alpha,
                            params.beta,
                            bit_count(depth),
                            static_cast<int>(how),
                            pad
                        );
                    }
                }
            }
        }
    );
}

} // namespace nyav2::test
