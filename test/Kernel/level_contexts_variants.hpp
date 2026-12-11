#pragma once

#include "Entropy/txb_context.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/level_contexts.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <print>
#include <random>
#include <span>
#include <vector>

// Variant test of the block contexts kernel (Entropy/level_contexts.hpp): every coded width and
// height, the three planes (luma with and without TCQ), regions from empty to the whole block,
// coefficient magnitudes across the caps of the base and base range contexts, guarded buffers
// (variant_check.hpp). The kernel's `base` and `br` hold anything outside the region and at its
// low-frequency positions, so those are compared where the kernel documents them.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2::test {

// A coefficient magnitude of the kinds the contexts change at: zero most of the time (the
// density of a block near its end), then the levels around every cap (1 to 3 for the base
// contexts, 5 for the range sums, 6 where a luma level escapes, 14 and 15 for the low-frequency
// cap), and anything.
[[nodiscard]] inline int32_t level_context_magnitude(std::mt19937& rng, int const density) {
    std::uniform_int_distribution<int> percent(0, 99);
    if (percent(rng) >= density) {
        return 0;
    }
    std::uniform_int_distribution<int> kind(0, 5);
    std::uniform_int_distribution<int32_t> small(1, 3);
    std::uniform_int_distribution<int32_t> medium(1, 20);
    std::uniform_int_distribution<int32_t> any(1, 1 << 20);
    switch (kind(rng)) {
    case 0:
    case 1:
        return small(rng);
    case 2:
        return medium(rng);
    case 3:
        return 5 + static_cast<int32_t>(rng() % 3);
    case 4:
        return 13 + static_cast<int32_t>(rng() % 4);
    default:
        return any(rng);
    }
}

inline void check_level_contexts(KernelTable const& table, std::mt19937& rng) {
    struct Plane {
        int plane;
        bool tcq;
    };

    constexpr std::array planes{
        Plane{.plane = 0, .tcq = false},
        Plane{.plane = 0, .tcq = true},
        Plane{.plane = 1, .tcq = false},
        Plane{.plane = 2, .tcq = false},
    };
    std::uniform_int_distribution<int> density_pick(0, 3);
    constexpr std::array densities{4, 20, 60, 100};
    for (int bwl = 2; bwl <= 5; ++bwl) {
        for (int height = 4; height <= 32; height *= 2) {
            for (Plane const p : planes) {
                for (int trial = 0; trial < 12; ++trial) {
                    int const width = 1 << bwl;
                    LevelContextBlock
                        block{.bwl = bwl, .height = height, .plane = p.plane, .tcq = p.tcq};
                    // The first trials take the whole block and the empty one, then random regions.
                    if (trial == 0) {
                        block.rows = height;
                        block.cols = width;
                    } else if (trial == 1) {
                        block.rows = 0;
                        block.cols = 0;
                    } else {
                        block.rows = static_cast<int>(rng() % static_cast<unsigned>(height + 1));
                        block.cols = static_cast<int>(rng() % static_cast<unsigned>(width + 1));
                    }
                    Flush const flush = trial % 2 == 0 ? Flush::End : Flush::Start;
                    size_t const extent = level_context_extent(block);
                    auto const count = static_cast<size_t>(height) << static_cast<size_t>(bwl);
                    std::vector<int32_t> coeff(count, 0);
                    int const density = densities[static_cast<size_t>(density_pick(rng))];
                    for (int row = 0; row < block.rows; ++row) {
                        for (int col = 0; col < block.cols; ++col) {
                            int32_t const magnitude = level_context_magnitude(rng, density);
                            coeff
                                [(static_cast<size_t>(row) << static_cast<size_t>(bwl))
                                 + static_cast<size_t>(col)] =
                                    (rng() & 1) != 0 ? -magnitude : magnitude;
                        }
                    }
                    auto const length = static_cast<int>(extent);
                    Guarded<uint8_t> const want_levels(length, 1, 0, flush, 0);
                    Guarded<uint8_t> const want_base(length, 1, 0, flush, 0x5A);
                    Guarded<uint8_t> const want_br(length, 1, 0, flush, 0x5A);
                    std::ranges::fill(std::span(want_levels.view().data, extent), uint8_t{0});
                    level_contexts(
                        coeff,
                        block,
                        std::span(want_levels.view().data, extent),
                        std::span(want_base.view().data, extent),
                        std::span(want_br.view().data, extent)
                    );
                    for (uint8_t const guard : {uint8_t{0x00}, uint8_t{0xA5}}) {
                        Guarded<uint8_t> const got_levels(length, 1, 0, flush, guard);
                        Guarded<uint8_t> const got_base(length, 1, 0, flush, guard);
                        Guarded<uint8_t> const got_br(length, 1, 0, flush, guard);
                        std::ranges::fill(std::span(got_levels.view().data, extent), uint8_t{0});
                        std::ranges::fill(std::span(got_base.view().data, extent), uint8_t{0x5A});
                        std::ranges::fill(std::span(got_br.view().data, extent), uint8_t{0x5A});
                        table.level_contexts(
                            coeff,
                            block,
                            std::span(got_levels.view().data, extent),
                            std::span(got_base.view().data, extent),
                            std::span(got_br.view().data, extent)
                        );
                        bool ok = got_levels.same_samples(want_levels) && got_levels.intact()
                                  && got_base.intact() && got_br.intact();
                        for (int row = 0; row < block.rows; ++row) {
                            for (int col = 0; col < block.cols; ++col) {
                                if (lf_limits(row, col, TxClass::Class2d, p.plane)) {
                                    continue;
                                }
                                auto const slot =
                                    static_cast<size_t>(padded_idx((row << bwl) + col, bwl));
                                ok = ok && got_base[slot] == want_base[slot]
                                     && got_br[slot] == want_br[slot];
                            }
                        }
                        CHECK(ok);
                        if (!ok) {
                            std::println(
                                stderr,
                                "  level_contexts: {}x{} plane {} tcq {} region {}x{} trial {}",
                                width,
                                height,
                                p.plane,
                                p.tcq,
                                block.cols,
                                block.rows,
                                trial
                            );
                        }
                    }
                }
            }
        }
    }
}

} // namespace nyav2::test

// NOLINTEND(bugprone-signed-bitwise)
