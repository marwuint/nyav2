#pragma once

#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/rounding.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <print>
#include <random>
#include <span>
#include <vector>

// Variant tests of the plain rounding kernels (Quant/rounding.hpp): every length up to that of
// a 32x32 transform and a few past it, random scaled values and ones on either side of every
// rounding boundary, the largest scaled values, uniform and per-position offsets, guarded
// buffers (variant_check.hpp).

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2::test {

inline constexpr int max_rounding_length = 1024 + 9;

// The lengths the rounding kernels are tried at: every length up to 70, then every length
// that is a multiple of 16 (the coded sizes of a transform block) or of 7 (anything else), and
// the largest.
[[nodiscard]] inline std::vector<int> rounding_lengths() {
    std::vector<int> lengths;
    for (int length = 0; length <= max_rounding_length; ++length) {
        if (length <= 70 || length % 16 == 0 || length % 7 == 0 || length == max_rounding_length) {
            lengths.push_back(length);
        }
    }
    return lengths;
}

// A scaled value of the kinds the kernels' arithmetic changes at: random, one below, at and one
// above a rounding boundary of either quantizer (`256 - offset` plus a multiple of 256, and of
// 512 for TCQ), and the extremes.
[[nodiscard]] inline int64_t rounding_scaled(std::mt19937& rng, int const offset) {
    std::uniform_int_distribution<int> kind(0, 7);
    std::uniform_int_distribution<int64_t> any(0, rounding_max_scaled - 1);
    std::uniform_int_distribution<int64_t> small(0, 4096);
    std::uniform_int_distribution<int64_t> step(0, 6000);
    std::uniform_int_distribution<int> near(-2, 2);
    switch (kind(rng)) {
    case 0:
        return any(rng);
    case 1:
        return small(rng);
    case 2:
        return rounding_max_scaled - 1 - (step(rng) % 4);
    case 3:
        return 0;
    case 4:
        // The plain boundary of the offset.
        return std::max<int64_t>(0, (step(rng) * 256) + 256 - offset + int64_t{near(rng)});
    case 5:
        // The TCQ boundary above one lattice step: 256 + 512 k + 512 - 2 offset.
        return std::max<int64_t>(
            0,
            256 + (step(rng) * 512) + 512 - (2 * int64_t{offset}) + near(rng)
        );
    case 6:
        // The TCQ boundary below one lattice step and the step itself.
        return std::max<int64_t>(0, 256 - offset + near(rng) + (near(rng) < 0 ? 0 : 255));
    default:
        return std::max<int64_t>(0, (step(rng) * 512) + 512 - (2 * int64_t{offset}) + near(rng));
    }
}

// What the rounding kernels read besides the scaled values: the offsets.
struct RoundingCase {
    int length;
    int trial;
    bool per_position;
    uint8_t uniform;
};

[[nodiscard]] inline RoundingCase rounding_case(
    int const length,
    int const trial,
    std::mt19937& rng
) {
    std::uniform_int_distribution<int> byte(0, 255);
    return {
        .length = length,
        .trial = trial,
        .per_position = (length + trial) % 3 == 0,
        .uniform = static_cast<uint8_t>(length % 5 == 0 ? 255 - (trial * 255) : byte(rng)),
    };
}

inline void check_scan_end_scaled(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    for (int const length : rounding_lengths()) {
        for (int const trial : {0, 1}) {
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            Guarded<int64_t> const scaled(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<int16_t> const iscan(length, 1, 0, flush, 0x5A5A);
            // A random scan: the inverse of a permutation of the positions.
            std::vector<int16_t> permutation(n);
            std::ranges::iota(permutation, int16_t{0});
            std::ranges::shuffle(permutation, rng);
            for (size_t i = 0; i < n; ++i) {
                iscan[i] = permutation[i];
            }
            // Mostly small values, as a block of a moderate quantizer: the end of the scan is
            // where the first few positions end and the rest stay below the threshold.
            for (size_t i = 0; i < n; ++i) {
                scaled[i] = rounding_scaled(rng, byte(rng));
            }
            if (length % 4 == 0) {
                // Everything below the threshold except a few positions.
                for (size_t i = 0; i < n; ++i) {
                    scaled[i] %= 128;
                }
                for (int k = 0; k < 3 && n > 0; ++k) {
                    scaled[static_cast<size_t>(rng() % n)] = 300;
                }
            }
            std::span<int64_t const> const values(scaled.view().data, n);
            std::span<int16_t const> const inverse(iscan.view().data, n);
            std::vector<int64_t> thresholds{0, 1, 128, 256, 300, 511, 512, rounding_max_scaled};
            if (n > 0) {
                int64_t const picked = values[static_cast<size_t>(rng() % n)];
                thresholds.push_back(picked);
                thresholds.push_back(picked + 1);
            }
            for (int64_t const threshold : thresholds) {
                int const want = scan_end_scaled(values, inverse, threshold);
                int const got = table.scan_end_scaled(values, inverse, threshold);
                CHECK(got == want);
                if (got != want) {
                    std::println(
                        stderr,
                        "  scan_end_scaled: length {}, threshold {}, trial {}: {} against {}",
                        length,
                        threshold,
                        trial,
                        got,
                        want
                    );
                }
            }
        }
    }
}

inline void check_round_plain_levels(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int32_t> coefficient(-(1 << 20), 1 << 20);
    for (int const length : rounding_lengths()) {
        for (int const trial : {0, 1}) {
            RoundingCase const c = rounding_case(length, trial, rng);
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            Guarded<Coeff> const coeff(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<int64_t> const scaled(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<uint8_t> const offsets(c.per_position ? length : 0, 1, 0, flush, 0x5A);
            if (c.per_position) {
                fill(offsets, Fill::Random, 0, 255, rng);
            }
            for (size_t i = 0; i < n; ++i) {
                int const offset = c.per_position ? offsets[i] : c.uniform;
                coeff[i] = coefficient(rng);
                scaled[i] = rounding_scaled(rng, offset);
            }
            RoundingOffsets const rounding{
                .per_position =
                    std::span<uint8_t const>(offsets.view().data, c.per_position ? n : 0),
                .uniform = c.uniform,
            };
            std::span<Coeff const> const signs(coeff.view().data, n);
            std::span<int64_t const> const values(scaled.view().data, n);
            Guarded<Coeff> const want(length, 1, 0, flush, 0);
            round_plain_levels(signs, values, rounding, std::span(want.view().data, n));
            for (Coeff const guard : guard_values<Coeff>) {
                Guarded<Coeff> const got(length, 1, 0, flush, guard);
                table.round_plain_levels(signs, values, rounding, std::span(got.view().data, n));
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "  round_plain_levels: length {}, trial {}, per position {}, offset {}",
                        length,
                        trial,
                        c.per_position,
                        c.uniform
                    );
                }
            }
        }
    }
}

inline void check_round_tcq_levels(KernelTable const& table, std::mt19937& rng) {
    for (int const length : rounding_lengths()) {
        for (int const trial : {0, 1}) {
            RoundingCase const c = rounding_case(length, trial, rng);
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            Guarded<int64_t> const scaled(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<uint8_t> const offsets(c.per_position ? length : 0, 1, 0, flush, 0x5A);
            if (c.per_position) {
                fill(offsets, Fill::Random, 0, 255, rng);
            }
            for (size_t i = 0; i < n; ++i) {
                int const offset = c.per_position ? offsets[i] : c.uniform;
                scaled[i] = rounding_scaled(rng, offset);
            }
            RoundingOffsets const rounding{
                .per_position =
                    std::span<uint8_t const>(offsets.view().data, c.per_position ? n : 0),
                .uniform = c.uniform,
            };
            std::span<int64_t const> const values(scaled.view().data, n);
            Guarded<int32_t> const want0(length, 1, 0, flush, 0);
            Guarded<int32_t> const want1(length, 1, 0, flush, 0);
            round_tcq_levels(
                values,
                rounding,
                std::span(want0.view().data, n),
                std::span(want1.view().data, n)
            );
            for (int32_t const guard : guard_values<int32_t>) {
                Guarded<int32_t> const got0(length, 1, 0, flush, guard);
                Guarded<int32_t> const got1(length, 1, 0, flush, guard);
                table.round_tcq_levels(
                    values,
                    rounding,
                    std::span(got0.view().data, n),
                    std::span(got1.view().data, n)
                );
                bool const ok = got0.same_samples(want0) && got0.intact()
                                && got1.same_samples(want1) && got1.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "  round_tcq_levels: length {}, trial {}, per position {}, offset {}",
                        length,
                        trial,
                        c.per_position,
                        c.uniform
                    );
                }
            }
        }
    }
}

inline void check_tcq_indices(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int32_t> level(-(1 << 20), 1 << 20);
    for (int const length : rounding_lengths()) {
        for (int const trial : {0, 1}) {
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            Guarded<Coeff> const levels(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<uint8_t> const quantizer(length, 1, 0, flush, 0x5A);
            for (size_t i = 0; i < n; ++i) {
                bool const zero = byte(rng) < 80;
                levels[i] = zero ? 0 : level(rng) / (1 + (byte(rng) % 4 == 0 ? 0 : 1000));
                // 0 or 1 where the kernel reads it, anything where the level is 0.
                quantizer[i] = static_cast<uint8_t>(levels[i] == 0 ? byte(rng) : byte(rng) & 1);
            }
            std::span<Coeff const> const in(levels.view().data, n);
            std::span<uint8_t const> const q(quantizer.view().data, n);
            Guarded<Coeff> const want(length, 1, 0, flush, 0);
            tcq_indices(in, q, std::span(want.view().data, n));
            for (Coeff const guard : guard_values<Coeff>) {
                Guarded<Coeff> const got(length, 1, 0, flush, guard);
                table.tcq_indices(in, q, std::span(got.view().data, n));
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(stderr, "  tcq_indices: length {}, trial {}", length, trial);
                }
            }
        }
    }
}

} // namespace nyav2::test

// NOLINTEND(bugprone-signed-bitwise)
