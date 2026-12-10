#pragma once

#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/quantize.hpp"
#include "check.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <print>
#include <random>
#include <span>

// Variant tests of the Quant kernels: every length up to that of a 32x32 transform and a few
// past it, every shift and depth, with and without a matrix, random and extreme inputs,
// guarded buffers (variant_check.hpp).

namespace nyav2::test {

inline constexpr int max_quant_length = 1024 + 9;
// The largest step: below 2^20, which `invert_quant` assumes.
inline constexpr int32_t max_quant_step = 0xFFFFF;

inline void check_dequantize_block(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int32_t> step(0, max_quant_step);
    std::uniform_int_distribution<int> shift(0, 3);
    for (int length = 0; length <= max_quant_length; ++length) {
        for (int const trial : {0, 1}) {
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            Fill const how = every_fill[static_cast<size_t>(length + trial) % every_fill.size()];
            BitDepth const depth = std::array{
                BitDepth::Eight,
                BitDepth::Ten,
                BitDepth::Twelve,
            }[static_cast<size_t>(length) % 3];
            std::array<int32_t, 2> const dequant{
                length % 7 == 0 ? max_quant_step : step(rng),
                length % 5 == 0 ? max_quant_step : step(rng),
            };
            int const s = shift(rng);
            bool const matrix = (length + trial) % 2 != 0;
            auto const n = static_cast<size_t>(length);
            Guarded<Coeff> const levels(length, 1, 0, flush, 0x5A5A5A5A);
            fill(levels, how, -max_level, max_level, rng);
            Guarded<QmVal> const weights(matrix ? length : 0, 1, 0, flush, 0x5A);
            fill(weights, how, 0, 255, rng);
            std::span<Coeff const> const in(levels.view().data, n);
            std::span<QmVal const> const inverse(weights.view().data, matrix ? n : 0);
            Guarded<Coeff> const want(length, 1, 0, flush, 0);
            dequantize_block(in, dequant, inverse, s, depth, std::span(want.view().data, n));
            for (Coeff const guard : guard_values<Coeff>) {
                Guarded<Coeff> const got(length, 1, 0, flush, guard);
                table.dequantize_block(
                    in,
                    dequant,
                    inverse,
                    s,
                    depth,
                    std::span(got.view().data, n)
                );
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "  dequantize_block: length {}, shift {}, {} bits, matrix {}, fill {}",
                        length,
                        s,
                        bit_count(depth),
                        matrix,
                        static_cast<int>(how)
                    );
                }
            }
        }
    }
}

inline void check_scale_coefficients(KernelTable const& table, std::mt19937& rng) {
    constexpr int32_t lowest = std::numeric_limits<int32_t>::min();
    constexpr int32_t highest = std::numeric_limits<int32_t>::max();
    std::uniform_int_distribution<int> bits(0, max_scale_bits);
    for (int length = 0; length <= max_quant_length; ++length) {
        for (int const trial : {0, 1}) {
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            Fill const how = every_fill[static_cast<size_t>(length + trial) % every_fill.size()];
            int const b = length % 4 == 0 ? max_scale_bits : bits(rng);
            auto const n = static_cast<size_t>(length);
            Guarded<Coeff> const coeff(length, 1, 0, flush, 0x5A5A5A5A);
            fill(coeff, how, lowest, highest, rng);
            // Steps of every size, zero and negative ones included (they divide by 1).
            Guarded<int32_t> const steps(length, 1, 0, flush, 0x5A5A5A5A);
            fill(
                steps,
                every_fill[static_cast<size_t>(length) % every_fill.size()],
                -2,
                highest,
                rng
            );
            if (length % 3 == 0) {
                fill(steps, Fill::Random, 1, 64, rng);
            }
            if (length % 3 == 1) {
                // A coefficient one off its step: quotients just below and above a power of two,
                // where a rounded division would land on the wrong side.
                fill(steps, Fill::Random, max_quant_step + 1, highest - 1, rng);
                std::uniform_int_distribution<int> off(-1, 1);
                for (size_t i = 0; i < coeff.size(); ++i) {
                    int32_t const near = steps[i] + off(rng);
                    coeff[i] = i % 2 == 0 ? near : -near;
                }
            }
            std::span<Coeff const> const values(coeff.view().data, n);
            std::span<int32_t const> const step(steps.view().data, n);
            Guarded<int64_t> const want(length, 1, 0, flush, 0);
            scale_coefficients(values, step, b, std::span(want.view().data, n));
            for (int64_t const guard : guard_values<int64_t>) {
                Guarded<int64_t> const got(length, 1, 0, flush, guard);
                table.scale_coefficients(values, step, b, std::span(got.view().data, n));
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "  scale_coefficients: length {}, bits {}, fill {}",
                        length,
                        b,
                        static_cast<int>(how)
                    );
                }
            }
        }
    }
}

} // namespace nyav2::test
