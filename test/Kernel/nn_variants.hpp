#pragma once

#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Nn/nn_kernels.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <vector>

// Variant tests of the Nn kernels, against the scalar ones in guarded buffers
// (variant_check.hpp): every length 0 to 300 for `nn_dot`; for `nn_conv_row` every output count
// 1 to 300, strides 1 to 4 and 1 to 9 taps, and the input of exactly the length the contract
// requires. The values follow the kernels' data range (nn_kernels.hpp): the sums fit int32, so
// each trial draws from one of three regimes, wide inputs with narrow weights, the reverse,
// and both medium, each with its extremes. The float kernel follows at the end.

namespace nyav2::test {

inline constexpr int max_nn_length = 300;

// The magnitudes (inputs, weights) a regime allows when `terms` products are summed in an
// accumulator that starts below 2^20.
[[nodiscard]] inline std::array<int, 2> nn_bounds(int regime, int terms) {
    constexpr auto room = int64_t{1073741823};
    int64_t const n = std::max(terms, 1);
    int64_t narrow = std::min<int64_t>(32767, room / (32768 * n));
    narrow = std::max<int64_t>(narrow, 1);
    int64_t medium = 1;
    while ((medium + 1) * (medium + 1) * n <= room && medium < 32767) {
        ++medium;
    }
    switch (regime) {
    case 0:
        return {32767, static_cast<int>(narrow)};
    case 1:
        return {static_cast<int>(narrow), 32767};
    default:
        return {static_cast<int>(medium), static_cast<int>(medium)};
    }
}

// Fills `buffer` with values of magnitude `bound`; the lowest int16 only where `bound` is the
// full range (`-32768` times `-32768` is the largest product).
inline void fill_nn(Guarded<int16_t> const& buffer, Fill how, int bound, std::mt19937& rng) {
    fill(buffer, how, bound == 32767 ? -32768 : -bound, bound, rng);
}

inline void check_nn_dot(KernelTable const& table, std::mt19937& rng) {
    for (int length = 0; length <= max_nn_length; ++length) {
        for (int regime = 0; regime < 3; ++regime) {
            Flush const flush = (length + regime) % 2 == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            auto const [a_bound, b_bound] = nn_bounds(regime, length);
            Fill const how = every_fill[static_cast<size_t>(length + regime) % every_fill.size()];
            Guarded<int16_t> const a(length, 1, 0, flush, 0x5A5A);
            Guarded<int16_t> const b(length, 1, 0, flush, 0x5A5A);
            fill_nn(a, how, a_bound, rng);
            fill_nn(b, every_fill[static_cast<size_t>(length) % every_fill.size()], b_bound, rng);
            std::span<int16_t const> const va(a.view().data, n);
            std::span<int16_t const> const vb(b.view().data, n);
            int32_t const want = nn_dot(va, vb);
            int32_t const got = table.nn_dot(va, vb);
            CHECK(got == want);
            if (got != want) {
                std::println(
                    stderr,
                    "  nn_dot: length {}, regime {}, fill {}",
                    length,
                    regime,
                    static_cast<int>(how)
                );
            }
        }
    }
}

inline void check_nn_conv_row(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int32_t> start(-1048576, 1048576);
    constexpr int max_taps = 9;
    // The taps of every count, once at either end of a mapping (a mapping per call would make
    // the test slow); the values are drawn again for each call.
    std::vector<std::unique_ptr<Guarded<int16_t>>> weights;
    for (int taps = 1; taps <= max_taps; ++taps) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            weights.push_back(std::make_unique<Guarded<int16_t>>(taps, 1, 0, flush, 0x5A5A));
        }
    }
    for (int outputs = 1; outputs <= max_nn_length; ++outputs) {
        Flush const flush = outputs % 2 == 0 ? Flush::End : Flush::Start;
        std::array<std::unique_ptr<Guarded<int32_t>>, 2> accumulators;
        for (size_t g = 0; g < accumulators.size(); ++g) {
            accumulators[g] =
                std::make_unique<Guarded<int32_t>>(outputs, 1, 0, flush, guard_values<int32_t>[g]);
        }
        std::vector<int32_t> initial(static_cast<size_t>(outputs));
        std::vector<int32_t> want(initial.size());
        for (int stride = 1; stride <= 4; ++stride) {
            for (int taps = 1; taps <= max_taps; ++taps) {
                int const regime = (outputs + stride + taps) % 3;
                int const length = ((outputs - 1) * stride) + taps;
                auto const [in_bound, tap_bound] = nn_bounds(regime, taps);
                auto const pick = static_cast<size_t>(outputs) + static_cast<size_t>(stride + taps);
                Guarded<int16_t> const input(length, 1, 0, flush, 0x5A5A);
                Guarded<int16_t> const& tap_buffer =
                    *weights[(static_cast<size_t>(taps - 1) * 2) + (pick % 2)];
                fill_nn(input, every_fill[pick % every_fill.size()], in_bound, rng);
                fill_nn(tap_buffer, every_fill[(pick / 2) % every_fill.size()], tap_bound, rng);
                std::span<int16_t const> const in(input.view().data, static_cast<size_t>(length));
                std::span<int16_t const> const t(tap_buffer.view().data, static_cast<size_t>(taps));
                std::ranges::generate(initial, [&] {
                    return start(rng);
                });
                want = initial;
                nn_conv_row(want, in, t, stride);
                for (auto const& acc : accumulators) {
                    for (size_t i = 0; i < initial.size(); ++i) {
                        (*acc)[i] = initial[i];
                    }
                    table.nn_conv_row(std::span(acc->view().data, initial.size()), in, t, stride);
                    bool ok = acc->intact();
                    for (size_t i = 0; i < initial.size(); ++i) {
                        ok = ok && (*acc)[i] == want[i];
                    }
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  nn_conv_row: {} outputs, stride {}, {} taps, regime {}",
                            outputs,
                            stride,
                            taps,
                            regime
                        );
                        return;
                    }
                }
            }
        }
    }
}

// The float kernel gives the bits of the scalar one, whose order of sums is its specification:
// every length 0 to 300.
inline void check_nn_dot_f32(KernelTable const& table, std::mt19937& rng) {
    std::uniform_real_distribution<float> value(-4.0F, 4.0F);
    for (int length = 0; length <= max_nn_length; ++length) {
        Flush const flush = length % 2 == 0 ? Flush::End : Flush::Start;
        auto const n = static_cast<size_t>(length);
        Guarded<float> const a(length, 1, 0, flush, 77.0F);
        Guarded<float> const b(length, 1, 0, flush, 77.0F);
        std::span<float> const va(a.view().data, n);
        std::span<float> const vb(b.view().data, n);
        for (size_t i = 0; i < n; ++i) {
            va[i] = value(rng);
            vb[i] = value(rng);
        }
        float const want = nn_dot_f32(va, vb);
        float const got = table.nn_dot_f32(va, vb);
        bool const ok = std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(want);
        CHECK(ok);
        if (!ok) {
            std::println(stderr, "  nn_dot_f32: length {}: {} vs {}", length, got, want);
        }
    }
}

} // namespace nyav2::test
