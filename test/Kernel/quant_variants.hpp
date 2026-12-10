#pragma once

#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/quantize.hpp"
#include "Quant/tcq_search.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <utility>
#include <vector>

// Variant tests of the Quant kernels: every length up to that of a 32x32 transform and a few
// past it, every shift and depth, with and without a matrix, random and extreme inputs,
// guarded buffers (variant_check.hpp). The TCQ search: random searches over every transform
// size (see `check_tcq_search`).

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

// Every length, every fill, against an inaccessible page at either end: values up to
// `max_error_value` where the sums stay in 63 bits (short spans), else up to the coded range.
inline void check_coeff_error(KernelTable const& table, std::mt19937& rng) {
    for (int length = 0; length <= max_quant_length; ++length) {
        for (int const trial : {0, 1}) {
            Flush const flush = trial == 0 ? Flush::End : Flush::Start;
            auto const n = static_cast<size_t>(length);
            int32_t const top = length <= 16 ? max_error_value : 0xFFFFFF; // 2^24 - 1
            Guarded<Coeff> const coeff(length, 1, 0, flush, 0x5A5A5A5A);
            Guarded<Coeff> const dqcoeff(length, 1, 0, flush, 0x5A5A5A5A);
            fill(
                coeff,
                every_fill[static_cast<size_t>(length + trial) % every_fill.size()],
                -top,
                top,
                rng
            );
            fill(
                dqcoeff,
                every_fill[static_cast<size_t>(length) % every_fill.size()],
                -top,
                top,
                rng
            );
            if (length % 3 == 0) {
                // Reconstructions near the values, as a quantizer makes them.
                std::uniform_int_distribution<int32_t> off(-300, 300);
                for (size_t i = 0; i < n; ++i) {
                    dqcoeff[i] = std::clamp(coeff[i] + off(rng), -top, top);
                }
            }
            std::span<Coeff const> const values(coeff.view().data, n);
            std::span<Coeff const> const reconstructed(dqcoeff.view().data, n);
            CoeffError const want = coeff_error(values, reconstructed);
            CoeffError const got = table.coeff_error(values, reconstructed);
            bool const ok = got.error == want.error && got.energy == want.energy;
            CHECK(ok);
            if (!ok) {
                std::println(stderr, "  coeff_error: length {}, trial {}", length, trial);
            }
        }
    }
}

// What a random TCQ search draws from: ties (a few small distortions and rates, often a zero
// multiplier), typical values, and extremes (escapes up to the largest index, large
// distortions and multipliers).
// 2^n.
[[nodiscard]] constexpr int64_t tcq_pow2(int const n) {
    return static_cast<int64_t>(uint64_t{1} << static_cast<unsigned>(n));
}

enum class TcqRegime : uint8_t {
    Ties,
    Typical,
    Extreme,
};

struct TcqDraw {
    std::mt19937& rng;
    TcqRegime regime;

    [[nodiscard]] int64_t in(int64_t const low, int64_t const high) {
        return std::uniform_int_distribution<int64_t>(low, high)(rng);
    }

    [[nodiscard]] bool percent(int const p) {
        return in(0, 99) < p;
    }

    [[nodiscard]] int32_t level() {
        switch (regime) {
        case TcqRegime::Ties:
            return static_cast<int32_t>(in(0, 7));
        case TcqRegime::Typical:
            return static_cast<int32_t>(percent(80) ? in(0, 6) : in(0, 40));
        case TcqRegime::Extreme:
            return static_cast<int32_t>(percent(50) ? in(0, 12) : in(0, tcq_pow2(19) - 1));
        }
        return 0;
    }

    [[nodiscard]] int64_t cost() {
        switch (regime) {
        case TcqRegime::Ties:
            return 256 * in(-2, 2);
        case TcqRegime::Typical:
            return in(-tcq_pow2(22), tcq_pow2(22));
        case TcqRegime::Extreme:
            return in(-tcq_pow2(40), tcq_pow2(40));
        }
        return 0;
    }

    [[nodiscard]] int64_t rdmult() {
        switch (regime) {
        case TcqRegime::Ties:
            return percent(50) ? 0 : 512 * in(0, 2);
        case TcqRegime::Typical:
            return in(0, tcq_pow2(20));
        case TcqRegime::Extreme:
            return percent(30) ? tcq_pow2(32) - 1 : in(0, tcq_pow2(32) - 1);
        }
        return 0;
    }
};

// One coefficient of a random search: up to four distinct levels per quantizer, then junk in
// the unused candidates, which the kernels must not read.
inline TcqCoefficient random_tcq_coefficient(
    TcqDraw& draw,
    CoeffRateContext const& ctx,
    int const c,
    int const pos
) {
    TcqCoefficient k{};
    std::ranges::generate(std::as_writable_bytes(std::span{&k, 1}), [&] {
        return static_cast<std::byte>(draw.in(0, 255));
    });
    auto const width = static_cast<int>(tcq_pow2(ctx.bwl));
    int const max_level = coeff_max_level(lf_limits(pos / width, pos % width, ctx.cls, 0), 0);
    auto const distinct = [&](auto const& levels, int const n, bool const nonzero) {
        for (;;) {
            int32_t const level = std::max(draw.level(), nonzero ? 1 : 0);
            if (std::ranges::find(std::span{levels}.first(static_cast<size_t>(n)), level)
                == std::span{levels}.first(static_cast<size_t>(n)).end()) {
                return level;
            }
        }
    };
    std::array<int32_t, tcq_search_candidates> levels{};
    k.pos = static_cast<int16_t>(pos);
    k.sign = draw.regime == TcqRegime::Ties ? 512 : static_cast<int32_t>(draw.in(0, 1024));
    for (size_t q = 0; q < 2; ++q) {
        int const n = static_cast<int>(draw.in(1, tcq_search_candidates));
        k.count[q] = static_cast<uint8_t>(n);
        for (int i = 0; i < n; ++i) {
            int32_t const level = i == 0 && draw.percent(70) ? 0 : distinct(levels, i, false);
            levels[static_cast<size_t>(i)] = level;
            SplitLevel const split = split_level(level, max_level, true);
            auto const at = static_cast<size_t>(i);
            k.level[at][q] = level;
            k.coded[at][q] = static_cast<uint8_t>(split.coded);
            k.escape[at][q] = level != 0 ? split.escape : -1;
            k.delta[at][q] = level == 0 ? 0 : draw.cost();
        }
    }
    k.start_count = 0;
    if (c > 0 || draw.percent(50)) {
        int const n = static_cast<int>(draw.in(0, tcq_search_candidates));
        int64_t lowest = std::numeric_limits<int64_t>::max();
        for (int i = 0; i < n; ++i) {
            int32_t const level = distinct(levels, i, true);
            levels[static_cast<size_t>(i)] = level;
            auto const at = static_cast<size_t>(i);
            k.start_level[at] = level;
            k.start_coded[at] = static_cast<uint8_t>(split_level(level, max_level, true).coded);
            k.start_rate[at] = draw.regime == TcqRegime::Ties
                                   ? 512 * static_cast<int32_t>(draw.in(1, 3))
                                   : static_cast<int32_t>(draw.in(0, tcq_pow2(16)));
            k.start_hr[at] = static_cast<int32_t>(draw.in(0, draw.percent(50) ? 3 : tcq_pow2(12)));
            k.start_cost[at] = draw.cost();
            lowest = std::min(lowest, k.start_cost[at]);
        }
        k.start_count = static_cast<uint8_t>(n);
        k.start_bound = n == 0 ? tcq_search_no_cost : lowest - draw.in(0, 1);
    }
    return k;
}

// The TCQ search on random searches over every transform size: default and random rate rows,
// every regime of `TcqDraw`, any end of search, both context modes. The variant must give the
// scalar kernel's result, and the same trellis along the path of every surviving state. The
// coefficients sit against an inaccessible page at either end, so reading outside them faults.
inline void check_tcq_search(KernelTable const& table, std::mt19937& rng) {
    auto const fc = std::make_unique<FrameContext>();
    init_default(*fc, 120, false);
    auto const tables = std::make_unique<CoeffRateTables>();
    auto const want_trellis = std::make_unique<TcqTrellis>();
    auto const got_trellis = std::make_unique<TcqTrellis>();
    auto const want_scratch = std::make_unique<TcqScratch>();
    auto const got_scratch = std::make_unique<TcqScratch>();
    std::vector<TcqCoefficient> coeffs(tcq_search_max_coeffs);
    std::array<uint8_t, 16> const neighbours{};
    for (size_t s = 0; s < tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        std::vector<Coeff> const zeros(static_cast<size_t>(txb_width(size) * txb_height(size)));
        CoeffBlock const syntax{
            .coeffs = zeros,
            .tx_size = size,
            .tx_type = TxType::DctDct,
            .plane = 0,
            .plane_bsize = BlockSize::Block64x64,
            .neighbours =
                {
                    .above = std::span{neighbours}.first(static_cast<size_t>(tx_width_unit(size))),
                    .left = std::span{neighbours}.first(static_cast<size_t>(tx_height_unit(size))),
                },
            .flags = {.allow_tcq = true},
        };
        CoeffRateContext const ctx = coeff_rate_context(*tables, syntax);
        for (int trial = 0; trial < 60; ++trial) {
            TcqDraw draw{.rng = rng, .regime = static_cast<TcqRegime>(trial % 3)};
            static_cast<void>(tables->refresh(*fc));
            if (trial % 2 == 1) {
                // Random rows: the default ones have regularities a wrong index can hide behind.
                auto const randomize = [&](auto& rows) {
                    auto const bytes = std::as_writable_bytes(std::span{rows});
                    std::vector<uint16_t> values(bytes.size() / 2);
                    for (auto& v : values) {
                        v = static_cast<uint16_t>(draw.in(0, draw.percent(50) ? 4096 : 65535));
                    }
                    std::memcpy(bytes.data(), values.data(), bytes.size());
                };
                randomize(tables->base);
                randomize(tables->base_lf);
                randomize(tables->br);
                randomize(tables->br_lf);
            }
            int const seg_eob = ctx.seg_eob;
            int end = seg_eob;
            if (!draw.percent(30)) {
                end = static_cast<int>(draw.percent(30) ? draw.in(0, 3) : draw.in(0, seg_eob));
            }
            for (int c = 0; c < end; ++c) {
                coeffs[static_cast<size_t>(c)] =
                    random_tcq_coefficient(draw, ctx, c, ctx.scan.scan[static_cast<size_t>(c)]);
            }
            auto const bytes = static_cast<int>(static_cast<size_t>(end) * sizeof(TcqCoefficient));
            Flush const flush = trial % 4 < 2 ? Flush::End : Flush::Start;
            Guarded<uint8_t> const guarded(bytes, 1, 0, flush, 0x5A);
            std::memcpy(guarded.view().data, coeffs.data(), static_cast<size_t>(bytes));
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): copied in above
            auto const* const copied = reinterpret_cast<TcqCoefficient const*>(guarded.view().data);
            TcqSearchArgs const args{
                .rate = &ctx,
                .coeffs = std::span(copied, static_cast<size_t>(end)),
                .rdmult = draw.rdmult(),
                .exact_contexts = trial % 5 != 4,
            };
            TcqSearchResult const want = tcq_search(args, *want_trellis, *want_scratch);
            TcqSearchResult const got = table.tcq_search(args, *got_trellis, *got_scratch);
            bool ok =
                want.best_state == got.best_state && want.rate == got.rate && want.cost == got.cost;
            for (size_t first = 0; std::cmp_less(first, tcq_search_states) && ok; ++first) {
                if (want.cost[first] == tcq_search_no_cost) {
                    continue;
                }
                size_t state = first;
                for (size_t c = 0; std::cmp_less(c, end) && ok; ++c) {
                    uint8_t const from = want_trellis->from[c][state];
                    ok = want_trellis->level[c][state] == got_trellis->level[c][state]
                         && from == got_trellis->from[c][state];
                    if (from == tcq_path_start) {
                        break;
                    }
                    state = from;
                }
            }
            CHECK(ok);
            if (!ok) {
                std::println(
                    stderr,
                    "  tcq_search: tx size {}, trial {}, end {}, regime {}, exact {}",
                    s,
                    trial,
                    end,
                    static_cast<int>(draw.regime),
                    args.exact_contexts
                );
            }
        }
    }
}

} // namespace nyav2::test
