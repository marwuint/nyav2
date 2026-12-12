#pragma once

#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/txb_context.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/quantize.hpp"
#include "Quant/rounding.hpp"
#include "Quant/tcq_block_common.hpp"
#include "Quant/tcq_block_search.hpp"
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
// guarded buffers (variant_check.hpp). The TCQ searches: random searches over every transform
// size (see `check_tcq_search` and `for_tcq_blocks`).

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

// The kernels of the whole-block TCQ search (Quant/tcq_block_search.hpp) on random blocks of
// every transform size: default and random rate rows, every regime of `TcqDraw` (values on the
// lattice, where costs tie; values a moderate quantizer leaves; values past the largest
// index), any end of search, with and without a quantizer matrix. The coefficients and the
// scaled values sit against an inaccessible page at either end.
struct TcqBlockTrial {
    size_t tx_size = 0;
    int trial = 0;
    TcqRegime regime = TcqRegime::Ties;
    bool matrix = false;
};

// Random rate rows: the default ones have regularities a wrong index can hide behind. A rate
// is at most 15 bits a symbol (rate_estimator.hpp); `saturating` has rates near the largest
// the walk takes, 2^15 - 1.
inline void randomize_tcq_block_rates(
    CoeffRateTables& tables,
    TcqDraw& draw,
    bool const saturating
) {
    auto const rate = [&] {
        if (saturating) {
            return draw.percent(70) ? draw.in(30000, 32767) : draw.in(0, 32767);
        }
        return draw.in(0, draw.percent(50) ? 2048 : 7680);
    };
    auto const randomize = [&](auto& rows) {
        auto const bytes = std::as_writable_bytes(std::span{rows});
        std::vector<uint16_t> values(bytes.size() / 2);
        for (auto& v : values) {
            v = static_cast<uint16_t>(rate());
        }
        std::memcpy(bytes.data(), values.data(), bytes.size());
    };
    randomize(tables.base);
    randomize(tables.base_lf);
    randomize(tables.base_eob);
    randomize(tables.base_lf_eob);
    randomize(tables.br);
    randomize(tables.br_lf);
    randomize(tables.dc_sign);
    randomize(tables.eob_extra);
    randomize(tables.eob_flag16);
    randomize(tables.eob_flag32);
    randomize(tables.eob_flag64);
    randomize(tables.eob_flag128);
    randomize(tables.eob_flag256);
    randomize(tables.eob_flag512);
    randomize(tables.eob_flag1024);
}

// A coefficient's magnitude in 1/256 of a half step, for a position whose levels reach `top`.
[[nodiscard]] inline int64_t tcq_block_value(TcqDraw& draw, int64_t const top) {
    switch (draw.regime) {
    case TcqRegime::Ties:
        // Quarter steps of a level: on the lattice points and half way between.
        return 128 * draw.in(0, 4 * top);
    case TcqRegime::Typical:
        return draw.percent(40) ? draw.in(0, 600) : draw.in(0, 512 * top);
    case TcqRegime::Extreme:
        return draw.percent(60) ? draw.in(0, 512 * top) : draw.in(0, tcq_pow2(40));
    }
    return 0;
}

// One random block of the transform size of `ctx`, handed to `check`.
template<class Check>
void with_tcq_block(
    CoeffRateContext const& ctx,
    TcqDraw& draw,
    TcqBlockTrial const& trial,
    Check const& check
) {
    // A third of the trials with random rows, of every regime, has the cost of a step
    // saturate on a path that is still there at the end: a bit of 256 units, a step's error
    // past the cap, and a block of a few coefficients, where a lane has one source.
    bool const saturating = trial.trial % 2 == 1 && trial.trial % 18 >= 6 && trial.trial % 18 < 12;
    int const seg_eob = ctx.seg_eob;
    int end = seg_eob;
    if (!draw.percent(30)) {
        end = static_cast<int>(draw.percent(30) ? draw.in(0, 12) : draw.in(0, seg_eob));
        end = std::min(end, seg_eob);
    }
    if (saturating && draw.percent(60)) {
        end = static_cast<int>(std::min<int64_t>(draw.in(1, 3), seg_eob));
    }
    Flush const flush = trial.trial % 4 < 2 ? Flush::End : Flush::Start;
    Guarded<Coeff> const coeff(seg_eob, 1, 0, flush, 0x5A5A5A5A);
    Guarded<int64_t> const scaled(seg_eob, 1, 0, flush, 0x5A5A5A5A5A5A5A5A);
    auto const count = static_cast<size_t>(seg_eob);
    BitDepth const depth = std::array{
        BitDepth::Eight,
        BitDepth::Ten,
        BitDepth::Twelve,
    }[static_cast<size_t>(draw.in(0, 2))];
    int64_t const limit = tcq_pow2(bit_count(depth) + 8) - 1;
    int const log_scale = tx_scale(static_cast<TxSize>(trial.tx_size));
    // Steps of every size; the smallest, under the largest coefficients, scale past 32 bits.
    bool const tiny = draw.regime == TcqRegime::Extreme && draw.percent(25);
    auto const step_of = [&](int64_t const typical) {
        if (tiny) {
            return static_cast<int32_t>(draw.in(1, 3));
        }
        return static_cast<int32_t>(draw.in(1, draw.percent(80) ? typical : max_quant_step));
    };
    std::array<int32_t, 2> const dequant{step_of(2000), step_of(2000)};
    std::vector<int32_t> step(count);
    for (size_t i = 0; i < count; ++i) {
        step[i] = trial.matrix ? step_of(4000) : dequant[i == 0 ? 0 : 1];
    }
    // The largest level a typical position holds, falling off along the scan or not.
    int64_t const peak = draw.in(1, 14);
    bool const falls = draw.percent(70);
    for (int c = 0; c < seg_eob; ++c) {
        auto const pos = static_cast<size_t>(ctx.scan.scan[static_cast<size_t>(c)]);
        int64_t const top = falls ? std::max<int64_t>(1, peak - ((peak * c) / seg_eob)) : peak;
        // With the smallest steps, any magnitude too: scaled values of up to 34 bits.
        int64_t const magnitude =
            tiny && draw.percent(30)
                ? draw.in(0, limit)
                : std::min(
                      ((tcq_block_value(draw, top) * step[pos]) + tcq_pow2(11 + log_scale))
                          / tcq_pow2(12 + log_scale),
                      limit
                  );
        coeff.view().data[pos] = static_cast<Coeff>(draw.percent(50) ? -magnitude : magnitude);
    }
    scale_coefficients(
        std::span<Coeff const>(coeff.view().data, count),
        step,
        quant_table_bits + log_scale + 1 + rounding_bits,
        std::span<int64_t>(scaled.view().data, count)
    );
    // Saturating: a bit of 256 units where a step's error is 2^15 to 2^18.
    int64_t const step_ac = dequant[1];
    check(
        TcqBlockArgs{
            .rate = &ctx,
            .coeff = std::span<Coeff const>(coeff.view().data, count),
            .scaled = std::span<int64_t const>(scaled.view().data, count),
            .dequant = dequant,
            .step = trial.matrix ? std::span<int32_t const>(step) : std::span<int32_t const>{},
            .log_scale = log_scale,
            .depth = depth,
            .end = end,
            .rdmult = saturating
                          ? std::clamp<int64_t>(
                                (step_ac * step_ac) / tcq_pow2(static_cast<int>(draw.in(0, 3))),
                                1,
                                tcq_pow2(32) - 1
                            )
                          : draw.rdmult(),
            .dc_only = draw.percent(70),
        },
        trial
    );
}

// `check(args, trial)` on 90 random blocks of every transform size.
template<class Check>
void for_tcq_blocks(std::mt19937& rng, Check const& check) {
    auto const fc = std::make_unique<FrameContext>();
    init_default(*fc, 120, false);
    auto const tables = std::make_unique<CoeffRateTables>();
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
        for (int trial = 0; trial < 90; ++trial) {
            TcqDraw draw{.rng = rng, .regime = static_cast<TcqRegime>(trial % 3)};
            static_cast<void>(tables->refresh(*fc));
            if (trial % 2 == 1) {
                randomize_tcq_block_rates(*tables, draw, trial % 18 >= 6 && trial % 18 < 12);
            }
            with_tcq_block(
                ctx,
                draw,
                {.tx_size = s, .trial = trial, .regime = draw.regime, .matrix = trial % 6 == 5},
                check
            );
        }
    }
}

struct TcqBlockPaths {
    std::array<std::vector<int32_t>, 2> levels{
        std::vector<int32_t>(tcq_block_max_coeffs),
        std::vector<int32_t>(tcq_block_max_coeffs),
    };
    std::array<std::vector<uint8_t>, 2> states{
        std::vector<uint8_t>(tcq_block_max_coeffs),
        std::vector<uint8_t>(tcq_block_max_coeffs),
    };

    [[nodiscard]] TcqBlockPath path(size_t const which) {
        return {.level = levels[which], .state = states[which]};
    }
};

inline void report_tcq_block(
    char const* const kernel,
    TcqBlockArgs const& args,
    TcqBlockTrial const& trial
) {
    std::println(
        stderr,
        "  {}: tx size {}, trial {}, end {}, regime {}, matrix {}",
        kernel,
        trial.tx_size,
        trial.trial,
        args.end,
        static_cast<int>(trial.regime),
        trial.matrix
    );
}

// The original start calculation, separately for every coefficient and parity.
// Compare even the starts discarded by the walk, including forbidden DC.
inline void check_tcq_starts(TcqBlockArgs const& args, TcqBlockScratch const& scratch) {
    auto const& ctx = *args.rate;
    auto const& t = *ctx.tables;
    auto const txs = static_cast<size_t>(ctx.txs_ctx);
    for (int c = 0; c < args.end; ++c) {
        auto const at = static_cast<size_t>(c);
        int const pos = ctx.scan.scan[at];
        auto const p = static_cast<size_t>(pos);
        int const width = ctx.seg_eob / ctx.height;
        auto const region = tcq_block::region_of((pos / width) + (pos % width));
        auto const e = static_cast<size_t>(base_ctx_eob(ctx.bwl, ctx.height, c));
        auto const* base = region.lf ? t.base_lf_eob[txs][e].data() : t.base_eob[txs][e].data();
        auto const br = static_cast<size_t>(br_ctx_lf_eob(pos, TxClass::Class2d));
        auto const* range = region.lf ? t.br_lf[br].data() : t.br[0].data();
        for (size_t parity = 0; parity < 2; ++parity) {
            int const coded = scratch.coded[p][2 * parity];
            int32_t want = tcq_block::dead_cost;
            if (coded != 0 && (c != 0 || args.dc_only)) {
                int64_t rate =
                    eob_rate(ctx, c + 1).value + base[std::min(coded, region.base_cap) - 1];
                if (coded >= region.base_cap) {
                    rate += range[coded - region.base_cap];
                }
                want = scratch.fixed[p][2 * parity]
                       + static_cast<int32_t>(((rate * scratch.setup.lambda) + 16384) / 32768);
            }
            CHECK(scratch.start[at][parity] == want);
        }
    }
}

// The candidates of the search: with the variant in place of the scalar kernel, a search
// leaves the same bytes in a scratch that held the same junk, so the variant writes what the
// scalar kernel writes and nothing else.
inline void check_tcq_block_candidates(KernelTable const& table, std::mt19937& rng) {
    auto const want_scratch = std::make_unique<TcqBlockScratch>();
    auto const got_scratch = std::make_unique<TcqBlockScratch>();
    TcqBlockPaths paths;
    for_tcq_blocks(rng, [&](TcqBlockArgs const& args, TcqBlockTrial const& trial) {
        std::memset(static_cast<void*>(want_scratch.get()), 0xA5, sizeof(TcqBlockScratch));
        std::memset(static_cast<void*>(got_scratch.get()), 0xA5, sizeof(TcqBlockScratch));
        int const want = tcq_block_search(args, {}, *want_scratch, paths.path(0));
        int const got = tcq_block_search(
            args,
            {.candidates = table.tcq_block_candidates},
            *got_scratch,
            paths.path(1)
        );
        check_tcq_starts(args, *got_scratch);
        bool const ok = want == got
                        && std::memcmp(
                               static_cast<void const*>(want_scratch.get()),
                               static_cast<void const*>(got_scratch.get()),
                               sizeof(TcqBlockScratch)
                           ) == 0;
        CHECK(ok);
        if (!ok) {
            report_tcq_block("tcq_block_candidates", args, trial);
        }
    });
}

// Check every possible truncation of every 2D scan against a forward walk.
inline void check_diagonal_starts() {
    for (size_t s = 0; s < tx_size_count; ++s) {
        auto const size = static_cast<TxSize>(s);
        auto const scan = scan_order(size, TxType::DctDct).scan;
        int const width = txb_width(size);
        int const height = txb_height(size);
        int previous = -1;
        int low = 0;
        for (size_t c = 0; c < scan.size(); ++c) {
            int const diagonal = (scan[c] / width) + (scan[c] % width);
            if (diagonal != previous) {
                low = static_cast<int>(c);
                previous = diagonal;
            }
            auto const start =
                tcq_block::diagonal_start(static_cast<int>(c), scan[c], txb_bwl(size), height);
            CHECK(start.diagonal == diagonal);
            CHECK(start.low == low);
        }
    }
}

// Trace the scalar scratch as before, recovering every nonzero level from
// all four candidates, even when the coded part would have sufficed.
inline void check_tcq_trace(
    TcqBlockArgs const& args,
    TcqBlockScratch const& scratch,
    TcqBlockPath path,
    int end
) {
    auto const* const best = std::ranges::min_element(scratch.cost);
    auto lane = static_cast<size_t>(best - scratch.cost.begin());
    if (*best >= tcq_block::dead_cost) {
        CHECK(end == 0);
        return;
    }
    for (size_t c = 0; std::cmp_less(c, args.end); ++c) {
        auto const from = scratch.from[c][lane];
        size_t const before = from == tcq_block::start_mark ? 0 : from;
        int const coded = scratch.level[c][lane];
        int32_t level = 0;
        if (coded != 0) {
            auto const pos = static_cast<size_t>(args.rate->scan.scan[c]);
            auto const u =
                static_cast<uint32_t>(std::min<int64_t>(args.scaled[pos], tcq_block::max_scaled));
            std::array<int32_t, 4> const choices{
                static_cast<int32_t>(2 * ((u + 512) / 1024)),
                static_cast<int32_t>(2 * ((u + 768) / 1024)),
                static_cast<int32_t>((2 * (u / 1024)) + 1),
                static_cast<int32_t>((2 * ((u + 256) / 1024)) + 1),
            };
            size_t const i = static_cast<size_t>(2 * (coded % 2)) + (before / 4);
            level = std::min(choices[i], tcq_block::largest_level[i]);
        }
        CHECK(path.level[c] == level);
        CHECK(path.state[c] == tcq_block::lane_state[before]);
        if (from == tcq_block::start_mark) {
            CHECK(std::cmp_equal(end, c + 1));
            return;
        }
        lane = from;
    }
    CHECK(false);
}

// The walk of the search, after the scalar candidates. The variant's scratch holds junk where
// nothing has been written. It must give the scalar walk's cost in every lane a path reaches,
// and the same path.
inline void check_tcq_block_walk(KernelTable const& table, std::mt19937& rng) {
    check_diagonal_starts();
    auto const want_scratch = std::make_unique<TcqBlockScratch>();
    auto const got_scratch = std::make_unique<TcqBlockScratch>();
    TcqBlockPaths paths;
    for_tcq_blocks(rng, [&](TcqBlockArgs const& args, TcqBlockTrial const& trial) {
        std::memset(static_cast<void*>(got_scratch.get()), 0xA5, sizeof(TcqBlockScratch));
        int const want = tcq_block_search(args, {}, *want_scratch, paths.path(0));
        int const got =
            tcq_block_search(args, {.walk = table.tcq_block_walk}, *got_scratch, paths.path(1));
        check_tcq_trace(args, *want_scratch, paths.path(0), want);
        bool ok = want == got;
        for (size_t lane = 0; std::cmp_less(lane, tcq_block_lanes) && ok; ++lane) {
            int32_t const cost = want_scratch->cost[lane];
            ok = cost < tcq_block::dead_cost ? cost == got_scratch->cost[lane]
                                             : got_scratch->cost[lane] >= tcq_block::dead_cost;
        }
        for (size_t c = 0; std::cmp_less(c, want) && ok; ++c) {
            ok = paths.levels[0][c] == paths.levels[1][c]
                 && paths.states[0][c] == paths.states[1][c];
        }
        CHECK(ok);
        if (!ok) {
            report_tcq_block("tcq_block_walk", args, trial);
        }
    });
}

} // namespace nyav2::test
