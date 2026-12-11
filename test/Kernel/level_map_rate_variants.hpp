#pragma once

#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/txb_context.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "Quant/level_map_rate.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <span>

// Variant test of the level map rate kernel (Entropy/level_map_rate.hpp): every coded size, the
// three planes (luma with and without TCQ), blocks from one coefficient to the whole area,
// coefficient magnitudes across the caps of the base and base range contexts and of the
// escapes, rate tables of random rates at their smallest length, and every buffer the kernel
// reads or writes guarded (variant_check.hpp). The quantizers and the map hold a pattern
// wherever the kernel may not read them, so a variant that reads one there changes its result.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2::test {

// A coefficient magnitude of the kinds the rate changes at: zero most of the time (the
// density of a block near its end), then the levels around every cap (1 to 3 for the base
// contexts, 5 for the range sums, 4 to 9 where a level escapes inside and outside the
// low-frequency region), and anything.
[[nodiscard]] inline int32_t level_map_magnitude(std::mt19937& rng, int const density) {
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
    case 4:
        return 4 + static_cast<int32_t>(rng() % 6);
    default:
        return any(rng);
    }
}

// The buffers of one call of the kernel, each against an inaccessible page.
struct LevelMapCase {
    LevelMapCase(LevelMapArgs const& args, Flush const flush, uint8_t const guard)
        : coeff(length(args.coeff), 1, 0, flush, 0)
        , scan(length(args.scan.scan), 1, 0, flush, 0)
        , iscan(length(args.scan.iscan), 1, 0, flush, 0)
        , quantizer(length(args.quantizer), 1, 0, flush, guard)
        , base(length(args.base), 1, 0, flush, 0)
        , br(length(args.br), 1, 0, flush, 0)
        , base_lf(length(args.base_lf), 1, 0, flush, 0)
        , br_lf(length(args.br_lf), 1, 0, flush, 0)
        , levels(static_cast<int>(level_map_extent(args.bwl, args.rows)), 1, 0, flush, guard)
        , escapes(args.rows, 1, 0, flush, guard)
        , guarded(args) {
        std::ranges::copy(args.coeff, coeff.view().data);
        std::ranges::copy(args.scan.scan, scan.view().data);
        std::ranges::copy(args.scan.iscan, iscan.view().data);
        std::ranges::copy(args.base, base.view().data);
        std::ranges::copy(args.br, br.view().data);
        std::ranges::copy(args.base_lf, base_lf.view().data);
        std::ranges::copy(args.br_lf, br_lf.view().data);
        // The quantizers of the positions the kernel reads; the guard value in the others.
        for (int c = 0; c < args.last && !args.quantizer.empty(); ++c) {
            auto const pos = static_cast<size_t>(args.scan.scan[static_cast<size_t>(c)]);
            quantizer[pos] = args.quantizer[pos];
        }
        std::ranges::fill(level_span(), uint8_t{0});
        guarded.coeff = {coeff.view().data, args.coeff.size()};
        guarded.scan = {
            .scan = {scan.view().data, args.scan.scan.size()},
            .iscan = {iscan.view().data, args.scan.iscan.size()},
        };
        guarded.quantizer = {quantizer.view().data, args.quantizer.size()};
        guarded.base = {base.view().data, args.base.size()};
        guarded.br = {br.view().data, args.br.size()};
        guarded.base_lf = {base_lf.view().data, args.base_lf.size()};
        guarded.br_lf = {br_lf.view().data, args.br_lf.size()};
    }

    template<class T>
    [[nodiscard]] static int length(std::span<T> const s) {
        return static_cast<int>(s.size());
    }

    [[nodiscard]] std::span<uint8_t> level_span() const {
        return {levels.view().data, levels.size()};
    }

    [[nodiscard]] std::span<uint32_t> escape_span() const {
        return {escapes.view().data, escapes.size()};
    }

    Guarded<int32_t> coeff;
    Guarded<int16_t> scan;
    Guarded<int16_t> iscan;
    Guarded<uint8_t> quantizer;
    Guarded<uint16_t> base;
    Guarded<uint16_t> br;
    Guarded<uint16_t> base_lf;
    Guarded<uint16_t> br_lf;
    Guarded<uint8_t> levels;
    Guarded<uint32_t> escapes;
    LevelMapArgs guarded;
};

struct LevelMapPlane {
    int plane;
    bool tcq;
};

// The inputs of a trial, written anew for each.
struct LevelMapInputs {
    std::array<uint16_t, size_t{level_map_luma_base_contexts} * 2 * level_map_symbols> base_rates{};
    std::array<uint16_t, size_t{level_map_luma_br_contexts} * level_map_symbols> br_rates{};
    std::array<uint16_t, size_t{level_map_lf_base_contexts} * 2 * level_map_lf_symbols>
        base_lf_rates{};
    std::array<uint16_t, size_t{level_map_lf_br_contexts} * level_map_symbols> br_lf_rates{};
    std::array<int32_t, level_map_max_coeffs> coeff{};
    std::array<uint8_t, level_map_max_coeffs> quantizer{};
};

// One block of `tx_size`: the kernel of `table` against the scalar one. The first trials take
// the whole block and a single coefficient, then every short block (where the low-frequency
// region and the last coefficient meet), then anything.
inline void check_level_map_trial(
    KernelTable const& table,
    std::mt19937& rng,
    LevelMapInputs& in,
    TxSize const tx_size,
    LevelMapPlane const p,
    int const trial
) {
    constexpr std::array densities{4, 20, 60, 100};
    constexpr int symbols = level_map_symbols;
    ScanOrder const scan = scan_order(tx_size, TxType::DctDct);
    int const width = txb_width(tx_size);
    int const height = txb_height(tx_size);
    int const bwl = txb_bwl(tx_size);
    int const count = width * height;
    bool const luma = p.plane == 0;
    auto& [base_rates, br_rates, base_lf_rates, br_lf_rates, coeff, quantizer] = in;
    int eob = 1 + static_cast<int>(rng() % static_cast<unsigned>(count));
    if (trial == 0) {
        eob = count;
    } else if (trial < 14) {
        eob = std::min(trial, count);
    }
    int const last = eob - 1;
    int const last_pos = scan.scan[static_cast<size_t>(last)];
    int const diagonals = (last_pos >> bwl) + (last_pos & (width - 1)) + 1;
    // The region is the smallest that holds the block, or (one trial in four) the
    // whole area.
    bool const whole = trial % 4 == 3;
    int const density = densities[rng() % densities.size()];
    std::ranges::fill(coeff, 0);
    for (int c = 0; c <= last; ++c) {
        int32_t const magnitude = level_map_magnitude(rng, density);
        coeff[static_cast<size_t>(scan.scan[static_cast<size_t>(c)])] =
            (rng() & 1) != 0 ? -magnitude : magnitude;
    }
    for (uint8_t& q : quantizer) {
        q = static_cast<uint8_t>(rng() & 1);
    }
    // Rates below 2^13 (a symbol costs at most 12 bits), a few at the top.
    for (std::span<uint16_t> const rates : {
             std::span<uint16_t>{base_rates},
             std::span<uint16_t>{br_rates},
             std::span<uint16_t>{base_lf_rates},
             std::span<uint16_t>{br_lf_rates},
         }) {
        for (uint16_t& rate : rates) {
            rate = static_cast<uint16_t>(rng() % 8 == 0 ? 6144 : rng() % 6145);
        }
    }
    auto const cells = static_cast<size_t>(count);
    LevelMapArgs const args{
        .coeff = std::span<int32_t const>{coeff}.first(cells),
        .scan = scan,
        .quantizer =
            p.tcq ? std::span<uint8_t const>{quantizer}.first(cells) : std::span<uint8_t const>{},
        .base = std::span<uint16_t const>{base_rates}.first(
            luma ? size_t{level_map_luma_base_contexts} * 2 * symbols
                 : size_t{level_map_chroma_base_contexts} * symbols
        ),
        .br = std::span<uint16_t const>{br_rates}.first(
            (luma ? size_t{level_map_luma_br_contexts} : size_t{level_map_chroma_br_contexts})
            * symbols
        ),
        .base_lf = luma ? std::span<uint16_t const>{base_lf_rates} : std::span<uint16_t const>{},
        .br_lf = luma ? std::span<uint16_t const>{br_lf_rates} : std::span<uint16_t const>{},
        .bwl = bwl,
        .height = height,
        .plane = p.plane,
        .tcq = p.tcq,
        .rows = whole ? height : std::min(height, diagonals),
        .cols = whole ? width : std::min(width, diagonals),
        .last = last,
        // A hidden first coefficient, one luma trial in three.
        .first = luma && trial % 3 == 1 ? 1 : 0,
    };
    Flush const flush = trial % 2 == 0 ? Flush::End : Flush::Start;
    LevelMapCase const want(args, flush, 0xA5);
    LevelMapRate const expected =
        level_map_rate(want.guarded, want.level_span(), want.escape_span());
    for (uint8_t const guard : {uint8_t{0x00}, uint8_t{0xA5}, uint8_t{0xFF}}) {
        LevelMapCase const got(args, flush, guard);
        LevelMapRate const result =
            table.level_map_rate(got.guarded, got.level_span(), got.escape_span());
        bool const ok = result.rate == expected.rate && result.nonzero == expected.nonzero
                        && result.escapes == expected.escapes
                        && got.levels.same_samples(want.levels) && got.levels.intact()
                        && got.escapes.same_samples(want.escapes) && got.escapes.intact();
        CHECK(ok);
        if (!ok) {
            std::println(
                stderr,
                "  level_map_rate: {}x{} plane {} tcq {} eob {} region {}x{} trial {}: "
                "rate {} for {}, non-zero {} for {}, escapes {} for {}",
                width,
                height,
                p.plane,
                p.tcq,
                eob,
                args.cols,
                args.rows,
                trial,
                result.rate,
                expected.rate,
                result.nonzero,
                expected.nonzero,
                result.escapes,
                expected.escapes
            );
        }
    }
}

inline void check_level_map_rate(KernelTable const& table, std::mt19937& rng) {
    constexpr std::array planes{
        LevelMapPlane{.plane = 0, .tcq = false},
        LevelMapPlane{.plane = 0, .tcq = true},
        LevelMapPlane{.plane = 1, .tcq = false},
        LevelMapPlane{.plane = 2, .tcq = false},
    };
    LevelMapInputs inputs;
    for (size_t size_index = 0; size_index < tx_size_count; ++size_index) {
        auto const tx_size = static_cast<TxSize>(size_index);
        // A 64 sample side codes 32: those sizes repeat the scans of the smaller ones.
        if (tx_width(tx_size) > 32 || tx_height(tx_size) > 32) {
            continue;
        }
        for (LevelMapPlane const p : planes) {
            for (int trial = 0; trial < 24; ++trial) {
                check_level_map_trial(table, rng, inputs, tx_size, p, trial);
            }
        }
    }
}

} // namespace nyav2::test

// NOLINTEND(bugprone-signed-bitwise)
