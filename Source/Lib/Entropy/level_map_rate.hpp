#pragma once

#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/txb_context.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// The rate of the levels of a whole block at once, as a kernel. The rate of a block's levels
// (`coeff_rate`, Entropy/rate_estimator.hpp) needs, for every coded coefficient, the
// `coeff_base` and `coeff_br` contexts, which read the levels to its right and below. When all
// levels are known (the rate of a finished block, not the trellis that chooses them) those
// neighbours are final, and so is everything else a coefficient's rate reads: its own level and,
// with TCQ, the quantizer of the state the decoder is in. So nothing links one position to the
// next. The kernel writes the level map, then takes the contexts of a row of positions from
// shifted loads of the map, turns context, quantizer and level into table indices, looks the
// rates up and adds them, a register of positions at a time.
//
// Approach of SVT-AV1's `svt_av1_get_nz_map_contexts` (the levels as bytes in a padded map, the
// contexts of a row from shifted loads of the rows below) and of its `svt_av1_cost_coeffs_txb`
// (the rate as look-ups by context and clamped level), ported to the contexts of AV2 (spec
// 8.3.2: five neighbours for luma, three for chroma, the diagonal offset, the base range sums
// with their caps) and joined into one pass, since AV2's rate tables are small enough to sit in
// registers.
//
// A luma block's low-frequency region (the ten positions of its first four anti-diagonals) has
// neighbours, caps and tables of its own; the kernel adds its rates too, from the first rows of
// the same map. What stays outside the kernel is what is not a look-up by position: the last
// coefficient, a first coefficient whose parity is hidden, the first coefficient of a chroma
// block, the signs (a count) and the escapes (a chain along the scan, over the few positions
// that have one). `coeff_rate` adds those.
//
// The kernel itself (the dispatch table's `level_map_rate`) is Quant/level_map_rate.hpp; this
// header holds what `coeff_rate` and the kernel share.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// Largest coded coefficient count of a transform block (32x32).
inline constexpr int level_map_max_coeffs = 32 * 32;
// Symbols of `coeff_base` outside the low-frequency region and of `coeff_br`.
inline constexpr int level_map_symbols = 4;
// The `coeff_base` contexts the 2D class reaches outside the low-frequency region: 15 of luma
// (`base_ctx`: 0 to 4 plus the anti-diagonal's 0, 5 or 10) and 8 of chroma (`base_ctx_chroma`:
// 0 to 3, plus 4 for plane 2). `coeff_br` has 7 for luma and 4 for chroma.
inline constexpr int level_map_luma_base_contexts = 15;
inline constexpr int level_map_chroma_base_contexts = 8;
inline constexpr int level_map_luma_br_contexts = 7;
inline constexpr int level_map_chroma_br_contexts = 4;
// The low-frequency region of luma: `coeff_base` has 6 symbols there and the 2D class reaches
// 21 of its contexts (`base_ctx_lf`); `coeff_br` has 14 contexts (`br_ctx_lf`).
inline constexpr int level_map_lf_symbols = 6;
inline constexpr int level_map_lf_base_contexts = 21;
inline constexpr int level_map_lf_br_contexts = 14;

// One transform block of the 2D class (the transform classes with one transformed axis have
// their own neighbours and stay in the scalar code of `coeff_rate`), luma with or without TCQ,
// or chroma.
struct LevelMapArgs {
    // The levels (signed) of the whole block in raster order.
    std::span<int32_t const> coeff;
    // The block's scan (the diagonal one) and its inverse.
    ScanOrder scan;
    // With TCQ, per raster position: the quantizer (bit 1 of the state the decoder is in
    // before the coefficient, 0 or 1) of the positions with a scan index below `last`. The
    // other positions hold anything. Empty without TCQ.
    std::span<uint8_t const> quantizer;
    // The rate rows. Luma: `CoeffRateTables::base[txs]` as one run of
    // `[context][quantizer][symbol]` and `CoeffRateTables::br` as `[context][symbol]`. Chroma:
    // `base_uv` and `br_uv`, both `[context][symbol]`. Every rate is below 2^14.
    std::span<uint16_t const> base;
    std::span<uint16_t const> br;
    // Luma: the rate rows of the low-frequency region, `CoeffRateTables::base_lf[txs]` as one
    // run of `[context][quantizer][symbol]` and `CoeffRateTables::br_lf` as `[context][symbol]`.
    // Empty for chroma.
    std::span<uint16_t const> base_lf;
    std::span<uint16_t const> br_lf;
    int bwl = 2; // log2 of the coded width, 2 to 5
    int height = 4; // coded height, 4 to 32
    int plane = 0;
    bool tcq = false; // luma only
    // The region of the block that holds every non-zero coefficient: the first `rows` rows and
    // the first `cols` columns. The scan walks one anti-diagonal after the other, so a block
    // whose last coefficient lies on anti-diagonal d has them within the first d + 1 rows and
    // columns.
    int rows = 0;
    int cols = 0;
    // The scan index of the block's last coefficient (its end of block less one). The rate is
    // that of the positions before it in scan order.
    int last = 0;
    // The first scan index of the rate: 1 for a luma block whose first coefficient has its
    // parity hidden (it is coded with a rate of its own), else 0.
    int first = 0;
};

// The level map's length for a region of `rows` rows: the rows, their padding,
// `tx_pad_bottom` zero rows and the end padding.
[[nodiscard]] constexpr size_t level_map_extent(int const bwl, int const rows) {
    return (static_cast<size_t>(rows + tx_pad_bottom) * static_cast<size_t>(levels_stride(bwl)))
           + tx_pad_end;
}

[[nodiscard]] constexpr bool level_map_args_valid(
    LevelMapArgs const& a,
    std::span<uint8_t const> const levels,
    std::span<uint32_t const> const escapes
) {
    if (a.bwl < 2 || a.bwl > 5 || a.height < 4 || a.height > 32 || a.plane < 0 || a.plane >= 3
        || (a.plane != 0 && a.tcq)) {
        return false;
    }
    size_t const count = static_cast<size_t>(a.height) << static_cast<size_t>(a.bwl);
    bool const luma = a.plane == 0;
    auto const symbols = static_cast<size_t>(level_map_symbols);
    size_t const base = luma ? static_cast<size_t>(level_map_luma_base_contexts) * 2 * symbols
                             : static_cast<size_t>(level_map_chroma_base_contexts) * symbols;
    size_t const br =
        static_cast<size_t>(luma ? level_map_luma_br_contexts : level_map_chroma_br_contexts)
        * symbols;
    size_t const base_lf =
        static_cast<size_t>(level_map_lf_base_contexts) * 2 * level_map_lf_symbols;
    size_t const br_lf = static_cast<size_t>(level_map_lf_br_contexts) * symbols;
    if (luma ? a.base_lf.size() < base_lf || a.br_lf.size() != br_lf || a.first < 0 || a.first > 1
             : !a.base_lf.empty() || !a.br_lf.empty() || a.first != 0) {
        return false;
    }
    return a.rows >= 1 && a.rows <= a.height && a.cols >= 1 && a.cols <= (1 << a.bwl) && a.last >= 0
           && std::cmp_less(a.last, count) && a.coeff.size() == count && a.scan.scan.size() == count
           && a.scan.iscan.size() == count
           && (a.tcq ? a.quantizer.size() == count : a.quantizer.empty()) && a.base.size() >= base
           && a.br.size() == br && levels.size() == level_map_extent(a.bwl, a.rows)
           && std::cmp_greater_equal(escapes.size(), a.rows);
}

// What the kernel returns.
struct LevelMapRate {
    // The `coeff_base` and `coeff_br` rates of the positions whose scan index is at least
    // `LevelMapArgs::first` and below `LevelMapArgs::last`; of a chroma block, those of them
    // outside the low-frequency region (`lf_limits`: every one but the first coefficient).
    int32_t rate = 0;
    // Non-zero levels of the region.
    int32_t nonzero = 0;
    // Levels of the region that carry an escape: the bits set in `escapes`.
    int32_t escapes = 0;
};

// `level_map_rate` kernel's signature (Quant/level_map_rate.hpp), for `coeff_rate`.
using LevelMapRateFn = LevelMapRate (*)(
    LevelMapArgs const& args,
    std::span<uint8_t> levels,
    std::span<uint32_t> escapes
);

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
