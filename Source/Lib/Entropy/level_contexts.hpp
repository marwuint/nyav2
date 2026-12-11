#pragma once

#include "Common/tx_size.hpp"
#include "Entropy/txb_context.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// The coefficient contexts of a whole block at once, as a kernel: the rate of a block's levels
// (`coeff_rate`, Entropy/rate_estimator.hpp) needs, for every coded coefficient, the
// `coeff_base` and `coeff_br` contexts, which read the levels to its right and below. When all
// levels are known (the rate of a finished block, not the trellis that chooses them) those
// neighbours are final, so the contexts of every position come from the level map in one pass
// over its rows, in vector registers, instead of five loads and a chain of minimums for each
// coefficient in scan order. Approach of SVT-AV1's `svt_av1_get_nz_map_contexts` (the levels as
// bytes in a padded map, the contexts of a row from shifted loads of the rows below), which is
// ported here to the contexts of AV2 (spec 8.3.2: five neighbours for luma, three for chroma, the
// diagonal offset, the base range sums with their caps).
//
// The scalar kernel is the specification; `avx2::` gives the same results.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// What the kernel needs to know of the block. The coefficient syntax is the 2D class (the
// transform classes with one transformed axis have their own neighbours and stay in the scalar
// code of `coeff_rate`), luma (with or without TCQ) or chroma.
struct LevelContextBlock {
    int bwl = 2; // log2 of the coded width, 2 to 5
    int height = 4; // coded height, 4 to 32
    int plane = 0;
    bool tcq = false; // luma only
    // The region of the block that holds every non-zero coefficient: the first `rows` rows and
    // the first `cols` columns. A block with `eob` coefficients in scan order has them within
    // the first `eob` rows and columns of a 2D scan (a coefficient on anti-diagonal d has scan
    // index of at least d), so `coeff_rate` passes `min(height, eob)` and `min(width, eob)`.
    int rows = 0;
    int cols = 0;
};

// The level buffers' length: the block, its row padding, `tx_pad_bottom` zero rows and the end
// padding (`levels_extent` of the rate estimator).
[[nodiscard]] constexpr size_t level_context_extent(LevelContextBlock const& b) {
    return (static_cast<size_t>(b.height + tx_pad_bottom)
            * static_cast<size_t>(levels_stride(b.bwl)))
           + tx_pad_end;
}

[[nodiscard]] constexpr bool level_context_args_valid(
    std::span<int32_t const> const coeff,
    LevelContextBlock const& b,
    std::span<uint8_t const> const levels,
    std::span<uint8_t const> const base,
    std::span<uint8_t const> const br
) {
    return b.bwl >= 2 && b.bwl <= 5 && b.height >= 4 && b.height <= 32 && b.plane >= 0
           && b.plane < 3 && (b.plane == 0 || !b.tcq) && b.rows >= 0 && b.rows <= b.height
           && b.cols >= 0 && b.cols <= (1 << b.bwl)
           && coeff.size() == (static_cast<size_t>(b.height) << static_cast<size_t>(b.bwl))
           && levels.size() == level_context_extent(b) && base.size() == levels.size()
           && br.size() == levels.size();
}

// The coded levels (`split_level(|coefficient|, maxLevel, tcq).coded`, with the low-frequency
// `maxLevel` inside the low-frequency region) of the coefficients of the first `rows` rows and
// `cols` columns, in the right padded layout of txb_context.hpp, and for each of those
// positions outside the low-frequency region (`lf_limits`) its `coeff_base` context
// (`base_ctx`, `base_ctx_chroma`; plane 2 adds 4 as `base_ctx_chroma_from_stats` does) and its
// `coeff_br` context (`br_ctx`, `br_ctx_chroma`), at the same indices of `base` and `br`.
//
// `coeff` holds the whole block in raster order; the kernel reads only the region and the
// block's coefficients outside it must all be zero. `levels` must be zero on entry; the kernel
// writes only the positions of the region. `base` and `br` hold anything outside the region and
// at its low-frequency positions after the call, and are written only where the kernel
// documents (a vector variant may write the bytes of its last vector).
void level_contexts(
    std::span<int32_t const> coeff,
    LevelContextBlock const& block,
    std::span<uint8_t> levels,
    std::span<uint8_t> base,
    std::span<uint8_t> br
) NY_PRE(level_context_args_valid(coeff, block, levels, base, br));

namespace avx2 {

void level_contexts(
    std::span<int32_t const> coeff,
    LevelContextBlock const& block,
    std::span<uint8_t> levels,
    std::span<uint8_t> base,
    std::span<uint8_t> br
) NY_PRE(level_context_args_valid(coeff, block, levels, base, br));

} // namespace avx2

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
