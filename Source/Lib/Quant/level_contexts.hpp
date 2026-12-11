#pragma once

#include "Entropy/level_contexts.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <span>

// The coefficient contexts of a whole block as a kernel; `LevelContextBlock` and what the
// arguments mean are in Entropy/level_contexts.hpp. The scalar kernel is the specification;
// `avx2::` gives the same results.

namespace nyav2 {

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
