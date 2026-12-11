#pragma once

#include "Entropy/level_map_rate.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <span>

// The rate of a block's levels from its level map, as a kernel; `LevelMapArgs` and what the
// arguments mean are in Entropy/level_map_rate.hpp. The scalar kernel is the specification;
// `avx2::` and `avx512::` give the same results.

namespace nyav2 {

// Writes the coded levels (`split_level(|coefficient|, maxLevel, tcq).coded`, with the
// low-frequency `maxLevel` inside the low-frequency region) of the coefficients of the first
// `rows` rows and `cols` columns to `levels`, in the right padded layout of txb_context.hpp,
// and to `escapes[row]` the columns of that row whose level carries an escape, one bit each.
// Returns the sum of the `coeff_base` and `coeff_br` rates of the positions whose scan index is
// from `args.first` and below `args.last`, and the counts of the region's non-zero and escaped
// levels. Outside the low-frequency region (`lf_limits`) the contexts are those of `base_ctx`
// and `br_ctx` (`base_ctx_chroma` and `br_ctx_chroma` for chroma; plane 2 adds 4 to the base
// context, as `base_ctx_chroma_from_stats` does). Inside it they are those of `base_ctx_lf` and
// `br_ctx_lf` for luma; a chroma block's low-frequency position, its first, is left out.
//
// The kernel reads only the region of `args.coeff`; the block's coefficients outside it must
// all be zero, and every position with a scan index up to `args.last` must lie inside it.
// `levels` must be zero on entry; the kernel writes only the positions of the region, and of
// `escapes` only the first `rows` entries.
[[nodiscard]] LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> levels,
    std::span<uint32_t> escapes
) NY_PRE(level_map_args_valid(args, levels, escapes));

namespace avx2 {

[[nodiscard]] LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> levels,
    std::span<uint32_t> escapes
) NY_PRE(level_map_args_valid(args, levels, escapes));

} // namespace avx2

namespace avx512 {

[[nodiscard]] LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> levels,
    std::span<uint32_t> escapes
) NY_PRE(level_map_args_valid(args, levels, escapes));

} // namespace avx512

} // namespace nyav2
