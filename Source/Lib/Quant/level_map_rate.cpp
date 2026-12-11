#include "Quant/level_map_rate.hpp"

#include "Entropy/coeff_writer.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

// Shifts and masks below work on non-negative values: positions, levels and context indices.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> const levels,
    std::span<uint32_t> const escapes
) {
    constexpr TxClass cls = TxClass::Class2d;
    int const bwl = args.bwl;
    bool const luma = args.plane == 0;
    LevelMapRate out;
    // The map, and what it shows of each level: whether it is zero and whether it escapes.
    for (int row = 0; row < args.rows; ++row) {
        uint32_t escaped = 0;
        for (int col = 0; col < args.cols; ++col) {
            int const pos = (row << bwl) + col;
            int const magnitude = std::abs(args.coeff[static_cast<size_t>(pos)]);
            SplitLevel const split = split_level(
                magnitude,
                coeff_max_level(lf_limits(row, col, cls, args.plane), args.plane),
                args.tcq
            );
            levels[static_cast<size_t>(padded_idx(pos, bwl))] = static_cast<uint8_t>(split.coded);
            out.nonzero += static_cast<int32_t>(magnitude != 0);
            escaped |= static_cast<uint32_t>(split.escape >= 0) << static_cast<unsigned>(col);
        }
        escapes[static_cast<size_t>(row)] = escaped;
        out.escapes += std::popcount(escaped);
    }
    // The rates. In scan order, which visits no position after the last.
    constexpr int symbols = level_map_symbols;
    for (int c = args.first; c < args.last; ++c) {
        int const pos = args.scan.scan[static_cast<size_t>(c)];
        int const row = pos >> bwl;
        int const coded = levels[static_cast<size_t>(padded_idx(pos, bwl))];
        if (lf_limits(row, pos - (row << bwl), cls, args.plane)) {
            if (!luma) {
                continue;
            }
            // Six symbols a row, and `coeff_br` from the first level past them.
            int const quantizer = args.tcq ? args.quantizer[static_cast<size_t>(pos)] : 0;
            int const lf_row = (base_ctx_lf(levels, pos, bwl, cls) * 2) + quantizer;
            int const lf_index =
                (lf_row * level_map_lf_symbols) + std::min(coded, lf_num_base_levels + 1);
            out.rate += args.base_lf[static_cast<size_t>(lf_index)];
            if (coded > lf_num_base_levels) {
                int const br_index =
                    (br_ctx_lf(levels, pos, bwl, cls) * symbols) + coded - (lf_num_base_levels + 1);
                out.rate += args.br_lf[static_cast<size_t>(br_index)];
            }
            continue;
        }
        int const symbol = std::min(coded, num_base_levels + 1);
        int base = 0;
        int br = 0;
        if (luma) {
            detail::LevelContexts const contexts = detail::luma_2d_contexts(levels, pos, bwl);
            int const quantizer = args.tcq ? args.quantizer[static_cast<size_t>(pos)] : 0;
            base = (contexts.base * 2) + quantizer;
            br = contexts.br;
        } else {
            base = base_ctx_chroma(levels, pos, bwl, cls, args.plane);
            br = br_ctx_chroma(levels, pos, bwl, cls);
        }
        int const base_index = (base * symbols) + symbol;
        out.rate += args.base[static_cast<size_t>(base_index)];
        if (coded > num_base_levels) {
            int const br_index = (br * symbols) + coded - (num_base_levels + 1);
            out.rate += args.br[static_cast<size_t>(br_index)];
        }
    }
    return out;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
