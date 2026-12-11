#include "Entropy/level_contexts.hpp"

#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

// Shifts and masks below work on non-negative values: positions, levels and context indices.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

void level_contexts(
    std::span<int32_t const> const coeff,
    LevelContextBlock const& block,
    std::span<uint8_t> const levels,
    std::span<uint8_t> const base,
    std::span<uint8_t> const br
) {
    constexpr TxClass cls = TxClass::Class2d;
    int const bwl = block.bwl;
    auto const at = [&](int const row, int const col) {
        return (row << bwl) + col;
    };
    for (int row = 0; row < block.rows; ++row) {
        for (int col = 0; col < block.cols; ++col) {
            int const pos = at(row, col);
            bool const lf = lf_limits(row, col, cls, block.plane);
            SplitLevel const split = split_level(
                std::abs(coeff[static_cast<size_t>(pos)]),
                coeff_max_level(lf, block.plane),
                block.tcq
            );
            levels[static_cast<size_t>(padded_idx(pos, bwl))] = static_cast<uint8_t>(split.coded);
        }
    }
    for (int row = 0; row < block.rows; ++row) {
        for (int col = 0; col < block.cols; ++col) {
            if (lf_limits(row, col, cls, block.plane)) {
                continue;
            }
            int const pos = at(row, col);
            auto const slot = static_cast<size_t>(padded_idx(pos, bwl));
            if (block.plane == 0) {
                base[slot] = static_cast<uint8_t>(base_ctx(levels, pos, bwl, cls));
                br[slot] = static_cast<uint8_t>(br_ctx(levels, pos, bwl, cls));
            } else {
                base[slot] =
                    static_cast<uint8_t>(base_ctx_chroma(levels, pos, bwl, cls, block.plane));
                br[slot] = static_cast<uint8_t>(br_ctx_chroma(levels, pos, bwl, cls));
            }
        }
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
