#pragma once

#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Quant/tcq_block_search.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// Shared constants of the whole-block TCQ search (Quant/tcq_block_search.hpp). Header-only
// constants and constexpr functions: each SIMD file compiles its own copy with its own flags,
// and none may reach the linker.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2::tcq_block {

// The TCQ state of each lane. A lane's quantizer is `lane >> 2`, and the paths that start at
// a coefficient (in state 0, so they leave it in state 0 or 4) land in lanes 0 and 2.
inline constexpr std::array<uint8_t, 8> lane_state{0, 1, 4, 5, 2, 3, 6, 7};
// The lanes a lane's survivor comes from, with an even and with an odd level
// (`Tcq_Next_State` inverted). Both are lanes of the quantizer `lane & 1`.
inline constexpr std::array<uint8_t, 8> even_source{0, 4, 1, 5, 3, 7, 2, 6};
inline constexpr std::array<uint8_t, 8> odd_source{1, 5, 0, 4, 2, 6, 3, 7};

// The cost of a lane no path has reached. A live path costs less than 2^27 (1024 coefficients
// of at most 65535 units and a start), and a dead lane's cost only grows by such steps, so it
// never wins and cannot overflow.
inline constexpr int32_t dead_cost = 1 << 30;
// `TcqBlockScratch::fixed` of a candidate that does not exist, and the largest cost of one.
inline constexpr uint16_t no_candidate = 0xFFFF;
// `TcqBlockScratch::from` of a path's last coefficient, and the view of a path that started
// inside the current anti-diagonal: the first of the zero bytes of a view's row.
inline constexpr uint8_t start_mark = 8;
inline constexpr uint8_t no_view = 8;
// Anti-diagonals of the low-frequency region (`lf_limits` of luma 2D).
inline constexpr int lf_diagonals = 4;

[[nodiscard]] constexpr size_t idx(int const i) {
    return static_cast<size_t>(i);
}

// The 2D scan visits a diagonal from bottom left to top right (Entropy/scan.cpp).
// From any position, including a partial diagonal's last, there is one earlier
// position per row down to the bottom edge or the left edge, whichever comes first.
struct DiagonalStart {
    int diagonal;
    int low;
};

[[nodiscard]] constexpr DiagonalStart diagonal_start(int high, int pos, int bwl, int height) {
    int const row = pos >> bwl;
    int const col = pos - (row << bwl);
    return {.diagonal = row + col, .low = high - std::min(col, height - 1 - row)};
}

// A 32-wide row needs its second register of 16 candidates only if the
// last searched diagonal reaches column 16 there. Narrower blocks keep
// the whole row so every kernel writes the same groups of 16.
[[nodiscard]] constexpr size_t full_width_end(TcqBlockArgs const& args) {
    CoeffRateContext const& ctx = *args.rate;
    if (ctx.bwl != 5 || args.end == 0) {
        return tcq_block_max_coeffs;
    }
    int const pos = ctx.scan.scan[idx(args.end - 1)];
    int const diagonal = (pos >> 5) + (pos & 31);
    return idx(std::max(0, diagonal - 15) * 32);
}

// Largest TCQ index the decoder accepts (it rejects `qIdx >> 20 != 0`), and the largest level
// of each candidate with it: quantizer 0 reconstructs level L at index 2L, quantizer 1 at
// 2L - 1. In the candidate order of `TcqBlockScratch`.
inline constexpr int32_t max_index = (1 << 20) - 1;
inline constexpr std::array<int32_t, 4> largest_level{524286, 524288, 524287, 524287};
// Scaled values are clamped to the largest index.
inline constexpr uint32_t max_scaled = static_cast<uint32_t>(max_index) << 8U;
// The decoder keeps 24 bits of an index times its step (`dequantize_coefficient`).
inline constexpr uint32_t product_mask = 0xFFFFFF;
// A distortion against the cheapest choice of a coefficient counts as at most
// `max_distortion` units: at least 127 bits, which no rate makes up for.
inline constexpr uint32_t max_distortion = 32767;
// Reconstruction errors are squared in 32 bits: where one of a coefficient's is wider than
// `error_bits`, all of them drop the low bits it has too many, and the difference of two
// distortions is raised by twice as many, or by `max_lift`, which raises any difference past
// the cap.
inline constexpr int error_bits = 16;
inline constexpr int max_lift = 15;
// The escape of a level starts one below `maxLevel` with TCQ (`split_level`): the coded
// part is the level below that, else it or one more by the level's parity.
inline constexpr int escape_start = max_base_br_range - 1;
inline constexpr int escape_start_lf = lf_num_base_levels + coeff_base_range;
// The escape's Golomb code with its predictor at zero (`escape_rate`): one low bit after a
// unary prefix of fewer than `escape_prefix_max` ones, else Exp-Golomb of order 2, which is
// `2 * bit_width(escape - escape_long_bias) + 2` bits.
inline constexpr int escape_prefix_max = 5;
inline constexpr int escape_long_bias = 6;

// The context rules of an anti-diagonal of a luma 2D block (`base_ctx`, `base_ctx_lf`,
// `br_ctx` and `br_ctx_lf` of txb_context.hpp): the `coeff_base` context is
// `base_first + min((sum + 1) >> 1, base_max)` with each of the five neighbours capped at
// `near_cap`, the `coeff_br` context `range_first + min((sum + 1) >> 1, 6)` with each of
// three capped at `max_val_br_ctx`.
struct ContextRegion {
    bool lf = false;
    int base_first = 0;
    int base_max = 0;
    int near_cap = 0;
    int range_first = 0;
    int base_cap = 0; // `LevelRates::base_cap`: the level where `coeff_base` saturates
    int max_level = 0; // spec `maxLevel`
};

inline constexpr int range_ctx_max = 6;

// The vector kernels read a region's `coeff_br` rates from a table of eight words per context,
// indexed by the coded part of a level less `base_cap - range_first_slot`: the words 0 to 2 (a
// level without a `coeff_br` symbol) are zero and the words 3 to 6 are the four symbols.
inline constexpr size_t range_rows = 7; // `coeff_br` contexts of a region
inline constexpr size_t range_slots = 8;
inline constexpr int range_first_slot = 3;
inline constexpr size_t base_words = size_t{20} * 2 * 4; // `CoeffRateTables::base` of a size
inline constexpr size_t base_lf_words = size_t{33} * 2 * 6;
inline constexpr int base_stride = 8; // words of a `coeff_base` context
inline constexpr int base_lf_stride = 12;

[[nodiscard]] constexpr ContextRegion region_of(int const diagonal) {
    if (diagonal >= lf_diagonals) {
        // Contexts 0 to 4, 5 to 9 and 10 to 14 by the anti-diagonal.
        constexpr std::array<int, 4> base_first{0, 0, 5, 5};
        return {
            .lf = false,
            .base_first = diagonal < 8 ? base_first[idx(diagonal - lf_diagonals)] : 10,
            .base_max = 4,
            .near_cap = 3,
            .range_first = 0,
            .base_cap = num_base_levels + 1,
            .max_level = max_base_br_range,
        };
    }
    constexpr std::array<int, lf_diagonals> base_first{0, 9, 16, 16};
    constexpr std::array<int, lf_diagonals> base_max{8, 6, 4, 4};
    return {
        .lf = true,
        .base_first = base_first[idx(diagonal)],
        .base_max = base_max[idx(diagonal)],
        .near_cap = 5,
        .range_first = diagonal == 0 ? 0 : 7,
        .base_cap = lf_num_base_levels + 1,
        .max_level = lf_num_base_levels + coeff_base_range + 1,
    };
}

// Which of the vector kernels' three `coeff_br` tables a region reads: `coeff_br`, or the
// half of `coeff_br_lf` its contexts are in.
[[nodiscard]] constexpr size_t range_table_of(ContextRegion const& region) {
    if (!region.lf) {
        return 0;
    }
    return region.range_first == 0 ? 1 : 2;
}

} // namespace nyav2::tcq_block

// NOLINTEND(bugprone-signed-bitwise)
