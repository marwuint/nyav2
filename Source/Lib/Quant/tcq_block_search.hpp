#pragma once

#include "Common/sample.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// The whole-block TCQ trellis search (`tcq_block_quantize` in Codec/rdoq.hpp): it takes a
// block's scaled coefficients and returns the levels of the cheapest path it finds through
// the eight TCQ states, with the states the decoder visits. It does what
// `fill_tcq_coefficients` and `tcq_search` do together for the exact trellis, in a layout
// made for vector code: 16-bit costs per candidate, 32-bit path costs, one byte per state
// for everything a path remembers.
//
// `tcq_block_search` runs it in four steps:
//  - What does not depend on the path, per raster position of the rows the scan reaches below
//    `TcqBlockArgs::end`: the candidate levels and their distortion, sign and escape costs.
//    This is a kernel (`KernelTable::tcq_block_candidates`): positions are independent, so a
//    register takes sixteen of them.
//  - The cost of ending the block at each scan index.
//  - The search itself, the second kernel (`KernelTable::tcq_block_walk`).
//  - Reading the cheapest path back.
// The scalar kernels here are the specification of the vector variants.
//
// The search, in reverse scan order (AV2 spec 5.20.7.27 `Tcq_Next_State`; a state's quantizer
// is its bit 1). Per coefficient and quantizer there are two candidates besides zero: the
// nearest even level and the nearest odd level, which are the two points of the quantizer
// around the coefficient. An even level and zero lead to the same next state, so each state
// first keeps the cheaper of the two, and each next state then keeps the cheaper of its even
// and its odd predecessor (the even one on a tie, zero before an even level on a tie). A path
// may start at any coefficient with its even or its odd level of quantizer 0 as the block's
// last, replacing the survivor of state 0 or 4 when strictly cheaper.
//
// Contexts are exact for each path, as in the exact trellis. The `coeff_base` and `coeff_br`
// contexts of a coefficient on anti-diagonal d read levels on d + 1 and d + 2 only, and the
// scan walks one anti-diagonal after the other. At the end of each anti-diagonal every state's
// path is traced back through it, which gives the state a column of its own levels in a
// `View`; a state inside the next anti-diagonal remembers which column it descends from.
//
// What it approximates, against `tcq_search` with its default options:
//  - Costs are integers in units of which a bit is 128 to 256 (fewer where bits are cheaper
//    than 1/32 of a squared half step of the AC quantizer): a rate rounds to a unit once per
//    table entry, a distortion once per candidate. A choice that distorts 32767 units more
//    than the cheapest choice of its coefficient counts as that, and a candidate's cost
//    saturates at 65535 units.
//  - The escape of a large level is costed with the predictor at zero (`hr_level_avg`).
//  - A third candidate (the second point below) is not tried.
// The caller evaluates the result exactly and compares it with plain rounding, so none of
// this can make the block cost more than rounding does.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// Largest coded coefficient count of a transform block (32x32).
inline constexpr int tcq_block_max_coeffs = 32 * 32;
// The eight TCQ states sit in eight lanes, in the order `tcq_block::lane_state`.
inline constexpr int tcq_block_lanes = 8;

struct TcqBlockArgs {
    // The block's rate context: luma, 2D class, TCQ (`CoeffRateContext::use_tcq`).
    CoeffRateContext const* rate = nullptr;
    // The coefficients by raster position, and each one's magnitude in 1/256 of a half step
    // of its own quantizer (`scale_coefficients` with the TCQ shift).
    std::span<Coeff const> coeff;
    std::span<int64_t const> scaled;
    // The dequantizer steps of the DC and of the other positions, and with a quantizer matrix
    // the step of every raster position (empty without one).
    std::array<int32_t, 2> dequant{};
    std::span<int32_t const> step;
    // `tx_scale` of the transform, and the bit depth the decoder clamps reconstructions to.
    int log_scale = 0;
    BitDepth depth = BitDepth::Ten;
    // Scan indices below `end` are searched; the block's levels from `end` up are zero.
    int end = 0;
    int64_t rdmult = 0;
    // False when the syntax forbids ending the block at its first coefficient alone.
    bool dc_only = true;
};

// The path found, by scan index, for the indices below the returned end of block: each level
// (not signed) and the state the decoder is in before it.
struct TcqBlockPath {
    std::span<int32_t> level;
    std::span<uint8_t> state;
};

// What a block's kernels share. The search sets every field before its kernels run.
struct TcqBlockSetup {
    // The rounded cost of a rate unit: units per 1/512 bit, in 1/2^15.
    int32_t lambda;
    // A squared reconstruction error is `(error^2 * multiplier + (1 << (down - 1))) >> down`
    // units.
    uint32_t multiplier;
    int32_t down;
    // The rate of the sign of the block's first coefficient.
    int32_t dc_sign;
    // The raster positions the candidates are costed for: whole rows, a multiple of 16
    // positions.
    int32_t extent;
    // The rows of a view the block touches.
    int32_t rows;
};

// Scratch of a search (one per thread, in `RdoqWorkspace`). Nothing carries from one block to
// the next; a block writes only what its `end` needs.
struct TcqBlockScratch {
    static constexpr size_t slots = static_cast<size_t>(tcq_block_max_coeffs);
    // A view holds the levels of the paths on one anti-diagonal: a row of 16 bytes per block
    // row, the level of each lane's path in the first eight and zeros after them, so that the
    // index 8 reads as "no levels" (a path that started after the anti-diagonal). Two
    // anti-diagonals are kept. Rows: the block's 32, two more that a context reads, rounded
    // up to a multiple of four.
    static constexpr size_t view_rows = 36;
    using View = std::array<std::array<uint8_t, 16>, view_rows>;

    alignas(64) std::array<View, 2> views;
    // Written by `tcq_block_candidates`, per raster position: the cost of a zero level, which
    // is its distortion against the cheapest choice of the coefficient.
    alignas(64) std::array<uint16_t, slots> zero;
    TcqBlockSetup setup;
    // The cost of each lane's path at scan index 0.
    alignas(32) std::array<int32_t, 8> cost;
    // Written by `tcq_block_candidates`, per raster position. Candidates are in the order even
    // level of quantizer 0, even of quantizer 1, odd of quantizer 0, odd of quantizer 1.
    //
    // The coded part of each candidate level (`split_level`); 0: no such candidate.
    alignas(64) std::array<std::array<uint16_t, 4>, slots> coded;
    // The cost of each candidate without its `coeff_base` and `coeff_br` rates: distortion
    // against the cheapest choice, sign and escape. 65535 where there is no candidate.
    alignas(64) std::array<std::array<uint16_t, 4>, slots> fixed;
    // Per scan index: the cost of a path whose last coefficient this is, with the even and
    // with the odd level of quantizer 0, before the zero costs of the scan indices above it.
    alignas(64) std::array<std::array<int32_t, 2>, slots> start;
    // Written by `tcq_block_walk`, per scan index and lane: the lane the survivor came from
    // (`tcq_block::start_mark`: it starts here) and the coded part of its level.
    alignas(64) std::array<std::array<uint8_t, 8>, slots> from;
    alignas(64) std::array<std::array<uint8_t, 8>, slots> level;
};

[[nodiscard]] constexpr bool tcq_block_args_valid(TcqBlockArgs const& a) {
    return a.rate != nullptr && a.rate->tables != nullptr && a.rate->use_tcq && a.rate->plane == 0
           && a.rate->cls == TxClass::Class2d && !a.rate->use_fsc
           && a.rate->seg_eob <= tcq_block_max_coeffs
           && std::cmp_equal(a.scaled.size(), a.rate->seg_eob) && a.coeff.size() == a.scaled.size()
           && a.log_scale >= 0 && a.log_scale <= 2
           && (a.step.empty() || a.step.size() == a.scaled.size()) && a.end >= 0
           && a.end <= a.rate->seg_eob && a.dequant[0] >= 0 && a.dequant[1] >= 0 && a.rdmult >= 0
           && a.rdmult < (int64_t{1} << 32);
}

// The two kernels. `tcq_block_search` calls them in turn: the candidates of the raster
// positions below `scratch.setup.extent`, then the walk, which also needs the start costs.
// Scaled values are not negative, and a table rate is below 2^15 (rate_estimator.hpp has at
// most 15 bits a symbol).
void tcq_block_candidates(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);
void tcq_block_walk(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);

struct TcqBlockKernels {
    void (*candidates)(TcqBlockArgs const& args, TcqBlockScratch& scratch) = tcq_block_candidates;
    void (*walk)(TcqBlockArgs const& args, TcqBlockScratch& scratch) = tcq_block_walk;
};

// Searches the block. Returns the end of block of the path found (0: nothing is coded) and
// writes the path's entries below it. Allocates nothing; `scratch` is all it works in.
[[nodiscard]] int
tcq_block_search(TcqBlockArgs const& args, TcqBlockKernels const& kernels, TcqBlockScratch& scratch, TcqBlockPath const& path) NY_PRE(
    tcq_block_args_valid(args) && std::cmp_greater_equal(path.level.size(), args.end)
    && std::cmp_greater_equal(path.state.size(), args.end)
);

namespace avx2 {
void tcq_block_candidates(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);
void tcq_block_walk(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);
} // namespace avx2

namespace avx512 {
void tcq_block_candidates(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);
void tcq_block_walk(TcqBlockArgs const& args, TcqBlockScratch& scratch) NY_PRE(
    tcq_block_args_valid(args)
);
} // namespace avx512

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
