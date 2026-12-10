#pragma once

#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// The Viterbi search of the TCQ trellis quantizer (`tcq_quantize` in Codec/rdoq.hpp) over one
// transform block, as a kernel: the per-coefficient facts come in precomputed
// (`TcqCoefficient`), the survivors' choices go out (`TcqTrellis`). Codec/rdoq.cpp fills the
// input, runs the kernel through the table and traces the result back.
//
// The search, in reverse scan order over the eight TCQ states (AV2 spec 5.20.7.27
// `Tcq_Next_State`; a state's quantizer is its bit 1): each live state is extended by every
// candidate level of its quantizer, at cost D + lambda * R, and each next state keeps the
// cheapest candidate. A tie keeps the first, in order of the source state and then of the
// candidate. Then the paths that start at the coefficient (its candidates as the last
// coefficient, from state 0) are tried in their order. The rate of a level comes from the
// contexts of its state's own path: each state keeps the levels of its path on the two
// anti-diagonals after the current one, rebuilt from the trellis at each new anti-diagonal
// (`exact_contexts`), or every state takes the best state's (a path that starts inside the
// anti-diagonal reads zeros until the next one). The escape predictor (`hr_level_avg`) is kept
// per path. See `tcq_quantize` for why this is exact for each path.
//
// The scalar kernel is the specification; `avx2::tcq_search` runs the eight states in vector
// lanes with the same comparisons in the same order, and gives the same trellis.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

struct CoeffRateContext;

inline constexpr int tcq_search_states = 8;
// Candidate levels per coefficient and quantizer.
inline constexpr int tcq_search_candidates = 4;
// Largest coded coefficient count of a transform block (32x32).
inline constexpr int tcq_search_max_coeffs = 32 * 32;
// `TcqTrellis::from` of a path's last coefficient in scan order.
inline constexpr uint8_t tcq_path_start = 0xFF;
// The cost of a state that has no survivor (Codec/rdoq.hpp `rdoq_no_cost`).
inline constexpr int64_t tcq_search_no_cost = int64_t{1} << 61;

// One coefficient of the search, by scan index.
struct TcqCoefficient {
    // Per candidate and quantizer (`[i][q]`): the level (zero first where zero is tried, no
    // level twice), its distortion term relative to level 0 in `rd_cost` units, the escape
    // `split_level` gives it (-1 for none, and for level 0) and its coded part. Candidates
    // `count[q]` and up are unused.
    std::array<std::array<int64_t, 2>, tcq_search_candidates> delta;
    std::array<std::array<int32_t, 2>, tcq_search_candidates> level;
    std::array<std::array<int32_t, 2>, tcq_search_candidates> escape;
    std::array<std::array<uint8_t, 2>, tcq_search_candidates> coded;
    std::array<uint8_t, 2> count;
    int16_t pos; // raster position in the coded block
    int32_t sign; // rate of the sign of a non-zero level
    // The paths that start here, in the order they are tried (none: `start_count` 0): last
    // level, cost and rate (the end of block included), escape predictor after it, coded part.
    // Above scan index 1 they are tried only when `start_bound` is below the costliest next
    // state; a lower bound, so the skip changes nothing.
    uint8_t start_count;
    std::array<uint8_t, tcq_search_candidates> start_coded;
    std::array<int32_t, tcq_search_candidates> start_level;
    std::array<int32_t, tcq_search_candidates> start_rate;
    std::array<int32_t, tcq_search_candidates> start_hr;
    std::array<int64_t, tcq_search_candidates> start_cost;
    int64_t start_bound;
};

// What the search chose, per scan index and state: the level of the survivor in that state
// and the state it came from (`tcq_path_start` where its path starts). Rows of states that
// had no survivor hold anything.
struct TcqTrellis {
    std::array<std::array<int32_t, tcq_search_states>, tcq_search_max_coeffs> level;
    std::array<std::array<uint8_t, tcq_search_states>, tcq_search_max_coeffs> from;
};

// Scratch of the search kernels (one per thread, in `RdoqWorkspace`). Nothing in it carries
// from one search to the next, except that the scalar kernel's level buffers are zero between
// searches (a value-initialized scratch starts so, and the kernel clears what it wrote).
struct TcqScratch {
    // Scalar: two generations of one right padded levels buffer per state, and the all-zero
    // one (txb_context.hpp, `tx_pad_2d` bytes).
    static constexpr size_t padded_bytes = ((32 + 4) * (32 + 8)) + 16;
    std::array<std::array<std::array<uint8_t, padded_bytes>, tcq_search_states>, 2> views;
    std::array<uint8_t, padded_bytes> zero_view;
    // Vector kernels: the coded level of each survivor per scan index and state, and per
    // view the levels of its path on the next two anti-diagonals by column (two generations).
    static constexpr size_t columns = 32 + 4;
    std::array<std::array<uint8_t, tcq_search_states>, tcq_search_max_coeffs> coded;
    std::array<std::array<std::array<std::array<uint8_t, tcq_search_states>, columns>, 2>, 2>
        diagonals;
};

struct TcqSearchArgs {
    // The block's rate context: luma, 2D class, TCQ (`CoeffRateContext::use_tcq`).
    CoeffRateContext const* rate = nullptr;
    // Scan indices 0 to the end of the search.
    std::span<TcqCoefficient const> coeffs;
    int64_t rdmult = 0;
    bool exact_contexts = true;
};

struct TcqSearchResult {
    int best_state = -1; // -1: no path codes anything, else the first of the cheapest
    int32_t rate = 0; // the rate the best path accumulated
    // The cost of each state's survivor after scan index 0 (`tcq_search_no_cost`: none).
    std::array<int64_t, tcq_search_states> cost{};
};

[[nodiscard]] constexpr bool tcq_search_args_valid(TcqSearchArgs const& a) {
    return a.rate != nullptr && a.coeffs.size() <= tcq_search_max_coeffs && a.rdmult >= 0
           && a.rdmult < (int64_t{1} << 32);
}

// The search of `args`; writes the rows of scan indices below `args.coeffs.size()`.
TcqSearchResult tcq_search(
    TcqSearchArgs const& args,
    TcqTrellis& trellis,
    TcqScratch& scratch
) NY_PRE(tcq_search_args_valid(args));

namespace avx2 {
TcqSearchResult tcq_search(
    TcqSearchArgs const& args,
    TcqTrellis& trellis,
    TcqScratch& scratch
) NY_PRE(tcq_search_args_valid(args));
} // namespace avx2

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
