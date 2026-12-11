#pragma once

#include "Codec/rd_cost.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"
#include "Globals/contracts.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantize.hpp"
#include "Quant/rounding.hpp"
#include "Quant/tcq_block_search.hpp"
#include "Quant/tcq_search.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Rate-distortion optimised quantization: choosing the levels of one transform block by
// D + lambda * R instead of rounding each coefficient on its own. Encoder-only code.
//
// Four entry points share one block description (`RdoqBlock`) and one output:
//  - `round_levels`: plain rounding with a dead zone per position (`RdoqBlock::rounding`). With
//    TCQ it rounds to the nearer point of the quantizer the decoder's state selects. It is the
//    baseline the searches never lose to, and what a fast preset (or a learned rounding model)
//    uses instead of a search.
//  - `rdoq_quantize`: the search without TCQ. Reverse scan, one survivor path, contexts exact
//    for the path's own decisions; per coefficient the rounded level, the level below, zero
//    and (by default) the level above; the end of block chosen by cost; an exact refinement of
//    the first scan positions; parity hiding handled (see `rdoq_quantize`).
//  - `tcq_quantize`: the Viterbi search over the eight TCQ states (AV2 spec 5.20.7.27
//    `Tcq_Next_State`; a state's quantizer is its bit 1, spec 7.14.4). Each state keeps the levels
//    of its own survivor path on the two anti-diagonals the luma 2D contexts read, so the rates are
//    those of the path (see `tcq_quantize`).
//  - `tcq_block_quantize`: the same search in a form made for vector code, with integer costs
//    and two candidates per state (Quant/tcq_block_search.hpp names what it approximates).
//
// Every entry point returns the levels, the end of block and the dequantised coefficients as
// the decoder reconstructs them (`dequantize_coefficient`, and for TCQ the decoder's state
// machine replayed over the returned levels), and the exact rate of the returned levels under
// the rate tables (`coeff_rate`). The searches finish by comparing, at their exact cost, their
// own result, `round_levels` and the all-zero block, and return the cheapest. So a search never
// costs more than plain rounding under the same rate model, by construction.
//
// A caller that ran `round_levels` on the block before a search passes the cost it returned to
// the search (`rounding`): the search then compares against that cost instead of rounding and
// costing the block a second time. When rounding is the cheapest of the three, the search
// returns `RdoqChoice::Rounding` with that cost and nothing else: no end of block, rate or
// distortion, and `out` unspecified. The caller has all of those from `round_levels`. A sink
// logs the levels of `out`, so it is not given with `rounding`.
//
// Cost. `rd_cost` (Codec/rd_cost.hpp) is avm-enc's RDCOST: `rate * rdmult / 512` (rounded) plus
// 128 times the distortion, with the distortion `sum(((coeff - dqcoeff) << log_scale)^2)` at the
// native bit depth (avm-enc `get_coeff_dist`). avm-enc passes its per-plane multiplier
// (`av2_compute_rdmult_for_plane`, which carries the 4^(bit depth - 8) factor); mode decision
// passes `rdoq_multiplier` of its own.
//
// Range. Coefficients are forward transform output: |coeff| < 2^(bit depth + 8). The costs are
// int64 and do not overflow for 8 and 10 bits. At 12 bits they hold for |coeff| < 2^19.
//
// Not covered: forward skip coding (`useFsc`: identity luma with `fsc_mode`, or inter), luma
// with `fsc_mode` (which the syntax codes only as forward skip) and lossless blocks; all are
// preconditions. The transform type syntax between the end of block
// and the levels is not in the rate (it depends on the end of block only through `eob == 1`
// and `eob > 3`): the caller adds it.
//
// Ideas from avm-enc (`av2_optimize_txb_new` and `parity_hide_tb` in encodetxb.c, the TCQ
// trellis in trellis_quant.c with its per-diagonal context tracking) and SVT-AV1
// (`svt_av1_optimize_b`); the structure is this codebase's own.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// The cost `round_levels` reports for levels the syntax cannot carry.
inline constexpr int64_t rdoq_no_cost = tcq_search_no_cost;

// Largest coded coefficient count of a transform block (32x32; a 64 side codes 32).
inline constexpr int rdoq_max_coeffs = 32 * 32;
// TCQ states (AV2 spec 5.20.7.27 `Tcq_Next_State`, the eight-state machine).
inline constexpr int rdoq_tcq_states = 8;

// One transform block to quantize.
struct RdoqBlock {
    // Forward transform output of the coded size (`txb_width` x `txb_height`), raster order.
    std::span<Coeff const> coeff;
    // Quantizer, `log_scale` (`tx_scale` of the transform size) and the matrices of the coded
    // size (both empty, or both set; only for 2D transforms, as the decoder applies them).
    QuantParams quant;
    BitDepth depth = BitDepth::Eight;
    // The coefficient syntax the levels will be coded with: size, `PlaneTxType`, plane,
    // neighbour contexts and flags. `coeffs` is ignored.
    CoeffBlock syntax;
    // `coeff_rate_context(tables, syntax)`.
    CoeffRateContext const* rate = nullptr;
    // avm-enc rdmult of the block's plane (see `rd_cost`).
    int64_t rdmult = 0;
    RoundingOffsets rounding;
    // The kernels of the encoder's CPU level (dequantizing, and scaling for the searches).
    KernelTable const* kernels = nullptr;
};

// O(1) preconditions of every entry point.
[[nodiscard]] constexpr bool rdoq_block_valid(RdoqBlock const& b) {
    return b.rate != nullptr && b.kernels != nullptr && coeff_rate_args_valid(b.syntax)
           && std::cmp_equal(b.coeff.size(), b.syntax.coeffs.size())
           && std::cmp_equal(b.rate->seg_eob, b.coeff.size()) && b.rate->plane == b.syntax.plane
           && b.quant.log_scale == tx_scale(b.syntax.tx_size) && !b.rate->use_fsc
           && !b.syntax.flags.lossless && (b.syntax.plane != 0 || !b.syntax.flags.fsc_mode)
           && b.rdmult >= 0 && b.rdmult < (int64_t{1} << 32)
           && b.quant.matrices.forward.size() == b.quant.matrices.inverse.size()
           && (b.quant.matrices.inverse.empty()
               || b.quant.matrices.inverse.size() == b.coeff.size())
           && (b.rounding.per_position.empty() || b.rounding.per_position.size() == b.coeff.size());
}

// Speed knobs of the searches: plain data, filled by the speed features.
// Most single-level changes `RdoqOptions::parity_candidates` may ask for.
inline constexpr int max_parity_candidates = 16;

struct RdoqOptions {
    // Levels tried per coefficient besides zero. 1: the rounded (nearest) level. 2: also the
    // level below it. 3: also the level above it. With TCQ: the nearer point of the state's
    // quantizer, both points around the coefficient, and the point below those.
    int candidates = 3;
    // Reverse scan positions searched, counted from the rounded end of block; the positions
    // after that take their rounded level (and may still end the block). 0 searches all.
    int search_positions = 0;
    // TCQ: each state's contexts come from its own survivor path (exact). When false, every
    // state uses the contexts of the best state's path, one context evaluation per position.
    bool exact_tcq_contexts = true;
    // Parity hiding: how many single-coefficient changes (the cheapest alternatives the search
    // saw) are tried against adjusting the DC level to the hidden parity.
    int parity_candidates = 4;
    // RDOQ without parity hiding: after the search, each non-zero level before the last one
    // among the first `refine_positions` scan indices is tried one step closer to zero, keeping
    // the change when the exact cost drops. A level at scan index c only changes the rates of
    // indices c down to 0, so each try re-rates those. It catches what the greedy pass cannot
    // see: a level raising the context cost of the zeros coded after it. 0 turns it off.
    int refine_positions = 16;
};

[[nodiscard]] constexpr bool rdoq_options_valid(RdoqOptions const& o) {
    return o.candidates >= 1 && o.candidates <= 3 && o.search_positions >= 0
           && o.parity_candidates >= 0 && o.parity_candidates <= max_parity_candidates
           && o.refine_positions >= 0;
}

// Which candidate a search returned.
enum class RdoqChoice : uint8_t {
    Search,
    Rounding,
    AllZero,
};

struct RdoqResult {
    // End of block of the returned levels (0: all zero).
    int eob = 0;
    // Exact rate of the returned levels under the tables (`coeff_rate`).
    CoeffRate rate;
    // sum(((coeff - dqcoeff) << log_scale)^2).
    int64_t distortion = 0;
    // rd_cost(rdmult, rate.total(), distortion).
    int64_t cost = 0;
    RdoqChoice choice = RdoqChoice::Rounding;
    // The search's own path: the rate it accumulated while searching and its exact rate under
    // `coeff_rate`. They are equal when the search's contexts were exact (a test checks it).
    // Both 0 for `round_levels` and when the search found no path.
    Rate search_estimate;
    Rate search_exact;
};

// One coefficient of a finished block, for training a rounding model: what the decision saw
// and what it chose.
struct RdoqSample {
    TxSize tx_size = TxSize::Tx4x4;
    TxType tx_type = TxType::DctDct;
    int plane = 0;
    int pos = 0; // raster position in the coded block
    int scan_idx = 0;
    // |coeff| in 1/256 of the step between reconstructions of the chosen quantizer (a level
    // step without TCQ, half a level step with TCQ).
    int64_t scaled_value = 0;
    int level = 0; // chosen level, signed
    int rounded_level = 0; // what `round_levels` gives this coefficient in isolation, signed
    int tcq_quantizer = -1; // 0 or 1 with TCQ, -1 without
    // Contexts of the chosen levels: `base_ctx_general` and the `coeff_br` context (-1 where
    // the coefficient codes none, or lies after the end of block).
    int base_ctx = -1;
    int br_ctx = -1;
    bool is_last = false;
    int eob = 0;
    int32_t step = 0; // `dequant_step` of the position
    int64_t rdmult = 0;
};

// Receives one `RdoqSample` per coefficient up to the larger of the rounded and the chosen end
// of block. Null by default; logging costs nothing then.
class RdoqSink {
  public:
    RdoqSink() = default;
    RdoqSink(RdoqSink const&) = default;
    RdoqSink(RdoqSink&&) = default;
    RdoqSink& operator=(RdoqSink const&) = default;
    RdoqSink& operator=(RdoqSink&&) = default;
    virtual void record(RdoqSample const& sample) = 0;

  protected:
    ~RdoqSink() = default;
};

// Scratch memory of the searches, one per thread (about 400 KB: allocate it once). The
// searches allocate nothing.
struct RdoqWorkspace {
    // A levels buffer in the right padded layout of txb_context.hpp.
    using Levels = std::array<uint8_t, tx_pad_2d>;

    // The TCQ search: its input per scan index, its output and the kernels' scratch.
    std::array<TcqCoefficient, rdoq_max_coeffs> tcq_coeffs;
    TcqTrellis trellis;
    TcqScratch tcq;
    TcqBlockScratch tcq_block;
    // The level buffers below, and those of `tcq`, are zero when no search runs. A workspace
    // is value-initialized (`std::make_unique<RdoqWorkspace>()`), and a search clears the
    // bytes it wrote before it returns, which costs what it wrote rather than a whole buffer
    // per block. The other arrays carry nothing from one call to the next.
    //
    // An all-zero buffer that nothing writes, the levels of the single path of
    // `rdoq_quantize`, and a scratch buffer.
    Levels zero_view;
    Levels levels;
    // Candidate solutions in raster order: the rounding baseline and a scratch one.
    std::array<Coeff, rdoq_max_coeffs> round_qcoeff;
    std::array<Coeff, rdoq_max_coeffs> round_dqcoeff;
    std::array<Coeff, rdoq_max_coeffs> alt_qcoeff;
    // Per scan index: the cheapest other level the search saw and what it would add.
    std::array<int32_t, rdoq_max_coeffs> alt_level;
    std::array<int64_t, rdoq_max_coeffs> alt_delta;
    std::array<int32_t, rdoq_max_coeffs> hr_in; // the escape predictor entering each position
    // Per scan index: the TCQ state the decoder is in before the coefficient, on the searched
    // path and on the rounding baseline.
    std::array<uint8_t, rdoq_max_coeffs> states;
    std::array<uint8_t, rdoq_max_coeffs> round_states;
    // Per raster position: the step and the value in 1/256 lattice units.
    std::array<int32_t, rdoq_max_coeffs> step;
    std::array<int64_t, rdoq_max_coeffs> scaled;
};

// Plain rounding (see `RoundingOffsets`), TCQ-aware when `block.rate->use_tcq`. With parity
// hiding the DC level moves to the nearer level of the hidden parity. A result the syntax
// cannot carry (an intra luma block whose only level is the DC with a transform type other
// than DCT_DCT) is returned as it is, with the cost `rdoq_no_cost`.
RdoqResult round_levels(RdoqBlock const& block, QuantOutput const& out) NY_PRE(
    rdoq_block_valid(block)
) NY_PRE(out.qcoeff.size() == block.coeff.size()) NY_PRE(out.dqcoeff.size() == block.coeff.size());

// The same, and the step and scaled value of every coefficient are left in `work` for a search
// of the block that follows (`RdoqFacts::InWorkspace`).
RdoqResult
round_levels(RdoqBlock const& block, RdoqWorkspace& work, QuantOutput const& out) NY_PRE(
    rdoq_block_valid(block)
) NY_PRE(out.qcoeff.size() == block.coeff.size()) NY_PRE(out.dqcoeff.size() == block.coeff.size());

// Where a search finds the step and scaled value of every coefficient of its block.
enum class RdoqFacts : uint8_t {
    // It computes them.
    Compute,
    // They are in the workspace: the call before on it was `round_levels` with the workspace
    // for this block (the same coefficients, quantizer and rate context). A checked build
    // computes them again and compares.
    InWorkspace,
};

// What the caller of a search has from a `round_levels` of the same block.
struct RdoqKnown {
    // The cost it returned: the search then compares rounding at that cost and does not
    // evaluate it again.
    std::optional<int64_t> rounding;
    RdoqFacts facts = RdoqFacts::Compute;
};

// The search without TCQ (`!block.rate->use_tcq`).
//
// In reverse scan order each coefficient chooses among the rounded level (nearest), the level
// below, zero and the level above (`RdoqOptions::candidates`), by D + lambda * R with the
// contexts of the levels already chosen (later in scan order): those are exact for the path.
// Its effect on the contexts of the coefficients still to come is not counted there. Two paths
// are kept: "nothing coded yet" and the best path with an end of block; at each coefficient,
// ending the block there (the coefficients after it zero) replaces the second when cheaper. So
// the end of block is chosen by cost. Then, without parity hiding, `refine_positions` re-tries
// each early level one step closer to zero with the exact rates of everything it affects.
//
// Parity hiding (spec `isHidden`) is handled: when the path's other levels hide the DC parity,
// the DC chooses among the levels of that parity with the hidden rate (`coeff_base_ph`). The
// `parity_candidates` cheapest single changes of another level (which flip the parity or the
// hiding itself) are tried against it, each with the DC chosen again, and the cheapest kept.
RdoqResult rdoq_quantize(
    RdoqBlock const& block,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* sink = nullptr,
    RdoqKnown const& known = {}
) NY_PRE(rdoq_block_valid(block) && !block.rate->use_tcq) NY_PRE(rdoq_options_valid(options))
    NY_PRE(out.qcoeff.size() == block.coeff.size() && out.dqcoeff.size() == block.coeff.size())
    NY_PRE(sink == nullptr || !known.rounding);

// The TCQ search (`block.rate->use_tcq`: luma, 2D transform class, no parity hiding).
//
// A Viterbi search in reverse scan order over the eight states. In each state, the candidates
// are zero and the points of the state's quantizer around the coefficient (Q0 reconstructs
// level L at L steps, Q1 at L - 1/2 steps); a level moves the path to
// `next_tcq_state(state, level)`. The path cost is D + lambda * R; one survivor per state.
// The end of block is a ninth, "nothing coded yet" path that can start a path in state 0 at
// any coefficient. The trace back from the cheapest end state gives the levels.
//
// Contexts. The luma 2D `coeff_base` and `coeff_br` contexts of a coefficient on anti-diagonal
// d read only levels on d + 1 and d + 2, and the 2D scan visits the anti-diagonals one after
// the other. So at the start of each anti-diagonal, each state's survivor path is traced back
// through the anti-diagonal just finished and its levels on the two that matter are written to
// a buffer of its own; within the anti-diagonal a state uses the buffer of the state its path
// had at the anti-diagonal's start (or an all-zero one when the path started inside it). The
// rates are then exactly those of each path: the only approximation is Viterbi's, that a
// survivor is chosen before the rates of the coefficients still to come are known (the
// contexts they will have depend on the path). The escape predictor (`hr_level_avg`) is kept
// per path too. `exact_tcq_contexts = false` gives every state the best state's buffer.
//
// The levels returned are dequantised by replaying the decoder's state machine over them; the
// replay checks (`NY_ASSERT`) that it visits the states the trellis chose.
RdoqResult tcq_quantize(
    RdoqBlock const& block,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* sink = nullptr,
    RdoqKnown const& known = {}
) NY_PRE(rdoq_block_valid(block) && block.rate->use_tcq) NY_PRE(rdoq_options_valid(options))
    NY_PRE(out.qcoeff.size() == block.coeff.size() && out.dqcoeff.size() == block.coeff.size())
    NY_PRE(sink == nullptr || !known.rounding);

// The whole-block search with TCQ (Quant/tcq_block_search.hpp): `tcq_quantize`'s search of
// every position with two candidates per quantizer and each path's own contexts, on integer
// costs of 16 bits per candidate. It has no options: `RdoqOptions` narrows a search by
// position or by candidate, and this one pays for neither. On `rdoq_test`'s sweep its levels
// cost 0.14% more than those of `tcq_quantize` with its full options. An encode at preset 8
// with it takes 0.69 of the cycles for 0.2% BD-rate (ticket 90).
//
// Like the other searches it returns the cheapest of its own result, `round_levels` and the
// all-zero block at their exact cost, and the replay checks the states it visits. Its scratch
// is `RdoqWorkspace::tcq_block`, `alt_level` and `states`; it allocates nothing.
RdoqResult
tcq_block_quantize(RdoqBlock const& block, RdoqWorkspace& work, QuantOutput const& out, RdoqSink* sink = nullptr, RdoqKnown const& known = {}) NY_PRE(
    rdoq_block_valid(block) && block.rate->use_tcq
) NY_PRE(out.qcoeff.size() == block.coeff.size() && out.dqcoeff.size() == block.coeff.size()) NY_PRE(sink == nullptr || !known.rounding);

// The decoder's reconstruction of `levels` (raster, coded size) for `block`: spec 7.14.4, with
// the TCQ state machine when `block.rate->use_tcq`. Returns the end of block.
int rdoq_dequantize(RdoqBlock const& block, std::span<Coeff const> levels, std::span<Coeff> dqcoeff) NY_PRE(
    rdoq_block_valid(block)
) NY_PRE(levels.size() == block.coeff.size()) NY_PRE(dqcoeff.size() == block.coeff.size());

// True when the coefficient syntax can carry `levels` for `block` (`is_codable`).
[[nodiscard]] bool rdoq_codable(RdoqBlock const& block, std::span<Coeff const> levels);

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
