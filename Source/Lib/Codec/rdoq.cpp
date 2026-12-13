#include "Codec/rdoq.hpp"

#include "Common/syntax_limits.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>

// Shifts and masks below work on non-negative values: positions, levels, rates and bit counts.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

constexpr int64_t no_cost = rdoq_no_cost;
// Largest TCQ index the decoder accepts (it rejects `qIdx >> 20 != 0`).
constexpr int32_t max_tcq_index = (1 << 20) - 1;

[[nodiscard]] size_t as_index(int const i) {
    return static_cast<size_t>(i);
}

[[nodiscard]] size_t padded(int const pos, int const bwl) {
    return static_cast<size_t>(padded_idx(pos, bwl));
}

// `next_tcq_state` by arithmetic: the next state of an even level, with bit 2 flipped for an
// odd one. A chain of states through a block is serial, and a table load per step would be
// its longest link.
[[nodiscard]] constexpr int tcq_next_state(int const state, int32_t const level) {
    return ((0x37265140 >> (4 * state)) & 7) ^ ((level & 1) << 2);
}

static_assert([] {
    for (int state = 0; state < rdoq_tcq_states; ++state) {
        for (int level = 0; level < 2; ++level) {
            if (tcq_next_state(state, level) != next_tcq_state(state, level)) {
                return false;
            }
        }
    }
    return true;
}());

// The next states out of every state of a position, as nibbles (`(t >> 4 * state) & 7`), when
// its level is `l0` in quantizer 0 (states 0, 1, 4 and 5) and `l1` in quantizer 1. A chain of
// states then takes three operations a step, and what a state picks stays off the chain.
[[nodiscard]] constexpr uint32_t tcq_transitions(int32_t const l0, int32_t const l1) {
    return 0x37265140U ^ ((l0 & 1) != 0 ? 0x00440044U : 0U) ^ ((l1 & 1) != 0 ? 0x44004400U : 0U);
}

[[nodiscard]] constexpr int tcq_step(uint32_t const transitions, int const state) {
    return static_cast<int>((transitions >> (4 * state)) & 7U);
}

static_assert([] {
    for (int state = 0; state < rdoq_tcq_states; ++state) {
        for (int32_t l0 = 0; l0 < 2; ++l0) {
            for (int32_t l1 = 0; l1 < 2; ++l1) {
                int32_t const level = ((state >> 1) & 1) != 0 ? l1 : l0;
                if (tcq_step(tcq_transitions(l0, l1), state) != next_tcq_state(state, level)) {
                    return false;
                }
            }
        }
    }
    return true;
}());

// Spec `parityHiding` without the count of non-zero levels.
[[nodiscard]] bool parity_hiding_on(CoeffBlock const& syntax) {
    return syntax.flags.allow_parity_hiding && !syntax.flags.lossless && syntax.plane == 0
           && syntax.tx_type != TxType::Idtx;
}

// Spec 5.20.8.2 infers DCT_DCT for an intra luma block whose only coefficient is the first, so
// such a block can end there only when it is DCT_DCT.
[[nodiscard]] bool dc_only_allowed(CoeffBlock const& syntax) {
    return syntax.plane != 0 || syntax.flags.is_inter || syntax.tx_type == TxType::DctDct;
}

[[nodiscard]] int parity_term(int const level) {
    return std::min(level, max_base_br_range) & 1;
}

// |coeff| in 1/256 of a lattice unit: a level step, or half of one with TCQ.
[[nodiscard]] int64_t scaled_value(int32_t const coeff, int32_t const step, int const dq_shift) {
    int64_t const magnitude = coeff < 0 ? -int64_t{coeff} : int64_t{coeff};
    return (magnitude << (quant_table_bits + dq_shift + rounding_bits)) / std::max(step, 1);
}

// The step and scaled value of every coefficient of a block, computed once per search (raster
// order).
struct Facts {
    std::span<int32_t const> step;
    std::span<int64_t const> scaled;
};

Facts compute_facts(
    RdoqBlock const& block,
    bool const tcq,
    std::span<int32_t> const steps,
    std::span<int64_t> const scaled
) {
    auto const n = block.coeff.size();
    int const dq_shift = block.quant.log_scale + static_cast<int>(tcq);
    std::array<int32_t, 2> const& dequant = block.quant.quantizer.dequant;
    std::span<QmVal const> const inverse = block.quant.matrices.inverse;
    if (inverse.empty()) {
        // One step for the first coefficient and one for the others.
        std::ranges::fill(steps.first(n), dequant[1]);
        steps[0] = dequant[0];
    } else {
        for (size_t pos = 0; pos < n; ++pos) {
            steps[pos] = dequant_step(dequant, static_cast<int>(pos), inverse);
        }
    }
    // `scaled_value` of every coefficient.
    block.kernels->scale_coefficients(
        block.coeff,
        steps.first(n),
        quant_table_bits + dq_shift + rounding_bits,
        scaled.first(n)
    );
    return {.step = steps.first(n), .scaled = scaled.first(n)};
}

// Whether `work` holds the facts of `block`: read by the contract check alone.
[[maybe_unused]] bool holds_facts(
    RdoqBlock const& block,
    bool const tcq,
    RdoqWorkspace const& work
) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<int32_t, rdoq_max_coeffs> steps;
    [[gnu::uninitialized]] std::array<int64_t, rdoq_max_coeffs> scaled;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)
    Facts const facts = compute_facts(block, tcq, steps, scaled);
    auto const n = block.coeff.size();
    return std::ranges::equal(facts.step, std::span{work.step}.first(n))
           && std::ranges::equal(facts.scaled, std::span{work.scaled}.first(n));
}

// The facts of `block` in `work`: computed there, or what the call before left (`known`).
Facts workspace_facts(
    RdoqBlock const& block,
    bool const tcq,
    RdoqWorkspace& work,
    RdoqFacts const known
) {
    if (known == RdoqFacts::Compute) {
        return compute_facts(block, tcq, work.step, work.scaled);
    }
    NY_ASSERT(holds_facts(block, tcq, work));
    auto const n = block.coeff.size();
    return {.step = std::span{work.step}.first(n), .scaled = std::span{work.scaled}.first(n)};
}

// What one coefficient position needs: its value, its step and the distortion of each
// reconstruction.
class ScanCoeff {
  public:
    ScanCoeff(RdoqBlock const& block, int const pos, bool const tcq)
        : ScanCoeff(
              block,
              pos,
              tcq,
              dequant_step(block.quant.quantizer.dequant, pos, block.quant.matrices.inverse),
              -1
          ) {}

    // Empty facts: computed here.
    ScanCoeff(RdoqBlock const& block, int const pos, bool const tcq, Facts const& facts)
        : ScanCoeff(
              block,
              pos,
              tcq,
              facts.step.empty()
                  ? dequant_step(block.quant.quantizer.dequant, pos, block.quant.matrices.inverse)
                  : facts.step[as_index(pos)],
              facts.step.empty() ? -1 : facts.scaled[as_index(pos)]
          ) {}

    [[nodiscard]] int pos() const {
        return pos_;
    }

    [[nodiscard]] bool negative() const {
        return coeff_ < 0;
    }

    [[nodiscard]] int32_t step() const {
        return step_;
    }

    // |coeff| in 1/256 of a lattice unit: a level step, or half of one with TCQ.
    [[nodiscard]] int64_t scaled() const {
        return scaled_;
    }

    // The decoder's reconstruction of `index` (a level, or a TCQ index), signed as the input.
    [[nodiscard]] int32_t reconstruct(int32_t const index) const {
        if (index == 0) {
            return 0;
        }
        return dequantize_coefficient(coeff_ < 0 ? -index : index, step_, dq_shift_, depth_);
    }

    [[nodiscard]] int64_t distortion_of(int32_t const index) const {
        int64_t const error = (int64_t{coeff_} - reconstruct(index)) * (int64_t{1} << log_scale_);
        return error * error;
    }

    // The distortion part of `rd_cost` relative to the zero level, so that "nothing coded"
    // costs 0.
    [[nodiscard]] int64_t delta_of(int32_t const index) const {
        return (distortion_of(index) - d0_) << rd_dist_shift;
    }

    [[nodiscard]] int64_t d0() const {
        return d0_;
    }

  private:
    ScanCoeff(
        RdoqBlock const& block,
        int const pos,
        bool const tcq,
        int32_t const step,
        int64_t const scaled
    )
        : pos_(pos)
        , coeff_(block.coeff[as_index(pos)])
        , step_(step)
        , log_scale_(block.quant.log_scale)
        , dq_shift_(block.quant.log_scale + static_cast<int>(tcq))
        , depth_(block.depth)
        , scaled_(scaled >= 0 ? scaled : scaled_value(coeff_, step, dq_shift_))
        , d0_((int64_t{coeff_} * (int64_t{1} << log_scale_))
              * (int64_t{coeff_} * (int64_t{1} << log_scale_))) {}

    int pos_;
    int32_t coeff_;
    int32_t step_;
    int log_scale_;
    int dq_shift_;
    BitDepth depth_;
    int64_t scaled_;
    int64_t d0_;
};

// The two lattice points around a scaled value and where between them it lies. Points are in
// lattice units (levels without TCQ, half steps with TCQ).
struct Bracket {
    int64_t low;
    int64_t high;
    int64_t offset; // scaled value - low * 256
};

[[nodiscard]] bool takes_high(Bracket const& b, int const rounding) {
    return b.offset >= (int64_t{(1 << rounding_bits) - rounding} * (b.high - b.low));
}

constexpr int64_t lattice_unit = int64_t{1} << rounding_bits;

[[nodiscard]] Bracket plain_bracket(int64_t const scaled) {
    int64_t const low = scaled >> rounding_bits;
    return {.low = low, .high = low + 1, .offset = scaled - (low << rounding_bits)};
}

// TCQ: quantizer 0 has the even half steps, quantizer 1 zero and the odd ones.
[[nodiscard]] Bracket tcq_bracket(int64_t const scaled, int const q) {
    if (q == 0) {
        int64_t const low = (scaled >> (rounding_bits + 1)) << 1;
        return {.low = low, .high = low + 2, .offset = scaled - (low << rounding_bits)};
    }
    if (scaled < lattice_unit) {
        return {.low = 0, .high = 1, .offset = scaled};
    }
    int64_t const low = (((scaled - lattice_unit) >> (rounding_bits + 1)) << 1) + 1;
    return {.low = low, .high = low + 2, .offset = scaled - (low << rounding_bits)};
}

// TCQ index of a level in quantizer `q`, and back.
[[nodiscard]] int32_t tcq_index(int32_t const level, int const q) {
    return level == 0 ? 0 : (2 * level) - q;
}

[[nodiscard]] int32_t tcq_level(int64_t const point, int const q) {
    return static_cast<int32_t>(q == 0 ? point >> 1 : (point + 1) >> 1);
}

[[nodiscard]] int32_t clamp_plain_level(int64_t const level) {
    return static_cast<int32_t>(std::min<int64_t>(level, max_coeff_level));
}

[[nodiscard]] int64_t clamp_tcq_point(int64_t const point, int const q) {
    // The largest index of the quantizer's parity that the decoder accepts.
    int64_t const top = q == 0 ? max_tcq_index - 1 : max_tcq_index;
    return std::min(point, top);
}

// Plain rounding of one coefficient.
[[nodiscard]] int32_t round_plain(int64_t const scaled, int const rounding) {
    Bracket const b = plain_bracket(scaled);
    return clamp_plain_level(takes_high(b, rounding) ? b.high : b.low);
}

[[nodiscard]] int32_t round_tcq(int64_t const scaled, int const q, int const rounding) {
    Bracket const b = tcq_bracket(scaled, q);
    return tcq_level(clamp_tcq_point(takes_high(b, rounding) ? b.high : b.low, q), q);
}

// Up to four candidate levels of one coefficient, zero first.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct Candidates {
    // Entries from `count` up are never read: not zeroed, a candidate list is built per
    // coefficient and quantizer in the trellis input's hot loop.
    std::array<int32_t, 4> level;
    std::array<int64_t, 4> delta; // distortion part of the cost relative to level 0
    int count = 0;

    void add(int32_t const level_value, int64_t const delta_value) {
        for (int i = 0; i < count; ++i) {
            if (level[as_index(i)] == level_value) {
                return;
            }
        }
        level[as_index(count)] = level_value;
        delta[as_index(count)] = delta_value;
        ++count;
    }
};

// Without TCQ: zero and the nearest level; with two candidates also the level below it, with
// three also the level above. Below the search window only the nearest.
[[nodiscard]] Candidates plain_candidates(
    ScanCoeff const& p,
    int const count,
    bool const searched
) {
    Candidates c;
    int32_t const nearest = round_plain(p.scaled(), round_to_nearest);
    auto const add_level = [&](int32_t const level) {
        if (level >= 0 && level <= max_coeff_level) {
            c.add(level, p.delta_of(level));
        }
    };
    if (!searched) {
        add_level(nearest);
        return c;
    }
    add_level(0);
    add_level(nearest);
    if (count > 1) {
        add_level(nearest - 1);
    }
    // Rounding a coefficient of exactly zero up never pays by itself.
    if (count > 2 && p.scaled() > 0) {
        add_level(nearest + 1);
    }
    return c;
}

// The distortion terms of one coefficient (`ScanCoeff::delta_of`) from plain values, which
// stay in registers where the trellis input is built.
struct TcqDistortion {
    int32_t coeff;
    int32_t step;
    int dq_shift;
    int log_scale;
    BitDepth depth;
    int64_t d0;

    [[nodiscard]] int64_t delta(int32_t const index) const {
        int32_t const recon =
            index == 0 ? 0
                       : dequantize_coefficient(coeff < 0 ? -index : index, step, dq_shift, depth);
        int64_t const error = (int64_t{coeff} - recon) * (int64_t{1} << log_scale);
        return ((error * error) - d0) << rd_dist_shift;
    }
};

// With TCQ, for quantizer `q`: zero and the points around the coefficient (the nearer one
// with one candidate, both with two, and the next lower point too with three). Below the
// search window only the nearer point.
[[nodiscard, gnu::always_inline]] inline Candidates tcq_candidates(
    TcqDistortion const& d,
    int64_t const scaled,
    int const q,
    int const count,
    bool const searched
) {
    Candidates c;
    Bracket const b = tcq_bracket(scaled, q);
    auto const add_point = [&](int64_t const point) {
        if (point < 0) {
            return;
        }
        int32_t const level = tcq_level(clamp_tcq_point(point, q), q);
        c.add(level, d.delta(tcq_index(level, q)));
    };
    int64_t const nearer = takes_high(b, round_to_nearest) ? b.high : b.low;
    if (!searched) {
        add_point(nearer);
        return c;
    }
    c.add(0, 0);
    if (count == 1) {
        add_point(nearer);
        return c;
    }
    add_point(b.low);
    add_point(b.high);
    if (count > 2) {
        add_point(b.low - 2);
    }
    return c;
}

// The rate of a level at a non-last position (`coeff_base`, `coeff_br`, sign, escape) given
// the escape predictor, and the predictor after it.
struct LevelCost {
    int32_t rate;
    int hr_level_avg;
};

[[nodiscard]] LevelCost level_cost(
    LevelRates const& lr,
    int32_t const level,
    int const q,
    int32_t const sign_rate,
    int const hr_level_avg,
    bool const tcq
) {
    SplitLevel const split = split_level(level, lr.max_level, tcq);
    int32_t rate = lr.coded_rate(split.coded, q).value;
    int hr = hr_level_avg;
    if (level != 0) {
        rate += sign_rate;
        if (split.escape >= 0) {
            rate += escape_rate(split.escape, hr).value;
            hr = (split.escape + hr) >> 1;
        }
    }
    return {.rate = rate, .hr_level_avg = hr};
}

[[nodiscard]] std::array<int32_t, 2> sign_rates(
    CoeffRateContext const& ctx,
    int const pos,
    bool const hidden
) {
    return {
        sign_rate(ctx, pos, false, hidden).value,
        sign_rate(ctx, pos, true, hidden).value,
    };
}

[[nodiscard]] CoeffBlock with_levels(RdoqBlock const& block, std::span<Coeff const> levels) {
    CoeffBlock b = block.syntax;
    b.coeffs = levels;
    return b;
}

[[nodiscard]] int end_of_block(std::span<Coeff const> levels, std::span<int16_t const> scan) {
    for (int c = static_cast<int>(levels.size()) - 1; c >= 0; --c) {
        if (levels[as_index(scan[as_index(c)])] != 0) {
            return c + 1;
        }
    }
    return 0;
}

// The part of `is_codable` a quantizer can get wrong: the DC-only rule and the hidden parity.
[[nodiscard]] bool codable_levels(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    int const eob
) {
    std::span<int16_t const> const scan = block.rate->scan.scan;
    if (eob == 1 && !dc_only_allowed(block.syntax)) {
        return false;
    }
    if (!parity_hiding_on(block.syntax)) {
        return true;
    }
    int num_nz = 0;
    int parity = 0;
    for (int c = eob - 1; c > 0; --c) {
        int const level = std::abs(levels[as_index(scan[as_index(c)])]);
        num_nz += static_cast<int>(level != 0);
        parity ^= parity_term(level);
    }
    return num_nz < ph_thresh || (std::abs(levels[as_index(scan[0])]) & 1) == parity;
}

// The level map pass of `coeff_rate` pays from about this many coded coefficients up with the
// vector kernels; a shorter block keeps the walk along the scan.
constexpr int level_map_min_eob = 6;

// A finished candidate: its exact rate and distortion.
struct Evaluated {
    int eob = 0;
    CoeffRate rate;
    int64_t distortion = 0;
    int64_t cost = no_cost;
    int64_t zero_distortion = 0; // the distortion of all-zero levels
};

// Bit 1 of the TCQ state at each raster position below the end of block.
using Quantizers = std::array<uint8_t, rdoq_max_coeffs>;

// A 2D scan visits the anti-diagonals in order. All non-zero positions are
// in the rows through the last diagonal, including a partially coded one.
[[nodiscard]] size_t active_prefix(CoeffRateContext const& ctx, int eob) {
    if (eob == 0) {
        return 0;
    }
    if (ctx.cls != TxClass::Class2d) {
        return as_index(ctx.seg_eob);
    }
    int const last = ctx.scan.scan[as_index(eob - 1)];
    int const row = last >> ctx.bwl;
    int const rows = row + (last - (row << ctx.bwl)) + 1;
    return as_index(std::min(rows, ctx.height) << ctx.bwl);
}

// Returns the extent of the reconstruction before the zero-filled tail.
size_t dequantize_levels(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    std::span<Coeff> dqcoeff,
    std::span<uint8_t const> quantizer,
    int eob
) {
    size_t const n = active_prefix(*block.rate, eob);
    std::ranges::fill(dqcoeff.subspan(n), 0);
    if (n == 0) {
        return 0;
    }
    std::span<Coeff const> indices = levels.first(n);
    // Filled below for the block's positions.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<Coeff, rdoq_max_coeffs> tcq_indices;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)
    if (block.rate->use_tcq) {
        std::span<Coeff> const signed_indices = std::span{tcq_indices}.first(n);
        block.kernels->tcq_indices(indices, quantizer.first(n), signed_indices);
        indices = signed_indices;
    }
    block.kernels->dequantize_block(
        indices,
        block.quant.quantizer.dequant,
        block.quant.matrices.inverse.empty() ? std::span<QmVal const>{}
                                             : block.quant.matrices.inverse.first(n),
        block.quant.log_scale + static_cast<int>(block.rate->use_tcq),
        block.depth,
        dqcoeff.first(n)
    );
    return n;
}

// The decoder and the rate estimator use the same quantizer at each position.
Evaluated evaluate(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    std::span<Coeff> dqcoeff,
    std::span<uint8_t const> quantizer,
    int const eob,
    std::optional<int64_t> const known_zero = std::nullopt
) {
    CoeffRateContext const& ctx = *block.rate;
    Evaluated e;
    e.eob = eob;
    NY_ASSERT(eob == end_of_block(levels, ctx.scan.scan));
    size_t const active = dequantize_levels(block, levels, dqcoeff, quantizer, eob);
    // Outside the active rows the reconstruction is zero. When another candidate
    // already measured the whole block's energy, only the active rows change it.
    size_t const count = known_zero ? active : levels.size();
    int const scale = 2 * block.quant.log_scale;
    CoeffError const sums =
        count == 0 ? CoeffError{}
                   : block.kernels->coeff_error(block.coeff.first(count), dqcoeff.first(count));
    int64_t const energy = sums.energy << scale;
    e.zero_distortion = known_zero.value_or(energy);
    if (eob == 0) {
        e.distortion = e.zero_distortion;
        e.rate.all_zero = {.value = ctx.all_zero[1]};
        e.cost = rd_cost(block.rdmult, e.rate.total(), e.distortion);
        return e;
    }
    if (!codable_levels(block, levels, e.eob)) {
        return e;
    }
    e.distortion = (sums.error << scale) + (e.zero_distortion - energy);
    e.rate = coeff_rate(
        ctx,
        with_levels(block, levels),
        {.first = 0, .end = e.eob},
        e.eob >= level_map_min_eob ? block.kernels->level_map_rate : nullptr,
        quantizer
    );
    e.cost = rd_cost(block.rdmult, e.rate.total(), e.distortion);
    return e;
}

[[nodiscard]] RdoqResult to_result(Evaluated const& e, RdoqChoice const choice) {
    return {
        .eob = e.eob,
        .rate = e.rate,
        .distortion = e.distortion,
        .zero_distortion = e.zero_distortion,
        .cost = e.cost,
        .choice = choice,
        .search_estimate = {},
        .search_exact = {},
    };
}

// Writes `levels` (plain rounding of every coefficient, TCQ-aware) and returns the end of
// block. With parity hiding the DC moves to the nearer level of the hidden parity. With TCQ,
// `quantizer` receives the quantizer of each coded position in raster order.
int plain_rounding(
    RdoqBlock const& block,
    Facts const& facts,
    std::span<Coeff> levels,
    Quantizers& quantizer
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    KernelTable const& kernels = *block.kernels;
    bool const uniform = block.rounding.per_position.empty();
    if (ctx.use_tcq) {
        std::ranges::fill(levels, 0);
        // The block ends at the last coefficient that rounds to a non-zero level in quantizer 0,
        // the quantizer of the first coded state: one whose scaled value reaches the rounding
        // threshold between its points 0 and 2 (`round_tcq`), as every larger one rounds to 2
        // or more.
        int eob = 0;
        if (uniform) {
            eob = kernels.scan_end_scaled(
                facts.scaled,
                ctx.scan.iscan,
                2 * (lattice_unit - block.rounding.uniform)
            );
        } else {
            for (int c = ctx.seg_eob - 1; c >= 0; --c) {
                int const pos = scan[as_index(c)];
                if (facts.scaled[as_index(pos)] >= 2 * (lattice_unit - block.rounding.at(pos))) {
                    eob = c + 1;
                    break;
                }
            }
        }
        if (eob == 0) {
            return 0;
        }
        // Both quantizers' levels: the state only picks one.
        // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<int32_t, rdoq_max_coeffs> level0;
        [[gnu::uninitialized]] std::array<int32_t, rdoq_max_coeffs> level1;
        // NOLINTEND(cppcoreguidelines-pro-type-member-init)
        size_t const n = active_prefix(ctx, eob);
        RoundingOffsets rounding = block.rounding;
        if (!uniform) {
            rounding.per_position = rounding.per_position.first(n);
        }
        kernels.round_tcq_levels(
            facts.scaled.first(n),
            rounding,
            std::span{level0}.first(n),
            std::span{level1}.first(n)
        );
        int state = 0;
        for (int c = eob - 1; c >= 0; --c) {
            int const pos = scan[as_index(c)];
            int32_t const l0 = level0[as_index(pos)];
            int32_t const l1 = level1[as_index(pos)];
            int32_t const level = ((state >> 1) & 1) != 0 ? l1 : l0;
            levels[as_index(pos)] = block.coeff[as_index(pos)] < 0 ? -level : level;
            quantizer[as_index(pos)] = static_cast<uint8_t>((state >> 1) & 1);
            state = tcq_step(tcq_transitions(l0, l1), state);
        }
        return eob;
    }
    kernels.round_plain_levels(block.coeff, facts.scaled, block.rounding, levels);
    // A level is non-zero where the scaled value reaches `256 - offset`.
    int const eob = uniform ? kernels.scan_end_scaled(
                                  facts.scaled,
                                  ctx.scan.iscan,
                                  lattice_unit - block.rounding.uniform
                              )
                            : end_of_block(levels, scan);
    if (eob > 1 && parity_hiding_on(block.syntax)) {
        int num_nz = 0;
        int parity = 0;
        for (int c = eob - 1; c > 0; --c) {
            int const level = std::abs(levels[as_index(scan[as_index(c)])]);
            num_nz += static_cast<int>(level != 0);
            parity ^= parity_term(level);
        }
        int const dc_pos = scan[0];
        int32_t const dc = std::abs(levels[as_index(dc_pos)]);
        if (num_nz >= ph_thresh && (dc & 1) != parity) {
            ScanCoeff const p(block, dc_pos, false, facts);
            int32_t level = dc + 1;
            if (dc > 0 && p.distortion_of(dc - 1) <= p.distortion_of(dc + 1)) {
                level = dc - 1;
            }
            levels[as_index(dc_pos)] = p.negative() ? -level : level;
        }
    }
    return eob;
}

// A search's path: its TCQ quantizers (empty without TCQ), the rate it accumulated and whether it
// codes anything.
struct SearchPath {
    std::span<uint8_t const> quantizer;
    int32_t rate = 0;
    bool found = false;
    int eob = 0;
};

// The final comparison of the searches: the search's levels (in `out`), plain rounding and the
// all-zero block, at their exact cost. Leaves the winner in `out`. `known.rounding` is the
// cost `round_levels` returned for the block when the caller has it: rounding is then compared
// by that cost and neither rounded nor costed again, and when it wins the result is that cost
// alone (see the header).
RdoqResult pick_best(
    RdoqBlock const& block,
    Facts const& facts,
    RdoqWorkspace& work,
    QuantOutput const& out,
    SearchPath const& path,
    RdoqKnown const& known
) {
    CoeffRateContext const& ctx = *block.rate;
    auto const n = static_cast<size_t>(ctx.seg_eob);
    NY_ASSERT(out.qcoeff.size() == n); // the search's `zero_distortion` covers the block
    // If the trellis reproduced the rounding, both its rate and its reconstruction
    // have already been costed. The all-zero block still competes.
    bool const have_levels = known.rounding && !known.levels.empty();
    bool const duplicate = have_levels && std::ranges::equal(known.levels, out.qcoeff);
    Evaluated const search =
        duplicate
            ? Evaluated{.rate = {}, .cost = known.rounding.value_or(no_cost), .zero_distortion = known.zero_distortion}
            : evaluate(
                  block,
                  out.qcoeff,
                  out.dqcoeff,
                  path.quantizer,
                  path.eob,
                  have_levels ? std::optional{known.zero_distortion} : std::nullopt
              );
    NY_ASSERT(search.cost != no_cost);

    Evaluated zero;
    zero.rate.all_zero = {.value = ctx.all_zero[1]};
    zero.distortion = search.zero_distortion;
    zero.zero_distortion = search.zero_distortion;
    zero.cost = rd_cost(block.rdmult, zero.rate.total(), zero.distortion);

    RdoqResult result = to_result(search, RdoqChoice::Search);
    if (known.rounding) {
        if (duplicate || *known.rounding < result.cost) {
            result = RdoqResult{};
            result.cost = *known.rounding;
            result.choice = RdoqChoice::Rounding;
        }
    } else {
        std::span<Coeff> const round_q = std::span{work.round_qcoeff}.first(n);
        std::span<Coeff> const round_dq = std::span{work.round_dqcoeff}.first(n);
        int const round_eob = plain_rounding(block, facts, round_q, work.quantizer);
        // Rounding to the search's own levels costs the same, which does not beat it.
        if (!std::ranges::equal(round_q, out.qcoeff)) {
            if (Evaluated const rounding = evaluate(
                    block,
                    round_q,
                    round_dq,
                    ctx.use_tcq ? std::span{work.quantizer}.first(n) : std::span<uint8_t>{},
                    round_eob,
                    search.zero_distortion
                );
                rounding.cost < result.cost) {
                result = to_result(rounding, RdoqChoice::Rounding);
                std::ranges::copy(round_q, out.qcoeff.begin());
                std::ranges::copy(round_dq, out.dqcoeff.begin());
            }
        }
    }
    if (zero.cost < result.cost) {
        result = to_result(zero, RdoqChoice::AllZero);
        std::ranges::fill(out.qcoeff, 0);
        std::ranges::fill(out.dqcoeff, 0);
    }
    if (path.found && search.eob > 0) {
        result.search_estimate = {.value = path.rate + ctx.all_zero[0]};
        result.search_exact = search.rate.total();
    }
    return result;
}

// `coeff_br` context of a coded coefficient, for the log (-1 where none is coded).
[[nodiscard]] int br_context(
    CoeffRateContext const& ctx,
    std::span<uint8_t const> levels,
    int const pos,
    bool const is_last
) {
    int const row = pos >> ctx.bwl;
    bool const lf = lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane);
    bool const chroma = ctx.plane > 0;
    if (chroma && lf) {
        return -1;
    }
    if (is_last) {
        return !chroma && lf ? br_ctx_lf_eob(pos, ctx.cls) : 0;
    }
    if (chroma) {
        return br_ctx_chroma(levels, pos, ctx.bwl, ctx.cls);
    }
    return lf ? br_ctx_lf(levels, pos, ctx.bwl, ctx.cls) : br_ctx(levels, pos, ctx.bwl, ctx.cls);
}

void log_samples(
    RdoqBlock const& block,
    RdoqWorkspace& work,
    std::span<Coeff const> levels,
    int const eob,
    int const searched_end,
    RdoqSink& sink
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    // Zero between searches (RdoqWorkspace); the positions written here are cleared below.
    std::span<uint8_t> const buffer = std::span{work.levels}.first(levels_extent(ctx));
    for (int c = 0; c < eob; ++c) {
        int const pos = scan[as_index(c)];
        buffer[padded(pos, ctx.bwl)] = coded_level(std::abs(levels[as_index(pos)]), pos, ctx);
    }
    int state = 0;
    std::array<int, rdoq_max_coeffs> quantizer{};
    for (int c = eob - 1; c >= 0 && ctx.use_tcq; --c) {
        quantizer[as_index(c)] = (state >> 1) & 1;
        state = next_tcq_state(state, std::abs(levels[as_index(scan[as_index(c)])]));
    }
    int const end = std::max(eob, searched_end);
    for (int c = 0; c < end; ++c) {
        int const pos = scan[as_index(c)];
        int const q = ctx.use_tcq ? quantizer[as_index(c)] : -1;
        ScanCoeff const p(block, pos, ctx.use_tcq);
        int32_t const rounded = ctx.use_tcq
                                    ? round_tcq(p.scaled(), std::max(q, 0), block.rounding.at(pos))
                                    : round_plain(p.scaled(), block.rounding.at(pos));
        RdoqSample sample{
            .tx_size = block.syntax.tx_size,
            .tx_type = block.syntax.tx_type,
            .plane = ctx.plane,
            .pos = pos,
            .scan_idx = c,
            .scaled_value = p.scaled(),
            .level = levels[as_index(pos)],
            .rounded_level = p.negative() ? -rounded : rounded,
            .tcq_quantizer = c < eob ? q : -1,
            .base_ctx = -1,
            .br_ctx = -1,
            .is_last = c == eob - 1,
            .eob = eob,
            .step = p.step(),
            .rdmult = block.rdmult,
        };
        if (c < eob) {
            sample.base_ctx = base_ctx_general(
                {.scan_idx = c, .is_last = sample.is_last},
                {.bwl = ctx.bwl, .height = ctx.height},
                buffer,
                pos,
                ctx.cls,
                ctx.plane
            );
            sample.br_ctx = br_context(ctx, buffer, pos, sample.is_last);
        }
        sink.record(sample);
    }
    for (int c = 0; c < eob; ++c) {
        buffer[padded(scan[as_index(c)], ctx.bwl)] = 0;
    }
}

// Whether level `b` changes what parity hiding sees against level `a`: the parity of
// `min(level, 6)`, or whether the level is zero.
[[nodiscard]] bool changes_hiding(int32_t const a, int32_t const b) {
    return parity_term(a) != parity_term(b) || (a == 0) != (b == 0);
}

// The choice at one position: the cheapest level, and the cheapest other level that changes
// what parity hiding sees. Small and separate from the levels tried (`Choice`), so that
// returning it copies no arrays the tries just wrote element by element.
struct Pick {
    int32_t level = 0;
    int32_t rate = 0;
    int64_t cost = no_cost;
    int hr_level_avg = 0;
    int32_t alt_level = -1;
    int64_t alt_cost = no_cost;
};

// The levels tried at one position (up to five) with their rates and costs.
struct Choice {
    std::array<int32_t, 5> levels{};
    std::array<int32_t, 5> rates{};
    std::array<int64_t, 5> costs{};
    std::array<int, 5> hrs{};
    int count = 0;

    void add(int32_t const l, int32_t const r, int64_t const c, int const hr) {
        levels[as_index(count)] = l;
        rates[as_index(count)] = r;
        costs[as_index(count)] = c;
        hrs[as_index(count)] = hr;
        ++count;
    }

    // Picks the cheapest (the first on a tie) and its alternative.
    [[nodiscard]] Pick finish() const {
        Pick pick;
        int best = -1;
        for (int i = 0; i < count; ++i) {
            if (best < 0 || costs[as_index(i)] < costs[as_index(best)]) {
                best = i;
            }
        }
        if (best < 0) {
            return pick;
        }
        pick.level = levels[as_index(best)];
        pick.rate = rates[as_index(best)];
        pick.cost = costs[as_index(best)];
        pick.hr_level_avg = hrs[as_index(best)];
        for (int i = 0; i < count; ++i) {
            if (changes_hiding(pick.level, levels[as_index(i)])
                && costs[as_index(i)] < pick.alt_cost) {
                pick.alt_level = levels[as_index(i)];
                pick.alt_cost = costs[as_index(i)];
            }
        }
        return pick;
    }
};

// The DC of a path that has other levels: under parity hiding when they hide its parity.
struct DcInput {
    std::span<uint8_t const> levels;
    int hr_level_avg = 0;
    bool hidden = false;
    int parity = 0;
};

Pick choose_dc(RdoqBlock const& block, ScanCoeff const& p, DcInput const& in, int const count) {
    CoeffRateContext const& ctx = *block.rate;
    Choice choice;
    int64_t const rdmult = block.rdmult;
    if (!in.hidden) {
        LevelRates const lr =
            level_rates(ctx, in.levels, {.scan_idx = 0, .is_last = false}, p.pos());
        std::array<int32_t, 2> const sign = sign_rates(ctx, p.pos(), false);
        Candidates const cands = plain_candidates(p, count, true);
        for (int i = 0; i < cands.count; ++i) {
            int32_t const level = cands.level[as_index(i)];
            LevelCost const lc =
                level_cost(lr, level, 0, sign[p.negative() ? 1 : 0], in.hr_level_avg, false);
            choice.add(
                level,
                lc.rate,
                cands.delta[as_index(i)] + rate_cost(rdmult, lc.rate),
                lc.hr_level_avg
            );
        }
        return choice.finish();
    }
    // AV2 spec 5.20.7.27 with `isHidden && c == 0`: `coeff_base_ph` codes min(level >> 1, 3),
    // the sign uses the hidden `dc_sign` row and the escape counts in steps of 2.
    auto const& ph_row =
        ctx.tables->base_ph[as_index(base_ctx_ph(in.levels, p.pos(), ctx.bwl, ctx.cls))];
    std::array<int32_t, 2> const sign = sign_rates(ctx, p.pos(), true);
    int32_t const nearest = round_plain(p.scaled(), round_to_nearest);
    for (int32_t level = std::max(nearest - 1, 0); level <= nearest + 1; ++level) {
        if ((level & 1) != in.parity || level > max_coeff_level) {
            continue;
        }
        int const half = level >> 1;
        int32_t rate = ph_row[as_index(std::min(half, 3))];
        if (level != 0) {
            rate += sign[p.negative() ? 1 : 0];
            if (half >= num_base_levels + 1) {
                rate += escape_rate(half - (num_base_levels + 1), in.hr_level_avg >> 1).value;
            }
        }
        choice.add(level, rate, p.delta_of(level) + rate_cost(rdmult, rate), in.hr_level_avg);
    }
    if (in.parity == 0 && nearest > 1) {
        choice.add(0, ph_row[0], rate_cost(rdmult, ph_row[0]), in.hr_level_avg);
    }
    return choice.finish();
}

// The hidden-parity status of the levels after the DC of a path ending at `eob`.
struct HidingStatus {
    int num_nz = 0;
    int parity = 0;
};

[[nodiscard]] HidingStatus hiding_status(
    std::span<Coeff const> levels,
    std::span<int16_t const> scan,
    int const eob
) {
    HidingStatus s;
    for (int c = eob - 1; c > 0; --c) {
        int const level = std::abs(levels[as_index(scan[as_index(c)])]);
        s.num_nz += static_cast<int>(level != 0);
        s.parity ^= parity_term(level);
    }
    return s;
}

// End the search at the last coefficient reaching the threshold. In TCQ, one unit
// of the scaled lattice is half a level step. A smaller start can steer later states.
// A block that cannot end at its DC alone may need a level at scan index 1.
[[nodiscard]] int search_end(RdoqBlock const& block, Facts const& facts, int64_t const threshold) {
    CoeffRateContext const& ctx = *block.rate;
    int end = block.kernels->scan_end_scaled(facts.scaled, ctx.scan.iscan, threshold);
    if (end == 1 && !dc_only_allowed(block.syntax) && ctx.seg_eob > 1) {
        end = 2;
    }
    return end;
}

// If even the first non-zero rounded level needs at least the search threshold,
// an empty scan and rounding give the same result. Preserve the search tie unless
// the caller has the rounded levels too.
[[nodiscard]] bool empty_rounding(RdoqBlock const& block, int64_t const threshold) {
    int const spacing = block.rate->use_tcq ? 2 : 1;
    return block.rounding.per_position.empty()
           && threshold <= spacing * (lattice_unit - block.rounding.uniform);
}

RdoqResult empty_search(RdoqBlock const& block, QuantOutput const& out, RdoqKnown const& known) {
    if (known.rounding && !known.levels.empty()) {
        RdoqResult result;
        result.cost = *known.rounding;
        return result;
    }
    std::ranges::fill(out.qcoeff, 0);
    return to_result(evaluate(block, out.qcoeff, out.dqcoeff, {}, 0), RdoqChoice::Search);
}

// The levels a path may end the block with at scan index `c`: the non-zero candidates, and
// level 1 at scan index 1 of a block that cannot end at its DC alone.
template<class F>
void for_each_last_level(Candidates const& cands, int const c, bool const dc_only, F&& f) {
    bool has_one = false;
    for (int i = 0; i < cands.count; ++i) {
        int32_t const level = cands.level[as_index(i)];
        if (level != 0) {
            has_one = has_one || level == 1;
            f(level, cands.delta[as_index(i)]);
        }
    }
    if (c == 1 && !dc_only && !has_one) {
        f(1, no_cost);
    }
}

// A lower bound on the cost of ending the block at scan index c > 1 (whose last-level choices
// are the non-zero candidates): the smallest distortion delta plus the end of block rate. A
// start whose bound is no cheaper than the path it competes with is skipped, which changes no
// result because the comparisons are strict.
[[nodiscard]] int64_t start_bound(
    Candidates const& cands,
    int64_t const rdmult,
    int32_t const eob_bits
) {
    int64_t delta = no_cost;
    for (int i = 0; i < cands.count; ++i) {
        if (cands.level[as_index(i)] != 0) {
            delta = std::min(delta, cands.delta[as_index(i)]);
        }
    }
    return delta == no_cost ? no_cost : delta + rate_cost(rdmult, eob_bits);
}

// The rate of scan indices c down to 0, none of them the last, entering c with the escape
// predictor hr_level_avg.
[[nodiscard]] int32_t prefix_rate(
    CoeffRateContext const& ctx,
    std::span<uint8_t const> const levels,
    std::span<Coeff const> const qcoeff,
    int const c,
    int hr_level_avg
) {
    std::span<int16_t const> const scan = ctx.scan.scan;
    int32_t rate = 0;
    for (int k = c; k >= 0; --k) {
        int const pos = scan[as_index(k)];
        Coeff const q = qcoeff[as_index(pos)];
        LevelRates const lr = level_rates(ctx, levels, {.scan_idx = k, .is_last = false}, pos);
        LevelCost const lc = level_cost(
            lr,
            std::abs(q),
            0,
            sign_rate(ctx, pos, q < 0, false).value,
            hr_level_avg,
            false
        );
        rate += lc.rate;
        hr_level_avg = lc.hr_level_avg;
    }
    return rate;
}

// The search without TCQ: one survivor path in reverse scan order, whose levels after the
// current position fix the contexts exactly. The path's cost is relative to the all-zero block,
// whose path costs 0 throughout.
class Greedy {
  public:
    Greedy(
        RdoqBlock const& block,
        Facts const& facts,
        RdoqOptions const& options,
        RdoqWorkspace& work,
        QuantOutput const& out
    )
        : block_(block)
        , facts_(facts)
        , options_(options)
        , work_(work)
        , out_(out)
        , ctx_(*block.rate)
        , scan_(ctx_.scan.scan)
        , levels_(std::span{work.levels}.first(levels_extent(ctx_)))
        , zeros_(std::span{work.zero_view}.first(levels_extent(ctx_)))
        , hiding_(parity_hiding_on(block.syntax))
        , dc_only_(dc_only_allowed(block.syntax)) {
        std::ranges::fill(out.qcoeff, 0);
    }

    Greedy(Greedy const&) = delete;
    Greedy& operator=(Greedy const&) = delete;

    // The levels buffer is zero between searches (RdoqWorkspace): every level this search
    // wrote is at a scan index below its end.
    ~Greedy() {
        for (int c = 0; c < end_; ++c) {
            levels_[padded(scan_[as_index(c)], ctx_.bwl)] = 0;
        }
    }

    // Searches scan indices below `end`, then tunes the result; false when no path codes
    // anything.
    bool run(int const end) {
        end_ = end;
        // With at most two candidates, a value below half a step offers only zero.
        // Skip those starts without moving the search window or losing the forced
        // level at index 1 of a block that cannot code DC alone.
        if (options_.candidates <= 2) {
            while (end_ > (dc_only_ ? 0 : 2)
                   && facts_.scaled[as_index(scan_[as_index(end_ - 1)])] < int{round_to_nearest}) {
                --end_;
            }
        }
        guess_hidden(end_);
        int const window_low =
            options_.search_positions > 0 ? std::max(0, end - options_.search_positions) : 0;
        for (int c = end_ - 1; c >= 0; --c) {
            step(c, c >= window_low);
        }
        if (alive_ && !hiding_ && options_.refine_positions > 0) {
            refine();
        }
        if (alive_ && hiding_ && eob_ > 1 && options_.parity_candidates > 0
            && ctx_.cls == TxClass::Class2d) {
            tune_parity();
        }
        return alive_;
    }

    [[nodiscard]] int eob() const {
        return eob_;
    }

    [[nodiscard]] int32_t rate() const {
        return path_rate_;
    }

  private:
    // The 1D classes code the sign of the first row or column with `dc_sign`, whose row depends
    // on `isHidden`; guess it from the nearest levels (the final costs are exact).
    void guess_hidden(int const end) {
        if (!hiding_ || ctx_.cls == TxClass::Class2d) {
            return;
        }
        int num_nz = 0;
        for (int c = 1; c < end; ++c) {
            num_nz += static_cast<int>(
                round_plain(facts_.scaled[as_index(scan_[as_index(c)])], round_to_nearest) != 0
            );
        }
        hidden_guess_ = num_nz >= ph_thresh;
    }

    // Continuing the path through scan index c.
    [[nodiscard]] Pick continue_at(int const c, ScanCoeff const& p, Candidates const& cands) const {
        if (!alive_) {
            return {};
        }
        if (c == 0 && hiding_) {
            HidingStatus const s = hiding_status(out_.qcoeff, scan_, eob_);
            return choose_dc(
                block_,
                p,
                {
                    .levels = levels_,
                    .hr_level_avg = hr_level_avg_,
                    .hidden = s.num_nz >= ph_thresh,
                    .parity = s.parity,
                },
                options_.candidates
            );
        }
        int32_t const sign = sign_rates(ctx_, p.pos(), hidden_guess_)[p.negative() ? 1 : 0];
        LevelRates const lr =
            level_rates(ctx_, levels_, {.scan_idx = c, .is_last = false}, p.pos());
        Choice cont;
        for (int i = 0; i < cands.count; ++i) {
            int32_t const level = cands.level[as_index(i)];
            LevelCost const lc = level_cost(lr, level, 0, sign, hr_level_avg_, false);
            cont.add(
                level,
                lc.rate,
                cands.delta[as_index(i)] + rate_cost(block_.rdmult, lc.rate),
                lc.hr_level_avg
            );
        }
        return cont.finish();
    }

    // Ending the block at scan index c: the end of block rate and the last coefficient's rows.
    // Skipped when even its lower bound loses to continuing.
    [[nodiscard]] Pick start_at(
        int const c,
        ScanCoeff const& p,
        Candidates const& cands,
        int64_t const cont_cost
    ) const {
        if (c == 0 && !dc_only_) {
            return {};
        }
        int32_t const eob_bits = eob_rate(ctx_, c + 1).value;
        if (alive_ && c > 1 && cont_cost != no_cost
            && start_bound(cands, block_.rdmult, eob_bits) >= path_cost_ + cont_cost) {
            return {};
        }
        int32_t const sign = sign_rates(ctx_, p.pos(), hidden_guess_)[p.negative() ? 1 : 0];
        // The last coefficient's contexts read nothing after it: an all-zero buffer.
        LevelRates const lr = level_rates(ctx_, zeros_, {.scan_idx = c, .is_last = true}, p.pos());
        Choice start;
        for_each_last_level(cands, c, dc_only_, [&](int32_t const level, int64_t delta) {
            if (delta == no_cost) {
                delta = p.delta_of(level);
            }
            LevelCost const lc = level_cost(lr, level, 0, sign, 0, false);
            int32_t const rate = eob_bits + lc.rate;
            start.add(level, rate, delta + rate_cost(block_.rdmult, rate), lc.hr_level_avg);
        });
        return start.finish();
    }

    void step(int const c, bool const searched) {
        int const pos = scan_[as_index(c)];
        ScanCoeff const p(block_, pos, false, facts_);
        Candidates const cands = plain_candidates(p, options_.candidates, searched);
        Pick const cont = continue_at(c, p, cands);
        Pick const start = start_at(c, p, cands, cont.cost);
        Pick const* chosen = nullptr;
        if (start.cost != no_cost && (!alive_ || start.cost < path_cost_ + cont.cost)) {
            // The new path: the coefficients after this one are zero.
            for (int k = c + 1; k < eob_; ++k) {
                int const zeroed = scan_[as_index(k)];
                out_.qcoeff[as_index(zeroed)] = 0;
                levels_[padded(zeroed, ctx_.bwl)] = 0;
            }
            alive_ = true;
            eob_ = c + 1;
            path_cost_ = start.cost;
            path_rate_ = start.rate;
            hr_level_avg_ = 0;
            chosen = &start;
        } else if (alive_) {
            path_cost_ += cont.cost;
            path_rate_ += cont.rate;
            chosen = &cont;
        } else {
            return;
        }
        work_.hr_in[as_index(c)] = hr_level_avg_;
        hr_level_avg_ = chosen->hr_level_avg;
        out_.qcoeff[as_index(pos)] = p.negative() ? -chosen->level : chosen->level;
        levels_[padded(pos, ctx_.bwl)] = coded_level(chosen->level, pos, ctx_);
        work_.alt_level[as_index(c)] = chosen->alt_level;
        work_.alt_delta[as_index(c)] =
            chosen->alt_cost == no_cost ? no_cost : chosen->alt_cost - chosen->cost;
        if (c == 0) {
            dc_cost_ = chosen->cost;
        }
    }

    // RdoqOptions::refine_positions.
    void refine() {
        int const top = std::min(options_.refine_positions, eob_ - 1);
        for (int c = 0; c < top; ++c) {
            int const pos = scan_[as_index(c)];
            Coeff const q = out_.qcoeff[as_index(pos)];
            if (q == 0) {
                continue;
            }
            ScanCoeff const p(block_, pos, false, facts_);
            int32_t const level = std::abs(q);
            int const hr = work_.hr_in[as_index(c)];
            int32_t const old_rate = prefix_rate(ctx_, levels_, out_.qcoeff, c, hr);
            out_.qcoeff[as_index(pos)] = p.negative() ? -(level - 1) : level - 1;
            levels_[padded(pos, ctx_.bwl)] = coded_level(level - 1, pos, ctx_);
            int32_t const new_rate =
                path_rate_ - old_rate + prefix_rate(ctx_, levels_, out_.qcoeff, c, hr);
            int64_t const gain = rate_cost(block_.rdmult, path_rate_)
                                 - rate_cost(block_.rdmult, new_rate) + p.delta_of(level)
                                 - p.delta_of(level - 1);
            if (gain > 0) {
                path_rate_ = new_rate;
            } else {
                out_.qcoeff[as_index(pos)] = q;
                levels_[padded(pos, ctx_.bwl)] = coded_level(level, pos, ctx_);
            }
        }
    }

    // The `parity_candidates` scan indices whose alternative level (one that changes what parity
    // hiding sees) costs least over the chosen level; returns how many.
    int cheapest_alternatives(std::array<int, max_parity_candidates>& tried) const {
        int count = 0;
        int const limit = options_.parity_candidates;
        for (int c = 1; c < eob_; ++c) {
            int32_t const alt = work_.alt_level[as_index(c)];
            if (alt < 0 || (c == eob_ - 1 && alt == 0)) {
                continue;
            }
            int64_t const delta = work_.alt_delta[as_index(c)];
            int i = std::min(count, limit);
            if (i == limit
                && (i == 0 || delta >= work_.alt_delta[as_index(tried[as_index(i - 1)])])) {
                continue;
            }
            if (i == limit) {
                --i;
            } else {
                ++count;
            }
            while (i > 0 && work_.alt_delta[as_index(tried[as_index(i - 1)])] > delta) {
                tried[as_index(i)] = tried[as_index(i - 1)];
                --i;
            }
            tried[as_index(i)] = c;
        }
        return count;
    }

    // Tries the cheapest single changes of a non-DC level against the DC adjustment the search
    // made, each with the DC chosen again; applies the best when it is cheaper by the search's
    // estimate.
    void tune_parity() {
        HidingStatus const base = hiding_status(out_.qcoeff, scan_, eob_);
        int const dc_pos = scan_[0];
        ScanCoeff const dc(block_, dc_pos, false, facts_);
        std::array<int, max_parity_candidates> tried{};
        int const tried_count = cheapest_alternatives(tried);
        int best_c = -1;
        Pick best_dc;
        int64_t best_gain = 0;
        for (int k = 0; k < tried_count; ++k) {
            int const c = tried[as_index(k)];
            int const pos = scan_[as_index(c)];
            int32_t const old_level = std::abs(out_.qcoeff[as_index(pos)]);
            int32_t const alt = work_.alt_level[as_index(c)];
            HidingStatus s = base;
            s.num_nz += static_cast<int>(alt != 0) - static_cast<int>(old_level != 0);
            s.parity ^= parity_term(alt) ^ parity_term(old_level);
            uint8_t const saved = levels_[padded(pos, ctx_.bwl)];
            levels_[padded(pos, ctx_.bwl)] = coded_level(alt, pos, ctx_);
            Pick const dc_choice = choose_dc(
                block_,
                dc,
                {
                    .levels = levels_,
                    .hr_level_avg = hr_level_avg_,
                    .hidden = s.num_nz >= ph_thresh,
                    .parity = s.parity,
                },
                options_.candidates
            );
            levels_[padded(pos, ctx_.bwl)] = saved;
            int64_t const gain = dc_cost_ - (work_.alt_delta[as_index(c)] + dc_choice.cost);
            if (gain > best_gain) {
                best_gain = gain;
                best_c = c;
                best_dc = dc_choice;
            }
        }
        if (best_c < 0) {
            return;
        }
        int const pos = scan_[as_index(best_c)];
        ScanCoeff const p(block_, pos, false, facts_);
        int32_t const alt = work_.alt_level[as_index(best_c)];
        out_.qcoeff[as_index(pos)] = p.negative() ? -alt : alt;
        levels_[padded(pos, ctx_.bwl)] = coded_level(alt, pos, ctx_);
        out_.qcoeff[as_index(dc_pos)] = dc.negative() ? -best_dc.level : best_dc.level;
        levels_[padded(dc_pos, ctx_.bwl)] = coded_level(best_dc.level, dc_pos, ctx_);
    }

    RdoqBlock const& block_;
    Facts const& facts_;
    RdoqOptions const& options_;
    RdoqWorkspace& work_;
    QuantOutput const& out_;
    CoeffRateContext const& ctx_;
    std::span<int16_t const> scan_;
    std::span<uint8_t> levels_;
    std::span<uint8_t> zeros_;
    bool hiding_;
    bool dc_only_;
    bool hidden_guess_ = false;
    int end_ = 0; // the end of the searched scan indices, for the destructor
    // The path: whether it exists, its cost, rate, escape predictor, end of block and the cost
    // of its DC choice.
    bool alive_ = false;
    int64_t path_cost_ = 0;
    int32_t path_rate_ = 0;
    int hr_level_avg_ = 0;
    int eob_ = 0;
    int64_t dc_cost_ = 0;
};

} // namespace

namespace {

// `round_levels` with the buffers `compute_facts` fills.
RdoqResult round_levels_with(
    RdoqBlock const& block,
    QuantOutput const& out,
    std::span<int32_t> const steps,
    std::span<int64_t> const scaled
) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] Quantizers quantizer;
    bool const tcq = block.rate->use_tcq;
    int const eob =
        plain_rounding(block, compute_facts(block, tcq, steps, scaled), out.qcoeff, quantizer);
    Evaluated e = evaluate(
        block,
        out.qcoeff,
        out.dqcoeff,
        tcq ? std::span{quantizer}.first(block.coeff.size()) : std::span<uint8_t>{},
        eob
    );
    if (e.cost == no_cost) {
        // Not codable (see the header): report the rate as if it were, for the caller's tally.
        e.rate =
            coeff_rate(*block.rate, with_levels(block, out.qcoeff), {.first = 0, .end = e.eob});
    }
    return to_result(e, RdoqChoice::Rounding);
}

} // namespace

RdoqResult round_levels(RdoqBlock const& block, QuantOutput const& out) {
    // Filled by `compute_facts` for the block's coefficients.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<int32_t, rdoq_max_coeffs> steps;
    [[gnu::uninitialized]] std::array<int64_t, rdoq_max_coeffs> scaled;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)
    return round_levels_with(block, out, steps, scaled);
}

RdoqResult round_levels(RdoqBlock const& block, RdoqWorkspace& work, QuantOutput const& out) {
    return round_levels_with(block, out, work.step, work.scaled);
}

int rdoq_dequantize(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    std::span<Coeff> dqcoeff
) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] Quantizers quantizer;
    auto const scan = block.rate->scan.scan;
    int const eob = end_of_block(levels, scan);
    if (block.rate->use_tcq) {
        int state = 0;
        for (int c = eob - 1; c >= 0; --c) {
            auto const pos = as_index(scan[as_index(c)]);
            quantizer[pos] = static_cast<uint8_t>((state >> 1) & 1);
            state = tcq_next_state(state, levels[pos]);
        }
    }
    dequantize_levels(block, levels, dqcoeff, std::span{quantizer}.first(levels.size()), eob);
    return eob;
}

bool rdoq_codable(RdoqBlock const& block, std::span<Coeff const> levels) {
    return is_codable(with_levels(block, levels));
}

RdoqResult rdoq_quantize(
    RdoqBlock const& block,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* const sink,
    RdoqKnown const& known
) {
    Facts const facts = workspace_facts(block, false, work, known.facts);
    int const end = search_end(block, facts, lattice_unit / 4);
    if (end == 0 && empty_rounding(block, lattice_unit / 4)) {
        return empty_search(block, out, known);
    }
    // The search clears its levels buffer when it ends, before the log reuses it.
    RdoqResult const result = [&] {
        Greedy search(block, facts, options, work, out);
        bool const found = search.run(end);
        return pick_best(
            block,
            facts,
            work,
            out,
            {.quantizer = {}, .rate = search.rate(), .found = found, .eob = search.eob()},
            known
        );
    }();
    if (sink != nullptr) {
        log_samples(block, work, out.qcoeff, result.eob, end, *sink);
    }
    return result;
}

// The TCQ search (Quant/tcq_search.hpp).

namespace {

// The input of the search for the scan indices of `out`: each coefficient's candidates per
// quantizer, and the paths that start at it. `zeros` is an all-zero levels buffer.
void fill_tcq_coefficients(
    RdoqBlock const& block,
    Facts const& facts,
    RdoqOptions const& options,
    std::span<uint8_t const> const zeros,
    std::span<TcqCoefficient> const out
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    int const end = static_cast<int>(out.size());
    int const window_low =
        options.search_positions > 0 ? std::max(0, end - options.search_positions) : 0;
    bool const dc_only = dc_only_allowed(block.syntax);
    int const log_scale = block.quant.log_scale;
    int32_t eob_bits = 0;
    int eob_run_end = 0; // `eob_bits` is the rate of every end of block up to here
    for (int c = 0; c < end; ++c) {
        int const pos = scan[as_index(c)];
        int32_t const coeff = block.coeff[as_index(pos)];
        int64_t const scaled = facts.scaled[as_index(pos)];
        int64_t const magnitude = int64_t{coeff} * (int64_t{1} << log_scale);
        TcqDistortion const d{
            .coeff = coeff,
            .step = facts.step[as_index(pos)],
            .dq_shift = log_scale + 1,
            .log_scale = log_scale,
            .depth = block.depth,
            .d0 = magnitude * magnitude,
        };
        bool const searched = c >= window_low;
        std::array<Candidates, 2> const cands{
            tcq_candidates(d, scaled, 0, options.candidates, searched),
            tcq_candidates(d, scaled, 1, options.candidates, searched),
        };
        int const row = pos >> ctx.bwl;
        int const max_level =
            coeff_max_level(lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane), ctx.plane);
        TcqCoefficient& k = out[as_index(c)];
        for (size_t q = 0; q < 2; ++q) {
            Candidates const& qc = cands[q];
            k.count[q] = static_cast<uint8_t>(qc.count);
            for (int i = 0; i < qc.count; ++i) {
                int32_t const level = qc.level[as_index(i)];
                SplitLevel const split = split_level(level, max_level, true);
                k.level[as_index(i)][q] = level;
                k.delta[as_index(i)][q] = qc.delta[as_index(i)];
                k.coded[as_index(i)][q] = static_cast<uint8_t>(split.coded);
                k.escape[as_index(i)][q] = level != 0 ? split.escape : -1;
            }
        }
        k.pos = static_cast<int16_t>(pos);
        k.sign = sign_rate(ctx, pos, coeff < 0, false).value;
        k.start_count = 0;
        k.start_bound = no_cost;
        if (c == 0 && !dc_only) {
            continue;
        }
        // A path whose last coefficient is this one starts in state 0 (quantizer 0).
        if (c + 1 > eob_run_end) {
            eob_bits = eob_rate(ctx, c + 1).value;
            eob_run_end = eob_rate_run_end(c + 1);
        }
        k.start_bound = start_bound(cands[0], block.rdmult, eob_bits);
        LevelRates const lr = level_rates(ctx, zeros, {.scan_idx = c, .is_last = true}, pos);
        for_each_last_level(cands[0], c, dc_only, [&](int32_t const level, int64_t delta) {
            if (delta == no_cost) {
                delta = d.delta(tcq_index(level, 0));
            }
            LevelCost const lc = level_cost(lr, level, 0, k.sign, 0, true);
            int32_t const rate = eob_bits + lc.rate;
            size_t const i = k.start_count;
            k.start_level[i] = level;
            k.start_coded[i] = coded_level(level, pos, ctx);
            k.start_rate[i] = rate;
            k.start_hr[i] = lc.hr_level_avg;
            k.start_cost[i] = delta + rate_cost(block.rdmult, rate);
            ++k.start_count;
        });
    }
}

} // namespace

RdoqResult tcq_quantize(
    RdoqBlock const& block,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* const sink,
    RdoqKnown const& known
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    Facts const facts = workspace_facts(block, true, work, known.facts);
    int const end = search_end(block, facts, lattice_unit / 2);
    if (end == 0 && empty_rounding(block, lattice_unit / 2)) {
        return empty_search(block, out, known);
    }
    std::ranges::fill(out.qcoeff, 0);
    std::span<TcqCoefficient> const coeffs = std::span{work.tcq_coeffs}.first(as_index(end));
    fill_tcq_coefficients(
        block,
        facts,
        options,
        std::span{work.zero_view}.first(levels_extent(ctx)),
        coeffs
    );
    TcqSearchResult const found = block.kernels->tcq_search(
        {
            .rate = &ctx,
            .coeffs = coeffs,
            .rdmult = block.rdmult,
            .exact_contexts = options.exact_tcq_contexts,
        },
        work.trellis,
        work.tcq
    );
    int eob = 0;
    if (found.best_state >= 0) {
        int state = found.best_state;
        for (int c = 0; c < end; ++c) {
            int32_t const level = work.trellis.level[as_index(c)][as_index(state)];
            uint8_t const from = work.trellis.from[as_index(c)][as_index(state)];
            auto const pos = as_index(scan[as_index(c)]);
            out.qcoeff[pos] = block.coeff[pos] < 0 ? -level : level;
            NY_ASSERT(tcq_next_state(from == tcq_path_start ? 0 : from, level) == state);
            if (from == tcq_path_start) {
                work.quantizer[pos] = 0;
                eob = c + 1;
                break;
            }
            work.quantizer[pos] = static_cast<uint8_t>((from >> 1) & 1);
            state = from;
        }
    }
    RdoqResult const result = pick_best(
        block,
        facts,
        work,
        out,
        {
            .quantizer = std::span{work.quantizer}.first(block.coeff.size()),
            .rate = found.rate,
            .found = found.best_state >= 0,
            .eob = eob,
        },
        known
    );
    if (sink != nullptr) {
        log_samples(block, work, out.qcoeff, result.eob, end, *sink);
    }
    return result;
}

RdoqResult tcq_block_quantize(
    RdoqBlock const& block,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* const sink,
    RdoqKnown const& known,
    TcqStart const start
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    Facts const facts = workspace_facts(block, true, work, known.facts);
    int64_t const threshold = start == TcqStart::HalfStep ? lattice_unit : lattice_unit / 2;
    int const end = search_end(block, facts, threshold);
    if (end == 0 && empty_rounding(block, threshold)) {
        return empty_search(block, out, known);
    }
    TcqBlockArgs const args{
        .rate = &ctx,
        .coeff = block.coeff,
        .scaled = facts.scaled,
        .dequant = block.quant.quantizer.dequant,
        .step = block.quant.matrices.inverse.empty() ? std::span<int32_t const>{} : facts.step,
        .log_scale = block.quant.log_scale,
        .depth = block.depth,
        .end = end,
        .rdmult = block.rdmult,
        .dc_only = dc_only_allowed(block.syntax),
    };
    int const eob = tcq_block_search(
        args,
        {.candidates = block.kernels->tcq_block_candidates, .walk = block.kernels->tcq_block_walk},
        work.tcq_block,
        {.level = work.alt_level, .state = work.states}
    );
    std::ranges::fill(out.qcoeff, 0);
    for (int c = 0; c < eob; ++c) {
        auto const pos = as_index(scan[as_index(c)]);
        int32_t const level = work.alt_level[as_index(c)];
        out.qcoeff[pos] = block.coeff[pos] < 0 ? -level : level;
        int const state = work.states[as_index(c)];
        NY_ASSERT(c + 1 != eob || state == 0);
        NY_ASSERT(c == 0 || tcq_next_state(state, level) == work.states[as_index(c - 1)]);
        work.quantizer[pos] = static_cast<uint8_t>((state >> 1) & 1);
    }
    RdoqResult const result = pick_best(
        block,
        facts,
        work,
        out,
        {
            .quantizer = std::span{work.quantizer}.first(block.coeff.size()),
            .rate = 0,
            .found = false,
            .eob = eob,
        },
        known
    );
    if (sink != nullptr) {
        log_samples(block, work, out.qcoeff, result.eob, end, *sink);
    }
    return result;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
