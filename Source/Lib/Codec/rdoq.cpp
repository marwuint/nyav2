#include "Codec/rdoq.hpp"

#include "Common/syntax_limits.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>

// Shifts and masks below work on non-negative values: positions, levels, rates and bit counts.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

constexpr int64_t no_cost = rdoq_no_cost;
// The all-zero view of the TCQ trellis (views 0 to 7 are per state).
constexpr uint8_t zero_view = rdoq_tcq_states;
// Largest TCQ index the decoder accepts (it rejects `qIdx >> 20 != 0`).
constexpr int32_t max_tcq_index = (1 << 20) - 1;

[[nodiscard]] size_t as_index(int const i) {
    return static_cast<size_t>(i);
}

[[nodiscard]] int64_t rate_cost(int64_t const rdmult, int32_t const rate) {
    return ((int64_t{rate} * rdmult) + (int64_t{1} << (rate_shift - 1))) >> rate_shift;
}

// Bytes of a right padded levels buffer the contexts of the block read.
[[nodiscard]] size_t levels_extent(CoeffRateContext const& ctx) {
    return (static_cast<size_t>(ctx.height + tx_pad_bottom)
            * static_cast<size_t>(levels_stride(ctx.bwl)))
           + static_cast<size_t>(tx_pad_end);
}

[[nodiscard]] size_t padded(int const pos, int const bwl) {
    return static_cast<size_t>(padded_idx(pos, bwl));
}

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
    for (size_t pos = 0; pos < n; ++pos) {
        steps[pos] = inverse.empty() ? dequant[pos == 0 ? 0 : 1]
                                     : dequant_step(dequant, static_cast<int>(pos), inverse);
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
struct Candidates {
    std::array<int32_t, 4> level{};
    std::array<int64_t, 4> delta{}; // distortion part of the cost relative to level 0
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

// With TCQ, for quantizer `q`: zero and the points around the coefficient (the nearer one
// with one candidate, both with two, and the next lower point too with three). Below the
// search window only the nearer point.
[[nodiscard]] Candidates tcq_candidates(
    ScanCoeff const& p,
    int const q,
    int const count,
    bool const searched
) {
    Candidates c;
    Bracket const b = tcq_bracket(p.scaled(), q);
    auto const add_point = [&](int64_t const point) {
        if (point < 0) {
            return;
        }
        int32_t const level = tcq_level(clamp_tcq_point(point, q), q);
        c.add(level, p.delta_of(tcq_index(level, q)));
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

[[nodiscard]] uint8_t coded_level(int32_t const level, int const pos, CoeffRateContext const& ctx) {
    int const row = pos >> ctx.bwl;
    bool const lf = lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane);
    return static_cast<uint8_t>(
        split_level(level, coeff_max_level(lf, ctx.plane), ctx.use_tcq).coded
    );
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

// A finished candidate: its exact rate and distortion.
struct Evaluated {
    int eob = 0;
    CoeffRate rate;
    int64_t distortion = 0;
    int64_t cost = no_cost;
};

// Fills `dqcoeff` from `levels` as the decoder does and returns the exact cost. `states`, when
// given, holds the TCQ state the search chose before each scan index; the replay must agree.
Evaluated evaluate(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    std::span<Coeff> dqcoeff,
    std::span<uint8_t const> states
) {
    CoeffRateContext const& ctx = *block.rate;
    Evaluated e;
    e.eob = rdoq_dequantize(block, levels, dqcoeff);
    if (!states.empty()) {
        int state = 0;
        for (int c = e.eob - 1; c >= 0; --c) {
            NY_ASSERT(state == states[as_index(c)]);
            state = next_tcq_state(state, std::abs(levels[as_index(ctx.scan.scan[as_index(c)])]));
        }
    }
    if (!codable_levels(block, levels, e.eob)) {
        return e;
    }
    int64_t distortion = 0;
    for (size_t i = 0; i < levels.size(); ++i) {
        int64_t const error =
            (int64_t{block.coeff[i]} - dqcoeff[i]) * (int64_t{1} << block.quant.log_scale);
        distortion += error * error;
    }
    e.distortion = distortion;
    e.rate = coeff_rate(ctx, with_levels(block, levels), {.first = 0, .end = e.eob});
    e.cost = rd_cost(block.rdmult, e.rate.total(), distortion);
    return e;
}

[[nodiscard]] RdoqResult to_result(Evaluated const& e, RdoqChoice const choice) {
    return {
        .eob = e.eob,
        .rate = e.rate,
        .distortion = e.distortion,
        .cost = e.cost,
        .choice = choice,
        .search_estimate = {},
        .search_exact = {},
    };
}

// Writes `levels` (plain rounding of every coefficient, TCQ-aware) and returns the end of
// block. With parity hiding the DC moves to the nearer level of the hidden parity.
int plain_rounding(RdoqBlock const& block, Facts const& facts, std::span<Coeff> levels) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    std::ranges::fill(levels, 0);
    if (ctx.use_tcq) {
        // The block ends at the last coefficient that rounds to a non-zero level in quantizer 0,
        // the quantizer of the first coded state.
        int eob = 0;
        for (int c = ctx.seg_eob - 1; c >= 0; --c) {
            int const pos = scan[as_index(c)];
            ScanCoeff const p(block, pos, true, facts);
            if (round_tcq(p.scaled(), 0, block.rounding.at(pos)) != 0) {
                eob = c + 1;
                break;
            }
        }
        int state = 0;
        for (int c = eob - 1; c >= 0; --c) {
            int const pos = scan[as_index(c)];
            ScanCoeff const p(block, pos, true, facts);
            int32_t const level = round_tcq(p.scaled(), (state >> 1) & 1, block.rounding.at(pos));
            levels[as_index(pos)] = p.negative() ? -level : level;
            state = next_tcq_state(state, level);
        }
        return eob;
    }
    for (int pos = 0; pos < ctx.seg_eob; ++pos) {
        ScanCoeff const p(block, pos, false, facts);
        int32_t const level = round_plain(p.scaled(), block.rounding.at(pos));
        levels[as_index(pos)] = p.negative() ? -level : level;
    }
    int const eob = end_of_block(levels, scan);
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

// The final comparison of the searches: the search's levels (in `out`), plain rounding and the
// all-zero block, at their exact cost. Leaves the winner in `out`.
// A search's path: its TCQ states (empty without TCQ), the rate it accumulated and whether it
// codes anything.
struct SearchPath {
    std::span<uint8_t const> states;
    int32_t rate = 0;
    bool found = false;
};

RdoqResult pick_best(
    RdoqBlock const& block,
    Facts const& facts,
    RdoqWorkspace& work,
    QuantOutput const& out,
    SearchPath const& path
) {
    CoeffRateContext const& ctx = *block.rate;
    auto const n = static_cast<size_t>(ctx.seg_eob);
    Evaluated const search = evaluate(block, out.qcoeff, out.dqcoeff, path.states);
    NY_ASSERT(search.cost != no_cost);
    std::span<Coeff> const round_q = std::span{work.round_qcoeff}.first(n);
    std::span<Coeff> const round_dq = std::span{work.round_dqcoeff}.first(n);
    plain_rounding(block, facts, round_q);

    Evaluated zero;
    zero.rate.all_zero = {.value = ctx.all_zero[1]};
    for (size_t i = 0; i < n; ++i) {
        int64_t const error = int64_t{block.coeff[i]} * (int64_t{1} << block.quant.log_scale);
        zero.distortion += error * error;
    }
    zero.cost = rd_cost(block.rdmult, zero.rate.total(), zero.distortion);

    RdoqResult result = to_result(search, RdoqChoice::Search);
    // Rounding to the search's own levels costs the same, which does not beat it.
    if (!std::ranges::equal(round_q, out.qcoeff)) {
        if (Evaluated const rounding = evaluate(block, round_q, round_dq, {});
            rounding.cost < result.cost) {
            result = to_result(rounding, RdoqChoice::Rounding);
            std::ranges::copy(round_q, out.qcoeff.begin());
            std::ranges::copy(round_dq, out.dqcoeff.begin());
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

// ------------------------------------------------------------------------------------------
// The search without TCQ.

// The choice at one position among up to four levels: the cheapest, and the cheapest other
// level that changes what parity hiding sees (the parity of `min(level, 6)`, or whether the
// level is zero).
[[nodiscard]] bool changes_hiding(int32_t const a, int32_t const b) {
    return parity_term(a) != parity_term(b) || (a == 0) != (b == 0);
}

struct Choice {
    std::array<int32_t, 5> levels{};
    std::array<int32_t, 5> rates{};
    std::array<int64_t, 5> costs{};
    std::array<int, 5> hrs{};
    int count = 0;

    int32_t level = 0;
    int32_t rate = 0;
    int64_t cost = no_cost;
    int hr_level_avg = 0;
    int32_t alt_level = -1;
    int64_t alt_cost = no_cost;

    void add(int32_t const l, int32_t const r, int64_t const c, int const hr) {
        levels[as_index(count)] = l;
        rates[as_index(count)] = r;
        costs[as_index(count)] = c;
        hrs[as_index(count)] = hr;
        ++count;
    }

    // Picks the cheapest (the first on a tie) and its alternative.
    void finish() {
        int best = -1;
        for (int i = 0; i < count; ++i) {
            if (best < 0 || costs[as_index(i)] < costs[as_index(best)]) {
                best = i;
            }
        }
        if (best < 0) {
            return;
        }
        level = levels[as_index(best)];
        rate = rates[as_index(best)];
        cost = costs[as_index(best)];
        hr_level_avg = hrs[as_index(best)];
        for (int i = 0; i < count; ++i) {
            if (changes_hiding(level, levels[as_index(i)]) && costs[as_index(i)] < alt_cost) {
                alt_level = levels[as_index(i)];
                alt_cost = costs[as_index(i)];
            }
        }
    }
};

// The DC of a path that has other levels: under parity hiding when they hide its parity.
struct DcInput {
    std::span<uint8_t const> levels;
    int hr_level_avg = 0;
    bool hidden = false;
    int parity = 0;
};

Choice choose_dc(RdoqBlock const& block, ScanCoeff const& p, DcInput const& in, int const count) {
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
        choice.finish();
        return choice;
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
    choice.finish();
    return choice;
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

// End of the search: 1 + the last scan index whose coefficient is at least a quarter of a
// level step (with TCQ a path can start on such a coefficient to steer the states after it).
// A block that cannot end at its DC alone may need a level at scan index 1.
[[nodiscard]] int search_end(RdoqBlock const& block, Facts const& facts, bool const tcq) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    int64_t const threshold = lattice_unit >> (tcq ? 1 : 2);
    int end = 0;
    for (int c = ctx.seg_eob - 1; c >= 0; --c) {
        if (facts.scaled[as_index(scan[as_index(c)])] >= threshold) {
            end = c + 1;
            break;
        }
    }
    if (end == 1 && !dc_only_allowed(block.syntax) && ctx.seg_eob > 1) {
        end = 2;
    }
    return end;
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
        end_ = std::max(end_, end);
        guess_hidden(end);
        int const window_low =
            options_.search_positions > 0 ? std::max(0, end - options_.search_positions) : 0;
        for (int c = end - 1; c >= 0; --c) {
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
    [[nodiscard]] Choice continue_at(
        int const c,
        ScanCoeff const& p,
        Candidates const& cands
    ) const {
        Choice cont;
        if (!alive_) {
            return cont;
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
        cont.finish();
        return cont;
    }

    // Ending the block at scan index c: the end of block rate and the last coefficient's rows.
    // Skipped when even its lower bound loses to continuing.
    [[nodiscard]] Choice start_at(
        int const c,
        ScanCoeff const& p,
        Candidates const& cands,
        int64_t const cont_cost
    ) const {
        Choice start;
        if (c == 0 && !dc_only_) {
            return start;
        }
        int32_t const eob_bits = eob_rate(ctx_, c + 1).value;
        if (alive_ && c > 1 && cont_cost != no_cost
            && start_bound(cands, block_.rdmult, eob_bits) >= path_cost_ + cont_cost) {
            return start;
        }
        int32_t const sign = sign_rates(ctx_, p.pos(), hidden_guess_)[p.negative() ? 1 : 0];
        // The last coefficient's contexts read nothing after it: an all-zero buffer.
        LevelRates const lr = level_rates(ctx_, zeros_, {.scan_idx = c, .is_last = true}, p.pos());
        for_each_last_level(cands, c, dc_only_, [&](int32_t const level, int64_t delta) {
            if (delta == no_cost) {
                delta = p.delta_of(level);
            }
            LevelCost const lc = level_cost(lr, level, 0, sign, 0, false);
            int32_t const rate = eob_bits + lc.rate;
            start.add(level, rate, delta + rate_cost(block_.rdmult, rate), lc.hr_level_avg);
        });
        start.finish();
        return start;
    }

    void step(int const c, bool const searched) {
        int const pos = scan_[as_index(c)];
        ScanCoeff const p(block_, pos, false, facts_);
        Candidates const cands = plain_candidates(p, options_.candidates, searched);
        Choice const cont = continue_at(c, p, cands);
        Choice const start = start_at(c, p, cands, cont.cost);
        Choice const* chosen = nullptr;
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
        Choice best_dc;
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
            Choice const dc_choice = choose_dc(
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

RdoqResult round_levels(RdoqBlock const& block, QuantOutput const& out) {
    // Filled by `compute_facts` for the block's coefficients, and left out of the hardened
    // build's zeroing of locals.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<int32_t, rdoq_max_coeffs> steps;
    [[gnu::uninitialized]] std::array<int64_t, rdoq_max_coeffs> scaled;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)
    plain_rounding(block, compute_facts(block, block.rate->use_tcq, steps, scaled), out.qcoeff);
    Evaluated e = evaluate(block, out.qcoeff, out.dqcoeff, {});
    if (e.cost == no_cost) {
        // Not codable (see the header): report the rate as if it were, for the caller's tally.
        e.rate =
            coeff_rate(*block.rate, with_levels(block, out.qcoeff), {.first = 0, .end = e.eob});
    }
    return to_result(e, RdoqChoice::Rounding);
}

int rdoq_dequantize(
    RdoqBlock const& block,
    std::span<Coeff const> levels,
    std::span<Coeff> dqcoeff
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    int const eob = end_of_block(levels, scan);
    std::span<Coeff const> indices = levels;
    // Filled below for the block's positions (and not zeroed by the hardened build).
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<Coeff, rdoq_max_coeffs> tcq_indices;
    if (ctx.use_tcq) {
        // Spec 7.14.4: with TCQ the index is 2 * level - (state >> 1 & 1).
        std::span<Coeff> const signed_indices = std::span{tcq_indices}.first(levels.size());
        std::ranges::fill(signed_indices, 0);
        int state = 0;
        for (int c = eob - 1; c >= 0; --c) {
            auto const pos = as_index(scan[as_index(c)]);
            int32_t const level = std::abs(levels[pos]);
            int32_t const index = tcq_index(level, (state >> 1) & 1);
            signed_indices[pos] = levels[pos] < 0 ? -index : index;
            state = next_tcq_state(state, level);
        }
        indices = signed_indices;
    }
    block.kernels->dequantize_block(
        indices,
        block.quant.quantizer.dequant,
        block.quant.matrices.inverse,
        block.quant.log_scale + static_cast<int>(ctx.use_tcq),
        block.depth,
        dqcoeff
    );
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
    RdoqSink* const sink
) {
    Facts const facts = compute_facts(block, false, work.step, work.scaled);
    int const end = search_end(block, facts, false);
    // The search clears its levels buffer when it ends, before the log reuses it.
    RdoqResult const result = [&] {
        Greedy search(block, facts, options, work, out);
        bool const found = search.run(end);
        return pick_best(
            block,
            facts,
            work,
            out,
            {.states = {}, .rate = search.rate(), .found = found}
        );
    }();
    if (sink != nullptr) {
        log_samples(block, work, out.qcoeff, result.eob, end, *sink);
    }
    return result;
}

// ------------------------------------------------------------------------------------------
// The TCQ search.

namespace {

// One survivor of the trellis.
struct Node {
    int64_t cost = no_cost;
    int32_t rate = 0;
    int32_t hr_level_avg = 0;
    uint8_t view = zero_view;
};

using Nodes = std::array<Node, rdoq_tcq_states>;

// The candidates of one quantizer under one view's contexts: the rate of each without its
// escape, the escape (-1 for none), and, where there is no escape, the cost it adds.
struct ViewRates {
    std::array<int32_t, 4> rate;
    std::array<int, 4> escape;
    std::array<int64_t, 4> cost;
};

// Written in place: a returned copy would be read back with wider loads than the stores that
// built it, which the store buffer cannot forward.
void fill_view_rates(
    ViewRates& vr,
    LevelRates const& lr,
    Candidates const& cands,
    int const q,
    int32_t const sign,
    int64_t const rdmult
) {
    for (int i = 0; i < cands.count; ++i) {
        int32_t const level = cands.level[as_index(i)];
        SplitLevel const split = split_level(level, lr.max_level, true);
        int32_t rate = lr.coded_rate(split.coded, q).value;
        if (level != 0) {
            rate += sign;
        }
        vr.rate[as_index(i)] = rate;
        vr.escape[as_index(i)] = level != 0 ? split.escape : -1;
        vr.cost[as_index(i)] = cands.delta[as_index(i)] + rate_cost(rdmult, rate);
    }
}

// Scan index range of each anti-diagonal of a 2D scan.
struct Diagonals {
    std::array<int16_t, 64> start{};
    int count = 0;
};

[[nodiscard]] int diagonal_of(int const pos, int const bwl) {
    int const row = pos >> bwl;
    return row + (pos - (row << bwl));
}

[[nodiscard]] Diagonals diagonals(CoeffRateContext const& ctx) {
    Diagonals d;
    std::span<int16_t const> const scan = ctx.scan.scan;
    int previous = -1;
    for (int c = 0; c < ctx.seg_eob; ++c) {
        int const diag = diagonal_of(scan[as_index(c)], ctx.bwl);
        if (diag != previous) {
            // The 2D scan walks the anti-diagonals in order (scan.cpp `Diagonal`).
            NY_ASSERT(diag == previous + 1);
            d.start[as_index(diag)] = static_cast<int16_t>(c);
            previous = diag;
        }
    }
    d.count = previous + 1;
    d.start[as_index(d.count)] = static_cast<int16_t>(ctx.seg_eob);
    return d;
}

class Trellis {
  public:
    Trellis(
        RdoqBlock const& block,
        Facts const& facts,
        RdoqOptions const& options,
        RdoqWorkspace& work
    )
        : block_(block)
        , facts_(facts)
        , ctx_(*block.rate)
        , options_(options)
        , work_(work)
        , extent_(levels_extent(ctx_))
        , diagonals_(diagonals(ctx_))
        , dc_only_(dc_only_allowed(block.syntax)) {}

    Trellis(Trellis const&) = delete;
    Trellis& operator=(Trellis const&) = delete;

    // The views are zero between searches (RdoqWorkspace): clear the bytes below `written_`,
    // past which this search wrote only zeros (the copies of the diagonal above the first
    // rebuilt one copy zeros). A block with few coded positions clears few.
    ~Trellis() {
        for (auto& generation : work_.views) {
            for (auto& view : generation) {
                std::fill_n(view.begin(), written_, uint8_t{0});
            }
        }
    }

    // Runs the search; returns the best end state, or -1 when no path codes anything.
    int run(int const end) {
        std::span<int16_t const> const scan = ctx_.scan.scan;
        int const window_low =
            options_.search_positions > 0 ? std::max(0, end - options_.search_positions) : 0;
        int diagonal = end > 0 ? diagonal_of(scan[as_index(end - 1)], ctx_.bwl) : 0;
        // Two generations of nodes, swapped instead of copied.
        std::array<Nodes, 2> nodes{};
        size_t now = 0;
        for (int c = end - 1; c >= 0; --c) {
            int const pos = scan[as_index(c)];
            int const diag = diagonal_of(pos, ctx_.bwl);
            if (diag != diagonal) {
                rebuild_views(nodes[now], diagonal, end);
                diagonal = diag;
            }
            Nodes& next = nodes[1 - now];
            next.fill(Node{});
            step(nodes[now], next, c, pos, c >= window_low, c > 0 || dc_only_);
            now = 1 - now;
        }
        Nodes const& cur = nodes[now];
        int best = -1;
        for (int s = 0; s < rdoq_tcq_states; ++s) {
            if (cur[as_index(s)].cost != no_cost
                && (best < 0 || cur[as_index(s)].cost < cur[as_index(best)].cost)) {
                best = s;
            }
        }
        if (best >= 0) {
            best_rate_ = cur[as_index(best)].rate;
        }
        return best;
    }

    [[nodiscard]] int32_t best_rate() const {
        return best_rate_;
    }

  private:
    [[nodiscard]] std::span<uint8_t const> view(uint8_t const v) const {
        if (v == zero_view) {
            return std::span{work_.zero_view}.first(extent_);
        }
        return std::span{work_.views[as_index(generation_)][as_index(v)]}.first(extent_);
    }

    void relax(
        Node& node,
        Node const& candidate,
        int const c,
        int const to,
        int32_t const level,
        int const from
    ) {
        if (candidate.cost < node.cost) {
            node = candidate;
            work_.trellis_level[as_index(c)][as_index(to)] = level;
            work_.trellis_from[as_index(c)][as_index(to)] =
                from < 0 ? RdoqWorkspace::path_start : static_cast<uint8_t>(from);
        }
    }

    void step(
        Nodes const& cur,
        Nodes& next,
        int const c,
        int const pos,
        bool const searched,
        bool const may_start
    ) {
        ScanCoeff const p(block_, pos, true, facts_);
        int64_t const rdmult = block_.rdmult;
        std::array<Candidates, 2> const cands{
            tcq_candidates(p, 0, options_.candidates, searched),
            tcq_candidates(p, 1, options_.candidates, searched),
        };
        int32_t const sign = sign_rate(ctx_, pos, p.negative(), false).value;
        // The rows of a view, and the rates of a view and quantizer, which depend on the state
        // only through the escape predictor: computed once for the states that share them.
        // Filled before use (`have_rows`, `have_rates`); zeroing them, as the hardened build
        // does with locals, would cost more than the step.
        // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<LevelRates, rdoq_tcq_states + 1> rows;
        [[gnu::uninitialized]] std::array<ViewRates, static_cast<size_t>(2 * (rdoq_tcq_states + 1))>
            rates;
        // NOLINTEND(cppcoreguidelines-pro-type-member-init)
        uint32_t have_rows = 0;
        uint32_t have_rates = 0;
        for (int s = 0; s < rdoq_tcq_states; ++s) {
            Node const& node = cur[as_index(s)];
            if (node.cost == no_cost) {
                continue;
            }
            int const q = (s >> 1) & 1;
            Candidates const& qc = cands[as_index(q)];
            unsigned const key = (2U * node.view) + static_cast<unsigned>(q);
            ViewRates& vr = rates[key];
            if ((have_rates & (1U << key)) == 0) {
                LevelRates& lr = rows[node.view];
                if ((have_rows & (1U << node.view)) == 0) {
                    lr = level_rates(ctx_, view(node.view), {.scan_idx = c, .is_last = false}, pos);
                    have_rows |= 1U << node.view;
                }
                fill_view_rates(vr, lr, qc, q, sign, rdmult);
                have_rates |= 1U << key;
            }
            for (int i = 0; i < qc.count; ++i) {
                int32_t const level = qc.level[as_index(i)];
                int32_t rate = vr.rate[as_index(i)];
                int64_t added = vr.cost[as_index(i)];
                int hr = node.hr_level_avg;
                if (int const escape = vr.escape[as_index(i)]; escape >= 0) {
                    rate += escape_rate(escape, hr).value;
                    hr = (escape + hr) >> 1;
                    added = qc.delta[as_index(i)] + rate_cost(rdmult, rate);
                }
                Node const candidate{
                    .cost = node.cost + added,
                    .rate = node.rate + rate,
                    .hr_level_avg = hr,
                    .view = node.view,
                };
                int const to = next_tcq_state(s, level);
                relax(next[as_index(to)], candidate, c, to, level, s);
            }
        }
        if (!may_start) {
            return;
        }
        // A path whose last coefficient is this one starts in state 0 (quantizer 0).
        int32_t const eob_bits = eob_rate(ctx_, c + 1).value;
        if (c > 1) {
            int64_t worst = std::numeric_limits<int64_t>::min();
            for (Node const& node : next) {
                worst = std::max(worst, node.cost);
            }
            if (start_bound(cands[0], rdmult, eob_bits) >= worst) {
                return;
            }
        }
        LevelRates const lr =
            level_rates(ctx_, view(zero_view), {.scan_idx = c, .is_last = true}, pos);
        for_each_last_level(cands[0], c, dc_only_, [&](int32_t const level, int64_t delta) {
            if (delta == no_cost) {
                delta = p.delta_of(tcq_index(level, 0));
            }
            LevelCost const lc = level_cost(lr, level, 0, sign, 0, true);
            int32_t const rate = eob_bits + lc.rate;
            Node const candidate{
                .cost = delta + rate_cost(rdmult, rate),
                .rate = rate,
                .hr_level_avg = lc.hr_level_avg,
                .view = zero_view,
            };
            int const to = next_tcq_state(0, level);
            relax(next[as_index(to)], candidate, c, to, level, -1);
        });
    }

    // After anti-diagonal `d` (scan indices from `start` up, those below `end` searched): each
    // surviving state gets a buffer with its path's levels on `d` and `d + 1`, which is what
    // the contexts of anti-diagonal `d - 1` read.
    void rebuild_views(Nodes& cur, int const d, int const end) {
        std::span<int16_t const> const scan = ctx_.scan.scan;
        int const start = diagonals_.start[as_index(d)];
        int const stop = std::min<int>(diagonals_.start[as_index(d + 1)], end);
        int const above_start = diagonals_.start[as_index(std::min(d + 1, diagonals_.count))];
        int const above_stop = diagonals_.start[as_index(std::min(d + 2, diagonals_.count))];
        int const fresh = 1 - generation_;
        int best = -1;
        if (!options_.exact_tcq_contexts) {
            for (int s = 0; s < rdoq_tcq_states; ++s) {
                if (cur[as_index(s)].cost != no_cost
                    && (best < 0 || cur[as_index(s)].cost < cur[as_index(best)].cost)) {
                    best = s;
                }
            }
        }
        for (int s = 0; s < rdoq_tcq_states; ++s) {
            Node const& node = cur[as_index(s)];
            if (node.cost == no_cost || (best >= 0 && s != best)) {
                continue;
            }
            std::span<uint8_t> const target =
                std::span{work_.views[as_index(fresh)][as_index(s)]}.first(extent_);
            std::span<uint8_t const> const origin = view(node.view);
            for (int k = above_start; k < above_stop; ++k) {
                size_t const i = padded(scan[as_index(k)], ctx_.bwl);
                target[i] = origin[i];
            }
            int state = s;
            int k = start;
            for (; k < stop; ++k) {
                int const pos = scan[as_index(k)];
                size_t const i = padded(pos, ctx_.bwl);
                target[i] =
                    coded_level(work_.trellis_level[as_index(k)][as_index(state)], pos, ctx_);
                written_ = std::max(written_, i + 1);
                uint8_t const from = work_.trellis_from[as_index(k)][as_index(state)];
                if (from == RdoqWorkspace::path_start) {
                    ++k;
                    break;
                }
                state = from;
            }
            for (; k < diagonals_.start[as_index(d + 1)]; ++k) {
                target[padded(scan[as_index(k)], ctx_.bwl)] = 0;
            }
        }
        for (int s = 0; s < rdoq_tcq_states; ++s) {
            if (cur[as_index(s)].cost != no_cost) {
                cur[as_index(s)].view = static_cast<uint8_t>(best >= 0 ? best : s);
            }
        }
        generation_ = fresh;
    }

    RdoqBlock const& block_;
    Facts const& facts_;
    CoeffRateContext const& ctx_;
    RdoqOptions const& options_;
    RdoqWorkspace& work_;
    size_t extent_;
    Diagonals diagonals_;
    bool dc_only_;
    int generation_ = 0;
    int32_t best_rate_ = 0;
    size_t written_ = 0; // bytes at the start of a view where a level may have been written
};

} // namespace

RdoqResult tcq_quantize(
    RdoqBlock const& block,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    QuantOutput const& out,
    RdoqSink* const sink
) {
    CoeffRateContext const& ctx = *block.rate;
    std::span<int16_t const> const scan = ctx.scan.scan;
    std::ranges::fill(out.qcoeff, 0);
    Facts const facts = compute_facts(block, true, work.step, work.scaled);
    int const end = search_end(block, facts, true);
    Trellis trellis(block, facts, options, work);
    int const best = trellis.run(end);
    int eob = 0;
    if (best >= 0) {
        int state = best;
        for (int c = 0; c < end; ++c) {
            int32_t const level = work.trellis_level[as_index(c)][as_index(state)];
            uint8_t const from = work.trellis_from[as_index(c)][as_index(state)];
            bool const negative = block.coeff[as_index(scan[as_index(c)])] < 0;
            out.qcoeff[as_index(scan[as_index(c)])] = negative ? -level : level;
            if (from == RdoqWorkspace::path_start) {
                work.states[as_index(c)] = 0;
                eob = c + 1;
                break;
            }
            work.states[as_index(c)] = from;
            state = from;
        }
    }
    std::span<uint8_t const> const states = std::span{work.states}.first(static_cast<size_t>(eob));
    RdoqResult const result = pick_best(
        block,
        facts,
        work,
        out,
        {.states = states, .rate = trellis.best_rate(), .found = best >= 0}
    );
    if (sink != nullptr) {
        log_samples(block, work, out.qcoeff, result.eob, end, *sink);
    }
    return result;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
