#pragma once

#include "Common/tx_size.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/level_map_rate.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/palette_tokens.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/tx_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

// Rate estimation: what syntax costs in bits, without the range encoder. Encoder-only code.
//
// Two paths, one cost per symbol:
//  - `CostCounter` stands in for `RangeEncoder` in the syntax writers (partition, intra mode
//    info, transform size and type, cctx, palette tokens, coefficients), which are templates
//    over the encoder. It adds the cost of each symbol under the current CDF and adapts
//    nothing, so every rule of the writers is reused as it is. The cost of a symbol comes from
//    its CDF on use (`symbol_rate`: two CDF loads, two increment loads, one table load), so it
//    is always in step with the context and needs no rebuild.
//  - `CoeffRateTables` holds the costs of every coefficient CDF as tables, refreshed for the
//    CDFs that changed, and `coeff_rate` costs a transform block with table look-ups. It gives
//    exactly the rate `CostCounter` gives through `write_coefficients` (a test checks every
//    block). `CoeffRateContext`, `level_rates`, `eob_rate`, `sign_rate` and `escape_rate`
//    are the pieces a trellis quantizer needs to cost one changed level.
//
// Neither path adapts within a block: the estimate of a block is its cost under the CDFs at
// the start of the block. The rest of the gap to the range coder is its arithmetic, which
// scales a 15-bit probability to 4096ths and truncates the range to 8 bits (see
// `symbol_rate`). The test states the measured gap per element kind.
//
// Ideas from avm-enc (`av2_cost_tokens_from_cdf`, `av2_cost_symbol`, `av2_cost_coeffs_txb`,
// `LV_MAP_COEFF_COST`) and SVT-AV1 (`svt_aom_get_syntax_rate_from_cdf`, the per-context rows
// of `MdRateEstimationContext`); the structure is this codebase's own.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// Rates are in 1/512 bit, AVM's AV2_PROB_COST_SHIFT and SVT-AV1's AV1_PROB_COST_SHIFT: the unit
// avm-enc's RDCOST and its lambda expect.
inline constexpr int rate_shift = 9;
inline constexpr int32_t rate_per_bit = int32_t{1} << rate_shift;

// A rate in 1/512 bit. 32 bits hold the rate of any block: a 64x64 transform block with every
// level at the maximum costs about 2^25.
struct Rate {
    int32_t value = 0;

    [[nodiscard]] static constexpr Rate bits(int const n) {
        return {.value = n * rate_per_bit};
    }

    [[nodiscard]] constexpr double as_bits() const {
        return static_cast<double>(value) / rate_per_bit;
    }

    constexpr Rate& operator+=(Rate const other) {
        value += other.value;
        return *this;
    }

    [[nodiscard]] friend constexpr Rate operator+(Rate a, Rate const b) {
        a += b;
        return a;
    }

    [[nodiscard]] friend constexpr Rate operator-(Rate const a, Rate const b) {
        return {.value = a.value - b.value};
    }

    [[nodiscard]] friend constexpr auto operator<=>(Rate, Rate) = default;
};

// The range coder scales the inverse CDF to 4096ths before it splits the range: entry `n` of a
// CDF of `nsymbs` symbols becomes `16 * (icdf[n] >> 7) + prob_inc_tbl[nsymbs - 2][n]` (see
// `prob_scale`), and entry -1 is 4096. A symbol takes the share `q / 4096` of the range, `q`
// the difference of its two entries, 1 to 4095.
inline constexpr int scaled_prob_top = 4096;

[[nodiscard]] constexpr int scaled_icdf(
    std::span<CdfProb const> const cdf,
    int const n,
    int const nsymbs
) {
    if (n < 0) {
        return scaled_prob_top;
    }
    return (static_cast<int>(cdf[static_cast<size_t>(n)] >> 7U) << 4U)
           + prob_inc_tbl[static_cast<size_t>(nsymbs - 2)][static_cast<size_t>(n)];
}

namespace detail {

// log2(q) in 1/2^20 for q >= 1, by repeated squaring of the mantissa (integer only, so the
// table below is the same on every machine).
[[nodiscard]] constexpr int64_t log2_q20(uint32_t const q) {
    int const msb = std::bit_width(q) - 1;
    constexpr int frac_bits = 20;
    constexpr int mantissa_bits = 30;
    // The mantissa q / 2^msb in [1, 2), with 30 fraction bits.
    uint64_t x = static_cast<uint64_t>(q) << static_cast<unsigned>(mantissa_bits - msb);
    int64_t frac = 0;
    for (int i = 0; i < frac_bits; ++i) {
        x = (x * x) >> static_cast<unsigned>(mantissa_bits);
        frac <<= 1U;
        if (x >= (uint64_t{2} << static_cast<unsigned>(mantissa_bits))) {
            frac |= 1;
            x >>= 1U;
        }
    }
    return (static_cast<int64_t>(msb) << frac_bits) + frac;
}

[[nodiscard]] constexpr std::array<uint16_t, scaled_prob_top + 1> make_prob_rate_table() {
    std::array<uint16_t, scaled_prob_top + 1> table{};
    constexpr int64_t top = int64_t{12} << 20; // log2(4096)
    constexpr int shift = 20 - rate_shift;
    for (uint32_t q = 1; q <= scaled_prob_top; ++q) {
        int64_t const cost = top - log2_q20(q);
        table[q] = static_cast<uint16_t>((cost + (int64_t{1} << (shift - 1))) >> shift);
    }
    return table;
}

} // namespace detail

// prob_rate_table[q]: -log2(q / 4096) in 1/512 bit, rounded. Entry 0 is unused.
inline constexpr std::array<uint16_t, scaled_prob_top + 1> prob_rate_table =
    detail::make_prob_rate_table();

// The rate of `symbol` coded with the adaptive `cdf` of `nsymbs` symbols, as it is now.
[[nodiscard]] constexpr Rate
symbol_rate(std::span<CdfProb const> const cdf, int const symbol, int const nsymbs) NY_PRE(
    nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size
) NY_PRE(symbol >= 0 && symbol < nsymbs) NY_PRE(cdf.size() >= static_cast<size_t>(nsymbs)) {
    int const q = scaled_icdf(cdf, symbol - 1, nsymbs) - scaled_icdf(cdf, symbol, nsymbs);
    return {.value = prob_rate_table[static_cast<size_t>(q)]};
}

// The rate of each symbol of `cdf` (av2_cost_tokens_from_cdf).
void symbol_rates(std::span<CdfProb const> cdf, int nsymbs, std::span<uint16_t> rates) NY_PRE(
    nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size
) NY_PRE(cdf.size() >= static_cast<size_t>(nsymbs)) NY_PRE(rates.size() >= static_cast<size_t>(nsymbs));

// One coded item a `CostCounter` saw: a symbol of `cdf`, or `bits` bypass bits holding
// `value` when `cdf` is null.
struct CodedSymbol {
    CdfProb const* cdf = nullptr;
    uint32_t value = 0;
    int nsymbs = 0;
    int bits = 0;
    Rate rate;
};

// Which CDFs a `CostCounter` costs each symbol with.
enum class Adaptation : uint8_t {
    // The CDFs as they are when the item starts: the cost tables' model, and the cheapest.
    Frozen,
    // The CDFs as the range encoder adapts them within the item, so the estimate differs from
    // the real cost by the arithmetic rounding only. The counter adapts the CDFs it codes with
    // and puts them back when it is destroyed.
    WithinItem,
    // The same costs, and the CDFs stay adapted: the state the range encoder leaves, without
    // its arithmetic.
    Committed,
};

// The encoder the syntax writers are instantiated with for rate estimation: the
// `RangeEncoder` calls the writers make, adding up costs. With a trace, every coded item is
// appended to it (tests and rate breakdowns).
class CostCounter {
  public:
    explicit CostCounter(
        Adaptation const adaptation = Adaptation::Frozen,
        std::vector<CodedSymbol>* const trace = nullptr
    )
        : adaptation_(adaptation)
        , trace_(trace) {}

    CostCounter(CostCounter const&) = delete;
    CostCounter& operator=(CostCounter const&) = delete;

    ~CostCounter() {
        for (Saved const& saved : std::views::reverse(undo_)) {
            std::copy_n(saved.saved.begin(), saved.size, saved.cdf);
        }
    }

    void encode_symbol(int const symbol, std::span<CdfProb> const cdf, int const nsymbs) NY_PRE(
        nsymbs >= min_alphabet_size && nsymbs <= max_alphabet_size
    ) NY_PRE(cdf.size() >= cdf_size(nsymbs)) NY_PRE(symbol >= 0 && symbol < nsymbs) {
        Rate const r = symbol_rate(cdf, symbol, nsymbs);
        rate_ += r;
        if (trace_ != nullptr) {
            trace_->push_back({
                .cdf = cdf.data(),
                .value = static_cast<uint32_t>(symbol),
                .nsymbs = nsymbs,
                .bits = 0,
                .rate = r,
            });
        }
        if (adaptation_ == Adaptation::WithinItem) {
            Saved& saved = undo_.emplace_back();
            saved.cdf = cdf.data();
            saved.size = static_cast<uint8_t>(cdf_size(nsymbs));
            std::copy_n(cdf.begin(), saved.size, saved.saved.begin());
            update_cdf(cdf, symbol, nsymbs);
        } else if (adaptation_ == Adaptation::Committed) {
            update_cdf(cdf, symbol, nsymbs);
        }
    }

    void encode_flag(bool const value, std::span<CdfProb> const cdf) NY_PRE(
        cdf.size() >= cdf_size(2)
    ) {
        encode_symbol(value ? 1 : 0, cdf, 2);
    }

    // Bypass bits cost exactly one bit each in the range coder.
    void encode_literal(uint32_t const value, int const bits) NY_PRE(bits >= 0 && bits <= 32) {
        Rate const r = Rate::bits(bits);
        rate_ += r;
        if (trace_ != nullptr && bits > 0) {
            trace_->push_back(
                {.cdf = nullptr, .value = value, .nsymbs = 0, .bits = bits, .rate = r}
            );
        }
    }

    void encode_bypass(uint32_t const value, int const bits) NY_PRE(bits >= 1 && bits <= 16) {
        encode_literal(value, bits);
    }

    void encode_bypass_bool(bool const value) {
        encode_literal(value ? 1U : 0U, 1);
    }

    [[nodiscard]] Rate rate() const {
        return rate_;
    }

  private:
    // A CDF as it was before one adaptation; restored in reverse order.
    struct Saved {
        CdfProb* cdf;
        uint8_t size;
        std::array<CdfProb, max_alphabet_size + 1> saved;
    };

    Adaptation adaptation_;
    Rate rate_;
    std::vector<CodedSymbol>* trace_;
    std::vector<Saved> undo_;
};

// The rates of the writers' syntax under `fc`, which is unchanged on return (the writers take
// it by mutable reference because the range encoder adapts it). Each runs the writer with a
// `CostCounter`, so it has the writer's preconditions and checks them there. Palette tokens
// code a whole map with few CDFs, which adapt fast: estimate them `WithinItem`.
[[nodiscard]] Rate partition_rate(
    FrameContext& fc,
    PartitionSyntax const& syntax,
    Adaptation adaptation = Adaptation::Frozen
);
[[nodiscard]] Rate intra_mode_info_rate(
    FrameContext& fc,
    IntraBlockSyntax const& block,
    Adaptation adaptation = Adaptation::Frozen
);
// The mode info of a block of an inter frame (write_inter_frame_mode_info), inter or intra.
[[nodiscard]] Rate inter_frame_mode_info_rate(
    FrameContext& fc,
    InterBlockSyntax const& block,
    Adaptation adaptation = Adaptation::Frozen
);
// The magnitudes of one motion vector difference (write_mv_magnitudes in context `nmvc`), as
// motion search weighs a vector.
[[nodiscard]] Rate mv_difference_rate(NmvContext& nmvc, Mv diff, MvPrecision precision) NY_PRE(
    is_valid(precision)
) NY_PRE(mv_difference_codable(diff, precision, false));
[[nodiscard]] Rate palette_tokens_rate(
    FrameContext& fc,
    PaletteTokensSyntax const& block,
    ColorMap const& map,
    Adaptation adaptation = Adaptation::Frozen
);
[[nodiscard]] Rate block_tx_size_rate(
    FrameContext& fc,
    BlockTxSyntax const& block,
    Adaptation adaptation = Adaptation::Frozen
);
[[nodiscard]] Rate transform_type_rate(
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int eob,
    Adaptation adaptation = Adaptation::Frozen
);
[[nodiscard]] Rate cctx_type_rate(
    FrameContext& fc,
    CctxContext const& ctx,
    CctxType type,
    int eob,
    Adaptation adaptation = Adaptation::Frozen
);

// Maps a FrameContext CDF member (nested std::arrays of Cdf<N>) to the same shape of rate
// rows, one uint16_t per symbol.
template<class T>
struct RateRowsOf;

template<size_t M>
struct RateRowsOf<std::array<CdfProb, M>> {
    using type = std::array<uint16_t, M - 4>;
};

template<class T, size_t K>
struct RateRowsOf<std::array<T, K>> {
    using type = std::array<typename RateRowsOf<T>::type, K>;
};

template<class T>
using RateRows = RateRowsOf<T>::type;

// The rate of every symbol of every CDF the coefficients syntax codes with, as tables with the
// shape of the FrameContext members (`txb_skip[pred][txs][ctx][symbol]` is the rate of
// `symbol` with `fc.txb_skip_cdf[pred][txs][ctx]`).
class CoeffRateTables {
  public:
    // Brings the tables in line with `fc`: rebuilds the rows whose CDF differs from the one
    // they were built from (all of them the first time). Returns how many rows it rebuilt.
    int refresh(FrameContext const& fc);

    RateRows<decltype(FrameContext::txb_skip_cdf)> txb_skip{};
    RateRows<decltype(FrameContext::v_txb_skip_cdf)> v_txb_skip{};
    RateRows<decltype(FrameContext::eob_extra_cdf)> eob_extra{};
    RateRows<decltype(FrameContext::dc_sign_cdf)> dc_sign{};
    RateRows<decltype(FrameContext::eob_flag_cdf16)> eob_flag16{};
    RateRows<decltype(FrameContext::eob_flag_cdf32)> eob_flag32{};
    RateRows<decltype(FrameContext::eob_flag_cdf64)> eob_flag64{};
    RateRows<decltype(FrameContext::eob_flag_cdf128)> eob_flag128{};
    RateRows<decltype(FrameContext::eob_flag_cdf256)> eob_flag256{};
    RateRows<decltype(FrameContext::eob_flag_cdf512)> eob_flag512{};
    RateRows<decltype(FrameContext::eob_flag_cdf1024)> eob_flag1024{};
    RateRows<decltype(FrameContext::coeff_base_lf_cdf)> base_lf{};
    RateRows<decltype(FrameContext::coeff_base_lf_eob_cdf)> base_lf_eob{};
    RateRows<decltype(FrameContext::coeff_base_cdf)> base{};
    RateRows<decltype(FrameContext::coeff_base_eob_cdf)> base_eob{};
    RateRows<decltype(FrameContext::coeff_br_lf_cdf)> br_lf{};
    RateRows<decltype(FrameContext::coeff_br_cdf)> br{};
    RateRows<decltype(FrameContext::coeff_base_lf_uv_cdf)> base_lf_uv{};
    RateRows<decltype(FrameContext::coeff_base_lf_eob_uv_cdf)> base_lf_eob_uv{};
    RateRows<decltype(FrameContext::coeff_base_uv_cdf)> base_uv{};
    RateRows<decltype(FrameContext::coeff_base_eob_uv_cdf)> base_eob_uv{};
    RateRows<decltype(FrameContext::coeff_br_uv_cdf)> br_uv{};
    RateRows<decltype(FrameContext::idtx_sign_cdf)> idtx_sign{};
    RateRows<decltype(FrameContext::coeff_base_cdf_idtx)> base_idtx{};
    RateRows<decltype(FrameContext::coeff_br_cdf_idtx)> br_idtx{};
    RateRows<decltype(FrameContext::coeff_base_bob_cdf)> base_bob{};
    RateRows<decltype(FrameContext::coeff_base_ph_cdf)> base_ph{};

  private:
    // The CDFs the rows were built from; only the coefficient members are used.
    FrameContext seen_{};
};

// The O(1) part of `is_codable(block)`: sizes, enums and spans. The rest (levels in range, the
// transform type the syntax infers, a hidden DC parity that matches) scans the coefficients,
// so the rate functions below leave it to the caller and to the tests.
[[nodiscard]] constexpr bool coeff_rate_args_valid(CoeffBlock const& block) {
    return is_valid(block.tx_size) && is_valid(block.tx_type) && is_valid(block.plane_bsize)
           && block.plane >= 0 && block.plane < 3
           && std::cmp_equal(
               block.coeffs.size(),
               txb_width(block.tx_size) * txb_height(block.tx_size)
           )
           && std::cmp_greater_equal(block.neighbours.above.size(), tx_width_unit(block.tx_size))
           && std::cmp_greater_equal(block.neighbours.left.size(), tx_height_unit(block.tx_size))
           && !(block.flags.allow_tcq && block.flags.allow_parity_hiding);
}

// What a transform block's coefficient rate reads besides its levels: its geometry, scan,
// flags, contexts and the table rows they pick. Build it once per block (it reads every field
// of `block` but `coeffs`); a trellis keeps it while it changes levels.
struct CoeffRateContext {
    CoeffRateTables const* tables = nullptr;
    ScanOrder scan;
    int bwl = 0;
    int height = 0;
    int seg_eob = 0; // coded width x coded height
    int plane = 0;
    TxClass cls = TxClass::Class2d;
    int txs_ctx = 0;
    bool use_fsc = false; // spec `useFsc`: forward skip coding
    bool use_tcq = false; // spec `useTcq`
    std::array<uint16_t, 2> all_zero{}; // rate of all_zero 0 and 1
    int dc_sign_ctx = 0;
    int eob_ctx = 0; // EOB_PLANE_CTXS index
    int eob_multisize = 0;
};

[[nodiscard]] CoeffRateContext coeff_rate_context(
    CoeffRateTables const& tables,
    CoeffBlock const& block
) NY_PRE(coeff_rate_args_valid(block));

// The rate of `eob` (1 to `seg_eob`) for a block that has coefficients: `eob_pt_*`, its extra
// bits and `eob_extra`. Not for forward skip coding, which codes `bob` the same way: pass the
// coded value (`coded_eob`).
[[nodiscard]] Rate eob_rate(CoeffRateContext const& ctx, int eob) NY_PRE(
    eob >= 1 && eob <= ctx.seg_eob
);

// The largest end of block from `eob` up whose `eob_rate` is that of `eob`: the rate depends
// on the group (`eob_pos_token`) and the top one of its extra bits only.
[[nodiscard]] constexpr int eob_rate_run_end(int const eob) NY_PRE(eob >= 1) {
    auto const pt = static_cast<size_t>(eob_pos_token(eob));
    int const offset_bits = eob_offset_bits[pt];
    if (offset_bits == 0) {
        return eob;
    }
    int const start = eob_group_start[pt];
    int const half = 1 << (offset_bits - 1);
    return start + (eob - start < half ? half : 2 * half) - 1;
}

// The rows a coefficient of the reverse scan codes its level with, picked by its contexts
// from the levels coded before it (later in scan order): `coeff_base` (both TCQ states) or
// `coeff_base_eob` when it is the last coefficient, and `coeff_br`.
struct LevelRates {
    std::array<uint16_t const*, 2> base{}; // by TCQ state bit (spec `(tcqState >> 1) & 1`)
    uint16_t const* br = nullptr; // null where the position codes no coeff_br (chroma LF)
    int base_cap = 0; // the level where coeff_base saturates (NUM_BASE_LEVELS + 1 or LF ...)
    int max_level = 0; // spec `maxLevel`
    bool is_last = false;
    bool use_tcq = false;

    // The rate of `coeff_base` and `coeff_br` for the coded part `coded` of a level
    // (`split_level(level, max_level, use_tcq).coded`, at least 1 when `is_last`). `q` is the
    // TCQ state bit.
    [[nodiscard]] Rate coded_rate(int const coded, int const q) const NY_PRE(
        coded >= 0 && coded <= max_level + 1 && q >= 0 && q < 2
    ) {
        int const b = coded < base_cap ? coded : base_cap;
        int32_t r = base[static_cast<size_t>(q)][static_cast<size_t>(is_last ? b - 1 : b)];
        if (coded >= base_cap && br != nullptr) {
            r += br[static_cast<size_t>(coded - base_cap)];
        }
        return {.value = r};
    }

    // The same for a level: the escape and the sign are separate (`escape_rate`, `sign_rate`).
    [[nodiscard]] Rate rate(int const level, int const q) const NY_PRE(
        level >= 0 && q >= 0 && q < 2
    ) {
        return coded_rate(split_level(level, max_level, use_tcq).coded, q);
    }
};

namespace detail {

// The `coeff_base` and `coeff_br` contexts of a luma coefficient of the 2D class outside the
// low-frequency region that is not the last: `base_ctx` and `br_ctx` of txb_context.hpp,
// written out here because a trellis asks for them per state and position, where a call to
// another file costs more than the sums. `rate_estimator_test` checks `coeff_rate`, which
// takes them from here, against the coefficient writer, which takes them from txb_context.cpp.
struct LevelContexts {
    int base;
    int br;
};

[[nodiscard]] inline LevelContexts luma_2d_contexts(
    std::span<uint8_t const> const levels,
    int const pos,
    int const bwl
) {
    auto const stride = static_cast<size_t>(levels_stride(bwl));
    std::span<uint8_t const> const at = levels.subspan(static_cast<size_t>(padded_idx(pos, bwl)));
    int const right = at[1];
    int const below = at[stride];
    int const diagonal = at[stride + 1];
    constexpr int near_cap = 3; // nz_mag: every term capped at 3
    int const stats = std::min(right, near_cap) + std::min(below, near_cap)
                      + std::min(diagonal, near_cap) + std::min<int>(at[2], near_cap)
                      + std::min<int>(at[2 * stride], near_cap);
    int const base = std::min((stats + 1) >> 1, 4);
    int const row = pos >> bwl;
    int const anti_diagonal = row + (pos - (row << bwl));
    int const br_sum = std::min(right, max_val_br_ctx) + std::min(below, max_val_br_ctx)
                       + std::min(diagonal, max_val_br_ctx);
    return {
        .base = anti_diagonal < 6 ? base : base + (anti_diagonal < 8 ? 5 : 10),
        .br = std::min((br_sum + 1) >> 1, 6),
    };
}

} // namespace detail

// `levels` is the right padded levels buffer of `txb_context.hpp`, holding the coded level
// (`split_level(...).coded`) of every coefficient coded before this one and 0 elsewhere.
// AV2 spec 8.3.2 (`coeff_base`, `coeff_base_eob`, `coeff_br`). Mirrors write_base and
// write_br. Inline: a trellis calls it per state and position, and a returned copy would be
// read back through memory.
[[nodiscard, gnu::always_inline]] inline LevelRates level_rates(
    CoeffRateContext const& ctx,
    std::span<uint8_t const> const levels,
    ScanPosition const at,
    int const pos
) NY_PRE(!ctx.use_fsc) NY_PRE(at.is_last || covers_right_padded(levels, pos, ctx.bwl)) {
    CoeffRateTables const& t = *ctx.tables;
    auto const txs = static_cast<size_t>(ctx.txs_ctx);
    int const row = pos >> ctx.bwl;
    bool const lf = lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane);
    bool const chroma = ctx.plane > 0;
    LevelRates lr;
    lr.base_cap = (lf ? lf_num_base_levels : num_base_levels) + 1;
    lr.max_level = coeff_max_level(lf, ctx.plane);
    lr.is_last = at.is_last;
    lr.use_tcq = ctx.use_tcq;
    auto const same = [&](uint16_t const* const row_ptr) {
        lr.base = {row_ptr, row_ptr};
    };
    if (!at.is_last && !chroma && !lf && ctx.cls == TxClass::Class2d) {
        detail::LevelContexts const c = detail::luma_2d_contexts(levels, pos, ctx.bwl);
        auto const& rows = t.base[txs][static_cast<size_t>(c.base)];
        lr.base = {rows[0].data(), rows[1].data()};
        lr.br = t.br[static_cast<size_t>(c.br)].data();
        return lr;
    }
    if (at.is_last) {
        auto const e = static_cast<size_t>(base_ctx_eob(ctx.bwl, ctx.height, at.scan_idx));
        if (chroma && lf) {
            same(t.base_lf_eob_uv[e].data());
        } else if (chroma) {
            same(t.base_eob_uv[e].data());
        } else if (lf) {
            same(t.base_lf_eob[txs][e].data());
        } else {
            same(t.base_eob[txs][e].data());
        }
    } else if (chroma && lf) {
        same(t.base_lf_uv
                 [static_cast<size_t>(base_ctx_lf_chroma(levels, pos, ctx.bwl, ctx.cls, ctx.plane))]
                     .data());
    } else if (chroma) {
        same(t.base_uv
                 [static_cast<size_t>(base_ctx_chroma(levels, pos, ctx.bwl, ctx.cls, ctx.plane))]
                     .data());
    } else if (lf) {
        auto const& rows =
            t.base_lf[txs][static_cast<size_t>(base_ctx_lf(levels, pos, ctx.bwl, ctx.cls))];
        lr.base = {rows[0].data(), rows[1].data()};
    } else {
        auto const& rows =
            t.base[txs][static_cast<size_t>(base_ctx(levels, pos, ctx.bwl, ctx.cls))];
        lr.base = {rows[0].data(), rows[1].data()};
    }
    // A low-frequency chroma coefficient has no `coeff_br`: its base reaches `maxLevel`.
    if (chroma && lf) {
        lr.br = nullptr;
    } else if (chroma) {
        lr.br = t.br_uv[static_cast<size_t>(br_ctx_chroma(levels, pos, ctx.bwl, ctx.cls))].data();
    } else if (lf) {
        lr.br = t.br_lf[static_cast<size_t>(br_ctx_lf(levels, pos, ctx.bwl, ctx.cls))].data();
    } else {
        lr.br = t.br[static_cast<size_t>(br_ctx(levels, pos, ctx.bwl, ctx.cls))].data();
    }
    return lr;
}

// The rate of the sign of a non-zero coefficient at raster position `pos` of the reverse scan:
// `dc_sign` for the luma DC (and the first row or column of a 1D class), else one bypass bit.
// `hidden` is the block's `isHidden`.
// Mirrors write_reverse_signs. Inline: a trellis asks per coefficient.
[[nodiscard]] inline Rate sign_rate(
    CoeffRateContext const& ctx,
    int const pos,
    bool const negative,
    bool const hidden
) {
    int const row = pos >> ctx.bwl;
    int const col = pos - (row << ctx.bwl);
    bool const dc_horz_vert =
        (ctx.cls == TxClass::Horiz && col == 0) || (ctx.cls == TxClass::Vert && row == 0);
    if (ctx.plane != 0 || (pos != 0 && !dc_horz_vert)) {
        return Rate::bits(1);
    }
    auto const& rows = ctx.tables->dc_sign[0][hidden ? 1 : 0];
    auto const sign_ctx = static_cast<size_t>(pos == 0 ? ctx.dc_sign_ctx : 0);
    return {.value = rows[sign_ctx][negative ? 1 : 0]};
}

// The rate of the Golomb escape `escape` predicted from `pred_level` (spec 5.20.7.28).
[[nodiscard]] constexpr Rate escape_rate(int const escape, int const pred_level) NY_PRE(
    escape >= 0 && pred_level >= 0
) {
    EscapeParams const p = escape_params(pred_level);
    int const q = escape >> p.m;
    if (q < p.c_max) {
        return Rate::bits(q + 1 + p.m);
    }
    int const k = p.m + 1;
    int const length = std::bit_width(static_cast<unsigned>(escape - (p.c_max << p.m) + (1 << k)));
    return Rate::bits(p.c_max + (2 * length) - 1 - k);
}

// The cost of `rate` in `rd_cost` units at the multiplier `rdmult`, rounded: what a trellis
// quantizer adds to a distortion term.
[[nodiscard]] constexpr int64_t rate_cost(int64_t const rdmult, int32_t const rate) {
    return ((int64_t{rate} * rdmult) + (int64_t{1} << (rate_shift - 1))) >> rate_shift;
}

// Bytes of the right padded levels buffer the contexts of the block read.
[[nodiscard]] inline size_t levels_extent(CoeffRateContext const& ctx) {
    return (static_cast<size_t>(ctx.height + tx_pad_bottom)
            * static_cast<size_t>(levels_stride(ctx.bwl)))
           + static_cast<size_t>(tx_pad_end);
}

// What a levels buffer holds for `level` at raster position `pos`: its coded part.
[[nodiscard]] inline uint8_t coded_level(
    int32_t const level,
    int const pos,
    CoeffRateContext const& ctx
) NY_PRE(level >= 0) {
    int const row = pos >> ctx.bwl;
    bool const lf = lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane);
    return static_cast<uint8_t>(
        split_level(level, coeff_max_level(lf, ctx.plane), ctx.use_tcq).coded
    );
}

// The coefficient rate of a transform block by element kind; the transform type syntax that
// sits between the end of block and the levels is not included.
struct CoeffRate {
    Rate all_zero;
    Rate eob; // eob_pt_*, eob_extra and its bits (bob for forward skip coding)
    Rate levels; // coeff_base*, coeff_br*
    Rate signs; // dc_sign, idtx_sign and the bypass sign bits
    Rate escapes; // the Golomb-Rice and Exp-Golomb bits of read_quant

    [[nodiscard]] Rate total() const {
        return all_zero + eob + levels + signs + escapes;
    }
};

// The rate of the coefficients syntax of `block` under the tables. Equal to the rate
// `CostCounter` gives `write_coefficients` with the CDFs the tables were refreshed from.
// `block` must be `is_codable`.
[[nodiscard]] CoeffRate coeff_rate(CoeffRateTables const& tables, CoeffBlock const& block) NY_PRE(
    coeff_rate_args_valid(block)
);

// The same with a context `coeff_rate_context` built for this block (or for one that differs
// only in its coefficients).
[[nodiscard]] CoeffRate coeff_rate(CoeffRateContext const& ctx, CoeffBlock const& block) NY_PRE(
    coeff_rate_args_valid(block)
) NY_PRE(ctx.tables != nullptr);

// The same for a caller that knows where the non-zero coefficients are (a quantizer does):
// `nz` must be `non_zero_range(block.coeffs, ctx.scan.scan)`. Saves a pass over the block.
//
// `level_map_rate` (Quant/level_map_rate.hpp, the dispatch table's entry) switches a block of
// the 2D class to the vector pass: the contexts of its whole level map at once, and the rates
// of its positions as table look-ups. The result is the same; the pass pays from a few
// coefficients up, so a caller passes it for blocks that have that many.
//
// `quantizer`, for a block with TCQ on that pass, is what a caller that walked the decoder's
// states already has: per raster position, bit 1 of the state before each coefficient below
// `nz.end` in scan order (the other positions hold anything). Empty: derived here.
[[nodiscard]] CoeffRate
coeff_rate(CoeffRateContext const& ctx, CoeffBlock const& block, NonZeroRange nz, LevelMapRateFn level_map_rate = nullptr, std::span<uint8_t const> quantizer = {}) NY_PRE(coeff_rate_args_valid(block)) NY_PRE(ctx.tables != nullptr) NY_PRE(
    nz.end >= 0 && nz.end <= ctx.seg_eob && nz.first >= 0 && nz.first <= nz.end
) NY_PRE(quantizer.empty() || std::cmp_equal(quantizer.size(), ctx.seg_eob));

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
