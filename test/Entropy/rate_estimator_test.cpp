// Rate estimator tests: the estimate against the bytes the real writers produce.
//
// Every stream below codes random legal syntax with the real writer (a `RangeEncoder` that
// adapts the CDFs) and estimates each item first, with a `CostCounter` on the CDFs as they are
// at the start of the item. The `CostCounter` trace is replayed symbol by symbol into a second
// range encoder and context, which must end with the same bytes and CDFs as the real writer,
// so the trace is the writer's symbol sequence. The replay measures each symbol's real cost
// (`tell_frac`) and its cost under the CDF as adapted within the item. That splits the gap of
// each element kind into adaptation within the item (adapted - estimate) and the range coder's
// arithmetic (real - adapted), and each part has a stated bound.
//
// Run with `--bench` for the coefficient rate micro-benchmark.

#include "Entropy/rate_estimator.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/level_map_rate.hpp"
#include "check.hpp"
#include "random_cdf.hpp"
#include "random_syntax.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace {

using nyav2::BlockSize;
using nyav2::CdfProb;
using nyav2::CodedSymbol;
using nyav2::CoeffBlock;
using nyav2::CoeffRate;
using nyav2::CoeffRateTables;
using nyav2::CostCounter;
using nyav2::FrameContext;
using nyav2::RangeEncoder;
using nyav2::Rate;
using nyav2::TxSize;
using nyav2::TxType;
using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

// ---------------------------------------------------------------------------------------------
// Symbol rates.

void check_prob_rate_table() {
    auto const& table = nyav2::prob_rate_table;
    CHECK(table[nyav2::scaled_prob_top] == 0);
    CHECK(table[2048] == 512);
    CHECK(table[1024] == 1024);
    CHECK(table[1] == 12 * 512);
    double worst = 0;
    for (int q = 1; q <= nyav2::scaled_prob_top; ++q) {
        double const exact = 512.0 * std::log2(4096.0 / q);
        worst = std::max(worst, std::abs(exact - table[static_cast<size_t>(q)]));
        if (q > 1) {
            CHECK(table[static_cast<size_t>(q)] <= table[static_cast<size_t>(q - 1)]);
        }
    }
    // Rounded to the nearest 1/512 bit (the integer log2 is good to 2^-20).
    CHECK(worst <= 0.5 + 1e-3);
}

// symbol_rate is -log2 of the share of the range the coder gives the symbol: the shares of all
// symbols of a CDF add up to the whole range.
void check_symbol_rates(uint32_t const seed) {
    Rng rng(seed);
    for (int i = 0; i < 20000; ++i) {
        int const n = 2 + below(rng, 15);
        std::vector<CdfProb> const cdf = random_cdf(rng, n);
        std::array<uint16_t, 16> rates{};
        nyav2::symbol_rates(cdf, n, rates);
        int share_sum = 0;
        double probability = 0;
        for (int s = 0; s < n; ++s) {
            int const share = nyav2::scaled_icdf(cdf, s - 1, n) - nyav2::scaled_icdf(cdf, s, n);
            CHECK(share >= 1);
            share_sum += share;
            Rate const r = nyav2::symbol_rate(cdf, s, n);
            CHECK(std::cmp_equal(r.value, rates[static_cast<size_t>(s)]));
            probability += std::exp2(-r.as_bits());
        }
        CHECK(share_sum == nyav2::scaled_prob_top);
        CHECK(std::abs(probability - 1.0) < 0.01);
    }
}

// ---------------------------------------------------------------------------------------------
// Element kinds, by the FrameContext member a symbol's CDF lies in.

enum class Kind : uint8_t {
    Partition,
    SegmentId,
    IntrabcFlag,
    LoopFilterFlags, // use_gdf, cdef_idx, ccso_blk
    DeltaQ,
    LumaMode, // y_mode_set, y_mode_idx, y_mode_offset
    Dpcm,
    FscMode,
    Mrl,
    ChromaMode, // uv_mode, is_cfl
    Cfl, // cfl_mhccp, cfl_index, cfl_mh_dir, alpha signs and magnitudes
    PaletteInfo, // has_palette_y, palette_size_y_minus_2
    Dip,
    PaletteTokens, // identity_row_y, palette_color_idx_y
    TxSize,
    TxType,
    Cctx,
    AllZero,
    Eob,
    Levels, // coeff_base*, coeff_br*
    Signs, // dc_sign, idtx_sign
    Bypass, // every bypass bit: literals, bypass signs, escapes
    Count,
};

constexpr std::array<std::string_view, static_cast<size_t>(Kind::Count)> kind_names{
    "partition", "segment id",     "use_intrabc", "loop filter flags", "delta q", "luma mode",
    "dpcm",      "fsc_mode",       "mrl",         "chroma mode",       "cfl",     "palette info",
    "dip",       "palette tokens", "tx size",     "tx type",           "cctx",    "all_zero",
    "eob",       "levels",         "signs",       "bypass bits",
};

constexpr size_t frame_context_slots = sizeof(FrameContext) / sizeof(CdfProb);

class KindMap {
  public:
    KindMap() {
        kinds_.fill(Kind::Count);
        FrameContext const fc{};
        auto const mark = [&](auto const& member, Kind const kind) {
            size_t const first = slot(fc, reinterpret_cast<CdfProb const*>(&member));
            for (size_t i = 0; i < sizeof(member) / sizeof(CdfProb); ++i) {
                kinds_[first + i] = kind;
            }
        };
        mark(fc.do_split_cdf, Kind::Partition);
        mark(fc.do_square_split_cdf, Kind::Partition);
        mark(fc.rect_type_cdf, Kind::Partition);
        mark(fc.do_ext_partition_cdf, Kind::Partition);
        mark(fc.do_uneven_4way_partition_cdf, Kind::Partition);
        mark(fc.seg, Kind::SegmentId);
        mark(fc.intrabc_cdf, Kind::IntrabcFlag);
        mark(fc.gdf_cdf, Kind::LoopFilterFlags);
        mark(fc.cdef_strength_index0_cdf, Kind::LoopFilterFlags);
        mark(fc.cdef_cdf, Kind::LoopFilterFlags);
        mark(fc.ccso_cdf, Kind::LoopFilterFlags);
        mark(fc.delta_q_cdf, Kind::DeltaQ);
        mark(fc.y_mode_set_cdf, Kind::LumaMode);
        mark(fc.y_mode_idx_cdf, Kind::LumaMode);
        mark(fc.y_mode_idx_offset_cdf, Kind::LumaMode);
        mark(fc.dpcm_cdf, Kind::Dpcm);
        mark(fc.dpcm_vert_horz_cdf, Kind::Dpcm);
        mark(fc.dpcm_uv_cdf, Kind::Dpcm);
        mark(fc.dpcm_uv_vert_horz_cdf, Kind::Dpcm);
        mark(fc.fsc_mode_cdf, Kind::FscMode);
        mark(fc.mrl_index_cdf, Kind::Mrl);
        mark(fc.multi_line_mrl_cdf, Kind::Mrl);
        mark(fc.uv_mode_cdf, Kind::ChromaMode);
        mark(fc.cfl_cdf, Kind::ChromaMode);
        mark(fc.cfl_mhccp_cdf, Kind::Cfl);
        mark(fc.cfl_index_cdf, Kind::Cfl);
        mark(fc.filter_dir_cdf, Kind::Cfl);
        mark(fc.cfl_sign_cdf, Kind::Cfl);
        mark(fc.cfl_alpha_cdf, Kind::Cfl);
        mark(fc.palette_y_mode_cdf, Kind::PaletteInfo);
        mark(fc.palette_y_size_cdf, Kind::PaletteInfo);
        mark(fc.intra_dip_cdf, Kind::Dip);
        mark(fc.intra_dip_mode_n6_cdf, Kind::Dip);
        mark(fc.identity_row_cdf_y, Kind::PaletteTokens);
        mark(fc.palette_y_color_index_cdf, Kind::PaletteTokens);
        mark(fc.txfm_do_partition_cdf, Kind::TxSize);
        mark(fc.txfm_2or3_way_partition_type_cdf, Kind::TxSize);
        mark(fc.txfm_4way_partition_type_cdf, Kind::TxSize);
        mark(fc.lossless_tx_size_cdf, Kind::TxSize);
        mark(fc.intra_ext_tx_cdf, Kind::TxType);
        mark(fc.inter_ext_tx_cdf, Kind::TxType);
        mark(fc.inter_tx_type_set, Kind::TxType);
        mark(fc.inter_tx_type_idx, Kind::TxType);
        mark(fc.inter_tx_type_offset_1, Kind::TxType);
        mark(fc.inter_tx_type_offset_2, Kind::TxType);
        mark(fc.tx_ext_32_cdf, Kind::TxType);
        mark(fc.intra_ext_tx_short_side_cdf, Kind::TxType);
        mark(fc.inter_ext_tx_short_side_cdf, Kind::TxType);
        mark(fc.lossless_inter_tx_type_cdf, Kind::TxType);
        mark(fc.stx_cdf, Kind::TxType);
        mark(fc.most_probable_stx_set_cdf, Kind::TxType);
        mark(fc.most_probable_stx_set_cdf_adst_adst, Kind::TxType);
        mark(fc.cctx_type_cdf, Kind::Cctx);
        mark(fc.txb_skip_cdf, Kind::AllZero);
        mark(fc.v_txb_skip_cdf, Kind::AllZero);
        mark(fc.eob_extra_cdf, Kind::Eob);
        mark(fc.eob_flag_cdf16, Kind::Eob);
        mark(fc.eob_flag_cdf32, Kind::Eob);
        mark(fc.eob_flag_cdf64, Kind::Eob);
        mark(fc.eob_flag_cdf128, Kind::Eob);
        mark(fc.eob_flag_cdf256, Kind::Eob);
        mark(fc.eob_flag_cdf512, Kind::Eob);
        mark(fc.eob_flag_cdf1024, Kind::Eob);
        mark(fc.coeff_base_lf_cdf, Kind::Levels);
        mark(fc.coeff_base_lf_eob_cdf, Kind::Levels);
        mark(fc.coeff_base_cdf, Kind::Levels);
        mark(fc.coeff_base_eob_cdf, Kind::Levels);
        mark(fc.coeff_br_lf_cdf, Kind::Levels);
        mark(fc.coeff_br_cdf, Kind::Levels);
        mark(fc.coeff_base_lf_uv_cdf, Kind::Levels);
        mark(fc.coeff_base_lf_eob_uv_cdf, Kind::Levels);
        mark(fc.coeff_base_uv_cdf, Kind::Levels);
        mark(fc.coeff_base_eob_uv_cdf, Kind::Levels);
        mark(fc.coeff_br_uv_cdf, Kind::Levels);
        mark(fc.coeff_base_cdf_idtx, Kind::Levels);
        mark(fc.coeff_br_cdf_idtx, Kind::Levels);
        mark(fc.coeff_base_bob_cdf, Kind::Levels);
        mark(fc.coeff_base_ph_cdf, Kind::Levels);
        mark(fc.dc_sign_cdf, Kind::Signs);
        mark(fc.idtx_sign_cdf, Kind::Signs);
    }

    static size_t slot(FrameContext const& fc, CdfProb const* const p) {
        auto const offset = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(&fc);
        return offset / sizeof(CdfProb);
    }

    [[nodiscard]] Kind kind(size_t const slot_index) const {
        return kinds_[slot_index];
    }

  private:
    std::array<Kind, frame_context_slots> kinds_{};
};

KindMap const& kind_map() {
    static KindMap const map;
    return map;
}

bool is_coefficient_kind(Kind const k) {
    return k == Kind::AllZero || k == Kind::Eob || k == Kind::Levels || k == Kind::Signs;
}

// ---------------------------------------------------------------------------------------------
// The measuring harness.

struct KindStats {
    int64_t symbols = 0;
    int64_t estimate = 0; // 1/512 bit, CDFs at the start of the item
    int64_t adapted = 0; // 1/512 bit, CDFs as adapted within the item
    int64_t real_q16 = 0; // 1/65536 bit, measured
};

double bits(int64_t const rate) {
    return static_cast<double>(rate) / nyav2::rate_per_bit;
}

double bits_q16(int64_t const q16) {
    return static_cast<double>(q16) / 65536.0;
}

CdfProb* slots(FrameContext& fc) {
    return reinterpret_cast<CdfProb*>(&fc);
}

CdfProb const* slots(FrameContext const& fc) {
    return reinterpret_cast<CdfProb const*>(&fc);
}

// The stated arithmetic bound, in bits per coded symbol. Above an estimate made with the CDFs as
// adapted within the item, the range coder's real cost differs by its arithmetic only: the
// 1/512 bit table and the coder's rounding of the range.
constexpr double arithmetic_bound = 0.002;

FrameContext default_context(int const base_qindex) {
    FrameContext fc{};
    nyav2::init_default(fc, base_qindex, false);
    return fc;
}

class Harness {
  public:
    explicit Harness(int const base_qindex)
        : fc_(default_context(base_qindex))
        , replay_fc_(fc_) {}

    struct Estimates {
        Rate frozen;
        Rate within_item;
    };

    // Estimates one item both ways and writes it. `write(encoder, fc)` writes it with any
    // encoder. The adapting counter must leave the CDFs as it found them.
    template<class Write>
    Estimates item(Write&& write) {
        before_ = fc_;
        trace_.clear();
        within_trace_.clear();
        Estimates e;
        {
            CostCounter counter(nyav2::Adaptation::Frozen, &trace_);
            write(counter, fc_);
            e.frozen = counter.rate();
        }
        {
            CostCounter counter(nyav2::Adaptation::WithinItem, &within_trace_);
            write(counter, fc_);
            e.within_item = counter.rate();
        }
        CHECK(std::memcmp(&fc_, &before_, sizeof(FrameContext)) == 0);
        CHECK(within_trace_.size() == trace_.size());
        write(real_, fc_);
        replay();
        estimate_ += e.frozen.value;
        within_estimate_ += e.within_item.value;
        ++items_;
        return e;
    }

    // Ends the stream: the replay must equal the real writer, and the stream's bytes must be
    // within the arithmetic bound of the within-item estimate (plus the final flush, at most
    // 16 bits).
    void finish(std::string_view const name) {
        std::vector<uint8_t> const bytes = real_.finish();
        CHECK(bytes == replay_.finish());
        CHECK(std::memcmp(&fc_, &replay_fc_, sizeof(FrameContext)) == 0);
        double const real_bits = static_cast<double>(bytes.size()) * 8;
        double const frozen = bits(estimate_);
        double const within_item = bits(within_estimate_);
        double const allowed = (arithmetic_bound * symbols_) + 16;
        CHECK(std::abs(real_bits - within_item) <= allowed);
        std::println(
            "{:>16}: {:6} items, {:12.0f} bits; frozen estimate {:+8.3f}%, within item {:+8.3f}% "
            "({:+.0f} bits, bound {:.0f})",
            name,
            items_,
            real_bits,
            100 * (real_bits - frozen) / real_bits,
            100 * (real_bits - within_item) / real_bits,
            real_bits - within_item,
            allowed
        );
    }

    [[nodiscard]] FrameContext& fc() {
        return fc_;
    }

    [[nodiscard]] FrameContext const& before() const {
        return before_;
    }

    [[nodiscard]] std::vector<CodedSymbol> const& trace() const {
        return trace_;
    }

    static std::array<KindStats, static_cast<size_t>(Kind::Count)>& stats() {
        static std::array<KindStats, static_cast<size_t>(Kind::Count)> all{};
        return all;
    }

  private:
    // Codes the frozen trace into the replay encoder and context. The within-item trace must be
    // the same symbols, each costed with the CDF as the replay has adapted it.
    void replay() {
        symbols_ += static_cast<double>(trace_.size());
        for (size_t i = 0; i < trace_.size(); ++i) {
            CodedSymbol const& s = trace_[i];
            CodedSymbol const& w = within_trace_[i];
            CHECK(w.value == s.value);
            CHECK(w.bits == s.bits);
            CHECK(w.nsymbs == s.nsymbs);
            uint64_t const start = replay_.tell_frac();
            if (s.cdf == nullptr) {
                replay_.encode_literal(s.value, s.bits);
                auto const real = static_cast<int64_t>(replay_.tell_frac() - start);
                // A bypass bit costs exactly one bit.
                CHECK(real == int64_t{s.bits} << 16);
                KindStats& k = stats()[static_cast<size_t>(Kind::Bypass)];
                k.symbols += s.bits;
                k.estimate += s.rate.value;
                k.adapted += s.rate.value;
                k.real_q16 += real;
                continue;
            }
            size_t const slot = KindMap::slot(fc_, s.cdf);
            Kind const kind = kind_map().kind(slot);
            CHECK(kind != Kind::Count);
            std::span<CdfProb> const cdf(slots(replay_fc_) + slot, nyav2::cdf_size(s.nsymbs));
            Rate const adapted = nyav2::symbol_rate(cdf, static_cast<int>(s.value), s.nsymbs);
            CHECK(w.rate == adapted);
            replay_.encode_symbol(static_cast<int>(s.value), cdf, s.nsymbs);
            KindStats& k = stats()[static_cast<size_t>(kind)];
            ++k.symbols;
            k.estimate += s.rate.value;
            k.adapted += adapted.value;
            k.real_q16 += static_cast<int64_t>(replay_.tell_frac() - start);
        }
    }

    FrameContext fc_{};
    FrameContext replay_fc_{};
    FrameContext before_{};
    RangeEncoder real_;
    RangeEncoder replay_;
    std::vector<CodedSymbol> trace_;
    std::vector<CodedSymbol> within_trace_;
    int64_t estimate_ = 0;
    int64_t within_estimate_ = 0;
    int items_ = 0;
    double symbols_ = 0;
};

// ---------------------------------------------------------------------------------------------
// Coefficient blocks.

struct CoeffCase {
    TxSize tx_size = TxSize::Tx4x4;
    TxType tx_type = TxType::DctDct;
    int plane = 0;
    BlockSize plane_bsize = BlockSize::Block4x4;
    nyav2::CoeffCodingFlags flags;
    bool eob_u_nonzero = false;
    std::array<uint8_t, 16> above{};
    std::array<uint8_t, 16> left{};
    std::vector<int32_t> coeffs;

    [[nodiscard]] CoeffBlock view() const {
        return {
            .coeffs = coeffs,
            .tx_size = tx_size,
            .tx_type = tx_type,
            .plane = plane,
            .plane_bsize = plane_bsize,
            .neighbours =
                {
                    .above = std::span<uint8_t const>{above}.first(
                        static_cast<size_t>(nyav2::tx_width_unit(tx_size))
                    ),
                    .left = std::span<uint8_t const>{left}.first(
                        static_cast<size_t>(nyav2::tx_height_unit(tx_size))
                    ),
                },
            .eob_u_nonzero = eob_u_nonzero,
            .flags = flags,
        };
    }
};

int random_level(Rng& rng) {
    int const r = below(rng, 100);
    if (r < 55) {
        return 1 + below(rng, 2);
    }
    if (r < 80) {
        return 3 + below(rng, 6);
    }
    if (r < 95) {
        return 9 + below(rng, 60);
    }
    if (r < 99) {
        return 70 + below(rng, 3000);
    }
    return 1 + below(rng, nyav2::max_coeff_level);
}

uint8_t random_context_byte(Rng& rng) {
    switch (below(rng, 4)) {
    case 0:
        return 0;
    case 1:
        return static_cast<uint8_t>(below(rng, 8));
    case 2:
        return static_cast<uint8_t>(below(rng, 8) | ((1 + below(rng, 2)) << 3));
    default:
        return static_cast<uint8_t>(below(rng, 3) << 3);
    }
}

// Fills the coefficients in one of several shapes, then makes the block codable (an intra luma
// block whose only coefficient is the first is DCT_DCT; a hidden DC parity matches).
void fill_coeffs(Rng& rng, CoeffCase& b, int const shape) {
    int const area = nyav2::txb_width(b.tx_size) * nyav2::txb_height(b.tx_size);
    auto const n = static_cast<size_t>(area);
    b.coeffs.assign(n, 0);
    auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    auto const set = [&](size_t const c) {
        int const level = random_level(rng);
        b.coeffs[static_cast<size_t>(scan[c])] = coin(rng) ? -level : level;
    };
    switch (shape) {
    case 0: // sparse
        for (int k = 1 + below(rng, 4); k > 0; --k) {
            set(rng() % std::min<size_t>(n, 1 + (rng() % n)));
        }
        break;
    case 1: // dense
        for (size_t c = 0; c < n; ++c) {
            set(c);
        }
        break;
    case 2: { // decaying along the scan, as quantized residuals are
        size_t const eob = 1 + (rng() % n);
        for (size_t c = 0; c < eob; ++c) {
            if (rng() % (1 + (c * 4 / eob)) == 0) {
                set(c);
            }
        }
        set(eob - 1);
        break;
    }
    case 3: // the first scan positions only
        for (size_t c = 0; c < std::min<size_t>(n, 1 + (rng() % 16)); ++c) {
            if (rng() % 4 != 0) {
                set(c);
            }
        }
        break;
    case 4: // a single coefficient
        set(rng() % std::min<size_t>(n, 1 + (rng() % 8)));
        break;
    default: // all zero
        break;
    }
    CoeffBlock const view = b.view();
    nyav2::NonZeroRange const nz = nyav2::non_zero_range(view.coeffs, scan);
    if (b.plane == 0 && !b.flags.is_inter && !b.flags.fsc_mode && b.tx_type != TxType::DctDct
        && nz.end == 1) {
        b.coeffs[static_cast<size_t>(scan[1])] = 1;
    }
    int const eob = nyav2::non_zero_range(b.view().coeffs, scan).end;
    nyav2::HiddenParity const hidden = nyav2::hidden_parity(b.view(), scan, eob);
    int32_t& dc = b.coeffs[0];
    if (hidden.is_hidden && (std::abs(dc) & 1) != hidden.sum_parity) {
        int32_t const level = std::abs(dc);
        int32_t const fixed = level <= 1 ? level + 1 : level - 1;
        dc = dc < 0 ? -fixed : fixed;
    }
}

CoeffCase random_coeff_case(Rng& rng, std::optional<TxSize> const size = std::nullopt) {
    CoeffCase b;
    b.tx_size =
        size.value_or(static_cast<TxSize>(below(rng, static_cast<int>(nyav2::tx_size_count))));
    b.plane = below(rng, 3);
    b.plane_bsize = static_cast<BlockSize>(below(rng, static_cast<int>(nyav2::block_size_count)));
    b.flags.is_inter = coin(rng);
    b.flags.enable_fsc = coin(rng, 70);
    b.flags.fsc_mode = b.flags.enable_fsc && !b.flags.is_inter && b.plane == 0 && coin(rng, 25);
    b.flags.lossless = b.tx_size == TxSize::Tx4x4 && coin(rng, 25);
    if (!b.flags.lossless) {
        int const q = below(rng, 3);
        b.flags.allow_tcq = q == 0;
        b.flags.allow_parity_hiding = q == 1;
    }
    bool const has_64 = nyav2::tx_width(b.tx_size) == 64 || nyav2::tx_height(b.tx_size) == 64;
    if (b.flags.fsc_mode || (coin(rng, 15) && !has_64)) {
        b.tx_type = TxType::Idtx;
    } else if (has_64) {
        b.tx_type = TxType::DctDct;
    } else {
        b.tx_type = static_cast<TxType>(below(rng, static_cast<int>(nyav2::tx_type_count)));
    }
    b.eob_u_nonzero = coin(rng);
    for (uint8_t& v : b.above) {
        v = random_context_byte(rng);
    }
    for (uint8_t& v : b.left) {
        v = random_context_byte(rng);
    }
    fill_coeffs(rng, b, below(rng, 6));
    return b;
}

void write_coeffs(auto& enc, FrameContext& fc, CoeffBlock const& block) {
    int const eob = nyav2::coded_eob(block);
    nyav2::write_all_zero_and_eob(enc, fc, block, eob);
    if (eob > 0) {
        static_cast<void>(nyav2::write_coeff_levels(enc, fc, block, eob));
    }
}

struct CoeffCoverage {
    std::array<int, 7> multisize{};
    std::array<int, 3> cls{};
    std::array<int, 3> plane{};
    int all_zero = 0;
    int fsc = 0;
    int hidden = 0;
    int tcq = 0;
    int eob_literal = 0;
    int escape_rice = 0;
    int escape_exp_golomb = 0;
    int lossless = 0;
};

void count(CoeffCoverage& cov, CoeffCase const& b, CoeffRate const& r) {
    CoeffBlock const view = b.view();
    auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    nyav2::NonZeroRange const nz = nyav2::non_zero_range(view.coeffs, scan);
    ++cov.plane[static_cast<size_t>(b.plane)];
    if (nz.end == 0) {
        ++cov.all_zero;
        return;
    }
    ++cov.multisize[static_cast<size_t>(nyav2::eob_multisize(b.tx_size))];
    ++cov.cls[static_cast<size_t>(nyav2::tx_class(b.tx_type))];
    cov.fsc += static_cast<int>(nyav2::uses_fsc(view));
    cov.tcq += static_cast<int>(nyav2::uses_tcq(view) && !nyav2::uses_fsc(view));
    cov.lossless += static_cast<int>(b.flags.lossless);
    int const eob = nyav2::coded_eob(view);
    int const ms = nyav2::eob_multisize(b.tx_size);
    cov.eob_literal += static_cast<int>(
        ms >= 4 && nyav2::eob_pos_token(eob) - 1 >= nyav2::eob_pt_index_count - 1
    );
    if (!nyav2::uses_fsc(view)) {
        cov.hidden += static_cast<int>(nyav2::hidden_parity(view, scan, nz.end).is_hidden);
    }
    for (int32_t const c : b.coeffs) {
        int const level = std::abs(c);
        cov.escape_rice += static_cast<int>(level > 8 && level < 40);
        cov.escape_exp_golomb += static_cast<int>(level > 200);
    }
    static_cast<void>(r);
}

void check_coefficient_coverage(CoeffCoverage const& cov) {
    for (int const n : cov.multisize) {
        CHECK(n > 0);
    }
    for (int const n : cov.cls) {
        CHECK(n > 0);
    }
    for (int const n : cov.plane) {
        CHECK(n > 0);
    }
    CHECK(cov.all_zero > 0);
    CHECK(cov.fsc > 0);
    CHECK(cov.hidden > 0);
    CHECK(cov.tcq > 0);
    CHECK(cov.eob_literal > 0);
    CHECK(cov.escape_rice > 0);
    CHECK(cov.escape_exp_golomb > 0);
    CHECK(cov.lossless > 0);
}

// The number of coefficient CDFs the last item coded with whose probabilities it changed.
int changed_coefficient_cdfs(Harness& h) {
    std::set<CdfProb const*> seen;
    int changed = 0;
    for (CodedSymbol const& s : h.trace()) {
        if (s.cdf == nullptr || !seen.insert(s.cdf).second) {
            continue;
        }
        // `s.cdf` points into the live context; `before` is its copy from before the item.
        size_t const at = KindMap::slot(h.fc(), s.cdf);
        if (!is_coefficient_kind(kind_map().kind(at))) {
            continue;
        }
        changed +=
            static_cast<int>(!std::equal(s.cdf, s.cdf + s.nsymbs - 1, slots(h.before()) + at));
    }
    return changed;
}

// The fast coefficient rate equals the writer's rate through a CostCounter, for every block,
// with tables refreshed after each block the real writer adapted the CDFs with; and refresh
// rebuilds exactly the rows of the CDFs that changed.
void check_coefficient_stream(int const seed, int const base_qindex, int const blocks) {
    Rng rng(static_cast<uint32_t>(seed));
    Harness h(base_qindex);
    CoeffRateTables tables;
    CoeffCoverage cov;
    CHECK(tables.refresh(h.fc()) == 856);
    CHECK(tables.refresh(h.fc()) == 0);
    int mismatches = 0;
    for (int i = 0; i < blocks; ++i) {
        CoeffCase const b = random_coeff_case(rng);
        CoeffBlock const view = b.view();
        CHECK(nyav2::is_codable(view));
        CoeffRate const fast = nyav2::coeff_rate(tables, view);
        // The rate from the contexts of the whole level map (scalar and the machine's kernel)
        // is the same.
        nyav2::CoeffRateContext const context = nyav2::coeff_rate_context(tables, view);
        nyav2::NonZeroRange const range = nyav2::non_zero_range(view.coeffs, context.scan.scan);
        for (nyav2::LevelMapRateFn const kernel : {
                 nyav2::LevelMapRateFn{nyav2::level_map_rate},
                 nyav2::select_kernel_table().level_map_rate,
             }) {
            CoeffRate const mapped = nyav2::coeff_rate(context, view, range, kernel);
            bool const same = mapped.eob == fast.eob && mapped.levels == fast.levels
                              && mapped.signs == fast.signs && mapped.escapes == fast.escapes;
            CHECK(same);
            if (!same && mismatches++ < 10) {
                std::println(
                    stderr,
                    "block {}: level map rate differs from the progressive map",
                    i
                );
            }
        }
        Rate const counted = h.item([&](auto& enc, FrameContext& fc) {
                                  write_coeffs(enc, fc, view);
                              }).frozen;
        if (fast.total() != counted && mismatches++ < 10) {
            std::println(
                stderr,
                "block {}: fast {} counted {} (size {}, type {}, plane {})",
                i,
                fast.total().value,
                counted.value,
                static_cast<int>(b.tx_size),
                static_cast<int>(b.tx_type),
                b.plane
            );
        }
        CHECK(tables.refresh(h.fc()) == changed_coefficient_cdfs(h));
        count(cov, b, fast);
    }
    CHECK(mismatches == 0);
    check_coefficient_coverage(cov);
    h.finish("coefficients");
}

// The range of the coefficients that are not zero, read in raster order with both directions
// of the scan, is the one a walk of the scan finds: every size and type, from the empty block
// to a full one.
void check_non_zero_range(uint32_t const seed) {
    std::mt19937 rng(seed);
    std::array<int32_t, 1024> coeffs{};
    for (size_t size_index = 0; size_index < nyav2::tx_size_count; ++size_index) {
        auto const size = static_cast<TxSize>(size_index);
        auto const count = static_cast<size_t>(nyav2::txb_width(size))
                           * static_cast<size_t>(nyav2::txb_height(size));
        std::span<int32_t> const block = std::span{coeffs}.first(count);
        for (size_t type_index = 0; type_index < nyav2::tx_type_count; ++type_index) {
            nyav2::ScanOrder const scan =
                nyav2::scan_order(size, static_cast<TxType>(type_index));
            for (int trial = 0; trial < 40; ++trial) {
                // None, one, a few, or about one in `sparsity`.
                std::ranges::fill(block, 0);
                int const sparsity = 1 + below(rng, 64);
                for (size_t i = 0; i < count; ++i) {
                    if (trial >= 4 && below(rng, sparsity) == 0) {
                        block[i] = below(rng, 2) == 0 ? -1 - below(rng, 9) : 1 + below(rng, 9);
                    }
                }
                for (int placed = 0; placed < trial && trial < 4; ++placed) {
                    block[static_cast<size_t>(below(rng, static_cast<int>(count)))] = 1 << 20;
                }
                nyav2::NonZeroRange const want = nyav2::non_zero_range(block, scan.scan);
                nyav2::NonZeroRange const got = nyav2::non_zero_range(block, scan);
                CHECK(got.first == want.first);
                CHECK(got.end == want.end);
            }
        }
    }
}

// The trellis pieces add up to the block rate: a block costed position by position with
// level_rates, sign_rate, escape_rate and eob_rate equals coeff_rate.
void check_trellis_pieces(uint32_t const seed) {
    Rng rng(seed);
    FrameContext fc{};
    nyav2::init_default(fc, 120, false);
    CoeffRateTables tables;
    static_cast<void>(tables.refresh(fc));
    int checked = 0;
    for (int i = 0; i < 20000; ++i) {
        CoeffCase const b = random_coeff_case(rng);
        CoeffBlock const view = b.view();
        nyav2::CoeffRateContext const ctx = nyav2::coeff_rate_context(tables, view);
        if (ctx.use_fsc) {
            continue;
        }
        auto const scan = ctx.scan.scan;
        int const eob = nyav2::non_zero_range(view.coeffs, scan).end;
        if (eob == 0) {
            continue;
        }
        nyav2::HiddenParity const hidden = nyav2::hidden_parity(view, scan, eob);
        if (hidden.is_hidden) {
            continue;
        }
        std::array<uint8_t, nyav2::tx_pad_2d> levels{};
        int32_t total = ctx.all_zero[0] + nyav2::eob_rate(ctx, eob).value;
        int tcq_state = 0;
        int avg = 0;
        for (int c = eob - 1; c >= 0; --c) {
            int const pos = scan[static_cast<size_t>(c)];
            int32_t const coeff = b.coeffs[static_cast<size_t>(pos)];
            int const level = std::abs(coeff);
            nyav2::LevelRates const lr =
                nyav2::level_rates(ctx, levels, {.scan_idx = c, .is_last = c == eob - 1}, pos);
            total += lr.rate(level, (tcq_state >> 1) & 1).value;
            nyav2::SplitLevel const split =
                nyav2::split_level(level, lr.max_level, ctx.use_tcq);
            if (ctx.use_tcq) {
                tcq_state = nyav2::next_tcq_state(tcq_state, split.coded);
            }
            levels[static_cast<size_t>(nyav2::padded_idx(pos, ctx.bwl))] =
                static_cast<uint8_t>(split.coded);
            if (coeff != 0) {
                total += nyav2::sign_rate(ctx, pos, coeff < 0, false).value;
                if (split.escape >= 0) {
                    total += nyav2::escape_rate(split.escape, avg).value;
                    avg = (split.escape + avg) >> 1;
                }
            }
        }
        CHECK(total == nyav2::coeff_rate(ctx, view).total().value);
        ++checked;
    }
    CHECK(checked > 5000);
}

// ---------------------------------------------------------------------------------------------
// The other writers.

// ---------------------------------------------------------------------------------------------
// Micro-benchmark (`--bench`): the rate of luma DCT blocks whose levels decay along the scan, as
// quantized residuals do, by three methods: coeff_rate on the tables; the writer through a
// CostCounter; and what an exact rate model does, the real writer on a copy of the context.

// A block of `size` whose coefficients decay along the scan; about `density` of the positions
// before the end of block are non-zero.
CoeffCase decaying_block(Rng& rng, TxSize const size) {
    CoeffCase b;
    b.tx_size = size;
    b.tx_type = TxType::DctDct;
    b.plane_bsize = BlockSize::Block32x32;
    b.flags.allow_parity_hiding = true;
    int const area = nyav2::txb_width(size) * nyav2::txb_height(size);
    auto const n = static_cast<size_t>(area);
    b.coeffs.assign(n, 0);
    auto const scan = nyav2::scan_order(size, b.tx_type).scan;
    size_t const eob = std::max<size_t>(1, (n / 2) + (rng() % (n / 2)));
    for (size_t c = 0; c < eob; ++c) {
        double const decay = 1.0 - (static_cast<double>(c) / static_cast<double>(eob));
        int const top = 1 + static_cast<int>(12.0 * decay * decay);
        int const level = below(rng, 3) == 0 ? 0 : 1 + below(rng, top);
        b.coeffs[static_cast<size_t>(scan[c])] = coin(rng) ? -level : level;
    }
    b.coeffs[static_cast<size_t>(scan[eob - 1])] = 1;
    int const end = nyav2::non_zero_range(b.view().coeffs, scan).end;
    nyav2::HiddenParity const hidden = nyav2::hidden_parity(b.view(), scan, end);
    int32_t& dc = b.coeffs[0];
    if (hidden.is_hidden && (std::abs(dc) & 1) != hidden.sum_parity) {
        dc = dc < 0 ? dc - 1 : dc + 1;
    }
    return b;
}

template<class F>
double nanoseconds_per_call(int const calls, F&& f) {
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        f(i);
    }
    auto const stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(stop - start).count() / calls;
}

void benchmark(uint32_t const seed) {
    Rng rng(seed);
    FrameContext fc{};
    nyav2::init_default(fc, 120, false);
    CoeffRateTables tables;
    static_cast<void>(tables.refresh(fc));
    std::println("coefficient rate, ns per block (per coded position):");
    std::println(
        "{:>8} {:>18} {:>18} {:>18} {:>18} {:>18}",
        "size",
        "coeff_rate",
        "context, eob known",
        "CostCounter",
        "within item",
        "RangeEncoder+copy"
    );
    for (TxSize const size : {TxSize::Tx4x4, TxSize::Tx8x8, TxSize::Tx16x16, TxSize::Tx32x32}) {
        std::vector<CoeffCase> blocks;
        int64_t positions = 0;
        for (int i = 0; i < 256; ++i) {
            blocks.push_back(decaying_block(rng, size));
            positions += nyav2::coded_eob(blocks.back().view());
        }
        double const per_block_positions = static_cast<double>(positions) / 256.0;
        int const calls = 200000 / (1 << ((2 * nyav2::tx_width_log2(size)) - 4));
        int64_t sink = 0;
        double const fast = nanoseconds_per_call(calls, [&](int const i) {
            sink += nyav2::coeff_rate(tables, blocks[static_cast<size_t>(i) & 255U].view())
                        .total()
                        .value;
        });
        // A quantizer knows its end of block and keeps the context while it tries levels.
        std::vector<nyav2::CoeffRateContext> contexts;
        std::vector<nyav2::NonZeroRange> ranges;
        for (CoeffCase const& b : blocks) {
            contexts.push_back(nyav2::coeff_rate_context(tables, b.view()));
            ranges.push_back(nyav2::non_zero_range(b.view().coeffs, contexts.back().scan.scan));
        }
        double const known = nanoseconds_per_call(calls, [&](int const i) {
            auto const k = static_cast<size_t>(i) & 255U;
            sink += nyav2::coeff_rate(contexts[k], blocks[k].view(), ranges[k]).total().value;
        });
        double const counted = nanoseconds_per_call(calls, [&](int const i) {
            CostCounter counter;
            write_coeffs(counter, fc, blocks[static_cast<size_t>(i) & 255U].view());
            sink += counter.rate().value;
        });
        double const within_item = nanoseconds_per_call(calls, [&](int const i) {
            CostCounter counter(nyav2::Adaptation::WithinItem);
            write_coeffs(counter, fc, blocks[static_cast<size_t>(i) & 255U].view());
            sink += counter.rate().value;
        });
        double const exact = nanoseconds_per_call(calls, [&](int const i) {
            FrameContext copy = fc;
            RangeEncoder enc;
            write_coeffs(enc, copy, blocks[static_cast<size_t>(i) & 255U].view());
            sink += static_cast<int64_t>(enc.tell_frac());
        });
        std::println(
            "{:>8} {:9.0f} ({:5.2f}) {:9.0f} ({:5.2f}) {:9.0f} ({:5.2f}) {:9.0f} ({:5.2f}) {:9.0f} "
            "({:5.2f})   [{}]",
            nyav2::tx_width(size),
            fast,
            fast / per_block_positions,
            known,
            known / per_block_positions,
            counted,
            counted / per_block_positions,
            within_item,
            within_item / per_block_positions,
            exact,
            exact / per_block_positions,
            sink & 1
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The other writers' syntax.

// Codes `items` random cases from `generate` with the real writer, estimating each first; the
// wrapper's rate must equal the item's estimate and leave the context it is given unchanged.
struct Stream {
    std::string_view name;
    uint32_t seed;
    int base_qindex;
    int items;
};

template<class Case>
void check_syntax_stream(
    Stream const& stream,
    Case (*generate)(Rng&),
    auto const& write,
    auto const& wrapper
) {
    Rng rng(stream.seed); // NOLINT(misc-const-correctness): `generate` draws from it
    Harness h(stream.base_qindex);
    int mismatches = 0;
    for (int i = 0; i < stream.items; ++i) {
        Case const c = generate(rng);
        FrameContext wrapper_fc = h.fc();
        Rate const frozen = wrapper(wrapper_fc, c, nyav2::Adaptation::Frozen);
        Rate const within_item = wrapper(wrapper_fc, c, nyav2::Adaptation::WithinItem);
        Harness::Estimates const e = h.item([&](auto& enc, FrameContext& fc) {
            write(enc, fc, c);
        });
        CHECK(std::memcmp(&wrapper_fc, &h.before(), sizeof(FrameContext)) == 0);
        if (frozen != e.frozen || within_item != e.within_item) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0);
    h.finish(stream.name);
}

void check_syntax_streams(uint32_t const seed, int const base_qindex, int const items) {
    check_syntax_stream(
        {.name = "partition", .seed = seed, .base_qindex = base_qindex, .items = items},
        &gen::partition,
        [](auto& enc, FrameContext& fc, nyav2::PartitionSyntax const& c) {
            nyav2::write_partition(enc, fc, c);
        },
        [](FrameContext& fc, nyav2::PartitionSyntax const& c, nyav2::Adaptation const a) {
            return nyav2::partition_rate(fc, c, a);
        }
    );
    check_syntax_stream(
        {.name = "intra mode info", .seed = seed + 1, .base_qindex = base_qindex, .items = items},
        &gen::intra_block,
        [](auto& enc, FrameContext& fc, nyav2::IntraBlockSyntax const& c) {
            nyav2::write_intra_frame_mode_info(enc, fc, c);
        },
        [](FrameContext& fc, nyav2::IntraBlockSyntax const& c, nyav2::Adaptation const a) {
            return nyav2::intra_mode_info_rate(fc, c, a);
        }
    );
    check_syntax_stream(
        {.name = "palette tokens", .seed = seed + 2, .base_qindex = base_qindex, .items = items},
        &gen::palette_tokens,
        [](auto& enc, FrameContext& fc, gen::PaletteCase const& c) {
            nyav2::write_palette_tokens(enc, fc, c.block, c.map);
        },
        [](FrameContext& fc, gen::PaletteCase const& c, nyav2::Adaptation const a) {
            return nyav2::palette_tokens_rate(fc, c.block, c.map, a);
        }
    );
    check_syntax_stream(
        {.name = "tx size", .seed = seed + 3, .base_qindex = base_qindex, .items = items},
        &gen::block_tx,
        [](auto& enc, FrameContext& fc, nyav2::BlockTxSyntax const& c) {
            nyav2::write_block_tx_size(enc, fc, c);
        },
        [](FrameContext& fc, nyav2::BlockTxSyntax const& c, nyav2::Adaptation const a) {
            return nyav2::block_tx_size_rate(fc, c, a);
        }
    );
    check_syntax_stream(
        {.name = "tx type", .seed = seed + 4, .base_qindex = base_qindex, .items = items},
        &gen::tx_type,
        [](auto& enc, FrameContext& fc, gen::TxTypeCase const& c) {
            nyav2::write_transform_type(enc, fc, c.syntax, c.eob);
        },
        [](FrameContext& fc, gen::TxTypeCase const& c, nyav2::Adaptation const a) {
            return nyav2::transform_type_rate(fc, c.syntax, c.eob, a);
        }
    );
    check_syntax_stream(
        {.name = "cctx", .seed = seed + 5, .base_qindex = base_qindex, .items = items},
        &gen::cctx,
        [](auto& enc, FrameContext& fc, gen::CctxCase const& c) {
            nyav2::write_cctx_type(enc, fc, c.ctx, c.type, c.eob);
        },
        [](FrameContext& fc, gen::CctxCase const& c, nyav2::Adaptation const a) {
            return nyav2::cctx_type_rate(fc, c.ctx, c.type, c.eob, a);
        }
    );
}

// ---------------------------------------------------------------------------------------------
// Report and bounds.

// The stated bounds, in bits per coded symbol, over the long streams above (arithmetic_bound
// is with the harness).

// The frozen estimate (the cost tables, and `Adaptation::Frozen`) differs from that by the
// adaptation within the item. It is zero for every kind that codes each CDF at most once per
// item; these four reuse CDFs within one item.
constexpr double adaptation_bound(Kind const kind) {
    switch (kind) {
    case Kind::Cfl:
        return 0.005; // the alpha magnitude CDF, for both planes
    case Kind::PaletteTokens:
        return 1.0; // a whole color map on a few CDFs
    case Kind::Levels:
        return 0.15;
    case Kind::Signs:
        return 0.01; // dc_sign once per plane; idtx_sign per coefficient
    default:
        return 0;
    }
}

void report_and_check_bounds() {
    std::println(
        "{:>18} {:>9} {:>12} {:>12} {:>12} {:>10} {:>10} {:>9} {:>9}",
        "kind",
        "symbols",
        "frozen",
        "within item",
        "real",
        "adapt/sym",
        "arith/sym",
        "frozen %",
        "within %"
    );
    for (size_t k = 0; k < static_cast<size_t>(Kind::Count); ++k) {
        KindStats const& s = Harness::stats()[k];
        CHECK(s.symbols > 0);
        if (s.symbols == 0) {
            std::println(stderr, "element kind {} never coded", kind_names[k]);
            continue;
        }
        double const frozen = bits(s.estimate);
        double const within_item = bits(s.adapted);
        double const real = bits_q16(s.real_q16);
        auto const n = static_cast<double>(s.symbols);
        double const adaptation = (within_item - frozen) / n;
        double const arithmetic = (real - within_item) / n;
        CHECK(std::abs(adaptation) <= adaptation_bound(static_cast<Kind>(k)));
        CHECK(std::abs(arithmetic) <= arithmetic_bound);
        std::println(
            "{:>18} {:9} {:12.1f} {:12.1f} {:12.1f} {:+10.4f} {:+10.4f} {:+9.3f} {:+9.3f}",
            kind_names[k],
            s.symbols,
            frozen,
            within_item,
            real,
            adaptation,
            arithmetic,
            100 * (real - frozen) / real,
            100 * (real - within_item) / real
        );
    }
}

} // namespace

// NOLINTEND(bugprone-signed-bitwise)

int main(int const argc, char const* const* const argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--bench") {
        benchmark(3);
        return 0;
    }
    check_prob_rate_table();
    check_symbol_rates(1);
    check_non_zero_range(5);
    check_trellis_pieces(7);
    check_coefficient_stream(1, 60, 20000);
    check_coefficient_stream(2, 200, 20000);
    check_syntax_streams(10, 60, 20000);
    check_syntax_streams(20, 200, 20000);
    report_and_check_bounds();
    return check_result();
}
