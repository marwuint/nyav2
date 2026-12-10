// AVX2 variant of the TCQ search in tcq_search.cpp, which is its specification: the same
// comparisons in the same order, so the same trellis and costs.
//
// The eight states sit in two vectors of four 64-bit lanes: `even` holds states 0, 2, 4, 6 and
// `odd` states 1, 3, 5, 7. Lane j of both is a state of quantizer j & 1, and the two states of
// lane j are the only sources of next states j and j + 4 (`Tcq_Next_State`). So a step takes
// each candidate level of `even`, then each of `odd`, and keeps per lane the cheaper of it and
// what next state j (`low`) or j + 4 (`high`) holds, by the candidate's parity: the scalar
// order (source state, then candidate), lane by lane. The paths that start at the coefficient
// come last, into lane 0. A survivor is three lanes: its cost; its rate and escape predictor;
// and what the trellis keeps (level, the state it came from, coded level and view).
//
// Contexts: the scalar kernel keeps a levels buffer per state (a view). Here a view is a byte
// per column on each of the two anti-diagonals after the current one (`TcqScratch::diagonals`,
// eight views to a column), which is all the luma 2D contexts read. A state's neighbours are a
// byte shuffle of a column by the view of each state, and the all-zero view is index 0x80,
// which a shuffle reads as 0. At a new anti-diagonal the near one becomes the far one,
// shuffled by the view each state had, and the near one is traced from the trellis, eight
// paths at once. The rate rows of each state's contexts come in by gathers.
//
// Written for this codebase. The idea of keeping the trellis states in vector lanes is from
// avm-enc (`av2/encoder/x86/trellis_quant_avx2.c`), whose search is formulated differently.
// Chroma and 1D classes never use TCQ; they go to the scalar kernel.

#include "Entropy/coeff_writer.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"
#include "Quant/tcq_search.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design. Shifts and masks work on
// non-negative values.
// NOLINTBEGIN(portability-simd-intrinsics,bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

// Bit fields of `TcqLanes::info`.
constexpr int tcq_from_shift = 32;
constexpr int tcq_coded_shift = 40;
constexpr int tcq_view_shift = 48;
// The all-zero view: a byte shuffle reads 0 for an index with the top bit set.
constexpr uint8_t tcq_zero_view = 0x80;

// The survivors of four states.
struct TcqLanes {
    __m256i cost;
    __m256i rate_hr; // the path's rate (low 32 bits) and escape predictor (high 32 bits)
    __m256i info; // level (low 32 bits), from, coded level, view (bytes 4 to 6)
};

// Per anti-diagonal: the rows the contexts pick from and how they are formed.
struct TcqRegion {
    char const* base; // coeff_base rows of the transform size: [ctx][q][symbols]
    char const* br; // coeff_br rows: [ctx][4]
    int base_cap; // `LevelRates::base_cap`
    int near_cap; // the cap of each neighbour in the base context
    int kmax; // the cap of (stats + 1) / 2
    int offset; // added to the base context
    int br_offset; // added to the base range context
    bool lf;
};

[[nodiscard, gnu::always_inline]] inline __m256i tcq_pair_i32(int32_t const* p) {
    int64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_cvtepi32_epi64(_mm_set1_epi64x(v));
}

[[nodiscard, gnu::always_inline]] inline __m256i tcq_pair_u8(uint8_t const* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_cvtepu8_epi64(_mm_set1_epi16(static_cast<int16_t>(v)));
}

[[nodiscard, gnu::always_inline]] inline __m256i tcq_pair_i64(int64_t const* p) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<__m128i const*>(p)));
}

[[nodiscard, gnu::always_inline]] inline __m128i tcq_load8(uint8_t const* p) {
    return _mm_loadl_epi64(reinterpret_cast<__m128i const*>(p));
}

[[nodiscard, gnu::always_inline]] inline __m128i tcq_load16(uint8_t const* p) {
    return _mm_loadu_si128(reinterpret_cast<__m128i const*>(p));
}

[[gnu::always_inline]] inline void tcq_store8(uint8_t* p, __m128i v) {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), v);
}

// Four 8-byte rows from `table` at the byte offsets in `offsets`.
[[nodiscard, gnu::always_inline]] inline __m256i tcq_rows(char const* table, __m128i offsets) {
    return _mm256_i32gather_epi64(reinterpret_cast<long long const*>(table), offsets, 1);
}

// `escape_rate` per lane: `escape` and `pred` in the low 32 bits of their lanes, non-negative
// and below 2^24 (the high 32 bits zero). The rate in the low 32 bits, the high bits zero. The
// bit widths are float exponents, exact below 2^24.
[[nodiscard, gnu::always_inline]] inline __m256i tcq_escape_rate(__m256i escape, __m256i pred) {
    __m256i const low32 = _mm256_set1_epi64x(0xFFFFFFFF);
    __m256i const one = _mm256_set1_epi64x(1);
    __m256i const pred_exponent =
        _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(pred)), 23);
    // m = Clip3(1, 6, msb(pred)); 0 has exponent 0.
    __m256i const m = _mm256_and_si256(
        _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_sub_epi32(pred_exponent, _mm256_set1_epi32(127)),
                _mm256_set1_epi32(1)
            ),
            _mm256_set1_epi32(6)
        ),
        low32
    );
    __m256i const c_max = _mm256_add_epi64(_mm256_set1_epi64x(6), _mm256_cmpeq_epi64(m, one));
    __m256i const q = _mm256_srlv_epi64(escape, m);
    __m256i const k = _mm256_add_epi64(m, one);
    __m256i const short_bits = _mm256_add_epi64(q, k);
    __m256i const v = _mm256_add_epi64(
        _mm256_sub_epi64(escape, _mm256_sllv_epi64(c_max, m)),
        _mm256_sllv_epi64(one, k)
    );
    // bit_width(v) for v >= 1: its exponent - 126.
    __m256i const v_exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(v)), 23);
    __m256i const length =
        _mm256_and_si256(_mm256_sub_epi32(v_exponent, _mm256_set1_epi32(126)), low32);
    __m256i const long_bits = _mm256_sub_epi64(
        _mm256_add_epi64(c_max, _mm256_add_epi64(length, length)),
        _mm256_add_epi64(k, one)
    );
    __m256i const bits = _mm256_blendv_epi8(long_bits, short_bits, _mm256_cmpgt_epi64(c_max, q));
    return _mm256_slli_epi64(bits, rate_shift);
}

[[gnu::always_inline]] inline void tcq_keep(TcqLanes& to, __m256i mask, TcqLanes const& c) {
    to.cost = _mm256_blendv_epi8(to.cost, c.cost, mask);
    to.rate_hr = _mm256_blendv_epi8(to.rate_hr, c.rate_hr, mask);
    to.info = _mm256_blendv_epi8(to.info, c.info, mask);
}

// What the candidates of one coefficient share between the two source vectors.
struct TcqCandidate {
    __m256i delta;
    __m256i info; // level and coded level
    __m256i sign; // the sign rate where the level is not 0
    __m256i valid; // a candidate of the lane's quantizer
    __m256i flip; // from `even` to `high`, from `odd` to `low`
    __m256i base_shift; // bits to shift a coeff_base row by (LF: of the first half)
    __m256i base_shift_2; // LF: of the second half
    __m256i br_shift;
    __m256i escape;
    __m256i has_escape;
    bool any_escape;
};

// The rate rows of four states.
struct TcqRows {
    __m256i base;
    __m256i base_2; // LF: symbols 2 to 5
    __m256i br;
};

// The survivors of one quantizer (even or odd states) a step extends.
struct TcqSide {
    __m256i live; // the lanes with a survivor
    __m256i origin; // `from`'s state numbers in the from byte, and its views
    TcqLanes const& from;
    TcqRows const& rows;
};

// What a step adds to every survivor: the region's rows and the multiplier.
struct TcqStep {
    bool lf;
    bool need_br;
    __m256i rdmult;
};

// Extends `survivors` by one candidate, into `low` or (`to_high`) `high`.
[[gnu::always_inline]] inline void tcq_extend(
    TcqSide const& survivors,
    TcqCandidate const& cand,
    TcqStep const& extension,
    __m256i const to_high,
    TcqLanes& low,
    TcqLanes& high
) {
    TcqLanes const& from = survivors.from;
    __m256i const u16 = _mm256_set1_epi64x(0xFFFF);
    __m256i base = _mm256_srlv_epi64(survivors.rows.base, cand.base_shift);
    if (extension.lf) {
        base = _mm256_or_si256(base, _mm256_srlv_epi64(survivors.rows.base_2, cand.base_shift_2));
    }
    __m256i rate = _mm256_add_epi64(_mm256_and_si256(base, u16), cand.sign);
    if (extension.need_br) {
        rate = _mm256_add_epi64(
            rate,
            _mm256_and_si256(_mm256_srlv_epi64(survivors.rows.br, cand.br_shift), u16)
        );
    }
    __m256i rate_hr = _mm256_add_epi64(from.rate_hr, rate);
    if (cand.any_escape) {
        __m256i const hr = _mm256_srli_epi64(from.rate_hr, 32);
        __m256i const escape_rate =
            _mm256_and_si256(tcq_escape_rate(cand.escape, hr), cand.has_escape);
        rate = _mm256_add_epi64(rate, escape_rate);
        rate_hr = _mm256_add_epi64(rate_hr, escape_rate);
        __m256i const next_hr = _mm256_srli_epi64(_mm256_add_epi64(cand.escape, hr), 1);
        __m256i const with_hr = _mm256_blend_epi32(rate_hr, _mm256_slli_epi64(next_hr, 32), 0xAA);
        rate_hr = _mm256_blendv_epi8(rate_hr, with_hr, cand.has_escape);
    }
    __m256i const rate_cost = _mm256_srli_epi64(
        _mm256_add_epi64(
            _mm256_mul_epu32(rate, extension.rdmult),
            _mm256_set1_epi64x(int64_t{1} << (rate_shift - 1))
        ),
        rate_shift
    );
    TcqLanes const c{
        .cost = _mm256_add_epi64(from.cost, _mm256_add_epi64(cand.delta, rate_cost)),
        .rate_hr = rate_hr,
        .info = _mm256_or_si256(cand.info, survivors.origin),
    };
    __m256i const ok = _mm256_and_si256(survivors.live, cand.valid);
    tcq_keep(
        low,
        _mm256_andnot_si256(to_high, _mm256_and_si256(ok, _mm256_cmpgt_epi64(low.cost, c.cost))),
        c
    );
    tcq_keep(
        high,
        _mm256_and_si256(to_high, _mm256_and_si256(ok, _mm256_cmpgt_epi64(high.cost, c.cost))),
        c
    );
}

// Next states 0 to 3 and 4 to 7 back to `even` and `odd`.
[[gnu::always_inline]] inline void tcq_regroup(
    __m256i const low,
    __m256i const high,
    __m256i& even,
    __m256i& odd
) {
    even = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(low, high), 0xD8);
    odd = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(low, high), 0xD8);
}

// The views of `even` and `odd` as bytes 0 to 7 (`even` first), and 0x80 in bytes 8 to 15.
[[nodiscard, gnu::always_inline]] inline __m128i tcq_view_bytes(__m256i even, __m256i odd) {
    __m256i const pick_even = _mm256_setr_epi8(
        6,
        14,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        6,
        14,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1
    );
    __m256i const pick_odd = _mm256_setr_epi8(
        -1,
        -1,
        6,
        14,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        6,
        14,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1
    );
    __m256i const v =
        _mm256_or_si256(_mm256_shuffle_epi8(even, pick_even), _mm256_shuffle_epi8(odd, pick_odd));
    __m128i const bytes =
        _mm_unpacklo_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return _mm_or_si128(bytes, _mm_set_epi64x(static_cast<int64_t>(0x8080808080808080ULL), 0));
}

// The low-frequency region's coeff_base contexts by diagonal: the largest and the first.
constexpr std::array<int, 4> tcq_lf_kmax{8, 6, 4, 4};
constexpr std::array<int, 4> tcq_lf_offset{0, 9, 16, 16};

[[nodiscard]] TcqRegion tcq_region(CoeffRateTables const& t, int const txs, int const diagonal) {
    auto const as_bytes = [](auto const& rows) {
        return reinterpret_cast<char const*>(rows.data());
    };
    auto const tx = static_cast<size_t>(txs);
    if (diagonal >= 4) {
        return {
            .base = as_bytes(t.base[tx]),
            .br = as_bytes(t.br),
            .base_cap = num_base_levels + 1,
            .near_cap = 3,
            .kmax = 4,
            .offset = 5 * (static_cast<int>(diagonal >= 6) + static_cast<int>(diagonal >= 8)),
            .br_offset = 0,
            .lf = false,
        };
    }
    return {
        .base = as_bytes(t.base_lf[tx]),
        .br = as_bytes(t.br_lf),
        .base_cap = lf_num_base_levels + 1,
        .near_cap = 5,
        .kmax = tcq_lf_kmax[static_cast<size_t>(diagonal)],
        .offset = tcq_lf_offset[static_cast<size_t>(diagonal)],
        .br_offset = diagonal == 0 ? 0 : 7,
        .lf = true,
    };
}

class TcqVectorSearch {
  public:
    TcqVectorSearch(TcqSearchArgs const& args, TcqTrellis& trellis, TcqScratch& scratch)
        : rdmult_(_mm256_set1_epi64x(args.rdmult))
        , args_(args)
        , ctx_(*args.rate)
        , trellis_(trellis)
        , scratch_(scratch)
        , width_(1 << ctx_.bwl)
        , columns_((width_ + 2 + 3) & ~3) {}

    TcqSearchResult run() {
        int const end = static_cast<int>(args_.coeffs.size());
        TcqSearchResult result;
        result.cost.fill(tcq_search_no_cost);
        if (end == 0) {
            return result;
        }
        TcqLanes const dead{
            .cost = _mm256_set1_epi64x(tcq_search_no_cost),
            .rate_hr = _mm256_setzero_si256(),
            .info = _mm256_set1_epi64x(int64_t{tcq_zero_view} << tcq_view_shift),
        };
        even_ = dead;
        odd_ = dead;
        views_ = _mm_set1_epi8(static_cast<char>(tcq_zero_view));
        int diagonal = diagonal_of(args_.coeffs[static_cast<size_t>(end - 1)].pos);
        int top = end - 1; // the first scan index of `diagonal` searched
        TcqRegion region = tcq_region(*ctx_.tables, ctx_.txs_ctx, diagonal);
        for (int c = end - 1; c >= 0; --c) {
            TcqCoefficient const& k = args_.coeffs[static_cast<size_t>(c)];
            int const diag = diagonal_of(k.pos);
            if (diag != diagonal) {
                rebuild_views(c + 1, top);
                diagonal = diag;
                top = c;
                region = tcq_region(*ctx_.tables, ctx_.txs_ctx, diagonal);
            }
            step(c, k, region);
        }
        std::array<int64_t, 4> even_cost{};
        std::array<int64_t, 4> odd_cost{};
        std::array<int64_t, 4> even_rate{};
        std::array<int64_t, 4> odd_rate{};
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(even_cost.data()), even_.cost);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(odd_cost.data()), odd_.cost);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(even_rate.data()), even_.rate_hr);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(odd_rate.data()), odd_.rate_hr);
        for (size_t s = 0; s < tcq_search_states; ++s) {
            result.cost[s] = (s & 1) != 0 ? odd_cost[s >> 1] : even_cost[s >> 1];
            if (result.cost[s] != tcq_search_no_cost
                && (result.best_state < 0
                    || result.cost[s] < result.cost[static_cast<size_t>(result.best_state)])) {
                result.best_state = static_cast<int>(s);
            }
        }
        if (result.best_state >= 0) {
            auto const b = static_cast<size_t>(result.best_state);
            result.rate = static_cast<int32_t>((b & 1) != 0 ? odd_rate[b >> 1] : even_rate[b >> 1]);
        }
        return result;
    }

  private:
    using Column = std::array<uint8_t, tcq_search_states>;

    [[nodiscard]] int diagonal_of(int const pos) const {
        return (pos >> ctx_.bwl) + (pos & (width_ - 1));
    }

    [[nodiscard]] Column* near_columns(int const generation) {
        return scratch_.diagonals[static_cast<size_t>(generation)][0].data();
    }

    [[nodiscard]] Column* far_columns(int const generation) {
        return scratch_.diagonals[static_cast<size_t>(generation)][1].data();
    }

    // The coeff_base and coeff_br rows of the eight states at column `col`.
    void gather_rows(int const col, TcqRegion const& region, bool const need_br) {
        Column const* const n = near_columns(generation_);
        Column const* const f = far_columns(generation_);
        auto const at = static_cast<size_t>(col);
        __m128i const views2 = _mm_unpacklo_epi64(views_, _mm_add_epi8(views_, _mm_set1_epi8(8)));
        // Bytes 0 to 7 of each: per state below and right; below-below and diagonal; right-right.
        __m128i const near_pair = _mm_shuffle_epi8(tcq_load16(n[at].data()), views2);
        __m128i const far_pair = _mm_shuffle_epi8(tcq_load16(f[at].data()), views2);
        __m128i const far_right = _mm_shuffle_epi8(tcq_load8(f[at + 2].data()), views_);
        __m128i const zero = _mm_setzero_si128();
        __m128i const cap = _mm_set1_epi8(static_cast<char>(region.near_cap));
        __m128i sum = _mm_add_epi8(_mm_min_epu8(near_pair, cap), _mm_min_epu8(far_pair, cap));
        sum = _mm_add_epi8(sum, _mm_min_epu8(far_right, cap));
        __m128i const stats = _mm_add_epi8(sum, _mm_srli_si128(sum, 8));
        __m128i const base_ctx = _mm_add_epi8(
            _mm_min_epu8(_mm_avg_epu8(stats, zero), _mm_set1_epi8(static_cast<char>(region.kmax))),
            _mm_set1_epi8(static_cast<char>(region.offset))
        );
        __m128i base_even;
        __m128i base_odd;
        if (region.lf) {
            // [ctx][q][6]: 24 bytes a context, 12 a quantizer.
            __m128i const q12 = _mm_setr_epi32(0, 12, 0, 12);
            __m128i const ce = _mm_cvtepu8_epi32(base_ctx);
            __m128i const co = _mm_cvtepu8_epi32(_mm_srli_si128(base_ctx, 4));
            base_even =
                _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(ce, 4), _mm_slli_epi32(ce, 3)), q12);
            base_odd =
                _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(co, 4), _mm_slli_epi32(co, 3)), q12);
            even_rows_.base_2 = tcq_rows(region.base + 4, base_even);
            odd_rows_.base_2 = tcq_rows(region.base + 4, base_odd);
        } else {
            // [ctx][q][4]: 16 bytes a context (below 15), 8 a quantizer.
            __m128i const offsets = _mm_add_epi8(
                _mm_slli_epi16(base_ctx, 4),
                _mm_setr_epi8(0, 8, 0, 8, 0, 8, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0)
            );
            base_even = _mm_cvtepu8_epi32(offsets);
            base_odd = _mm_cvtepu8_epi32(_mm_srli_si128(offsets, 4));
        }
        even_rows_.base = tcq_rows(region.base, base_even);
        odd_rows_.base = tcq_rows(region.base, base_odd);
        if (need_br) {
            __m128i const five = _mm_set1_epi8(static_cast<char>(max_val_br_ctx));
            __m128i const near5 = _mm_min_epu8(near_pair, five);
            __m128i const br_sum = _mm_add_epi8(
                _mm_add_epi8(near5, _mm_srli_si128(near5, 8)),
                _mm_min_epu8(_mm_srli_si128(far_pair, 8), five)
            );
            __m128i const br_ctx = _mm_add_epi8(
                _mm_min_epu8(_mm_avg_epu8(br_sum, zero), _mm_set1_epi8(6)),
                _mm_set1_epi8(static_cast<char>(region.br_offset))
            );
            // [ctx][4]: 8 bytes a context.
            __m128i const offsets = _mm_slli_epi16(br_ctx, 3);
            even_rows_.br = tcq_rows(region.br, _mm_cvtepu8_epi32(offsets));
            odd_rows_.br = tcq_rows(region.br, _mm_cvtepu8_epi32(_mm_srli_si128(offsets, 4)));
        }
    }

    [[nodiscard, gnu::always_inline]] static TcqCandidate candidate(
        TcqCoefficient const& k,
        size_t const i,
        __m256i const counts,
        __m256i const sign,
        TcqRegion const& region
    ) {
        __m256i const one = _mm256_set1_epi64x(1);
        __m256i const zero = _mm256_setzero_si256();
        __m256i const level = tcq_pair_i32(k.level[i].data());
        __m256i const coded = tcq_pair_u8(k.coded[i].data());
        __m256i const odd_level = _mm256_cmpeq_epi64(_mm256_and_si256(level, one), one);
        // Next state j from `even` lane j needs an even level for j < 2, an odd one above.
        __m256i const odd_to_low = _mm256_setr_epi64x(0, 0, -1, -1);
        __m256i const cap = _mm256_set1_epi64x(region.base_cap);
        __m256i const none = _mm256_set1_epi64x(64);
        TcqCandidate c{};
        c.delta = tcq_pair_i64(k.delta[i].data());
        c.info = _mm256_or_si256(level, _mm256_slli_epi64(coded, tcq_coded_shift));
        c.sign = _mm256_andnot_si256(_mm256_cmpeq_epi64(level, zero), sign);
        c.valid = _mm256_cmpgt_epi64(counts, _mm256_set1_epi64x(static_cast<int64_t>(i)));
        c.flip = _mm256_xor_si256(odd_level, odd_to_low);
        __m256i const b = _mm256_min_epu32(coded, cap);
        if (region.lf) {
            // Symbols 0 to 3 from the first half, 4 and 5 from the second (2 to 5).
            __m256i const second = _mm256_cmpgt_epi64(b, _mm256_set1_epi64x(3));
            c.base_shift = _mm256_blendv_epi8(_mm256_slli_epi64(b, 4), none, second);
            c.base_shift_2 = _mm256_blendv_epi8(
                none,
                _mm256_slli_epi64(_mm256_sub_epi64(b, _mm256_set1_epi64x(2)), 4),
                second
            );
        } else {
            c.base_shift = _mm256_slli_epi64(b, 4);
        }
        c.br_shift = _mm256_blendv_epi8(
            _mm256_slli_epi64(_mm256_sub_epi64(coded, cap), 4),
            none,
            _mm256_cmpgt_epi64(cap, coded)
        );
        std::array<int32_t, 2> const& escape = k.escape[i];
        c.any_escape = escape[0] >= 0 || escape[1] >= 0;
        if (c.any_escape) {
            c.escape = tcq_pair_i32(escape.data());
            c.has_escape = _mm256_cmpgt_epi64(c.escape, _mm256_set1_epi64x(-1));
        }
        return c;
    }

    void step(int const c, TcqCoefficient const& k, TcqRegion const& region) {
        __m256i const no_cost = _mm256_set1_epi64x(tcq_search_no_cost);
        TcqLanes low{.cost = no_cost, .rate_hr = even_.rate_hr, .info = even_.info};
        TcqLanes high = low;
        __m256i const view_mask = _mm256_set1_epi64x(int64_t{0xFF} << tcq_view_shift);
        __m256i const live_even =
            _mm256_xor_si256(_mm256_cmpeq_epi64(even_.cost, no_cost), _mm256_set1_epi64x(-1));
        __m256i const live_odd =
            _mm256_xor_si256(_mm256_cmpeq_epi64(odd_.cost, no_cost), _mm256_set1_epi64x(-1));
        if (_mm256_testz_si256(_mm256_or_si256(live_even, live_odd), _mm256_set1_epi64x(-1)) == 0) {
            int const col = k.pos & (width_ - 1);
            size_t const count = std::max(k.count[0], k.count[1]);
            // coeff_br rows only when a candidate reaches them.
            bool need_br = false;
            for (size_t i = 0; i < count; ++i) {
                need_br = need_br
                          || (std::cmp_less(i, k.count[0])
                              && std::cmp_greater_equal(k.coded[i][0], region.base_cap))
                          || (std::cmp_less(i, k.count[1])
                              && std::cmp_greater_equal(k.coded[i][1], region.base_cap));
            }
            gather_rows(col, region, need_br);
            __m256i const counts = tcq_pair_u8(k.count.data());
            __m256i const sign = _mm256_set1_epi64x(k.sign);
            // State numbers in the from byte, views kept.
            __m256i const origin_even = _mm256_or_si256(
                _mm256_and_si256(even_.info, view_mask),
                _mm256_setr_epi64x(
                    0,
                    2LL << tcq_from_shift,
                    4LL << tcq_from_shift,
                    6LL << tcq_from_shift
                )
            );
            __m256i const origin_odd = _mm256_or_si256(
                _mm256_and_si256(odd_.info, view_mask),
                _mm256_setr_epi64x(
                    1LL << tcq_from_shift,
                    3LL << tcq_from_shift,
                    5LL << tcq_from_shift,
                    7LL << tcq_from_shift
                )
            );
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): filled below before use
            [[gnu::uninitialized]] std::array<TcqCandidate, tcq_search_candidates> cands;
            for (size_t i = 0; i < count; ++i) {
                cands[i] = candidate(k, i, counts, sign, region);
            }
            TcqSide const even_side{
                .live = live_even,
                .origin = origin_even,
                .from = even_,
                .rows = even_rows_,
            };
            TcqSide const odd_side{
                .live = live_odd,
                .origin = origin_odd,
                .from = odd_,
                .rows = odd_rows_,
            };
            TcqStep const step{.lf = region.lf, .need_br = need_br, .rdmult = rdmult_};
            for (size_t i = 0; i < count; ++i) {
                tcq_extend(even_side, cands[i], step, cands[i].flip, low, high);
            }
            for (size_t i = 0; i < count; ++i) {
                __m256i const to_high = _mm256_xor_si256(cands[i].flip, _mm256_set1_epi64x(-1));
                tcq_extend(odd_side, cands[i], step, to_high, low, high);
            }
        }
        start_paths(c, k, low, high);
        store_rows(c, low, high);
        tcq_regroup(low.cost, high.cost, even_.cost, odd_.cost);
        tcq_regroup(low.rate_hr, high.rate_hr, even_.rate_hr, odd_.rate_hr);
        tcq_regroup(low.info, high.info, even_.info, odd_.info);
        views_ = tcq_view_bytes(even_.info, odd_.info);
    }

    // The paths whose last coefficient is this one, from state 0, into next state 0 (even
    // level) or 4 (odd level): lane 0 of `low` or `high`.
    static void start_paths(int const c, TcqCoefficient const& k, TcqLanes& low, TcqLanes& high) {
        if (k.start_count == 0) {
            return;
        }
        if (c > 1) {
            // Tried only when the bound is below the costliest next state.
            __m256i const bound = _mm256_set1_epi64x(k.start_bound);
            __m256i const above = _mm256_or_si256(
                _mm256_cmpgt_epi64(low.cost, bound),
                _mm256_cmpgt_epi64(high.cost, bound)
            );
            if (_mm256_testz_si256(above, above) != 0) {
                return;
            }
        }
        __m256i const lane0 = _mm256_setr_epi64x(-1, 0, 0, 0);
        for (size_t i = 0; i < k.start_count; ++i) {
            int32_t const level = k.start_level[i];
            TcqLanes& to = (level & 1) != 0 ? high : low;
            TcqLanes const s{
                .cost = _mm256_set1_epi64x(k.start_cost[i]),
                .rate_hr = _mm256_set1_epi64x(
                    static_cast<int64_t>(static_cast<uint32_t>(k.start_rate[i]))
                    | (int64_t{k.start_hr[i]} << 32)
                ),
                .info = _mm256_set1_epi64x(
                    int64_t{level} | (int64_t{tcq_path_start} << tcq_from_shift)
                    | (int64_t{k.start_coded[i]} << tcq_coded_shift)
                    | (int64_t{tcq_zero_view} << tcq_view_shift)
                ),
            };
            tcq_keep(to, _mm256_and_si256(lane0, _mm256_cmpgt_epi64(to.cost, s.cost)), s);
        }
    }

    // The trellis rows of scan index `c`: level, from, and the coded level the views read.
    void store_rows(int const c, TcqLanes const& low, TcqLanes const& high) {
        auto const at = static_cast<size_t>(c);
        __m256 const lo = _mm256_castsi256_ps(low.info);
        __m256 const hi = _mm256_castsi256_ps(high.info);
        __m256i const levels =
            _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0x88)), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(trellis_.level[at].data()), levels);
        // Upper halves per 128-bit lane: states 0, 1, 4, 5 and 2, 3, 6, 7; byte 0 the state
        // it came from, byte 1 the coded level.
        __m256i const upper = _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0xDD));
        __m256i const split = _mm256_shuffle_epi8(
            upper,
            _mm256_setr_epi8(
                0,
                4,
                8,
                12,
                1,
                5,
                9,
                13,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                0,
                4,
                8,
                12,
                1,
                5,
                9,
                13,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1
            )
        );
        __m128i const rows =
            _mm_unpacklo_epi16(_mm256_castsi256_si128(split), _mm256_extracti128_si256(split, 1));
        tcq_store8(trellis_.from[at].data(), rows);
        tcq_store8(scratch_.coded[at].data(), _mm_srli_si128(rows, 8));
    }

    // After the anti-diagonal of scan indices `first` to `last`: the near anti-diagonal of
    // each view becomes the far one, the near one is traced from the trellis, and each live
    // state takes its own view (or, without exact contexts, the cheapest state's).
    void rebuild_views(int const first, int const last) {
        int const fresh = 1 - generation_;
        // States in their own order: bytes 0 to 7 of `views_` are states 0, 2, 4, 6, 1, 3, 5, 7.
        __m128i const by_state = _mm_shuffle_epi8(
            views_,
            _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, -1, -1, -1, -1, -1, -1, -1, -1)
        );
        __m128i const by_state2 =
            _mm_unpacklo_epi64(by_state, _mm_add_epi8(by_state, _mm_set1_epi8(8)));
        __m256i const shuffle = _mm256_broadcastsi128_si256(by_state2);
        Column const* const old_near = near_columns(generation_);
        Column* const new_far = far_columns(fresh);
        Column* const new_near = near_columns(fresh);
        for (int col = 0; col < columns_; col += 4) {
            auto const at = static_cast<size_t>(col);
            __m256i const v =
                _mm256_loadu_si256(reinterpret_cast<__m256i const*>(old_near[at].data()));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(new_far[at].data()),
                _mm256_shuffle_epi8(v, shuffle)
            );
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(new_near[at].data()),
                _mm256_setzero_si256()
            );
        }
        __m128i chain = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1);
        __m128i const ended = _mm_set1_epi8(static_cast<char>(0x80));
        for (int k = first; k <= last; ++k) {
            auto const at = static_cast<size_t>(k);
            auto const col = static_cast<size_t>(args_.coeffs[at].pos & (width_ - 1));
            tcq_store8(
                new_near[col].data(),
                _mm_shuffle_epi8(tcq_load8(scratch_.coded[at].data()), chain)
            );
            chain = _mm_or_si128(
                _mm_shuffle_epi8(tcq_load8(trellis_.from[at].data()), chain),
                _mm_and_si128(chain, ended)
            );
        }
        __m256i const view_mask = _mm256_set1_epi64x(int64_t{0xFF} << tcq_view_shift);
        if (args_.exact_contexts) {
            even_.info = _mm256_or_si256(
                _mm256_andnot_si256(view_mask, even_.info),
                _mm256_setr_epi64x(
                    0,
                    2LL << tcq_view_shift,
                    4LL << tcq_view_shift,
                    6LL << tcq_view_shift
                )
            );
            odd_.info = _mm256_or_si256(
                _mm256_andnot_si256(view_mask, odd_.info),
                _mm256_setr_epi64x(
                    1LL << tcq_view_shift,
                    3LL << tcq_view_shift,
                    5LL << tcq_view_shift,
                    7LL << tcq_view_shift
                )
            );
        } else {
            std::array<int64_t, 4> even_cost{};
            std::array<int64_t, 4> odd_cost{};
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(even_cost.data()), even_.cost);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(odd_cost.data()), odd_.cost);
            int64_t best_cost = tcq_search_no_cost;
            int best = -1;
            for (size_t s = 0; s < tcq_search_states; ++s) {
                int64_t const cost = (s & 1) != 0 ? odd_cost[s >> 1] : even_cost[s >> 1];
                if (cost != tcq_search_no_cost && (best < 0 || cost < best_cost)) {
                    best = static_cast<int>(s);
                    best_cost = cost;
                }
            }
            __m256i const view = _mm256_set1_epi64x(int64_t{best < 0 ? 0 : best} << tcq_view_shift);
            even_.info = _mm256_or_si256(_mm256_andnot_si256(view_mask, even_.info), view);
            odd_.info = _mm256_or_si256(_mm256_andnot_si256(view_mask, odd_.info), view);
        }
        views_ = tcq_view_bytes(even_.info, odd_.info);
        generation_ = fresh;
    }

    // Vectors first: no padding between them.
    __m256i rdmult_;
    TcqLanes even_{};
    TcqLanes odd_{};
    TcqRows even_rows_{};
    TcqRows odd_rows_{};
    __m128i views_{};
    TcqSearchArgs const& args_;
    CoeffRateContext const& ctx_;
    TcqTrellis& trellis_;
    TcqScratch& scratch_;
    int width_;
    int columns_; // columns the contexts read: the block, two more, rounded up to four
    int generation_ = 0;
};

} // namespace

TcqSearchResult tcq_search(TcqSearchArgs const& args, TcqTrellis& trellis, TcqScratch& scratch) {
    CoeffRateContext const& ctx = *args.rate;
    if (ctx.plane != 0 || ctx.cls != TxClass::Class2d || ctx.use_fsc) {
        return nyav2::tcq_search(args, trellis, scratch);
    }
    TcqVectorSearch search(args, trellis, scratch);
    return search.run();
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics,bugprone-signed-bitwise)
