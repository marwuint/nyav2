// AVX2 variant of the candidates of the whole-block TCQ search (tcq_block_search.cpp is its
// specification; tcq_block_search.hpp describes the search).
//
// Eight raster positions a register, one 32-bit lane each. Nothing of a position depends on
// another, so the scalar loop becomes straight-line code: the four candidate levels, the
// decoder's reconstruction of each, the five squared errors in 64 bits (the even and the odd
// lanes in turn), the split of each level into its coded part and its escape. AVX2 has no
// count of leading zeros: a bit width is the exponent of the value as a float.

#include "Dsp/synonyms_avx2.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Quant/tcq_block_common.hpp"
#include "Quant/tcq_block_search.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

using namespace tcq_block;

constexpr int register_lanes = 8;
// The 16-bit entries of the positions of half a register: four per position.
constexpr ptrdiff_t entry_lanes = ptrdiff_t{2} * register_lanes;
constexpr int rate_bits = 9; // a bit is 2^9 of a rate
static_assert(Rate::bits(1).value == 1 << rate_bits);

// What every register of a block is costed with.
struct Block {
    __m256i top; // the decoder's largest magnitude of a coefficient that is not negative
    __m256i multiplier; // 64-bit lanes
    __m256i half; // 64-bit lanes
    __m256i lambda;
    __m128i down; // shift counts
    __m128i reconstruct;
    __m128i scale;
};

[[nodiscard]] Block block_of(TcqBlockArgs const& args, TcqBlockSetup const& setup) {
    return {
        .top = _mm256_set1_epi32((1 << (7 + bit_count(args.depth))) - 1),
        .multiplier = _mm256_set1_epi64x(setup.multiplier),
        .half = _mm256_set1_epi64x(int64_t{1} << (setup.down - 1)),
        .lambda = _mm256_set1_epi32(setup.lambda),
        .down = _mm_cvtsi32_si128(setup.down),
        .reconstruct = _mm_cvtsi32_si128(quant_table_bits + args.log_scale + 1),
        .scale = _mm_cvtsi32_si128(args.log_scale),
    };
}

// The bit width of each lane, for values below 2^24, which a float holds exactly: its
// exponent is 127 more than the position of the top bit, and 0 for 0.
[[nodiscard, gnu::always_inline]] inline __m256i bit_width_of(__m256i const value) {
    __m256i const exponent = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(value)), 23);
    return _mm256_max_epi32(
        _mm256_sub_epi32(exponent, _mm256_set1_epi32(126)),
        _mm256_setzero_si256()
    );
}

// The smaller of two 64-bit lanes below 2^63.
[[nodiscard, gnu::always_inline]] inline __m256i min_64(__m256i const a, __m256i const b) {
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}

// The low halves of four 64-bit values clamped to `max_scaled`, as four 32-bit lanes.
[[nodiscard, gnu::always_inline]] inline __m128i scaled_of(int64_t const* const scaled) {
    __m256i const clamped = min_64(yy_loadu_256(scaled), _mm256_set1_epi64x(max_scaled));
    return _mm256_castsi256_si128(
        _mm256_permutevar8x32_epi32(clamped, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))
    );
}

// The eight positions of a register.
struct Positions {
    __m256i magnitude;
    __m256i top; // the decoder's largest magnitude of each coefficient
    __m256i step;
    __m256i scaled; // clamped to `max_scaled`
    __m256i sign; // the rate of each sign
    __m256i escape_start;
};

[[nodiscard, gnu::always_inline]] inline Positions positions_of(
    TcqBlockArgs const& args,
    TcqBlockSetup const& setup,
    Block const& block,
    size_t const first
) {
    __m256i const value = yy_loadu_256(args.coeff.data() + first);
    // The DC, with a step and a sign rate of its own.
    __m256i const dc = _mm256_setr_epi32(first == 0 ? -1 : 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i const position = _mm256_add_epi32(
        _mm256_set1_epi32(static_cast<int>(first)),
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)
    );
    int const bwl = args.rate->bwl;
    __m256i const diagonal = _mm256_add_epi32(
        _mm256_srl_epi32(position, _mm_cvtsi32_si128(bwl)),
        _mm256_and_si256(position, _mm256_set1_epi32((1 << bwl) - 1))
    );
    return {
        .magnitude = _mm256_abs_epi32(value),
        .top = _mm256_sub_epi32(block.top, _mm256_srai_epi32(value, 31)),
        .step = args.step.empty() ? _mm256_blendv_epi8(
                                        _mm256_set1_epi32(args.dequant[1]),
                                        _mm256_set1_epi32(args.dequant[0]),
                                        dc
                                    )
                                  : yy_loadu_256(args.step.data() + first),
        .scaled = yy_setr_m128i(
            scaled_of(args.scaled.data() + first),
            scaled_of(args.scaled.data() + first + (register_lanes / 2))
        ),
        .sign = _mm256_blendv_epi8(
            _mm256_set1_epi32(1 << rate_bits),
            _mm256_set1_epi32(setup.dc_sign),
            dc
        ),
        .escape_start = _mm256_blendv_epi8(
            _mm256_set1_epi32(escape_start),
            _mm256_set1_epi32(escape_start_lf),
            _mm256_cmpgt_epi32(_mm256_set1_epi32(lf_diagonals), diagonal)
        ),
    };
}

// The error of candidate `slot` at `level` as `rd_cost` squares it.
[[nodiscard, gnu::always_inline]] inline __m256i error_of(
    Block const& block,
    Positions const& p,
    __m256i const level,
    int const slot
) {
    // Odd slots of the candidate order are quantizer 1, which sits a half step lower.
    __m256i const index =
        _mm256_sub_epi32(_mm256_slli_epi32(level, 1), _mm256_set1_epi32(slot & 1));
    __m256i const masked =
        _mm256_and_si256(_mm256_mullo_epi32(index, p.step), _mm256_set1_epi32(product_mask));
    __m256i const reconstruction = _mm256_min_epu32(
        _mm256_srl_epi32(
            _mm256_add_epi32(masked, _mm256_set1_epi32(1 << (quant_table_bits - 1))),
            block.reconstruct
        ),
        p.top
    );
    return _mm256_sll_epi32(
        _mm256_sub_epi32(
            _mm256_max_epu32(p.magnitude, reconstruction),
            _mm256_min_epu32(p.magnitude, reconstruction)
        ),
        block.scale
    );
}

// A value of 64 bits for each 32-bit lane: of the even lanes and of the odd ones.
struct Wide {
    __m256i even;
    __m256i odd;
};

// A narrowed error squared, in units: below 2^63.
[[nodiscard, gnu::always_inline]] inline Wide units_of(Block const& block, __m256i const error) {
    __m256i const square = _mm256_mullo_epi32(error, error);
    // The squares in the low halves of the 64-bit lanes.
    auto const scaled = [&] [[gnu::always_inline]] (__m256i const squares) {
        return _mm256_srl_epi64(
            _mm256_add_epi64(_mm256_mul_epu32(squares, block.multiplier), block.half),
            block.down
        );
    };
    return {.even = scaled(square), .odd = scaled(_mm256_srli_epi64(square, 32))};
}

// The smaller of `reference` and `units` where `level` is not 0, else `reference`.
[[nodiscard, gnu::always_inline]] inline Wide cheaper_of(
    Wide const& reference,
    Wide const& units,
    __m256i const level
) {
    __m256i const zero = _mm256_setzero_si256();
    auto const cheaper =
        [&] [[gnu::always_inline]] (__m256i const r, __m256i const u, __m256i const level_of) {
            return _mm256_blendv_epi8(
                r,
                u,
                _mm256_andnot_si256(_mm256_cmpeq_epi64(level_of, zero), _mm256_cmpgt_epi64(r, u))
            );
        };
    return {
        .even = cheaper(
            reference.even,
            units.even,
            _mm256_and_si256(level, _mm256_set1_epi64x(UINT32_MAX))
        ),
        .odd = cheaper(reference.odd, units.odd, _mm256_srli_epi64(level, 32)),
    };
}

// What `units` cost more than `reference`, as at most `max_distortion`, in 32-bit lanes.
[[nodiscard, gnu::always_inline]] inline __m256i over_of(Wide const& units, Wide const& reference) {
    __m256i const cap = _mm256_set1_epi64x(max_distortion);
    auto const over = [&] [[gnu::always_inline]] (__m256i const u, __m256i const r) {
        return min_64(_mm256_and_si256(_mm256_sub_epi64(u, r), _mm256_cmpgt_epi64(u, r)), cap);
    };
    return _mm256_or_si256(
        over(units.even, reference.even),
        _mm256_slli_epi64(over(units.odd, reference.odd), 32)
    );
}

// The coded part of each level and the cost of the candidate without its `coeff_base` and
// `coeff_br` rates.
struct Candidate {
    __m256i coded;
    __m256i fixed;
};

[[nodiscard, gnu::always_inline]] inline Candidate candidate_of(
    Block const& block,
    Positions const& p,
    __m256i const level,
    __m256i const distortion
) {
    // `split_level` with TCQ: from the start of the escape the coded part keeps the parity.
    __m256i const one = _mm256_set1_epi32(1);
    __m256i const over = _mm256_sub_epi32(level, p.escape_start);
    __m256i const escapes = _mm256_cmpgt_epi32(_mm256_add_epi32(over, one), _mm256_setzero_si256());
    __m256i const coded = _mm256_blendv_epi8(
        level,
        _mm256_add_epi32(p.escape_start, _mm256_and_si256(over, one)),
        escapes
    );
    // `escape_rate` with its predictor at zero.
    __m256i const escape = _mm256_srli_epi32(over, 1);
    __m256i const prefix = _mm256_srli_epi32(escape, 1);
    __m256i const two = _mm256_set1_epi32(2);
    __m256i const length =
        bit_width_of(_mm256_sub_epi32(escape, _mm256_set1_epi32(escape_long_bias)));
    __m256i const bits = _mm256_blendv_epi8(
        _mm256_add_epi32(_mm256_slli_epi32(length, 1), two),
        _mm256_add_epi32(prefix, two),
        _mm256_cmpgt_epi32(_mm256_set1_epi32(escape_prefix_max), prefix)
    );
    __m256i const rate =
        _mm256_add_epi32(p.sign, _mm256_and_si256(_mm256_slli_epi32(bits, rate_bits), escapes));
    __m256i const cost = _mm256_add_epi32(
        distortion,
        _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(rate, block.lambda), _mm256_set1_epi32(1 << 14)),
            15
        )
    );
    __m256i const none = _mm256_set1_epi32(no_candidate);
    return {
        .coded = coded,
        .fixed = _mm256_blendv_epi8(
            _mm256_min_epu32(cost, none),
            none,
            _mm256_cmpeq_epi32(level, _mm256_setzero_si256())
        ),
    };
}

// The words `a` to `d` of every lane in turn: eight entries of four words.
[[gnu::always_inline]] inline void store_entries(
    uint16_t* const out,
    __m256i const a,
    __m256i const b,
    __m256i const c,
    __m256i const d
) {
    __m256i const first = _mm256_or_si256(a, _mm256_slli_epi32(b, 16));
    __m256i const second = _mm256_or_si256(c, _mm256_slli_epi32(d, 16));
    // Entries 0, 1, 4 and 5, and the others.
    __m256i const low = _mm256_unpacklo_epi32(first, second);
    __m256i const high = _mm256_unpackhi_epi32(first, second);
    yy_storeu_256(out, _mm256_permute2x128_si256(low, high, 0x20));
    yy_storeu_256(out + entry_lanes, _mm256_permute2x128_si256(low, high, 0x31));
}

// The candidate levels of each position, in the candidate order.
struct Levels {
    __m256i even0;
    __m256i even1;
    __m256i odd0;
    __m256i odd1;
};

[[nodiscard, gnu::always_inline]] inline Levels levels_of(__m256i const scaled) {
    auto const rounded =
        [&] [[gnu::always_inline]] (int const offset, int const odd, int32_t const largest) {
            return _mm256_min_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(
                        _mm256_srli_epi32(_mm256_add_epi32(scaled, _mm256_set1_epi32(offset)), 10),
                        1
                    ),
                    _mm256_set1_epi32(odd)
                ),
                _mm256_set1_epi32(largest)
            );
        };
    return {
        .even0 = rounded(512, 0, largest_level[0]),
        .even1 = rounded(768, 0, largest_level[1]),
        .odd0 = rounded(0, 1, largest_level[2]),
        .odd1 = rounded(256, 1, largest_level[3]),
    };
}

} // namespace

void tcq_block_candidates(TcqBlockArgs const& args, TcqBlockScratch& scratch) {
    TcqBlockSetup const& setup = scratch.setup;
    Block const block = block_of(args, setup);
    __m256i const cap = _mm256_set1_epi32(static_cast<int>(max_distortion));
    size_t const full = full_width_end(args);
    for (size_t first = 0; std::cmp_less(first, setup.extent); first += register_lanes) {
        if (first >= full && (first & 16U) != 0) {
            continue;
        }
        Positions const p = positions_of(args, setup, block, first);
        Levels const levels = levels_of(p.scaled);
        __m256i const error0 = error_of(block, p, levels.even0, 0);
        __m256i const error1 = error_of(block, p, levels.even1, 1);
        __m256i const error2 = error_of(block, p, levels.odd0, 2);
        __m256i const error3 = error_of(block, p, levels.odd1, 3);
        __m256i const error_zero = _mm256_sll_epi32(p.magnitude, block.scale);
        // Errors wider than `error_bits` drop the bits the widest has too many.
        __m256i const widest = _mm256_max_epu32(
            _mm256_max_epu32(_mm256_max_epu32(error0, error1), _mm256_max_epu32(error2, error3)),
            error_zero
        );
        __m256i const narrow = bit_width_of(_mm256_srli_epi32(widest, error_bits));
        __m256i const lift =
            _mm256_min_epi32(_mm256_slli_epi32(narrow, 1), _mm256_set1_epi32(max_lift));
        Wide const units0 = units_of(block, _mm256_srlv_epi32(error0, narrow));
        Wide const units1 = units_of(block, _mm256_srlv_epi32(error1, narrow));
        Wide const units2 = units_of(block, _mm256_srlv_epi32(error2, narrow));
        Wide const units3 = units_of(block, _mm256_srlv_epi32(error3, narrow));
        Wide const units_zero = units_of(block, _mm256_srlv_epi32(error_zero, narrow));
        // The cheapest choice: zero, or a candidate that is not level 0 (an odd level never
        // is).
        Wide const even =
            cheaper_of(cheaper_of(units_zero, units0, levels.even0), units1, levels.even1);
        Wide const reference{
            .even = min_64(even.even, min_64(units2.even, units3.even)),
            .odd = min_64(even.odd, min_64(units2.odd, units3.odd)),
        };
        auto const against = [&] [[gnu::always_inline]] (Wide const& units) {
            return _mm256_min_epu32(_mm256_sllv_epi32(over_of(units, reference), lift), cap);
        };
        Candidate const even0 = candidate_of(block, p, levels.even0, against(units0));
        Candidate const even1 = candidate_of(block, p, levels.even1, against(units1));
        Candidate const odd0 = candidate_of(block, p, levels.odd0, against(units2));
        Candidate const odd1 = candidate_of(block, p, levels.odd1, against(units3));
        // Eight values of at most 15 bits, as words.
        __m256i const zero = against(units_zero);
        __m256i const packed = _mm256_packus_epi32(zero, zero);
        xx_storeu_128(
            scratch.zero.data() + first,
            _mm_unpacklo_epi64(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1))
        );
        store_entries(
            scratch.coded[first].data(),
            even0.coded,
            even1.coded,
            odd0.coded,
            odd1.coded
        );
        store_entries(
            scratch.fixed[first].data(),
            even0.fixed,
            even1.fixed,
            odd0.fixed,
            odd1.fixed
        );
    }
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
