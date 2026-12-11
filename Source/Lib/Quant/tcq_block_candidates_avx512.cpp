// AVX-512 variant of the candidates of the whole-block TCQ search (tcq_block_search.cpp is its
// specification; tcq_block_search.hpp describes the search).
//
// Sixteen raster positions a register, one 32-bit lane each. Nothing of a position depends on
// another, so the scalar loop becomes straight-line code: the four candidate levels, the
// decoder's reconstruction of each, the five squared errors in 64 bits (the even and the odd
// lanes in turn), the split of each level into its coded part and its escape.
//
// Written for this codebase.

#include "Dsp/synonyms_avx512.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Quant/tcq_block_common.hpp"
#include "Quant/tcq_block_search.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx512 {

namespace {

using namespace tcq_block;

constexpr int register_lanes = 16;
// The 16-bit entries of the positions of half a register: four per position.
constexpr ptrdiff_t entry_lanes = ptrdiff_t{2} * register_lanes;
constexpr int rate_bits = 9; // a bit is 2^9 of a rate
static_assert(Rate::bits(1).value == 1 << rate_bits);

// What every register of a block is costed with.
struct Block {
    __m512i top; // the decoder's largest magnitude of a coefficient that is not negative
    __m512i multiplier; // 64-bit lanes
    __m512i half; // 64-bit lanes
    __m512i lambda;
    __m128i down; // shift counts
    __m128i reconstruct;
    __m128i scale;
};

[[nodiscard]] Block block_of(TcqBlockArgs const& args, TcqBlockSetup const& setup) {
    return {
        .top = _mm512_set1_epi32((1 << (7 + bit_count(args.depth))) - 1),
        .multiplier = _mm512_set1_epi64(setup.multiplier),
        .half = _mm512_set1_epi64(int64_t{1} << (setup.down - 1)),
        .lambda = _mm512_set1_epi32(setup.lambda),
        .down = _mm_cvtsi32_si128(setup.down),
        .reconstruct = _mm_cvtsi32_si128(quant_table_bits + args.log_scale + 1),
        .scale = _mm_cvtsi32_si128(args.log_scale),
    };
}

// The sixteen positions of a register.
struct Positions {
    __m512i magnitude;
    __m512i top; // the decoder's largest magnitude of each coefficient
    __m512i step;
    __m512i scaled; // clamped to `max_scaled`
    __m512i sign; // the rate of each sign
    __m512i escape_start;
};

[[nodiscard, gnu::always_inline]] inline Positions positions_of(
    TcqBlockArgs const& args,
    TcqBlockSetup const& setup,
    Block const& block,
    size_t const first
) {
    __m512i const value = zz_loadu_512(args.coeff.data() + first);
    // The DC, with a step and a sign rate of its own.
    __mmask16 const dc = first == 0 ? 1 : 0;
    __m512i const largest = _mm512_set1_epi64(max_scaled);
    __m512i const position = _mm512_add_epi32(
        _mm512_set1_epi32(static_cast<int>(first)),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    );
    int const bwl = args.rate->bwl;
    __m512i const diagonal = _mm512_add_epi32(
        _mm512_srl_epi32(position, _mm_cvtsi32_si128(bwl)),
        _mm512_and_si512(position, _mm512_set1_epi32((1 << bwl) - 1))
    );
    return {
        .magnitude = _mm512_abs_epi32(value),
        .top = _mm512_sub_epi32(block.top, _mm512_srai_epi32(value, 31)),
        .step =
            args.step.empty()
                ? _mm512_mask_set1_epi32(_mm512_set1_epi32(args.dequant[1]), dc, args.dequant[0])
                : zz_loadu_512(args.step.data() + first),
        .scaled = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm512_cvtepi64_epi32(
                _mm512_min_epu64(zz_loadu_512(args.scaled.data() + first), largest)
            )),
            _mm512_cvtepi64_epi32(_mm512_min_epu64(
                zz_loadu_512(args.scaled.data() + first + (register_lanes / 2)),
                largest
            )),
            1
        ),
        .sign = _mm512_mask_set1_epi32(_mm512_set1_epi32(1 << rate_bits), dc, setup.dc_sign),
        .escape_start = _mm512_mask_blend_epi32(
            _mm512_cmplt_epi32_mask(diagonal, _mm512_set1_epi32(lf_diagonals)),
            _mm512_set1_epi32(escape_start),
            _mm512_set1_epi32(escape_start_lf)
        ),
    };
}

// The error of candidate `slot` at `level` as `rd_cost` squares it.
[[nodiscard, gnu::always_inline]] inline __m512i error_of(
    Block const& block,
    Positions const& p,
    __m512i const level,
    int const slot
) {
    // Odd slots of the candidate order are quantizer 1, which sits a half step lower.
    __m512i const index =
        _mm512_sub_epi32(_mm512_slli_epi32(level, 1), _mm512_set1_epi32(slot & 1));
    __m512i const masked =
        _mm512_and_si512(_mm512_mullo_epi32(index, p.step), _mm512_set1_epi32(product_mask));
    __m512i const reconstruction = _mm512_min_epu32(
        _mm512_srl_epi32(
            _mm512_add_epi32(masked, _mm512_set1_epi32(1 << (quant_table_bits - 1))),
            block.reconstruct
        ),
        p.top
    );
    return _mm512_sll_epi32(
        _mm512_sub_epi32(
            _mm512_max_epu32(p.magnitude, reconstruction),
            _mm512_min_epu32(p.magnitude, reconstruction)
        ),
        block.scale
    );
}

// A value of 64 bits for each 32-bit lane: of the even lanes and of the odd ones.
struct Wide {
    __m512i even;
    __m512i odd;
};

// A narrowed error squared, in units.
[[nodiscard, gnu::always_inline]] inline Wide units_of(Block const& block, __m512i const error) {
    __m512i const square = _mm512_mullo_epi32(error, error);
    // The squares in the low halves of the 64-bit lanes.
    auto const scaled = [&] [[gnu::always_inline]] (__m512i const squares) {
        return _mm512_srl_epi64(
            _mm512_add_epi64(_mm512_mul_epu32(squares, block.multiplier), block.half),
            block.down
        );
    };
    return {.even = scaled(square), .odd = scaled(_mm512_srli_epi64(square, 32))};
}

// The smaller of `reference` and `units` where `level` is not 0, else `reference`.
[[nodiscard, gnu::always_inline]] inline Wide cheaper_of(
    Wide const& reference,
    Wide const& units,
    __m512i const level
) {
    __m512i const even_lanes = _mm512_set1_epi64(UINT32_MAX);
    return {
        .even = _mm512_mask_min_epu64(
            reference.even,
            _mm512_test_epi64_mask(level, even_lanes),
            reference.even,
            units.even
        ),
        .odd = _mm512_mask_min_epu64(
            reference.odd,
            _mm512_test_epi64_mask(level, _mm512_slli_epi64(even_lanes, 32)),
            reference.odd,
            units.odd
        ),
    };
}

// What `units` cost more than `reference`, as at most `max_distortion`, in 32-bit lanes.
[[nodiscard, gnu::always_inline]] inline __m512i over_of(Wide const& units, Wide const& reference) {
    __m512i const cap = _mm512_set1_epi64(max_distortion);
    auto const over = [&] [[gnu::always_inline]] (__m512i const u, __m512i const r) {
        return _mm512_min_epu64(_mm512_sub_epi64(_mm512_max_epu64(u, r), r), cap);
    };
    return _mm512_or_si512(
        over(units.even, reference.even),
        _mm512_slli_epi64(over(units.odd, reference.odd), 32)
    );
}

// The coded part of each level and the cost of the candidate without its `coeff_base` and
// `coeff_br` rates.
struct Candidate {
    __m512i coded;
    __m512i fixed;
};

[[nodiscard, gnu::always_inline]] inline Candidate candidate_of(
    Block const& block,
    Positions const& p,
    __m512i const level,
    __m512i const distortion
) {
    // `split_level` with TCQ: from the start of the escape the coded part keeps the parity.
    __mmask16 const escapes = _mm512_cmpge_epi32_mask(level, p.escape_start);
    __m512i const over = _mm512_sub_epi32(level, p.escape_start);
    __m512i const coded = _mm512_mask_add_epi32(
        level,
        escapes,
        p.escape_start,
        _mm512_and_si512(over, _mm512_set1_epi32(1))
    );
    // `escape_rate` with its predictor at zero.
    __m512i const escape = _mm512_srli_epi32(over, 1);
    __m512i const prefix = _mm512_srli_epi32(escape, 1);
    __m512i const two = _mm512_set1_epi32(2);
    __m512i const length = _mm512_sub_epi32(
        _mm512_set1_epi32(32),
        _mm512_lzcnt_epi32(_mm512_sub_epi32(escape, _mm512_set1_epi32(escape_long_bias)))
    );
    __m512i const bits = _mm512_mask_blend_epi32(
        _mm512_cmplt_epi32_mask(prefix, _mm512_set1_epi32(escape_prefix_max)),
        _mm512_add_epi32(_mm512_slli_epi32(length, 1), two),
        _mm512_add_epi32(prefix, two)
    );
    __m512i const rate =
        _mm512_add_epi32(p.sign, _mm512_maskz_slli_epi32(escapes, bits, rate_bits));
    __m512i const cost = _mm512_add_epi32(
        distortion,
        _mm512_srli_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(rate, block.lambda), _mm512_set1_epi32(1 << 14)),
            15
        )
    );
    __m512i const none = _mm512_set1_epi32(no_candidate);
    return {
        .coded = coded,
        .fixed = _mm512_mask_mov_epi32(
            _mm512_min_epu32(cost, none),
            _mm512_testn_epi32_mask(level, level),
            none
        ),
    };
}

// The words `a` to `d` of every lane in turn: sixteen entries of four words.
[[gnu::always_inline]] inline void store_entries(
    uint16_t* const out,
    __m512i const a,
    __m512i const b,
    __m512i const c,
    __m512i const d
) {
    __m512i const first = _mm512_or_si512(a, _mm512_slli_epi32(b, 16));
    __m512i const second = _mm512_or_si512(c, _mm512_slli_epi32(d, 16));
    // Entries 0, 1, 4, 5, 8, 9, 12 and 13, and the others.
    __m512i const low = _mm512_unpacklo_epi32(first, second);
    __m512i const high = _mm512_unpackhi_epi32(first, second);
    zz_storeu_512(
        out,
        _mm512_permutex2var_epi64(low, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), high)
    );
    zz_storeu_512(
        out + entry_lanes,
        _mm512_permutex2var_epi64(low, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), high)
    );
}

// The candidate levels of each position, in the candidate order.
struct Levels {
    __m512i even0;
    __m512i even1;
    __m512i odd0;
    __m512i odd1;
};

[[nodiscard, gnu::always_inline]] inline Levels levels_of(__m512i const scaled) {
    auto const rounded =
        [&] [[gnu::always_inline]] (int const offset, int const odd, int32_t const largest) {
            return _mm512_min_epi32(
                _mm512_add_epi32(
                    _mm512_slli_epi32(
                        _mm512_srli_epi32(_mm512_add_epi32(scaled, _mm512_set1_epi32(offset)), 10),
                        1
                    ),
                    _mm512_set1_epi32(odd)
                ),
                _mm512_set1_epi32(largest)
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
    __m512i const cap = _mm512_set1_epi32(static_cast<int>(max_distortion));
    for (size_t first = 0; std::cmp_less(first, setup.extent); first += register_lanes) {
        Positions const p = positions_of(args, setup, block, first);
        Levels const levels = levels_of(p.scaled);
        __m512i const error0 = error_of(block, p, levels.even0, 0);
        __m512i const error1 = error_of(block, p, levels.even1, 1);
        __m512i const error2 = error_of(block, p, levels.odd0, 2);
        __m512i const error3 = error_of(block, p, levels.odd1, 3);
        __m512i const error_zero = _mm512_sll_epi32(p.magnitude, block.scale);
        // Errors wider than `error_bits` drop the bits the widest has too many.
        __m512i const widest = _mm512_max_epu32(
            _mm512_max_epu32(_mm512_max_epu32(error0, error1), _mm512_max_epu32(error2, error3)),
            error_zero
        );
        __m512i const narrow = _mm512_sub_epi32(
            _mm512_set1_epi32(32),
            _mm512_lzcnt_epi32(_mm512_srli_epi32(widest, error_bits))
        );
        __m512i const lift =
            _mm512_min_epi32(_mm512_slli_epi32(narrow, 1), _mm512_set1_epi32(max_lift));
        Wide const units0 = units_of(block, _mm512_srlv_epi32(error0, narrow));
        Wide const units1 = units_of(block, _mm512_srlv_epi32(error1, narrow));
        Wide const units2 = units_of(block, _mm512_srlv_epi32(error2, narrow));
        Wide const units3 = units_of(block, _mm512_srlv_epi32(error3, narrow));
        Wide const units_zero = units_of(block, _mm512_srlv_epi32(error_zero, narrow));
        // The cheapest choice: zero, or a candidate that is not level 0 (an odd level never
        // is).
        Wide const even =
            cheaper_of(cheaper_of(units_zero, units0, levels.even0), units1, levels.even1);
        Wide const reference{
            .even = _mm512_min_epu64(even.even, _mm512_min_epu64(units2.even, units3.even)),
            .odd = _mm512_min_epu64(even.odd, _mm512_min_epu64(units2.odd, units3.odd)),
        };
        auto const against = [&] [[gnu::always_inline]] (Wide const& units) {
            return _mm512_min_epu32(_mm512_sllv_epi32(over_of(units, reference), lift), cap);
        };
        Candidate const even0 = candidate_of(block, p, levels.even0, against(units0));
        Candidate const even1 = candidate_of(block, p, levels.even1, against(units1));
        Candidate const odd0 = candidate_of(block, p, levels.odd0, against(units2));
        Candidate const odd1 = candidate_of(block, p, levels.odd1, against(units3));
        yy_storeu_256(scratch.zero.data() + first, _mm512_cvtepi32_epi16(against(units_zero)));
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

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
