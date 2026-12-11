// AVX-512 variant of the walk of the whole-block TCQ search (tcq_block_search.cpp is its
// specification; tcq_block_search.hpp describes the search).
//
// A step of the scalar walk costs each lane's three choices with that lane's own contexts,
// which makes one long chain of every coefficient: the survivors pick the views, the views
// the contexts, the contexts the rates, and the rates the next survivors. Here the rates are
// taken off that chain. A lane's contexts depend only on the column of the views it descends
// from, and there are sixteen columns (eight of them real, the others zero), so a step first
// costs zero, the even and the odd level for every column and both quantizers: 32 words a
// register, the word of column v and quantizer q at 2v + q. That work depends on nothing the
// previous step decided. The chain is then one table look-up by each lane's column
// (`vpermw`), an addition and a comparison.
//
// The rate tables of an anti-diagonal fit registers too: scaled to cost units once per block
// (`pmulhrsw`, the rounding of the scalar `scaled_rate`), the `coeff_base` rows of a region
// are at most 128 words and the `coeff_br` rows 28, so a rate is a `vpermi2w` away.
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
#include <cstring>
#include <utility>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx512 {

namespace {

using namespace tcq_block;

constexpr size_t register_words = 32;

static_assert(sizeof(CoeffRateTables{}.base[0]) == base_words * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.base_lf[0]) == base_lf_words * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.br) == range_rows * br_cdf_size * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.br_lf) == 2 * range_rows * br_cdf_size * sizeof(uint16_t));

// Where each word of a `coeff_br` table (tcq_block_common.hpp) comes from.
struct RangeLayout {
    std::array<uint16_t, 2 * register_words> source{};
    uint64_t live = 0;
};

constexpr RangeLayout range_layout = [] {
    RangeLayout layout;
    for (size_t row = 0; row < range_rows; ++row) {
        for (size_t symbol = 0; symbol < br_cdf_size; ++symbol) {
            size_t const word = (row * range_slots) + range_first_slot + symbol;
            layout.source[word] = static_cast<uint16_t>((row * br_cdf_size) + symbol);
            layout.live |= uint64_t{1} << word;
        }
    }
    return layout;
}();

// The rate tables of a block in cost units.
struct ScaledTables {
    alignas(64) std::array<uint16_t, base_words> base;
    alignas(64) std::array<uint16_t, 13 * register_words> base_lf;
    // `coeff_br`, then the two halves of `coeff_br_lf`.
    alignas(64) std::array<std::array<uint16_t, 2 * register_words>, 3> range;
};

void scale_range(uint16_t const* const rows, __m512i const lambda, uint16_t* const out) {
    __m512i const scaled = _mm512_mulhrs_epi16(
        _mm512_maskz_loadu_epi16(lanes_mask_16(range_rows * br_cdf_size), rows),
        lambda
    );
    for (size_t half = 0; half < 2; ++half) {
        _mm512_store_si512(
            out + (half * register_words),
            _mm512_maskz_permutexvar_epi16(
                static_cast<__mmask32>(range_layout.live >> (half * register_words)),
                zz_loadu_512(range_layout.source.data() + (half * register_words)),
                scaled
            )
        );
    }
}

void scale_tables(
    CoeffRateTables const& t,
    size_t const txs,
    int32_t const units,
    ScaledTables& out
) {
    __m512i const lambda = _mm512_set1_epi16(static_cast<int16_t>(units));
    uint16_t const* const base = t.base[txs][0][0].data();
    for (size_t at = 0; at < base_words; at += register_words) {
        _mm512_store_si512(
            out.base.data() + at,
            _mm512_mulhrs_epi16(zz_loadu_512(base + at), lambda)
        );
    }
    uint16_t const* const base_lf = t.base_lf[txs][0][0].data();
    for (size_t at = 0; at < base_lf_words; at += register_words) {
        _mm512_store_si512(
            out.base_lf.data() + at,
            _mm512_mulhrs_epi16(
                _mm512_maskz_loadu_epi16(lanes_mask_16(base_lf_words - at), base_lf + at),
                lambda
            )
        );
    }
    scale_range(t.br[0].data(), lambda, out.range[0].data());
    scale_range(t.br_lf[0].data(), lambda, out.range[1].data());
    scale_range(t.br_lf[range_rows].data(), lambda, out.range[2].data());
}

// What a step reads of its anti-diagonal's region.
struct Diagonal {
    // `coeff_base` words from the region's first context, by
    // context * stride + quantizer * symbols + symbol. Two registers hold the regions of at
    // most 64 words, four the two that are wider.
    __m512i base0;
    __m512i base1;
    __m512i base2;
    __m512i base3;
    __m512i range0;
    __m512i range1;
    __m512i stride; // per 32-bit lane: the stride in both words
    __m512i quantizer; // per 32-bit lane: 0 and `symbols` (the words of a column)
    __m512i base_cap; // 16-bit lanes
    __m512i range_bias; // 16-bit lanes: `base_cap - 3`
    __m128i near_cap; // bytes
    __m128i base_max; // bytes
    bool wide;
};

[[nodiscard]] Diagonal diagonal_of(ScaledTables const& tables, ContextRegion const& region) {
    int const stride = region.lf ? base_lf_stride : base_stride;
    uint16_t const* const base = (region.lf ? tables.base_lf.data() : tables.base.data())
                                 + (idx(region.base_first) * idx(stride));
    auto const& range = tables.range[range_table_of(region)];
    // The contexts of the region, each `stride` words.
    bool const wide = (region.base_max + 1) * stride > 2 * static_cast<int>(register_words);
    __m512i const none = _mm512_setzero_si512();
    return {
        .base0 = zz_loadu_512(base),
        .base1 = zz_loadu_512(base + register_words),
        .base2 = wide ? zz_loadu_512(base + (2 * register_words)) : none,
        .base3 = wide ? zz_loadu_512(base + (3 * register_words)) : none,
        .range0 = _mm512_load_si512(range.data()),
        .range1 = _mm512_load_si512(range.data() + register_words),
        .stride = _mm512_set1_epi32(stride * 0x10001),
        .quantizer = _mm512_set1_epi32((stride / 2) << 16),
        .base_cap = _mm512_set1_epi16(static_cast<int16_t>(region.base_cap)),
        .range_bias = _mm512_set1_epi16(static_cast<int16_t>(region.base_cap - range_first_slot)),
        .near_cap = _mm_set1_epi8(static_cast<int8_t>(region.near_cap)),
        .base_max = _mm_set1_epi8(static_cast<int8_t>(region.base_max)),
        .wide = wide,
    };
}

template<bool Wide>
[[nodiscard, gnu::always_inline]] inline __m512i base_rate(Diagonal const& d, __m512i const index) {
    __m512i const low = _mm512_permutex2var_epi16(d.base0, index, d.base1);
    if (!Wide) {
        return low;
    }
    __m512i const high = _mm512_permutex2var_epi16(d.base2, index, d.base3);
    return _mm512_mask_mov_epi16(
        low,
        _mm512_test_epi16_mask(index, _mm512_set1_epi16(2 * register_words)),
        high
    );
}

[[nodiscard, gnu::always_inline]] inline int load_i32(void const* const p) {
    int value = 0;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

// Eight bytes, in the low half of a register and from it.
[[nodiscard, gnu::always_inline]] inline __m128i load_64(void const* const p) {
    int64_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return _mm_cvtsi64_si128(value);
}

[[gnu::always_inline]] inline void store_64(void* const p, __m128i const v) {
    int64_t const value = _mm_cvtsi128_si64(v);
    std::memcpy(p, &value, sizeof(value));
}

// The word of each 32-bit lane of `index` (its low word) in `table`, as a 32-bit lane.
[[nodiscard, gnu::always_inline]] inline __m256i lane_words(
    __m256i const index,
    __m512i const table
) {
    return _mm512_castsi512_si256(
        _mm512_maskz_permutexvar_epi16(0x5555U, _mm512_zextsi256_si512(index), table)
    );
}

// The lanes of the walk: each path's cost, twice the column of the views it descends from
// plus the lane's quantizer, which is the word of that column in a step's tables, and the
// zero cost of the scan indices walked.
struct Lanes {
    __m256i cost;
    __m256i column;
    uint32_t taken;
};

// An anti-diagonal: its scan indices `low` to `high`, and the views of the two after it.
struct Stretch {
    int16_t const* scan;
    int bwl;
    int low;
    int high;
    uint8_t* above;
    uint8_t* beyond;
};

// The costs of a coefficient's choices for every column and both quantizers, and the level
// behind the first: zero or the even level, whichever is cheaper (zero on a tie), and the odd
// level.
struct Choices {
    __m512i even_or_zero;
    __m512i with_odd;
    __m512i kept_level;
    __m512i odd_level;
};

template<bool Wide>
[[nodiscard, gnu::always_inline]] inline Choices choices_of(
    Diagonal const& d,
    TcqBlockScratch const& scratch,
    size_t const pos,
    uint8_t const* const above,
    uint8_t const* const beyond
) {
    __m128i const zero = _mm_setzero_si128();
    __m128i const range_cap = _mm_set1_epi8(max_val_br_ctx);
    __m128i const range_max = _mm_set1_epi8(range_ctx_max);
    __m512i const range_stride = _mm512_set1_epi32(static_cast<int>(range_slots) * 0x10001);
    // The contexts of every column.
    __m128i const a0 = xx_loadu_128(above);
    __m128i const a1 = xx_loadu_128(above + 16);
    __m128i const b0 = xx_loadu_128(beyond);
    __m128i const b1 = xx_loadu_128(beyond + 16);
    __m128i const b2 = xx_loadu_128(beyond + 32);
    __m128i const sum = _mm_add_epi8(
        _mm_add_epi8(
            _mm_add_epi8(_mm_min_epu8(a0, d.near_cap), _mm_min_epu8(a1, d.near_cap)),
            _mm_add_epi8(_mm_min_epu8(b0, d.near_cap), _mm_min_epu8(b1, d.near_cap))
        ),
        _mm_min_epu8(b2, d.near_cap)
    );
    __m128i const range_sum = _mm_add_epi8(
        _mm_add_epi8(_mm_min_epu8(a0, range_cap), _mm_min_epu8(a1, range_cap)),
        _mm_min_epu8(b1, range_cap)
    );
    __m128i const base_ctx = _mm_min_epu8(_mm_avg_epu8(sum, zero), d.base_max);
    __m128i const range_ctx = _mm_min_epu8(_mm_avg_epu8(range_sum, zero), range_max);
    // The words of each column's rates: quantizer 0, then quantizer 1.
    __m512i const base_at =
        _mm512_add_epi32(_mm512_mullo_epi32(_mm512_cvtepu8_epi32(base_ctx), d.stride), d.quantizer);
    __m512i const range_at = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(range_ctx), range_stride);
    // The candidates of both quantizers, as the two words of every 32-bit lane.
    uint16_t const* const coded = scratch.coded[pos].data();
    uint16_t const* const fixed = scratch.fixed[pos].data();
    __m512i const even_level = _mm512_set1_epi32(load_i32(coded));
    __m512i const odd_level = _mm512_set1_epi32(load_i32(coded + 2));
    __m512i const with_zero = _mm512_adds_epu16(
        base_rate<Wide>(d, base_at),
        _mm512_set1_epi16(static_cast<int16_t>(scratch.zero[pos]))
    );
    auto const candidate =
        [&] [[gnu::always_inline]] (__m512i const level, uint16_t const* const cost_at) {
            __m512i const base =
                base_rate<Wide>(d, _mm512_add_epi16(base_at, _mm512_min_epu16(level, d.base_cap)));
            __m512i const range = _mm512_permutex2var_epi16(
                d.range0,
                _mm512_add_epi16(range_at, _mm512_subs_epu16(level, d.range_bias)),
                d.range1
            );
            return _mm512_adds_epu16(
                _mm512_adds_epu16(base, range),
                _mm512_set1_epi32(load_i32(cost_at))
            );
        };
    __m512i const with_even = candidate(even_level, fixed);
    return {
        .even_or_zero = _mm512_min_epu16(with_even, with_zero),
        .with_odd = candidate(odd_level, fixed + 2),
        .kept_level =
            _mm512_maskz_mov_epi16(_mm512_cmplt_epu16_mask(with_even, with_zero), even_level),
        .odd_level = odd_level,
    };
}

// The scan indices of an anti-diagonal, the highest first.
template<bool Wide>
[[gnu::always_inline]] inline void walk_diagonal(
    Diagonal const& d,
    TcqBlockScratch& scratch,
    Stretch const& stretch,
    Lanes& lanes
) {
    __m256i const from_even = _mm256_cvtepu8_epi32(load_64(even_source.data()));
    __m256i const from_odd = _mm256_cvtepu8_epi32(load_64(odd_source.data()));
    // A source lane's quantizer is `lane & 1` of where it goes, and the lane's own is
    // `lane >> 2`.
    __m256i const requantize = _mm256_setr_epi32(0, 1, 0, 1, 1, 0, 1, 0);
    __m256i const odd_word = _mm256_setr_epi32(0, 16, 0, 16, 0, 16, 0, 16);
    __m256i const not_start =
        _mm256_setr_epi32(0, INT32_MAX, 0, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX);
    __m256i const start_column = _mm256_set1_epi32(2 * no_view);
    __m256i const start_from = _mm256_set1_epi32(start_mark);
    __m256i cost = lanes.cost;
    __m256i column = lanes.column;
    uint32_t taken = lanes.taken;
    for (int c = stretch.high; c >= stretch.low; --c) {
        auto const at = idx(c);
        auto const pos = idx(stretch.scan[at]);
        size_t const row = (pos >> static_cast<unsigned>(stretch.bwl)) * 16;
        Choices const choices =
            choices_of<Wide>(d, scratch, pos, stretch.above + row, stretch.beyond + row);

        // Each lane's two sources, by the column they descend from.
        __m256i const column_even = _mm256_permutevar8x32_epi32(column, from_even);
        __m256i const column_odd = _mm256_permutevar8x32_epi32(column, from_odd);
        __m256i const through_even = _mm256_add_epi32(
            _mm256_permutevar8x32_epi32(cost, from_even),
            lane_words(column_even, choices.even_or_zero)
        );
        __m256i const through_odd = _mm256_add_epi32(
            _mm256_permutevar8x32_epi32(cost, from_odd),
            lane_words(column_odd, choices.with_odd)
        );
        __m256i const takes_odd = _mm256_cmpgt_epi32(through_even, through_odd);
        __m256i const survivor = _mm256_min_epi32(through_even, through_odd);
        // A path that starts here, into lanes 0 and 2.
        __m256i const start = _mm256_or_si256(
            _mm256_add_epi32(
                _mm256_zextsi128_si256(_mm_cvtepu32_epi64(load_64(scratch.start[at].data()))),
                _mm256_maskz_set1_epi32(0x05U, static_cast<int>(taken))
            ),
            not_start
        );
        __m256i const starts = _mm256_cmpgt_epi32(survivor, start);
        cost = _mm256_min_epi32(survivor, start);
        column = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                _mm256_xor_si256(column_even, requantize),
                _mm256_xor_si256(column_odd, requantize),
                takes_odd
            ),
            start_column,
            starts
        );
        // What the trace back reads: where each survivor came from, and its level.
        __m256i const from = _mm256_blendv_epi8(
            _mm256_blendv_epi8(from_even, from_odd, takes_odd),
            start_from,
            starts
        );
        __m256i const level = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                lane_words(column_even, choices.kept_level),
                _mm256_srlv_epi32(_mm512_castsi512_si256(choices.odd_level), odd_word),
                takes_odd
            ),
            // The candidates in 32-bit lanes: the even level of quantizer 0 in lane 0, its
            // odd level in lane 2.
            _mm256_zextsi128_si256(_mm_cvtepu16_epi32(load_64(scratch.coded[pos].data()))),
            starts
        );
        store_64(scratch.from[at].data(), _mm256_cvtepi32_epi8(from));
        store_64(scratch.level[at].data(), _mm256_cvtepi32_epi8(level));
        taken += scratch.zero[pos];
    }
    lanes.cost = cost;
    lanes.column = column;
    lanes.taken = taken;
}

// After an anti-diagonal: the nearer view read through the column each lane descends from,
// and each lane's levels on the anti-diagonal in the farther one.
void rebuild(
    TcqBlockScratch const& scratch,
    Stretch const& stretch,
    size_t const rows,
    __m256i const column
) {
    uint8_t* const carried = stretch.above;
    uint8_t* const fresh = stretch.beyond;
    // The first eight bytes of a row are the lanes; the others stay zero.
    __m128i const outside =
        _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -128, -128, -128, -128, -128, -128, -128, -128);
    __m512i const through = _mm512_broadcast_i32x4(
        _mm_or_si128(_mm256_cvtepi32_epi8(_mm256_srli_epi32(column, 1)), outside)
    );
    for (size_t row = 0; row < rows; row += 4) {
        _mm512_store_si512(
            carried + (row * 16),
            _mm512_shuffle_epi8(_mm512_load_si512(carried + (row * 16)), through)
        );
        _mm512_store_si512(fresh + (row * 16), _mm512_setzero_si512());
    }
    // Byte 8 of a level row is zero and byte 8 of a source row is 8: a path that has started
    // stays there and reads no level.
    __m128i const ended = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8);
    __m128i at = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8);
    for (int c = stretch.low; c <= stretch.high; ++c) {
        size_t const row = idx(stretch.scan[idx(c)] >> stretch.bwl) * 16;
        __m128i const level = load_64(scratch.level[idx(c)].data());
        __m128i const from = _mm_or_si128(load_64(scratch.from[idx(c)].data()), ended);
        xx_storeu_128(fresh + row, _mm_shuffle_epi8(level, at));
        at = _mm_shuffle_epi8(from, at);
    }
}

[[nodiscard]] int diagonal_at(int16_t const* const scan, int const bwl, int const c) {
    int const pos = scan[idx(c)];
    int const row = pos >> bwl;
    return row + (pos - (row << bwl));
}

} // namespace

void tcq_block_walk(TcqBlockArgs const& args, TcqBlockScratch& scratch) {
    Lanes lanes{
        .cost = _mm256_set1_epi32(dead_cost),
        .column = _mm256_setr_epi32(16, 16, 16, 16, 17, 17, 17, 17),
        .taken = 0,
    };
    yy_storeu_256(scratch.cost.data(), lanes.cost);
    if (args.end == 0) {
        return;
    }
    CoeffRateContext const& ctx = *args.rate;
    auto const rows = static_cast<size_t>(scratch.setup.rows);
    std::array<uint8_t*, 2> const views{scratch.views[0][0].data(), scratch.views[1][0].data()};
    for (uint8_t* const view : views) {
        for (size_t row = 0; row < rows; row += 4) {
            _mm512_store_si512(view + (row * 16), _mm512_setzero_si512());
        }
    }
    // Written before it is read; clearing it would cost more than the short blocks' walk.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] ScaledTables tables;
    scale_tables(*ctx.tables, static_cast<size_t>(ctx.txs_ctx), scratch.setup.lambda, tables);

    Stretch stretch{
        .scan = ctx.scan.scan.data(),
        .bwl = ctx.bwl,
        .low = 0,
        .high = args.end - 1,
        .above = views[0],
        .beyond = views[1],
    };
    while (true) {
        int const diagonal = diagonal_at(stretch.scan, stretch.bwl, stretch.high);
        stretch.low = stretch.high;
        while (stretch.low > 0
               && diagonal_at(stretch.scan, stretch.bwl, stretch.low - 1) == diagonal) {
            --stretch.low;
        }
        Diagonal const d = diagonal_of(tables, region_of(diagonal));
        if (d.wide) {
            walk_diagonal<true>(d, scratch, stretch, lanes);
        } else {
            walk_diagonal<false>(d, scratch, stretch, lanes);
        }
        if (stretch.low == 0) {
            break;
        }
        rebuild(scratch, stretch, rows, lanes.column);
        lanes.column = _mm256_setr_epi32(0, 2, 4, 6, 9, 11, 13, 15);
        std::swap(stretch.above, stretch.beyond);
        stretch.high = stretch.low - 1;
    }
    yy_storeu_256(scratch.cost.data(), lanes.cost);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
