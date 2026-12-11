// AVX2 variant of the walk of the whole-block TCQ search (tcq_block_search.cpp is its
// specification; tcq_block_search.hpp describes the search).
//
// The eight lanes of the walk are the eight 32-bit lanes of a register, and a step is the
// scalar step on all of them: each lane's neighbours are its column of the five rows a
// context reads (`vpermd`), its rates come from the tables by gathers, and the survivors of
// the next lanes by a permutation of the two costs each lane ends with. The rate tables are
// scaled to cost units once per block, with the rounding of the scalar `scaled_rate`
// (`pmulhrsw`).
//
// Written for this codebase.

#include "Dsp/synonyms_avx2.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Quant/tcq_block_common.hpp"
#include "Quant/tcq_block_search.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

using namespace tcq_block;

constexpr size_t register_words = 16;

static_assert(sizeof(CoeffRateTables{}.base[0]) == base_words * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.base_lf[0]) == base_lf_words * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.br) == range_rows * br_cdf_size * sizeof(uint16_t));
static_assert(sizeof(CoeffRateTables{}.br_lf) == 2 * range_rows * br_cdf_size * sizeof(uint16_t));
static_assert(base_words % register_words == 0);

// The rate tables of a block in cost units. A gather reads the word after the one it wants
// too, so each table ends with a word of padding.
using ScaledRange = std::array<uint16_t, (range_rows * range_slots) + register_words>;

struct ScaledTables {
    alignas(32) std::array<uint16_t, base_words + register_words> base;
    alignas(32) std::array<uint16_t, base_lf_words + register_words> base_lf;
    // `coeff_br`, then the two halves of `coeff_br_lf`, in the layout of tcq_block_common.hpp.
    alignas(32) std::array<ScaledRange, 3> range;
};

// `count` rates from `rows` to `out` in cost units; `out` has room for whole registers.
void scale_rows(
    uint16_t const* const rows,
    size_t const count,
    __m256i const lambda,
    uint16_t* const out
) {
    size_t at = 0;
    for (; at + register_words <= count; at += register_words) {
        yy_storeu_256(out + at, _mm256_mulhrs_epi16(yy_loadu_256(rows + at), lambda));
    }
    if (at < count) {
        std::array<uint16_t, register_words> tail{};
        std::memcpy(tail.data(), rows + at, (count - at) * sizeof(uint16_t));
        yy_storeu_256(out + at, _mm256_mulhrs_epi16(yy_loadu_256(tail.data()), lambda));
    }
}

void scale_range(uint16_t const* const rows, __m256i const lambda, uint16_t* const out) {
    std::array<uint16_t, 2 * register_words> scaled{};
    scale_rows(rows, range_rows * br_cdf_size, lambda, scaled.data());
    std::memset(out, 0, ((range_rows * range_slots) + register_words) * sizeof(uint16_t));
    for (size_t row = 0; row < range_rows; ++row) {
        std::memcpy(
            out + (row * range_slots) + range_first_slot,
            scaled.data() + (row * br_cdf_size),
            br_cdf_size * sizeof(uint16_t)
        );
    }
}

void scale_tables(
    CoeffRateTables const& t,
    size_t const txs,
    int32_t const units,
    ScaledTables& out
) {
    __m256i const lambda = _mm256_set1_epi16(static_cast<int16_t>(units));
    scale_rows(t.base[txs][0][0].data(), base_words, lambda, out.base.data());
    scale_rows(t.base_lf[txs][0][0].data(), base_lf_words, lambda, out.base_lf.data());
    scale_range(t.br[0].data(), lambda, out.range[0].data());
    scale_range(t.br_lf[0].data(), lambda, out.range[1].data());
    scale_range(t.br_lf[range_rows].data(), lambda, out.range[2].data());
}

// What a step reads of its anti-diagonal's region.
struct Diagonal {
    // `coeff_base` words from the region's first context, by
    // context * stride + quantizer * symbols + symbol, and the `coeff_br` words.
    uint16_t const* base;
    uint16_t const* range;
    __m256i wide; // all ones where a context is 12 words, not 8
    __m256i quantizer; // per lane: 0 or `symbols`, by the lane's quantizer
    __m256i base_cap;
    __m256i range_bias; // `base_cap - range_first_slot`
    __m256i near_cap;
    __m256i base_max;
};

[[nodiscard]] Diagonal diagonal_of(ScaledTables const& tables, ContextRegion const& region) {
    int const stride = region.lf ? base_lf_stride : base_stride;
    int const symbols = stride / 2;
    return {
        .base = (region.lf ? tables.base_lf.data() : tables.base.data())
                + (idx(region.base_first) * idx(stride)),
        .range = tables.range[range_table_of(region)].data(),
        .wide = _mm256_set1_epi32(region.lf ? -1 : 0),
        .quantizer = _mm256_setr_epi32(0, 0, 0, 0, symbols, symbols, symbols, symbols),
        .base_cap = _mm256_set1_epi32(region.base_cap),
        .range_bias = _mm256_set1_epi32(region.base_cap - range_first_slot),
        .near_cap = _mm256_set1_epi32(region.near_cap),
        .base_max = _mm256_set1_epi32(region.base_max),
    };
}

// The word at each lane's index of `table`, as a 32-bit lane.
[[nodiscard, gnu::always_inline]] inline __m256i words(
    uint16_t const* const table,
    __m256i const index
) {
    // A gather of 32 bits at each word: the word and the one after it.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    int const* const base = reinterpret_cast<int const*>(table);
    return _mm256_and_si256(_mm256_i32gather_epi32(base, index, 2), _mm256_set1_epi32(0xFFFF));
}

// The two values of a pair of 16-bit words: the first in lanes 0 to 3 (quantizer 0), the
// second in lanes 4 to 7.
[[nodiscard, gnu::always_inline]] inline __m256i by_quantizer(uint16_t const* const pair) {
    return yy_setr_m128i(_mm_set1_epi32(pair[0]), _mm_set1_epi32(pair[1]));
}

// The low byte of each 32-bit lane.
[[nodiscard, gnu::always_inline]] inline __m128i lane_bytes(__m256i const lanes) {
    // Bytes 0, 4, 8 and 12 of each half, in its first four bytes.
    __m256i const packed = _mm256_shuffle_epi8(lanes, _mm256_set1_epi32(0x0C080400));
    return _mm_unpacklo_epi32(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1));
}

// The lanes of the walk: each path's cost, the column of the views it descends from
// (`no_view` for a path that started inside the anti-diagonal), and the zero cost of the scan
// indices walked.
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

// The costs of each lane's choices at a coefficient, and the level behind the first: zero or
// the even level, whichever is cheaper (zero on a tie), and the odd level.
struct Choices {
    __m256i even_or_zero;
    __m256i with_odd;
    __m256i kept_level;
};

[[nodiscard, gnu::always_inline]] inline Choices choices_of(
    Diagonal const& d,
    TcqBlockScratch const& scratch,
    size_t const pos,
    Stretch const& stretch,
    __m256i const column
) {
    __m256i const one = _mm256_set1_epi32(1);
    __m256i const range_cap = _mm256_set1_epi32(max_val_br_ctx);
    __m256i const saturated = _mm256_set1_epi32(no_candidate);
    size_t const row = (pos >> static_cast<unsigned>(stretch.bwl)) * 16;
    // Each lane's five neighbours: its column of the rows, zero for a path that started
    // inside the anti-diagonal.
    __m256i const has_view = _mm256_cmpgt_epi32(_mm256_set1_epi32(no_view), column);
    auto const neighbour = [&] [[gnu::always_inline]] (uint8_t const* const levels) {
        return _mm256_and_si256(
            _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(xx_loadl_64(levels)), column),
            has_view
        );
    };
    __m256i const a0 = neighbour(stretch.above + row);
    __m256i const a1 = neighbour(stretch.above + row + 16);
    __m256i const b0 = neighbour(stretch.beyond + row);
    __m256i const b1 = neighbour(stretch.beyond + row + 16);
    __m256i const b2 = neighbour(stretch.beyond + row + 32);
    __m256i const sum = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_add_epi32(_mm256_min_epi32(a0, d.near_cap), _mm256_min_epi32(a1, d.near_cap)),
            _mm256_add_epi32(_mm256_min_epi32(b0, d.near_cap), _mm256_min_epi32(b1, d.near_cap))
        ),
        _mm256_min_epi32(b2, d.near_cap)
    );
    __m256i const range_sum = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_min_epi32(a0, range_cap), _mm256_min_epi32(a1, range_cap)),
        _mm256_min_epi32(b1, range_cap)
    );
    __m256i const base_ctx =
        _mm256_min_epi32(_mm256_srli_epi32(_mm256_add_epi32(sum, one), 1), d.base_max);
    __m256i const range_ctx = _mm256_min_epi32(
        _mm256_srli_epi32(_mm256_add_epi32(range_sum, one), 1),
        _mm256_set1_epi32(range_ctx_max)
    );
    // The words of each lane's rates: 8 or 12 a context.
    __m256i const base_at = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_slli_epi32(base_ctx, 3),
            _mm256_and_si256(_mm256_slli_epi32(base_ctx, 2), d.wide)
        ),
        d.quantizer
    );
    __m256i const range_at = _mm256_slli_epi32(range_ctx, 3);
    // The candidates of each lane's quantizer.
    uint16_t const* const coded = scratch.coded[pos].data();
    uint16_t const* const fixed = scratch.fixed[pos].data();
    __m256i const even_level = by_quantizer(coded);
    auto const candidate =
        [&] [[gnu::always_inline]] (__m256i const level, uint16_t const* const cost_at) {
            __m256i const base =
                words(d.base, _mm256_add_epi32(base_at, _mm256_min_epi32(level, d.base_cap)));
            __m256i const range = words(
                d.range,
                _mm256_add_epi32(
                    range_at,
                    _mm256_sub_epi32(_mm256_max_epi32(level, d.range_bias), d.range_bias)
                )
            );
            return _mm256_min_epi32(
                _mm256_add_epi32(_mm256_add_epi32(base, range), by_quantizer(cost_at)),
                saturated
            );
        };
    __m256i const with_zero = _mm256_min_epi32(
        _mm256_add_epi32(words(d.base, base_at), _mm256_set1_epi32(scratch.zero[pos])),
        saturated
    );
    __m256i const with_even = candidate(even_level, fixed);
    return {
        .even_or_zero = _mm256_min_epi32(with_even, with_zero),
        .with_odd = candidate(by_quantizer(coded + 2), fixed + 2),
        .kept_level = _mm256_and_si256(_mm256_cmpgt_epi32(with_zero, with_even), even_level),
    };
}

// The scan indices of an anti-diagonal, the highest first.
[[gnu::always_inline]] inline void walk_diagonal(
    Diagonal const& d,
    TcqBlockScratch& scratch,
    Stretch const& stretch,
    Lanes& lanes
) {
    __m256i const from_even = _mm256_cvtepu8_epi32(xx_loadl_64(even_source.data()));
    __m256i const from_odd = _mm256_cvtepu8_epi32(xx_loadl_64(odd_source.data()));
    __m256i const odd_word = _mm256_setr_epi32(0, 16, 0, 16, 0, 16, 0, 16);
    __m256i const start_lanes = _mm256_setr_epi32(-1, 0, -1, 0, 0, 0, 0, 0);
    __m256i const not_start =
        _mm256_setr_epi32(0, INT32_MAX, 0, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX);
    __m256i const no_column = _mm256_set1_epi32(no_view);
    __m256i const start_from = _mm256_set1_epi32(start_mark);
    __m256i cost = lanes.cost;
    __m256i column = lanes.column;
    uint32_t taken = lanes.taken;
    for (int c = stretch.high; c >= stretch.low; --c) {
        auto const at = idx(c);
        auto const pos = idx(stretch.scan[at]);
        Choices const choices = choices_of(d, scratch, pos, stretch, column);

        // Each lane's two sources.
        __m256i const through_even =
            _mm256_permutevar8x32_epi32(_mm256_add_epi32(cost, choices.even_or_zero), from_even);
        __m256i const through_odd =
            _mm256_permutevar8x32_epi32(_mm256_add_epi32(cost, choices.with_odd), from_odd);
        __m256i const takes_odd = _mm256_cmpgt_epi32(through_even, through_odd);
        __m256i const survivor = _mm256_min_epi32(through_even, through_odd);
        // A path that starts here, into lanes 0 and 2.
        __m256i const start = _mm256_or_si256(
            _mm256_add_epi32(
                _mm256_zextsi128_si256(_mm_cvtepu32_epi64(xx_loadl_64(scratch.start[at].data()))),
                _mm256_and_si256(_mm256_set1_epi32(static_cast<int>(taken)), start_lanes)
            ),
            not_start
        );
        __m256i const starts = _mm256_cmpgt_epi32(survivor, start);
        cost = _mm256_min_epi32(survivor, start);
        column = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                _mm256_permutevar8x32_epi32(column, from_even),
                _mm256_permutevar8x32_epi32(column, from_odd),
                takes_odd
            ),
            no_column,
            starts
        );
        // What the trace back reads: where each survivor came from, and its level.
        __m256i const from = _mm256_blendv_epi8(
            _mm256_blendv_epi8(from_even, from_odd, takes_odd),
            start_from,
            starts
        );
        uint16_t const* const coded = scratch.coded[pos].data();
        __m256i const level = _mm256_blendv_epi8(
            _mm256_blendv_epi8(
                _mm256_permutevar8x32_epi32(choices.kept_level, from_even),
                // The odd levels of the two quantizers, by the quantizer of each lane's
                // sources (`lane & 1`).
                _mm256_srlv_epi32(_mm256_broadcastd_epi32(xx_loadl_32(coded + 2)), odd_word),
                takes_odd
            ),
            // The candidates in 32-bit lanes: the even level of quantizer 0 in lane 0, its
            // odd level in lane 2.
            _mm256_zextsi128_si256(_mm_cvtepu16_epi32(xx_loadl_64(coded))),
            starts
        );
        xx_storel_64(scratch.from[at].data(), lane_bytes(from));
        xx_storel_64(scratch.level[at].data(), lane_bytes(level));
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
    __m128i const narrow = _mm_or_si128(lane_bytes(column), outside);
    __m256i const through = yy_setr_m128i(narrow, narrow);
    for (size_t row = 0; row < rows; row += 2) {
        yy_storeu_256(
            carried + (row * 16),
            _mm256_shuffle_epi8(yy_loadu_256(carried + (row * 16)), through)
        );
        yy_storeu_256(fresh + (row * 16), _mm256_setzero_si256());
    }
    // Byte 8 of a level row is zero and byte 8 of a source row is 8: a path that has started
    // stays there and reads no level.
    __m128i const ended = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8);
    __m128i at = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8);
    for (int c = stretch.low; c <= stretch.high; ++c) {
        size_t const row = idx(stretch.scan[idx(c)] >> stretch.bwl) * 16;
        __m128i const level = xx_loadl_64(scratch.level[idx(c)].data());
        __m128i const from = _mm_or_si128(xx_loadl_64(scratch.from[idx(c)].data()), ended);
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
        .column = _mm256_set1_epi32(no_view),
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
        for (size_t row = 0; row < rows; row += 2) {
            yy_storeu_256(view + (row * 16), _mm256_setzero_si256());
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
        walk_diagonal(d, scratch, stretch, lanes);
        if (stretch.low == 0) {
            break;
        }
        rebuild(scratch, stretch, rows, lanes.column);
        lanes.column = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        std::swap(stretch.above, stretch.beyond);
        stretch.high = stretch.low - 1;
    }
    yy_storeu_256(scratch.cost.data(), lanes.cost);
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
