// AVX-512 variant of the rate of a block's levels in level_map_rate.cpp, which is its
// specification. The map and the contexts follow SVT-AV1's `svt_av1_get_nz_map_contexts_avx2`
// (Source/Lib/ASM_AVX2/encodetxb_avx2.c) as level_map_rate_avx2.cpp does; what only AVX-512
// has carries the rest. A row of a block is at most 32 positions, which is one register of
// 16-bit lanes, so a row is one step with no inner loop: mask registers bound the row, pick
// the positions the scan has reached and the levels that need a `coeff_br` symbol, and the
// rate tables sit in registers and are indexed by `vpermw` and `vpermi2w` (a luma block's
// `coeff_base` rows are 120 rates, four registers; its `coeff_br` rows are 28, one), where the
// AVX2 variant gathers from memory.
//
// Written for this codebase.

#include "Dsp/synonyms_avx512.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Quant/level_map_rate.hpp"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx512 {

namespace {

// The coded level (`split_level(...).coded`) of sixteen magnitudes under per-lane caps.
[[nodiscard]] __m512i level_map_coded(__m512i const magnitude, __m512i const cap, bool const tcq) {
    if (!tcq) {
        return _mm512_min_epu32(magnitude, cap);
    }
    // With TCQ the escape starts one below the cap and the coded part keeps the parity of the
    // level: `start + ((level - start) & 1)` from `start` up.
    __m512i const start = _mm512_sub_epi32(cap, _mm512_set1_epi32(1));
    __m512i const over = _mm512_and_si512(_mm512_sub_epi32(magnitude, start), _mm512_set1_epi32(1));
    return _mm512_mask_add_epi32(magnitude, _mm512_cmpge_epu32_mask(magnitude, start), start, over);
}

// The rate rows of a block in registers.
struct Rows {
    __m512i base0;
    __m512i base1;
    __m512i base2;
    __m512i base3;
    __m512i br;
};

[[nodiscard]] Rows rows_of(LevelMapArgs const& args) {
    uint16_t const* const base = args.base.data();
    Rows rows{};
    rows.br = _mm512_maskz_loadu_epi16(lanes_mask_16(args.br.size()), args.br.data());
    if (args.plane != 0) {
        rows.base0 = zz_loadu_512(base);
        return rows;
    }
    // 120 rates: the last register holds 24.
    constexpr size_t rates = size_t{level_map_luma_base_contexts} * 2 * level_map_symbols;
    rows.base0 = zz_loadu_512(base);
    rows.base1 = zz_loadu_512(base + 32);
    rows.base2 = zz_loadu_512(base + 64);
    rows.base3 = _mm512_maskz_loadu_epi16(lanes_mask_16(rates - 96), base + 96);
    return rows;
}

// The low-frequency region of the 2D class: the first rows hold a falling number of columns of
// it (four rows of luma, the DC of chroma).
[[nodiscard]] __mmask32 lf_columns(LevelMapArgs const& args, int const row) {
    int const lf_rows = args.plane == 0 ? 4 : 1;
    return row < lf_rows ? lanes_mask_16(static_cast<size_t>(lf_rows - row)) : __mmask32{0};
}

// The numbers of the 32 columns of a row.
[[nodiscard]] __m256i level_map_columns() {
    // clang-format off
    return _mm256_setr_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    );
    // clang-format on
}

// The map: the first `rows` rows of the coded levels, with the count of the levels that are
// not zero and the escapes.
[[nodiscard]] LevelMapRate level_map_store(
    LevelMapArgs const& args,
    std::span<uint8_t> const levels,
    std::span<uint32_t> const escapes
) {
    int const bwl = args.bwl;
    ptrdiff_t const stride = levels_stride(bwl);
    bool const tcq = args.tcq;
    __mmask32 const live = lanes_mask_16(static_cast<size_t>(args.cols));
    int const cap_low = coeff_max_level(true, args.plane);
    __m512i const caps_high = _mm512_set1_epi32(max_base_br_range);
    __m512i const caps_low = _mm512_set1_epi32(cap_low);
    // A level escapes from where its cap starts (one below it with TCQ).
    int const escape_bias = tcq ? 1 : 0;
    __m256i const escape_high =
        _mm256_set1_epi8(static_cast<char>(max_base_br_range - escape_bias));
    __m256i const escape_low = _mm256_set1_epi8(static_cast<char>(cap_low - escape_bias));
    LevelMapRate out;
    for (int row = 0; row < args.rows; ++row) {
        int32_t const* const source = args.coeff.data() + (static_cast<ptrdiff_t>(row) << bwl);
        uint8_t* const target = levels.data() + (row * stride);
        __mmask32 const lf = lf_columns(args, row);
        __m512i const first = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(live), source);
        __m512i const second =
            _mm512_maskz_loadu_epi32(static_cast<__mmask16>(live >> 16), source + 16);
        __m512i const caps_first =
            _mm512_mask_blend_epi32(static_cast<__mmask16>(lf), caps_high, caps_low);
        __m256i const coded = _mm256_set_m128i(
            _mm512_cvtepi32_epi8(level_map_coded(_mm512_abs_epi32(second), caps_high, tcq)),
            _mm512_cvtepi32_epi8(level_map_coded(_mm512_abs_epi32(first), caps_first, tcq))
        );
        _mm256_mask_storeu_epi8(target, live, coded);
        __mmask32 const escaped =
            _mm256_cmpge_epu8_mask(coded, _mm256_mask_blend_epi8(lf, escape_high, escape_low));
        escapes[static_cast<size_t>(row)] = escaped;
        out.escapes += std::popcount(escaped);
        out.nonzero += std::popcount(_mm256_test_epi8_mask(coded, coded));
    }
    return out;
}

// The rows of the rate tables of the 32 positions of a row of the map: `coeff_base`'s (without
// the quantizer) and `coeff_br`'s.
struct Contexts {
    __m256i base;
    __m256i range;
};

[[nodiscard, gnu::always_inline]] inline Contexts luma_contexts(
    uint8_t const* const here,
    ptrdiff_t const stride,
    int const row
) {
    __m256i const zero = _mm256_setzero_si256();
    __m256i const three = _mm256_set1_epi8(3);
    __m256i const five = _mm256_set1_epi8(5);
    __m256i const right = yy_loadu_256(here + 1);
    __m256i const below = yy_loadu_256(here + stride);
    __m256i const diagonal = yy_loadu_256(here + stride + 1);
    __m256i const stats = _mm256_add_epi8(
        _mm256_add_epi8(
            _mm256_add_epi8(_mm256_min_epu8(right, three), _mm256_min_epu8(below, three)),
            _mm256_add_epi8(
                _mm256_min_epu8(diagonal, three),
                _mm256_min_epu8(yy_loadu_256(here + 2), three)
            )
        ),
        _mm256_min_epu8(yy_loadu_256(here + (2 * stride)), three)
    );
    // The anti-diagonal of each position: 0 below 6, 5 below 8, else 10.
    __m256i const anti_diagonal =
        _mm256_add_epi8(_mm256_set1_epi8(static_cast<char>(row)), level_map_columns());
    __m256i const offset = _mm256_add_epi8(
        _mm256_and_si256(_mm256_cmpgt_epi8(anti_diagonal, five), five),
        _mm256_and_si256(_mm256_cmpgt_epi8(anti_diagonal, _mm256_set1_epi8(7)), five)
    );
    __m256i const range = _mm256_add_epi8(
        _mm256_add_epi8(_mm256_min_epu8(right, five), _mm256_min_epu8(below, five)),
        _mm256_min_epu8(diagonal, five)
    );
    return {
        .base = _mm256_add_epi8(
            _mm256_min_epu8(_mm256_avg_epu8(stats, zero), _mm256_set1_epi8(4)),
            offset
        ),
        .range = _mm256_min_epu8(_mm256_avg_epu8(range, zero), _mm256_set1_epi8(6)),
    };
}

[[nodiscard, gnu::always_inline]] inline Contexts chroma_contexts(
    uint8_t const* const here,
    ptrdiff_t const stride,
    int const plane
) {
    __m256i const zero = _mm256_setzero_si256();
    __m256i const three = _mm256_set1_epi8(3);
    __m256i const right = yy_loadu_256(here + 1);
    __m256i const below = yy_loadu_256(here + stride);
    __m256i const diagonal = yy_loadu_256(here + stride + 1);
    __m256i const stats = _mm256_add_epi8(
        _mm256_add_epi8(_mm256_min_epu8(right, three), _mm256_min_epu8(below, three)),
        _mm256_min_epu8(diagonal, three)
    );
    __m256i const range = _mm256_add_epi8(_mm256_add_epi8(right, below), diagonal);
    return {
        .base = _mm256_add_epi8(
            _mm256_min_epu8(_mm256_avg_epu8(stats, zero), three),
            _mm256_set1_epi8(plane == 2 ? 4 : 0)
        ),
        .range = _mm256_min_epu8(_mm256_avg_epu8(range, zero), three),
    };
}

// The rates of the positions outside the low-frequency region that the scan reaches before the
// last coefficient, from the map.
[[nodiscard]] int32_t level_map_sum(
    LevelMapArgs const& args,
    std::span<uint8_t const> const levels
) {
    int const bwl = args.bwl;
    ptrdiff_t const stride = levels_stride(bwl);
    bool const luma = args.plane == 0;
    __mmask32 const live = lanes_mask_16(static_cast<size_t>(args.cols));
    Rows const rows = rows_of(args);
    __m256i const three = _mm256_set1_epi8(3);
    __m512i const last = _mm512_set1_epi16(static_cast<int16_t>(args.last));
    __m512i const ones = _mm512_set1_epi16(1);
    __m512i const high_half = _mm512_set1_epi16(64);
    __m512i sum = _mm512_setzero_si512();
    for (int row = 0; row < args.rows; ++row) {
        ptrdiff_t const first = static_cast<ptrdiff_t>(row) << bwl;
        uint8_t const* const here = levels.data() + (row * stride);
        __mmask32 const reached = _mm512_mask_cmplt_epi16_mask(
            live & ~lf_columns(args, row),
            _mm512_maskz_loadu_epi16(live, args.scan.iscan.data() + first),
            last
        );
        if (reached == 0) {
            continue;
        }
        __m256i const coded = yy_loadu_256(here);
        Contexts contexts =
            luma ? luma_contexts(here, stride, row) : chroma_contexts(here, stride, args.plane);
        if (luma) {
            // Two rows of rates a context, one per quantizer.
            contexts.base = _mm256_add_epi8(contexts.base, contexts.base);
            if (args.tcq) {
                contexts.base = _mm256_add_epi8(
                    contexts.base,
                    _mm256_maskz_loadu_epi8(reached, args.quantizer.data() + first)
                );
            }
        }
        // Four rates a row: the index of a rate is four times its row plus its symbol.
        auto const index = [&](__m256i const table_row, __m256i const symbol) {
            __m256i const twice = _mm256_add_epi8(table_row, table_row);
            return _mm512_cvtepu8_epi16(_mm256_add_epi8(_mm256_add_epi8(twice, twice), symbol));
        };
        __m512i const base_index = index(contexts.base, _mm256_min_epu8(coded, three));
        __m512i const range_index = index(contexts.range, _mm256_subs_epu8(coded, three));
        __m512i base = _mm512_permutexvar_epi16(base_index, rows.base0);
        if (luma) {
            base = _mm512_mask_blend_epi16(
                _mm512_test_epi16_mask(base_index, high_half),
                _mm512_permutex2var_epi16(rows.base0, base_index, rows.base1),
                _mm512_permutex2var_epi16(rows.base2, base_index, rows.base3)
            );
        }
        // `coeff_br` is coded from the first level past the base symbols.
        __mmask32 const ranged = _mm256_mask_cmpgt_epu8_mask(reached, coded, _mm256_set1_epi8(2));
        __m512i const rates = _mm512_add_epi16(
            _mm512_maskz_mov_epi16(reached, base),
            _mm512_maskz_permutexvar_epi16(ranged, range_index, rows.br)
        );
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(rates, ones));
    }
    return _mm512_reduce_add_epi32(sum);
}

// Eight bytes, or four 16-bit values, as a 64-bit lane.
[[nodiscard]] int64_t level_map_lane(void const* const from) {
    int64_t lane = 0;
    std::memcpy(&lane, from, sizeof(lane));
    return lane;
}

// The first eight columns of four rows of the map from `row`, a row per 64-bit lane.
[[nodiscard]] __m256i level_map_corner(
    uint8_t const* const map,
    ptrdiff_t const stride,
    ptrdiff_t const row
) {
    return _mm256_setr_epi64x(
        level_map_lane(map + (row * stride)),
        level_map_lane(map + ((row + 1) * stride)),
        level_map_lane(map + ((row + 2) * stride)),
        level_map_lane(map + ((row + 3) * stride))
    );
}

// The first four columns of each row of a corner: 16 bytes in raster order.
[[nodiscard]] __m128i level_map_corner_bytes(__m256i const corner) {
    return _mm256_castsi256_si128(
        _mm256_permutevar8x32_epi32(corner, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))
    );
}

// The indices of the rates of the block's first four rows and columns in the low-frequency
// tables, 16 bytes in raster order, before the quantizer is added: `coeff_base_lf` has rows of
// six symbols, two rows a context (`base_ctx_lf`), and `coeff_br_lf` rows of four
// (`br_ctx_lf`).
struct CornerIndices {
    __m128i coded;
    __m128i base;
    __m128i range;
};

[[nodiscard, gnu::always_inline]] inline CornerIndices level_map_corner_indices(
    uint8_t const* const map,
    ptrdiff_t const stride
) {
    __m256i const zero = _mm256_setzero_si256();
    __m256i const five = _mm256_set1_epi8(5);
    __m256i const here = level_map_corner(map, stride, 0);
    __m256i const next = level_map_corner(map, stride, 1);
    // The neighbours of spec 8.3.2, each under its cap: a shift of a lane by a byte is the
    // next column.
    __m256i const right = _mm256_min_epu8(_mm256_srli_epi64(here, 8), five);
    __m256i const below = _mm256_min_epu8(next, five);
    __m256i const diagonal = _mm256_min_epu8(_mm256_srli_epi64(next, 8), five);
    __m256i const range = _mm256_add_epi8(_mm256_add_epi8(right, below), diagonal);
    __m256i const stats = _mm256_add_epi8(
        range,
        _mm256_add_epi8(
            _mm256_min_epu8(_mm256_srli_epi64(here, 16), five),
            _mm256_min_epu8(level_map_corner(map, stride, 2), five)
        )
    );
    // `base_ctx_lf`: the halved sum under a cap, from an offset. 8 from 0 for the first
    // coefficient, 6 from 9 on the next anti-diagonal, 4 from 16 beyond.
    __m256i const caps = _mm256_setr_epi64x(
        0x0404040404040608,
        0x0404040404040406,
        0x0404040404040404,
        0x0404040404040404
    );
    __m256i const offsets = _mm256_setr_epi64x(
        0x1010101010100900,
        0x1010101010101009,
        0x1010101010101010,
        0x1010101010101010
    );
    __m256i const base_context =
        _mm256_add_epi8(_mm256_min_epu8(_mm256_avg_epu8(stats, zero), caps), offsets);
    // `br_ctx_lf`: 7 more for every coefficient but the first.
    __m256i const range_offsets = _mm256_setr_epi64x(
        0x0707070707070700,
        0x0707070707070707,
        0x0707070707070707,
        0x0707070707070707
    );
    __m256i const range_context = _mm256_add_epi8(
        _mm256_min_epu8(_mm256_avg_epu8(range, zero), _mm256_set1_epi8(6)),
        range_offsets
    );
    __m256i const base_twice = _mm256_add_epi8(base_context, base_context);
    __m256i const base_four = _mm256_add_epi8(base_twice, base_twice);
    __m256i const range_twice = _mm256_add_epi8(range_context, range_context);
    return {
        .coded = level_map_corner_bytes(here),
        .base = level_map_corner_bytes(_mm256_add_epi8(
            _mm256_add_epi8(base_four, _mm256_add_epi8(base_four, base_four)),
            _mm256_min_epu8(here, five)
        )),
        .range = level_map_corner_bytes(
            _mm256_add_epi8(_mm256_add_epi8(range_twice, range_twice), _mm256_subs_epu8(here, five))
        ),
    };
}

// The sum of the rates of `table` at the indices `at` whose bit of `wanted` is set.
[[nodiscard, gnu::always_inline]] inline int32_t level_map_corner_rates(
    uint16_t const* const table,
    __m128i const at,
    uint32_t const wanted
) {
    alignas(16) std::array<uint8_t, 16> index{};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    _mm_store_si128(reinterpret_cast<__m128i*>(index.data()), at);
    int32_t sum = 0;
    for (uint32_t bits = wanted; bits != 0; bits &= bits - 1) {
        sum += table[index[static_cast<size_t>(std::countr_zero(bits))]];
    }
    return sum;
}

// The rates of the low-frequency region of a luma block (its first four anti-diagonals), from
// the scan index `first` and before the last coefficient. Its ten positions lie in the block's
// first four rows and columns, whose contexts come from six rows of the map at once; ten
// look-ups from tables of 252 and 56 rates are then cheaper as loads than as eight registers
// of rates.
[[nodiscard]] int32_t level_map_lf_sum(
    LevelMapArgs const& args,
    std::span<uint8_t const> const levels
) {
    ptrdiff_t const width = ptrdiff_t{1} << args.bwl;
    CornerIndices const corner = level_map_corner_indices(levels.data(), levels_stride(args.bwl));
    int16_t const* const iscan = args.scan.iscan.data();
    __m256i const scan_index = _mm256_setr_epi64x(
        level_map_lane(iscan),
        level_map_lane(iscan + width),
        level_map_lane(iscan + (2 * width)),
        level_map_lane(iscan + (3 * width))
    );
    // The region: four columns of the first row, one less of each row below.
    constexpr __mmask16 region = 0x137F;
    __mmask16 const reached = _mm256_mask_cmplt_epi16_mask(
        _mm256_mask_cmpge_epi16_mask(
            region,
            scan_index,
            _mm256_set1_epi16(static_cast<int16_t>(args.first))
        ),
        scan_index,
        _mm256_set1_epi16(static_cast<int16_t>(args.last))
    );
    __m128i base = corner.base;
    if (args.tcq) {
        uint8_t const* const from = args.quantizer.data();
        auto const row = [&](ptrdiff_t const at) {
            int32_t four = 0;
            std::memcpy(&four, from + (at * width), sizeof(four));
            return four;
        };
        // Six rates on: the second row of the context. A position the scan does not reach has
        // any quantizer and is not looked up.
        __m128i const quantizer = _mm_setr_epi32(row(0), row(1), row(2), row(3));
        __m128i const twice = _mm_add_epi8(quantizer, quantizer);
        base = _mm_add_epi8(base, _mm_add_epi8(twice, _mm_add_epi8(twice, twice)));
    }
    int32_t sum = level_map_corner_rates(args.base_lf.data(), base, reached);
    // `coeff_br` is coded from the first level past the base symbols.
    __mmask16 const ranged = _mm_mask_cmpgt_epi8_mask(reached, corner.coded, _mm_set1_epi8(4));
    if (ranged != 0) {
        sum += level_map_corner_rates(args.br_lf.data(), corner.range, ranged);
    }
    return sum;
}

} // namespace

LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> const levels,
    std::span<uint32_t> const escapes
) {
    LevelMapRate out = level_map_store(args, levels, escapes);
    out.rate = level_map_sum(args, levels);
    if (args.plane == 0) {
        out.rate += level_map_lf_sum(args, levels);
    }
    return out;
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
