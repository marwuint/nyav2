// AVX2 variant of the rate of a block's levels in level_map_rate.cpp, which is its
// specification. The map and the contexts are SVT-AV1's `svt_av1_get_nz_map_contexts_avx2`
// (Source/Lib/ASM_AVX2/encodetxb_avx2.c): the levels as bytes in the padded map, and the
// contexts of 16 positions of a row from five loads of the map at the offsets of the
// neighbours, byte minimums and a halving sum. Changed for AV2: the neighbours and caps of spec
// 8.3.2 (base contexts cap each of five neighbours at 3 for luma and three at 3 for chroma, the
// base range context caps three at 5 for luma and none for chroma), the diagonal offset of the
// luma base context, the low-frequency region's own level cap, the TCQ parity of an escaped
// level, and the region bound (`rows` x `cols`): SVT-AV1's kernel is entered per transform size
// and walks the whole area, this one walks only the part that holds coefficients.
//
// The rates are new here: SVT-AV1 stores the contexts and walks the scan with them
// (`svt_av1_cost_coeffs_txb`). This kernel turns each position's context, quantizer and level
// into the index of its rate while they are in the register and gathers the rates of eight
// positions at a time, the positions the scan has not reached masked off.
//
// A vector writes 16 bytes of `levels` where the region may end sooner: the bytes it writes
// past the region are zeros, which the map holds already (the rows below the region and the
// padding are zero on entry).

#include "Dsp/synonyms_avx2.hpp"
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

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

// The first `count` (0 to 8) 32-bit lanes set.
[[nodiscard]] __m256i level_map_lanes(int const count) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// The first `count` (0 to 16) bytes set.
[[nodiscard]] __m128i level_map_bytes(int const count) {
    return _mm_cmpgt_epi8(
        _mm_set1_epi8(static_cast<char>(count)),
        _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    );
}

// Sixteen 32-bit levels, as two registers, to bytes (every level is below 256).
[[nodiscard]] __m128i level_map_narrow(__m256i const low, __m256i const high) {
    __m256i const words = _mm256_packus_epi32(low, high);
    __m256i const bytes = _mm256_packus_epi16(words, words);
    __m256i const order = _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0);
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(bytes, order));
}

// The coded level (`split_level(...).coded`) of eight magnitudes under per-lane caps.
[[nodiscard]] __m256i level_map_coded(__m256i const magnitude, __m256i const cap, bool const tcq) {
    if (!tcq) {
        return _mm256_min_epu32(magnitude, cap);
    }
    // With TCQ the escape starts one below the cap and the coded part keeps the parity of the
    // level: `start + ((level - start) & 1)` from `start` up.
    __m256i const start = _mm256_sub_epi32(cap, _mm256_set1_epi32(1));
    __m256i const over = _mm256_and_si256(_mm256_sub_epi32(magnitude, start), _mm256_set1_epi32(1));
    return _mm256_blendv_epi8(
        _mm256_add_epi32(start, over),
        magnitude,
        _mm256_cmpgt_epi32(start, magnitude)
    );
}

// The rate rows with the entry a gather reads after the last one: a gather of 32-bit lanes
// reads two rates.
struct Rows {
    alignas(32) std::array<uint16_t, 128> base;
    alignas(32) std::array<uint16_t, 32> br;
};

// The rates at eight indices (bytes) of `table`, for the lanes of `wanted` (bytes, the low
// eight); zero in the others.
[[nodiscard, gnu::always_inline]] inline __m256i level_map_gather(
    uint16_t const* const table,
    __m128i const index,
    __m128i const wanted
) {
    __m256i const rates = _mm256_mask_i32gather_epi32(
        _mm256_setzero_si256(),
        // A gather reads `int`: two rates, of which the low one is the index's.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        reinterpret_cast<int const*>(table),
        _mm256_cvtepu8_epi32(index),
        _mm256_cvtepi8_epi32(wanted),
        2
    );
    return _mm256_and_si256(rates, _mm256_set1_epi32(0xFFFF));
}

// The low-frequency region of the 2D class: the first rows hold a falling number of columns of
// it (four rows of luma, the DC of chroma).
[[nodiscard]] int lf_columns(LevelMapArgs const& args, int const row) {
    int const lf_rows = args.plane == 0 ? 4 : 1;
    return row < lf_rows ? lf_rows - row : 0;
}

// The map: the first `rows` rows of the coded levels, with the count of the levels that are
// not zero and the escapes.
[[nodiscard]] LevelMapRate level_map_store(
    LevelMapArgs const& args,
    std::span<uint8_t> const levels,
    std::span<uint32_t> const escapes
) {
    int const bwl = args.bwl;
    int const stride = levels_stride(bwl);
    bool const tcq = args.tcq;
    int const cap_low = coeff_max_level(true, args.plane);
    __m256i const caps_high = _mm256_set1_epi32(max_base_br_range);
    __m256i const caps_low = _mm256_set1_epi32(cap_low);
    // A level escapes from where its cap starts (one below it with TCQ): the threshold less
    // one, for a comparison that is greater-than.
    int const escape_bias = tcq ? 2 : 1;
    __m128i const escape_high = _mm_set1_epi8(static_cast<char>(max_base_br_range - escape_bias));
    __m128i const escape_low = _mm_set1_epi8(static_cast<char>(cap_low - escape_bias));
    __m128i const zero = _mm_setzero_si128();
    LevelMapRate out;
    for (int row = 0; row < args.rows; ++row) {
        int32_t const* const source = args.coeff.data() + (static_cast<ptrdiff_t>(row) << bwl);
        uint8_t* const target = levels.data() + (static_cast<ptrdiff_t>(row) * stride);
        int const lf = lf_columns(args, row);
        uint32_t escaped = 0;
        for (int col = 0; col < args.cols; col += 16) {
            int const live = args.cols - col < 16 ? args.cols - col : 16;
            __m256i const first = _mm256_maskload_epi32(source + col, level_map_lanes(live));
            __m256i const second =
                _mm256_maskload_epi32(source + col + 8, level_map_lanes(live - 8));
            __m256i caps_first = caps_high;
            __m128i escape_from = escape_high;
            if (col == 0 && lf != 0) {
                caps_first = _mm256_blendv_epi8(caps_high, caps_low, level_map_lanes(lf));
                escape_from = _mm_blendv_epi8(escape_high, escape_low, level_map_bytes(lf));
            }
            __m128i const coded = level_map_narrow(
                level_map_coded(_mm256_abs_epi32(first), caps_first, tcq),
                level_map_coded(_mm256_abs_epi32(second), caps_high, tcq)
            );
            xx_storeu_128(target + col, coded);
            auto const escapes_here =
                static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi8(coded, escape_from)));
            auto const zeros_here =
                static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(coded, zero)));
            escaped |= escapes_here << static_cast<unsigned>(col);
            out.nonzero += 16 - std::popcount(zeros_here);
        }
        escapes[static_cast<size_t>(row)] = escaped;
        out.escapes += std::popcount(escaped);
    }
    return out;
}

// The rows of the rate tables of 16 positions of a row of the map: `coeff_base`'s (without the
// quantizer) and `coeff_br`'s.
struct Contexts {
    __m128i base;
    __m128i range;
};

// `here` is the first of the 16 positions in the map and `anti_diagonal` its row plus its column.
[[nodiscard, gnu::always_inline]] inline Contexts luma_contexts(
    uint8_t const* const here,
    ptrdiff_t const stride,
    int const anti_diagonal
) {
    __m128i const zero = _mm_setzero_si128();
    __m128i const three = _mm_set1_epi8(3);
    __m128i const five = _mm_set1_epi8(5);
    __m128i const right = xx_loadu_128(here + 1);
    __m128i const below = xx_loadu_128(here + stride);
    __m128i const diagonal = xx_loadu_128(here + stride + 1);
    __m128i const stats = _mm_add_epi8(
        _mm_add_epi8(
            _mm_add_epi8(_mm_min_epu8(right, three), _mm_min_epu8(below, three)),
            _mm_add_epi8(_mm_min_epu8(diagonal, three), _mm_min_epu8(xx_loadu_128(here + 2), three))
        ),
        _mm_min_epu8(xx_loadu_128(here + (2 * stride)), three)
    );
    // The anti-diagonal of each position: 0 below 6, 5 below 8, else 10.
    __m128i const anti_diagonals = _mm_add_epi8(
        _mm_set1_epi8(static_cast<char>(anti_diagonal)),
        _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    );
    __m128i const offset = _mm_add_epi8(
        _mm_and_si128(_mm_cmpgt_epi8(anti_diagonals, five), five),
        _mm_and_si128(_mm_cmpgt_epi8(anti_diagonals, _mm_set1_epi8(7)), five)
    );
    __m128i const range = _mm_add_epi8(
        _mm_add_epi8(_mm_min_epu8(right, five), _mm_min_epu8(below, five)),
        _mm_min_epu8(diagonal, five)
    );
    return {
        .base = _mm_add_epi8(_mm_min_epu8(_mm_avg_epu8(stats, zero), _mm_set1_epi8(4)), offset),
        .range = _mm_min_epu8(_mm_avg_epu8(range, zero), _mm_set1_epi8(6)),
    };
}

[[nodiscard, gnu::always_inline]] inline Contexts chroma_contexts(
    uint8_t const* const here,
    ptrdiff_t const stride,
    int const plane
) {
    __m128i const zero = _mm_setzero_si128();
    __m128i const three = _mm_set1_epi8(3);
    __m128i const right = xx_loadu_128(here + 1);
    __m128i const below = xx_loadu_128(here + stride);
    __m128i const diagonal = xx_loadu_128(here + stride + 1);
    __m128i const stats = _mm_add_epi8(
        _mm_add_epi8(_mm_min_epu8(right, three), _mm_min_epu8(below, three)),
        _mm_min_epu8(diagonal, three)
    );
    __m128i const range = _mm_add_epi8(_mm_add_epi8(right, below), diagonal);
    return {
        .base = _mm_add_epi8(
            _mm_min_epu8(_mm_avg_epu8(stats, zero), three),
            _mm_set1_epi8(plane == 2 ? 4 : 0)
        ),
        .range = _mm_min_epu8(_mm_avg_epu8(range, zero), three),
    };
}

// The positions (bytes) of 16 of a row, from column `col`, that the scan reaches before the
// last coefficient and that lie outside the low-frequency region.
[[nodiscard, gnu::always_inline]] inline __m128i level_map_reached(
    LevelMapArgs const& args,
    int const row,
    int const col
) {
    int const live = args.cols - col < 16 ? args.cols - col : 16;
    // The scan indices of the row, by pairs: a row holds an even number of them.
    __m256i const scan_index = _mm256_maskload_epi32(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        reinterpret_cast<int const*>(
            args.scan.iscan.data() + (static_cast<ptrdiff_t>(row) << args.bwl) + col
        ),
        level_map_lanes((live + 1) >> 1)
    );
    __m256i const before =
        _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<int16_t>(args.last)), scan_index);
    __m128i const reached = _mm_and_si128(
        _mm_packs_epi16(_mm256_castsi256_si128(before), _mm256_extracti128_si256(before, 1)),
        level_map_bytes(live)
    );
    return col == 0 ? _mm_andnot_si128(level_map_bytes(lf_columns(args, row)), reached) : reached;
}

// The rates of the positions outside the low-frequency region that the scan reaches before the
// last coefficient, from the map.
[[nodiscard]] int32_t level_map_sum(
    LevelMapArgs const& args,
    std::span<uint8_t const> const levels
) {
    int const bwl = args.bwl;
    int const stride = levels_stride(bwl);
    bool const luma = args.plane == 0;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] Rows rows;
    std::memcpy(
        rows.base.data(),
        args.base.data(),
        (luma ? size_t{level_map_luma_base_contexts} * 2 : size_t{level_map_chroma_base_contexts})
            * level_map_symbols * sizeof(uint16_t)
    );
    std::memcpy(rows.br.data(), args.br.data(), args.br.size_bytes());
    __m128i const three = _mm_set1_epi8(3);
    __m256i sum = _mm256_setzero_si256();
    for (int row = 0; row < args.rows; ++row) {
        ptrdiff_t const first = static_cast<ptrdiff_t>(row) << bwl;
        uint8_t const* const map_row = levels.data() + (static_cast<ptrdiff_t>(row) * stride);
        for (int col = 0; col < args.cols; col += 16) {
            __m128i const reached = level_map_reached(args, row, col);
            if (_mm_testz_si128(reached, reached) != 0) {
                continue;
            }
            uint8_t const* const here = map_row + col;
            __m128i const coded = xx_loadu_128(here);
            Contexts contexts = luma ? luma_contexts(here, stride, row + col)
                                     : chroma_contexts(here, stride, args.plane);
            if (luma) {
                // Two rows of rates a context, one per quantizer.
                contexts.base = _mm_add_epi8(contexts.base, contexts.base);
                if (args.tcq) {
                    int const live = args.cols - col < 16 ? args.cols - col : 16;
                    // By groups of four bytes: a row holds a multiple of four positions.
                    __m128i const quantizer = _mm_maskload_epi32(
                        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
                        reinterpret_cast<int const*>(args.quantizer.data() + first + col),
                        _mm256_castsi256_si128(level_map_lanes((live + 3) >> 2))
                    );
                    contexts.base = _mm_add_epi8(contexts.base, quantizer);
                }
            }
            // Four rates a row: the index of a rate is four times its row plus its symbol. The
            // positions the scan has not reached index the first rate.
            auto const index = [&](__m128i const table_row, __m128i const symbol) {
                __m128i const twice = _mm_add_epi8(table_row, table_row);
                return _mm_and_si128(_mm_add_epi8(_mm_add_epi8(twice, twice), symbol), reached);
            };
            __m128i const base_index = index(contexts.base, _mm_min_epu8(coded, three));
            sum = _mm256_add_epi32(sum, level_map_gather(rows.base.data(), base_index, reached));
            sum = _mm256_add_epi32(
                sum,
                level_map_gather(
                    rows.base.data(),
                    _mm_unpackhi_epi64(base_index, base_index),
                    _mm_unpackhi_epi64(reached, reached)
                )
            );
            // `coeff_br` is coded from the first level past the base symbols.
            __m128i const ranged = _mm_and_si128(reached, _mm_cmpgt_epi8(coded, _mm_set1_epi8(2)));
            if (_mm_testz_si128(ranged, ranged) != 0) {
                continue;
            }
            __m128i const range_index =
                _mm_and_si128(index(contexts.range, _mm_subs_epu8(coded, three)), ranged);
            sum = _mm256_add_epi32(sum, level_map_gather(rows.br.data(), range_index, ranged));
            sum = _mm256_add_epi32(
                sum,
                level_map_gather(
                    rows.br.data(),
                    _mm_unpackhi_epi64(range_index, range_index),
                    _mm_unpackhi_epi64(ranged, ranged)
                )
            );
        }
    }
    __m128i const halves =
        _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    __m128i const pairs = _mm_add_epi32(halves, _mm_unpackhi_epi64(halves, halves));
    return _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32(pairs, 1)));
}

} // namespace

LevelMapRate level_map_rate(
    LevelMapArgs const& args,
    std::span<uint8_t> const levels,
    std::span<uint32_t> const escapes
) {
    LevelMapRate out = level_map_store(args, levels, escapes);
    out.rate = level_map_sum(args, levels);
    return out;
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
