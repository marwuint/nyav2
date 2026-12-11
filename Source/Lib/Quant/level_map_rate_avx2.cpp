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
// look-ups from tables of 252 and 56 rates are then cheaper as loads than as a gather.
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
    __m256i const between = _mm256_andnot_si256(
        _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<int16_t>(args.first)), scan_index),
        _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<int16_t>(args.last)), scan_index)
    );
    // The region: four columns of the first row, one less of each row below.
    __m128i const region = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, 0, 0, -1, 0, 0, 0);
    __m128i const reached = _mm_and_si128(
        _mm_packs_epi16(_mm256_castsi256_si128(between), _mm256_extracti128_si256(between, 1)),
        region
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
    auto const wanted = static_cast<uint32_t>(_mm_movemask_epi8(reached));
    int32_t sum = level_map_corner_rates(args.base_lf.data(), base, wanted);
    // `coeff_br` is coded from the first level past the base symbols.
    auto const ranged = static_cast<uint32_t>(
        _mm_movemask_epi8(_mm_and_si128(reached, _mm_cmpgt_epi8(corner.coded, _mm_set1_epi8(4))))
    );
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

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
