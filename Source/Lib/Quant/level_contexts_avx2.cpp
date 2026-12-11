// AVX2 variant of the coefficient contexts of a block in level_contexts.cpp, which is its
// specification. Approach of SVT-AV1's `svt_av1_get_nz_map_contexts_avx2` (Source/Lib/
// ASM_AVX2/encodetxb_avx2.c): the levels as bytes in the padded map, and the contexts of 16
// positions of a row from five loads of the map at the offsets of the neighbours, byte
// minimums and a halving sum. Changed for AV2: the neighbours and caps of spec 8.3.2 (base
// contexts cap each of five neighbours at 3 for luma and three at 3 for chroma, the base range
// context caps three at 5 for luma and none for chroma), the diagonal offset of the luma base
// context, the low-frequency region's own level cap, the TCQ parity of an escaped level, and
// the region bound (`rows` x `cols`): SVT-AV1's kernel is entered per transform size and walks the
// whole area, this one walks only the part that holds coefficients.
//
// A vector writes 16 bytes where the region may end sooner: the bytes it writes of `levels` past
// the region are zeros, which the map holds already (the rows below the region and the padding
// are zero on entry), and the bytes of `base` and `br` past it are unspecified.

#include "Dsp/synonyms_avx2.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Quant/level_contexts.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

// The first `count` (0 to 8) 32-bit lanes set.
[[nodiscard]] __m256i level_context_lanes(int const count) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// Sixteen 32-bit levels, as two registers, to bytes (every level is below 256).
[[nodiscard]] __m128i level_context_bytes(__m256i const low, __m256i const high) {
    __m256i const words = _mm256_packus_epi32(low, high);
    __m256i const bytes = _mm256_packus_epi16(words, words);
    __m256i const order = _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0);
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(bytes, order));
}

// The coded level (`split_level(...).coded`) of eight magnitudes under per-lane caps.
[[nodiscard]] __m256i level_context_coded(
    __m256i const magnitude,
    __m256i const cap,
    bool const tcq
) {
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

} // namespace

void level_contexts(
    std::span<int32_t const> const coeff,
    LevelContextBlock const& block,
    std::span<uint8_t> const levels,
    std::span<uint8_t> const base,
    std::span<uint8_t> const br
) {
    int const bwl = block.bwl;
    int const stride = levels_stride(bwl);
    bool const luma = block.plane == 0;
    // The low-frequency region of the 2D class: the first `lf_rows` rows hold `lf_rows - row`
    // columns of it.
    int const lf_rows = luma ? 4 : 1;
    __m256i const cap_high = _mm256_set1_epi32(max_base_br_range);
    __m256i const cap_low = _mm256_set1_epi32(coeff_max_level(true, block.plane));
    // The map: the first `rows` rows of the coded levels.
    for (int row = 0; row < block.rows; ++row) {
        int32_t const* const source = coeff.data() + (static_cast<ptrdiff_t>(row) << bwl);
        uint8_t* const target = levels.data() + (static_cast<ptrdiff_t>(row) * stride);
        for (int col = 0; col < block.cols; col += 16) {
            int const live = block.cols - col < 16 ? block.cols - col : 16;
            __m256i const first = _mm256_maskload_epi32(source + col, level_context_lanes(live));
            __m256i const second =
                _mm256_maskload_epi32(source + col + 8, level_context_lanes(live - 8));
            __m256i cap_first = cap_high;
            if (col == 0 && row < lf_rows) {
                cap_first =
                    _mm256_blendv_epi8(cap_high, cap_low, level_context_lanes(lf_rows - row));
            }
            __m128i const bytes = level_context_bytes(
                level_context_coded(_mm256_abs_epi32(first), cap_first, block.tcq),
                level_context_coded(_mm256_abs_epi32(second), cap_high, block.tcq)
            );
            xx_storeu_128(target + col, bytes);
        }
    }
    // The contexts of the positions outside the low-frequency region.
    __m128i const zero = _mm_setzero_si128();
    __m128i const three = _mm_set1_epi8(3);
    __m128i const five = _mm_set1_epi8(5);
    __m128i const six = _mm_set1_epi8(6);
    __m128i const four = _mm_set1_epi8(4);
    __m128i const chroma_offset = _mm_set1_epi8(block.plane == 2 ? 4 : 0);
    for (int row = 0; row < block.rows; ++row) {
        uint8_t const* const here = levels.data() + (static_cast<ptrdiff_t>(row) * stride);
        for (int col = 0; col < block.cols; col += 16) {
            auto const load = [&](ptrdiff_t const offset) {
                return xx_loadu_128(here + col + offset);
            };
            __m128i const right = load(1);
            __m128i const below = load(stride);
            __m128i const diagonal = load(stride + 1);
            __m128i base_context = zero;
            __m128i range_context = zero;
            if (luma) {
                __m128i const stats = _mm_add_epi8(
                    _mm_add_epi8(
                        _mm_add_epi8(_mm_min_epu8(right, three), _mm_min_epu8(below, three)),
                        _mm_add_epi8(_mm_min_epu8(diagonal, three), _mm_min_epu8(load(2), three))
                    ),
                    _mm_min_epu8(load(static_cast<ptrdiff_t>(2) * stride), three)
                );
                // The anti-diagonal of each position: 0 below 6, 5 below 8, else 10.
                __m128i const anti_diagonal = _mm_add_epi8(
                    _mm_set1_epi8(static_cast<char>(row + col)),
                    _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
                );
                __m128i const offset = _mm_add_epi8(
                    _mm_and_si128(_mm_cmpgt_epi8(anti_diagonal, five), five),
                    _mm_and_si128(_mm_cmpgt_epi8(anti_diagonal, _mm_set1_epi8(7)), five)
                );
                base_context = _mm_add_epi8(_mm_min_epu8(_mm_avg_epu8(stats, zero), four), offset);
                __m128i const range = _mm_add_epi8(
                    _mm_add_epi8(_mm_min_epu8(right, five), _mm_min_epu8(below, five)),
                    _mm_min_epu8(diagonal, five)
                );
                range_context = _mm_min_epu8(_mm_avg_epu8(range, zero), six);
            } else {
                __m128i const stats = _mm_add_epi8(
                    _mm_add_epi8(_mm_min_epu8(right, three), _mm_min_epu8(below, three)),
                    _mm_min_epu8(diagonal, three)
                );
                base_context =
                    _mm_add_epi8(_mm_min_epu8(_mm_avg_epu8(stats, zero), three), chroma_offset);
                __m128i const range = _mm_add_epi8(_mm_add_epi8(right, below), diagonal);
                range_context = _mm_min_epu8(_mm_avg_epu8(range, zero), three);
            }
            ptrdiff_t const at = (static_cast<ptrdiff_t>(row) * stride) + col;
            xx_storeu_128(base.data() + at, base_context);
            xx_storeu_128(br.data() + at, range_context);
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
