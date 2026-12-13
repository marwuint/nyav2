// No upstream counterpart. The 16-bit hierarchical SAD loop keeps one
// accumulator per horizontal position until the whole block is scored.

#include "Dsp/synonyms_avx2.hpp"
#include "Inter/motion_search.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(modernize-avoid-c-arrays, portability-simd-intrinsics)
namespace nyav2::avx2 {

// Sixteen positions in the lanes of one register; the sum saturates as the reference clamps.
uint32_t cell_bounds(
    ConstPlaneView const sums,
    std::span<uint16_t const, 16> const source,
    uint32_t const limit,
    std::span<uint16_t, 16> const bounds
) {
    __m256i total = _mm256_setzero_si256();
    for (int cell = 0; cell < bound_cells * bound_cells; ++cell) {
        Sample const* const row = sums.subview(
                                          (cell % bound_cells) * cell_sum_side,
                                          (cell / bound_cells) * cell_sum_side,
                                          16,
                                          1
        )
                                      .data;
        __m256i const theirs = yy_loadu_256(row);
        __m256i const own =
            _mm256_set1_epi16(static_cast<short>(source[static_cast<size_t>(cell)]));
        __m256i const difference =
            _mm256_sub_epi16(_mm256_max_epu16(theirs, own), _mm256_min_epu16(theirs, own));
        total = _mm256_adds_epu16(total, difference);
    }
    yy_storeu_256(bounds.data(), total);
    if (limit > 0xffff) {
        return 0xffff;
    }
    // A bound is below the limit unless it is the larger of the two.
    __m256i const most = _mm256_set1_epi16(static_cast<short>(limit));
    __m256i const reached = _mm256_cmpeq_epi16(_mm256_max_epu16(total, most), total);
    auto const bytes = static_cast<uint32_t>(_mm256_movemask_epi8(reached));
    return _pext_u32(~bytes, 0x55555555U);
}

void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) {
    for (int const start : {0, 8}) {
        __m256i sums[8]{};
        for (int y = 0; y < src.height; ++y) {
            __m256i const a = yy_loadu_256(src.data + (y * src.stride));
            Sample const* const row = ref.data + (y * ref.stride) + start;
            for (int i = 0; i < 8; ++i) {
                __m256i const b = yy_loadu_256(row + i);
                sums[i] = _mm256_add_epi16(sums[i], _mm256_abs_epi16(_mm256_sub_epi16(a, b)));
            }
        }
        // Each column holds at most 16 * 4095. Bias to signed before madd.
        for (auto& sum : sums) {
            sum = _mm256_madd_epi16(
                _mm256_xor_si256(sum, _mm256_set1_epi16(INT16_MIN)),
                _mm256_set1_epi16(1)
            );
        }
        for (size_t i = 0; i < 4; ++i) {
            sums[i] = _mm256_hadd_epi32(sums[2 * i], sums[(2 * i) + 1]);
        }
        for (size_t i = 0; i < 2; ++i) {
            sums[i] = _mm256_hadd_epi32(sums[2 * i], sums[(2 * i) + 1]);
        }
        __m256i const low = _mm256_permute2x128_si256(sums[0], sums[1], 0x20);
        __m256i const high = _mm256_permute2x128_si256(sums[0], sums[1], 0x31);
        yy_storeu_256(
            sads.data() + start,
            _mm256_add_epi32(_mm256_add_epi32(low, high), _mm256_set1_epi32(16 * 32768))
        );
    }
}

} // namespace nyav2::avx2

// NOLINTEND(modernize-avoid-c-arrays, portability-simd-intrinsics)
