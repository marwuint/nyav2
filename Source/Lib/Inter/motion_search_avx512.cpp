// No upstream counterpart. Score a pair of horizontal positions per
// accumulator using one masked load of the reference row.

#include "Dsp/synonyms_avx512.hpp"
#include "Inter/motion_search.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(modernize-avoid-c-arrays, portability-simd-intrinsics)
namespace nyav2::avx512 {

void sad_row_16(ConstPlaneView src, ConstPlaneView ref, std::span<uint32_t, 16> sads) {
    // Positions i and i + 8 occupy the low and high halves.
    static constexpr auto offsets = [] {
        std::array<uint16_t, 32> lanes{};
        for (size_t i = 0; i < 16; ++i) {
            lanes[i] = static_cast<uint16_t>(i);
            lanes[i + 16] = static_cast<uint16_t>(i + 8);
        }
        return lanes;
    }();
    __m512i const base = zz_loadu_512(offsets.data());
    __m512i sums[8]{};
    for (int y = 0; y < src.height; ++y) {
        __m512i const a = _mm512_broadcast_i64x4(yy_loadu_256(src.data + (y * src.stride)));
        __m512i const row = zz_loadu_mask_16(ref.data + (y * ref.stride), 31);
        for (int i = 0; i < 8; ++i) {
            __m512i const indices =
                _mm512_add_epi16(base, _mm512_set1_epi16(static_cast<short>(i)));
            __m512i const b = _mm512_permutexvar_epi16(indices, row);
            sums[i] = _mm512_add_epi16(sums[i], _mm512_abs_epi16(_mm512_sub_epi16(a, b)));
        }
    }
    // Each column holds at most 16 * 4095. Bias to signed before madd.
    for (auto& sum : sums) {
        sum = _mm512_madd_epi16(
            _mm512_xor_si512(sum, _mm512_set1_epi16(INT16_MIN)),
            _mm512_set1_epi16(1)
        );
    }
    for (size_t i = 0; i < 4; ++i) {
        __m512i const a = sums[2 * i];
        __m512i const b = sums[(2 * i) + 1];
        sums[i] = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    }
    for (size_t i = 0; i < 2; ++i) {
        __m512i const a = sums[2 * i];
        __m512i const b = sums[(2 * i) + 1];
        sums[i] = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    }
    __m512i const low = _mm512_shuffle_i32x4(sums[0], sums[1], 0x88);
    __m512i const high = _mm512_shuffle_i32x4(sums[0], sums[1], 0xdd);
    __m512i const total =
        _mm512_add_epi32(_mm512_add_epi32(low, high), _mm512_set1_epi32(16 * 32768));
    zz_storeu_512(sads.data(), _mm512_shuffle_i32x4(total, total, 0xd8));
}

} // namespace nyav2::avx512

// NOLINTEND(modernize-avoid-c-arrays, portability-simd-intrinsics)
