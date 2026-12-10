// AVX2 variants of `hadamard_8x8` and `satd` (hadamard.cpp is their specification).
//
// The scalar transform runs the 8-point butterfly down each column in 16 bits (each stage
// wraps as an int16_t does, which `_mm_add_epi16` reproduces), stores column x as entries
// 8x to 8x + 7, then runs the butterfly in 32 bits along each of those. Here the first pass
// runs on the eight rows at once, a transpose turns its outputs into the second pass's
// inputs, and a second transpose puts the result in the scalar order.

#include "Common/sample.hpp"
#include "Dsp/hadamard.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// The eight vectors of a pass are plain arrays: a vector type as a class template argument
// (std::array) loses its attributes, and the instantiation would live outside this namespace.
// NOLINTBEGIN(modernize-avoid-c-arrays)

// The 8-point butterfly of `hadamard_8_point`, element-wise over eight vectors, in the
// scalar output order. `Add` and `Sub` are the lane operations of the pass's width.
template<typename V, V (*Add)(V, V), V (*Sub)(V, V)>
void butterfly(V (&v)[8]) {
    V const b0 = Add(v[0], v[1]);
    V const b1 = Sub(v[0], v[1]);
    V const b2 = Add(v[2], v[3]);
    V const b3 = Sub(v[2], v[3]);
    V const b4 = Add(v[4], v[5]);
    V const b5 = Sub(v[4], v[5]);
    V const b6 = Add(v[6], v[7]);
    V const b7 = Sub(v[6], v[7]);
    V const c0 = Add(b0, b2);
    V const c1 = Add(b1, b3);
    V const c2 = Sub(b0, b2);
    V const c3 = Sub(b1, b3);
    V const c4 = Add(b4, b6);
    V const c5 = Add(b5, b7);
    V const c6 = Sub(b4, b6);
    V const c7 = Sub(b5, b7);
    v[0] = Add(c0, c4);
    v[1] = Sub(c2, c6);
    v[2] = Sub(c0, c4);
    v[3] = Add(c2, c6);
    v[4] = Add(c3, c7);
    v[5] = Sub(c3, c7);
    v[6] = Sub(c1, c5);
    v[7] = Add(c1, c5);
}

__m128i add_16(__m128i a, __m128i b) {
    return _mm_add_epi16(a, b);
}

__m128i sub_16(__m128i a, __m128i b) {
    return _mm_sub_epi16(a, b);
}

__m256i add_32(__m256i a, __m256i b) {
    return _mm256_add_epi32(a, b);
}

__m256i sub_32(__m256i a, __m256i b) {
    return _mm256_sub_epi32(a, b);
}

// Transposes eight vectors of eight 16-bit lanes.
void transpose_16(__m128i (&v)[8]) {
    __m128i const a0 = _mm_unpacklo_epi16(v[0], v[1]);
    __m128i const a1 = _mm_unpackhi_epi16(v[0], v[1]);
    __m128i const a2 = _mm_unpacklo_epi16(v[2], v[3]);
    __m128i const a3 = _mm_unpackhi_epi16(v[2], v[3]);
    __m128i const a4 = _mm_unpacklo_epi16(v[4], v[5]);
    __m128i const a5 = _mm_unpackhi_epi16(v[4], v[5]);
    __m128i const a6 = _mm_unpacklo_epi16(v[6], v[7]);
    __m128i const a7 = _mm_unpackhi_epi16(v[6], v[7]);
    __m128i const b0 = _mm_unpacklo_epi32(a0, a2);
    __m128i const b1 = _mm_unpackhi_epi32(a0, a2);
    __m128i const b2 = _mm_unpacklo_epi32(a1, a3);
    __m128i const b3 = _mm_unpackhi_epi32(a1, a3);
    __m128i const b4 = _mm_unpacklo_epi32(a4, a6);
    __m128i const b5 = _mm_unpackhi_epi32(a4, a6);
    __m128i const b6 = _mm_unpacklo_epi32(a5, a7);
    __m128i const b7 = _mm_unpackhi_epi32(a5, a7);
    v[0] = _mm_unpacklo_epi64(b0, b4);
    v[1] = _mm_unpackhi_epi64(b0, b4);
    v[2] = _mm_unpacklo_epi64(b1, b5);
    v[3] = _mm_unpackhi_epi64(b1, b5);
    v[4] = _mm_unpacklo_epi64(b2, b6);
    v[5] = _mm_unpackhi_epi64(b2, b6);
    v[6] = _mm_unpacklo_epi64(b3, b7);
    v[7] = _mm_unpackhi_epi64(b3, b7);
}

// Transposes eight vectors of eight 32-bit lanes.
void transpose_32(__m256i (&v)[8]) {
    __m256i const a0 = _mm256_unpacklo_epi32(v[0], v[1]);
    __m256i const a1 = _mm256_unpackhi_epi32(v[0], v[1]);
    __m256i const a2 = _mm256_unpacklo_epi32(v[2], v[3]);
    __m256i const a3 = _mm256_unpackhi_epi32(v[2], v[3]);
    __m256i const a4 = _mm256_unpacklo_epi32(v[4], v[5]);
    __m256i const a5 = _mm256_unpackhi_epi32(v[4], v[5]);
    __m256i const a6 = _mm256_unpacklo_epi32(v[6], v[7]);
    __m256i const a7 = _mm256_unpackhi_epi32(v[6], v[7]);
    __m256i const b0 = _mm256_unpacklo_epi64(a0, a2);
    __m256i const b1 = _mm256_unpackhi_epi64(a0, a2);
    __m256i const b2 = _mm256_unpacklo_epi64(a1, a3);
    __m256i const b3 = _mm256_unpackhi_epi64(a1, a3);
    __m256i const b4 = _mm256_unpacklo_epi64(a4, a6);
    __m256i const b5 = _mm256_unpackhi_epi64(a4, a6);
    __m256i const b6 = _mm256_unpacklo_epi64(a5, a7);
    __m256i const b7 = _mm256_unpackhi_epi64(a5, a7);
    v[0] = _mm256_permute2x128_si256(b0, b4, 0x20);
    v[1] = _mm256_permute2x128_si256(b1, b5, 0x20);
    v[2] = _mm256_permute2x128_si256(b2, b6, 0x20);
    v[3] = _mm256_permute2x128_si256(b3, b7, 0x20);
    v[4] = _mm256_permute2x128_si256(b0, b4, 0x31);
    v[5] = _mm256_permute2x128_si256(b1, b5, 0x31);
    v[6] = _mm256_permute2x128_si256(b2, b6, 0x31);
    v[7] = _mm256_permute2x128_si256(b3, b7, 0x31);
}

} // namespace

void hadamard_8x8(ConstResidualView diff, std::span<Coeff> coeff) {
    // First pass: row y in, output k of every column out (v[k] lane x).
    __m128i rows[8];
    for (size_t y = 0; y < 8; ++y) {
        rows[y] = _mm_loadu_si128(
            reinterpret_cast<__m128i const*>(diff.data + (static_cast<ptrdiff_t>(y) * diff.stride))
        );
    }
    butterfly<__m128i, add_16, sub_16>(rows);
    // The second pass of x reads output x of column k, for k = 0 to 7: lane x of the transpose.
    transpose_16(rows);
    __m256i wide[8];
    for (size_t k = 0; k < 8; ++k) {
        wide[k] = _mm256_cvtepi16_epi32(rows[k]);
    }
    butterfly<__m256i, add_32, sub_32>(wide);
    // wide[j] lane x is entry 8x + j.
    transpose_32(wide);
    for (size_t x = 0; x < 8; ++x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(coeff.data() + (8 * x)), wide[x]);
    }
}

// NOLINTEND(modernize-avoid-c-arrays)

int satd(std::span<Coeff const> coeff) {
    __m256i total = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= coeff.size(); i += 8) {
        __m256i const v = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(coeff.data() + i));
        total = _mm256_add_epi32(total, _mm256_abs_epi32(v));
    }
    __m128i const s =
        _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    __m128i const t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    int sum = _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
    for (; i < coeff.size(); ++i) {
        sum += std::abs(coeff[i]);
    }
    return sum;
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
