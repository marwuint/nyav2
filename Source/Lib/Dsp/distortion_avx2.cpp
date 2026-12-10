// AVX2 variants of the block distortions in distortion.cpp, which are their specification.
//
// Samples are below 2^12, so a difference and its absolute value fit 16 bits, and `madd`
// sums two squares exactly in 32 bits. Each row is summed in 32-bit lanes and added to 64-bit
// totals at the end of the row: a row of 256 squares fits 32 bits, a block may not. A run of
// 16, 8 or 4 samples is loaded at a time, and the rest of a row one by one, so no load reads
// past a row.

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/simd_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

__m256i load_8(Sample const* p) {
    return _mm256_castsi128_si256(load_128(p));
}

__m256i load_4(Sample const* p) {
    return _mm256_castsi128_si256(load_64(p));
}

// The differences a - b of a row, run by run: `f(diff)` takes the vector of a run (16-bit
// lanes, the unused ones zero) and `tail(diff)` each sample after the last run.
template<typename Run, typename Tail>
void for_each_run(Sample const* a, Sample const* b, int width, Run const& run, Tail const& tail) {
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        run(_mm256_sub_epi16(load_256(a + x), load_256(b + x)));
    }
    if (x + 8 <= width) {
        run(_mm256_sub_epi16(load_8(a + x), load_8(b + x)));
        x += 8;
    }
    if (x + 4 <= width) {
        run(_mm256_sub_epi16(load_4(a + x), load_4(b + x)));
        x += 4;
    }
    for (; x < width; ++x) {
        tail(static_cast<int32_t>(a[x]) - static_cast<int32_t>(b[x]));
    }
}

int64_t sum_32(__m256i v) {
    __m128i const s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i const t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

// The 32-bit lanes of `v`, read as unsigned, added to the four 64-bit lanes of `total`.
__m256i widen_unsigned(__m256i total, __m256i v) {
    __m256i const zero = _mm256_setzero_si256();
    return _mm256_add_epi64(
        total,
        _mm256_add_epi64(_mm256_unpacklo_epi32(v, zero), _mm256_unpackhi_epi32(v, zero))
    );
}

uint64_t sum_64(__m256i v) {
    __m128i const s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(s))
           + static_cast<uint64_t>(_mm_extract_epi64(s, 1));
}

} // namespace

uint32_t sad(ConstPlaneView a, ConstPlaneView b) {
    __m256i const ones = _mm256_set1_epi16(1);
    __m256i total = _mm256_setzero_si256();
    uint32_t rest = 0;
    for (int y = 0; y < a.height; ++y) {
        for_each_run(
            a.data + (y * a.stride),
            b.data + (y * b.stride),
            a.width,
            [&](__m256i diff) {
                total = _mm256_add_epi32(total, _mm256_madd_epi16(_mm256_abs_epi16(diff), ones));
            },
            [&](int32_t diff) {
                rest += static_cast<uint32_t>(std::abs(diff));
            }
        );
    }
    return static_cast<uint32_t>(sum_32(total)) + rest;
}

int64_t sse(ConstPlaneView a, ConstPlaneView b) {
    __m256i total = _mm256_setzero_si256();
    uint64_t rest = 0;
    for (int y = 0; y < a.height; ++y) {
        __m256i row = _mm256_setzero_si256();
        for_each_run(
            a.data + (y * a.stride),
            b.data + (y * b.stride),
            a.width,
            [&](__m256i diff) {
                row = _mm256_add_epi32(row, _mm256_madd_epi16(diff, diff));
            },
            [&](int32_t diff) {
                rest += static_cast<uint64_t>(diff * diff);
            }
        );
        total = widen_unsigned(total, row);
    }
    return static_cast<int64_t>(sum_64(total) + rest);
}

VarianceResult variance(ConstPlaneView a, ConstPlaneView b, BitDepth depth) {
    __m256i const ones = _mm256_set1_epi16(1);
    __m256i squares = _mm256_setzero_si256();
    __m256i sums = _mm256_setzero_si256();
    int64_t rest_sum = 0;
    uint64_t rest_sse = 0;
    for (int y = 0; y < a.height; ++y) {
        __m256i row = _mm256_setzero_si256();
        for_each_run(
            a.data + (y * a.stride),
            b.data + (y * b.stride),
            a.width,
            [&](__m256i diff) {
                sums = _mm256_add_epi32(sums, _mm256_madd_epi16(diff, ones));
                row = _mm256_add_epi32(row, _mm256_madd_epi16(diff, diff));
            },
            [&](int32_t diff) {
                rest_sum += diff;
                rest_sse += static_cast<uint64_t>(diff * diff);
            }
        );
        squares = widen_unsigned(squares, row);
    }
    // A sum of differences of up to 2^16 samples below 2^12 fits 32 bits.
    return variance_from_sums(
        sum_32(sums) + rest_sum,
        sum_64(squares) + rest_sse,
        int64_t{a.width} * a.height,
        depth
    );
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
