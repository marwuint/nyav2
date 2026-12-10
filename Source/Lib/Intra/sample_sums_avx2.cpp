// AVX2 variant of `sample_sums`; the scalar kernel in sample_sums.cpp is its specification.
//
// Written from scratch: neither SVT-AV1 nor AVM has this statistic (it belongs to this
// encoder's candidate policy), so nothing is ported.
//
// Eight samples a step in 32-bit lanes. For each: the right and lower neighbours (the plane's
// last column and row repeat), the two differences, and from them the histogram bin and its
// weight |gx| + |gy|. The bin of the scalar `edge_bin` is a count: the number of the four
// tangent thresholds that `y * 1024 < tan * |x|` holds for, after the gradient is turned into
// the half plane y >= 0. `tan * |x|` is a `madd_epi16` of the 12-bit magnitude by the 13-bit
// threshold. The histogram adds the weight to the lanes of each bin, a compare and an `and` a
// bin. The accumulators are 32-bit lanes and are widened to 64 bits every `flush_steps` steps,
// the most the sum of squares of 12-bit samples fits for. The lanes past the end of a row hold
// zero in the sample and both neighbours, so they add nothing.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/sample_sums.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int sums_step = 8;

// A 32-bit lane accumulator is widened after this many steps: 64 squares of 12-bit samples,
// 64 * 4095^2 < 2^31, and the weights 64 * 8190 are far below.
constexpr int flush_steps = 64;

enum Slot : uint8_t {
    SumSlot = 0,
    SquaresSlot = 1,
    GradientXSlot = 2,
    GradientYSlot = 3,
    HistogramSlot = 4, // gradient_bins slots
    SlotCount = HistogramSlot + gradient_bins,
};

using Accumulators = __m256i[SlotCount];

void zero(Accumulators& a) {
    for (__m256i& v : a) {
        v = _mm256_setzero_si256();
    }
}

// Adds the 32-bit lanes of `small` to the 64-bit lanes of `wide` and clears `small`.
void flush(Accumulators& small, Accumulators& wide) {
    __m256i const nothing = _mm256_setzero_si256();
    for (size_t i = 0; i < SlotCount; ++i) {
        wide[i] = _mm256_add_epi64(
            wide[i],
            _mm256_add_epi64(
                _mm256_unpacklo_epi32(small[i], nothing),
                _mm256_unpackhi_epi32(small[i], nothing)
            )
        );
        small[i] = nothing;
    }
}

[[nodiscard]] uint64_t total(__m256i v) {
    alignas(32) uint64_t lanes[4];
    yy_storeu_256(lanes, v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

// The `count` (1 to 8) samples at `p` widened to 32-bit lanes, the rest zero.
[[nodiscard]] __m256i load_widened(Sample const* p, int count) {
    if (count == sums_step) {
        return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<__m128i const*>(p)));
    }
    if (count == 4) {
        return _mm256_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(p)));
    }
    alignas(16) Sample temp[sums_step] = {};
    std::memcpy(temp, p, static_cast<size_t>(count) * sizeof(Sample));
    return _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<__m128i const*>(temp)));
}

// The right neighbours of the `count` samples at `p`; with `at_edge` the last has none and
// repeats itself.
[[nodiscard]] __m256i load_right(Sample const* p, int count, bool at_edge) {
    if (!at_edge) {
        return load_widened(p + 1, count);
    }
    alignas(16) Sample temp[sums_step] = {};
    std::memcpy(temp, p + 1, static_cast<size_t>(count - 1) * sizeof(Sample));
    temp[count - 1] = p[count - 1];
    return _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<__m128i const*>(temp)));
}

// The histogram bin of each lane's gradient, as the scalar `edge_bin`.
[[nodiscard]] __m256i edge_bins(__m256i gx, __m256i gy_down) {
    __m256i const zero = _mm256_setzero_si256();
    __m256i const y = _mm256_sub_epi32(zero, gy_down);
    // The orientation in [0, 180): the gradient is turned over when y < 0 or y == 0 and x < 0.
    __m256i const turn = _mm256_or_si256(
        _mm256_cmpgt_epi32(zero, y),
        _mm256_and_si256(_mm256_cmpeq_epi32(y, zero), _mm256_cmpgt_epi32(zero, gx))
    );
    __m256i const x2 = _mm256_blendv_epi8(gx, _mm256_sub_epi32(zero, gx), turn);
    __m256i const y2 = _mm256_blendv_epi8(y, gy_down, turn);
    __m256i const y_scaled = _mm256_slli_epi32(y2, 10);
    __m256i const ax = _mm256_abs_epi32(gx);
    // Minus the number of thresholds that `y * 1024 < tan * |x|` holds for.
    __m256i count = _mm256_cmpgt_epi32(_mm256_madd_epi16(ax, _mm256_set1_epi32(204)), y_scaled);
    count = _mm256_add_epi32(
        count,
        _mm256_cmpgt_epi32(_mm256_madd_epi16(ax, _mm256_set1_epi32(684)), y_scaled)
    );
    count = _mm256_add_epi32(
        count,
        _mm256_cmpgt_epi32(_mm256_madd_epi16(ax, _mm256_set1_epi32(1533)), y_scaled)
    );
    count = _mm256_add_epi32(
        count,
        _mm256_cmpgt_epi32(_mm256_madd_epi16(ax, _mm256_set1_epi32(5148)), y_scaled)
    );
    __m256i const negative = _mm256_cmpgt_epi32(zero, x2);
    __m256i const folded = _mm256_blendv_epi8(count, _mm256_sub_epi32(zero, count), negative);
    // With c thresholds held, the scalar's bin is c for a negative x and -c for the rest, mod 8.
    return _mm256_and_si256(folded, _mm256_set1_epi32(7));
}

} // namespace

SampleSums sample_sums(ConstPlaneView plane, int x, int y, int width, int height) {
    Accumulators small;
    Accumulators wide;
    zero(small);
    zero(wide);
    int steps = 0;
    for (int row = y; row < y + height; ++row) {
        Sample const* const line = plane.data + (row * plane.stride);
        Sample const* const below =
            plane.data + (std::min(row + 1, plane.height - 1) * plane.stride);
        for (int col = x; col < x + width; col += sums_step) {
            int const count = std::min(sums_step, x + width - col);
            bool const at_edge = col + count == plane.width;
            __m256i const value = load_widened(line + col, count);
            __m256i const right = load_right(line + col, count, at_edge);
            __m256i const lower = load_widened(below + col, count);
            __m256i const gx = _mm256_sub_epi32(right, value);
            __m256i const gy = _mm256_sub_epi32(lower, value);
            __m256i const ax = _mm256_abs_epi32(gx);
            __m256i const ay = _mm256_abs_epi32(gy);
            __m256i const weight = _mm256_add_epi32(ax, ay);
            small[SumSlot] = _mm256_add_epi32(small[SumSlot], value);
            small[SquaresSlot] =
                _mm256_add_epi32(small[SquaresSlot], _mm256_mullo_epi32(value, value));
            small[GradientXSlot] = _mm256_add_epi32(small[GradientXSlot], ax);
            small[GradientYSlot] = _mm256_add_epi32(small[GradientYSlot], ay);
            __m256i const bins = edge_bins(gx, gy);
            for (size_t b = 0; b < gradient_bins; ++b) {
                __m256i const hit =
                    _mm256_cmpeq_epi32(bins, _mm256_set1_epi32(static_cast<int>(b)));
                small[HistogramSlot + b] =
                    _mm256_add_epi32(small[HistogramSlot + b], _mm256_and_si256(weight, hit));
            }
            if (++steps == flush_steps) {
                flush(small, wide);
                steps = 0;
            }
        }
    }
    flush(small, wide);
    SampleSums sums;
    sums.sum = total(wide[SumSlot]);
    sums.sum_squares = total(wide[SquaresSlot]);
    sums.gradient_x = total(wide[GradientXSlot]);
    sums.gradient_y = total(wide[GradientYSlot]);
    for (size_t b = 0; b < gradient_bins; ++b) {
        sums.gradient_histogram[b] = total(wide[HistogramSlot + b]);
    }
    return sums;
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
