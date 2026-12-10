// AVX-512 variant of `sample_sums`, widening sample_sums_avx2.cpp (which has the method); the
// scalar kernel in sample_sums.cpp is its specification.
//
// Written from scratch, as the AVX2 variant is: neither SVT-AV1 nor AVM has this statistic.
// What the widening changes:
// - Sixteen samples a step in 32-bit lanes (eight in AVX2), the last of a row under a mask: a
//   masked load of 16-bit samples widened with `cvtepu16`, so a row is read exactly and there is
//   no temporary for the tail. The lane past the row's last sample takes the sample itself as
//   its right neighbour at the plane's last column, which a mask move does.
// - The histogram adds the weight to the lanes of a bin with a masked add under the compare's
//   mask (a compare, an `and` and an add in AVX2), and the orientation tests are mask logic.
// - The square is a `madd` of the lane with itself (its high half is zero), one micro-op where
//   `mullo_epi32` is two on most cores.
// - A row narrower than 16 samples runs the AVX2 variant.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/sample_sums.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int sums512_step = 16;

// A 32-bit lane accumulator is widened after this many steps: 64 squares of 12-bit samples,
// 64 * 4095^2 < 2^31, and the weights 64 * 8190 are far below.
constexpr int sums512_flush_steps = 64;

enum Sums512Slot : uint8_t {
    Sums512SumSlot = 0,
    Sums512SquaresSlot = 1,
    Sums512GradientXSlot = 2,
    Sums512GradientYSlot = 3,
    Sums512HistogramSlot = 4, // gradient_bins slots
    Sums512SlotCount = Sums512HistogramSlot + gradient_bins,
};

using Sums512Accumulators = __m512i[Sums512SlotCount];

void sums512_zero(Sums512Accumulators& a) {
    for (__m512i& v : a) {
        v = _mm512_setzero_si512();
    }
}

// Adds the 32-bit lanes of `small` to the 64-bit lanes of `wide` and clears `small`.
void sums512_flush(Sums512Accumulators& small, Sums512Accumulators& wide) {
    for (size_t i = 0; i < Sums512SlotCount; ++i) {
        wide[i] = _mm512_add_epi64(
            wide[i],
            _mm512_add_epi64(
                _mm512_cvtepu32_epi64(_mm512_castsi512_si256(small[i])),
                _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(small[i], 1))
            )
        );
        small[i] = _mm512_setzero_si512();
    }
}

[[nodiscard]] uint64_t sums512_total(__m512i v) {
    return static_cast<uint64_t>(_mm512_reduce_add_epi64(v));
}

// The first `count` (1 to 16) samples at `p` widened to 32-bit lanes, the rest zero; nothing
// past them is read.
[[nodiscard]] __m512i sums512_load_widened(Sample const* p, int count) {
    __m256i const raw = _mm256_maskz_loadu_epi16(
        static_cast<__mmask16>(lanes_mask_32(static_cast<size_t>(count))),
        p
    );
    return _mm512_cvtepu16_epi32(raw);
}

// The right neighbours of the `count` samples at `p`, `value` themselves; with `at_edge` the
// last has none and repeats itself.
[[nodiscard]] __m512i sums512_load_right(Sample const* p, int count, bool at_edge, __m512i value) {
    if (!at_edge) {
        return sums512_load_widened(p + 1, count);
    }
    __m512i const right = sums512_load_widened(p + 1, count - 1);
    return _mm512_mask_mov_epi32(right, static_cast<__mmask16>(1U << (count - 1)), value);
}

// The histogram bin of each lane's gradient, as the scalar `edge_bin`.
[[nodiscard]] __m512i sums512_edge_bins(__m512i gx, __m512i gy_down) {
    __m512i const zero_v = _mm512_setzero_si512();
    __m512i const y = _mm512_sub_epi32(zero_v, gy_down);
    // The orientation in [0, 180): the gradient is turned over when y < 0 or y == 0 and x < 0.
    __mmask16 const turn =
        _mm512_cmplt_epi32_mask(y, zero_v)
        | (_mm512_cmpeq_epi32_mask(y, zero_v) & _mm512_cmplt_epi32_mask(gx, zero_v));
    __m512i const x2 = _mm512_mask_sub_epi32(gx, turn, zero_v, gx);
    __m512i const y2 = _mm512_mask_mov_epi32(y, turn, gy_down);
    __m512i const y_scaled = _mm512_slli_epi32(y2, 10);
    __m512i const ax = _mm512_abs_epi32(gx);
    // The number of thresholds that `y * 1024 < tan * |x|` holds for.
    __m512i count = zero_v;
    __m512i const one = _mm512_set1_epi32(1);
    for (int const tangent : {204, 684, 1533, 5148}) {
        count = _mm512_mask_add_epi32(
            count,
            _mm512_cmpgt_epi32_mask(_mm512_madd_epi16(ax, _mm512_set1_epi32(tangent)), y_scaled),
            count,
            one
        );
    }
    // With c thresholds held, the scalar's bin is c for a negative x and -c for the rest, mod 8.
    __m512i const folded = _mm512_mask_mov_epi32(
        _mm512_sub_epi32(zero_v, count),
        _mm512_cmplt_epi32_mask(x2, zero_v),
        count
    );
    return _mm512_and_si512(folded, _mm512_set1_epi32(7));
}

} // namespace

SampleSums sample_sums(ConstPlaneView plane, int x, int y, int width, int height) {
    if (width < sums512_step) {
        return avx2::sample_sums(plane, x, y, width, height);
    }
    Sums512Accumulators small;
    Sums512Accumulators wide;
    sums512_zero(small);
    sums512_zero(wide);
    int steps = 0;
    for (int row = y; row < y + height; ++row) {
        Sample const* const line = plane.data + (static_cast<ptrdiff_t>(row) * plane.stride);
        Sample const* const below =
            plane.data
            + (static_cast<ptrdiff_t>(std::min(row + 1, plane.height - 1)) * plane.stride);
        for (int col = x; col < x + width; col += sums512_step) {
            int const count = std::min(sums512_step, x + width - col);
            bool const at_edge = col + count == plane.width;
            __m512i const value = sums512_load_widened(line + col, count);
            __m512i const right = sums512_load_right(line + col, count, at_edge, value);
            __m512i const lower = sums512_load_widened(below + col, count);
            __m512i const gx = _mm512_sub_epi32(right, value);
            __m512i const gy = _mm512_sub_epi32(lower, value);
            __m512i const ax = _mm512_abs_epi32(gx);
            __m512i const ay = _mm512_abs_epi32(gy);
            __m512i const weight = _mm512_add_epi32(ax, ay);
            small[Sums512SumSlot] = _mm512_add_epi32(small[Sums512SumSlot], value);
            small[Sums512SquaresSlot] =
                _mm512_add_epi32(small[Sums512SquaresSlot], _mm512_madd_epi16(value, value));
            small[Sums512GradientXSlot] = _mm512_add_epi32(small[Sums512GradientXSlot], ax);
            small[Sums512GradientYSlot] = _mm512_add_epi32(small[Sums512GradientYSlot], ay);
            __m512i const bins = sums512_edge_bins(gx, gy);
            for (size_t b = 0; b < gradient_bins; ++b) {
                __mmask16 const hit =
                    _mm512_cmpeq_epi32_mask(bins, _mm512_set1_epi32(static_cast<int>(b)));
                small[Sums512HistogramSlot + b] = _mm512_mask_add_epi32(
                    small[Sums512HistogramSlot + b],
                    hit,
                    small[Sums512HistogramSlot + b],
                    weight
                );
            }
            if (++steps == sums512_flush_steps) {
                sums512_flush(small, wide);
                steps = 0;
            }
        }
    }
    sums512_flush(small, wide);
    SampleSums sums;
    sums.sum = sums512_total(wide[Sums512SumSlot]);
    sums.sum_squares = sums512_total(wide[Sums512SquaresSlot]);
    sums.gradient_x = sums512_total(wide[Sums512GradientXSlot]);
    sums.gradient_y = sums512_total(wide[Sums512GradientYSlot]);
    for (size_t b = 0; b < gradient_bins; ++b) {
        sums.gradient_histogram[b] = sums512_total(wide[Sums512HistogramSlot + b]);
    }
    return sums;
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
