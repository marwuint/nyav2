// No upstream counterpart: SVT-AV1 has no int16 dot product or one-dimensional convolution row
// (its `_mm256_madd_epi16` code is in the pixel kernels: variance, SSE and the transforms), so
// these kernels are written here and borrow only the `yy_` and `xx_` load shorthands of
// `Dsp/synonyms_avx2.hpp`.
//
// The AVX2 variants of `nn_dot` and `nn_conv_row` (nn_kernels.cpp, their specification). The
// loader proves that no partial sum of a layer leaves int32 (Nn/nn_model.hpp), so the pairwise
// sums of `_mm256_madd_epi16` and any order of the lanes give the scalar result. Nothing is
// read outside the spans: the vector steps are 32, 16, 8 and 4 values of `nn_dot`, and 16, 8
// outputs of a convolution row, with at most three or seven values left to scalar code.
//
// `nn_conv_row` makes a pair of taps (t[k], t[k+1]) the 32-bit multiplier of a `madd`, so each
// 32-bit lane of the input must hold the two values (in[p], in[p+1]) that its output reads:
//  - stride 1: a load at in + x + k has exactly that pair in its lane j for output x + 2j, and a
//    load at in + x + k + 1 has it for output x + 2j + 1. The even and odd outputs are summed
//    apart and interleaved at the end. A last odd tap pairs with zero: (t, 0) at in + x + k for
//    the even outputs, (0, t) at the same address for the odd ones (the load that would reach
//    one value past the row is never made).
//  - stride 2: lane j of the load at in + 2x + k is the pair of output x + j. A last odd tap is
//    (0, t) on the load one value earlier, for the same reason.
// Other strides, and a single tap at stride 2, take one `nn_dot` per output.

#include "Dsp/synonyms_avx2.hpp"
#include "Nn/nn_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

[[nodiscard]] int32_t sum_lanes(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(v);
}

[[nodiscard]] int32_t dot(int16_t const* a, int16_t const* b, size_t n) {
    size_t i = 0;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(yy_loadu_256(a + i), yy_loadu_256(b + i)));
        acc1 = _mm256_add_epi32(
            acc1,
            _mm256_madd_epi16(yy_loadu_256(a + i + 16), yy_loadu_256(b + i + 16))
        );
    }
    if (i + 16 <= n) {
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(yy_loadu_256(a + i), yy_loadu_256(b + i)));
        i += 16;
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(acc0), _mm256_extracti128_si256(acc0, 1));
    if (i + 8 <= n) {
        sum = _mm_add_epi32(sum, _mm_madd_epi16(xx_loadu_128(a + i), xx_loadu_128(b + i)));
        i += 8;
    }
    if (i + 4 <= n) {
        sum = _mm_add_epi32(sum, _mm_madd_epi16(xx_loadl_64(a + i), xx_loadl_64(b + i)));
        i += 4;
    }
    int32_t total = sum_lanes(sum);
    for (; i < n; ++i) {
        total += int32_t{a[i]} * int32_t{b[i]};
    }
    return total;
}

// Two taps as the 16-bit halves of one 32-bit multiplier.
[[nodiscard]] int32_t tap_pair(int16_t low, int16_t high) {
    return static_cast<int32_t>(
        static_cast<uint32_t>(static_cast<uint16_t>(low))
        | (static_cast<uint32_t>(static_cast<uint16_t>(high)) * 65536U)
    );
}

// Adds `v` to the eight outputs at `out` (unaligned).
void add_outputs_256(int32_t* out, __m256i v) {
    yy_storeu_256(out, _mm256_add_epi32(yy_loadu_256(out), v));
}

void add_outputs_128(int32_t* out, __m128i v) {
    xx_storeu_128(out, _mm_add_epi32(xx_loadu_128(out), v));
}

// Stride 1, outputs [x, x + 16) with 256-bit registers.
void conv_row_s1_16(int32_t* out, int16_t const* in, std::span<int16_t const> taps, size_t x) {
    size_t const n = taps.size();
    __m256i even = _mm256_setzero_si256();
    __m256i odd = _mm256_setzero_si256();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m256i const w = _mm256_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        even = _mm256_add_epi32(even, _mm256_madd_epi16(yy_loadu_256(in + x + k), w));
        odd = _mm256_add_epi32(odd, _mm256_madd_epi16(yy_loadu_256(in + x + k + 1), w));
    }
    if (k < n) {
        __m256i const v = yy_loadu_256(in + x + k);
        even =
            _mm256_add_epi32(even, _mm256_madd_epi16(v, _mm256_set1_epi32(tap_pair(taps[k], 0))));
        odd = _mm256_add_epi32(odd, _mm256_madd_epi16(v, _mm256_set1_epi32(tap_pair(0, taps[k]))));
    }
    // Outputs 0 2 4 .. and 1 3 5 .. back to 0 1 2 .. in the two halves of each 128-bit lane.
    __m256i const low = _mm256_unpacklo_epi32(even, odd);
    __m256i const high = _mm256_unpackhi_epi32(even, odd);
    add_outputs_256(out + x, _mm256_permute2x128_si256(low, high, 0x20));
    add_outputs_256(out + x + 8, _mm256_permute2x128_si256(low, high, 0x31));
}

// Stride 1, outputs [x, x + 8) with 128-bit registers.
void conv_row_s1_8(int32_t* out, int16_t const* in, std::span<int16_t const> taps, size_t x) {
    size_t const n = taps.size();
    __m128i even = _mm_setzero_si128();
    __m128i odd = _mm_setzero_si128();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m128i const w = _mm_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        even = _mm_add_epi32(even, _mm_madd_epi16(xx_loadu_128(in + x + k), w));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(xx_loadu_128(in + x + k + 1), w));
    }
    if (k < n) {
        __m128i const v = xx_loadu_128(in + x + k);
        even = _mm_add_epi32(even, _mm_madd_epi16(v, _mm_set1_epi32(tap_pair(taps[k], 0))));
        odd = _mm_add_epi32(odd, _mm_madd_epi16(v, _mm_set1_epi32(tap_pair(0, taps[k]))));
    }
    add_outputs_128(out + x, _mm_unpacklo_epi32(even, odd));
    add_outputs_128(out + x + 4, _mm_unpackhi_epi32(even, odd));
}

// Stride 2 (taps.size() >= 2), outputs [x, x + 8).
void conv_row_s2_8(int32_t* out, int16_t const* in, std::span<int16_t const> taps, size_t x) {
    size_t const n = taps.size();
    __m256i sum = _mm256_setzero_si256();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m256i const w = _mm256_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(yy_loadu_256(in + (2 * x) + k), w));
    }
    if (k < n) {
        __m256i const w = _mm256_set1_epi32(tap_pair(0, taps[k]));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(yy_loadu_256(in + (2 * x) + k - 1), w));
    }
    add_outputs_256(out + x, sum);
}

// Stride 2 (taps.size() >= 2), outputs [x, x + 4).
void conv_row_s2_4(int32_t* out, int16_t const* in, std::span<int16_t const> taps, size_t x) {
    size_t const n = taps.size();
    __m128i sum = _mm_setzero_si128();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m128i const w = _mm_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        sum = _mm_add_epi32(sum, _mm_madd_epi16(xx_loadu_128(in + (2 * x) + k), w));
    }
    if (k < n) {
        __m128i const w = _mm_set1_epi32(tap_pair(0, taps[k]));
        sum = _mm_add_epi32(sum, _mm_madd_epi16(xx_loadu_128(in + (2 * x) + k - 1), w));
    }
    add_outputs_128(out + x, sum);
}

} // namespace

int32_t nn_dot(std::span<int16_t const> a, std::span<int16_t const> b) {
    return dot(a.data(), b.data(), a.size());
}

void nn_conv_row(
    std::span<int32_t> acc,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    int stride
) {
    size_t const outputs = acc.size();
    int32_t* const out = acc.data();
    int16_t const* const in = input.data();
    size_t x = 0;
    if (stride == 1) {
        for (; x + 16 <= outputs; x += 16) {
            conv_row_s1_16(out, in, taps, x);
        }
        if (x + 8 <= outputs) {
            conv_row_s1_8(out, in, taps, x);
            x += 8;
        }
    } else if (stride == 2 && taps.size() >= 2) {
        for (; x + 8 <= outputs; x += 8) {
            conv_row_s2_8(out, in, taps, x);
        }
        if (x + 4 <= outputs) {
            conv_row_s2_4(out, in, taps, x);
            x += 4;
        }
    }
    auto const step = static_cast<size_t>(stride);
    for (; x < outputs; ++x) {
        out[x] += dot(in + (x * step), taps.data(), taps.size());
    }
}

// The sums of the scalar kernel in four registers: register r holds sums 8r to 8r + 7. After the
// steps of 32 values, register r takes values 8r to 8r + 7 of what is left, under a mask that
// ends with the row.
float nn_dot_f32(std::span<float const> a, std::span<float const> b) {
    alignas(32) static constexpr std::array<int32_t, 16> ends{
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    };
    float const* const pa = a.data();
    float const* const pb = b.data();
    size_t const n = a.size();
    size_t i = 0;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i + 8), _mm256_loadu_ps(pb + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i + 16), _mm256_loadu_ps(pb + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i + 24), _mm256_loadu_ps(pb + i + 24), s3);
    }
    auto const rest = [&](size_t block, __m256 sum) {
        size_t const from = std::min(i + (8 * block), n);
        size_t const count = std::min<size_t>(n - from, 8);
        __m256i const mask = yy_loadu_256(ends.data() + (8 - count));
        return _mm256_fmadd_ps(
            _mm256_maskload_ps(pa + from, mask),
            _mm256_maskload_ps(pb + from, mask),
            sum
        );
    };
    if (i < n) {
        s0 = rest(0, s0);
        s1 = rest(1, s1);
        s2 = rest(2, s2);
        s3 = rest(3, s3);
    }
    __m256 const sum = _mm256_add_ps(_mm256_add_ps(s0, s2), _mm256_add_ps(s1, s3));
    __m128 lanes = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    lanes = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
    lanes = _mm_add_ss(lanes, _mm_shuffle_ps(lanes, lanes, 1));
    return _mm_cvtss_f32(lanes);
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
