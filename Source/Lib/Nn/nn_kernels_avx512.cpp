// No upstream counterpart: SVT-AV1 has no int16 dot product or one-dimensional convolution row
// and no 16-bit AVX-512 form of one, so these kernels are written here: the AVX2 variants
// (nn_kernels_avx2.cpp) on 512-bit registers, with the last partial step under a mask. They
// borrow only the `yy_` and `zz_` load shorthands and the mask helpers of
// `Dsp/synonyms_avx512.hpp`.
//
// The AVX-512 variants of `nn_dot` and `nn_conv_row` (nn_kernels.cpp, their specification). The
// loader proves that no partial sum of a layer leaves int32 (Nn/nn_model.hpp), so the pairwise
// sums of `_mm512_madd_epi16` and any order of the lanes give the scalar result. A masked-off
// lane of a load faults nothing, so no step reads outside the spans. Fewer than 32 values of
// `nn_dot` take whole loads in narrower registers instead (`dot_short`).
//
// How `nn_conv_row` pairs taps is described in nn_kernels_avx2.cpp: the even and odd outputs
// of stride 1 are summed apart (32 outputs a step) and interleaved at the end; stride 2 takes
// 16 outputs a step; other strides, and a single tap at stride 2, take one dot per output. The
// last step of a row is masked: its loads stop at the end of the input, and its outputs at the
// end of `acc`.

#include "Dsp/synonyms_avx512.hpp"
#include "Nn/nn_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

// Four values in the low half of a register.
[[nodiscard]] __m128i load_four(int16_t const* a) {
    return _mm_loadl_epi64(reinterpret_cast<__m128i const*>(a));
}

// Fewer than 32 values, the length of most dense layers' inputs: whole loads of 16, 8 and 4
// values and the last three by themselves, as the AVX2 variant ends. A masked load cannot
// take the values the layer before has just stored one by one out of the store buffer.
[[nodiscard]] int32_t dot_short(int16_t const* a, int16_t const* b, size_t n) {
    size_t i = 0;
    __m128i sum = _mm_setzero_si128();
    if (n >= 16) {
        __m256i const product = _mm256_madd_epi16(yy_loadu_256(a), yy_loadu_256(b));
        sum = _mm_add_epi32(_mm256_castsi256_si128(product), _mm256_extracti128_si256(product, 1));
        i = 16;
    }
    if (i + 8 <= n) {
        sum = _mm_add_epi32(sum, _mm_madd_epi16(xx_loadu_128(a + i), xx_loadu_128(b + i)));
        i += 8;
    }
    if (i + 4 <= n) {
        sum = _mm_add_epi32(sum, _mm_madd_epi16(load_four(a + i), load_four(b + i)));
        i += 4;
    }
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t total = _mm_cvtsi128_si32(sum);
    for (; i < n; ++i) {
        total += int32_t{a[i]} * int32_t{b[i]};
    }
    return total;
}

[[nodiscard]] int32_t dot(int16_t const* a, int16_t const* b, size_t n) {
    if (n < 32) {
        return dot_short(a, b, n);
    }
    size_t i = 0;
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    for (; i + 64 <= n; i += 64) {
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(zz_loadu_512(a + i), zz_loadu_512(b + i)));
        acc1 = _mm512_add_epi32(
            acc1,
            _mm512_madd_epi16(zz_loadu_512(a + i + 32), zz_loadu_512(b + i + 32))
        );
    }
    if (i + 32 <= n) {
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(zz_loadu_512(a + i), zz_loadu_512(b + i)));
        i += 32;
    }
    if (i < n) {
        acc1 = _mm512_add_epi32(
            acc1,
            _mm512_madd_epi16(zz_loadu_mask_16(a + i, n - i), zz_loadu_mask_16(b + i, n - i))
        );
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
}

// Two taps as the 16-bit halves of one 32-bit multiplier.
[[nodiscard]] int32_t tap_pair(int16_t low, int16_t high) {
    return static_cast<int32_t>(
        static_cast<uint32_t>(static_cast<uint16_t>(low))
        | (static_cast<uint32_t>(static_cast<uint16_t>(high)) * 65536U)
    );
}

// A row of `input.size()` values, from which a step loads 32 at `at`: all of them, or (the last
// step) those that exist.
template<bool Masked>
[[nodiscard]] __m512i load_row(std::span<int16_t const> input, size_t at) {
    if constexpr (Masked) {
        return zz_loadu_mask_16(input.data() + at, std::min<size_t>(32, input.size() - at));
    } else {
        return zz_loadu_512(input.data() + at);
    }
}

// Adds `v` to the `count` (0 to 16) outputs at `out`.
void add_outputs(int32_t* out, __m512i v, size_t count) {
    __mmask16 const mask = lanes_mask_32(count);
    __m512i const sum = _mm512_add_epi32(_mm512_maskz_loadu_epi32(mask, out), v);
    _mm512_mask_storeu_epi32(out, mask, sum);
}

// Stride 1, outputs [x, x + 32) (`count` of them when Masked, else all).
template<bool Masked>
void conv_row_s1(
    int32_t* out,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    size_t x,
    size_t count
) {
    size_t const n = taps.size();
    __m512i even = _mm512_setzero_si512();
    __m512i odd = _mm512_setzero_si512();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m512i const w = _mm512_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        even = _mm512_add_epi32(even, _mm512_madd_epi16(load_row<Masked>(input, x + k), w));
        odd = _mm512_add_epi32(odd, _mm512_madd_epi16(load_row<Masked>(input, x + k + 1), w));
    }
    if (k < n) {
        __m512i const v = load_row<Masked>(input, x + k);
        even =
            _mm512_add_epi32(even, _mm512_madd_epi16(v, _mm512_set1_epi32(tap_pair(taps[k], 0))));
        odd = _mm512_add_epi32(odd, _mm512_madd_epi16(v, _mm512_set1_epi32(tap_pair(0, taps[k]))));
    }
    // Outputs 0 2 4 .. and 1 3 5 .. back to 0 1 2 ..: the unpacks give the outputs of each
    // 128-bit lane as 0-3 (low) and 4-7 (high) of its eight; the permutes put the 64-bit
    // halves in order.
    __m512i const low = _mm512_unpacklo_epi32(even, odd);
    __m512i const high = _mm512_unpackhi_epi32(even, odd);
    __m512i const first =
        _mm512_permutex2var_epi64(low, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), high);
    __m512i const second =
        _mm512_permutex2var_epi64(low, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), high);
    if constexpr (Masked) {
        add_outputs(out + x, first, std::min<size_t>(count, 16));
        add_outputs(out + x + 16, second, count > 16 ? count - 16 : 0);
    } else {
        add_outputs(out + x, first, 16);
        add_outputs(out + x + 16, second, 16);
    }
}

// Stride 2 (taps.size() >= 2), outputs [x, x + 16) (`count` of them when Masked, else all).
template<bool Masked>
void conv_row_s2(
    int32_t* out,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    size_t x,
    size_t count
) {
    size_t const n = taps.size();
    __m512i sum = _mm512_setzero_si512();
    size_t k = 0;
    for (; k + 2 <= n; k += 2) {
        __m512i const w = _mm512_set1_epi32(tap_pair(taps[k], taps[k + 1]));
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(load_row<Masked>(input, (2 * x) + k), w));
    }
    if (k < n) {
        __m512i const w = _mm512_set1_epi32(tap_pair(0, taps[k]));
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(load_row<Masked>(input, (2 * x) + k - 1), w));
    }
    add_outputs(out + x, sum, Masked ? count : 16);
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
    size_t x = 0;
    if (stride == 1) {
        for (; x + 32 <= outputs; x += 32) {
            conv_row_s1<false>(out, input, taps, x, 32);
        }
        if (x < outputs) {
            conv_row_s1<true>(out, input, taps, x, outputs - x);
            x = outputs;
        }
    } else if (stride == 2 && taps.size() >= 2) {
        for (; x + 16 <= outputs; x += 16) {
            conv_row_s2<false>(out, input, taps, x, 16);
        }
        if (x < outputs) {
            conv_row_s2<true>(out, input, taps, x, outputs - x);
            x = outputs;
        }
    }
    auto const step = static_cast<size_t>(stride);
    for (; x < outputs; ++x) {
        out[x] += dot(input.data() + (x * step), taps.data(), taps.size());
    }
}

// The sums of the scalar kernel in two registers: the first holds sums 0 to 15. After the steps
// of 32 values, each register takes its sixteen values of what is left, under a mask that ends
// with the row.
float nn_dot_f32(std::span<float const> a, std::span<float const> b) {
    float const* const pa = a.data();
    float const* const pb = b.data();
    size_t const n = a.size();
    size_t i = 0;
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa + i), _mm512_loadu_ps(pb + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(pa + i + 16), _mm512_loadu_ps(pb + i + 16), s1);
    }
    auto const rest = [&](size_t block, __m512 sum) {
        size_t const from = std::min(i + (16 * block), n);
        size_t const count = std::min<size_t>(n - from, 16);
        auto const mask = static_cast<__mmask16>((1U << count) - 1U);
        return _mm512_fmadd_ps(
            _mm512_maskz_loadu_ps(mask, pa + from),
            _mm512_maskz_loadu_ps(mask, pb + from),
            sum
        );
    };
    if (i < n) {
        s0 = rest(0, s0);
        s1 = rest(1, s1);
    }
    __m512 const sum = _mm512_add_ps(s0, s1);
    __m256 const half = _mm256_add_ps(
        _mm512_castps512_ps256(sum),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum), 1))
    );
    __m128 lanes = _mm_add_ps(_mm256_castps256_ps128(half), _mm256_extractf128_ps(half, 1));
    lanes = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
    lanes = _mm_add_ss(lanes, _mm_shuffle_ps(lanes, lanes, 1));
    return _mm_cvtss_f32(lanes);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
