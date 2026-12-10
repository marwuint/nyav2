// AVX-512 variants of the dequantizer and the coefficient scaling in quantize.cpp, which are
// their specification, and the AVX2 variants widened (quantize_avx2.cpp has the arithmetic:
// the products' low 24 bits in 32-bit lanes, the quotients in doubles below 2^52).
//
// SVT-AV1 has no AVX-512 form of either. What AVX-512 changes: 16 levels (8 coefficients) a
// step, the sign restored under a mask (there is no `sign_epi32`), the DC step in the first lane
// of the first run by a masked broadcast, and the last run of a span, shorter than a vector,
// loaded and stored under a mask (a masked-off lane faults nothing), where AVX2 builds a lane
// mask from a compare. `scale_coefficients` converts between 64-bit integers and doubles with
// AVX-512DQ's `cvtepi64_pd` and `cvttpd_epi64`, which are exact below 2^53, instead of the
// bit trick of AVX2, and floors with `roundscale`.

#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Quant/quantize.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

void dequantize_block(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    BitDepth depth,
    std::span<Coeff> out
) {
    size_t const n = levels.size();
    auto const limit = static_cast<int32_t>(1U << static_cast<unsigned>(7 + bit_count(depth)));
    __m512i const ac = _mm512_set1_epi32(dequant[1]);
    // The DC step in the first lane of the first run.
    __m512i const with_dc = _mm512_mask_set1_epi32(ac, 1, dequant[0]);
    __m512i const low_24 = _mm512_set1_epi32(0xFFFFFF);
    __m512i const half_step =
        _mm512_set1_epi32(static_cast<int>(1U << static_cast<unsigned>(quant_table_bits - 1)));
    __m512i const half_weight =
        _mm512_set1_epi32(static_cast<int>(1U << static_cast<unsigned>(qm_weight_bits - 1)));
    __m512i const low = _mm512_set1_epi32(-limit);
    __m512i const high = _mm512_set1_epi32(limit - 1);
    __m128i const shift_count = _mm_cvtsi32_si128(shift);
    bool const weighted = !inverse_matrix.empty();
    // The levels and weights of positions i to i + 15 (the first `count` of them) to the
    // dequantized values.
    auto const run = [&](size_t i, size_t count) {
        __mmask16 const live = lanes_mask_32(count);
        __m512i const level = _mm512_maskz_loadu_epi32(live, levels.data() + i);
        __m512i step = i == 0 ? with_dc : ac;
        if (weighted) {
            __m128i const weights = _mm_maskz_loadu_epi8(live, inverse_matrix.data() + i);
            step = _mm512_srai_epi32(
                _mm512_add_epi32(
                    _mm512_mullo_epi32(step, _mm512_cvtepu8_epi32(weights)),
                    half_weight
                ),
                qm_weight_bits
            );
        }
        __m512i const kept =
            _mm512_and_si512(_mm512_mullo_epi32(_mm512_abs_epi32(level), step), low_24);
        __m512i const rounded =
            _mm512_srli_epi32(_mm512_add_epi32(kept, half_step), quant_table_bits);
        __m512i const magnitude = _mm512_srl_epi32(rounded, shift_count);
        // The magnitude takes the level's sign; a zero level dequantizes to zero either way.
        __m512i const dq = _mm512_mask_sub_epi32(
            magnitude,
            _mm512_movepi32_mask(level),
            _mm512_setzero_si512(),
            magnitude
        );
        _mm512_mask_storeu_epi32(
            out.data() + i,
            live,
            _mm512_min_epi32(_mm512_max_epi32(dq, low), high)
        );
    };
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        run(i, 16);
    }
    if (i < n) {
        run(i, n - i);
    }
}

void scale_coefficients(
    std::span<Coeff const> coeff,
    std::span<int32_t const> step,
    int bits,
    std::span<int64_t> out
) {
    size_t const n = coeff.size();
    __m128i const shift_count = _mm_cvtsi32_si128(bits);
    __m256i const one = _mm256_set1_epi32(1);
    // Eight coefficients and their steps to the eight quotients.
    auto const run = [&](__m256i values, __m256i steps) {
        // |INT32_MIN| is 2^31 when read as unsigned; |coeff| << bits is below 2^52, where the
        // conversions to double and back are exact.
        __m512i const numerator =
            _mm512_sll_epi64(_mm512_cvtepu32_epi64(_mm256_abs_epi32(values)), shift_count);
        __m512d const dividend = _mm512_cvtepi64_pd(numerator);
        __m512d const divisor = _mm512_cvtepi32_pd(_mm256_max_epi32(steps, one));
        __m512d const quotient = _mm512_roundscale_pd(
            _mm512_div_pd(dividend, divisor),
            _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC
        );
        return _mm512_cvttpd_epi64(quotient);
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_si512(
            out.data() + i,
            run(yy_loadu_256(coeff.data() + i), yy_loadu_256(step.data() + i))
        );
    }
    if (i < n) {
        auto const live = static_cast<__mmask8>(lanes_mask_32(n - i));
        __m256i const values = _mm256_maskz_loadu_epi32(live, coeff.data() + i);
        // A step of 1 in the lanes past the end keeps their division quiet.
        __m256i const steps = _mm256_mask_loadu_epi32(one, live, step.data() + i);
        _mm512_mask_storeu_epi64(out.data() + i, live, run(values, steps));
    }
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
