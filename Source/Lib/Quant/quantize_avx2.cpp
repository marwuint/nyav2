// AVX2 variants of the dequantizer, the coefficient scaling and the reconstruction error in
// quantize.cpp, which are their specification.
//
// Dequantizing keeps 24 bits of |level| * step, which the low 32 bits of the product hold, so
// one 32-bit multiply per lane is exact. Scaling divides |coeff| << bits (below 2^52) by the
// step in doubles: both are exact there, and the correctly rounded quotient of an integer
// below 2^52 by a smaller positive integer never reaches the next integer up, so its floor is
// the integer quotient. The last run of a span shorter than a vector is loaded and stored
// under a mask, so nothing outside the spans is touched.
//
// The reconstruction error is AVM's av2_highbd_block_error_avx2
// (av2/encoder/x86/highbd_block_error_intrin_avx2.c): differences in 32 bits, squared into 64
// bits by the signed even-lane multiply on the even lanes and on the odd ones shifted down.
// Here the sums stay in registers to the end instead of passing through memory every sixteen
// coefficients, eight coefficients make a step with a masked last one instead of requiring a
// multiple of sixteen, and there is no bit-depth rounding (the caller scales).

#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Quant/quantize.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// The first `count` 32-bit lanes set.
__m256i lanes_32(size_t count) {
    __m256i const index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count)), index);
}

} // namespace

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
    __m256i const ac = _mm256_set1_epi32(dequant[1]);
    // The DC step in the first lane of the first run.
    __m256i const with_dc = _mm256_blend_epi32(ac, _mm256_set1_epi32(dequant[0]), 1);
    __m256i const low_24 = _mm256_set1_epi32(0xFFFFFF);
    __m256i const half_step =
        _mm256_set1_epi32(static_cast<int>(1U << static_cast<unsigned>(quant_table_bits - 1)));
    __m256i const half_weight =
        _mm256_set1_epi32(static_cast<int>(1U << static_cast<unsigned>(qm_weight_bits - 1)));
    __m256i const low = _mm256_set1_epi32(-limit);
    __m256i const high = _mm256_set1_epi32(limit - 1);
    __m128i const shift_count = _mm_cvtsi32_si128(shift);
    // The levels and weights of positions i to i + 7 (zero past the end) to the dequantized
    // values.
    auto const run = [&](size_t i, __m256i level, __m128i weights) {
        __m256i step = i == 0 ? with_dc : ac;
        if (!inverse_matrix.empty()) {
            step = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(step, _mm256_cvtepu8_epi32(weights)),
                    half_weight
                ),
                qm_weight_bits
            );
        }
        __m256i const kept =
            _mm256_and_si256(_mm256_mullo_epi32(_mm256_abs_epi32(level), step), low_24);
        __m256i const rounded =
            _mm256_srli_epi32(_mm256_add_epi32(kept, half_step), quant_table_bits);
        // The magnitude takes the level's sign; a zero level dequantizes to zero either way.
        __m256i const dq = _mm256_sign_epi32(_mm256_srl_epi32(rounded, shift_count), level);
        return _mm256_min_epi32(_mm256_max_epi32(dq, low), high);
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i const weights =
            inverse_matrix.empty() ? _mm_setzero_si128() : xx_loadl_64(inverse_matrix.data() + i);
        yy_storeu_256(out.data() + i, run(i, yy_loadu_256(levels.data() + i), weights));
    }
    if (i < n) {
        size_t const rest = n - i;
        __m256i const mask = lanes_32(rest);
        std::array<QmVal, 8> weights{};
        if (!inverse_matrix.empty()) {
            std::memcpy(weights.data(), inverse_matrix.data() + i, rest);
        }
        __m256i const level = _mm256_maskload_epi32(levels.data() + i, mask);
        _mm256_maskstore_epi32(out.data() + i, mask, run(i, level, xx_loadl_64(weights.data())));
    }
}

void scale_coefficients(
    std::span<Coeff const> coeff,
    std::span<int32_t const> step,
    int bits,
    std::span<int64_t> out
) {
    size_t const n = coeff.size();
    // 2^52 as a double, and its bits: the double 2^52 + x of an integer 0 <= x < 2^52 has the
    // bits of 2^52 plus x.
    __m256d const magic = _mm256_set1_pd(4503599627370496.0);
    __m256i const magic_bits = _mm256_castpd_si256(magic);
    __m128i const shift_count = _mm_cvtsi32_si128(bits);
    __m128i const one = _mm_set1_epi32(1);
    // Four coefficients and their steps to the four quotients.
    auto const run = [&](__m128i values, __m128i steps) {
        // |INT32_MIN| is 2^31 when read as unsigned.
        __m256i const numerator =
            _mm256_sll_epi64(_mm256_cvtepu32_epi64(_mm_abs_epi32(values)), shift_count);
        __m256d const dividend =
            _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(numerator, magic_bits)), magic);
        __m256d const divisor = _mm256_cvtepi32_pd(_mm_max_epi32(steps, one));
        __m256d const quotient = _mm256_floor_pd(_mm256_div_pd(dividend, divisor));
        return _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(quotient, magic)), magic_bits);
    };
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        yy_storeu_256(
            out.data() + i,
            run(xx_loadu_128(coeff.data() + i), xx_loadu_128(step.data() + i))
        );
    }
    if (i < n) {
        __m128i const mask = _mm256_castsi256_si128(lanes_32(n - i));
        __m128i const values = _mm_maskload_epi32(coeff.data() + i, mask);
        // A step of 1 in the lanes past the end keeps their division quiet.
        __m128i const steps = _mm_blendv_epi8(one, _mm_maskload_epi32(step.data() + i, mask), mask);
        // Each 64-bit lane is stored when the top bit of its mask is set. The intrinsic takes
        // `long long`, which int64_t is not.
        __m256i const wide_mask = _mm256_cvtepi32_epi64(mask);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        auto* const target = reinterpret_cast<long long*>(out.data() + i);
        _mm256_maskstore_epi64(target, wide_mask, run(values, steps));
    }
}

CoeffError coeff_error(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff) {
    size_t const n = coeff.size();
    __m256i error = _mm256_setzero_si256();
    __m256i energy = _mm256_setzero_si256();
    // The squares of eight 32-bit values summed into four 64-bit lanes: the even values, and the
    // odd ones moved down to the low halves the multiply reads.
    auto const squares = [](__m256i const v) {
        __m256i const odd = _mm256_srli_epi64(v, 32);
        return _mm256_add_epi64(_mm256_mul_epi32(v, v), _mm256_mul_epi32(odd, odd));
    };
    auto const add = [&](__m256i const values, __m256i const reconstructed) {
        error = _mm256_add_epi64(error, squares(_mm256_sub_epi32(values, reconstructed)));
        energy = _mm256_add_epi64(energy, squares(values));
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        add(yy_loadu_256(coeff.data() + i), yy_loadu_256(dqcoeff.data() + i));
    }
    if (i < n) {
        // Zero in the lanes past the end: they add nothing.
        __m256i const mask = lanes_32(n - i);
        add(_mm256_maskload_epi32(coeff.data() + i, mask),
            _mm256_maskload_epi32(dqcoeff.data() + i, mask));
    }
    auto const total = [](__m256i const v) {
        __m128i const pair = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        return static_cast<int64_t>(_mm_cvtsi128_si64(_mm_add_epi64(pair, _mm_unpackhi_epi64(pair, pair))));
    };
    return {.error = total(error), .energy = total(energy)};
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
