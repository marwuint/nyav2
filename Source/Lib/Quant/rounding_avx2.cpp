// AVX2 variants of the plain rounding passes in rounding.cpp, which are their specification.
//
// The scaled values are below 2^52, so 64-bit lanes hold every step of the arithmetic. The
// bracket logic of the scalar kernels reduces to additions and shifts:
//  - without TCQ the level is `(scaled + offset) >> 8`: the upper point is taken when the low
//    eight bits plus the offset carry;
//  - quantizer 0 of TCQ moves in steps of two half points, so the level is
//    `(scaled + 2 * offset) >> 9`;
//  - quantizer 1 is `[scaled >= 256 - offset]` below one lattice step, and above it the same
//    as quantizer 0 shifted by one step: `((scaled - 256 + 2 * offset) >> 9) + 1`.
// `rounding_test` checks them against the scalar bracket code, boundaries included.
// The tail of a span shorter than a vector goes through the scalar code, so nothing outside the
// spans is read or written.
//
// Written for this codebase (see rounding.hpp), in the style of quantize_avx2.cpp.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Quant/rounding.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics, bugprone-signed-bitwise)
namespace nyav2::avx2 {

namespace {

// The low 32 bits of each 64-bit lane of two vectors, in order: lanes 0 to 3 of `a` then 0 to 3
// of `b`.
[[nodiscard]] __m256i rounding_narrow(__m256i const a, __m256i const b) {
    __m256i const pick = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    __m128i const low = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(a, pick));
    __m128i const high = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(b, pick));
    return _mm256_set_m128i(high, low);
}

// min(a, b) of 64-bit lanes (AVX2 has no 64-bit minimum).
[[nodiscard]] __m256i rounding_min_epi64(__m256i const a, __m256i const b) {
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}

// The offsets of positions i to i + 3 as 64-bit lanes.
[[nodiscard]] __m256i rounding_offsets_4(RoundingOffsets const& rounding, size_t const i) {
    if (rounding.per_position.empty()) {
        return _mm256_set1_epi64x(rounding.uniform);
    }
    return _mm256_cvtepu8_epi64(xx_loadl_32(rounding.per_position.data() + i));
}

} // namespace

int scan_end_scaled(
    std::span<int64_t const> const scaled,
    std::span<int16_t const> const iscan,
    int64_t const threshold
) {
    size_t const n = scaled.size();
    // v >= threshold  <=>  v > threshold - 1.
    __m256i const below = _mm256_set1_epi64x(threshold - 1);
    __m256i const one = _mm256_set1_epi64x(1);
    // The largest `iscan + 1` of a position that reaches the threshold, per 32-bit half of each
    // lane (the high halves stay zero).
    __m256i best = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i const reaches = _mm256_cmpgt_epi64(yy_loadu_256(scaled.data() + i), below);
        __m256i const next =
            _mm256_add_epi64(_mm256_cvtepu16_epi64(xx_loadl_64(iscan.data() + i)), one);
        best = _mm256_max_epu32(best, _mm256_and_si256(next, reaches));
    }
    __m128i m = _mm_max_epu32(_mm256_castsi256_si128(best), _mm256_extracti128_si256(best, 1));
    m = _mm_max_epu32(m, _mm_unpackhi_epi64(m, m));
    auto end = _mm_cvtsi128_si32(m);
    for (; i < n; ++i) {
        if (scaled[i] >= threshold) {
            end = std::max(end, iscan[i] + 1);
        }
    }
    return end;
}

void round_plain_levels(
    std::span<Coeff const> const coeff,
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> const out
) {
    size_t const n = coeff.size();
    __m256i const top = _mm256_set1_epi64x(rounding_max_level);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        auto const level = [&](size_t const at) {
            __m256i const sum = _mm256_add_epi64(
                yy_loadu_256(scaled.data() + at),
                rounding_offsets_4(rounding, at)
            );
            return rounding_min_epi64(_mm256_srli_epi64(sum, rounding_bits), top);
        };
        __m256i const magnitude = rounding_narrow(level(i), level(i + 4));
        // Negated where the coefficient is (a zero coefficient keeps the level, as in the scalar
        // kernel).
        __m256i const negative = _mm256_srai_epi32(yy_loadu_256(coeff.data() + i), 31);
        yy_storeu_256(
            out.data() + i,
            _mm256_sub_epi32(_mm256_xor_si256(magnitude, negative), negative)
        );
    }
    if (i < n) {
        // The scalar kernel's tail: the same arithmetic, one coefficient at a time.
        for (; i < n; ++i) {
            int64_t const sum = scaled[i] + rounding.at(static_cast<int>(i));
            auto const level =
                static_cast<int32_t>(std::min<int64_t>(sum >> rounding_bits, rounding_max_level));
            out[i] = coeff[i] < 0 ? -level : level;
        }
    }
}

void round_tcq_levels(
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> const level0,
    std::span<int32_t> const level1
) {
    size_t const n = scaled.size();
    __m256i const top0 = _mm256_set1_epi64x(rounding_max_tcq_level_0);
    __m256i const top1 = _mm256_set1_epi64x(rounding_max_tcq_level_1);
    __m256i const unit = _mm256_set1_epi64x(int64_t{1} << rounding_bits);
    __m256i const one = _mm256_set1_epi64x(1);
    __m256i const unit_less_one = _mm256_set1_epi64x((int64_t{1} << rounding_bits) - 1);

    // Both quantizers' levels of positions i to i + 3, as 64-bit lanes.
    struct Pair {
        __m256i zero;
        __m256i one;
    };

    auto const levels = [&](size_t const at) {
        __m256i const s = yy_loadu_256(scaled.data() + at);
        __m256i const offset = rounding_offsets_4(rounding, at);
        __m256i const twice = _mm256_add_epi64(offset, offset);
        __m256i const l0 = rounding_min_epi64(
            _mm256_srli_epi64(_mm256_add_epi64(s, twice), rounding_bits + 1),
            top0
        );
        // Above one lattice step: quantizer 0 of the scaled value less one step, plus one.
        __m256i const shifted = _mm256_sub_epi64(s, unit);
        __m256i const upper = rounding_min_epi64(
            _mm256_add_epi64(
                _mm256_srli_epi64(_mm256_add_epi64(shifted, twice), rounding_bits + 1),
                one
            ),
            top1
        );
        // Below it: 1 when the scaled value is at least `256 - offset`, else 0.
        __m256i const nearer =
            _mm256_and_si256(_mm256_cmpgt_epi64(s, _mm256_sub_epi64(unit_less_one, offset)), one);
        __m256i const above = _mm256_cmpgt_epi64(s, unit_less_one);
        return Pair{.zero = l0, .one = _mm256_blendv_epi8(nearer, upper, above)};
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        Pair const a = levels(i);
        Pair const b = levels(i + 4);
        yy_storeu_256(level0.data() + i, rounding_narrow(a.zero, b.zero));
        yy_storeu_256(level1.data() + i, rounding_narrow(a.one, b.one));
    }
    for (; i < n; ++i) {
        int64_t const s = scaled[i];
        int64_t const offset = rounding.at(static_cast<int>(i));
        level0[i] = static_cast<int32_t>(
            std::min<int64_t>((s + (2 * offset)) >> (rounding_bits + 1), rounding_max_tcq_level_0)
        );
        level1[i] =
            s < (int64_t{1} << rounding_bits)
                ? static_cast<int32_t>(s >= (int64_t{1} << rounding_bits) - offset)
                : static_cast<int32_t>(std::min<int64_t>(
                      ((s - (int64_t{1} << rounding_bits) + (2 * offset)) >> (rounding_bits + 1))
                          + 1,
                      rounding_max_tcq_level_1
                  ));
    }
}

void tcq_indices(
    std::span<Coeff const> const levels,
    std::span<uint8_t const> const quantizer,
    std::span<Coeff> const out
) {
    size_t const n = levels.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i const level = yy_loadu_256(levels.data() + i);
        __m256i const q = _mm256_cvtepu8_epi32(xx_loadl_64(quantizer.data() + i));
        __m256i const magnitude = _mm256_abs_epi32(level);
        // 2 * |level| - quantizer, or 0 where the level is 0, with the level's sign.
        __m256i const index = _mm256_and_si256(
            _mm256_sub_epi32(_mm256_add_epi32(magnitude, magnitude), q),
            _mm256_cmpgt_epi32(magnitude, _mm256_setzero_si256())
        );
        yy_storeu_256(out.data() + i, _mm256_sign_epi32(index, level));
    }
    for (; i < n; ++i) {
        int32_t const level = levels[i];
        int32_t const index = level == 0 ? 0 : (2 * (level < 0 ? -level : level)) - quantizer[i];
        out[i] = level < 0 ? -index : index;
    }
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics, bugprone-signed-bitwise)
