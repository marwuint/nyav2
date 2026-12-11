// AVX-512 variants of the plain rounding passes in rounding.cpp, which are their specification:
// the AVX2 variants (rounding_avx2.cpp has the arithmetic) on 512-bit registers. What AVX-512
// changes: eight 64-bit lanes a register; 64-bit minimum, maximum and unsigned maximum
// instructions (`min_epi64`, `max_epu64`) where AVX2 compares and blends; a compare that
// produces a mask register, which selects and negates directly; `vpmovqd` to narrow 64-bit
// lanes; and a masked tail, where AVX2 finishes in scalar code (a masked-off lane faults
// nothing, so nothing outside the spans is read or written).
//
// Written for this codebase (see rounding.hpp).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Quant/rounding.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

// The offsets of positions at to at + 7 under `live` as 64-bit lanes (zero in the other lanes).
[[nodiscard]] __m512i rounding_offsets_8(
    RoundingOffsets const& rounding,
    size_t const at,
    __mmask8 const live
) {
    if (rounding.per_position.empty()) {
        return _mm512_set1_epi64(rounding.uniform);
    }
    return _mm512_cvtepu8_epi64(_mm_maskz_loadu_epi8(live, rounding.per_position.data() + at));
}

[[nodiscard]] __mmask8 rounding_live(size_t const n, size_t const at) {
    return static_cast<__mmask8>(lanes_mask_32(n - at < 8 ? n - at : 8));
}

} // namespace

int scan_end_scaled(
    std::span<int64_t const> const scaled,
    std::span<int16_t const> const iscan,
    int64_t const threshold
) {
    size_t const n = scaled.size();
    __m512i const limit = _mm512_set1_epi64(threshold);
    __m512i const one = _mm512_set1_epi64(1);
    // The largest `iscan + 1` of a position that reaches the threshold.
    __m512i best = _mm512_setzero_si512();
    for (size_t i = 0; i < n; i += 8) {
        __mmask8 const live = rounding_live(n, i);
        __m512i const value = _mm512_maskz_loadu_epi64(live, scaled.data() + i);
        __mmask8 const reaches = _mm512_mask_cmpge_epi64_mask(live, value, limit);
        __m512i const next = _mm512_add_epi64(
            _mm512_cvtepu16_epi64(_mm_maskz_loadu_epi16(live, iscan.data() + i)),
            one
        );
        best = _mm512_mask_max_epu64(best, reaches, best, next);
    }
    return static_cast<int>(_mm512_reduce_max_epu64(best));
}

void round_plain_levels(
    std::span<Coeff const> const coeff,
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<Coeff> const out
) {
    size_t const n = coeff.size();
    __m512i const top = _mm512_set1_epi64(rounding_max_level);
    // The levels of positions at to at + 7 as 32-bit lanes.
    auto const level = [&](size_t const at) {
        __mmask8 const live = rounding_live(n, at);
        __m512i const sum = _mm512_add_epi64(
            _mm512_maskz_loadu_epi64(live, scaled.data() + at),
            rounding_offsets_8(rounding, at, live)
        );
        return _mm512_cvtepi64_epi32(_mm512_min_epi64(_mm512_srli_epi64(sum, rounding_bits), top));
    };
    for (size_t i = 0; i < n; i += 16) {
        auto const live = lanes_mask_32(n - i < 16 ? n - i : 16);
        __m512i const magnitude = _mm512_inserti64x4(
            _mm512_castsi256_si512(level(i)),
            i + 8 < n ? level(i + 8) : _mm256_setzero_si256(),
            1
        );
        __m512i const value = _mm512_maskz_loadu_epi32(live, coeff.data() + i);
        // Negated where the coefficient is (a zero coefficient keeps the level, as in the
        // scalar kernel).
        __m512i const signed_level = _mm512_mask_sub_epi32(
            magnitude,
            _mm512_movepi32_mask(value),
            _mm512_setzero_si512(),
            magnitude
        );
        _mm512_mask_storeu_epi32(out.data() + i, live, signed_level);
    }
}

void round_tcq_levels(
    std::span<int64_t const> const scaled,
    RoundingOffsets const& rounding,
    std::span<int32_t> const level0,
    std::span<int32_t> const level1
) {
    size_t const n = scaled.size();
    __m512i const top0 = _mm512_set1_epi64(rounding_max_tcq_level_0);
    __m512i const top1 = _mm512_set1_epi64(rounding_max_tcq_level_1);
    __m512i const unit = _mm512_set1_epi64(int64_t{1} << rounding_bits);
    __m512i const one = _mm512_set1_epi64(1);
    __m512i const unit_less_one = _mm512_set1_epi64((int64_t{1} << rounding_bits) - 1);

    struct Pair {
        __m256i zero;
        __m256i one;
    };

    // Both quantizers' levels of positions at to at + 7, as 32-bit lanes.
    auto const levels = [&](size_t const at) {
        __mmask8 const live = rounding_live(n, at);
        __m512i const s = _mm512_maskz_loadu_epi64(live, scaled.data() + at);
        __m512i const offset = rounding_offsets_8(rounding, at, live);
        __m512i const twice = _mm512_add_epi64(offset, offset);
        __m512i const l0 = _mm512_min_epi64(
            _mm512_srli_epi64(_mm512_add_epi64(s, twice), rounding_bits + 1),
            top0
        );
        // Above one lattice step: quantizer 0 of the scaled value less one step, plus one.
        __m512i const upper = _mm512_min_epi64(
            _mm512_add_epi64(
                _mm512_srli_epi64(
                    _mm512_add_epi64(_mm512_sub_epi64(s, unit), twice),
                    rounding_bits + 1
                ),
                one
            ),
            top1
        );
        // Below it: 1 when the scaled value is at least `256 - offset`, else 0.
        __mmask8 const nearer = _mm512_cmpgt_epi64_mask(s, _mm512_sub_epi64(unit_less_one, offset));
        __mmask8 const above = _mm512_cmpgt_epi64_mask(s, unit_less_one);
        __m512i const l1 =
            _mm512_mask_blend_epi64(above, _mm512_maskz_mov_epi64(nearer, one), upper);
        return Pair{.zero = _mm512_cvtepi64_epi32(l0), .one = _mm512_cvtepi64_epi32(l1)};
    };
    for (size_t i = 0; i < n; i += 16) {
        auto const live = lanes_mask_32(n - i < 16 ? n - i : 16);
        Pair const a = levels(i);
        Pair const b =
            i + 8 < n ? levels(i + 8) : Pair{_mm256_setzero_si256(), _mm256_setzero_si256()};
        _mm512_mask_storeu_epi32(
            level0.data() + i,
            live,
            _mm512_inserti64x4(_mm512_castsi256_si512(a.zero), b.zero, 1)
        );
        _mm512_mask_storeu_epi32(
            level1.data() + i,
            live,
            _mm512_inserti64x4(_mm512_castsi256_si512(a.one), b.one, 1)
        );
    }
}

void tcq_indices(
    std::span<Coeff const> const levels,
    std::span<uint8_t const> const quantizer,
    std::span<Coeff> const out
) {
    size_t const n = levels.size();
    for (size_t i = 0; i < n; i += 16) {
        auto const live = lanes_mask_32(n - i < 16 ? n - i : 16);
        __m512i const level = _mm512_maskz_loadu_epi32(live, levels.data() + i);
        __m512i const q = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(live, quantizer.data() + i));
        __m512i const magnitude = _mm512_abs_epi32(level);
        // 2 * |level| - quantizer, or 0 where the level is 0.
        __m512i const index = _mm512_maskz_sub_epi32(
            _mm512_cmpgt_epi32_mask(magnitude, _mm512_setzero_si512()),
            _mm512_add_epi32(magnitude, magnitude),
            q
        );
        __m512i const signed_index = _mm512_mask_sub_epi32(
            index,
            _mm512_movepi32_mask(level),
            _mm512_setzero_si512(),
            index
        );
        _mm512_mask_storeu_epi32(out.data() + i, live, signed_index);
    }
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
