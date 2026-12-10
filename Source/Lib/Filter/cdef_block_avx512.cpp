// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX512/cdef_block_avx512.c
// (svt_cdef_filter_block_8xn_16_avx512, loadu_u16_8x4_avx512, constrain16_avx512,
// cdef_filter_block_8xn_16_pri_avx512, cdef_filter_block_8xn_16_sec_avx512)
//
// AVX-512 variant of `cdef_filter_block` (AV2 spec 7.18); the scalar kernel in cdef_block.cpp
// is its specification and cdef_block_avx2.cpp has the changes from SVT-AV1 that both share
// (16-bit paths only, one body with the tap groups the filter kind enables as template
// parameters, no clamp unless both groups are on, the secondary taps of AV2, no access
// outside the block and its border). What this file changes:
// - Four rows of 8 samples are one register of 32 lanes, where the AVX2 variant holds two, so
//   a block of 8 rows takes two passes instead of four. As in upstream, a row is a 128-bit
//   lane: two loads of two rows, joined.
// - A block 4 wide, or of a height that is not a multiple of four, runs the AVX2 variant: a
//   4x4 block is one AVX2 register already.
// - `cdef_find_dir` has no AVX-512 variant (the table keeps AVX2's): a block is one 8x8 of
//   16-bit samples, which the AVX2 variant holds in eight registers of 128 bits, and
//   nothing in the direction search is wide enough for 512.

#include "Common/bit_math.hpp"
#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/cdef_block.hpp"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr auto cdef512_directions = cdef_directions_padded;
constexpr auto cdef512_pri_taps = cdef_pri_taps;
constexpr auto cdef512_sec_taps = cdef_sec_taps;
constexpr int cdef512_rows_per_pass = 4;

// sign(a-b) * min(abs(a-b), max(0, threshold - (abs(a-b) >> adjdamp)))
[[nodiscard]] __m512i cdef512_constrain(
    __m512i in0,
    __m512i in1,
    __m512i threshold,
    __m128i adjdamp
) {
    __m512i const diff = _mm512_sub_epi16(in0, in1);
    __m512i const sign = _mm512_srai_epi16(diff, 15);
    __m512i const a = _mm512_abs_epi16(diff);
    __m512i const l = _mm512_srl_epi16(a, adjdamp);
    __m512i const s = _mm512_subs_epu16(threshold, l);
    __m512i const m = _mm512_min_epi16(a, s);
    __m512i const d = _mm512_add_epi16(sign, m);
    return _mm512_xor_si512(d, sign);
}

// The shift of `constrain`: damping less the position of the threshold's top bit. A zero
// threshold constrains everything to zero whatever the shift.
[[nodiscard]] __m128i cdef512_damping_shift(int strength, int damping) {
    if (strength == 0) {
        return _mm_setzero_si128();
    }
    int const shift = damping - (std::bit_width(static_cast<unsigned>(strength)) - 1);
    return _mm_cvtsi32_si128(shift < 0 ? 0 : shift);
}

// Four rows of 8 samples, in the four 128-bit lanes of a register.
[[nodiscard]] __m512i cdef512_load_rows(Sample const* src, ptrdiff_t stride) {
    __m256i const top = _mm256_inserti128_si256(
        _mm256_castsi128_si256(xx_loadu_128(src)),
        xx_loadu_128(src + stride),
        1
    );
    __m256i const bottom = _mm256_inserti128_si256(
        _mm256_castsi128_si256(xx_loadu_128(src + (2 * stride))),
        xx_loadu_128(src + (3 * stride)),
        1
    );
    return _mm512_inserti64x4(_mm512_castsi256_si512(top), bottom, 1);
}

void cdef512_store_rows(Sample* dst, ptrdiff_t stride, __m512i rows) {
    xx_storeu_128(dst, _mm512_castsi512_si128(rows));
    xx_storeu_128(dst + stride, _mm512_extracti32x4_epi32(rows, 1));
    xx_storeu_128(dst + (2 * stride), _mm512_extracti32x4_epi32(rows, 2));
    xx_storeu_128(dst + (3 * stride), _mm512_extracti32x4_epi32(rows, 3));
}

// max ignores CDEF_VERY_LARGE (samples outside the frame), min does not.
void cdef512_track_range(__m512i p, __m512i large, __m512i* max, __m512i* min) {
    *max = _mm512_mask_max_epi16(*max, _mm512_cmpneq_epi16_mask(p, large), p, *max);
    *min = _mm512_min_epi16(*min, p);
}

// One block of 8 columns. `Pri` and `Sec` are the tap groups the filter kind enables; the result
// is clamped to the range of the taps when both are.
template<bool Pri, bool Sec>
void cdef512_filter_block(PlaneView dst, ConstPlaneView in, CdefFilterParams const& params) {
    constexpr bool clip = Pri && Sec;
    auto const offsets = [](int dir) {
        return cdef512_directions[static_cast<size_t>(dir) + 2U];
    };
    int const coeff_shift = bit_count(params.depth) - 8;
    std::array<int, 2> const po = offsets(params.dir);
    std::array<int, 2> const s1 = offsets(params.dir + 2);
    std::array<int, 2> const s2 = offsets(params.dir - 2);
    std::array<int, 2> const& pri_taps =
        cdef512_pri_taps[static_cast<size_t>((params.pri_strength >> coeff_shift) & 1)];
    __m512i const large = _mm512_set1_epi16(static_cast<int16_t>(cdef_very_large));
    __m512i const pri_strength = _mm512_set1_epi16(static_cast<int16_t>(params.pri_strength));
    __m512i const sec_strength = _mm512_set1_epi16(static_cast<int16_t>(params.sec_strength));
    __m128i const pri_shift = cdef512_damping_shift(params.pri_strength, params.pri_damping);
    __m128i const sec_shift = cdef512_damping_shift(params.sec_strength, params.sec_damping);
    ptrdiff_t const stride = in.stride;

    for (int i = 0; i < in.height; i += cdef512_rows_per_pass) {
        Sample const* const src = in.data + (i * stride);
        __m512i const row = cdef512_load_rows(src, stride);
        __m512i sum = _mm512_setzero_si512();
        __m512i max = row; // NOLINT(misc-const-correctness): clip only
        __m512i min = row; // NOLINT(misc-const-correctness): clip only

        if constexpr (Pri) {
            for (size_t k = 0; k < 2; ++k) {
                __m512i const p0 = cdef512_load_rows(src + po[k], stride);
                __m512i const p1 = cdef512_load_rows(src - po[k], stride);
                if constexpr (clip) {
                    cdef512_track_range(p0, large, &max, &min);
                    cdef512_track_range(p1, large, &max, &min);
                }
                __m512i const q0 = cdef512_constrain(p0, row, pri_strength, pri_shift);
                __m512i const q1 = cdef512_constrain(p1, row, pri_strength, pri_shift);
                // sum += pri_taps * (p0 + p1)
                sum = _mm512_add_epi16(
                    sum,
                    _mm512_mullo_epi16(
                        _mm512_set1_epi16(static_cast<int16_t>(pri_taps[k])),
                        _mm512_add_epi16(q0, q1)
                    )
                );
            }
        }
        if constexpr (Sec) {
            for (size_t k = 0; k < 2; ++k) {
                __m512i const p0 = cdef512_load_rows(src + s1[k], stride);
                __m512i const p1 = cdef512_load_rows(src - s1[k], stride);
                __m512i const p2 = cdef512_load_rows(src + s2[k], stride);
                __m512i const p3 = cdef512_load_rows(src - s2[k], stride);
                if constexpr (clip) {
                    cdef512_track_range(p0, large, &max, &min);
                    cdef512_track_range(p1, large, &max, &min);
                    cdef512_track_range(p2, large, &max, &min);
                    cdef512_track_range(p3, large, &max, &min);
                }
                __m512i const q0 = cdef512_constrain(p0, row, sec_strength, sec_shift);
                __m512i const q1 = cdef512_constrain(p1, row, sec_strength, sec_shift);
                __m512i const q2 = cdef512_constrain(p2, row, sec_strength, sec_shift);
                __m512i const q3 = cdef512_constrain(p3, row, sec_strength, sec_shift);
                // sum += sec_taps * (p0 + p1 + p2 + p3)
                sum = _mm512_add_epi16(
                    sum,
                    _mm512_mullo_epi16(
                        _mm512_set1_epi16(static_cast<int16_t>(cdef512_sec_taps[k])),
                        _mm512_add_epi16(_mm512_add_epi16(q0, q1), _mm512_add_epi16(q2, q3))
                    )
                );
            }
        }

        // res = row + ((sum - (sum < 0) + 8) >> 4)
        sum = _mm512_mask_add_epi16(
            sum,
            _mm512_cmpgt_epi16_mask(_mm512_setzero_si512(), sum),
            sum,
            _mm512_set1_epi16(-1)
        );
        __m512i res = _mm512_srai_epi16(_mm512_add_epi16(sum, _mm512_set1_epi16(8)), 4);
        res = _mm512_add_epi16(row, res);
        if constexpr (clip) {
            res = _mm512_min_epi16(_mm512_max_epi16(res, min), max);
        }
        cdef512_store_rows(dst.data + (i * dst.stride), dst.stride, res);
    }
}

} // namespace

void cdef_filter_block(
    CdefFilterKind const kind,
    PlaneView const dst,
    ConstPlaneView const in,
    CdefFilterParams const& params
) {
    if (in.width != 8 || in.height % cdef512_rows_per_pass != 0 || kind == CdefFilterKind::Copy) {
        avx2::cdef_filter_block(kind, dst, in, params);
        return;
    }
    switch (kind) {
    case CdefFilterKind::PrimaryAndSecondary:
        cdef512_filter_block<true, true>(dst, in, params);
        break;
    case CdefFilterKind::PrimaryOnly:
        cdef512_filter_block<true, false>(dst, in, params);
        break;
    case CdefFilterKind::SecondaryOnly:
        cdef512_filter_block<false, true>(dst, in, params);
        break;
    case CdefFilterKind::Copy:
        break;
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
