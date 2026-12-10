// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2017, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from avm: avm_dsp/x86/blend_a64_mask_avx2.c
// (highbd_blend_a64_d16_mask_w16_avx2, highbd_blend_a64_d16_mask_subw0_subh0_w16_avx2,
// highbd_blend_a64_d16_mask_subw1_subh1_w16_avx2), avm_dsp/x86/blend_mask_sse4.h and
// avm_dsp/x86/blend_a64_mask_sse4.c (the mask halving of one subsampled axis)
// Derived from avm: avm_dsp/x86/convolve_avx2.h (highbd_comp_avg, highbd_convolve_rounding)
// Derived from svt-av1: Source/Lib/ASM_AVX2/blend_a64_mask_avx2.c
// (blend_a64_mask_sx_sy_avx2, blend_a64_mask_sx_avx2: the mask averaging with maddubs)
//
// AVX2 variants of the compound average, the compound mask blend and the inter-intra blend
// (AV2 spec 7.13.3.14 and 7.13.3.30); the scalar kernels in convolve.cpp and blend.cpp are
// their specification. What the port changes:
// - The compound predictions are the 32-bit `InterPred` of the spec, with no offset, so the
//   sources are not 16-bit words that a `madd` multiplies by the mask pair. A weighted sum is
//   m * p0 + (64 - m) * p1 = m * (p0 - p1) + (p1 << 6) with one 32-bit multiply per 8 samples;
//   the sum stays inside 32 bits (`compound_pred_range` times 64). Upstream's offset
//   subtraction goes away with the offset, and the clip is a `packus` (negative to 0) and a
//   minimum.
// - There is no standalone compound average upstream: `highbd_comp_avg` and
//   `highbd_convolve_rounding` are the two halves of the convolve's `do_average` step. The
//   kernel here is that step on two predictions, with the CWP weight pair (w, 16 - w) in
//   place of upstream's distance weights, written from them.
// - Blocks of any width and height of the precondition. Upstream takes powers of two from 4
//   and two rows at a time; each row here runs in steps of 16, 8 and 4 samples and the last
//   one to three samples take the scalar formula, so no row is read or written past its end.
// - Every subsampling the mask can have. Upstream's AVM falls back to C for a mask halved in
//   one axis; the horizontal halving is the `sx` path of SVT-AV1 and AVM's SSE4.1 file.
// - The inter-intra blend has no AVX2 source (AVM calls its SSE4.1 high bit depth mask
//   blend, which takes two sources and a destination); it takes the 16-bit `madd` of that
//   routine with the destination as the second source.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/masks.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

// The widest step is 16 samples, the narrowest vector step 4.
constexpr int step_wide = 16;
constexpr int step_mid = 8;
constexpr int step_narrow = 4;

// --- Stores --------------------------------------------------------------------------------

// 16 results in two registers of 8 32-bit values: clamp to [0, max] and store 16 samples.
void store_clip_16(Sample* dst, __m256i lo, __m256i hi, __m256i max_value) {
    // The pack works per 128-bit lane, [lo0..3 hi0..3 | lo4..7 hi4..7]; 0xD8 restores the order.
    __m256i const packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
    yy_storeu_256(dst, _mm256_min_epu16(packed, max_value));
}

void store_clip_8(Sample* dst, __m256i v, __m128i max_value) {
    __m128i const packed =
        _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    xx_storeu_128(dst, _mm_min_epu16(packed, max_value));
}

void store_clip_4(Sample* dst, __m128i v, __m128i max_value) {
    xx_storel_64(dst, _mm_min_epu16(_mm_packus_epi32(v, v), max_value));
}

// --- Weighted sums -------------------------------------------------------------------------

// Round2(weight * p0 + (total - weight) * p1, shift) with `total` 1 << `total_bits`, on
// 8 values of 32 bits. `weight` is the register of the weights, `round` 1 << (shift - 1).
[[nodiscard]] __m256i weighted_8(
    __m256i p0,
    __m256i p1,
    __m256i weight,
    int total_bits,
    __m256i round,
    int shift
) {
    __m256i const delta = _mm256_mullo_epi32(_mm256_sub_epi32(p0, p1), weight);
    __m256i const sum =
        _mm256_add_epi32(_mm256_add_epi32(delta, _mm256_slli_epi32(p1, total_bits)), round);
    return _mm256_srai_epi32(sum, shift);
}

[[nodiscard]] __m128i weighted_4(
    __m128i p0,
    __m128i p1,
    __m128i weight,
    int total_bits,
    __m128i round,
    int shift
) {
    __m128i const delta = _mm_mullo_epi32(_mm_sub_epi32(p0, p1), weight);
    __m128i const sum = _mm_add_epi32(_mm_add_epi32(delta, _mm_slli_epi32(p1, total_bits)), round);
    return _mm_srai_epi32(sum, shift);
}

[[nodiscard]] __m256i load_pred_8(InterPred const* p) {
    return yy_loadu_256(p);
}

[[nodiscard]] __m128i load_pred_4(InterPred const* p) {
    return xx_loadu_128(p);
}

} // namespace

// --- compound_average ----------------------------------------------------------------------

void compound_average(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) {
    int const shift = cwp_weight_bits + inter_rounding(depth, true).post_round;
    int const other = (1 << cwp_weight_bits) - weight;
    int const max_value = max_sample(depth);
    __m256i const weight_8 = _mm256_set1_epi32(weight);
    __m256i const round_8 = _mm256_set1_epi32(1 << (shift - 1));
    __m256i const max_16 = _mm256_set1_epi16(static_cast<int16_t>(max_value));
    __m128i const weight_4 = _mm256_castsi256_si128(weight_8);
    __m128i const round_4 = _mm256_castsi256_si128(round_8);
    __m128i const max_4 = _mm256_castsi256_si128(max_16);

    for (int r = 0; r < dst.height; ++r) {
        InterPred const* const p0 = pred0.data + (r * pred0.stride);
        InterPred const* const p1 = pred1.data + (r * pred1.stride);
        Sample* const out = dst.data + (r * dst.stride);
        int c = 0;
        for (; c + step_wide <= dst.width; c += step_wide) {
            __m256i const lo = weighted_8(
                load_pred_8(p0 + c),
                load_pred_8(p1 + c),
                weight_8,
                cwp_weight_bits,
                round_8,
                shift
            );
            __m256i const hi = weighted_8(
                load_pred_8(p0 + c + step_mid),
                load_pred_8(p1 + c + step_mid),
                weight_8,
                cwp_weight_bits,
                round_8,
                shift
            );
            store_clip_16(out + c, lo, hi, max_16);
        }
        if (c + step_mid <= dst.width) {
            __m256i const v = weighted_8(
                load_pred_8(p0 + c),
                load_pred_8(p1 + c),
                weight_8,
                cwp_weight_bits,
                round_8,
                shift
            );
            store_clip_8(out + c, v, max_4);
            c += step_mid;
        }
        if (c + step_narrow <= dst.width) {
            __m128i const v = weighted_4(
                load_pred_4(p0 + c),
                load_pred_4(p1 + c),
                weight_4,
                cwp_weight_bits,
                round_4,
                shift
            );
            store_clip_4(out + c, v, max_4);
            c += step_narrow;
        }
        for (; c < dst.width; ++c) {
            int32_t const sum = (weight * p0[c]) + (other * p1[c]);
            out[c] = static_cast<Sample>(std::clamp<int64_t>(round2(sum, shift), 0, max_value));
        }
    }
}

namespace {

// --- Mask weights --------------------------------------------------------------------------

// The weights of `N` consecutive columns of a plane row, as 16-bit values (N is 16, 8 or 4;
// a register of 16 lanes for 16, the low lanes of one of 8 otherwise). The mask row `m` is the
// first of the rows that cover the plane row, and reads exactly the N << Sx bytes the columns
// cover in each of its Sy + 1 rows. A sample takes the rounded mean of the weights it covers.
template<int N, int Sx, int Sy>
[[nodiscard]] auto mask_weights(MaskWeight const* m, ptrdiff_t stride) {
    constexpr int bytes = N << Sx;
    auto const load = [](MaskWeight const* p) {
        if constexpr (bytes == 32) {
            return yy_loadu_256(p);
        } else if constexpr (bytes == 16) {
            return xx_loadu_128(p);
        } else if constexpr (bytes == 8) {
            return xx_loadl_64(p);
        } else {
            return xx_loadl_32(p);
        }
    };
    if constexpr (Sx == 0) {
        static_assert(Sy == 0, "a mask halved vertically only does not occur");
        if constexpr (N == 16) {
            return _mm256_cvtepu8_epi16(load(m));
        } else {
            return _mm_cvtepu8_epi16(load(m));
        }
    } else if constexpr (Sy == 0) {
        // Pairs of weights add up, then halve with rounding: (a + b + 1) >> 1.
        if constexpr (N == 16) {
            return _mm256_avg_epu16(
                _mm256_maddubs_epi16(load(m), _mm256_set1_epi8(1)),
                _mm256_setzero_si256()
            );
        } else {
            return _mm_avg_epu16(_mm_maddubs_epi16(load(m), _mm_set1_epi8(1)), _mm_setzero_si128());
        }
    } else {
        // Two rows add up (saturating: 2 * 64 fits a byte), then pairs of columns, then
        // (sum + 2) >> 2.
        if constexpr (N == 16) {
            __m256i const rows = _mm256_adds_epu8(load(m), load(m + stride));
            __m256i const pairs = _mm256_maddubs_epi16(rows, _mm256_set1_epi8(1));
            return _mm256_srli_epi16(_mm256_add_epi16(pairs, _mm256_set1_epi16(2)), 2);
        } else {
            __m128i const rows = _mm_adds_epu8(load(m), load(m + stride));
            __m128i const pairs = _mm_maddubs_epi16(rows, _mm_set1_epi8(1));
            return _mm_srli_epi16(_mm_add_epi16(pairs, _mm_set1_epi16(2)), 2);
        }
    }
}

// --- blend_compound ------------------------------------------------------------------------

struct CompoundBlend {
    int shift = 0;
    int max_value = 0;
};

template<int Sx, int Sy>
void blend_compound_rows(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    CompoundBlend params
) {
    int const shift = params.shift;
    __m256i const round_8 = _mm256_set1_epi32(1 << (shift - 1));
    __m256i const max_16 = _mm256_set1_epi16(static_cast<int16_t>(params.max_value));
    __m128i const round_4 = _mm256_castsi256_si128(round_8);
    __m128i const max_4 = _mm256_castsi256_si128(max_16);
    for (int r = 0; r < dst.height; ++r) {
        InterPred const* const p0 = pred0.data + (r * pred0.stride);
        InterPred const* const p1 = pred1.data + (r * pred1.stride);
        Sample* const out = dst.data + (r * dst.stride);
        MaskWeight const* const m = mask.data + ((r << Sy) * mask.stride);
        int c = 0;
        for (; c + step_wide <= dst.width; c += step_wide) {
            __m256i const w = mask_weights<16, Sx, Sy>(m + (c << Sx), mask.stride);
            __m256i const lo = weighted_8(
                load_pred_8(p0 + c),
                load_pred_8(p1 + c),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(w)),
                mask_weight_bits,
                round_8,
                shift
            );
            __m256i const hi = weighted_8(
                load_pred_8(p0 + c + step_mid),
                load_pred_8(p1 + c + step_mid),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(w, 1)),
                mask_weight_bits,
                round_8,
                shift
            );
            store_clip_16(out + c, lo, hi, max_16);
        }
        if (c + step_mid <= dst.width) {
            __m128i const w = mask_weights<8, Sx, Sy>(m + (c << Sx), mask.stride);
            __m256i const v = weighted_8(
                load_pred_8(p0 + c),
                load_pred_8(p1 + c),
                _mm256_cvtepu16_epi32(w),
                mask_weight_bits,
                round_8,
                shift
            );
            store_clip_8(out + c, v, max_4);
            c += step_mid;
        }
        if (c + step_narrow <= dst.width) {
            __m128i const w = mask_weights<4, Sx, Sy>(m + (c << Sx), mask.stride);
            __m128i const v = weighted_4(
                load_pred_4(p0 + c),
                load_pred_4(p1 + c),
                _mm_cvtepu16_epi32(w),
                mask_weight_bits,
                round_4,
                shift
            );
            store_clip_4(out + c, v, max_4);
            c += step_narrow;
        }
        for (; c < dst.width; ++c) {
            int m_sum = m[c << Sx];
            if constexpr (Sx == 1) {
                m_sum += m[(c << Sx) + 1];
            }
            if constexpr (Sy == 1) {
                m_sum += m[(c << Sx) + mask.stride];
                m_sum += m[(c << Sx) + 1 + mask.stride];
            }
            int const weight = static_cast<int>(round2(m_sum, Sx + Sy));
            int64_t const blended = round2(
                (weight * p0[c]) + ((mask_weight_max - weight) * p1[c]),
                shift
            );
            out[c] = static_cast<Sample>(std::clamp<int64_t>(blended, 0, params.max_value));
        }
    }
}

// --- blend_inter_intra ---------------------------------------------------------------------

// 16-bit samples in [0, 4095] and weights in [0, 64] let a `madd` form m * intra + (64 - m) *
// inter on pairs of samples, as the high bit depth mask blend of AVM's SSE4.1 file does.
[[nodiscard]] __m256i blend_intra_16(__m256i inter, __m256i intra, __m256i weight) {
    __m256i const rest = _mm256_sub_epi16(_mm256_set1_epi16(mask_weight_max), weight);
    // The unpacks and the pack work per 128-bit lane and cancel each other out.
    __m256i const lo = _mm256_madd_epi16(
        _mm256_unpacklo_epi16(intra, inter),
        _mm256_unpacklo_epi16(weight, rest)
    );
    __m256i const hi = _mm256_madd_epi16(
        _mm256_unpackhi_epi16(intra, inter),
        _mm256_unpackhi_epi16(weight, rest)
    );
    __m256i const round = _mm256_set1_epi32(1 << (mask_weight_bits - 1));
    return _mm256_packus_epi32(
        _mm256_srai_epi32(_mm256_add_epi32(lo, round), mask_weight_bits),
        _mm256_srai_epi32(_mm256_add_epi32(hi, round), mask_weight_bits)
    );
}

[[nodiscard]] __m128i blend_intra_8(__m128i inter, __m128i intra, __m128i weight) {
    __m128i const rest = _mm_sub_epi16(_mm_set1_epi16(mask_weight_max), weight);
    __m128i const lo =
        _mm_madd_epi16(_mm_unpacklo_epi16(intra, inter), _mm_unpacklo_epi16(weight, rest));
    __m128i const hi =
        _mm_madd_epi16(_mm_unpackhi_epi16(intra, inter), _mm_unpackhi_epi16(weight, rest));
    __m128i const round = _mm_set1_epi32(1 << (mask_weight_bits - 1));
    return _mm_packus_epi32(
        _mm_srai_epi32(_mm_add_epi32(lo, round), mask_weight_bits),
        _mm_srai_epi32(_mm_add_epi32(hi, round), mask_weight_bits)
    );
}

template<int Sx, int Sy>
void blend_inter_intra_rows(PlaneView dst, ConstPlaneView intra, ConstMaskView mask) {
    for (int r = 0; r < dst.height; ++r) {
        Sample* const inter = dst.data + (r * dst.stride);
        Sample const* const in = intra.data + (r * intra.stride);
        MaskWeight const* const m = mask.data + ((r << Sy) * mask.stride);
        int c = 0;
        for (; c + step_wide <= dst.width; c += step_wide) {
            yy_storeu_256(
                inter + c,
                blend_intra_16(
                    yy_loadu_256(inter + c),
                    yy_loadu_256(in + c),
                    mask_weights<16, Sx, Sy>(m + (c << Sx), mask.stride)
                )
            );
        }
        if (c + step_mid <= dst.width) {
            xx_storeu_128(
                inter + c,
                blend_intra_8(
                    xx_loadu_128(inter + c),
                    xx_loadu_128(in + c),
                    mask_weights<8, Sx, Sy>(m + (c << Sx), mask.stride)
                )
            );
            c += step_mid;
        }
        if (c + step_narrow <= dst.width) {
            // The upper four lanes compute on zeros and are not stored.
            xx_storel_64(
                inter + c,
                blend_intra_8(
                    xx_loadl_64(inter + c),
                    xx_loadl_64(in + c),
                    mask_weights<4, Sx, Sy>(m + (c << Sx), mask.stride)
                )
            );
            c += step_narrow;
        }
        for (; c < dst.width; ++c) {
            int m_sum = m[c << Sx];
            if constexpr (Sx == 1) {
                m_sum += m[(c << Sx) + 1];
            }
            if constexpr (Sy == 1) {
                m_sum += m[(c << Sx) + mask.stride];
                m_sum += m[(c << Sx) + 1 + mask.stride];
            }
            int const weight = static_cast<int>(round2(m_sum, Sx + Sy));
            inter[c] = static_cast<Sample>(round2(
                (weight * in[c]) + ((mask_weight_max - weight) * inter[c]),
                mask_weight_bits
            ));
        }
    }
}

} // namespace

void blend_compound(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) {
    CompoundBlend const params{
        .shift = mask_weight_bits + inter_rounding(depth, true).post_round,
        .max_value = max_sample(depth),
    };
    if (mask_subsampling.x == 0) {
        blend_compound_rows<0, 0>(dst, pred0, pred1, mask, params);
    } else if (mask_subsampling.y == 0) {
        blend_compound_rows<1, 0>(dst, pred0, pred1, mask, params);
    } else {
        blend_compound_rows<1, 1>(dst, pred0, pred1, mask, params);
    }
}

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) {
    if (subsampling.x == 0) {
        blend_inter_intra_rows<0, 0>(dst, intra, mask);
    } else if (subsampling.y == 0) {
        blend_inter_intra_rows<1, 0>(dst, intra, mask);
    } else {
        blend_inter_intra_rows<1, 1>(dst, intra, mask);
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, portability-simd-intrinsics)
