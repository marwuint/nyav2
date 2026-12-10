// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2017, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from avm: avm_dsp/x86/blend_a64_mask_avx2.c
// Derived from avm: avm_dsp/x86/blend_a64_mask_avx2.c
// (highbd_blend_a64_d16_mask_w16_avx2, highbd_blend_a64_d16_mask_subw0_subh0_w16_avx2,
// highbd_blend_a64_d16_mask_subw1_subh1_w16_avx2), avm_dsp/x86/blend_mask_sse4.h and
// avm_dsp/x86/blend_a64_mask_sse4.c (the mask halving of one subsampled axis)
// Derived from avm: avm_dsp/x86/convolve_avx2.h (highbd_comp_avg, highbd_convolve_rounding)
// Derived from svt-av1: Source/Lib/ASM_AVX2/blend_a64_mask_avx2.c
//
// AVX-512 variants of the compound average, the compound mask blend and the inter-intra blend,
// widening blend_avx2.cpp (the changes from AVM and SVT-AV1 are listed there); the scalar
// kernels in convolve.cpp and blend.cpp are their specification. SVT-AV1's AVX-512 blends take
// 8-bit samples. What the widening changes:
// - A step is 32 samples: the compound predictions are two registers of 16 32-bit values, the
//   result is clipped and packed to 16 bits with the lane order restored by one quadword
//   permute. A row's last, partial step (and a block of 16 to 31 samples) is the same code
//   under masks, kept out of the loop of full steps: masked loads of the 32-bit predictions
//   and the mask bytes, and a masked store, replace the AVX2 steps of 8 and 4 samples and its
//   scalar tail, so no width has a path of its own.
// - The mask's weights of 32 columns are widened from bytes (`cvtepu8`), or averaged from two
//   columns (and two rows) with `maddubs` as in AVX2.
// - A block narrower than 16 samples runs the AVX2 variants.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/masks.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

// Samples a step, and the 32-bit values of a register.
constexpr int blend512_step = 32;
constexpr int blend512_half = 16;

// The narrowest block of these variants.
constexpr int blend512_min_width = 32;

// The first `count` (0 to 32) 32-bit predictions at `p` in the two registers of a step, 16
// values each, the others zero and not read.
struct Blend512Pair {
    __m512i lo;
    __m512i hi;
};

[[nodiscard]] Blend512Pair blend512_load_pred(InterPred const* p, int count) {
    if (count >= blend512_step) {
        return {.lo = zz_loadu_512(p), .hi = zz_loadu_512(p + blend512_half)};
    }
    return {
        .lo = _mm512_maskz_loadu_epi32(
            lanes_mask_32(static_cast<size_t>(std::min(count, blend512_half))),
            p
        ),
        .hi = _mm512_maskz_loadu_epi32(
            lanes_mask_32(static_cast<size_t>(std::max(count - blend512_half, 0))),
            p + blend512_half
        ),
    };
}

// 32 results in two registers of 16 32-bit values: clamp to [0, max] and store `count` samples.
void blend512_store_clip(Sample* dst, Blend512Pair v, __m512i max_value, int count) {
    // The pack works per 128-bit lane, [lo0..3 hi0..3] in each; 0 2 4 6 1 3 5 7 restores the
    // order of the quadwords.
    __m512i const order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    __m512i const packed = _mm512_permutexvar_epi64(order, _mm512_packus_epi32(v.lo, v.hi));
    __m512i const clipped = _mm512_min_epu16(packed, max_value);
    if (count >= blend512_step) {
        zz_storeu_512(dst, clipped);
    } else {
        zz_storeu_mask_16(dst, clipped, static_cast<size_t>(count));
    }
}

// Round2(weight * p0 + (total - weight) * p1, shift) with `total` 1 << `total_bits`, on 16
// values of 32 bits: m * (p0 - p1) + (p1 << total_bits), as AVX2.
[[nodiscard]] __m512i blend512_weighted_16(
    __m512i p0,
    __m512i p1,
    __m512i weight,
    int total_bits,
    __m512i round,
    int shift
) {
    __m512i const delta = _mm512_mullo_epi32(_mm512_sub_epi32(p0, p1), weight);
    __m512i const sum = _mm512_add_epi32(
        _mm512_add_epi32(delta, _mm512_slli_epi32(p1, static_cast<unsigned>(total_bits))),
        round
    );
    return _mm512_srai_epi32(sum, static_cast<unsigned>(shift));
}

// The loop of every blend over the rows' steps: full steps, then the last partial one.
template<typename Step>
void blend512_for_each_step(int width, Step const& f) {
    int c = 0;
    for (; c + blend512_step <= width; c += blend512_step) {
        f(c, blend512_step);
    }
    if (c < width) {
        f(c, width - c);
    }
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
    if (dst.width < blend512_min_width) {
        avx2::compound_average(pred0, pred1, weight, dst, depth);
        return;
    }
    int const shift = cwp_weight_bits + inter_rounding(depth, true).post_round;
    __m512i const weight_16 = _mm512_set1_epi32(weight);
    __m512i const round_16 = _mm512_set1_epi32(1 << (shift - 1));
    __m512i const max_value = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    for (int r = 0; r < dst.height; ++r) {
        InterPred const* const p0 = pred0.data + (static_cast<ptrdiff_t>(r) * pred0.stride);
        InterPred const* const p1 = pred1.data + (static_cast<ptrdiff_t>(r) * pred1.stride);
        Sample* const out = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        blend512_for_each_step(dst.width, [&](int c, int count) {
            Blend512Pair const a = blend512_load_pred(p0 + c, count);
            Blend512Pair const b = blend512_load_pred(p1 + c, count);
            blend512_store_clip(
                out + c,
                {
                    .lo = blend512_weighted_16(
                        a.lo,
                        b.lo,
                        weight_16,
                        cwp_weight_bits,
                        round_16,
                        shift
                    ),
                    .hi = blend512_weighted_16(
                        a.hi,
                        b.hi,
                        weight_16,
                        cwp_weight_bits,
                        round_16,
                        shift
                    ),
                },
                max_value,
                count
            );
        });
    }
}

namespace {

// --- Mask weights --------------------------------------------------------------------------

// The weights of the first `count` (1 to 32) columns of a plane row as 16-bit values. The mask
// row `m` is the first of the rows that cover the plane row; the call reads exactly the
// `count << sub.x` bytes the columns cover in each of its sub.y + 1 rows. A sample takes the
// rounded mean of the weights it covers.
[[nodiscard]] __m512i blend512_mask_weights(
    MaskWeight const* m,
    ptrdiff_t stride,
    PlaneSubsampling sub,
    int count
) {
    auto const bytes = [&](MaskWeight const* p, int n) {
        return _mm512_maskz_loadu_epi8(n >= 64 ? ~__mmask64{0} : (__mmask64{1} << n) - 1, p);
    };
    if (sub.x == 0) {
        return _mm512_cvtepu8_epi16(_mm512_castsi512_si256(bytes(m, count)));
    }
    __m512i const ones = _mm512_set1_epi8(1);
    if (sub.y == 0) {
        // Pairs of weights add up, then halve with rounding: (a + b + 1) >> 1.
        return _mm512_avg_epu16(
            _mm512_maddubs_epi16(bytes(m, count << 1), ones),
            _mm512_setzero_si512()
        );
    }
    // Two rows add up (saturating: 2 * 64 fits a byte), then pairs of columns, then
    // (sum + 2) >> 2.
    __m512i const rows = _mm512_adds_epu8(bytes(m, count << 1), bytes(m + stride, count << 1));
    __m512i const pairs = _mm512_maddubs_epi16(rows, ones);
    return _mm512_srli_epi16(_mm512_add_epi16(pairs, _mm512_set1_epi16(2)), 2);
}

// --- blend_compound ------------------------------------------------------------------------

// The 32 16-bit weights of a step as two registers of 16 32-bit ones.
[[nodiscard]] Blend512Pair blend512_widen_weights(__m512i w) {
    return {
        .lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(w)),
        .hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(w, 1)),
    };
}

// The blend of a step's 32 predictions under 32 mask weights.
[[nodiscard]] Blend512Pair blend512_weighted_pair(
    Blend512Pair a,
    Blend512Pair b,
    Blend512Pair w,
    __m512i round_16,
    int shift
) {
    return {
        .lo = blend512_weighted_16(a.lo, b.lo, w.lo, mask_weight_bits, round_16, shift),
        .hi = blend512_weighted_16(a.hi, b.hi, w.hi, mask_weight_bits, round_16, shift),
    };
}

void blend512_blend_compound_rows(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling sub,
    BitDepth depth
) {
    int const shift = mask_weight_bits + inter_rounding(depth, true).post_round;
    __m512i const round_16 = _mm512_set1_epi32(1 << (shift - 1));
    __m512i const max_16 = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    for (int r = 0; r < dst.height; ++r) {
        InterPred const* const p0 = pred0.data + (static_cast<ptrdiff_t>(r) * pred0.stride);
        InterPred const* const p1 = pred1.data + (static_cast<ptrdiff_t>(r) * pred1.stride);
        Sample* const out = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        MaskWeight const* const m = mask.data + (static_cast<ptrdiff_t>(r << sub.y) * mask.stride);
        blend512_for_each_step(dst.width, [&](int c, int count) {
            __m512i const w = blend512_mask_weights(m + (c << sub.x), mask.stride, sub, count);
            Blend512Pair const a = blend512_load_pred(p0 + c, count);
            Blend512Pair const b = blend512_load_pred(p1 + c, count);
            blend512_store_clip(
                out + c,
                blend512_weighted_pair(a, b, blend512_widen_weights(w), round_16, shift),
                max_16,
                count
            );
        });
    }
}

// --- blend_inter_intra ---------------------------------------------------------------------

// 16-bit samples in [0, 4095] and weights in [0, 64] let a `madd` form m * intra + (64 - m) *
// inter on pairs of samples, as the high bit depth mask blend of AVM's SSE4.1 file does.
[[nodiscard]] __m512i blend512_blend_intra_32(__m512i inter, __m512i intra, __m512i weight) {
    __m512i const rest = _mm512_sub_epi16(_mm512_set1_epi16(mask_weight_max), weight);
    // The unpacks and the pack work per 128-bit lane and cancel each other out.
    __m512i const lo =
        _mm512_madd_epi16(_mm512_unpacklo_epi16(intra, inter), _mm512_unpacklo_epi16(weight, rest));
    __m512i const hi =
        _mm512_madd_epi16(_mm512_unpackhi_epi16(intra, inter), _mm512_unpackhi_epi16(weight, rest));
    __m512i const round = _mm512_set1_epi32(1 << (mask_weight_bits - 1));
    return _mm512_packus_epi32(
        _mm512_srai_epi32(_mm512_add_epi32(lo, round), mask_weight_bits),
        _mm512_srai_epi32(_mm512_add_epi32(hi, round), mask_weight_bits)
    );
}

void blend512_blend_inter_intra_rows(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling sub
) {
    for (int r = 0; r < dst.height; ++r) {
        Sample* const inter = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        Sample const* const in = intra.data + (static_cast<ptrdiff_t>(r) * intra.stride);
        MaskWeight const* const m = mask.data + (static_cast<ptrdiff_t>(r << sub.y) * mask.stride);
        blend512_for_each_step(dst.width, [&](int c, int count) {
            __m512i const blended = blend512_blend_intra_32(
                zz_loadu_mask_16(inter + c, static_cast<size_t>(count)),
                zz_loadu_mask_16(in + c, static_cast<size_t>(count)),
                blend512_mask_weights(m + (c << sub.x), mask.stride, sub, count)
            );
            zz_storeu_mask_16(inter + c, blended, static_cast<size_t>(count));
        });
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
    if (dst.width < blend512_min_width) {
        avx2::blend_compound(dst, pred0, pred1, mask, mask_subsampling, depth);
        return;
    }
    blend512_blend_compound_rows(dst, pred0, pred1, mask, mask_subsampling, depth);
}

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) {
    if (dst.width < blend512_min_width) {
        avx2::blend_inter_intra(dst, intra, mask, subsampling);
        return;
    }
    blend512_blend_inter_intra_rows(dst, intra, mask, subsampling);
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, portability-simd-intrinsics)
