// Copyright (c) 2023, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// clang-format off
// Derived from avm: av2/common/x86/affine_optflow_refine_avx2.c (av2_copy_pred_array_highbd_avx2, compute_pred_using_interp_grad_highbd_bw8_avx2, compute_pred_using_interp_grad_highbd_bwlt8_avx2, round_power_of_two_signed_epi16)
// Derived from avm: av2/common/x86/bawp_avx2.c (av2_make_bawp_block_avx2)
// clang-format on
//
// AVX2 variants of `opfl_difference`, `opfl_gradients`, `refinemv_sad` and `apply_bawp`
// (refinement.cpp is their specification).
//
// - `opfl_difference` is AVM's `av2_copy_pred_array_highbd_avx2`: the pair of predictions is
//   interleaved, `madd` against (d0, -d1) gives d0 * p0 - d1 * p1, and the sign-magnitude
//   rounding of 16-bit lanes brings both outputs down by the bit depth. Changes: the two
//   outputs are views with their own strides (AVM's are packed arrays), AVM's clamp to
//   +-OPFL_PRED_MAX is left out (the spec has none, and the values lie inside it), and a row
//   takes 16, 8 and 4 samples a step in place of AVM's width 8 path and 16-sample tiles, so
//   every width that is a multiple of 4 has the one path.
// - `apply_bawp` is AVM's `av2_make_bawp_block_avx2`: a 32-bit multiply-add, an arithmetic
//   shift, and an unsigned saturating pack. Changes: the clamp to the sample range is the
//   saturating pack followed by `min_epu16` with the depth's largest sample, as AVM's,
//   written for every depth, and rows take 16, 8 and 4 samples a step (AVM has a 4-wide path
//   on four rows and an 8-wide one on two).
// - `opfl_gradients` and `refinemv_sad` have no AVX2 routine in AVM or SVT-AV1 (AVM's
//   `av2_bicubic_grad_interpolation_highbd_avx2` computes the gradients of the bicubic
//   interpolation, a different stencil, and the refine-MV search's `get_refinemv_sad` is
//   scalar), so both are from scratch. `refinemv_sad` is a row of 16-bit `abs` and `madd`
//   against ones on every second row. `opfl_gradients` takes the five-tap stencil of the
//   spec as `madd` against (42, -5) over the differences of the taps (so 16 bits hold the
//   inputs, which are the |tmp| <= 768 values `opfl_difference` makes); along a column the
//   taps are four rows, along a row they are shifted loads of the 16-sample unit with its
//   first and last samples repeated twice on each side, which is what the spec's clamp to
//   the unit does; the unit's end samples double (`madd` against twice the taps).
//
// A block whose width is not a multiple of 4 runs the scalar kernel (AV2 has none).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Inter/refinement.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(bugprone-signed-bitwise, portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// ---- opfl_difference ----

// round2_signed of 16-bit lanes by `bits` (AVM's `round_power_of_two_signed_epi16`).
[[nodiscard]] __m256i refine_round_signed_16(__m256i const v, int const bits) {
    __m256i const bias = _mm256_set1_epi16(static_cast<int16_t>((1 << bits) >> 1));
    __m256i const magnitude = _mm256_abs_epi16(v);
    __m256i const shifted =
        _mm256_srl_epi16(_mm256_add_epi16(magnitude, bias), _mm_cvtsi32_si128(bits));
    return _mm256_sign_epi16(shifted, v);
}

[[nodiscard]] __m128i refine_round_signed_16(__m128i const v, int const bits) {
    __m128i const bias = _mm_set1_epi16(static_cast<int16_t>((1 << bits) >> 1));
    __m128i const magnitude = _mm_abs_epi16(v);
    __m128i const shifted = _mm_srl_epi16(_mm_add_epi16(magnitude, bias), _mm_cvtsi32_si128(bits));
    return _mm_sign_epi16(shifted, v);
}

// d0 * p0 - d1 * p1 of 16 samples, as 16-bit lanes (|d0| + |d1| <= 3 and 12-bit samples
// keep it below 2^15).
[[nodiscard]] __m256i refine_weighted_16(__m256i const p0, __m256i const p1, __m256i const pair) {
    __m256i const lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(p0, p1), pair);
    __m256i const hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(p0, p1), pair);
    return _mm256_packs_epi32(lo, hi);
}

[[nodiscard]] __m128i refine_weighted_16(__m128i const p0, __m128i const p1, __m128i const pair) {
    __m128i const lo = _mm_madd_epi16(_mm_unpacklo_epi16(p0, p1), pair);
    __m128i const hi = _mm_madd_epi16(_mm_unpackhi_epi16(p0, p1), pair);
    return _mm_packs_epi32(lo, hi);
}

// ---- opfl_gradients ----

constexpr int refine_unit = opfl_grad_unit;

// The taps of the stencil for the elements of a unit of `length`, as the two 16-bit lanes
// of each element: 42 and -5, both doubled at the unit's first and last element.
struct RefineTaps {
    std::array<int16_t, refine_unit> first{};
    std::array<int16_t, refine_unit> second{};
};

[[nodiscard]] constexpr RefineTaps refine_taps_of(int const length) {
    RefineTaps taps;
    for (int k = 0; k < refine_unit; ++k) {
        int const scale = (k == 0 || k == length - 1) ? 2 : 1;
        taps.first[static_cast<size_t>(k)] = static_cast<int16_t>(42 * scale);
        taps.second[static_cast<size_t>(k)] = static_cast<int16_t>(-5 * scale);
    }
    return taps;
}

// For the unit lengths 4, 8, 12 and 16 (index length / 4 - 1).
constexpr std::array<RefineTaps, 4> refine_unit_taps{
    refine_taps_of(4),
    refine_taps_of(8),
    refine_taps_of(12),
    refine_taps_of(16),
};

// round2_signed(x, 7) of 32-bit lanes.
[[nodiscard]] __m256i refine_round7_signed_32(__m256i const x) {
    __m256i const magnitude = _mm256_abs_epi32(x);
    __m256i const shifted =
        _mm256_srli_epi32(_mm256_add_epi32(magnitude, _mm256_set1_epi32(64)), 7);
    return _mm256_sign_epi32(shifted, x);
}

[[nodiscard]] __m128i refine_round7_signed_32(__m128i const x) {
    __m128i const magnitude = _mm_abs_epi32(x);
    __m128i const shifted = _mm_srli_epi32(_mm_add_epi32(magnitude, _mm_set1_epi32(64)), 7);
    return _mm_sign_epi32(shifted, x);
}

// The gradient of 16 elements from the differences `a` (next - prev) and `b` (next2 - prev2)
// of their taps, with the taps `first` and `second` of each element: 16-bit lanes.
[[nodiscard]] __m256i refine_gradient_16(
    __m256i const a,
    __m256i const b,
    __m256i const first,
    __m256i const second
) {
    __m256i const lo =
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(first, second));
    __m256i const hi =
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(first, second));
    return _mm256_packs_epi32(refine_round7_signed_32(lo), refine_round7_signed_32(hi));
}

[[nodiscard]] __m128i refine_gradient_16(
    __m128i const a,
    __m128i const b,
    __m128i const first,
    __m128i const second
) {
    __m128i const lo = _mm_madd_epi16(_mm_unpacklo_epi16(a, b), _mm_unpacklo_epi16(first, second));
    __m128i const hi = _mm_madd_epi16(_mm_unpackhi_epi16(a, b), _mm_unpackhi_epi16(first, second));
    return _mm_packs_epi32(refine_round7_signed_32(lo), refine_round7_signed_32(hi));
}

// The gradient along the columns of row `i`: the stencil's rows are clamped to the row's unit
// of `opfl_grad_unit` rows.
void refine_gradient_column(ConstOpflView const tmp, OpflView const y_grad, int const i) {
    int const start = (i >> 4) << 4;
    int const end = std::min(start + refine_unit, tmp.height) - 1;
    OpflValue const* const prev = tmp.data + (std::max(i - 1, start) * tmp.stride);
    OpflValue const* const prev2 = tmp.data + (std::max(i - 2, start) * tmp.stride);
    OpflValue const* const next = tmp.data + (std::min(i + 1, end) * tmp.stride);
    OpflValue const* const next2 = tmp.data + (std::min(i + 2, end) * tmp.stride);
    int const scale = (i + 1 > end || i - 1 < start) ? 2 : 1;
    OpflValue* const out = y_grad.data + (i * y_grad.stride);
    __m256i const first = _mm256_set1_epi16(static_cast<int16_t>(42 * scale));
    __m256i const second = _mm256_set1_epi16(static_cast<int16_t>(-5 * scale));
    int x = 0;
    for (; x + 16 <= tmp.width; x += 16) {
        __m256i const a = _mm256_sub_epi16(yy_loadu_256(next + x), yy_loadu_256(prev + x));
        __m256i const b = _mm256_sub_epi16(yy_loadu_256(next2 + x), yy_loadu_256(prev2 + x));
        yy_storeu_256(out + x, refine_gradient_16(a, b, first, second));
    }
    __m128i const first_128 = _mm256_castsi256_si128(first);
    __m128i const second_128 = _mm256_castsi256_si128(second);
    if (x + 8 <= tmp.width) {
        __m128i const a = _mm_sub_epi16(xx_loadu_128(next + x), xx_loadu_128(prev + x));
        __m128i const b = _mm_sub_epi16(xx_loadu_128(next2 + x), xx_loadu_128(prev2 + x));
        xx_storeu_128(out + x, refine_gradient_16(a, b, first_128, second_128));
        x += 8;
    }
    if (x < tmp.width) {
        __m128i const a = _mm_sub_epi16(xx_loadl_64(next + x), xx_loadl_64(prev + x));
        __m128i const b = _mm_sub_epi16(xx_loadl_64(next2 + x), xx_loadl_64(prev2 + x));
        xx_storel_64(out + x, refine_gradient_16(a, b, first_128, second_128));
    }
}

// The gradient along row `i` of the unit of `length` samples at column `start`. `padded`
// holds the unit with two copies of its first sample before it and of its last after it,
// which is the clamp of the spec's stencil; the unit's end samples double.
void refine_gradient_row(OpflValue const* const unit, OpflValue* const out, int const length) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<OpflValue, refine_unit + 4> padded;
    int copied = 0;
    if (length == 16) {
        yy_storeu_256(padded.data() + 2, yy_loadu_256(unit));
    } else {
        for (; copied + 8 <= length; copied += 8) {
            xx_storeu_128(padded.data() + 2 + copied, xx_loadu_128(unit + copied));
        }
        if (copied < length) {
            xx_storel_64(padded.data() + 2 + copied, xx_loadl_64(unit + copied));
        }
    }
    padded[0] = unit[0];
    padded[1] = unit[0];
    padded[static_cast<size_t>(length) + 2] = unit[length - 1];
    padded[static_cast<size_t>(length) + 3] = unit[length - 1];

    RefineTaps const& taps = refine_unit_taps[static_cast<size_t>((length / 4) - 1)];
    OpflValue const* const centre = padded.data() + 2;
    int x = 0;
    if (length == 16) {
        __m256i const a = _mm256_sub_epi16(yy_loadu_256(centre + 1), yy_loadu_256(centre - 1));
        __m256i const b = _mm256_sub_epi16(yy_loadu_256(centre + 2), yy_loadu_256(centre - 2));
        yy_storeu_256(
            out,
            refine_gradient_16(
                a,
                b,
                yy_loadu_256(taps.first.data()),
                yy_loadu_256(taps.second.data())
            )
        );
        return;
    }
    if (x + 8 <= length) {
        __m128i const a = _mm_sub_epi16(xx_loadu_128(centre + 1), xx_loadu_128(centre - 1));
        __m128i const b = _mm_sub_epi16(xx_loadu_128(centre + 2), xx_loadu_128(centre - 2));
        __m128i const first = xx_loadu_128(taps.first.data());
        __m128i const second = xx_loadu_128(taps.second.data());
        if (length == 8) {
            xx_storeu_128(out, refine_gradient_16(a, b, first, second));
            return;
        }
        // Length 12: the taps double the unit's first element here, and its last below.
        xx_storeu_128(out, refine_gradient_16(a, b, first, second));
        x = 8;
    }
    __m128i const a = _mm_sub_epi16(xx_loadl_64(centre + x + 1), xx_loadl_64(centre + x - 1));
    __m128i const b = _mm_sub_epi16(xx_loadl_64(centre + x + 2), xx_loadl_64(centre + x - 2));
    xx_storel_64(
        out + x,
        refine_gradient_16(
            a,
            b,
            xx_loadl_64(taps.first.data() + x),
            xx_loadl_64(taps.second.data() + x)
        )
    );
}

} // namespace

void opfl_difference(
    ConstPlaneView const pred0,
    ConstPlaneView const pred1,
    OpflDistances const dist,
    OpflView const tmp,
    OpflView const pdiff,
    BitDepth const depth
) {
    if (tmp.width % 4 != 0) {
        nyav2::opfl_difference(pred0, pred1, dist, tmp, pdiff, depth);
        return;
    }
    int const shift = bit_count(depth) - 8;
    int const pair_bits = (static_cast<int>(static_cast<uint16_t>(dist.d0)))
                          | (static_cast<int>(static_cast<uint16_t>(-dist.d1)) << 16);
    __m256i const pair = _mm256_set1_epi32(pair_bits);
    __m128i const pair_128 = _mm256_castsi256_si128(pair);
    for (int r = 0; r < tmp.height; ++r) {
        Sample const* const p0 = pred0.data + (r * pred0.stride);
        Sample const* const p1 = pred1.data + (r * pred1.stride);
        OpflValue* const t = tmp.data + (r * tmp.stride);
        OpflValue* const d = pdiff.data + (r * pdiff.stride);
        int x = 0;
        for (; x + 16 <= tmp.width; x += 16) {
            __m256i const a = yy_loadu_256(p0 + x);
            __m256i const b = yy_loadu_256(p1 + x);
            yy_storeu_256(t + x, refine_round_signed_16(refine_weighted_16(a, b, pair), shift));
            yy_storeu_256(d + x, refine_round_signed_16(_mm256_sub_epi16(a, b), shift));
        }
        if (x + 8 <= tmp.width) {
            __m128i const a = xx_loadu_128(p0 + x);
            __m128i const b = xx_loadu_128(p1 + x);
            xx_storeu_128(t + x, refine_round_signed_16(refine_weighted_16(a, b, pair_128), shift));
            xx_storeu_128(d + x, refine_round_signed_16(_mm_sub_epi16(a, b), shift));
            x += 8;
        }
        if (x < tmp.width) {
            __m128i const a = xx_loadl_64(p0 + x);
            __m128i const b = xx_loadl_64(p1 + x);
            xx_storel_64(t + x, refine_round_signed_16(refine_weighted_16(a, b, pair_128), shift));
            xx_storel_64(d + x, refine_round_signed_16(_mm_sub_epi16(a, b), shift));
        }
    }
}

void opfl_gradients(ConstOpflView const tmp, OpflView const x_grad, OpflView const y_grad) {
    if (tmp.width % 4 != 0) {
        nyav2::opfl_gradients(tmp, x_grad, y_grad);
        return;
    }
    for (int i = 0; i < tmp.height; ++i) {
        for (int start = 0; start < tmp.width; start += refine_unit) {
            refine_gradient_row(
                tmp.data + (i * tmp.stride) + start,
                x_grad.data + (i * x_grad.stride) + start,
                std::min(refine_unit, tmp.width - start)
            );
        }
        refine_gradient_column(tmp, y_grad, i);
    }
}

int refinemv_sad(ConstPlaneView const pred0, ConstPlaneView const pred1, BitDepth const depth) {
    if (pred0.width % 4 != 0) {
        return nyav2::refinemv_sad(pred0, pred1, depth);
    }
    __m256i sum = _mm256_setzero_si256();
    __m256i const ones = _mm256_set1_epi16(1);
    for (int r = 0; r < pred0.height; r += 2) {
        Sample const* const p0 = pred0.data + (r * pred0.stride);
        Sample const* const p1 = pred1.data + (r * pred1.stride);
        int x = 0;
        for (; x + 16 <= pred0.width; x += 16) {
            __m256i const diff = _mm256_sub_epi16(yy_loadu_256(p0 + x), yy_loadu_256(p1 + x));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_abs_epi16(diff), ones));
        }
        if (x + 8 <= pred0.width) {
            __m128i const diff = _mm_sub_epi16(xx_loadu_128(p0 + x), xx_loadu_128(p1 + x));
            sum = _mm256_add_epi32(
                sum,
                _mm256_zextsi128_si256(
                    _mm_madd_epi16(_mm_abs_epi16(diff), _mm256_castsi256_si128(ones))
                )
            );
            x += 8;
        }
        if (x < pred0.width) {
            __m128i const diff = _mm_sub_epi16(xx_loadl_64(p0 + x), xx_loadl_64(p1 + x));
            sum = _mm256_add_epi32(
                sum,
                _mm256_zextsi128_si256(
                    _mm_madd_epi16(_mm_abs_epi16(diff), _mm256_castsi256_si128(ones))
                )
            );
        }
    }
    __m128i const sum4 =
        _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    __m128i const sum2 = _mm_add_epi32(sum4, _mm_srli_si128(sum4, 8));
    __m128i const sum1 = _mm_add_epi32(sum2, _mm_srli_si128(sum2, 4));
    return _mm_cvtsi128_si32(sum1) >> (bit_count(depth) - 8);
}

void apply_bawp(PlaneView const prediction, BawpParams const params, BitDepth const depth) {
    if (prediction.width % 4 != 0) {
        nyav2::apply_bawp(prediction, params, depth);
        return;
    }
    __m256i const alpha = _mm256_set1_epi32(params.alpha);
    __m256i const beta = _mm256_set1_epi32(params.beta);
    __m256i const clip = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    // (alpha * s + beta) >> bawp_shift of 8 samples held as 32-bit lanes.
    auto const model = [&](__m256i const s) {
        return _mm256_srai_epi32(_mm256_add_epi32(beta, _mm256_mullo_epi32(s, alpha)), bawp_shift);
    };
    for (int r = 0; r < prediction.height; ++r) {
        Sample* const row = prediction.data + (r * prediction.stride);
        int x = 0;
        for (; x + 16 <= prediction.width; x += 16) {
            __m256i const s = yy_loadu_256(row + x);
            __m256i const lo = model(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(s)));
            __m256i const hi = model(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(s, 1)));
            __m256i const packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
            yy_storeu_256(row + x, _mm256_min_epu16(packed, clip));
        }
        if (x + 8 <= prediction.width) {
            __m256i const v = model(_mm256_cvtepu16_epi32(xx_loadu_128(row + x)));
            __m256i const packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v, v), 0xD8);
            xx_storeu_128(row + x, _mm256_castsi256_si128(_mm256_min_epu16(packed, clip)));
            x += 8;
        }
        if (x < prediction.width) {
            __m256i const v = model(_mm256_cvtepu16_epi32(xx_loadl_64(row + x)));
            __m256i const packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(v, v), 0xD8);
            xx_storel_64(row + x, _mm256_castsi256_si128(_mm256_min_epu16(packed, clip)));
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, portability-simd-intrinsics)
