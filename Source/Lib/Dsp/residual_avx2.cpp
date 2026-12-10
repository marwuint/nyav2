// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX2/pic_operators_intrin_avx2.c (svt_residual_kernel16bit_avx2)
// Derived from svt-av1: Source/Lib/ASM_AVX2/sse_avx2.c (highbd_sse_w16_avx2, highbd_sse_w8x2_avx2, residual_summary_32_avx2, residual_summary_4x64_avx2)
// clang-format on
//
// AVX2 variants of `compute_residual`, `compute_residual_sse` and `residual_abs_sum`
// (residual.cpp is their specification).
//
// `svt_residual_kernel16bit_avx2` subtracts two 16-bit blocks into an int16 residual, with a
// case per width (4, 8, 16, 32, 64) and the SSE2 routine for every other width. The SSE of the
// residual has no SVT-AV1 routine (its encoder takes the distortion from `svt_aom_highbd_sse`
// of the two blocks, a separate pass); it is `highbd_sse_w16_avx2`'s `madd` of the difference
// with itself, taken on the difference the subtraction has in a register.
//
// What the port changes from the upstream routines:
// - Types: `Sample const*` and `ptrdiff_t` strides, `int` sizes and `static_cast`s.
// - One routine for the three kernels, a template on whether the SSE is wanted, and a step per
//   run of samples in a row: 16 (a `ymm`), then 8 (an `xmm`), then 4 (64 bits) for the widths
//   that are no multiple of 16, where upstream's `default` is the SSE2 routine and has no
//   other widths. Widths 4 and 8 take two rows a step, as upstream does for the widths below
//   64; the widths below 32 differ from upstream in taking an odd last row.
// - A block whose width is not a multiple of 4 runs the scalar kernel: AV2 has no such block.
// - The SSE folds its 32-bit lanes into 64-bit ones every `max(1, 128 / steps per row)` rows:
//   a lane holds 128 sums of two squares of a 12-bit difference (128 * 2 * 4095^2 < 2^32).
// - `residual_abs_sum` is from scratch: |x| of an int16 widened by an unpack against zero
//   (so that -32768 counts as 32768), added in 32-bit lanes (at most 65536 * 32768 < 2^32).

#include "Common/sample.hpp"
#include "Dsp/residual.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// The 32-bit lanes of `sum32` (sums of at most 2^31) added into the 64-bit lanes of `sum`.
void residual_summary_32_avx2(__m256i const sum32, __m256i* sum) {
    __m256i const sum0_4x64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(sum32));
    __m256i const sum1_4x64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(sum32, 1));
    *sum = _mm256_add_epi64(*sum, _mm256_add_epi64(sum0_4x64, sum1_4x64));
}

int64_t residual_summary_4x64_avx2(__m256i const sum_4x64) {
    __m128i const sum_2x64 =
        _mm_add_epi64(_mm256_castsi256_si128(sum_4x64), _mm256_extracti128_si256(sum_4x64, 1));
    __m128i const sum_1x64 = _mm_add_epi64(sum_2x64, _mm_srli_si128(sum_2x64, 8));
    return _mm_cvtsi128_si64(sum_1x64);
}

// The squares of `d`, two a lane, added to `sum32` (nothing when the SSE is not wanted).
template<bool kSse>
void residual_add_squares(__m256i* sum32, __m256i const d) {
    if constexpr (kSse) {
        *sum32 = _mm256_add_epi32(*sum32, _mm256_madd_epi16(d, d));
    }
}

// One row of `width` samples, a multiple of 4: 16 samples a step, then 8, then 4.
template<bool kSse>
void residual_row(
    Sample const* src,
    Sample const* pred,
    Residual* residual,
    int const width,
    __m256i* sum32
) {
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m256i const d = _mm256_sub_epi16(yy_loadu_256(src + x), yy_loadu_256(pred + x));
        yy_storeu_256(residual + x, d);
        residual_add_squares<kSse>(sum32, d);
    }
    if (x + 8 <= width) {
        __m128i const d = _mm_sub_epi16(xx_loadu_128(src + x), xx_loadu_128(pred + x));
        xx_storeu_128(residual + x, d);
        residual_add_squares<kSse>(sum32, _mm256_zextsi128_si256(d));
        x += 8;
    }
    if (x < width) {
        __m128i const d = _mm_sub_epi16(xx_loadl_64(src + x), xx_loadl_64(pred + x));
        xx_storel_64(residual + x, d);
        residual_add_squares<kSse>(sum32, _mm256_zextsi128_si256(d));
    }
}

struct ResidualRows {
    Sample const* src;
    ptrdiff_t src_stride;
    Sample const* pred;
    ptrdiff_t pred_stride;
    Residual* residual;
    ptrdiff_t residual_stride;
    int width;
};

// Rows [0, `count`) of `rows`, each a multiple of 4 samples wide; widths 4 and 8 take two
// rows a step (`svt_residual_kernel16bit_avx2`, cases 4 and 8).
template<bool kSse>
void residual_rows(ResidualRows const& rows, int const count, __m256i* sum32) {
    int y = 0;
    if (rows.width == 4) {
        for (; y + 2 <= count; y += 2) {
            __m128i const d = _mm_sub_epi16(
                load_u16_4x2_sse2(rows.src + (y * rows.src_stride), rows.src_stride),
                load_u16_4x2_sse2(rows.pred + (y * rows.pred_stride), rows.pred_stride)
            );
            store_s16_4x2_sse2(d, rows.residual + (y * rows.residual_stride), rows.residual_stride);
            residual_add_squares<kSse>(sum32, _mm256_zextsi128_si256(d));
        }
    } else if (rows.width == 8) {
        for (; y + 2 <= count; y += 2) {
            __m256i const d = _mm256_sub_epi16(
                yy_loadu2_128(
                    rows.src + ((y + 1) * rows.src_stride),
                    rows.src + (y * rows.src_stride)
                ),
                yy_loadu2_128(
                    rows.pred + ((y + 1) * rows.pred_stride),
                    rows.pred + (y * rows.pred_stride)
                )
            );
            yy_storeu2_128(
                rows.residual + ((y + 1) * rows.residual_stride),
                rows.residual + (y * rows.residual_stride),
                d
            );
            residual_add_squares<kSse>(sum32, d);
        }
    }
    for (; y < count; ++y) {
        residual_row<kSse>(
            rows.src + (y * rows.src_stride),
            rows.pred + (y * rows.pred_stride),
            rows.residual + (y * rows.residual_stride),
            rows.width,
            sum32
        );
    }
}

// The steps a row takes: 16-sample ones, and at most one of 8 and one of 4.
constexpr int residual_steps_per_row(int const width) {
    return (width / 16) + ((width % 16) / 8) + ((width % 8) / 4);
}

// The residual of the block, and its SSE when `kSse`. Requirement: width % 4 = 0.
template<bool kSse>
int64_t residual_kernel(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    // NOLINTNEXTLINE(misc-const-correctness): written when `kSse`
    ResidualRows rows{
        .src = source.data,
        .src_stride = source.stride,
        .pred = prediction.data,
        .pred_stride = prediction.stride,
        .residual = residual.data,
        .residual_stride = residual.stride,
        .width = source.width,
    };
    if constexpr (!kSse) {
        __m256i unused = _mm256_setzero_si256();
        residual_rows<false>(rows, source.height, &unused);
        return 0;
    } else {
        int const rows_per_fold = std::max(1, 128 / residual_steps_per_row(source.width));
        __m256i sum = _mm256_setzero_si256();
        for (int y = 0; y < source.height; y += rows_per_fold) {
            __m256i sum32 = _mm256_setzero_si256();
            residual_rows<true>(rows, std::min(rows_per_fold, source.height - y), &sum32);
            residual_summary_32_avx2(sum32, &sum);
            rows.src += rows_per_fold * rows.src_stride;
            rows.pred += rows_per_fold * rows.pred_stride;
            rows.residual += rows_per_fold * rows.residual_stride;
        }
        return residual_summary_4x64_avx2(sum);
    }
}

// The 32-bit lanes of `v`, which hold unsigned sums, as a sum.
uint32_t residual_reduce_add_u32(__m256i const v) {
    __m128i const sum4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i const sum2 = _mm_add_epi32(sum4, _mm_srli_si128(sum4, 8));
    __m128i const sum1 = _mm_add_epi32(sum2, _mm_srli_si128(sum2, 4));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(sum1));
}

// |row[x]| of 16 values as 32-bit lanes (two registers' worth added together).
__m256i residual_abs_widen_16(__m256i const v) {
    __m256i const magnitude = _mm256_abs_epi16(v);
    __m256i const zero = _mm256_setzero_si256();
    return _mm256_add_epi32(
        _mm256_unpacklo_epi16(magnitude, zero),
        _mm256_unpackhi_epi16(magnitude, zero)
    );
}

} // namespace

void compute_residual(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    if (source.width % 4 != 0) {
        nyav2::compute_residual(source, prediction, residual);
        return;
    }
    residual_kernel<false>(source, prediction, residual);
}

int64_t compute_residual_sse(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    if (source.width % 4 != 0) {
        return nyav2::compute_residual_sse(source, prediction, residual);
    }
    return residual_kernel<true>(source, prediction, residual);
}

uint32_t residual_abs_sum(ConstResidualView const residual) {
    if (residual.width % 4 != 0) {
        return nyav2::residual_abs_sum(residual);
    }
    __m256i sum = _mm256_setzero_si256();
    for (int y = 0; y < residual.height; ++y) {
        Residual const* const row = residual.data + (y * residual.stride);
        int x = 0;
        for (; x + 16 <= residual.width; x += 16) {
            sum = _mm256_add_epi32(sum, residual_abs_widen_16(yy_loadu_256(row + x)));
        }
        if (x + 8 <= residual.width) {
            sum = _mm256_add_epi32(
                sum,
                residual_abs_widen_16(_mm256_zextsi128_si256(xx_loadu_128(row + x)))
            );
            x += 8;
        }
        if (x < residual.width) {
            sum = _mm256_add_epi32(
                sum,
                residual_abs_widen_16(_mm256_zextsi128_si256(xx_loadl_64(row + x)))
            );
        }
    }
    return residual_reduce_add_u32(sum);
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
