// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// Copyright (c) 2018, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c (sad64_kernel_avx512, sad_final_avx512, svt_aom_sad64x64_avx512)
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (sad_kernel_16xm_16bit_avx2)
// Derived from svt-av1: Source/Lib/ASM_AVX2/sse_avx2.c (svt_aom_highbd_sse_avx2, highbd_sse_w16_avx2, summary_32_avx2)
// clang-format on
//
// AVX-512 variants of `sad` and `sse` (distortion.cpp is their specification), for
// blocks at least 32 samples wide; narrower blocks run the AVX2 variants (distortion_avx2.cpp).
//
// SVT-AV1's AVX-512 SAD (`sad64_kernel_avx512`, `svt_aom_sad64x64_avx512`) takes 8-bit samples
// through `_mm512_sad_epu8`, and it has no SSE. Neither has a 16-bit form, so each kernel here is
// its AVX2 routine of the AVX2 variants (SVT-AV1's `svt_aom_sad_16bit_kernel_avx2` and
// `svt_aom_highbd_sse_avx2`), which are 16-bit, at twice the width, with the 8-bit AVX-512 SAD's
// structure around it (a row of 64-byte chunks, one accumulator, one reduction at the end).
//
// What the port changes from the AVX2 routines:
// - A chunk is 32 samples (one register). A row whose width is not a multiple of 32 ends with a
//   masked load of the samples it has, so no row is read past its last sample and no width has a
//   path of its own: SVT-AV1's AVX2 routines have one per width (4, 8, 16, 32, 64, 128 and the
//   rest).
// - `sad`: the absolute difference is `abs(a - b)` (samples are below 2^12) and `madd` against
//   ones adds the pairs into 32-bit lanes, one lane sum per 32-bit lane over the whole block
//   (at most 256 * 256 * 4095 < 2^32); upstream's min, max, subtract and two unpacks per 16
//   samples are two operations here.
// - `sse`: the 32-bit lanes hold 128 adds of two squares of a 12-bit difference
//   (128 * 2 * 4095^2 < 2^32), so they are folded into 64-bit lanes after
//   `max(1, 128 / chunks per row)` rows, where AVX2 has a case per width.
// - `variance` has no AVX-512 variant: written both ways (AVM's 16-bit tile sums on 32-column
//   tiles, and `madd` sums in a row loop) it ran at 0.7 to 1.0 times the AVX2 variant on this
//   machine (`nyav2-kernel-bench`, `variance_32x32` and `variance_64x64`), so its entry stays on
//   AVX2.
// - Nothing is written from scratch except the dispatch.

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

constexpr int chunk = 32;

// The number of chunks of a row of `width` samples, the last one possibly partial.
[[nodiscard]] constexpr int chunks_of(int width) {
    return (width + chunk - 1) / chunk;
}

// Calls `f` with the 32 samples of each chunk of a row of `width` samples, from `a` and from
// `b`, and then with the samples of the last, partial chunk (zero above them): the full chunks
// are plain loads, the tail a masked one.
template<typename F>
void for_each_chunk(Sample const* a, Sample const* b, int width, F const& f) {
    int x = 0;
    for (; x + chunk <= width; x += chunk) {
        f(zz_loadu_512(a + x), zz_loadu_512(b + x));
    }
    if (x < width) {
        auto const count = static_cast<size_t>(width - x);
        f(zz_loadu_mask_16(a + x, count), zz_loadu_mask_16(b + x, count));
    }
}

// The sum of the 32-bit lanes of `v` as 64-bit lanes added to `sum`.
[[nodiscard]] __m512i add_32_to_64(__m512i sum, __m512i v) {
    return _mm512_add_epi64(
        sum,
        _mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(v, 1))
        )
    );
}

// ---- sad: the kernels of compute_sad_intrin_avx512.c, on 16-bit samples ----

uint32_t sad64_16bit_avx512(
    Sample const* src,
    ptrdiff_t src_stride,
    Sample const* ref,
    ptrdiff_t ref_stride,
    int width,
    int height
) {
    __m512i sum = _mm512_setzero_si512();
    __m512i const ones = _mm512_set1_epi16(1);
    for (int y = 0; y < height; ++y) {
        for_each_chunk(src, ref, width, [&](__m512i va, __m512i vb) {
            __m512i const diff = _mm512_sub_epi16(va, vb);
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_abs_epi16(diff), ones));
        });
        src += src_stride;
        ref += ref_stride;
    }
    return static_cast<uint32_t>(_mm512_reduce_add_epi32(sum));
}

// ---- sse: svt_aom_highbd_sse_avx2, a register of 32 samples a step ----

int64_t highbd_sse_avx512(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    int width,
    int height
) {
    int const rows_per_fold = std::max(1, 128 / chunks_of(width));
    __m512i sum = _mm512_setzero_si512();
    for (int y = 0; y < height; y += rows_per_fold) {
        __m512i sum32 = _mm512_setzero_si512();
        for (int l = 0; l < rows_per_fold && y + l < height; ++l) {
            for_each_chunk(a, b, width, [&](__m512i va, __m512i vb) {
                __m512i const d = _mm512_sub_epi16(va, vb);
                sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(d, d));
            });
            a += a_stride;
            b += b_stride;
        }
        sum = add_32_to_64(sum, sum32);
    }
    return _mm512_reduce_add_epi64(sum);
}

// The AVX2 variants take every block narrower than a chunk, and the empty ones.
bool takes_avx512(ConstPlaneView const a) {
    return a.width >= chunk && a.height > 0;
}

} // namespace

uint32_t sad(ConstPlaneView const a, ConstPlaneView const b) {
    if (!takes_avx512(a)) {
        return avx2::sad(a, b);
    }
    return sad64_16bit_avx512(a.data, a.stride, b.data, b.stride, a.width, a.height);
}

int64_t sse(ConstPlaneView const a, ConstPlaneView const b) {
    if (!takes_avx512(a)) {
        return avx2::sse(a, b);
    }
    return highbd_sse_avx512(a.data, a.stride, b.data, b.stride, a.width, a.height);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
