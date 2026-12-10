// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX2/pic_operators_intrin_avx2.c (svt_residual_kernel16bit_avx2)
// Derived from svt-av1: Source/Lib/ASM_AVX2/sse_avx2.c (highbd_sse_w16_avx2, summary_32_avx2)
// clang-format on
//
// AVX-512 variants of `compute_residual`, `compute_residual_sse` and `residual_abs_sum`
// (residual.cpp is their specification), for blocks at least 32 samples wide; narrower blocks
// run the AVX2 variants (residual_avx2.cpp). SVT-AV1 has no AVX-512 residual routine, so each
// is the AVX2 routine on 32 samples a register, with the last, partial chunk of a row under a
// mask (the loads of the chunk and the store of the residual), and the SSE folded into 64-bit
// lanes every `max(1, 128 / chunks per row)` rows as in `sse` (distortion_avx512.cpp).
// `residual_abs_sum` is from scratch, as the AVX2 one is.

#include "Common/sample.hpp"
#include "Dsp/residual.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

constexpr int residual_chunk = 32;

// The number of chunks of a row of `width` samples, the last one possibly partial.
[[nodiscard]] constexpr int residual_chunks_of(int width) {
    return (width + residual_chunk - 1) / residual_chunk;
}

// The 32-bit lanes of `v` (unsigned sums) as 64-bit lanes added to `sum`.
[[nodiscard]] __m512i residual_add_32_to_64(__m512i sum, __m512i v) {
    return _mm512_add_epi64(
        sum,
        _mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(v, 1))
        )
    );
}

// One row: the difference of each chunk stored to the residual, and `f` called on it. The
// full chunks are plain loads and stores, the tail a masked one.
template<typename F>
void residual_row(
    Sample const* src,
    Sample const* pred,
    Residual* residual,
    int const width,
    F const& f
) {
    int x = 0;
    for (; x + residual_chunk <= width; x += residual_chunk) {
        __m512i const d = _mm512_sub_epi16(zz_loadu_512(src + x), zz_loadu_512(pred + x));
        zz_storeu_512(residual + x, d);
        f(d);
    }
    if (x < width) {
        auto const count = static_cast<size_t>(width - x);
        __m512i const d = _mm512_sub_epi16(
            zz_loadu_mask_16(src + x, count),
            zz_loadu_mask_16(pred + x, count)
        );
        zz_storeu_mask_16(residual + x, d, count);
        f(d);
    }
}

// The AVX2 variants take every block narrower than a chunk, and the empty ones.
template<typename View>
bool residual_takes_avx512(View const view) {
    return view.width >= residual_chunk && view.height > 0;
}

// The wide paths are functions of their own, so that the exported functions are a compare and
// a jump for a narrow block: the compiler sets up the wide path's frame (a 64-byte aligned
// stack, the callee-saved registers) before the width test otherwise, which cost 6% of a
// narrow `compute_residual_sse` (`nyav2-kernel-bench`).
[[gnu::noinline]] void residual_wide(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    for (int y = 0; y < source.height; ++y) {
        residual_row(
            source.data + (y * source.stride),
            prediction.data + (y * prediction.stride),
            residual.data + (y * residual.stride),
            source.width,
            [](__m512i) {}
        );
    }
}

[[gnu::noinline]] int64_t residual_sse_wide(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    int const rows_per_fold = std::max(1, 128 / residual_chunks_of(source.width));
    __m512i sum = _mm512_setzero_si512();
    for (int y = 0; y < source.height; y += rows_per_fold) {
        __m512i sum32 = _mm512_setzero_si512();
        int const end = std::min(source.height, y + rows_per_fold);
        for (int row = y; row < end; ++row) {
            residual_row(
                source.data + (row * source.stride),
                prediction.data + (row * prediction.stride),
                residual.data + (row * residual.stride),
                source.width,
                [&](__m512i d) {
                    sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(d, d));
                }
            );
        }
        sum = residual_add_32_to_64(sum, sum32);
    }
    return _mm512_reduce_add_epi64(sum);
}

[[gnu::noinline]] uint32_t residual_abs_sum_wide(ConstResidualView const residual) {
    __m512i const zero = _mm512_setzero_si512();
    __m512i sum = _mm512_setzero_si512();
    auto const add = [&](__m512i v) {
        __m512i const magnitude = _mm512_abs_epi16(v);
        sum = _mm512_add_epi32(
            sum,
            _mm512_add_epi32(
                _mm512_unpacklo_epi16(magnitude, zero),
                _mm512_unpackhi_epi16(magnitude, zero)
            )
        );
    };
    for (int y = 0; y < residual.height; ++y) {
        Residual const* const row = residual.data + (y * residual.stride);
        int x = 0;
        for (; x + residual_chunk <= residual.width; x += residual_chunk) {
            add(zz_loadu_512(row + x));
        }
        if (x < residual.width) {
            add(zz_loadu_mask_16(row + x, static_cast<size_t>(residual.width - x)));
        }
    }
    return static_cast<uint32_t>(_mm512_reduce_add_epi32(sum));
}

} // namespace

void compute_residual(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    if (!residual_takes_avx512(source)) {
        avx2::compute_residual(source, prediction, residual);
        return;
    }
    residual_wide(source, prediction, residual);
}

int64_t compute_residual_sse(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    if (!residual_takes_avx512(source)) {
        return avx2::compute_residual_sse(source, prediction, residual);
    }
    return residual_sse_wide(source, prediction, residual);
}

uint32_t residual_abs_sum(ConstResidualView const residual) {
    if (!residual_takes_avx512(residual)) {
        return avx2::residual_abs_sum(residual);
    }
    return residual_abs_sum_wide(residual);
}

} // namespace nyav2::avx512

// NOLINTEND(portability-simd-intrinsics)
