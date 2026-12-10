// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/cfl_avx2.c (cfl_luma_subsampling_*_hbd_avx2,
// subtract_average_avx2 and av2_cfl_predict_hbd_avx2, whose `predict_unclipped` is `mulhrs`).
//
// AVX-512 variants of the CfL helpers, widening cfl_avx2.cpp (the changes from AVM are listed
// there); the scalar kernels in cfl.cpp are their specification. AVM has no AVX-512 form of
// them. What the widening changes:
// - A step is 32 chroma samples, which is 64 luma samples of a 4:2:0 or 4:2:2 row (two
//   registers of 32 and 16-bit lanes pairing to 32-bit sums, as the AVX2 code's two vectors of
//   16) and 32 of a 4:4:4 row. A row that ends inside a step loads and stores under a mask, so
//   there is no temporary. Blocks narrower than 32 samples run the AVX2 variants.
// - The left neighbour of the filters that have one is a load at one sample before, except on
//   a 64 sample boundary, where it is the register permuted up one lane with the first sample
//   repeated (no load before the block).
// - The sign of `predict_cfl`'s rounded product is restored with a mask move (AVX2's `sign`
//   has no AVX-512 form), and the two halves of the 32 products are packed with the
//   per-128-bit-lane `packus`, whose lane order is the sample order.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/cfl.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

// Chroma samples a step.
constexpr int cfl512_chunk = 32;

// The samples at `p` for the lanes of the first `count` (0 to 32), the others zero and not read.
template<typename T>
[[nodiscard]] __m512i cfl512_load_partial(T const* p, int count) {
    return zz_loadu_mask_16(p, static_cast<size_t>(count));
}

// `v` moved up one sample, the first sample repeated: the left neighbours on a 64 sample
// boundary.
[[nodiscard]] __m512i cfl512_shift_in_first(__m512i v) {
    __m512i const index = _mm512_set_epi16(
        30,
        29,
        28,
        27,
        26,
        25,
        24,
        23,
        22,
        21,
        20,
        19,
        18,
        17,
        16,
        15,
        14,
        13,
        12,
        11,
        10,
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
        0
    );
    return _mm512_permutexvar_epi16(index, v);
}

// 16 32-bit outputs of `lo` and of `hi` to 32 16-bit lanes, in order.
[[nodiscard]] __m512i cfl512_pack_outputs(__m512i lo, __m512i hi) {
    // The pack works per 128-bit lane: [lo0..3 hi0..3] in each; the order is the quadwords
    // 0 2 4 6 1 3 5 7.
    __m512i const order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    return _mm512_permutexvar_epi64(order, _mm512_packus_epi32(lo, hi));
}

enum class Cfl512Kind : uint8_t {
    Default420,
    Filter121Of420,
    Colocated420,
    Default422,
    Filter121Of422,
    Colocated422,
};

// 4:2:0 and 4:2:2 read two luma rows (`second`, `third`) besides the first; a `Kind` takes the
// ones it needs.
struct Cfl512LumaRows {
    Sample const* centre;
    Sample const* above; // 4:2:0 colocated: the row above, or the centre row on a boundary
    Sample const* below; // 4:2:0: the row below
};

// Sixteen outputs (32-bit lanes) from the `count` (up to 32) luma samples of the vector at
// `base`. `first` is whether this vector starts on a 64 sample boundary.
template<Cfl512Kind K>
[[nodiscard]] __m512i cfl512_filter_vector(
    Cfl512LumaRows const& rows,
    int base,
    int count,
    [[maybe_unused]] bool first
) {
    __m512i const ones = _mm512_set1_epi16(1);
    __m512i const one_two = _mm512_set1_epi32(0x00020001); // 16-bit lanes 1, 2
    __m512i const one_four = _mm512_set1_epi32(0x00040001); // 16-bit lanes 1, 4
    __m512i const low16 = _mm512_set1_epi32(0xFFFF);
    if constexpr (K == Cfl512Kind::Default420) {
        __m512i const sum = _mm512_add_epi16(
            cfl512_load_partial(rows.centre + base, count),
            cfl512_load_partial(rows.below + base, count)
        );
        return _mm512_slli_epi32(_mm512_madd_epi16(sum, ones), 1);
    } else if constexpr (K == Cfl512Kind::Filter121Of420) {
        __m512i const here = _mm512_add_epi16(
            cfl512_load_partial(rows.centre + base, count),
            cfl512_load_partial(rows.below + base, count)
        );
        __m512i const left = first ? cfl512_shift_in_first(here)
                                   : _mm512_add_epi16(
                                         cfl512_load_partial(rows.centre + base - 1, count),
                                         cfl512_load_partial(rows.below + base - 1, count)
                                     );
        return _mm512_add_epi32(_mm512_madd_epi16(left, one_two), _mm512_srli_epi32(here, 16));
    } else if constexpr (K == Cfl512Kind::Colocated420) {
        __m512i const here = cfl512_load_partial(rows.centre + base, count);
        __m512i const left = first ? cfl512_shift_in_first(here)
                                   : cfl512_load_partial(rows.centre + base - 1, count);
        __m512i const vertical = _mm512_add_epi32(
            _mm512_and_si512(cfl512_load_partial(rows.above + base, count), low16),
            _mm512_and_si512(cfl512_load_partial(rows.below + base, count), low16)
        );
        return _mm512_add_epi32(
            _mm512_add_epi32(_mm512_madd_epi16(left, one_four), _mm512_srli_epi32(here, 16)),
            vertical
        );
    } else if constexpr (K == Cfl512Kind::Default422) {
        __m512i const here = cfl512_load_partial(rows.centre + base, count);
        return _mm512_slli_epi32(_mm512_madd_epi16(here, ones), 2);
    } else if constexpr (K == Cfl512Kind::Filter121Of422) {
        __m512i const here = cfl512_load_partial(rows.centre + base, count);
        __m512i const left = first ? cfl512_shift_in_first(here)
                                   : cfl512_load_partial(rows.centre + base - 1, count);
        return _mm512_slli_epi32(
            _mm512_add_epi32(_mm512_madd_epi16(left, one_two), _mm512_srli_epi32(here, 16)),
            1
        );
    } else {
        static_assert(K == Cfl512Kind::Colocated422);
        __m512i const here = cfl512_load_partial(rows.centre + base, count);
        return _mm512_slli_epi32(_mm512_and_si512(here, low16), 3);
    }
}

// Up to 32 outputs from the luma at column `i0` (a multiple of 64, so on a boundary).
template<Cfl512Kind K>
[[nodiscard]] __m512i cfl512_filter_chunk(Cfl512LumaRows const& rows, int i0, int outputs) {
    int const luma = 2 * outputs;
    int const count0 = std::min(luma, cfl512_chunk);
    __m512i const low = cfl512_filter_vector<K>(rows, i0, count0, true);
    if (luma <= cfl512_chunk) {
        return cfl512_pack_outputs(low, low);
    }
    __m512i const high =
        cfl512_filter_vector<K>(rows, i0 + cfl512_chunk, luma - cfl512_chunk, false);
    return cfl512_pack_outputs(low, high);
}

template<Cfl512Kind K>
void cfl512_subsample_420_or_422(ConstPlaneView luma, PlaneView out) {
    constexpr bool is_420 = K == Cfl512Kind::Default420 || K == Cfl512Kind::Filter121Of420
                            || K == Cfl512Kind::Colocated420;
    for (int y = 0; y < out.height; ++y) {
        int const j = is_420 ? 2 * y : y;
        Cfl512LumaRows rows{};
        rows.centre = luma.data + (static_cast<ptrdiff_t>(j) * luma.stride);
        if constexpr (is_420) {
            rows.below = rows.centre + luma.stride;
            rows.above = j % 64 == 0 ? rows.centre : rows.centre - luma.stride;
        }
        Sample* const dst = out.data + (static_cast<ptrdiff_t>(y) * out.stride);
        for (int x = 0; x < out.width; x += cfl512_chunk) {
            int const outputs = std::min(cfl512_chunk, out.width - x);
            zz_storeu_mask_16(
                dst + x,
                cfl512_filter_chunk<K>(rows, 2 * x, outputs),
                static_cast<size_t>(outputs)
            );
        }
    }
}

void cfl512_subsample_444(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const src = luma.data + (static_cast<ptrdiff_t>(y) * luma.stride);
        Sample* const dst = out.data + (static_cast<ptrdiff_t>(y) * out.stride);
        for (int x = 0; x < out.width; x += cfl512_chunk) {
            int const count = std::min(cfl512_chunk, out.width - x);
            zz_storeu_mask_16(
                dst + x,
                _mm512_slli_epi16(cfl512_load_partial(src + x, count), cfl_luma_fraction_bits),
                static_cast<size_t>(count)
            );
        }
    }
}

// Sixteen of the 32 products alpha * ac in 32-bit lanes, rounded to 11 bits as the scalar kernel
// does: the magnitude is rounded and the sign restored.
[[nodiscard]] __m512i cfl512_scaled(__m512i product) {
    __m512i const half = _mm512_set1_epi32(1 << ((6 + cfl_add_bits_alpha) - 1));
    __m512i const magnitude = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_abs_epi32(product), half),
        6 + cfl_add_bits_alpha
    );
    return _mm512_mask_sub_epi32(
        magnitude,
        _mm512_movepi32_mask(product),
        _mm512_setzero_si512(),
        magnitude
    );
}

} // namespace

void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) {
    if (out_q3.width < cfl512_chunk) {
        avx2::subsample_luma(luma, out_q3, format, filter);
        return;
    }
    switch (format) {
    case ChromaFormat::Yuv420:
        switch (filter) {
        case CflFilter::Default:
            cfl512_subsample_420_or_422<Cfl512Kind::Default420>(luma, out_q3);
            break;
        case CflFilter::Filter121:
            cfl512_subsample_420_or_422<Cfl512Kind::Filter121Of420>(luma, out_q3);
            break;
        case CflFilter::Colocated:
            cfl512_subsample_420_or_422<Cfl512Kind::Colocated420>(luma, out_q3);
            break;
        }
        break;
    case ChromaFormat::Yuv422:
        switch (filter) {
        case CflFilter::Default:
            cfl512_subsample_420_or_422<Cfl512Kind::Default422>(luma, out_q3);
            break;
        case CflFilter::Filter121:
            cfl512_subsample_420_or_422<Cfl512Kind::Filter121Of422>(luma, out_q3);
            break;
        case CflFilter::Colocated:
            cfl512_subsample_420_or_422<Cfl512Kind::Colocated422>(luma, out_q3);
            break;
        }
        break;
    case ChromaFormat::Yuv444:
        cfl512_subsample_444(luma, out_q3);
        break;
    case ChromaFormat::Yuv400:
        break;
    }
}

void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) {
    if (src_q3.width < cfl512_chunk) {
        avx2::subtract_luma_average(src_q3, ac, average_q3);
        return;
    }
    __m512i const average = _mm512_set1_epi16(static_cast<int16_t>(average_q3));
    for (int y = 0; y < src_q3.height; ++y) {
        Sample const* const src = src_q3.data + (static_cast<ptrdiff_t>(y) * src_q3.stride);
        int16_t* const dst = ac.data + (static_cast<ptrdiff_t>(y) * ac.stride);
        for (int x = 0; x < src_q3.width; x += cfl512_chunk) {
            int const count = std::min(cfl512_chunk, src_q3.width - x);
            zz_storeu_mask_16(
                dst + x,
                _mm512_sub_epi16(cfl512_load_partial(src + x, count), average),
                static_cast<size_t>(count)
            );
        }
    }
}

void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) {
    if (dst.width < cfl512_chunk) {
        avx2::predict_cfl(ac, dst, alpha_q3, depth);
        return;
    }
    __m512i const alpha = _mm512_set1_epi16(static_cast<int16_t>(alpha_q3));
    __m512i const max = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m512i const zero = _mm512_setzero_si512();
    for (int y = 0; y < dst.height; ++y) {
        int16_t const* const src = ac.data + (static_cast<ptrdiff_t>(y) * ac.stride);
        Sample* const out = dst.data + (static_cast<ptrdiff_t>(y) * dst.stride);
        for (int x = 0; x < dst.width; x += cfl512_chunk) {
            int const count = std::min(cfl512_chunk, dst.width - x);
            __m512i const a = cfl512_load_partial(src + x, count);
            __m512i const d = cfl512_load_partial(out + x, count);
            __m512i const low = _mm512_mullo_epi16(a, alpha);
            __m512i const high = _mm512_mulhi_epi16(a, alpha);
            // `unpack` works within each 128-bit lane, `packus` below undoes the order.
            __m512i const sum0 = _mm512_add_epi32(
                cfl512_scaled(_mm512_unpacklo_epi16(low, high)),
                _mm512_unpacklo_epi16(d, zero)
            );
            __m512i const sum1 = _mm512_add_epi32(
                cfl512_scaled(_mm512_unpackhi_epi16(low, high)),
                _mm512_unpackhi_epi16(d, zero)
            );
            zz_storeu_mask_16(
                out + x,
                _mm512_min_epu16(_mm512_packus_epi32(sum0, sum1), max),
                static_cast<size_t>(count)
            );
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
