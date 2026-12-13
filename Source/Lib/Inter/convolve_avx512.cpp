// Copyright (c) 2017, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_convolve_2d_avx2.c
// (svt_av1_highbd_convolve_2d_sr_avx2), Source/Lib/ASM_AVX2/highbd_jnt_convolve_avx2.c
// (svt_av1_highbd_jnt_convolve_2d_avx2), Source/Lib/ASM_AVX2/convolve_avx2.h
// (prepare_coeffs_4tap_avx2, prepare_coeffs_6tap_avx2, prepare_coeffs_8tap_avx2,
// convolve16_4tap_avx2, convolve16_6tap_avx2, convolve16_8tap_avx2),
// Source/Lib/ASM_AVX512/convolve_2d_avx512.c (convolve_2d_sr_hor_8tap_avx512,
// convolve_2d_sr_ver_8tap_avx512)
// Derived from avm: av2/common/x86/highbd_convolve_2d_avx2.c
// (av2_highbd_convolve_2d_sr_specialized_avx2), avm_dsp/x86/convolve_avx2.h
// (CONVOLVE_HORIZ_FILTER_6TAP and _4TAP), av2/common/filter.h (get_filter_tap)
//
// AVX-512 variants of the sub-pixel filter passes (AV2 spec 7.13.3.18); the scalar kernels in
// convolve.cpp are their specification. Shared with convolve_avx2.cpp: no offset, tap count from
// zero end taps, no access outside the views.
// SVT-AV1's AVX-512 convolutions take 8-bit samples, so this is the AVX2 highbd arithmetic
// (`madd` of sample pairs, two rounds to 32 bits) on 512-bit registers.
// A row that ends inside a strip is loaded and stored under a mask, so nothing outside a view
// is touched.
// The horizontal pass packs even and odd results with one `packs` and one byte shuffle.
// Blocks narrower than 32 samples run the AVX2 variants.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX-512 file.
// C arrays keep __m512i alignment; std::array drops it.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int strip = 32;

[[nodiscard]] constexpr size_t as_size(int v) {
    return static_cast<size_t>(v);
}

// AVM's get_filter_tap: the taps of a kernel without its zero ends. A 2-tap kernel takes the
// 4-tap path, whose outer taps are then zero.
[[nodiscard]] int get_filter_tap(SubpelKernel filter) {
    if ((filter[0] | filter[7]) != 0) {
        return 8;
    }
    if ((filter[1] | filter[6]) != 0) {
        return 6;
    }
    return 4;
}

// The coefficient registers of a kernel with `Taps` taps (one pair per register: taps
// 2k + lead and 2k + lead + 1 in every 32-bit lane), and the first of its taps: the sample or
// row the window starts at.
template<int Taps>
struct Coeffs {
    static constexpr size_t pairs = Taps / 2;
    static constexpr int lead = (subpel_taps - Taps) / 2;
    __m512i c[pairs]{};

    // Upstream's convolve16_{4,6,8}tap_avx2: the pairs of samples `ss[k]` against pair k.
    [[nodiscard]] __m512i convolve(__m512i const* ss) const {
        __m512i sum = _mm512_madd_epi16(ss[0], c[0]);
        for (size_t k = 1; k < pairs; ++k) {
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(ss[k], c[k]));
        }
        return sum;
    }
};

template<int Taps>
[[nodiscard]] Coeffs<Taps> prepare_coeffs(SubpelKernel filter) {
    Coeffs<Taps> k;
    for (size_t i = 0; i < Coeffs<Taps>::pairs; ++i) {
        int32_t pair = 0;
        std::memcpy(&pair, filter.data() + Coeffs<Taps>::lead + (2 * i), sizeof(pair));
        k.c[i] = _mm512_set1_epi32(pair);
    }
    return k;
}

// The rounding of a pass: add half, arithmetic shift (`round2`).
struct Rounding {
    __m512i round_const;
    __m128i round_shift;

    explicit Rounding(int bits)
        : round_const(_mm512_set1_epi32((1 << bits) >> 1))
        , round_shift(_mm_cvtsi32_si128(bits)) {}

    [[nodiscard]] __m512i operator()(__m512i v) const {
        return _mm512_sra_epi32(_mm512_add_epi32(v, round_const), round_shift);
    }
};

// `r0` holds samples 0 to 7 of the lane's eight columns and `r1` samples 8 to 15. The eight
// outputs are in order in every lane.
template<int Taps>
[[nodiscard]] __m512i horizontal_lanes(
    __m512i r0,
    __m512i r1,
    Coeffs<Taps> const& coeffs_x,
    Rounding const& round_x
) {
    __m512i s[4]{};

    // even pixels
    s[0] = r0;
    s[1] = _mm512_alignr_epi8(r1, r0, 4);
    if constexpr (Taps >= 6) {
        s[2] = _mm512_alignr_epi8(r1, r0, 8);
    }
    if constexpr (Taps == 8) {
        s[3] = _mm512_alignr_epi8(r1, r0, 12);
    }
    __m512i const res_even = round_x(coeffs_x.convolve(s));

    // odd pixels
    s[0] = _mm512_alignr_epi8(r1, r0, 2);
    s[1] = _mm512_alignr_epi8(r1, r0, 6);
    if constexpr (Taps >= 6) {
        s[2] = _mm512_alignr_epi8(r1, r0, 10);
    }
    if constexpr (Taps == 8) {
        s[3] = _mm512_alignr_epi8(r1, r0, 14);
    }
    __m512i const res_odd = round_x(coeffs_x.convolve(s));

    // [e0 e1 e2 e3 o0 o1 o2 o3] in every lane, interleaved to [e0 o0 e1 o1 e2 o2 e3 o3].
    __m512i const packed = _mm512_packs_epi32(res_even, res_odd);
    __m512i const order =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
    return _mm512_shuffle_epi8(packed, order);
}

template<int Taps>
void convolve_horizontal_taps(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) {
    Coeffs<Taps> const coeffs_x = prepare_coeffs<Taps>(kernel);
    Rounding const round_x(inter_rounding(depth, false).round0);
    Sample const* const src_ptr = src.data + Coeffs<Taps>::lead;
    int const im_h = dst.height;
    for (int j = 0; j < dst.width; j += strip) {
        auto const columns = as_size(std::min(strip, dst.width - j));
        // The samples of a row from column j, and the two loads' extents: 32, and 32 from the
        // ninth.
        int const available = src.width - Coeffs<Taps>::lead - j;
        auto const first = as_size(std::min(strip, available));
        auto const second = as_size(std::clamp(available - 8, 0, strip));
        for (int i = 0; i < im_h; ++i) {
            Sample const* const row = src_ptr + (i * src.stride) + j;
            __m512i const r0 = first == strip ? zz_loadu_512(row) : zz_loadu_mask_16(row, first);
            __m512i const r1 =
                second == strip ? zz_loadu_512(row + 8) : zz_loadu_mask_16(row + 8, second);
            __m512i const res = horizontal_lanes(r0, r1, coeffs_x, round_x);
            InterIntermediate* const out = dst.data + (i * dst.stride) + j;
            if (columns == strip) {
                zz_storeu_512(out, res);
            } else {
                zz_storeu_mask_16(out, res, columns);
            }
        }
    }
}

// `lo[t]` and `hi[t]` hold rows i + t and i + t + 1 interleaved (columns 0 to 3 and 4 to 7 of
// every lane), t = 0 to Taps - 2; row i takes pairs t = 0, 2, .... `Store` takes columns 0 to 3
// and 4 to 7 of row i.
template<bool Full = false, int Taps, typename Store>
void vertical_strip(
    ConstInterIntermediateView src,
    Coeffs<Taps> const& coeffs_y,
    int j,
    int h,
    Rounding const& round_y,
    Store const& store
) {
    auto const columns = as_size(std::min(strip, src.width - j));
    InterIntermediate const* const im_block = src.data + (Coeffs<Taps>::lead * src.stride) + j;
    auto const row = [&](int r) {
        InterIntermediate const* const p = im_block + (r * src.stride);
        return Full || columns == strip ? zz_loadu_512(p) : zz_loadu_mask_16(p, columns);
    };
    constexpr size_t pairs = Coeffs<Taps>::pairs;
    constexpr size_t windows = Taps - 1;
    __m512i lo[windows]{};
    __m512i hi[windows]{};
    __m512i last = row(0);
    for (size_t t = 0; t < windows; ++t) {
        __m512i const next = row(static_cast<int>(t) + 1);
        lo[t] = _mm512_unpacklo_epi16(last, next);
        hi[t] = _mm512_unpackhi_epi16(last, next);
        last = next;
    }
    for (int i = 0; i < h; ++i) {
        __m512i s_lo[pairs]{};
        __m512i s_hi[pairs]{};
        for (size_t k = 0; k < pairs; ++k) {
            s_lo[k] = lo[2 * k];
            s_hi[k] = hi[2 * k];
        }
        store(i, round_y(coeffs_y.convolve(s_lo)), round_y(coeffs_y.convolve(s_hi)));
        if (i + 1 < h) {
            __m512i const next = row(i + Taps);
            for (size_t t = 0; t + 1 < windows; ++t) {
                lo[t] = lo[t + 1];
                hi[t] = hi[t + 1];
            }
            lo[windows - 1] = _mm512_unpacklo_epi16(last, next);
            hi[windows - 1] = _mm512_unpackhi_epi16(last, next);
            last = next;
        }
    }
}

template<int Taps>
void convolve_vertical_taps(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) {
    Coeffs<Taps> const coeffs_y = prepare_coeffs<Taps>(kernel);
    Rounding const round_y(inter_rounding(depth, false).round1);
    __m512i const clip_pixel = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m512i const zero = _mm512_setzero_si512();
    int const h = dst.height;
    for (int j = 0; j < dst.width; j += strip) {
        auto const columns = as_size(std::min(strip, dst.width - j));
        vertical_strip(src, coeffs_y, j, h, round_y, [&](int i, __m512i res_a, __m512i res_b) {
            __m512i res_16bit = _mm512_packs_epi32(res_a, res_b);
            res_16bit = _mm512_min_epi16(res_16bit, clip_pixel);
            res_16bit = _mm512_max_epi16(res_16bit, zero);
            Sample* const out = dst.data + (i * dst.stride) + j;
            if (columns == strip) {
                zz_storeu_512(out, res_16bit);
            } else {
                zz_storeu_mask_16(out, res_16bit, columns);
            }
        });
    }
}

// The motion search scores whole strips at 8 and 10 bits. Even a 64x64 SSE fits in
// uint32_t (4096 * 1023 * 1023). At phase zero, the only tap is 128, so the second
// rounding is Round2(v, 4), exactly mulhrs(v, 1 << 11).
template<int Taps>
uint32_t vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) {
    __m512i const limit = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m512i const zero = _mm512_setzero_si512();
    __m512i total = zero;
    auto const score = [&](__m512i pred, Sample const* row) {
        pred = _mm512_min_epi16(_mm512_max_epi16(pred, zero), limit);
        __m512i const diff = _mm512_sub_epi16(pred, zz_loadu_512(row));
        __m512i const cost = metric == SubpelMetric::Sse
                                 ? _mm512_madd_epi16(diff, diff)
                                 : _mm512_madd_epi16(_mm512_abs_epi16(diff), _mm512_set1_epi16(1));
        total = _mm512_add_epi32(total, cost);
    };
    if constexpr (Taps == 1) {
        for (int i = 0; i < original.height; ++i) {
            for (int j = 0; j < original.width; j += strip) {
                InterIntermediate const* const row = src.data + ((i + 3) * src.stride) + j;
                __m512i const v = zz_loadu_512(row);
                score(
                    _mm512_mulhrs_epi16(v, _mm512_set1_epi16(1 << 11)),
                    original.data + (i * original.stride) + j
                );
            }
        }
    } else {
        Coeffs<Taps> const coeffs = prepare_coeffs<Taps>(kernel);
        Rounding const round_y(inter_rounding(depth, false).round1);
        for (int j = 0; j < original.width; j += strip) {
            vertical_strip<true>(
                src,
                coeffs,
                j,
                original.height,
                round_y,
                [&](int i, __m512i a, __m512i b) {
                    score(_mm512_packs_epi32(a, b), original.data + (i * original.stride) + j);
                }
            );
        }
    }
    return static_cast<uint32_t>(_mm512_reduce_add_epi32(total));
}

template<int Taps>
void convolve_vertical_compound_taps(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) {
    Coeffs<Taps> const coeffs_y = prepare_coeffs<Taps>(kernel);
    Rounding const round_y(inter_rounding(depth, true).round1);
    // Columns 0 to 3 of lane q are in res_a and 4 to 7 in res_b; the 32-bit values of columns
    // 0 to 15 and 16 to 31 in order are the 128-bit pieces below.
    __m512i const first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    __m512i const second = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    int const h = dst.height;
    for (int j = 0; j < dst.width; j += strip) {
        auto const columns = as_size(std::min(strip, dst.width - j));
        vertical_strip(src, coeffs_y, j, h, round_y, [&](int i, __m512i res_a, __m512i res_b) {
            InterPred* const out = dst.data + (i * dst.stride) + j;
            if (columns == strip) {
                zz_storeu_512(out, _mm512_permutex2var_epi64(res_a, first, res_b));
                zz_storeu_512(out + 16, _mm512_permutex2var_epi64(res_a, second, res_b));
                return;
            }
            _mm512_mask_storeu_epi32(
                out,
                lanes_mask_32(std::min<size_t>(columns, 16)),
                _mm512_permutex2var_epi64(res_a, first, res_b)
            );
            if (columns > 16) {
                _mm512_mask_storeu_epi32(
                    out + 16,
                    lanes_mask_32(columns - 16),
                    _mm512_permutex2var_epi64(res_a, second, res_b)
                );
            }
        });
    }
}

} // namespace

void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) {
    if (dst.width < strip) {
        avx2::convolve_horizontal(src, kernel, dst, depth);
        return;
    }
    switch (get_filter_tap(kernel)) {
    case 8:
        convolve_horizontal_taps<8>(src, kernel, dst, depth);
        return;
    case 6:
        convolve_horizontal_taps<6>(src, kernel, dst, depth);
        return;
    default:
        convolve_horizontal_taps<4>(src, kernel, dst, depth);
        return;
    }
}

void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) {
    if (dst.width < strip) {
        avx2::convolve_vertical(src, kernel, dst, depth);
        return;
    }
    switch (get_filter_tap(kernel)) {
    case 8:
        convolve_vertical_taps<8>(src, kernel, dst, depth);
        return;
    case 6:
        convolve_vertical_taps<6>(src, kernel, dst, depth);
        return;
    default:
        convolve_vertical_taps<4>(src, kernel, dst, depth);
        return;
    }
}

uint64_t convolve_vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) {
    if (depth == BitDepth::Twelve || original.width > 64 || original.height > 64
        || original.width % strip != 0) {
        return avx2::convolve_vertical_distortion(src, kernel, original, depth, metric);
    }
    if (kernel[3] == 128) {
        return vertical_distortion<1>(src, kernel, original, depth, metric);
    }
    switch (get_filter_tap(kernel)) {
    case 8:
        return vertical_distortion<8>(src, kernel, original, depth, metric);
    case 6:
        return vertical_distortion<6>(src, kernel, original, depth, metric);
    default:
        return vertical_distortion<4>(src, kernel, original, depth, metric);
    }
}

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) {
    if (dst.width < strip) {
        avx2::convolve_vertical_compound(src, kernel, dst, depth);
        return;
    }
    switch (get_filter_tap(kernel)) {
    case 8:
        convolve_vertical_compound_taps<8>(src, kernel, dst, depth);
        return;
    case 6:
        convolve_vertical_compound_taps<6>(src, kernel, dst, depth);
        return;
    default:
        convolve_vertical_compound_taps<4>(src, kernel, dst, depth);
        return;
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
