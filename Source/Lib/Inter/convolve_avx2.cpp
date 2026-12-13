// Copyright (c) 2017, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_convolve_2d_avx2.c
// (svt_av1_highbd_convolve_2d_sr_avx2), Source/Lib/ASM_AVX2/highbd_jnt_convolve_avx2.c
// (svt_av1_highbd_jnt_convolve_2d_avx2), Source/Lib/ASM_AVX2/convolve_avx2.h
// (prepare_coeffs_4tap_avx2, prepare_coeffs_6tap_avx2, prepare_coeffs_8tap_avx2,
// convolve16_4tap_avx2, convolve16_6tap_avx2, convolve16_8tap_avx2)
// Derived from avm: av2/common/x86/highbd_convolve_2d_avx2.c
// (av2_highbd_convolve_2d_sr_specialized_avx2, CONVOLVE_SR_VERT_FILTER_6TAP and _4TAP),
// avm_dsp/x86/convolve_avx2.h (CONVOLVE_HORIZ_FILTER_6TAP and _4TAP), av2/common/filter.h
// (get_filter_tap)
//
// AVX2 variants of the sub-pixel filter passes (AV2 spec 7.13.3.18); the scalar kernels in
// convolve.cpp are their specification.
// No offset: the rounding drops the `1 << (bd + FILTER_BITS - 1)` term and its subtraction.
// The compound pass stores 32-bit InterPred. The single prediction's second shift is 0 at
// every depth of `inter_rounding`, so it is left out.
// The tap count is AVM's get_filter_tap. No access outside the views.
// At 12 bits, InterRound0 of 5 keeps the intermediate in 16 bits.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// C arrays keep __m256i alignment; std::array drops it.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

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

void prepare_coeffs_4tap_avx2(SubpelKernel filter, __m256i* const coeffs /* [2] */) {
    __m128i const coeff_8 = xx_loadu_128(filter.data());
    __m256i const coeff = _mm256_broadcastsi128_si256(coeff_8);

    // coeffs 2 3 2 3 2 3 2 3
    coeffs[0] = _mm256_shuffle_epi32(coeff, 0x55);
    // coeffs 4 5 4 5 4 5 4 5
    coeffs[1] = _mm256_shuffle_epi32(coeff, 0xaa);
}

void prepare_coeffs_6tap_avx2(SubpelKernel filter, __m256i* const coeffs /* [3] */) {
    __m128i const coeffs_8 = xx_loadu_128(filter.data());
    __m256i const coeff = _mm256_broadcastsi128_si256(coeffs_8);

    // coeffs 1 2 1 2 1 2 1 2
    coeffs[0] = _mm256_shuffle_epi8(coeff, _mm256_set1_epi32(0x05040302));
    // coeffs 3 4 3 4 3 4 3 4
    coeffs[1] = _mm256_shuffle_epi8(coeff, _mm256_set1_epi32(0x09080706));
    // coeffs 5 6 5 6 5 6 5 6
    coeffs[2] = _mm256_shuffle_epi8(coeff, _mm256_set1_epi32(0x0D0C0B0A));
}

void prepare_coeffs_8tap_avx2(SubpelKernel filter, __m256i* const coeffs /* [4] */) {
    __m128i const coeff_8 = xx_loadu_128(filter.data());
    __m256i const coeff = _mm256_broadcastsi128_si256(coeff_8);

    // coeffs 0 1 0 1 0 1 0 1
    coeffs[0] = _mm256_shuffle_epi32(coeff, 0x00);
    // coeffs 2 3 2 3 2 3 2 3
    coeffs[1] = _mm256_shuffle_epi32(coeff, 0x55);
    // coeffs 4 5 4 5 4 5 4 5
    coeffs[2] = _mm256_shuffle_epi32(coeff, 0xaa);
    // coeffs 6 7 6 7 6 7 6 7
    coeffs[3] = _mm256_shuffle_epi32(coeff, 0xff);
}

[[nodiscard]] __m256i convolve16_4tap_avx2(__m256i const* ss, __m256i const* coeffs) {
    __m256i const res_1 = _mm256_madd_epi16(ss[0], coeffs[0]);
    __m256i const res_2 = _mm256_madd_epi16(ss[1], coeffs[1]);
    return _mm256_add_epi32(res_1, res_2);
}

[[nodiscard]] __m256i convolve16_6tap_avx2(__m256i const* ss, __m256i const* coeffs) {
    __m256i const res_01 = _mm256_madd_epi16(ss[0], coeffs[0]);
    __m256i const res_23 = _mm256_madd_epi16(ss[1], coeffs[1]);
    __m256i const res_45 = _mm256_madd_epi16(ss[2], coeffs[2]);
    __m256i const res_0123 = _mm256_add_epi32(res_01, res_23);
    return _mm256_add_epi32(res_0123, res_45);
}

[[nodiscard]] __m256i convolve16_8tap_avx2(__m256i const* ss, __m256i const* coeffs) {
    __m256i const res_01 = _mm256_madd_epi16(ss[0], coeffs[0]);
    __m256i const res_23 = _mm256_madd_epi16(ss[1], coeffs[1]);
    __m256i const res_45 = _mm256_madd_epi16(ss[2], coeffs[2]);
    __m256i const res_67 = _mm256_madd_epi16(ss[3], coeffs[3]);
    __m256i const res_0123 = _mm256_add_epi32(res_01, res_23);
    __m256i const res_4567 = _mm256_add_epi32(res_45, res_67);
    return _mm256_add_epi32(res_0123, res_4567);
}

// The coefficient registers of a kernel with `Taps` taps (one pair per register), and the
// first of its taps: the sample or row the window starts at. Made by `prepare_coeffs`.
template<int Taps>
struct Coeffs {
    static constexpr size_t pairs = Taps / 2;
    static constexpr int lead = (subpel_taps - Taps) / 2;
    __m256i c[pairs]{};

    [[nodiscard]] __m256i convolve(__m256i const* ss) const {
        if constexpr (Taps == 8) {
            return convolve16_8tap_avx2(ss, c);
        } else if constexpr (Taps == 6) {
            return convolve16_6tap_avx2(ss, c);
        } else {
            return convolve16_4tap_avx2(ss, c);
        }
    }
};

template<int Taps>
[[nodiscard]] Coeffs<Taps> prepare_coeffs(SubpelKernel filter) {
    Coeffs<Taps> k;
    if constexpr (Taps == 8) {
        prepare_coeffs_8tap_avx2(filter, k.c);
    } else if constexpr (Taps == 6) {
        prepare_coeffs_6tap_avx2(filter, k.c);
    } else {
        prepare_coeffs_4tap_avx2(filter, k.c);
    }
    return k;
}

// Byte shuffles that move the samples of a register down by k (0 to 8), zeroing the top.
constexpr std::array<std::array<uint8_t, 16>, 9> shift_down_samples = [] {
    std::array<std::array<uint8_t, 16>, 9> t{};
    for (size_t k = 0; k < t.size(); ++k) {
        for (size_t b = 0; b < 16; ++b) {
            size_t const from = b + (2 * k);
            t[k][b] = from < 16 ? static_cast<uint8_t>(from) : uint8_t{0x80};
        }
    }
    return t;
}();

// A row of a strip has `n` samples (at least 1). Loads them with zeros above, reading nothing
// past them.
class RowLoad {
  public:
    explicit RowLoad(int n)
        : n_(n)
        , shift_(
              n >= 8 && n < 16 ? xx_loadu_128(shift_down_samples[as_size(16 - n)].data())
                               : _mm_setzero_si128()
          ) {}

    [[nodiscard]] __m256i operator()(Sample const* p) const {
        if (n_ >= 16) {
            return yy_loadu_256(p);
        }
        if (n_ >= 8) {
            // The samples 8 to n - 1 are the top of the 8 that end at the last one.
            __m128i const hi = _mm_shuffle_epi8(xx_loadu_128(p + n_ - 8), shift_);
            return yy_set_m128i(hi, xx_loadu_128(p));
        }
        std::array<Sample, 16> row{};
        std::memcpy(row.data(), p, sizeof(Sample) * as_size(n_));
        return yy_loadu_256(row.data());
    }

  private:
    int n_;
    __m128i shift_;
};

// One row of a strip, `m` (1 to 8) of its 8 values, reading nothing past them.
[[nodiscard]] __m128i load_im_row(InterIntermediate const* p, int m) {
    if (m >= 8) {
        return xx_loadu_128(p);
    }
    if (m >= 4) {
        // Values 4 to m - 1 are the top of the 4 that end at the last one.
        __m128i const hi = _mm_srl_epi64(xx_loadl_64(p + m - 4), _mm_cvtsi32_si128(16 * (8 - m)));
        return _mm_unpacklo_epi64(xx_loadl_64(p), hi);
    }
    std::array<InterIntermediate, 8> row{};
    std::memcpy(row.data(), p, sizeof(InterIntermediate) * as_size(m));
    return xx_loadu_128(row.data());
}

// The first `m` (1 to 8) of the eight 16-bit values of v.
template<typename T>
void store_row_16(T* p, __m128i v, int m) {
    if (m >= 8) {
        xx_storeu_128(p, v);
        return;
    }
    if ((m & 4) != 0) {
        xx_storel_64(p, v);
        v = _mm_srli_si128(v, 8);
        p += 4;
    }
    if ((m & 2) != 0) {
        xx_storel_32(p, v);
        v = _mm_srli_si128(v, 4);
        p += 2;
    }
    if ((m & 1) != 0) {
        *p = static_cast<T>(_mm_extract_epi16(v, 0));
    }
}

// The first `m` (1 to 8) of the eight 32-bit values of v.
void store_row_32(InterPred* p, __m256i v, int m) {
    if (m >= 8) {
        yy_storeu_256(p, v);
        return;
    }
    __m256i const mask =
        _mm256_cmpgt_epi32(_mm256_set1_epi32(m), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    _mm256_maskstore_epi32(p, mask, v);
}

// The rounding of a pass: add half, arithmetic shift (`round2`).
struct Rounding {
    __m256i round_const;
    __m128i round_shift;

    explicit Rounding(int bits)
        : round_const(_mm256_set1_epi32((1 << bits) >> 1))
        , round_shift(_mm_cvtsi32_si128(bits)) {}

    [[nodiscard]] __m256i operator()(__m256i v) const {
        return _mm256_sra_epi32(_mm256_add_epi32(v, round_const), round_shift);
    }
};

// Eight outputs of each of two rows, row0 in the low half. `r0` holds samples 0 to 7 of both
// rows and `r1` samples 8 to 15.
template<int Taps>
[[nodiscard]] __m256i horizontal_two_rows(
    __m256i row0,
    __m256i row1,
    Coeffs<Taps> const& coeffs_x,
    Rounding const& round_x
) {
    __m256i const r0 = yy_unpacklo_epi128(row0, row1);
    __m256i const r1 = yy_unpackhi_epi128(row0, row1);
    __m256i s[4]{};

    // even pixels
    s[0] = r0;
    s[1] = _mm256_alignr_epi8(r1, r0, 4);
    if constexpr (Taps >= 6) {
        s[2] = _mm256_alignr_epi8(r1, r0, 8);
    }
    if constexpr (Taps == 8) {
        s[3] = _mm256_alignr_epi8(r1, r0, 12);
    }
    __m256i const res_even = round_x(coeffs_x.convolve(s));

    // odd pixels
    s[0] = _mm256_alignr_epi8(r1, r0, 2);
    s[1] = _mm256_alignr_epi8(r1, r0, 6);
    if constexpr (Taps >= 6) {
        s[2] = _mm256_alignr_epi8(r1, r0, 10);
    }
    if constexpr (Taps == 8) {
        s[3] = _mm256_alignr_epi8(r1, r0, 14);
    }
    __m256i const res_odd = round_x(coeffs_x.convolve(s));

    __m256i const res_even1 = _mm256_packs_epi32(res_even, res_even);
    __m256i const res_odd1 = _mm256_packs_epi32(res_odd, res_odd);
    return _mm256_unpacklo_epi16(res_even1, res_odd1);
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
    for (int j = 0; j < dst.width; j += 8) {
        int const columns = std::min(8, dst.width - j);
        RowLoad const load(src.width - Coeffs<Taps>::lead - j);
        for (int i = 0; i < im_h; i += 2) {
            Sample const* const row = src_ptr + (i * src.stride) + j;
            __m256i const row0 = load(row);
            __m256i row1 = _mm256_set1_epi16(0);
            if (i + 1 < im_h) {
                row1 = load(row + src.stride);
            }
            __m256i const res = horizontal_two_rows(row0, row1, coeffs_x, round_x);
            InterIntermediate* const out = dst.data + (i * dst.stride) + j;
            store_row_16(out, _mm256_castsi256_si128(res), columns);
            if (i + 1 < im_h) {
                store_row_16(out + dst.stride, _mm256_extracti128_si256(res, 1), columns);
            }
        }
    }
}

// Before each pair of output rows, `s` holds interleaved intermediate rows, the first output
// row in the low halves: columns 0 to 3 in s[0 .. pairs - 1] and 4 to 7 in s[pairs ..].
// `Store` takes columns 0 to 3 and 4 to 7 of rows i and i + 1.
template<bool Full = false, int Taps, typename Store>
void vertical_strip(
    ConstInterIntermediateView src,
    Coeffs<Taps> const& coeffs_y,
    int j,
    int h,
    Rounding const& round_y,
    Store const& store
) {
    constexpr int pairs = Taps / 2;
    int const columns = Full ? 8 : std::min(8, src.width - j);
    InterIntermediate const* const im_block = src.data + (Coeffs<Taps>::lead * src.stride) + j;
    auto const row = [&](int r) {
        return load_im_row(im_block + (r * src.stride), columns);
    };
    __m256i s[2 * Coeffs<Taps>::pairs]{};
    __m128i last = row(0);
    for (int k = 0; k + 1 < pairs; ++k) {
        __m128i const r1 = row((2 * k) + 1);
        __m128i const r2 = row((2 * k) + 2);
        __m256i const s0 = yy_set_m128i(r1, last);
        __m256i const s1 = yy_set_m128i(r2, r1);
        s[k] = _mm256_unpacklo_epi16(s0, s1);
        s[pairs + k] = _mm256_unpackhi_epi16(s0, s1);
        last = r2;
    }
    for (int i = 0; i < h; i += 2) {
        int const top = i + Taps - 2;
        __m128i const r1 = row(top + 1);
        __m128i const r2 = Full || i + 1 < h ? row(top + 2) : _mm_setzero_si128();
        __m256i const s6 = yy_set_m128i(r1, last);
        __m256i const s7 = yy_set_m128i(r2, r1);
        last = r2;
        s[pairs - 1] = _mm256_unpacklo_epi16(s6, s7);
        s[(2 * pairs) - 1] = _mm256_unpackhi_epi16(s6, s7);

        __m256i const res_a = round_y(coeffs_y.convolve(s));
        __m256i const res_b = round_y(coeffs_y.convolve(s + pairs));
        store(i, res_a, res_b);

        for (int k = 0; k + 1 < pairs; ++k) {
            s[k] = s[k + 1];
            s[pairs + k] = s[pairs + k + 1];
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
    __m256i const clip_pixel = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const zero = _mm256_setzero_si256();
    int const h = dst.height;
    for (int j = 0; j < dst.width; j += 8) {
        int const columns = std::min(8, dst.width - j);
        vertical_strip(src, coeffs_y, j, h, round_y, [&](int i, __m256i res_a, __m256i res_b) {
            __m256i res_16bit = _mm256_packs_epi32(res_a, res_b);
            res_16bit = _mm256_min_epi16(res_16bit, clip_pixel);
            res_16bit = _mm256_max_epi16(res_16bit, zero);
            Sample* const out = dst.data + (i * dst.stride) + j;
            store_row_16(out, _mm256_castsi256_si128(res_16bit), columns);
            if (i + 1 < h) {
                store_row_16(out + dst.stride, _mm256_extracti128_si256(res_16bit, 1), columns);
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
    __m256i const limit = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const zero = _mm256_setzero_si256();
    __m256i total = zero;
    auto const score = [&](__m256i pred, Sample const* row) {
        pred = _mm256_min_epi16(_mm256_max_epi16(pred, zero), limit);
        __m256i const diff = _mm256_sub_epi16(pred, yy_loadu2_128(row + original.stride, row));
        __m256i const cost = metric == SubpelMetric::Sse
                                 ? _mm256_madd_epi16(diff, diff)
                                 : _mm256_madd_epi16(_mm256_abs_epi16(diff), _mm256_set1_epi16(1));
        total = _mm256_add_epi32(total, cost);
    };
    if constexpr (Taps == 1) {
        for (int i = 0; i < original.height; i += 2) {
            for (int j = 0; j < original.width; j += 8) {
                InterIntermediate const* const row = src.data + ((i + 3) * src.stride) + j;
                __m256i const v = yy_loadu2_128(row + src.stride, row);
                score(
                    _mm256_mulhrs_epi16(v, _mm256_set1_epi16(1 << 11)),
                    original.data + (i * original.stride) + j
                );
            }
        }
    } else {
        Coeffs<Taps> const coeffs = prepare_coeffs<Taps>(kernel);
        Rounding const round_y(inter_rounding(depth, false).round1);
        for (int j = 0; j < original.width; j += 8) {
            vertical_strip<true>(
                src,
                coeffs,
                j,
                original.height,
                round_y,
                [&](int i, __m256i a, __m256i b) {
                    score(_mm256_packs_epi32(a, b), original.data + (i * original.stride) + j);
                }
            );
        }
    }
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4))));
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
    int const h = dst.height;
    for (int j = 0; j < dst.width; j += 8) {
        int const columns = std::min(8, dst.width - j);
        vertical_strip(src, coeffs_y, j, h, round_y, [&](int i, __m256i res_a, __m256i res_b) {
            // Columns 0 to 3 of a row are in res_a, 4 to 7 in res_b; row i in the low halves.
            InterPred* const out = dst.data + (i * dst.stride) + j;
            store_row_32(out, yy_unpacklo_epi128(res_a, res_b), columns);
            if (i + 1 < h) {
                store_row_32(out + dst.stride, yy_unpackhi_epi128(res_a, res_b), columns);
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
        || original.width % 8 != 0 || original.height % 2 != 0) {
        return nyav2::convolve_vertical_distortion(src, kernel, original, depth, metric);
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

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
