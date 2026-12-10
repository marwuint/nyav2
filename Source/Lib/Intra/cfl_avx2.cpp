// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/cfl_avx2.c (cfl_luma_subsampling_*_hbd_avx2,
// subtract_average_avx2 and av2_cfl_predict_hbd_avx2, whose `predict_unclipped` is `mulhrs`).
//
// AVX2 variants of the CfL helpers; the scalar kernels in cfl.cpp are their specification. What
// the port changes:
// - AVM has one routine per luma size and format, for the widths 4, 8, 16, 32 (4:2:0 up to 16
//   chroma samples wide in the stored buffer), and only the default 4:2:0 and 4:2:2 and the
//   4:4:4 filters at full vector width. This port runs any width, in chunks of 16 chroma
//   samples, with the 4 and 8 sample tails loaded and stored at their size and the others
//   through a zeroed temporary: no load or store reaches outside the block.
// - The 1-2-1 and colocated filters of this codec (the left neighbour is the sample itself on a
//   64 sample boundary) are not in AVM's x86 code; they are `madd_epi16` sums over a vector and
//   the same vector shifted by one sample. The shifted vector is a load at `p - 1`, or, on a
//   64 sample boundary, the register shifted up one lane with the first sample repeated.
// - The 4:2:0 default filter adds the two rows and the pairs with `madd_epi16` and doubles, in
//   32-bit lanes like the other filters, and not AVM's `hadd_epi16` and lane permute.
// - `predict_cfl` follows the scalar rounding of the codec, which rounds the magnitude of
//   alpha * ac to 11 bits and restores the sign (`round_shift_signed`), where AVM's `mulhrs` rounds
//   toward positive infinity: the product is formed in 32-bit lanes (`mullo`/`mulhi`) so it is
//   exact, then `abs`, add, shift, `sign`.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/cfl.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int chunk = 16;

// The `count` (0 to 16) samples at `p` in the low lanes, the rest zero. Loads exactly `count`.
template<typename T>
[[nodiscard]] __m256i load_partial(T const* p, int count) {
    switch (count) {
    case 16:
        return yy_loadu_256(p);
    case 8:
        return _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<__m128i const*>(p)));
    case 4:
        return _mm256_zextsi128_si256(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(p)));
    case 0:
        return _mm256_setzero_si256();
    default: {
        alignas(32) T temp[chunk] = {};
        std::memcpy(temp, p, static_cast<size_t>(count) * sizeof(T));
        return yy_loadu_256(temp);
    }
    }
}

// Writes the low `count` (0 to 16) samples of `v` to `p`, and nothing else.
template<typename T>
void store_partial(T* p, __m256i v, int count) {
    switch (count) {
    case 16:
        yy_storeu_256(p, v);
        return;
    case 8:
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_castsi256_si128(v));
        return;
    case 4:
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm256_castsi256_si128(v));
        return;
    case 0:
        return;
    default: {
        alignas(32) T temp[chunk];
        yy_storeu_256(temp, v);
        std::memcpy(p, temp, static_cast<size_t>(count) * sizeof(T));
        return;
    }
    }
}

// `v` moved up one sample, the first sample repeated: the left neighbours on a 64 sample
// boundary.
[[nodiscard]] __m256i shift_in_first(__m256i v) {
    __m128i const lo = _mm256_castsi256_si128(v);
    __m128i const hi = _mm256_extracti128_si256(v, 1);
    __m128i const new_lo = _mm_blend_epi16(_mm_slli_si128(lo, 2), lo, 0x01);
    __m128i const new_hi = _mm_alignr_epi8(hi, lo, 14);
    return _mm256_set_m128i(new_hi, new_lo);
}

// Eight 32-bit outputs to 8 16-bit lanes, per 128-bit lane of `lo` and `hi`, in order.
[[nodiscard]] __m256i pack_outputs(__m256i lo, __m256i hi) {
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xD8);
}

enum class Kind : uint8_t {
    Default420,
    Filter121Of420,
    Colocated420,
    Default422,
    Filter121Of422,
    Colocated422,
};

// 4:2:0 and 4:2:2 read two luma rows (`second`, `third`) besides the first; a `Kind` takes the
// ones it needs. `first` is whether this vector starts on a 64 sample boundary.
struct LumaRows {
    Sample const* centre;
    Sample const* above; // 4:2:0 colocated: the row above, or the centre row on a boundary
    Sample const* below; // 4:2:0: the row below
};

// Eight outputs (32-bit lanes) from the `count` luma samples of the vector at `base`.
template<Kind K>
[[nodiscard]] __m256i filter_vector(
    LumaRows const& rows,
    int base,
    int count,
    [[maybe_unused]] bool first
) {
    __m256i const ones = _mm256_set1_epi16(1);
    __m256i const one_two = _mm256_set1_epi32(0x00020001); // 16-bit lanes 1, 2
    __m256i const one_four = _mm256_set1_epi32(0x00040001); // 16-bit lanes 1, 4
    __m256i const low16 = _mm256_set1_epi32(0xFFFF);
    if constexpr (K == Kind::Default420) {
        __m256i const sum = _mm256_add_epi16(
            load_partial(rows.centre + base, count),
            load_partial(rows.below + base, count)
        );
        return _mm256_slli_epi32(_mm256_madd_epi16(sum, ones), 1);
    } else if constexpr (K == Kind::Filter121Of420) {
        __m256i const here = _mm256_add_epi16(
            load_partial(rows.centre + base, count),
            load_partial(rows.below + base, count)
        );
        __m256i const left = first ? shift_in_first(here)
                                   : _mm256_add_epi16(
                                         load_partial(rows.centre + base - 1, count),
                                         load_partial(rows.below + base - 1, count)
                                     );
        return _mm256_add_epi32(_mm256_madd_epi16(left, one_two), _mm256_srli_epi32(here, 16));
    } else if constexpr (K == Kind::Colocated420) {
        __m256i const here = load_partial(rows.centre + base, count);
        __m256i const left =
            first ? shift_in_first(here) : load_partial(rows.centre + base - 1, count);
        __m256i const vertical = _mm256_add_epi32(
            _mm256_and_si256(load_partial(rows.above + base, count), low16),
            _mm256_and_si256(load_partial(rows.below + base, count), low16)
        );
        return _mm256_add_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(left, one_four), _mm256_srli_epi32(here, 16)),
            vertical
        );
    } else if constexpr (K == Kind::Default422) {
        __m256i const here = load_partial(rows.centre + base, count);
        return _mm256_slli_epi32(_mm256_madd_epi16(here, ones), 2);
    } else if constexpr (K == Kind::Filter121Of422) {
        __m256i const here = load_partial(rows.centre + base, count);
        __m256i const left =
            first ? shift_in_first(here) : load_partial(rows.centre + base - 1, count);
        return _mm256_slli_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(left, one_two), _mm256_srli_epi32(here, 16)),
            1
        );
    } else {
        static_assert(K == Kind::Colocated422);
        __m256i const here = load_partial(rows.centre + base, count);
        return _mm256_slli_epi32(_mm256_and_si256(here, low16), 3);
    }
}

// Up to 16 outputs from the luma at column `i0` (a multiple of 32).
template<Kind K>
[[nodiscard]] __m256i filter_chunk(LumaRows const& rows, int i0, int outputs) {
    int const luma = 2 * outputs;
    int const count0 = std::min(luma, chunk);
    bool const boundary = i0 % 64 == 0;
    __m256i const low = filter_vector<K>(rows, i0, count0, boundary);
    if (luma <= chunk) {
        return pack_outputs(low, low);
    }
    __m256i const high = filter_vector<K>(rows, i0 + chunk, luma - chunk, false);
    return pack_outputs(low, high);
}

template<Kind K>
void subsample_420_or_422(ConstPlaneView luma, PlaneView out) {
    constexpr bool is_420 =
        K == Kind::Default420 || K == Kind::Filter121Of420 || K == Kind::Colocated420;
    for (int y = 0; y < out.height; ++y) {
        int const j = is_420 ? 2 * y : y;
        LumaRows rows{};
        rows.centre = luma.data + (j * luma.stride);
        if constexpr (is_420) {
            rows.below = rows.centre + luma.stride;
            rows.above = j % 64 == 0 ? rows.centre : rows.centre - luma.stride;
        }
        Sample* const dst = out.data + (y * out.stride);
        for (int x = 0; x < out.width; x += chunk) {
            int const outputs = std::min(chunk, out.width - x);
            store_partial(dst + x, filter_chunk<K>(rows, 2 * x, outputs), outputs);
        }
    }
}

void subsample_444(ConstPlaneView luma, PlaneView out) {
    for (int y = 0; y < out.height; ++y) {
        Sample const* const src = luma.data + (y * luma.stride);
        Sample* const dst = out.data + (y * out.stride);
        for (int x = 0; x < out.width; x += chunk) {
            int const count = std::min(chunk, out.width - x);
            store_partial(
                dst + x,
                _mm256_slli_epi16(load_partial(src + x, count), cfl_luma_fraction_bits),
                count
            );
        }
    }
}

} // namespace

void subsample_luma(ConstPlaneView luma, PlaneView out_q3, ChromaFormat format, CflFilter filter) {
    switch (format) {
    case ChromaFormat::Yuv420:
        switch (filter) {
        case CflFilter::Default:
            subsample_420_or_422<Kind::Default420>(luma, out_q3);
            break;
        case CflFilter::Filter121:
            subsample_420_or_422<Kind::Filter121Of420>(luma, out_q3);
            break;
        case CflFilter::Colocated:
            subsample_420_or_422<Kind::Colocated420>(luma, out_q3);
            break;
        }
        break;
    case ChromaFormat::Yuv422:
        switch (filter) {
        case CflFilter::Default:
            subsample_420_or_422<Kind::Default422>(luma, out_q3);
            break;
        case CflFilter::Filter121:
            subsample_420_or_422<Kind::Filter121Of422>(luma, out_q3);
            break;
        case CflFilter::Colocated:
            subsample_420_or_422<Kind::Colocated422>(luma, out_q3);
            break;
        }
        break;
    case ChromaFormat::Yuv444:
        subsample_444(luma, out_q3);
        break;
    case ChromaFormat::Yuv400:
        break;
    }
}

void subtract_luma_average(ConstPlaneView src_q3, CflAcView ac, int average_q3) {
    __m256i const average = _mm256_set1_epi16(static_cast<int16_t>(average_q3));
    for (int y = 0; y < src_q3.height; ++y) {
        Sample const* const src = src_q3.data + (y * src_q3.stride);
        int16_t* const dst = ac.data + (y * ac.stride);
        for (int x = 0; x < src_q3.width; x += chunk) {
            int const count = std::min(chunk, src_q3.width - x);
            store_partial(dst + x, _mm256_sub_epi16(load_partial(src + x, count), average), count);
        }
    }
}

namespace {

// Eight of the 16 products alpha * ac in 32-bit lanes, rounded to 11 bits as the scalar kernel
// does: the magnitude is rounded and the sign restored.
[[nodiscard]] __m256i scaled(__m256i product) {
    __m256i const half = _mm256_set1_epi32(1 << ((6 + cfl_add_bits_alpha) - 1));
    __m256i const magnitude = _mm256_srli_epi32(
        _mm256_add_epi32(_mm256_abs_epi32(product), half),
        6 + cfl_add_bits_alpha
    );
    return _mm256_sign_epi32(magnitude, product);
}

} // namespace

void predict_cfl(ConstCflAcView ac, PlaneView dst, int alpha_q3, BitDepth depth) {
    __m256i const alpha = _mm256_set1_epi16(static_cast<int16_t>(alpha_q3));
    __m256i const max = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const zero = _mm256_setzero_si256();
    for (int y = 0; y < dst.height; ++y) {
        int16_t const* const src = ac.data + (y * ac.stride);
        Sample* const out = dst.data + (y * dst.stride);
        for (int x = 0; x < dst.width; x += chunk) {
            int const count = std::min(chunk, dst.width - x);
            __m256i const a = load_partial(src + x, count);
            __m256i const d = load_partial(out + x, count);
            __m256i const low = _mm256_mullo_epi16(a, alpha);
            __m256i const high = _mm256_mulhi_epi16(a, alpha);
            // `unpack` works within each 128-bit lane, `packus` below undoes the order.
            __m256i const sum0 = _mm256_add_epi32(
                scaled(_mm256_unpacklo_epi16(low, high)),
                _mm256_unpacklo_epi16(d, zero)
            );
            __m256i const sum1 = _mm256_add_epi32(
                scaled(_mm256_unpackhi_epi16(low, high)),
                _mm256_unpackhi_epi16(d, zero)
            );
            store_partial(out + x, _mm256_min_epu16(_mm256_packus_epi32(sum0, sum1), max), count);
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
