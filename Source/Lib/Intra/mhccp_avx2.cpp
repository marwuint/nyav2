// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// AVX2 variant of `predict_mhccp`; the scalar kernel in cfl.cpp is its specification (AVM:
// mhccp_predict_hv_hbd, which has no x86 version).
//
// Written from scratch. The prediction of a sample is the sum of three `mul_fixed32_adapt`
// products with the parameters: the sample or its neighbour above or to the left, the rounded
// square of the sample, and the mid value of the bit depth. The third is the same for every
// sample, so it is formed once, with the scalar function. The other two run eight samples at a
// time in 32-bit lanes:
// - Where the parameter has at most 17 bits, `mul_fixed32_adapt` drops no operand bits (the
//   other operand has at most 12) and is `(|p * v| + 2^15) >> 16` with the sign of the product:
//   a `mullo`, an `abs`, an add, a shift and a `sign`.
// - A wider parameter takes the general form, where the number of bits the operands lose, and
//   with it the shift, differ by lane with the bit width of the sample term. The width comes
//   from the exponent of the converted float (exact for the 24 bits of a term) and the shifts
//   are the AVX2 per-lane ones (`srav`, `srlv`, `sllv`).
// The samples of the reference are at most the maximum of the bit depth, as the filtered luma
// of a picture is: the arithmetic above relies on that, where the scalar kernel does not.
// A row is read and written exactly (the reference array's last row is its end), with the
// 4 and 8 sample tails loaded and stored at their size and the others through a temporary.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/cfl.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int mhccp2_lanes = 8;

// Parameters of at most this many bits (magnitude, `| 1`) take the form without lost bits.
constexpr int mhccp2_plain_bits = 17;

// mul_fixed32_adapt's budget for the bits of the two operands, and the shift (MHCCP_BITS) the
// predictor passes.
constexpr int mhccp2_product_bits = 29;
constexpr int mhccp2_fraction_bits = 16;

// The `count` (0 to 8) samples at `p` widened to 32 bits in the low lanes, the rest zero. Loads
// exactly `count`.
[[nodiscard]] __m256i mhccp2_load(uint16_t const* p, int count) {
    switch (count) {
    case 8:
        return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<__m128i const*>(p)));
    case 4:
        return _mm256_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(p)));
    default: {
        alignas(16) uint16_t temp[mhccp2_lanes] = {};
        std::memcpy(temp, p, static_cast<size_t>(count) * sizeof(uint16_t));
        return _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<__m128i const*>(temp)));
    }
    }
}

// The low `count` (0 to 8) lanes of `v` (0 to 65535) to `p`, and nothing else.
void mhccp2_store(Sample* p, __m256i v, int count) {
    __m128i const packed =
        _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    switch (count) {
    case 8:
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), packed);
        return;
    case 4:
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), packed);
        return;
    default: {
        alignas(16) Sample temp[mhccp2_lanes];
        _mm_store_si128(reinterpret_cast<__m128i*>(temp), packed);
        std::memcpy(p, temp, static_cast<size_t>(count) * sizeof(Sample));
        return;
    }
    }
}

// Bits of the magnitude of `a`, zero counting as one: the scalar `bits` of mul_fixed32_adapt.
[[nodiscard]] int mhccp2_bits(int32_t a) {
    return std::bit_width(static_cast<uint32_t>(a < 0 ? -a : a) | 1U);
}

// The same for each lane of `v` (0 to 2^24 - 1): the float's exponent is the position of the
// top bit.
[[nodiscard]] __m256i mhccp2_lane_bits(__m256i v) {
    __m256 const as_float = _mm256_cvtepi32_ps(_mm256_or_si256(v, _mm256_set1_epi32(1)));
    return _mm256_sub_epi32(
        _mm256_srli_epi32(_mm256_castps_si256(as_float), 23),
        _mm256_set1_epi32(126)
    );
}

// mul_fixed32_adapt(parameter, v, 16) in each lane, for `v` of 0 to 4095 and the parameter of
// `parameter_bits` bits: the plain form for a narrow parameter, the general one otherwise.
template<bool General>
[[nodiscard]] __m256i mhccp2_multiply(int32_t parameter, int parameter_bits, __m256i v) {
    __m256i const a = _mm256_set1_epi32(parameter);
    if constexpr (!General) {
        __m256i const product = _mm256_mullo_epi32(a, v);
        return _mm256_sign_epi32(
            _mm256_srli_epi32(
                _mm256_add_epi32(
                    _mm256_abs_epi32(product),
                    _mm256_set1_epi32(1 << (mhccp2_fraction_bits - 1))
                ),
                mhccp2_fraction_bits
            ),
            product
        );
    } else {
        __m256i const need = _mm256_max_epi32(
            _mm256_setzero_si256(),
            _mm256_add_epi32(
                mhccp2_lane_bits(v),
                _mm256_set1_epi32(parameter_bits - mhccp2_product_bits)
            )
        );
        __m256i const drop_a = _mm256_srli_epi32(need, 1);
        __m256i const drop_b = _mm256_sub_epi32(need, drop_a);
        __m256i const product =
            _mm256_mullo_epi32(_mm256_srav_epi32(a, drop_a), _mm256_srlv_epi32(v, drop_b));
        __m256i const shift = _mm256_sub_epi32(_mm256_set1_epi32(mhccp2_fraction_bits), need);
        __m256i const bias =
            _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_sub_epi32(shift, _mm256_set1_epi32(1)));
        return _mm256_sign_epi32(
            _mm256_srlv_epi32(_mm256_add_epi32(_mm256_abs_epi32(product), bias), shift),
            product
        );
    }
}

// The first term's samples of a step of row `y` at column `x`: the sample (`a`), the one above or
// the one to its left, clamped to the array.
template<int Direction>
[[nodiscard]] __m256i mhccp2_first(MhccpReference const& r, int y, int x, int count, __m256i a) {
    if constexpr (Direction == 0) {
        return a;
    } else if constexpr (Direction == 1) {
        return mhccp2_load(r.luma[static_cast<size_t>(std::max(0, y - 1))].data() + x, count);
    } else {
        if (x > 0) {
            return mhccp2_load(r.luma[static_cast<size_t>(y)].data() + x - 1, count);
        }
        // The first column has no left neighbour: the lanes move up one, the first repeated.
        return _mm256_permutevar8x32_epi32(a, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
    }
}

template<int Direction, bool GeneralFirst, bool GeneralSquare>
void mhccp2_predict(
    MhccpReference const& r,
    MhccpParameters const& parameters,
    PlaneView dst,
    BitDepth depth
) {
    int const depth_bits = static_cast<int>(depth);
    int const bits_first = mhccp2_bits(parameters[0]);
    int const bits_square = mhccp2_bits(parameters[1]);
    __m256i const bias_term = _mm256_set1_epi32(
        mul_fixed32_adapt(parameters[2], pow2(depth_bits - 1), mhccp2_fraction_bits)
    );
    __m256i const square_round = _mm256_set1_epi32(pow2(depth_bits) / 2);
    __m128i const square_shift = _mm_cvtsi32_si128(depth_bits);
    __m256i const max_value = _mm256_set1_epi32(max_sample(depth));
    for (int i = 0; i < dst.height; ++i) {
        int const y = r.above + i;
        Sample* const out = dst.row(i).data();
        for (int j = 0; j < dst.width; j += mhccp2_lanes) {
            int const count = std::min(mhccp2_lanes, dst.width - j);
            int const x = r.left + j;
            __m256i const a = mhccp2_load(r.luma[static_cast<size_t>(y)].data() + x, count);
            __m256i const square = _mm256_srl_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(a, a), square_round),
                square_shift
            );
            __m256i const first = mhccp2_first<Direction>(r, y, x, count, a);
            __m256i const sum = _mm256_add_epi32(
                _mm256_add_epi32(
                    mhccp2_multiply<GeneralFirst>(parameters[0], bits_first, first),
                    mhccp2_multiply<GeneralSquare>(parameters[1], bits_square, square)
                ),
                bias_term
            );
            mhccp2_store(
                out + j,
                _mm256_min_epi32(_mm256_max_epi32(sum, _mm256_setzero_si256()), max_value),
                count
            );
        }
    }
}

template<int Direction>
void mhccp2_dispatch(
    MhccpReference const& r,
    MhccpParameters const& parameters,
    PlaneView dst,
    BitDepth depth
) {
    bool const wide_first = mhccp2_bits(parameters[0]) > mhccp2_plain_bits;
    bool const wide_square = mhccp2_bits(parameters[1]) > mhccp2_plain_bits;
    if (wide_first) {
        if (wide_square) {
            mhccp2_predict<Direction, true, true>(r, parameters, dst, depth);
        } else {
            mhccp2_predict<Direction, true, false>(r, parameters, dst, depth);
        }
    } else if (wide_square) {
        mhccp2_predict<Direction, false, true>(r, parameters, dst, depth);
    } else {
        mhccp2_predict<Direction, false, false>(r, parameters, dst, depth);
    }
}

} // namespace

void predict_mhccp(
    MhccpReference const& reference,
    MhccpParameters const& parameters,
    int direction,
    PlaneView dst,
    BitDepth depth
) {
    switch (direction) {
    case 0:
        mhccp2_dispatch<0>(reference, parameters, dst, depth);
        return;
    case 1:
        mhccp2_dispatch<1>(reference, parameters, dst, depth);
        return;
    default:
        mhccp2_dispatch<2>(reference, parameters, dst, depth);
        return;
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
