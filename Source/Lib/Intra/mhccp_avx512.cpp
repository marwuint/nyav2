// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// AVX-512 variant of `predict_mhccp`, widening mhccp_avx2.cpp (which has the method); the
// scalar kernel in cfl.cpp is its specification. Written from scratch, as the AVX2 variant is.
// What the widening changes:
// - Sixteen samples a step (eight in AVX2), the last of a row under a mask: a masked load of
//   16-bit samples widened with `cvtepu16`, and a masked store of the narrowed result
//   (`cvtepi32_epi16`, after the clamp), so a row is read and written exactly with no temporary.
// - The bit width of a lane in the general form of `mul_fixed32_adapt` is `lzcnt` (AVX-512CD),
//   where AVX2 reads a float's exponent, and the sign is restored with a mask subtract (there
//   is no `sign_epi32`).
// - A block narrower than 16 samples runs the AVX2 variant: a step of eight lanes wastes less.
// The reference's samples are at most the bit depth's maximum, as in the AVX2 variant.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/cfl.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int mhccp512_lanes = 16;

// Parameters of at most this many bits (magnitude, `| 1`) take the form without lost bits.
constexpr int mhccp512_plain_bits = 17;

// mul_fixed32_adapt's budget for the bits of the two operands, and the shift (MHCCP_BITS) the
// predictor passes.
constexpr int mhccp512_product_bits = 29;
constexpr int mhccp512_fraction_bits = 16;

// Bits of the magnitude of `a`, zero counting as one: the scalar `bits` of mul_fixed32_adapt.
[[nodiscard]] int mhccp512_bits(int32_t a) {
    return std::bit_width(static_cast<uint32_t>(a < 0 ? -a : a) | 1U);
}

// `magnitude` with the sign of `product` (zero stays zero as the magnitude is).
[[nodiscard]] __m512i mhccp512_with_sign(__m512i magnitude, __m512i product) {
    return _mm512_mask_sub_epi32(
        magnitude,
        _mm512_movepi32_mask(product),
        _mm512_setzero_si512(),
        magnitude
    );
}

// mul_fixed32_adapt(parameter, v, 16) in each lane, for `v` of 0 to 4095 and the parameter of
// `parameter_bits` bits: the plain form for a narrow parameter, the general one otherwise.
template<bool General>
[[nodiscard]] __m512i mhccp512_multiply(int32_t parameter, int parameter_bits, __m512i v) {
    __m512i const a = _mm512_set1_epi32(parameter);
    if constexpr (!General) {
        __m512i const product = _mm512_mullo_epi32(a, v);
        return mhccp512_with_sign(
            _mm512_srli_epi32(
                _mm512_add_epi32(
                    _mm512_abs_epi32(product),
                    _mm512_set1_epi32(1 << (mhccp512_fraction_bits - 1))
                ),
                mhccp512_fraction_bits
            ),
            product
        );
    } else {
        __m512i const v_bits = _mm512_sub_epi32(
            _mm512_set1_epi32(32),
            _mm512_lzcnt_epi32(_mm512_or_si512(v, _mm512_set1_epi32(1)))
        );
        __m512i const need = _mm512_max_epi32(
            _mm512_setzero_si512(),
            _mm512_add_epi32(v_bits, _mm512_set1_epi32(parameter_bits - mhccp512_product_bits))
        );
        __m512i const drop_a = _mm512_srli_epi32(need, 1);
        __m512i const drop_b = _mm512_sub_epi32(need, drop_a);
        __m512i const product =
            _mm512_mullo_epi32(_mm512_srav_epi32(a, drop_a), _mm512_srlv_epi32(v, drop_b));
        __m512i const shift = _mm512_sub_epi32(_mm512_set1_epi32(mhccp512_fraction_bits), need);
        __m512i const bias =
            _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_sub_epi32(shift, _mm512_set1_epi32(1)));
        return mhccp512_with_sign(
            _mm512_srlv_epi32(_mm512_add_epi32(_mm512_abs_epi32(product), bias), shift),
            product
        );
    }
}

// The `count` (0 to 16) samples at `p` widened to 32 bits, the rest zero; reads exactly `count`.
[[nodiscard]] __m512i mhccp512_load(uint16_t const* p, __mmask16 mask) {
    return _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, p));
}

// The first term's samples of a step of row `y` at column `x`: the sample (`a`), the one above or
// the one to its left, clamped to the array.
template<int Direction>
[[nodiscard]] __m512i mhccp512_first(
    MhccpReference const& r,
    int y,
    int x,
    __mmask16 mask,
    __m512i a
) {
    if constexpr (Direction == 0) {
        return a;
    } else if constexpr (Direction == 1) {
        return mhccp512_load(r.luma[static_cast<size_t>(std::max(0, y - 1))].data() + x, mask);
    } else {
        if (x > 0) {
            return mhccp512_load(r.luma[static_cast<size_t>(y)].data() + x - 1, mask);
        }
        // The first column has no left neighbour: the lanes move up one, the first repeated.
        return _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
            a
        );
    }
}

template<int Direction, bool GeneralFirst, bool GeneralSquare>
void mhccp512_predict(
    MhccpReference const& r,
    MhccpParameters const& parameters,
    PlaneView dst,
    BitDepth depth
) {
    int const depth_bits = static_cast<int>(depth);
    int const bits_first = mhccp512_bits(parameters[0]);
    int const bits_square = mhccp512_bits(parameters[1]);
    __m512i const bias_term = _mm512_set1_epi32(
        mul_fixed32_adapt(parameters[2], pow2(depth_bits - 1), mhccp512_fraction_bits)
    );
    __m512i const square_round = _mm512_set1_epi32(pow2(depth_bits) / 2);
    __m128i const square_shift = _mm_cvtsi32_si128(depth_bits);
    __m512i const max_value = _mm512_set1_epi32(max_sample(depth));
    for (int i = 0; i < dst.height; ++i) {
        int const y = r.above + i;
        Sample* const out = dst.row(i).data();
        for (int j = 0; j < dst.width; j += mhccp512_lanes) {
            __mmask16 const mask =
                lanes_mask_32(static_cast<size_t>(std::min(mhccp512_lanes, dst.width - j)));
            int const x = r.left + j;
            __m512i const a = mhccp512_load(r.luma[static_cast<size_t>(y)].data() + x, mask);
            __m512i const square = _mm512_srl_epi32(
                _mm512_add_epi32(_mm512_mullo_epi32(a, a), square_round),
                square_shift
            );
            __m512i const first = mhccp512_first<Direction>(r, y, x, mask, a);
            __m512i const sum = _mm512_add_epi32(
                _mm512_add_epi32(
                    mhccp512_multiply<GeneralFirst>(parameters[0], bits_first, first),
                    mhccp512_multiply<GeneralSquare>(parameters[1], bits_square, square)
                ),
                bias_term
            );
            _mm256_mask_storeu_epi16(
                out + j,
                mask,
                _mm512_cvtepi32_epi16(
                    _mm512_min_epi32(_mm512_max_epi32(sum, _mm512_setzero_si512()), max_value)
                )
            );
        }
    }
}

template<int Direction>
void mhccp512_dispatch(
    MhccpReference const& r,
    MhccpParameters const& parameters,
    PlaneView dst,
    BitDepth depth
) {
    bool const wide_first = mhccp512_bits(parameters[0]) > mhccp512_plain_bits;
    bool const wide_square = mhccp512_bits(parameters[1]) > mhccp512_plain_bits;
    if (wide_first) {
        if (wide_square) {
            mhccp512_predict<Direction, true, true>(r, parameters, dst, depth);
        } else {
            mhccp512_predict<Direction, true, false>(r, parameters, dst, depth);
        }
    } else if (wide_square) {
        mhccp512_predict<Direction, false, true>(r, parameters, dst, depth);
    } else {
        mhccp512_predict<Direction, false, false>(r, parameters, dst, depth);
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
    if (dst.width < mhccp512_lanes) {
        avx2::predict_mhccp(reference, parameters, direction, dst, depth);
        return;
    }
    switch (direction) {
    case 0:
        mhccp512_dispatch<0>(reference, parameters, dst, depth);
        return;
    case 1:
        mhccp512_dispatch<1>(reference, parameters, dst, depth);
        return;
    default:
        mhccp512_dispatch<2>(reference, parameters, dst, depth);
        return;
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
