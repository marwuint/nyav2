// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from svt-av1: Source/Lib/ASM_AVX2/cdef_block_avx2.c (svt_aom_cdef_find_dir_avx2,
// fold_mul_and_sum, hsum4, compute_directions, array_reverse_transpose_8x8,
// svt_cdef_filter_block_8xn_16_avx2, svt_cdef_filter_block_4xn_16_avx2, constrain16)
//
// AVX2 variants of `cdef_find_dir` and `cdef_filter_block` (AV2 spec 7.18); the scalar kernels
// in cdef_block.cpp are their specification. What the port changes:
// - Only the 16-bit paths exist: samples are `Sample` at every bit depth. The 8-bit output
//   paths, the dual direction search (two blocks per call) and the subsampling factor (the
//   encoder never filters every other row) are left out; the table's entry takes one block.
// - The filter is one body per block width with the taps enabled by the filter kind as
//   template parameters, where upstream runs all four tap groups with a strength of zero for
//   a disabled one. AVM's kernels clamp the result to the range of the taps only when both
//   groups are on (`clipping_required`), and upstream always clamps; here a primary-only or a
//   secondary-only filter neither loads nor clamps, as the scalar kernel does. The copy kind
//   copies the rows.
// - The damping shift is computed once per block as a register (upstream builds it in every
//   `constrain16`), and the secondary taps are AV2's {2, 1} for both primary tap sets.
// - The 4-wide rows are loaded as four 64-bit pieces in row order. No access outside the
//   block and its border: the widest load is the block's own width at a tap offset.
// - The direction offsets and taps are local copies of the tables in cdef_block.hpp (an
//   inline variable of a header would otherwise be defined in this file's library).

#include "Common/bit_math.hpp"
#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/cdef_block.hpp"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr auto directions = cdef_directions_padded;
constexpr auto pri_taps_table = cdef_pri_taps;
constexpr auto sec_taps_table = cdef_sec_taps;

/* partial A is a 16-bit vector of the form:
 [x8 x7 x6 x5 x4 x3 x2 x1] and partial b has the form:
 [0  y1 y2 y3 y4 y5 y6 y7].
 This function computes (x1^2+y1^2)*C1 + (x2^2+y2^2)*C2 + ...
 (x7^2+y2^7)*C7 + (x8^2+0^2)*C8 where the C1..C8 constants are in const1
 and const2. */
[[nodiscard]] __m256i fold_mul_and_sum(__m256i partial, __m256i const_var) {
    partial = _mm256_shuffle_epi8(
        partial,
        _mm256_set_epi32(
            0x0f0e0100,
            0x03020504,
            0x07060908,
            0x0b0a0d0c,
            0x0f0e0d0c,
            0x0b0a0908,
            0x07060504,
            0x03020100
        )
    );
    partial = _mm256_permutevar8x32_epi32(partial, _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0));
    partial = _mm256_shuffle_epi8(
        partial,
        _mm256_set_epi32(
            0x0f0e0b0a,
            0x0d0c0908,
            0x07060302,
            0x05040100,
            0x0f0e0b0a,
            0x0d0c0908,
            0x07060302,
            0x05040100
        )
    );
    partial = _mm256_madd_epi16(partial, partial);
    partial = _mm256_mullo_epi32(partial, const_var);
    return partial;
}

[[nodiscard]] __m128i hsum4(__m128i x0, __m128i x1, __m128i x2, __m128i x3) {
    __m128i const t0 = _mm_unpacklo_epi32(x0, x1);
    __m128i const t1 = _mm_unpacklo_epi32(x2, x3);
    __m128i const t2 = _mm_unpackhi_epi32(x0, x1);
    __m128i const t3 = _mm_unpackhi_epi32(x2, x3);
    x0 = _mm_unpacklo_epi64(t0, t1);
    x1 = _mm_unpackhi_epi64(t0, t1);
    x2 = _mm_unpacklo_epi64(t2, t3);
    x3 = _mm_unpackhi_epi64(t2, t3);
    return _mm_add_epi32(_mm_add_epi32(x0, x1), _mm_add_epi32(x2, x3));
}

/* Computes cost for directions 0, 5, 6 and 7. We can call this function again
to compute the remaining directions. */
void compute_directions(__m128i const lines[8], int32_t tmp_cost1[4]) {
    __m128i partial6;
    __m128i tmp;

    __m256i partial4;
    __m256i partial5;
    __m256i partial7;
    __m256i tmp_avx2;
    /* Partial sums for lines 0 and 1. */
    partial4 = yy_setr_m128i(_mm_slli_si128(lines[0], 14), _mm_srli_si128(lines[0], 2));
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[1], 12), _mm_srli_si128(lines[1], 4));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp = _mm_add_epi16(lines[0], lines[1]);
    partial5 = yy_setr_m128i(_mm_slli_si128(tmp, 10), _mm_srli_si128(tmp, 6));
    partial7 = yy_setr_m128i(_mm_slli_si128(tmp, 4), _mm_srli_si128(tmp, 12));
    partial6 = tmp;

    /* Partial sums for lines 2 and 3. */
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[2], 10), _mm_srli_si128(lines[2], 6));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[3], 8), _mm_srli_si128(lines[3], 8));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp = _mm_add_epi16(lines[2], lines[3]);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 8), _mm_srli_si128(tmp, 8));
    partial5 = _mm256_add_epi16(partial5, tmp_avx2);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 6), _mm_srli_si128(tmp, 10));
    partial7 = _mm256_add_epi16(partial7, tmp_avx2);
    partial6 = _mm_add_epi16(partial6, tmp);

    /* Partial sums for lines 4 and 5. */
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[4], 6), _mm_srli_si128(lines[4], 10));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[5], 4), _mm_srli_si128(lines[5], 12));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp = _mm_add_epi16(lines[4], lines[5]);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 6), _mm_srli_si128(tmp, 10));
    partial5 = _mm256_add_epi16(partial5, tmp_avx2);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 8), _mm_srli_si128(tmp, 8));
    partial7 = _mm256_add_epi16(partial7, tmp_avx2);
    partial6 = _mm_add_epi16(partial6, tmp);

    /* Partial sums for lines 6 and 7. */
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(lines[6], 2), _mm_srli_si128(lines[6], 14));
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp_avx2 = _mm256_insertf128_si256(_mm256_setzero_si256(), lines[7], 0x0);
    partial4 = _mm256_add_epi16(partial4, tmp_avx2);
    tmp = _mm_add_epi16(lines[6], lines[7]);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 4), _mm_srli_si128(tmp, 12));
    partial5 = _mm256_add_epi16(partial5, tmp_avx2);
    tmp_avx2 = yy_setr_m128i(_mm_slli_si128(tmp, 10), _mm_srli_si128(tmp, 6));
    partial7 = _mm256_add_epi16(partial7, tmp_avx2);
    partial6 = _mm_add_epi16(partial6, tmp);

    /* Compute costs in terms of partial sums. */
    partial4 = fold_mul_and_sum(partial4, _mm256_set_epi32(105, 120, 140, 168, 210, 280, 420, 840));
    partial7 = fold_mul_and_sum(partial7, _mm256_set_epi32(105, 105, 105, 140, 210, 420, 0, 0));
    partial5 = fold_mul_and_sum(partial5, _mm256_set_epi32(105, 105, 105, 140, 210, 420, 0, 0));
    partial6 = _mm_madd_epi16(partial6, partial6);
    partial6 = _mm_mullo_epi32(partial6, _mm_set1_epi32(105));
    __m128i const a =
        _mm_add_epi32(_mm256_castsi256_si128(partial4), _mm256_extracti128_si256(partial4, 1));
    __m128i const b =
        _mm_add_epi32(_mm256_castsi256_si128(partial5), _mm256_extracti128_si256(partial5, 1));
    __m128i const c =
        _mm_add_epi32(_mm256_castsi256_si128(partial7), _mm256_extracti128_si256(partial7, 1));

    xx_storeu_128(tmp_cost1, hsum4(a, b, partial6, c));
}

/* transpose and reverse the order of the lines -- equivalent to a 90-degree
counter-clockwise rotation of the pixels. */
void array_reverse_transpose_8x8(__m128i const* in, __m128i* res) {
    __m128i const tr0_0 = _mm_unpacklo_epi16(in[0], in[1]);
    __m128i const tr0_1 = _mm_unpacklo_epi16(in[2], in[3]);
    __m128i const tr0_2 = _mm_unpackhi_epi16(in[0], in[1]);
    __m128i const tr0_3 = _mm_unpackhi_epi16(in[2], in[3]);
    __m128i const tr0_4 = _mm_unpacklo_epi16(in[4], in[5]);
    __m128i const tr0_5 = _mm_unpacklo_epi16(in[6], in[7]);
    __m128i const tr0_6 = _mm_unpackhi_epi16(in[4], in[5]);
    __m128i const tr0_7 = _mm_unpackhi_epi16(in[6], in[7]);

    __m128i const tr1_0 = _mm_unpacklo_epi32(tr0_0, tr0_1);
    __m128i const tr1_1 = _mm_unpacklo_epi32(tr0_4, tr0_5);
    __m128i const tr1_2 = _mm_unpackhi_epi32(tr0_0, tr0_1);
    __m128i const tr1_3 = _mm_unpackhi_epi32(tr0_4, tr0_5);
    __m128i const tr1_4 = _mm_unpacklo_epi32(tr0_2, tr0_3);
    __m128i const tr1_5 = _mm_unpacklo_epi32(tr0_6, tr0_7);
    __m128i const tr1_6 = _mm_unpackhi_epi32(tr0_2, tr0_3);
    __m128i const tr1_7 = _mm_unpackhi_epi32(tr0_6, tr0_7);

    res[7] = _mm_unpacklo_epi64(tr1_0, tr1_1);
    res[6] = _mm_unpackhi_epi64(tr1_0, tr1_1);
    res[5] = _mm_unpacklo_epi64(tr1_2, tr1_3);
    res[4] = _mm_unpackhi_epi64(tr1_2, tr1_3);
    res[3] = _mm_unpacklo_epi64(tr1_4, tr1_5);
    res[2] = _mm_unpackhi_epi64(tr1_4, tr1_5);
    res[1] = _mm_unpacklo_epi64(tr1_6, tr1_7);
    res[0] = _mm_unpackhi_epi64(tr1_6, tr1_7);
}

// sign(a-b) * min(abs(a-b), max(0, threshold - (abs(a-b) >> adjdamp)))
[[nodiscard]] __m256i constrain16(__m256i in0, __m256i in1, __m256i threshold, __m128i adjdamp) {
    __m256i const diff = _mm256_sub_epi16(in0, in1);
    __m256i const sign = _mm256_srai_epi16(diff, 15);
    __m256i const a = _mm256_abs_epi16(diff);
    __m256i const l = _mm256_srl_epi16(a, adjdamp);
    __m256i const s = _mm256_subs_epu16(threshold, l);
    __m256i const m = _mm256_min_epi16(a, s);
    __m256i const d = _mm256_add_epi16(sign, m);
    return _mm256_xor_si256(d, sign);
}

// The shift of `constrain`: damping less the position of the threshold's top bit. A zero
// threshold constrains everything to zero whatever the shift.
[[nodiscard]] __m128i damping_shift(int strength, int damping) {
    if (strength == 0) {
        return _mm_setzero_si128();
    }
    int const shift = damping - (std::bit_width(static_cast<unsigned>(strength)) - 1);
    return _mm_cvtsi32_si128(shift < 0 ? 0 : shift);
}

// Two rows of 8 samples, or four rows of 4, in the lanes of one register.
template<int Width>
[[nodiscard]] __m256i load_rows(Sample const* src, ptrdiff_t stride) {
    if constexpr (Width == 8) {
        return yy_loadu2_128(src + stride, src);
    } else {
        __m128i const top = xx_loadh_64(src + stride, xx_loadl_64(src));
        __m128i const bottom = xx_loadh_64(src + (3 * stride), xx_loadl_64(src + (2 * stride)));
        return yy_set_m128i(bottom, top);
    }
}

template<int Width>
void store_rows(Sample* dst, ptrdiff_t stride, __m256i rows) {
    if constexpr (Width == 8) {
        yy_storeu2_128(dst + stride, dst, rows);
    } else {
        __m128i const top = _mm256_castsi256_si128(rows);
        __m128i const bottom = _mm256_extracti128_si256(rows, 1);
        xx_storel_64(dst, top);
        xx_storeh_64(dst + stride, top);
        xx_storel_64(dst + (2 * stride), bottom);
        xx_storeh_64(dst + (3 * stride), bottom);
    }
}

// max ignores CDEF_VERY_LARGE (samples outside the frame), min does not.
void track_range(__m256i p, __m256i large, __m256i* max, __m256i* min) {
    *max = _mm256_max_epi16(*max, _mm256_andnot_si256(_mm256_cmpeq_epi16(p, large), p));
    *min = _mm256_min_epi16(*min, p);
}

// One block of `Width` columns. `Pri` and `Sec` are the tap groups the filter kind enables;
// the result is clamped to the range of the taps when both are.
template<int Width, bool Pri, bool Sec>
void filter_block_16(PlaneView dst, ConstPlaneView in, CdefFilterParams const& params) {
    constexpr int rows_per_pass = Width == 8 ? 2 : 4;
    constexpr bool clip = Pri && Sec;
    auto const offsets = [](int dir) {
        return directions[static_cast<size_t>(dir) + 2U];
    };
    int const coeff_shift = bit_count(params.depth) - 8;
    std::array<int, 2> const po = offsets(params.dir);
    std::array<int, 2> const s1 = offsets(params.dir + 2);
    std::array<int, 2> const s2 = offsets(params.dir - 2);
    std::array<int, 2> const& pri_taps =
        pri_taps_table[static_cast<size_t>((params.pri_strength >> coeff_shift) & 1)];
    __m256i const large = _mm256_set1_epi16(static_cast<int16_t>(cdef_very_large));
    __m256i const pri_strength = _mm256_set1_epi16(static_cast<int16_t>(params.pri_strength));
    __m256i const sec_strength = _mm256_set1_epi16(static_cast<int16_t>(params.sec_strength));
    __m128i const pri_shift = damping_shift(params.pri_strength, params.pri_damping);
    __m128i const sec_shift = damping_shift(params.sec_strength, params.sec_damping);
    ptrdiff_t const stride = in.stride;

    for (int i = 0; i < in.height; i += rows_per_pass) {
        Sample const* const src = in.data + (i * stride);
        __m256i const row = load_rows<Width>(src, stride);
        __m256i sum = _mm256_setzero_si256();
        __m256i max = row; // NOLINT(misc-const-correctness): clip only
        __m256i min = row; // NOLINT(misc-const-correctness): clip only

        if constexpr (Pri) {
            for (size_t k = 0; k < 2; ++k) {
                __m256i const p0 = load_rows<Width>(src + po[k], stride);
                __m256i const p1 = load_rows<Width>(src - po[k], stride);
                if constexpr (clip) {
                    track_range(p0, large, &max, &min);
                    track_range(p1, large, &max, &min);
                }
                __m256i const q0 = constrain16(p0, row, pri_strength, pri_shift);
                __m256i const q1 = constrain16(p1, row, pri_strength, pri_shift);
                // sum += pri_taps * (p0 + p1)
                sum = _mm256_add_epi16(
                    sum,
                    _mm256_mullo_epi16(
                        _mm256_set1_epi16(static_cast<int16_t>(pri_taps[k])),
                        _mm256_add_epi16(q0, q1)
                    )
                );
            }
        }
        if constexpr (Sec) {
            for (size_t k = 0; k < 2; ++k) {
                __m256i const p0 = load_rows<Width>(src + s1[k], stride);
                __m256i const p1 = load_rows<Width>(src - s1[k], stride);
                __m256i const p2 = load_rows<Width>(src + s2[k], stride);
                __m256i const p3 = load_rows<Width>(src - s2[k], stride);
                if constexpr (clip) {
                    track_range(p0, large, &max, &min);
                    track_range(p1, large, &max, &min);
                    track_range(p2, large, &max, &min);
                    track_range(p3, large, &max, &min);
                }
                __m256i const q0 = constrain16(p0, row, sec_strength, sec_shift);
                __m256i const q1 = constrain16(p1, row, sec_strength, sec_shift);
                __m256i const q2 = constrain16(p2, row, sec_strength, sec_shift);
                __m256i const q3 = constrain16(p3, row, sec_strength, sec_shift);
                // sum += sec_taps * (p0 + p1 + p2 + p3)
                sum = _mm256_add_epi16(
                    sum,
                    _mm256_mullo_epi16(
                        _mm256_set1_epi16(static_cast<int16_t>(sec_taps_table[k])),
                        _mm256_add_epi16(_mm256_add_epi16(q0, q1), _mm256_add_epi16(q2, q3))
                    )
                );
            }
        }

        // res = row + ((sum - (sum < 0) + 8) >> 4)
        sum = _mm256_add_epi16(sum, _mm256_cmpgt_epi16(_mm256_setzero_si256(), sum));
        __m256i res = _mm256_add_epi16(sum, _mm256_set1_epi16(8));
        res = _mm256_srai_epi16(res, 4);
        res = _mm256_add_epi16(row, res);
        if constexpr (clip) {
            res = _mm256_min_epi16(_mm256_max_epi16(res, min), max);
        }
        store_rows<Width>(dst.data + (i * dst.stride), dst.stride, res);
    }
}

template<bool Pri, bool Sec>
void filter_block_of_width(PlaneView dst, ConstPlaneView in, CdefFilterParams const& params) {
    if (in.width == 8) {
        filter_block_16<8, Pri, Sec>(dst, in, params);
    } else {
        filter_block_16<4, Pri, Sec>(dst, in, params);
    }
}

} // namespace

CdefDirection cdef_find_dir(ConstPlaneView const block, BitDepth const depth) {
    int32_t cost[8];
    int32_t best_cost = 0;
    int best_dir = 0;
    __m128i lines[8];
    __m128i const const_128 = _mm_set1_epi16(128);
    __m128i const shift = _mm_cvtsi32_si128(bit_count(depth) - 8);
    for (int i = 0; i < 8; i++) {
        lines[i] = xx_loadu_128(block.data + (i * block.stride));
        lines[i] = _mm_sub_epi16(_mm_sra_epi16(lines[i], shift), const_128);
    }

    /* Compute "mostly vertical" directions. */
    compute_directions(lines, cost + 4);

    array_reverse_transpose_8x8(lines, lines);

    /* Compute "mostly horizontal" directions. */
    compute_directions(lines, cost);

    for (int i = 0; i < 8; i++) {
        if (cost[i] > best_cost) {
            best_cost = cost[i];
            best_dir = i;
        }
    }

    /* Difference between the optimal variance and the variance along the
    orthogonal direction. Again, the sum(x^2) terms cancel out. */
    int32_t var = best_cost - cost[(best_dir + 4) & 7];
    /* We'd normally divide by 840, but dividing by 1024 is close enough
    for what we're going to do with this. */
    var >>= 10;
    return {.dir = best_dir, .var = var};
}

void cdef_filter_block(
    CdefFilterKind const kind,
    PlaneView const dst,
    ConstPlaneView const in,
    CdefFilterParams const& params
) {
    switch (kind) {
    case CdefFilterKind::PrimaryAndSecondary:
        filter_block_of_width<true, true>(dst, in, params);
        break;
    case CdefFilterKind::PrimaryOnly:
        filter_block_of_width<true, false>(dst, in, params);
        break;
    case CdefFilterKind::SecondaryOnly:
        filter_block_of_width<false, true>(dst, in, params);
        break;
    case CdefFilterKind::Copy:
        for (int y = 0; y < in.height; ++y) {
            std::memcpy(
                dst.data + (y * dst.stride),
                in.data + (y * in.stride),
                static_cast<size_t>(in.width) * sizeof(Sample)
            );
        }
        break;
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
