// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2026, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_intra_pred_avx2.c (dc_sum_16, dc_sum_32,
// dc_sum_64, dc_common_predictor_16xh_kernel, dc_common_predictor_32xh_kernel,
// dc_common_predictor_64xh_kernel, dc_128_predictor_*, dc_left_predictor_*, dc_top_predictor_*,
// dc_predictor_*, h_pred_*, v_pred_*), Source/Lib/ASM_SSE2/highbd_intrapred_sse2.h (dc_sum_4,
// dc_sum_8, dc_sum_4x32bit), Source/Lib/ASM_SSE4_1/highbd_paeth_predictor_sse4_1.c
// (paeth_row_sse4_1)
// Derived from avm: avm_dsp/intrapred.c (highbd_dc_predictor_rect: the reciprocal of the
// block's perimeter)
//
// AVX2 variants of the ten non-directional intra predictors; the scalar kernels in
// intra_predictors.cpp are their specification. What the port changes:
// - One routine per kernel instead of one per block size: upstream's sixteen wrappers per
//   predictor (`..._16x4_avx2` to `..._64x64_avx2`) differ in the height they pass to one row
//   routine, so the kernel switches on the width and loops over the rows. Widths 4 and 8, which
//   upstream's AVX2 file leaves to its SSE2 one, take the same routine with 64 and 128-bit
//   rows.
// - The edge sums are `madd`s into 32 bits, in place of upstream's 16-bit sums that are widened
//   late: a 4x64 block's perimeter of 12-bit samples overflows 16 bits before the widening
//   (upstream's dc_sum_4_16 and the like are the cases that fit).
// - DC of a rectangular block multiplies by the reciprocal of the perimeter, as AVM's
//   highbd_dc_predictor_rect does and as the scalar kernel does, instead of upstream's AV1
//   rounding division by shifts; the reciprocals of the 11 perimeters AV2 has are a table built
//   at compile time (a `div_lut` read at run time would give this file a global symbol).
// - Paeth is upstream's 128-bit select (`paeth_row_sse4_1`) widened to 256 bits, with its row
//   loop over the width in 16 samples, 8 and 4.
// - Smooth, smooth V and smooth H are from scratch: AV2's smooth (AVM intrapred.c, no
//   `sm_weight_arrays`) is not AV1's, so SVT-AV1's `smooth_pred_*` do not apply. Each stage
//   of the scalar kernel's rounding is a `madd` of (difference, 1) with (weight, rounding
//   constant), then a shift, so a prediction of any bit depth fits 16-bit lanes at the end of
//   every stage.
// - No access outside the edges and the view: a 4-wide row is loaded and stored with 64 bits.

#include "Common/divisor.hpp"
#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/intra_predictors.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

// The first sample of an edge: index 0, as AVM's `above` and `left` pointers.
[[nodiscard]] Sample const* origin(ConstIntraEdge edge) {
    return edge.data + edge.lead;
}

// ---- DC

// Upstream's dc_sum_4x32bit: the four 32-bit lanes of `src` added.
[[nodiscard]] uint32_t dc_sum_4x32bit(__m128i src) {
    __m128i sum_hi = _mm_srli_si128(src, 8);
    __m128i const sum = _mm_add_epi32(src, sum_hi);
    sum_hi = _mm_srli_si128(sum, 4);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_add_epi32(sum, sum_hi)));
}

[[nodiscard]] __m128i dc_widen_8(__m128i src) {
    return _mm_madd_epi16(src, _mm_set1_epi16(1));
}

[[nodiscard]] uint32_t dc_sum_4(Sample const* src) {
    return dc_sum_4x32bit(dc_widen_8(xx_loadl_64(src)));
}

[[nodiscard]] uint32_t dc_sum_8(Sample const* src) {
    return dc_sum_4x32bit(dc_widen_8(xx_loadu_128(src)));
}

[[nodiscard]] uint32_t dc_sum_large(__m256i src) {
    __m256i const widened = _mm256_madd_epi16(src, _mm256_set1_epi16(1));
    return dc_sum_4x32bit(
        _mm_add_epi32(_mm256_castsi256_si128(widened), _mm256_extracti128_si256(widened, 1))
    );
}

[[nodiscard]] uint32_t dc_sum_16(Sample const* src) {
    return dc_sum_large(yy_loadu_256(src));
}

[[nodiscard]] uint32_t dc_sum_32(Sample const* src) {
    __m256i const ones = _mm256_set1_epi16(1);
    __m256i const sum = _mm256_add_epi32(
        _mm256_madd_epi16(yy_loadu_256(src + 0x00), ones),
        _mm256_madd_epi16(yy_loadu_256(src + 0x10), ones)
    );
    return dc_sum_4x32bit(
        _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1))
    );
}

[[nodiscard]] uint32_t dc_sum_64(Sample const* src) {
    return dc_sum_32(src) + dc_sum_32(src + 0x20);
}

// The sum of the first `n` samples of an edge, n one of 4, 8, 16, 32 and 64.
[[nodiscard]] uint32_t dc_sum(Sample const* src, int n) {
    switch (n) {
    case 4:
        return dc_sum_4(src);
    case 8:
        return dc_sum_8(src);
    case 16:
        return dc_sum_16(src);
    case 32:
        return dc_sum_32(src);
    default:
        return dc_sum_64(src);
    }
}

// The reciprocal of a perimeter, as `highbd_dc_predictor_rect` computes it.
struct Reciprocal {
    uint16_t scale = 0;
    uint16_t rounding = 0;
    uint8_t shift = 0;
};

constexpr int max_perimeter = 128;

constexpr std::array<Reciprocal, max_perimeter + 1> reciprocals = [] {
    std::array<Reciprocal, max_perimeter + 1> table{};
    for (int d = 1; d <= max_perimeter; ++d) {
        int shift = 0;
        auto const scale =
            static_cast<uint16_t>(detail::resolve_divisor_32(static_cast<uint32_t>(d), shift));
        table[static_cast<size_t>(d)] = {
            .scale = scale,
            .rounding = static_cast<uint16_t>((1U << static_cast<unsigned>(shift)) / 2U),
            .shift = static_cast<uint8_t>(shift),
        };
    }
    return table;
}();

[[nodiscard]] __m256i broadcast_sample(uint32_t value) {
    return _mm256_set1_epi16(static_cast<int16_t>(value));
}

// Stores `value` to every sample of `dst`: upstream's dc_common_predictor_{16,32,64}xh_kernel,
// and the 4 and 8-wide rows of its SSE2 file.
template<int W>
void fill_rows(PlaneView dst, __m256i value) {
    Sample* row = dst.data;
    for (int r = 0; r < dst.height; ++r, row += dst.stride) {
        if constexpr (W == 4) {
            xx_storel_64(row, _mm256_castsi256_si128(value));
        } else if constexpr (W == 8) {
            xx_storeu_128(row, _mm256_castsi256_si128(value));
        } else {
            for (int c = 0; c < W; c += 16) {
                yy_storeu_256(row + c, value);
            }
        }
    }
}

void fill_block(PlaneView dst, uint32_t value) {
    __m256i const v = broadcast_sample(value);
    switch (dst.width) {
    case 4:
        fill_rows<4>(dst, v);
        break;
    case 8:
        fill_rows<8>(dst, v);
        break;
    case 16:
        fill_rows<16>(dst, v);
        break;
    case 32:
        fill_rows<32>(dst, v);
        break;
    default:
        fill_rows<64>(dst, v);
        break;
    }
}

// ---- Vertical and horizontal

// Upstream's v_pred_{16,32,64}: the row above, copied to every row.
template<int W>
void v_pred(PlaneView dst, Sample const* above) {
    if constexpr (W == 4) {
        __m128i const row = xx_loadl_64(above);
        for (int r = 0; r < dst.height; ++r) {
            xx_storel_64(dst.data + (r * dst.stride), row);
        }
    } else if constexpr (W == 8) {
        __m128i const row = xx_loadu_128(above);
        for (int r = 0; r < dst.height; ++r) {
            xx_storeu_128(dst.data + (r * dst.stride), row);
        }
    } else {
        __m256i row[static_cast<size_t>(W / 16)];
        for (int c = 0; c < W / 16; ++c) {
            row[c] = yy_loadu_256(above + (static_cast<ptrdiff_t>(c) * 16));
        }
        for (int r = 0; r < dst.height; ++r) {
            for (int c = 0; c < W / 16; ++c) {
                yy_storeu_256(
                    dst.data + (static_cast<ptrdiff_t>(r) * dst.stride)
                        + (static_cast<ptrdiff_t>(c) * 16),
                    row[c]
                );
            }
        }
    }
}

// Upstream's h_pred_{16,32,64}: a sample of the left edge repeated along its row.
template<int W>
void h_pred(PlaneView dst, Sample const* left) {
    for (int r = 0; r < dst.height; ++r) {
        __m256i const v = _mm256_set1_epi16(static_cast<int16_t>(left[r]));
        Sample* row = dst.data + (r * dst.stride);
        if constexpr (W == 4) {
            xx_storel_64(row, _mm256_castsi256_si128(v));
        } else if constexpr (W == 8) {
            xx_storeu_128(row, _mm256_castsi256_si128(v));
        } else {
            for (int c = 0; c < W; c += 16) {
                yy_storeu_256(row + c, v);
            }
        }
    }
}

// ---- Paeth

// Upstream's paeth_row_sse4_1 on 16 samples. The base and the three distances fit signed 16
// bits for a sample of at most 12 bits. Ties prefer left, then top.
[[nodiscard]] __m256i paeth_row_avx2(__m256i t, __m256i l, __m256i tl) {
    __m256i const ones = _mm256_set1_epi16(-1);
    __m256i const base = _mm256_sub_epi16(_mm256_add_epi16(t, l), tl);
    __m256i const pl = _mm256_abs_epi16(_mm256_sub_epi16(base, l));
    __m256i const pt = _mm256_abs_epi16(_mm256_sub_epi16(base, t));
    __m256i const ptl = _mm256_abs_epi16(_mm256_sub_epi16(base, tl));
    // a <= b  ==  ~(a > b)
    __m256i const le_pl_pt = _mm256_xor_si256(_mm256_cmpgt_epi16(pl, pt), ones);
    __m256i const le_pl_ptl = _mm256_xor_si256(_mm256_cmpgt_epi16(pl, ptl), ones);
    __m256i const mask_left = _mm256_and_si256(le_pl_pt, le_pl_ptl);
    __m256i const mask_top = _mm256_xor_si256(_mm256_cmpgt_epi16(pt, ptl), ones);
    __m256i const top_or_tl = _mm256_blendv_epi8(tl, t, mask_top);
    return _mm256_blendv_epi8(top_or_tl, l, mask_left);
}

template<int W>
void paeth_pred(PlaneView dst, Sample const* above, Sample const* left) {
    __m256i const tl = _mm256_set1_epi16(static_cast<int16_t>(above[-1]));
    for (int r = 0; r < dst.height; ++r) {
        __m256i const l = _mm256_set1_epi16(static_cast<int16_t>(left[r]));
        Sample* row = dst.data + (r * dst.stride);
        if constexpr (W == 4) {
            __m256i const t = _mm256_zextsi128_si256(xx_loadl_64(above));
            xx_storel_64(row, _mm256_castsi256_si128(paeth_row_avx2(t, l, tl)));
        } else if constexpr (W == 8) {
            __m256i const t = _mm256_zextsi128_si256(xx_loadu_128(above));
            xx_storeu_128(row, _mm256_castsi256_si128(paeth_row_avx2(t, l, tl)));
        } else {
            for (int c = 0; c < W; c += 16) {
                yy_storeu_256(row + c, paeth_row_avx2(yy_loadu_256(above + c), l, tl));
            }
        }
    }
}

// ---- Smooth (from scratch)

// AVM: BLEND_WEIGHT_MAX >> min(6, (pos << 1) >> scale), for the three scales of AV2's block
// sizes and the 64 positions of the widest edge, with 16 samples of padding for the vector
// that reads past a 4 or 8-wide edge.
constexpr int smooth_scale_count = 3;
constexpr int smooth_positions = 64;

constexpr std::array<std::array<int16_t, smooth_positions + 16>, smooth_scale_count> blend_weights =
    [] {
        std::array<std::array<int16_t, smooth_positions + 16>, smooth_scale_count> table{};
        for (int scale = 0; scale < smooth_scale_count; ++scale) {
            for (int pos = 0; pos < smooth_positions; ++pos) {
                int const shift = std::min(6, (pos * 2) >> scale);
                table[static_cast<size_t>(scale)][static_cast<size_t>(pos)] =
                    static_cast<int16_t>(32 >> shift);
            }
        }
        return table;
    }();

// AVM: divide_round(log2(bh) - 2 + log2(bw) - 2, 2).
[[nodiscard]] int smooth_scale(int bw, int bh) {
    int const log_w = std::countr_zero(static_cast<unsigned>(bw));
    int const log_h = std::countr_zero(static_cast<unsigned>(bh));
    return (log_h - 2 + log_w - 2 + 2) >> 2;
}

// (d * m + rounding) >> bits in 16-bit lanes, for 16 lanes of d in [-4095, 4095]. `d_one` is the
// pairs (d, 1) and `m_round_lo` and `m_round_hi` the pairs (m, rounding) of the lanes of the
// low and high half of each 128-bit lane; the result is in lane order.
[[nodiscard]] __m256i madd_round_shift(
    __m256i d,
    __m256i m_round_lo,
    __m256i m_round_hi,
    int bits
) {
    __m256i const one = _mm256_set1_epi16(1);
    __m256i const lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(d, one), m_round_lo);
    __m256i const hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(d, one), m_round_hi);
    return _mm256_packs_epi32(_mm256_srai_epi32(lo, bits), _mm256_srai_epi32(hi, bits));
}

// The lane pairs (m, rounding) of a vector m, in the two orders `madd_round_shift` takes.
struct MulRound {
    __m256i lo;
    __m256i hi;
};

[[nodiscard]] MulRound mul_round(__m256i m, int bits) {
    __m256i const round = _mm256_set1_epi16(static_cast<int16_t>(1 << (bits - 1)));
    return {
        .lo = _mm256_unpacklo_epi16(m, round),
        .hi = _mm256_unpackhi_epi16(m, round),
    };
}

// The same for one m in every lane.
[[nodiscard]] MulRound mul_round(int m, int bits) {
    __m256i const pair = _mm256_set1_epi32(m | ((1 << (bits - 1)) << 16));
    return {.lo = pair, .hi = pair};
}

enum class SmoothKind : uint8_t {
    Both,
    Vertical,
    Horizontal,
};

// One row of 16 columns starting at `c0`; `top` holds above[c0 + i], `col` the per-column
// factors and `l` the left sample of the row (a broadcast). The scalar kernel's two stages,
// vertical then horizontal, each followed by the blend of its weight (AVM: predv, predh).
struct SmoothBlock {
    int bw = 0;
    int bh = 0;
    int log_w = 0;
    int log_h = 0;
    int scale = 0;
    __m256i bl = _mm256_setzero_si256();
    __m256i tr = _mm256_setzero_si256();
};

struct SmoothColumns {
    __m256i top;
    MulRound ramp_h; // bw - 1 - c, rounded by log2(bw)
    MulRound weight_h; // the blend weight of the column, rounded by 6
};

// The `above` samples of the 16 columns from `c0`; a 4 or 8-wide block loads only its own.
[[nodiscard]] __m256i load_top(Sample const* above, int c0, int bw) {
    if (bw == 4) {
        return _mm256_zextsi128_si256(xx_loadl_64(above));
    }
    if (bw == 8) {
        return _mm256_zextsi128_si256(xx_loadu_128(above));
    }
    return yy_loadu_256(above + c0);
}

template<SmoothKind K>
[[nodiscard]] SmoothColumns smooth_columns(SmoothBlock const& b, Sample const* above, int c0) {
    SmoothColumns cols{};
    cols.top = load_top(above, c0, b.bw);
    if constexpr (K != SmoothKind::Vertical) {
        __m256i const iota =
            _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m256i const ramp =
            _mm256_sub_epi16(_mm256_set1_epi16(static_cast<int16_t>(b.bw - 1 - c0)), iota);
        cols.ramp_h = mul_round(ramp, b.log_w);
        cols.weight_h = mul_round(
            yy_loadu_256(
                blend_weights[static_cast<size_t>(b.scale)].data() + static_cast<ptrdiff_t>(c0)
            ),
            6
        );
    }
    return cols;
}

// The vertical prediction of 16 columns: the two blends of the `top` samples with the
// bottom-left sample.
[[nodiscard]] __m256i smooth_vertical(
    SmoothBlock const& b,
    __m256i top,
    MulRound const& ramp_v,
    MulRound const& weight_v
) {
    __m256i const first = _mm256_add_epi16(
        b.bl,
        madd_round_shift(_mm256_sub_epi16(top, b.bl), ramp_v.lo, ramp_v.hi, b.log_h)
    );
    return _mm256_add_epi16(
        first,
        madd_round_shift(_mm256_sub_epi16(top, first), weight_v.lo, weight_v.hi, 6)
    );
}

// The horizontal prediction of 16 columns of one row, whose left sample is `left_r`.
[[nodiscard]] __m256i smooth_horizontal(
    SmoothBlock const& b,
    SmoothColumns const& cols,
    int left_r
) {
    __m256i const l = _mm256_set1_epi16(static_cast<int16_t>(left_r));
    __m256i const first = _mm256_add_epi16(
        b.tr,
        madd_round_shift(_mm256_sub_epi16(l, b.tr), cols.ramp_h.lo, cols.ramp_h.hi, b.log_w)
    );
    return _mm256_add_epi16(
        first,
        madd_round_shift(_mm256_sub_epi16(l, first), cols.weight_h.lo, cols.weight_h.hi, 6)
    );
}

template<SmoothKind K>
[[nodiscard]] __m256i smooth_row(
    SmoothBlock const& b,
    SmoothColumns const& cols,
    int left_r,
    MulRound const& ramp_v,
    MulRound const& weight_v
) {
    if constexpr (K == SmoothKind::Vertical) {
        return smooth_vertical(b, cols.top, ramp_v, weight_v);
    } else if constexpr (K == SmoothKind::Horizontal) {
        return smooth_horizontal(b, cols, left_r);
    } else {
        __m256i const sum = _mm256_add_epi16(
            _mm256_add_epi16(
                smooth_vertical(b, cols.top, ramp_v, weight_v),
                smooth_horizontal(b, cols, left_r)
            ),
            _mm256_set1_epi16(1)
        );
        return _mm256_srli_epi16(sum, 1);
    }
}

// The blend weight of a row, as (weight, rounding) for `madd_round_shift`.
[[nodiscard]] MulRound row_weight(int scale, int r) {
    return mul_round(
        static_cast<int>(blend_weights[static_cast<size_t>(scale)][static_cast<size_t>(r)]),
        6
    );
}

template<SmoothKind K>
void smooth_pred(PlaneView dst, Sample const* above, Sample const* left) {
    SmoothBlock b;
    b.bw = dst.width;
    b.bh = dst.height;
    b.log_w = std::countr_zero(static_cast<unsigned>(b.bw));
    b.log_h = std::countr_zero(static_cast<unsigned>(b.bh));
    b.scale = smooth_scale(b.bw, b.bh);
    // Each kind reads only the corner sample of the edges it uses.
    if constexpr (K != SmoothKind::Horizontal) {
        b.bl = _mm256_set1_epi16(static_cast<int16_t>(left[b.bh]));
    }
    if constexpr (K != SmoothKind::Vertical) {
        b.tr = _mm256_set1_epi16(static_cast<int16_t>(above[b.bw]));
    }
    for (int c0 = 0; c0 < b.bw; c0 += 16) {
        SmoothColumns const cols = smooth_columns<K>(b, above, c0);
        for (int r = 0; r < b.bh; ++r) {
            MulRound const ramp_v = mul_round(b.bh - 1 - r, b.log_h);
            MulRound const weight_v = row_weight(b.scale, r);
            __m256i const out = smooth_row<K>(b, cols, left[r], ramp_v, weight_v);
            Sample* row = dst.data + (r * dst.stride) + c0;
            if (b.bw == 4) {
                xx_storel_64(row, _mm256_castsi256_si128(out));
            } else if (b.bw == 8) {
                xx_storeu_128(row, _mm256_castsi256_si128(out));
            } else {
                yy_storeu_256(row, out);
            }
        }
    }
}

} // namespace

void predict_dc(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    uint32_t const sum = dc_sum(origin(above), dst.width) + dc_sum(origin(left), dst.height);
    auto const count = static_cast<uint32_t>(dst.width + dst.height);
    if (dst.width == dst.height) {
        fill_block(dst, (sum + (count / 2)) / count);
        return;
    }
    Reciprocal const& r = reciprocals[count];
    uint32_t const dc = ((sum * r.scale) + r.rounding) >> r.shift;
    fill_block(dst, std::min<uint32_t>(dc, max_sample(depth)));
}

void predict_dc_top(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge /*left*/,
    BitDepth /*depth*/
) {
    auto const width = static_cast<uint32_t>(dst.width);
    fill_block(dst, (dc_sum(origin(above), dst.width) + (width / 2)) / width);
}

void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    auto const height = static_cast<uint32_t>(dst.height);
    fill_block(dst, (dc_sum(origin(left), dst.height) + (height / 2)) / height);
}

void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge /*left*/,
    BitDepth depth
) {
    fill_block(dst, 128U << (bit_count(depth) - 8));
}

void predict_v(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge /*left*/,
    BitDepth /*depth*/
) {
    switch (dst.width) {
    case 4:
        v_pred<4>(dst, origin(above));
        break;
    case 8:
        v_pred<8>(dst, origin(above));
        break;
    case 16:
        v_pred<16>(dst, origin(above));
        break;
    case 32:
        v_pred<32>(dst, origin(above));
        break;
    default:
        v_pred<64>(dst, origin(above));
        break;
    }
}

void predict_h(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    switch (dst.width) {
    case 4:
        h_pred<4>(dst, origin(left));
        break;
    case 8:
        h_pred<8>(dst, origin(left));
        break;
    case 16:
        h_pred<16>(dst, origin(left));
        break;
    case 32:
        h_pred<32>(dst, origin(left));
        break;
    default:
        h_pred<64>(dst, origin(left));
        break;
    }
}

void predict_paeth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    switch (dst.width) {
    case 4:
        paeth_pred<4>(dst, origin(above), origin(left));
        break;
    case 8:
        paeth_pred<8>(dst, origin(above), origin(left));
        break;
    case 16:
        paeth_pred<16>(dst, origin(above), origin(left));
        break;
    case 32:
        paeth_pred<32>(dst, origin(above), origin(left));
        break;
    default:
        paeth_pred<64>(dst, origin(above), origin(left));
        break;
    }
}

void predict_smooth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    smooth_pred<SmoothKind::Both>(dst, origin(above), origin(left));
}

void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    smooth_pred<SmoothKind::Vertical>(dst, origin(above), origin(left));
}

void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth /*depth*/
) {
    smooth_pred<SmoothKind::Horizontal>(dst, origin(above), origin(left));
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
