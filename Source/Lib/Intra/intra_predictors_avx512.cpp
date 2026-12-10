// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2026, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause
// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from svt-av1: Source/Lib/ASM_AVX2/highbd_intra_pred_avx2.c (dc_sum_32, dc_sum_64,
// dc_common_predictor_32xh_kernel, dc_common_predictor_64xh_kernel, h_pred_*, v_pred_*),
// Source/Lib/ASM_SSE4_1/highbd_paeth_predictor_sse4_1.c (paeth_row_sse4_1)
// Derived from avm: avm_dsp/intrapred.c (highbd_dc_predictor_rect)
//
// AVX-512 variants of the ten non-directional intra predictors, widening intra_predictors_avx2.cpp
// (the changes from SVT-AV1 and AVM are listed there); the scalar kernels in
// intra_predictors.cpp are their specification. SVT-AV1's AVX-512 intra predictors take 8-bit
// samples, so what is widened is the AVX2 routine on 512-bit registers:
// - A row of 32 samples is one register and a row of 64 two. Blocks narrower than 32 samples
//   run the AVX2 variants, which fill a register of 16 samples at most anyway.
// - The DC sums of an edge of 4 to 32 samples are one masked load, `madd` and a reduction.
// - Paeth takes its three selections as mask registers: `a <= b` is a compare into a mask and
//   the blends are mask moves, where AVX2 builds vector masks from `cmpgt` and `xor`.
// - Smooth is the AVX2 routine with 32 columns a step: its unpacks, `madd`s and packs work per
//   128-bit lane and keep the order of the lanes, so only the column ramp (32 values) and the
//   weight loads change.
// - No access outside the edges and the view: the loads and stores are of whole rows of 32 or
//   64 samples, which a block of that width has.

#include "Common/divisor.hpp"
#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/intra_predictors.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

// The widest register: 32 samples.
constexpr int lanes = 32;

// A block this wide or wider is the AVX-512 variants' to do.
[[nodiscard]] bool is_wide(PlaneView dst) {
    return dst.width >= lanes;
}

// The first sample of an edge: index 0, as AVM's `above` and `left` pointers.
[[nodiscard]] Sample const* origin(ConstIntraEdge edge) {
    return edge.data + edge.lead;
}

// ---- DC

// The sum of the first `n` samples of an edge, n one of 4, 8, 16, 32 and 64.
[[nodiscard]] uint32_t dc_sum(Sample const* src, int n) {
    __m512i const ones = _mm512_set1_epi16(1);
    __m512i sum =
        _mm512_madd_epi16(zz_loadu_mask_16(src, static_cast<size_t>(std::min(n, lanes))), ones);
    if (n > lanes) {
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(zz_loadu_512(src + lanes), ones));
    }
    return static_cast<uint32_t>(_mm512_reduce_add_epi32(sum));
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

// Upstream's dc_common_predictor_{32,64}xh_kernel: `value` to every sample of `dst`.
void fill_block(PlaneView dst, uint32_t value) {
    __m512i const v = _mm512_set1_epi16(static_cast<int16_t>(value));
    Sample* row = dst.data;
    if (dst.width == lanes) {
        for (int r = 0; r < dst.height; ++r, row += dst.stride) {
            zz_storeu_512(row, v);
        }
    } else {
        for (int r = 0; r < dst.height; ++r, row += dst.stride) {
            zz_storeu_512(row, v);
            zz_storeu_512(row + lanes, v);
        }
    }
}

// ---- Vertical and horizontal

// Upstream's v_pred_{32,64}: the row above, copied to every row.
void v_pred(PlaneView dst, Sample const* above) {
    __m512i const first = zz_loadu_512(above);
    if (dst.width == lanes) {
        for (int r = 0; r < dst.height; ++r) {
            zz_storeu_512(dst.data + (static_cast<ptrdiff_t>(r) * dst.stride), first);
        }
        return;
    }
    __m512i const second = zz_loadu_512(above + lanes);
    for (int r = 0; r < dst.height; ++r) {
        Sample* const row = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        zz_storeu_512(row, first);
        zz_storeu_512(row + lanes, second);
    }
}

// Upstream's h_pred_{32,64}: a sample of the left edge repeated along its row.
void h_pred(PlaneView dst, Sample const* left) {
    for (int r = 0; r < dst.height; ++r) {
        __m512i const v = _mm512_set1_epi16(static_cast<int16_t>(left[r]));
        Sample* const row = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        zz_storeu_512(row, v);
        if (dst.width > lanes) {
            zz_storeu_512(row + lanes, v);
        }
    }
}

// ---- Paeth

// Upstream's paeth_row_sse4_1 on 32 samples. The base and the three distances fit signed 16
// bits for a sample of at most 12 bits. Ties prefer left, then top.
[[nodiscard]] __m512i paeth_row_avx512(__m512i t, __m512i l, __m512i tl) {
    __m512i const base = _mm512_sub_epi16(_mm512_add_epi16(t, l), tl);
    __m512i const pl = _mm512_abs_epi16(_mm512_sub_epi16(base, l));
    __m512i const pt = _mm512_abs_epi16(_mm512_sub_epi16(base, t));
    __m512i const ptl = _mm512_abs_epi16(_mm512_sub_epi16(base, tl));
    __mmask32 const left = _mm512_cmple_epi16_mask(pl, pt) & _mm512_cmple_epi16_mask(pl, ptl);
    __mmask32 const top = _mm512_cmple_epi16_mask(pt, ptl);
    return _mm512_mask_blend_epi16(left, _mm512_mask_blend_epi16(top, tl, t), l);
}

template<int W>
void paeth_pred(PlaneView dst, Sample const* above, Sample const* left) {
    __m512i const tl = _mm512_set1_epi16(static_cast<int16_t>(above[-1]));
    __m512i const t0 = zz_loadu_512(above);
    __m512i t1 = t0;
    if constexpr (W == 64) {
        t1 = zz_loadu_512(above + lanes);
    }
    for (int r = 0; r < dst.height; ++r) {
        __m512i const l = _mm512_set1_epi16(static_cast<int16_t>(left[r]));
        Sample* const row = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        zz_storeu_512(row, paeth_row_avx512(t0, l, tl));
        if constexpr (W == 64) {
            zz_storeu_512(row + lanes, paeth_row_avx512(t1, l, tl));
        }
    }
}

// ---- Smooth

// AVM: BLEND_WEIGHT_MAX >> min(6, (pos << 1) >> scale), for the three scales of AV2's block
// sizes and the 64 positions of the widest edge.
constexpr int smooth_scale_count = 3;
constexpr int smooth_positions = 64;

constexpr std::array<std::array<int16_t, smooth_positions>, smooth_scale_count> blend_weights = [] {
    std::array<std::array<int16_t, smooth_positions>, smooth_scale_count> table{};
    for (int scale = 0; scale < smooth_scale_count; ++scale) {
        for (int pos = 0; pos < smooth_positions; ++pos) {
            int const shift = std::min(6, (pos * 2) >> scale);
            table[static_cast<size_t>(scale)][static_cast<size_t>(pos)] =
                static_cast<int16_t>(32 >> shift);
        }
    }
    return table;
}();

constexpr std::array<int16_t, lanes> iota_columns = [] {
    std::array<int16_t, lanes> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<int16_t>(i);
    }
    return table;
}();

// AVM: divide_round(log2(bh) - 2 + log2(bw) - 2, 2).
[[nodiscard]] int smooth_scale(int bw, int bh) {
    int const log_w = std::countr_zero(static_cast<unsigned>(bw));
    int const log_h = std::countr_zero(static_cast<unsigned>(bh));
    return (log_h - 2 + log_w - 2 + 2) >> 2;
}

// (d * m + rounding) >> bits in 16-bit lanes, for 32 lanes of d in [-4095, 4095]. `m_round_lo` and
// `m_round_hi` are the pairs (m, rounding) of the lanes of the low and high half of each
// 128-bit lane; the result is in lane order.
[[nodiscard]] __m512i madd_round_shift(
    __m512i d,
    __m512i m_round_lo,
    __m512i m_round_hi,
    int bits
) {
    __m512i const one = _mm512_set1_epi16(1);
    auto const shift = static_cast<unsigned>(bits);
    __m512i const lo = _mm512_madd_epi16(_mm512_unpacklo_epi16(d, one), m_round_lo);
    __m512i const hi = _mm512_madd_epi16(_mm512_unpackhi_epi16(d, one), m_round_hi);
    return _mm512_packs_epi32(_mm512_srai_epi32(lo, shift), _mm512_srai_epi32(hi, shift));
}

// The lane pairs (m, rounding) of a vector m, in the two orders `madd_round_shift` takes.
struct MulRound {
    __m512i lo;
    __m512i hi;
};

[[nodiscard]] MulRound mul_round(__m512i m, int bits) {
    __m512i const round = _mm512_set1_epi16(static_cast<int16_t>(1 << (bits - 1)));
    return {
        .lo = _mm512_unpacklo_epi16(m, round),
        .hi = _mm512_unpackhi_epi16(m, round),
    };
}

// The same for one m in every lane.
[[nodiscard]] MulRound mul_round(int m, int bits) {
    __m512i const pair = _mm512_set1_epi32(m | ((1 << (bits - 1)) << 16));
    return {.lo = pair, .hi = pair};
}

enum class SmoothKind : uint8_t {
    Both,
    Vertical,
    Horizontal,
};

struct SmoothBlock {
    int bw = 0;
    int bh = 0;
    int log_w = 0;
    int log_h = 0;
    int scale = 0;
    __m512i bl = _mm512_setzero_si512();
    __m512i tr = _mm512_setzero_si512();
};

// What a vector of 32 columns shares by its rows: `top` holds above[c0 + i], and the column
// factors of the horizontal stage.
struct SmoothColumns {
    __m512i top;
    MulRound ramp_h; // bw - 1 - c, rounded by log2(bw)
    MulRound weight_h; // the blend weight of the column, rounded by 6
};

template<SmoothKind K>
[[nodiscard]] SmoothColumns smooth_columns(SmoothBlock const& b, Sample const* above, int c0) {
    SmoothColumns cols{};
    cols.top = zz_loadu_512(above + c0);
    if constexpr (K != SmoothKind::Vertical) {
        __m512i const ramp = _mm512_sub_epi16(
            _mm512_set1_epi16(static_cast<int16_t>(b.bw - 1 - c0)),
            zz_loadu_512(iota_columns.data())
        );
        cols.ramp_h = mul_round(ramp, b.log_w);
        cols.weight_h = mul_round(
            zz_loadu_512(
                blend_weights[static_cast<size_t>(b.scale)].data() + static_cast<ptrdiff_t>(c0)
            ),
            6
        );
    }
    return cols;
}

// The vertical prediction of 32 columns: the two blends of the `top` samples with the
// bottom-left sample.
[[nodiscard]] __m512i smooth_vertical(
    SmoothBlock const& b,
    __m512i top,
    MulRound const& ramp_v,
    MulRound const& weight_v
) {
    __m512i const first = _mm512_add_epi16(
        b.bl,
        madd_round_shift(_mm512_sub_epi16(top, b.bl), ramp_v.lo, ramp_v.hi, b.log_h)
    );
    return _mm512_add_epi16(
        first,
        madd_round_shift(_mm512_sub_epi16(top, first), weight_v.lo, weight_v.hi, 6)
    );
}

// The horizontal prediction of 32 columns of one row, whose left sample is `left_r`.
[[nodiscard]] __m512i smooth_horizontal(
    SmoothBlock const& b,
    SmoothColumns const& cols,
    int left_r
) {
    __m512i const l = _mm512_set1_epi16(static_cast<int16_t>(left_r));
    __m512i const first = _mm512_add_epi16(
        b.tr,
        madd_round_shift(_mm512_sub_epi16(l, b.tr), cols.ramp_h.lo, cols.ramp_h.hi, b.log_w)
    );
    return _mm512_add_epi16(
        first,
        madd_round_shift(_mm512_sub_epi16(l, first), cols.weight_h.lo, cols.weight_h.hi, 6)
    );
}

template<SmoothKind K>
[[nodiscard]] __m512i smooth_row(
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
        __m512i const sum = _mm512_add_epi16(
            _mm512_add_epi16(
                smooth_vertical(b, cols.top, ramp_v, weight_v),
                smooth_horizontal(b, cols, left_r)
            ),
            _mm512_set1_epi16(1)
        );
        return _mm512_srli_epi16(sum, 1);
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
        b.bl = _mm512_set1_epi16(static_cast<int16_t>(left[b.bh]));
    }
    if constexpr (K != SmoothKind::Vertical) {
        b.tr = _mm512_set1_epi16(static_cast<int16_t>(above[b.bw]));
    }
    for (int c0 = 0; c0 < b.bw; c0 += lanes) {
        SmoothColumns const cols = smooth_columns<K>(b, above, c0);
        for (int r = 0; r < b.bh; ++r) {
            MulRound const ramp_v = mul_round(b.bh - 1 - r, b.log_h);
            MulRound const weight_v = row_weight(b.scale, r);
            zz_storeu_512(
                dst.data + (static_cast<ptrdiff_t>(r) * dst.stride) + c0,
                smooth_row<K>(b, cols, left[r], ramp_v, weight_v)
            );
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
    if (!is_wide(dst)) {
        avx2::predict_dc(dst, above, left, depth);
        return;
    }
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
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_dc_top(dst, above, left, depth);
        return;
    }
    auto const width = static_cast<uint32_t>(dst.width);
    fill_block(dst, (dc_sum(origin(above), dst.width) + (width / 2)) / width);
}

void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_dc_left(dst, above, left, depth);
        return;
    }
    auto const height = static_cast<uint32_t>(dst.height);
    fill_block(dst, (dc_sum(origin(left), dst.height) + (height / 2)) / height);
}

void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_dc_128(dst, above, left, depth);
        return;
    }
    fill_block(dst, 128U << (bit_count(depth) - 8));
}

void predict_v(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_v(dst, above, left, depth);
        return;
    }
    v_pred(dst, origin(above));
}

void predict_h(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_h(dst, above, left, depth);
        return;
    }
    h_pred(dst, origin(left));
}

void predict_paeth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_paeth(dst, above, left, depth);
    } else if (dst.width == lanes) {
        paeth_pred<32>(dst, origin(above), origin(left));
    } else {
        paeth_pred<64>(dst, origin(above), origin(left));
    }
}

void predict_smooth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_smooth(dst, above, left, depth);
        return;
    }
    smooth_pred<SmoothKind::Both>(dst, origin(above), origin(left));
}

void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_smooth_v(dst, above, left, depth);
        return;
    }
    smooth_pred<SmoothKind::Vertical>(dst, origin(above), origin(left));
}

void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!is_wide(dst)) {
        avx2::predict_smooth_h(dst, above, left, depth);
        return;
    }
    smooth_pred<SmoothKind::Horizontal>(dst, origin(above), origin(left));
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
