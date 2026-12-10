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
constexpr int pred512_lanes = 32;

// A block this wide or wider is the AVX-512 variants' to do.
[[nodiscard]] bool pred512_is_wide(PlaneView dst) {
    return dst.width >= pred512_lanes;
}

// The first sample of an edge: index 0, as AVM's `above` and `left` pointers.
[[nodiscard]] Sample const* pred512_origin(ConstIntraEdge edge) {
    return edge.data + edge.lead;
}

// ---- Paeth

// Upstream's paeth_row_sse4_1 on 32 samples. The base and the three distances fit signed 16
// bits for a sample of at most 12 bits. Ties prefer left, then top.
[[nodiscard]] __m512i pred512_paeth_row_avx512(__m512i t, __m512i l, __m512i tl) {
    __m512i const base = _mm512_sub_epi16(_mm512_add_epi16(t, l), tl);
    __m512i const pl = _mm512_abs_epi16(_mm512_sub_epi16(base, l));
    __m512i const pt = _mm512_abs_epi16(_mm512_sub_epi16(base, t));
    __m512i const ptl = _mm512_abs_epi16(_mm512_sub_epi16(base, tl));
    __mmask32 const left = _mm512_cmple_epi16_mask(pl, pt) & _mm512_cmple_epi16_mask(pl, ptl);
    __mmask32 const top = _mm512_cmple_epi16_mask(pt, ptl);
    return _mm512_mask_blend_epi16(left, _mm512_mask_blend_epi16(top, tl, t), l);
}

template<int W>
void pred512_paeth_pred(PlaneView dst, Sample const* above, Sample const* left) {
    __m512i const tl = _mm512_set1_epi16(static_cast<int16_t>(above[-1]));
    __m512i const t0 = zz_loadu_512(above);
    __m512i t1 = t0;
    if constexpr (W == 64) {
        t1 = zz_loadu_512(above + pred512_lanes);
    }
    for (int r = 0; r < dst.height; ++r) {
        __m512i const l = _mm512_set1_epi16(static_cast<int16_t>(left[r]));
        Sample* const row = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        zz_storeu_512(row, pred512_paeth_row_avx512(t0, l, tl));
        if constexpr (W == 64) {
            zz_storeu_512(row + pred512_lanes, pred512_paeth_row_avx512(t1, l, tl));
        }
    }
}

// ---- Smooth

// AVM: BLEND_WEIGHT_MAX >> min(6, (pos << 1) >> scale), for the three scales of AV2's block
// sizes and the 64 positions of the widest edge.
constexpr int pred512_smooth_scale_count = 3;
constexpr int pred512_smooth_positions = 64;

constexpr std::array<std::array<int16_t, pred512_smooth_positions>, pred512_smooth_scale_count>
    pred512_blend_weights = [] {
        std::array<std::array<int16_t, pred512_smooth_positions>, pred512_smooth_scale_count>
            table{};
        for (int scale = 0; scale < pred512_smooth_scale_count; ++scale) {
            for (int pos = 0; pos < pred512_smooth_positions; ++pos) {
                int const shift = std::min(6, (pos * 2) >> scale);
                table[static_cast<size_t>(scale)][static_cast<size_t>(pos)] =
                    static_cast<int16_t>(32 >> shift);
            }
        }
        return table;
    }();

constexpr std::array<int16_t, pred512_lanes> pred512_iota_columns = [] {
    std::array<int16_t, pred512_lanes> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<int16_t>(i);
    }
    return table;
}();

// AVM: divide_round(log2(bh) - 2 + log2(bw) - 2, 2).
[[nodiscard]] int pred512_smooth_scale(int bw, int bh) {
    int const log_w = std::countr_zero(static_cast<unsigned>(bw));
    int const log_h = std::countr_zero(static_cast<unsigned>(bh));
    return (log_h - 2 + log_w - 2 + 2) >> 2;
}

// (d * m + rounding) >> bits in 16-bit lanes, for 32 lanes of d in [-4095, 4095]. `m_round_lo` and
// `m_round_hi` are the pairs (m, rounding) of the lanes of the low and high half of each
// 128-bit lane; the result is in lane order.
[[nodiscard]] __m512i pred512_madd_round_shift(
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
struct Pred512MulRound {
    __m512i lo;
    __m512i hi;
};

[[nodiscard]] Pred512MulRound pred512_mul_round(__m512i m, int bits) {
    __m512i const round = _mm512_set1_epi16(static_cast<int16_t>(1 << (bits - 1)));
    return {
        .lo = _mm512_unpacklo_epi16(m, round),
        .hi = _mm512_unpackhi_epi16(m, round),
    };
}

// The same for one m in every lane.
[[nodiscard]] Pred512MulRound pred512_mul_round(int m, int bits) {
    __m512i const pair = _mm512_set1_epi32(m | ((1 << (bits - 1)) << 16));
    return {.lo = pair, .hi = pair};
}

enum class Pred512SmoothKind : uint8_t {
    Both,
    Vertical,
    Horizontal,
};

struct Pred512SmoothBlock {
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
struct Pred512SmoothColumns {
    __m512i top;
    Pred512MulRound ramp_h; // bw - 1 - c, rounded by log2(bw)
    Pred512MulRound weight_h; // the blend weight of the column, rounded by 6
};

template<Pred512SmoothKind K>
[[nodiscard]] Pred512SmoothColumns pred512_smooth_columns(
    Pred512SmoothBlock const& b,
    Sample const* above,
    int c0
) {
    Pred512SmoothColumns cols{};
    cols.top = zz_loadu_512(above + c0);
    if constexpr (K != Pred512SmoothKind::Vertical) {
        __m512i const ramp = _mm512_sub_epi16(
            _mm512_set1_epi16(static_cast<int16_t>(b.bw - 1 - c0)),
            zz_loadu_512(pred512_iota_columns.data())
        );
        cols.ramp_h = pred512_mul_round(ramp, b.log_w);
        cols.weight_h = pred512_mul_round(
            zz_loadu_512(
                pred512_blend_weights[static_cast<size_t>(b.scale)].data()
                + static_cast<ptrdiff_t>(c0)
            ),
            6
        );
    }
    return cols;
}

// The vertical prediction of 32 columns: the two blends of the `top` samples with the
// bottom-left sample.
[[nodiscard]] __m512i pred512_smooth_vertical(
    Pred512SmoothBlock const& b,
    __m512i top,
    Pred512MulRound const& ramp_v,
    Pred512MulRound const& weight_v
) {
    __m512i const first = _mm512_add_epi16(
        b.bl,
        pred512_madd_round_shift(_mm512_sub_epi16(top, b.bl), ramp_v.lo, ramp_v.hi, b.log_h)
    );
    return _mm512_add_epi16(
        first,
        pred512_madd_round_shift(_mm512_sub_epi16(top, first), weight_v.lo, weight_v.hi, 6)
    );
}

// The horizontal prediction of 32 columns of one row, whose left sample is `left_r`.
[[nodiscard]] __m512i pred512_smooth_horizontal(
    Pred512SmoothBlock const& b,
    Pred512SmoothColumns const& cols,
    int left_r
) {
    __m512i const l = _mm512_set1_epi16(static_cast<int16_t>(left_r));
    __m512i const first = _mm512_add_epi16(
        b.tr,
        pred512_madd_round_shift(_mm512_sub_epi16(l, b.tr), cols.ramp_h.lo, cols.ramp_h.hi, b.log_w)
    );
    return _mm512_add_epi16(
        first,
        pred512_madd_round_shift(_mm512_sub_epi16(l, first), cols.weight_h.lo, cols.weight_h.hi, 6)
    );
}

template<Pred512SmoothKind K>
[[nodiscard]] __m512i pred512_smooth_row(
    Pred512SmoothBlock const& b,
    Pred512SmoothColumns const& cols,
    int left_r,
    Pred512MulRound const& ramp_v,
    Pred512MulRound const& weight_v
) {
    if constexpr (K == Pred512SmoothKind::Vertical) {
        return pred512_smooth_vertical(b, cols.top, ramp_v, weight_v);
    } else if constexpr (K == Pred512SmoothKind::Horizontal) {
        return pred512_smooth_horizontal(b, cols, left_r);
    } else {
        __m512i const sum = _mm512_add_epi16(
            _mm512_add_epi16(
                pred512_smooth_vertical(b, cols.top, ramp_v, weight_v),
                pred512_smooth_horizontal(b, cols, left_r)
            ),
            _mm512_set1_epi16(1)
        );
        return _mm512_srli_epi16(sum, 1);
    }
}

// The blend weight of a row, as (weight, rounding) for `madd_round_shift`.
[[nodiscard]] Pred512MulRound pred512_row_weight(int scale, int r) {
    return pred512_mul_round(
        static_cast<int>(pred512_blend_weights[static_cast<size_t>(scale)][static_cast<size_t>(r)]),
        6
    );
}

template<Pred512SmoothKind K>
void pred512_smooth_pred(PlaneView dst, Sample const* above, Sample const* left) {
    Pred512SmoothBlock b;
    b.bw = dst.width;
    b.bh = dst.height;
    b.log_w = std::countr_zero(static_cast<unsigned>(b.bw));
    b.log_h = std::countr_zero(static_cast<unsigned>(b.bh));
    b.scale = pred512_smooth_scale(b.bw, b.bh);
    // Each kind reads only the corner sample of the edges it uses.
    if constexpr (K != Pred512SmoothKind::Horizontal) {
        b.bl = _mm512_set1_epi16(static_cast<int16_t>(left[b.bh]));
    }
    if constexpr (K != Pred512SmoothKind::Vertical) {
        b.tr = _mm512_set1_epi16(static_cast<int16_t>(above[b.bw]));
    }
    for (int c0 = 0; c0 < b.bw; c0 += pred512_lanes) {
        Pred512SmoothColumns const cols = pred512_smooth_columns<K>(b, above, c0);
        for (int r = 0; r < b.bh; ++r) {
            Pred512MulRound const ramp_v = pred512_mul_round(b.bh - 1 - r, b.log_h);
            Pred512MulRound const weight_v = pred512_row_weight(b.scale, r);
            zz_storeu_512(
                dst.data + (static_cast<ptrdiff_t>(r) * dst.stride) + c0,
                pred512_smooth_row<K>(b, cols, left[r], ramp_v, weight_v)
            );
        }
    }
}

} // namespace

void predict_paeth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!pred512_is_wide(dst)) {
        avx2::predict_paeth(dst, above, left, depth);
    } else if (dst.width == pred512_lanes) {
        pred512_paeth_pred<32>(dst, pred512_origin(above), pred512_origin(left));
    } else {
        pred512_paeth_pred<64>(dst, pred512_origin(above), pred512_origin(left));
    }
}

void predict_smooth(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!pred512_is_wide(dst)) {
        avx2::predict_smooth(dst, above, left, depth);
        return;
    }
    pred512_smooth_pred<Pred512SmoothKind::Both>(dst, pred512_origin(above), pred512_origin(left));
}

void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!pred512_is_wide(dst)) {
        avx2::predict_smooth_v(dst, above, left, depth);
        return;
    }
    pred512_smooth_pred<Pred512SmoothKind::Vertical>(
        dst,
        pred512_origin(above),
        pred512_origin(left)
    );
}

void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge const above,
    ConstIntraEdge const left,
    BitDepth depth
) {
    if (!pred512_is_wide(dst)) {
        avx2::predict_smooth_h(dst, above, left, depth);
        return;
    }
    pred512_smooth_pred<Pred512SmoothKind::Horizontal>(
        dst,
        pred512_origin(above),
        pred512_origin(left)
    );
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
