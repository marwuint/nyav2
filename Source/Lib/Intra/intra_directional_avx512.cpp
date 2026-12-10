// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/x86/intrapred_avx2.c (av2_highbd_dr_prediction_z1_idif_avx2,
// highbd_dr_prediction_z1_{32,64}xN_idif_avx2 and their internal routines,
// av2_highbd_dr_prediction_z2_idif_avx2, highbd_dr_prediction_z2_HxW_idif_avx2,
// av2_highbd_dr_prediction_z3_idif_avx2, the z1-and-transpose structure of
// highbd_dr_prediction_z3_*_idif_avx2), avm_dsp/x86/lpf_common_sse2.h (highbd_transpose8x8_sse2)
//
// AVX-512 variants of the IDIF directional predictors (zones 1, 2 and 3) and of the two IBP
// blends, widening intra_directional_avx2.cpp (the changes from AVM are listed there); the
// scalar kernels in intra_directional.cpp are their specification. AVM has no AVX-512 form of
// them. What the widening changes:
// - A vector is 32 samples of a row (zone 1), of a column (zone 3) or of a row of a tile
//   (zone 2). Blocks that cannot fill one run the AVX2 variants: narrower than 32 for zone 1 and
//   the blends, shorter than 32 for zone 3, and either for zone 2.
// - The copy of the edges to a scratch with the ends repeated is gone. The lanes it fed are the
//   ones the predictor replaces (zones 1 and 3: the lanes past the last base; zone 2: the lanes
//   the other edge predicts), so a masked load that reads only the lanes that stay does the same:
//   a masked-off lane of a load faults nothing, so no sample outside an edge is read.
// - Zone 3 transposes in tiles of 32 rows by 8 columns: the 8x8 transpose of AVM runs on each
//   128-bit lane of 8 registers at once, and every output register holds one row of the tile
//   four times, from four lanes.
// - Zone 2 runs in tiles of 32 rows by 32 columns. The prediction from the above edge is formed
//   a row at a time and merged at once with the one from the left edge, which is formed a column
//   at a time, transposed as four tiles of 32 by 8 and put side by side with the 128-bit lane
//   shuffles of a 4x4 transpose, so only the 32 rows of the left prediction are kept.
// - The IBP blend expands the weights of a row with `vpermw`, from the bands of 32 columns.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_directional_tables.hpp"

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

constexpr int dir512_frac_bits = 6;

// The samples of a vector.
constexpr int dir512_lanes = 32;

// The IDIF taps of a phase as the two sample-pair multipliers of `madd_epi16`: the taps of the
// first and second sample in one 32-bit lane, and those of the third and fourth.
struct Dir512TapPairs {
    int32_t first_second = 0;
    int32_t third_fourth = 0;
};

[[nodiscard]] constexpr int32_t dir512_pair_of(int16_t low, int16_t high) {
    return std::bit_cast<int32_t>(
        static_cast<uint32_t>(static_cast<uint16_t>(low))
        | (static_cast<uint32_t>(static_cast<uint16_t>(high)) << 16U)
    );
}

constexpr std::array<Dir512TapPairs, 32> dir512_tap_pairs = [] {
    std::array<Dir512TapPairs, 32> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        DrInterpTaps const& t = dr_interp_filter[i];
        table[i] = {
            .first_second = dir512_pair_of(t[0], t[1]),
            .third_fourth = dir512_pair_of(t[2], t[3]),
        };
    }
    return table;
}();

struct Dir512Taps {
    __m512i first_second;
    __m512i third_fourth;
};

[[nodiscard]] Dir512Taps dir512_taps_of(int phase) {
    Dir512TapPairs const& t = dir512_tap_pairs[static_cast<size_t>(phase)];
    return {
        .first_second = _mm512_set1_epi32(t.first_second),
        .third_fourth = _mm512_set1_epi32(t.third_fourth),
    };
}

// AVM: `(position & 0x3F) >> 1`, the 1/32 sample phase of a position.
[[nodiscard]] int dir512_phase_of(int position) {
    return (position & ((1 << dir512_frac_bits) - 1)) >> 1;
}

// A load of 32 samples; with `Masked` the lanes of `mask` only, the others zero and not read.
template<bool Masked>
[[nodiscard]] __m512i dir512_load_lanes(Sample const* p, __mmask32 mask) {
    if constexpr (Masked) {
        return _mm512_maskz_loadu_epi16(mask, p);
    } else {
        return zz_loadu_512(p);
    }
}

// The IDIF filter of 32 samples: lane i is the filter of edge[p[i - 1]] to edge[p[i + 2]],
// rounded by 7 bits and clamped to [0, max]. AVM: the multiply, add and clamp of
// highbd_dr_prediction_z1_32xN_internal_idif_avx2, on the 16-bit lanes of AVX-512. A masked
// load reads the four samples of the lanes of `mask` only.
template<bool Masked>
[[nodiscard]] __m512i dir512_idif_32(
    Sample const* p,
    __mmask32 mask,
    Dir512Taps const& taps,
    __m512i max_value
) {
    __m512i const a0 = dir512_load_lanes<Masked>(p - 1, mask);
    __m512i const a1 = dir512_load_lanes<Masked>(p, mask);
    __m512i const a2 = dir512_load_lanes<Masked>(p + 1, mask);
    __m512i const a3 = dir512_load_lanes<Masked>(p + 2, mask);
    __m512i const rounding = _mm512_set1_epi32(1 << 6);
    __m512i lo = _mm512_add_epi32(
        _mm512_madd_epi16(_mm512_unpacklo_epi16(a0, a1), taps.first_second),
        _mm512_madd_epi16(_mm512_unpacklo_epi16(a2, a3), taps.third_fourth)
    );
    __m512i hi = _mm512_add_epi32(
        _mm512_madd_epi16(_mm512_unpackhi_epi16(a0, a1), taps.first_second),
        _mm512_madd_epi16(_mm512_unpackhi_epi16(a2, a3), taps.third_fourth)
    );
    lo = _mm512_srai_epi32(_mm512_add_epi32(lo, rounding), 7);
    hi = _mm512_srai_epi32(_mm512_add_epi32(hi, rounding), 7);
    return _mm512_min_epu16(_mm512_packus_epi32(lo, hi), max_value);
}

// The IDIF filter of the first `valid` (up to 32) lanes at `p`, the other lanes `fill`: the
// lanes past the last base of a zone 1 or zone 3 prediction.
[[nodiscard]] __m512i dir512_idif_32_to(
    Sample const* p,
    int valid,
    Dir512Taps const& taps,
    __m512i max_value,
    __m512i fill
) {
    if (valid >= dir512_lanes) {
        return dir512_idif_32<false>(p, ~__mmask32{0}, taps, max_value);
    }
    if (valid <= 0) {
        return fill;
    }
    __mmask32 const mask = lanes_mask_16(static_cast<size_t>(valid));
    return _mm512_mask_blend_epi16(mask, fill, dir512_idif_32<true>(p, mask, taps, max_value));
}

// The index 0 of an edge.
[[nodiscard]] Sample const* dir512_origin(ConstIntraEdge edge) {
    return edge.data + edge.lead;
}

// ---- Zone 1

// AVM: highbd_dr_prediction_z1_*xN_idif_avx2. `above[max_base_x]` repeated from the first row
// whose base is past it, and in every lane past it before that.
void dir512_z1_idif(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth) {
    int const width = dst.width;
    int const height = dst.height;
    int const max_base_x = directional_max_base(width, height, mrl_index);
    Sample const* const edge = dir512_origin(above);
    __m512i const max_value = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m512i const last = _mm512_set1_epi16(static_cast<int16_t>(edge[max_base_x]));
    int x = dx * (1 + mrl_index);
    for (int r = 0; r < height; ++r, x += dx) {
        int const base = x >> dir512_frac_bits;
        if (base > max_base_x) {
            for (int i = r; i < height; ++i) {
                for (int c = 0; c < width; c += dir512_lanes) {
                    zz_storeu_512(dst.data + (static_cast<ptrdiff_t>(i) * dst.stride) + c, last);
                }
            }
            return;
        }
        Dir512Taps const taps = dir512_taps_of(dir512_phase_of(x));
        // The lanes from `count` on are past the last base.
        int const count = max_base_x - base + 1;
        Sample* const row = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        for (int c = 0; c < width; c += dir512_lanes) {
            zz_storeu_512(
                row + c,
                dir512_idif_32_to(edge + base + c, count - c, taps, max_value, last)
            );
        }
    }
}

// ---- Zone 3

// AVM: highbd_transpose8x8_sse2 (lpf_common_sse2.h), on each 128-bit lane of the registers.
void dir512_transpose_8x8(__m512i const* x, __m512i* d) {
    __m512i const a0 = _mm512_unpacklo_epi16(x[0], x[1]);
    __m512i const a1 = _mm512_unpacklo_epi16(x[2], x[3]);
    __m512i const a2 = _mm512_unpacklo_epi16(x[4], x[5]);
    __m512i const a3 = _mm512_unpacklo_epi16(x[6], x[7]);
    __m512i w0 = _mm512_unpacklo_epi32(a0, a1);
    __m512i w1 = _mm512_unpacklo_epi32(a2, a3);
    d[0] = _mm512_unpacklo_epi64(w0, w1);
    d[1] = _mm512_unpackhi_epi64(w0, w1);
    w0 = _mm512_unpackhi_epi32(a0, a1);
    w1 = _mm512_unpackhi_epi32(a2, a3);
    d[2] = _mm512_unpacklo_epi64(w0, w1);
    d[3] = _mm512_unpackhi_epi64(w0, w1);
    __m512i const b0 = _mm512_unpackhi_epi16(x[0], x[1]);
    __m512i const b1 = _mm512_unpackhi_epi16(x[2], x[3]);
    __m512i const b2 = _mm512_unpackhi_epi16(x[4], x[5]);
    __m512i const b3 = _mm512_unpackhi_epi16(x[6], x[7]);
    w0 = _mm512_unpacklo_epi32(b0, b1);
    w1 = _mm512_unpacklo_epi32(b2, b3);
    d[4] = _mm512_unpacklo_epi64(w0, w1);
    d[5] = _mm512_unpackhi_epi64(w0, w1);
    w0 = _mm512_unpackhi_epi32(b0, b1);
    w1 = _mm512_unpackhi_epi32(b2, b3);
    d[6] = _mm512_unpacklo_epi64(w0, w1);
    d[7] = _mm512_unpackhi_epi64(w0, w1);
}

// `count` samples (8 or 4, a 4-wide block's tile) of one 128-bit lane of `v`.
template<int Lane>
void dir512_store_tile_row(Sample* dst, __m512i v, int count) {
    __m128i const part = _mm512_extracti32x4_epi32(v, Lane);
    if (count == 8) {
        xx_storeu_128(dst, part);
    } else {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), part);
    }
}

// AVM: highbd_dr_prediction_z3_*_idif_avx2, the zone 1 prediction of the transposed block, in
// tiles of 32 rows by 8 columns (4 for a block of that width).
void dir512_z3_idif(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth) {
    int const width = dst.width;
    int const height = dst.height;
    int const max_base_y = directional_max_base(width, height, mrl_index);
    Sample const* const edge = dir512_origin(left);
    __m512i const max_value = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m512i const last = _mm512_set1_epi16(static_cast<int16_t>(edge[max_base_y]));
    for (int c0 = 0; c0 < width; c0 += 8) {
        int const columns = std::min(8, width - c0);
        for (int r0 = 0; r0 < height; r0 += dir512_lanes) {
            // A column of 32 rows for each of the 8 columns of the tile.
            __m512i column[8];
            for (int j = 0; j < 8; ++j) {
                if (j >= columns) {
                    column[j] = _mm512_setzero_si512();
                    continue;
                }
                int const y = dy * (1 + mrl_index + c0 + j);
                // A base past the last one fills the whole column.
                int const base = std::min(y >> dir512_frac_bits, max_base_y + 1);
                column[j] = dir512_idif_32_to(
                    edge + base + r0,
                    max_base_y - base - r0 + 1,
                    dir512_taps_of(dir512_phase_of(y)),
                    max_value,
                    last
                );
            }
            // Row 8k + i of the tile is lane k of tile[i].
            __m512i tile[8];
            dir512_transpose_8x8(column, tile);
            for (int i = 0; i < 8; ++i) {
                Sample* const out = dst.data + (static_cast<ptrdiff_t>(r0 + i) * dst.stride) + c0;
                ptrdiff_t const eight_rows = ptrdiff_t{8} * dst.stride;
                dir512_store_tile_row<0>(out, tile[i], columns);
                dir512_store_tile_row<1>(out + eight_rows, tile[i], columns);
                dir512_store_tile_row<2>(out + (2 * eight_rows), tile[i], columns);
                dir512_store_tile_row<3>(out + (3 * eight_rows), tile[i], columns);
            }
        }
    }
}

// ---- Zone 2

// The first column of row r that the above edge predicts. AVM: `base_min_diff` (the lanes below
// it come from the left).
[[nodiscard]] int dir512_z2_first_above_column(int row, int dx, int mrl_index) {
    int const base0 = (-(row + 1 + mrl_index) * dx) >> dir512_frac_bits;
    return std::max(0, -1 - mrl_index - base0);
}

// The IDIF filter of the 32 lanes from `start` of an edge, the first `skip` of which are not
// read: they lie before the first sample of the edge and the other prediction replaces them.
[[nodiscard]] __m512i dir512_idif_32_from(
    Sample const* p,
    int skip,
    Dir512Taps const& taps,
    __m512i max_value
) {
    if (skip <= 0) {
        return dir512_idif_32<false>(p, ~__mmask32{0}, taps, max_value);
    }
    if (skip >= dir512_lanes) {
        return _mm512_setzero_si512();
    }
    return dir512_idif_32<true>(p, ~lanes_mask_16(static_cast<size_t>(skip)), taps, max_value);
}

// The tile at (c0, r0) of zone 2 and what its left prediction reads.
struct Dir512LeftTile {
    Sample const* left_edge = nullptr;
    int c0 = 0;
    int r0 = 0;
    DirectionalStep step;
    int mrl_index = 0;
    __m512i max_value{};
};

// Group `g` of the left prediction of the tile: the 8 columns 8g to 8g + 7, each 32 rows from
// `r0`, transposed so that lane k of `group[i]` holds row 8k + i.
void dir512_z2_left_group(Dir512LeftTile const& tile, int g, __m512i* group) {
    __m512i column[8];
    for (int j = 0; j < 8; ++j) {
        int const y = -(tile.c0 + (8 * g) + j + 1 + tile.mrl_index) * tile.step.dy;
        int const start = (y >> dir512_frac_bits) + tile.r0;
        column[j] = dir512_idif_32_from(
            tile.left_edge + start,
            -1 - tile.mrl_index - start,
            dir512_taps_of(dir512_phase_of(y)),
            tile.max_value
        );
    }
    dir512_transpose_8x8(column, group);
}

// The prediction from the left edge of the tile, row by row in `rows[32]`: the 32 columns, each
// 32 rows from `r0`, in four groups of eight transposed with 8x8 transposes, and the groups side
// by side with the 128-bit lane shuffles of a 4x4 transpose.
void dir512_z2_left_tile(Dir512LeftTile const& tile, __m512i* rows) {
    // Group g, row i of its transpose: lane k holds row 8k + i of columns 8g to 8g + 7.
    __m512i group[4][8];
    for (int g = 0; g < 4; ++g) {
        dir512_z2_left_group(tile, g, group[g]);
    }
    for (int i = 0; i < 8; ++i) {
        __m512i const low0 = _mm512_shuffle_i64x2(group[0][i], group[1][i], 0x44);
        __m512i const high0 = _mm512_shuffle_i64x2(group[0][i], group[1][i], 0xEE);
        __m512i const low1 = _mm512_shuffle_i64x2(group[2][i], group[3][i], 0x44);
        __m512i const high1 = _mm512_shuffle_i64x2(group[2][i], group[3][i], 0xEE);
        rows[i] = _mm512_shuffle_i64x2(low0, low1, 0x88);
        rows[8 + i] = _mm512_shuffle_i64x2(low0, low1, 0xDD);
        rows[16 + i] = _mm512_shuffle_i64x2(high0, high1, 0x88);
        rows[24 + i] = _mm512_shuffle_i64x2(high0, high1, 0xDD);
    }
}

// The lanes of row `r` in the tile at column `c0` that the left edge predicts, the lanes below
// the first column of the row the above edge predicts.
[[nodiscard]] int dir512_z2_left_lanes(
    bool need_left,
    bool need_above,
    int r,
    int c0,
    int dx,
    int mrl_index
) {
    if (!need_left) {
        return 0;
    }
    if (!need_above) {
        return dir512_lanes;
    }
    return std::clamp(dir512_z2_first_above_column(r, dx, mrl_index) - c0, 0, dir512_lanes);
}

void dir512_z2_idif(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
) {
    int const width = dst.width;
    int const height = dst.height;
    Sample const* const above_edge = dir512_origin(above);
    Sample const* const left_edge = dir512_origin(left);
    __m512i const max_value = _mm512_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    [[gnu::uninitialized]] __m512i from_left[dir512_lanes];
    for (int r0 = 0; r0 < height; r0 += dir512_lanes) {
        for (int c0 = 0; c0 < width; c0 += dir512_lanes) {
            bool const need_above =
                dir512_z2_first_above_column(r0, step.dx, mrl_index) < c0 + dir512_lanes;
            bool const need_left =
                dir512_z2_first_above_column(r0 + dir512_lanes - 1, step.dx, mrl_index) > c0;
            if (need_left) {
                dir512_z2_left_tile(
                    Dir512LeftTile{
                        .left_edge = left_edge,
                        .c0 = c0,
                        .r0 = r0,
                        .step = step,
                        .mrl_index = mrl_index,
                        .max_value = max_value,
                    },
                    from_left
                );
            }
            for (int i = 0; i < dir512_lanes; ++i) {
                int const r = r0 + i;
                // The lanes below `left_lanes` come from the left edge.
                int const left_lanes =
                    dir512_z2_left_lanes(need_left, need_above, r, c0, step.dx, mrl_index);
                __m512i out;
                if (left_lanes == dir512_lanes) {
                    out = from_left[i];
                } else {
                    int const x = -(r + 1 + mrl_index) * step.dx;
                    int const start = (x >> dir512_frac_bits) + c0;
                    __m512i const from_above = dir512_idif_32_from(
                        above_edge + start,
                        left_lanes,
                        dir512_taps_of(dir512_phase_of(x)),
                        max_value
                    );
                    out = left_lanes == 0 ? from_above
                                          : _mm512_mask_blend_epi16(
                                                lanes_mask_16(static_cast<size_t>(left_lanes)),
                                                from_above,
                                                from_left[i]
                                            );
                }
                zz_storeu_512(dst.data + (static_cast<ptrdiff_t>(r) * dst.stride) + c0, out);
            }
        }
    }
}

// ---- IBP blends

// AVM: the band of a row or column in the IBP weight table (intra_directional.cpp's ibp_band):
// samples are grouped by 1, 2 or 4 for sizes up to 16, 32 and 64.
[[nodiscard]] constexpr int dir512_band_shift(int size) {
    return size / 32;
}

[[nodiscard]] constexpr int dir512_band_count(int size) {
    return size >> dir512_band_shift(size);
}

// The band of each of the 32 columns of a vector, for the band shifts 1 (32 columns) and 2 (64).
constexpr std::array<std::array<int16_t, dir512_lanes>, 3> dir512_band_of_lane = [] {
    std::array<std::array<int16_t, dir512_lanes>, 3> table{};
    for (size_t shift = 1; shift < table.size(); ++shift) {
        for (size_t i = 0; i < dir512_lanes; ++i) {
            table[shift][i] = static_cast<int16_t>(i >> shift);
        }
    }
    return table;
}();

// dst = round((dst * w + second * (128 - w)) / 128) of 32 lanes.
[[nodiscard]] __m512i dir512_blend_32(__m512i first, __m512i second, __m512i weight) {
    __m512i const other =
        _mm512_sub_epi16(_mm512_set1_epi16(static_cast<int16_t>(ibp_weight_max)), weight);
    __m512i const rounding = _mm512_set1_epi32(1 << (ibp_weight_shift - 1));
    __m512i lo = _mm512_madd_epi16(
        _mm512_unpacklo_epi16(first, second),
        _mm512_unpacklo_epi16(weight, other)
    );
    __m512i hi = _mm512_madd_epi16(
        _mm512_unpackhi_epi16(first, second),
        _mm512_unpackhi_epi16(weight, other)
    );
    lo = _mm512_srli_epi32(_mm512_add_epi32(lo, rounding), ibp_weight_shift);
    hi = _mm512_srli_epi32(_mm512_add_epi32(hi, rounding), ibp_weight_shift);
    return _mm512_packus_epi32(lo, hi);
}

template<bool Z3>
void dir512_ibp_blend(
    IbpWeights const& weights,
    int mode_index,
    PlaneView dst,
    ConstPlaneView second
) {
    int const width = dst.width;
    int const height = dst.height;
    auto const mode = static_cast<size_t>(mode_index);
    int const row_bands = dir512_band_count(height);
    int const column_bands = dir512_band_count(width);
    // The weights of the row bands by the column bands, for this mode.
    [[gnu::uninitialized]] Sample slice[ibp_weight_size][ibp_weight_size];
    for (int rb = 0; rb < row_bands; ++rb) {
        for (int cb = 0; cb < column_bands; ++cb) {
            auto const& entry = Z3 ? weights[static_cast<size_t>(cb)][static_cast<size_t>(rb)]
                                   : weights[static_cast<size_t>(rb)][static_cast<size_t>(cb)];
            // AVM reads the weight as uint8_t.
            slice[rb][cb] = static_cast<uint8_t>(entry[mode]);
        }
    }
    int const shift = dir512_band_shift(width);
    // The bands of a vector, and the permutation that repeats each by the band's width.
    int const vector_bands = dir512_lanes >> shift;
    __mmask32 const band_mask = lanes_mask_16(static_cast<size_t>(vector_bands));
    __m512i const band_of = zz_loadu_512(dir512_band_of_lane[static_cast<size_t>(shift)].data());
    for (int r = 0; r < height; ++r) {
        Sample* const out = dst.data + (static_cast<ptrdiff_t>(r) * dst.stride);
        Sample const* const other = second.data + (static_cast<ptrdiff_t>(r) * second.stride);
        Sample const* const bands = slice[r >> dir512_band_shift(height)];
        for (int c = 0; c < width; c += dir512_lanes) {
            __m512i const weight = _mm512_permutexvar_epi16(
                band_of,
                _mm512_maskz_loadu_epi16(band_mask, bands + (c >> shift))
            );
            zz_storeu_512(
                out + c,
                dir512_blend_32(zz_loadu_512(out + c), zz_loadu_512(other + c), weight)
            );
        }
    }
}

} // namespace

void predict_directional_z1_idif(
    PlaneView dst,
    ConstIntraEdge above,
    int dx,
    int mrl_index,
    BitDepth depth
) {
    if (dst.width < dir512_lanes) {
        avx2::predict_directional_z1_idif(dst, above, dx, mrl_index, depth);
        return;
    }
    dir512_z1_idif(dst, above, dx, mrl_index, depth);
}

void predict_directional_z2_idif(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
) {
    if (dst.width < dir512_lanes || dst.height < dir512_lanes) {
        avx2::predict_directional_z2_idif(dst, above, left, step, mrl_index, depth);
        return;
    }
    dir512_z2_idif(dst, above, left, step, mrl_index, depth);
}

void predict_directional_z3_idif(
    PlaneView dst,
    ConstIntraEdge left,
    int dy,
    int mrl_index,
    BitDepth depth
) {
    if (dst.height < dir512_lanes) {
        avx2::predict_directional_z3_idif(dst, left, dy, mrl_index, depth);
        return;
    }
    dir512_z3_idif(dst, left, dy, mrl_index, depth);
}

void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    if (dst.width < dir512_lanes) {
        avx2::blend_ibp_z1(weights, mode_index, dst, second);
        return;
    }
    dir512_ibp_blend<false>(weights, mode_index, dst, second);
}

void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    if (dst.width < dir512_lanes) {
        avx2::blend_ibp_z3(weights, mode_index, dst, second);
        return;
    }
    dir512_ibp_blend<true>(weights, mode_index, dst, second);
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
