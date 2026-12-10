// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/x86/intrapred_avx2.c (av2_highbd_dr_prediction_z1_idif_avx2,
// highbd_dr_prediction_z1_{4,8,16,32,64}xN_idif_avx2 and their internal routines,
// av2_highbd_dr_prediction_z2_idif_avx2, highbd_dr_z2_8x8_idif_avx2,
// highbd_dr_z2_16x16_idif_avx2, highbd_dr_prediction_z2_HxW_idif_avx2,
// highbd_dr_32bit_z2_8x8_tiling_idif_avx2, av2_highbd_dr_prediction_z3_idif_avx2, the
// z1-and-transpose structure of highbd_dr_prediction_z3_*_idif_avx2, highbd_clamp_epi32_avx2),
// avm_dsp/x86/lpf_common_sse2.h (highbd_transpose8x8_sse2)
//
// AVX2 variants of the IDIF directional predictors (zones 1, 2 and 3) and of the two IBP blends;
// the scalar kernels in intra_directional.cpp are their specification. What the port changes:
// - One arithmetic path for every bit depth. AVM takes 16-bit lanes for 8 bits (`mullo_epi16`
//   and saturating adds) and 32-bit lanes for 10 and 12 (`cvtepu16_epi32` and `mullo_epi32`);
//   here the four taps are two `madd_epi16` of interleaved sample pairs with the tap pairs,
//   which has 16 lanes of 32-bit sums at every depth. The clamp to [0, max] follows the
//   rounding shift: the pack saturates negative values to 0 and `min_epu16` takes the maximum;
//   AVM clamps before it adds the rounding, which gives the same samples.
// - No access outside the edges. AVM's loads read up to 16 samples past what a lane needs and,
//   in zone 2, before the first reference sample (it shuffles the garbage lanes away); this port
//   copies the samples a prediction can read, from the lowest to the highest index the scalar
//   kernel reads, to a scratch of at most 340 bytes on the stack, with the ends repeated, and
//   its loads read the scratch. The lanes the repeat feeds are the ones AVM masks: the
//   blend against `above[max_base_x]` of zones 1 and 3, the merge of the two predictions of zone 2.
// - Zone 3 is zone 1 of the transposed block, as in AVM, but in tiles of 16 rows by 8 columns
//   with the 8x8 transpose of AVM's lpf_common_sse2.h, so no size has a routine of its own
//   (AVM has one per block size, 28 for IDIF) and a block of any size AV2 has takes the same
//   tile loop.
// - Zone 2 runs in tiles of at most 16 rows by 16 columns as AVM does (`HxW` for 16 and up,
//   `8x8_tiling` for narrower blocks): the prediction from above row by row, the one from the
//   left column by column and transposed, merged by the column where a row leaves the above
//   edge. A tile skips the half no sample of it takes.
// - The IBP blends are from scratch: AVM has no AVX2 for them. The weight of a sample is a
//   table lookup by the band of its row and column; a call copies the weights of its mode, at
//   most 16 by 16, to a small array, and a row expands the weights of 16 columns by the band
//   width. The blend is a `madd` of the (first, second) sample pair with (weight, 128 - weight).

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_directional_tables.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int frac_bits = 6;

// The IDIF taps of a phase as the two sample-pair multipliers of `madd_epi16`: the taps of the
// first and second sample in one 32-bit lane, and those of the third and fourth.
struct TapPairs {
    int32_t first_second = 0;
    int32_t third_fourth = 0;
};

[[nodiscard]] constexpr int32_t pair_of(int16_t low, int16_t high) {
    return std::bit_cast<int32_t>(
        static_cast<uint32_t>(static_cast<uint16_t>(low))
        | (static_cast<uint32_t>(static_cast<uint16_t>(high)) << 16U)
    );
}

constexpr std::array<TapPairs, 32> tap_pairs = [] {
    std::array<TapPairs, 32> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        DrInterpTaps const& t = dr_interp_filter[i];
        table[i] = {.first_second = pair_of(t[0], t[1]), .third_fourth = pair_of(t[2], t[3])};
    }
    return table;
}();

struct IdifTaps {
    __m256i first_second;
    __m256i third_fourth;
};

[[nodiscard]] IdifTaps taps_of(int phase) {
    TapPairs const& t = tap_pairs[static_cast<size_t>(phase)];
    return {
        .first_second = _mm256_set1_epi32(t.first_second),
        .third_fourth = _mm256_set1_epi32(t.third_fourth),
    };
}

// AVM: `(position & 0x3F) >> 1`, the 1/32 sample phase of a position.
[[nodiscard]] int phase_of(int position) {
    return (position & ((1 << frac_bits) - 1)) >> 1;
}

// The IDIF filter of 16 samples: lane i is the filter of edge[p[i - 1]] to edge[p[i + 2]],
// rounded by 7 bits and clamped to [0, max]. AVM: the multiply, add and clamp of
// highbd_dr_prediction_z1_16xN_internal_idif_avx2 and highbd_dr_row8_32bit_idif_avx2.
[[nodiscard]] __m256i idif_16(Sample const* p, IdifTaps const& taps, __m256i max_value) {
    __m256i const a0 = yy_loadu_256(p - 1);
    __m256i const a1 = yy_loadu_256(p);
    __m256i const a2 = yy_loadu_256(p + 1);
    __m256i const a3 = yy_loadu_256(p + 2);
    __m256i const rounding = _mm256_set1_epi32(1 << 6);
    __m256i lo = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, a1), taps.first_second),
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a2, a3), taps.third_fourth)
    );
    __m256i hi = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, a1), taps.first_second),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a2, a3), taps.third_fourth)
    );
    lo = _mm256_srai_epi32(_mm256_add_epi32(lo, rounding), 7);
    hi = _mm256_srai_epi32(_mm256_add_epi32(hi, rounding), 7);
    return _mm256_min_epu16(_mm256_packus_epi32(lo, hi), max_value);
}

[[nodiscard]] __m256i iota_16() {
    return _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// A row of `lanes` (4, 8 or 16) samples.
void store_lanes(Sample* dst, __m256i v, int lanes) {
    if (lanes == 4) {
        xx_storel_64(dst, _mm256_castsi256_si128(v));
    } else if (lanes == 8) {
        xx_storeu_128(dst, _mm256_castsi256_si128(v));
    } else {
        yy_storeu_256(dst, v);
    }
}

// The reference samples of a prediction, copied so that every load of a row of 16 lanes stays in
// the scratch: edge[first] to edge[last] verbatim, `lead` samples before them and `trail` after
// them that repeat the first and last. `lead` and `trail` are multiples of 16.
constexpr int scratch_lead = 32;
constexpr int scratch_size = 360;

struct EdgeCopy {
    // The sample of edge index 0.
    Sample const* origin = nullptr;
};

[[nodiscard]] EdgeCopy copy_edge(
    Sample* scratch,
    ConstIntraEdge edge,
    int first,
    int last,
    int lead,
    int trail
) {
    Sample const* const src = edge.data + edge.lead + first;
    int const count = last - first + 1;
    __m256i const before = _mm256_set1_epi16(static_cast<int16_t>(src[0]));
    for (int i = 0; i < lead; i += 16) {
        yy_storeu_256(scratch + i, before);
    }
    std::memcpy(scratch + lead, src, static_cast<size_t>(count) * sizeof(Sample));
    __m256i const after = _mm256_set1_epi16(static_cast<int16_t>(src[count - 1]));
    for (int i = 0; i < trail; i += 16) {
        yy_storeu_256(scratch + lead + count + i, after);
    }
    return {scratch + lead - first};
}

[[nodiscard]] constexpr int round_up_16(int v) {
    return (v + 15) & ~15;
}

// ---- Zone 1

// AVM: highbd_dr_prediction_z1_*xN_idif_avx2. `above[max_base_x]` repeated from the first row
// whose base is past it, and in every lane past it before that.
void z1_idif(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth) {
    int const width = dst.width;
    int const height = dst.height;
    int const max_base_x = directional_max_base(width, height, mrl_index);
    [[gnu::uninitialized]] Sample scratch[scratch_size];
    Sample const* const edge =
        copy_edge(scratch, above, -1, max_base_x + 2, 16, round_up_16(width + 20)).origin;
    __m256i const max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const last = _mm256_set1_epi16(static_cast<int16_t>(edge[max_base_x]));
    __m256i const iota = iota_16();
    int const lanes = std::min(width, 16);
    int x = dx * (1 + mrl_index);
    for (int r = 0; r < height; ++r, x += dx) {
        int const base = x >> frac_bits;
        Sample* const row = dst.data + (r * dst.stride);
        if (base > max_base_x) {
            for (int i = r; i < height; ++i) {
                for (int c = 0; c < width; c += 16) {
                    store_lanes(dst.data + (i * dst.stride) + c, last, lanes);
                }
            }
            return;
        }
        IdifTaps const taps = taps_of(phase_of(x));
        // The lanes from `count` on are past the last base.
        int const count = max_base_x - base + 1;
        for (int c = 0; c < width; c += 16) {
            __m256i v = idif_16(edge + base + c, taps, max_value);
            if (count < c + 16) {
                __m256i const valid =
                    _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<int16_t>(count - c)), iota);
                v = _mm256_blendv_epi8(last, v, valid);
            }
            store_lanes(row + c, v, lanes);
        }
    }
}

// ---- Zone 3

// AVM: highbd_transpose8x8_sse2 (lpf_common_sse2.h).
void transpose_8x8_words(__m128i const* x, __m128i* d) {
    __m128i const a0 = _mm_unpacklo_epi16(x[0], x[1]);
    __m128i const a1 = _mm_unpacklo_epi16(x[2], x[3]);
    __m128i const a2 = _mm_unpacklo_epi16(x[4], x[5]);
    __m128i const a3 = _mm_unpacklo_epi16(x[6], x[7]);
    __m128i w0 = _mm_unpacklo_epi32(a0, a1);
    __m128i w1 = _mm_unpacklo_epi32(a2, a3);
    d[0] = _mm_unpacklo_epi64(w0, w1);
    d[1] = _mm_unpackhi_epi64(w0, w1);
    w0 = _mm_unpackhi_epi32(a0, a1);
    w1 = _mm_unpackhi_epi32(a2, a3);
    d[2] = _mm_unpacklo_epi64(w0, w1);
    d[3] = _mm_unpackhi_epi64(w0, w1);
    __m128i const b0 = _mm_unpackhi_epi16(x[0], x[1]);
    __m128i const b1 = _mm_unpackhi_epi16(x[2], x[3]);
    __m128i const b2 = _mm_unpackhi_epi16(x[4], x[5]);
    __m128i const b3 = _mm_unpackhi_epi16(x[6], x[7]);
    w0 = _mm_unpacklo_epi32(b0, b1);
    w1 = _mm_unpacklo_epi32(b2, b3);
    d[4] = _mm_unpacklo_epi64(w0, w1);
    d[5] = _mm_unpackhi_epi64(w0, w1);
    w0 = _mm_unpackhi_epi32(b0, b1);
    w1 = _mm_unpackhi_epi32(b2, b3);
    d[6] = _mm_unpacklo_epi64(w0, w1);
    d[7] = _mm_unpackhi_epi64(w0, w1);
}

// `count` samples of a row: 8 or 4 (a 4-wide block's tile).
void store_row_samples(Sample* dst, __m128i v, int count) {
    if (count == 8) {
        xx_storeu_128(dst, v);
    } else {
        xx_storel_64(dst, v);
    }
}

// AVM: highbd_dr_prediction_z3_*_idif_avx2, the zone 1 prediction of the transposed block.
void z3_idif(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth) {
    int const width = dst.width;
    int const height = dst.height;
    int const max_base_y = directional_max_base(width, height, mrl_index);
    [[gnu::uninitialized]] Sample scratch[scratch_size];
    Sample const* const edge =
        copy_edge(scratch, left, -1, max_base_y + 2, 16, round_up_16(height + 20)).origin;
    __m256i const max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const last = _mm256_set1_epi16(static_cast<int16_t>(edge[max_base_y]));
    __m256i const iota = iota_16();
    for (int c0 = 0; c0 < width; c0 += 8) {
        int const columns = std::min(8, width - c0);
        for (int r0 = 0; r0 < height; r0 += 16) {
            // A column of 16 rows for each of the 8 columns of the tile.
            __m256i column[8];
            for (int j = 0; j < 8; ++j) {
                if (j >= columns) {
                    column[j] = _mm256_setzero_si256();
                    continue;
                }
                int const y = dy * (1 + mrl_index + c0 + j);
                // A base past the last one fills the whole column; keeping it in the scratch
                // changes nothing, every lane is replaced.
                int const base = std::min(y >> frac_bits, max_base_y + 1);
                __m256i v = idif_16(edge + base + r0, taps_of(phase_of(y)), max_value);
                int const count = max_base_y - base - r0 + 1;
                if (count < 16) {
                    __m256i const valid = _mm256_cmpgt_epi16(
                        _mm256_set1_epi16(static_cast<int16_t>(std::max(count, 0))),
                        iota
                    );
                    v = _mm256_blendv_epi8(last, v, valid);
                }
                column[j] = v;
            }
            __m128i low[8];
            __m128i low_out[8];
            for (int j = 0; j < 8; ++j) {
                low[j] = _mm256_castsi256_si128(column[j]);
            }
            transpose_8x8_words(low, low_out);
            int const rows = std::min(16, height - r0);
            for (int i = 0; i < std::min(rows, 8); ++i) {
                store_row_samples(dst.data + ((r0 + i) * dst.stride) + c0, low_out[i], columns);
            }
            if (rows > 8) {
                __m128i high[8];
                __m128i high_out[8];
                for (int j = 0; j < 8; ++j) {
                    high[j] = _mm256_extracti128_si256(column[j], 1);
                }
                transpose_8x8_words(high, high_out);
                for (int i = 8; i < rows; ++i) {
                    store_row_samples(
                        dst.data + ((r0 + i) * dst.stride) + c0,
                        high_out[i - 8],
                        columns
                    );
                }
            }
        }
    }
}

// ---- Zone 2

// The 16 lanes of columns c0 to c0 + 15 of a row of a zone 2 tile, predicted from the above edge:
// base0 + c is the index of lane c. A row all of whose lanes are in the left prediction is not
// computed.
constexpr int z2_scratch_trail = 32;

// The first column of row r that the above edge predicts. AVM: `base_min_diff` (the lanes below
// it come from the left).
[[nodiscard]] int z2_first_above_column(int row, int dx, int mrl_index) {
    int const base0 = (-(row + 1 + mrl_index) * dx) >> frac_bits;
    return std::max(0, -1 - mrl_index - base0);
}

void z2_idif(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
) {
    int const width = dst.width;
    int const height = dst.height;
    int const min_base = -1 - mrl_index;
    [[gnu::uninitialized]] Sample above_scratch[scratch_size];
    [[gnu::uninitialized]] Sample left_scratch[scratch_size];
    Sample const* const above_edge =
        copy_edge(above_scratch, above, -2 - mrl_index, width, scratch_lead, z2_scratch_trail)
            .origin;
    Sample const* const left_edge =
        copy_edge(left_scratch, left, -2 - mrl_index, height, scratch_lead, z2_scratch_trail)
            .origin;
    __m256i const max_value = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m256i const iota = iota_16();
    // The first start index a tile reads: a lane below it is replaced by the other prediction.
    int const lowest_start = min_base - 15;
    for (int r0 = 0; r0 < height; r0 += 16) {
        int const rows = std::min(16, height - r0);
        for (int c0 = 0; c0 < width; c0 += 16) {
            int const columns = std::min(16, width - c0);
            int const first_row_column = z2_first_above_column(r0, step.dx, mrl_index);
            int const last_row_column = z2_first_above_column(r0 + rows - 1, step.dx, mrl_index);
            bool const need_above = first_row_column < c0 + columns;
            bool const need_left = last_row_column > c0;
            __m256i from_above[16];
            if (need_above) {
                for (int i = 0; i < rows; ++i) {
                    int const r = r0 + i;
                    int const x = -(r + 1 + mrl_index) * step.dx;
                    int const start = std::max((x >> frac_bits) + c0, lowest_start);
                    from_above[i] = idif_16(above_edge + start, taps_of(phase_of(x)), max_value);
                }
            }
            __m256i from_left[16];
            if (need_left) {
                __m256i column[16];
                for (int j = 0; j < 16; ++j) {
                    if (j >= columns) {
                        column[j] = _mm256_setzero_si256();
                        continue;
                    }
                    int const y = -(c0 + j + 1 + mrl_index) * step.dy;
                    int const start = std::max((y >> frac_bits) + r0, lowest_start);
                    column[j] = idif_16(left_edge + start, taps_of(phase_of(y)), max_value);
                }
                // The 16 by 16 transpose as four 8 by 8 ones: columns 0 to 7 and 8 to 15, rows
                // 0 to 7 and 8 to 15.
                __m128i part[8];
                __m128i part_out[8];
                __m128i first_half[16];
                for (int half = 0; half < 2; ++half) {
                    if (half * 8 >= rows) {
                        break;
                    }
                    for (int half_column = 0; half_column < 2; ++half_column) {
                        if (half_column * 8 >= columns) {
                            break;
                        }
                        for (int j = 0; j < 8; ++j) {
                            __m256i const col = column[(half_column * 8) + j];
                            part[j] = half == 0 ? _mm256_castsi256_si128(col)
                                                : _mm256_extracti128_si256(col, 1);
                        }
                        transpose_8x8_words(part, part_out);
                        for (int i = 0; i < 8; ++i) {
                            if (half_column == 0) {
                                first_half[i] = part_out[i];
                            } else {
                                from_left[(half * 8) + i] =
                                    yy_set_m128i(part_out[i], first_half[i]);
                            }
                        }
                        if (half_column == 0) {
                            for (int i = 0; i < 8; ++i) {
                                from_left[(half * 8) + i] = _mm256_zextsi128_si256(first_half[i]);
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < rows; ++i) {
                int const r = r0 + i;
                __m256i out = _mm256_setzero_si256();
                if (!need_left) {
                    out = from_above[i];
                } else if (!need_above) {
                    out = from_left[i];
                } else {
                    int const first_column =
                        std::min(z2_first_above_column(r, step.dx, mrl_index), 255);
                    __m256i const take_left = _mm256_cmpgt_epi16(
                        _mm256_set1_epi16(static_cast<int16_t>(first_column - c0)),
                        iota
                    );
                    out = _mm256_blendv_epi8(from_above[i], from_left[i], take_left);
                }
                store_lanes(dst.data + (r * dst.stride) + c0, out, columns);
            }
        }
    }
}

// ---- IBP blends

// AVM: the band of a row or column in the IBP weight table (intra_directional.cpp's ibp_band):
// samples are grouped by 1, 2 or 4 for sizes up to 16, 32 and 64.
[[nodiscard]] constexpr int band_shift(int size) {
    return size / 32;
}

[[nodiscard]] constexpr int band_count(int size) {
    return size >> band_shift(size);
}

// The 16 weights of the columns c to c + 15 (or `lanes` of them), from the band weights of a
// row of the slice: each band weight repeated by the band's width.
[[nodiscard]] __m256i expand_weights(Sample const* bands, int shift, int lanes) {
    if (lanes == 4) {
        return _mm256_zextsi128_si256(xx_loadl_64(bands));
    }
    if (lanes == 8) {
        return _mm256_zextsi128_si256(xx_loadu_128(bands));
    }
    if (shift == 0) {
        return yy_loadu_256(bands);
    }
    if (shift == 1) {
        __m128i const b = xx_loadu_128(bands);
        return yy_set_m128i(_mm_unpackhi_epi16(b, b), _mm_unpacklo_epi16(b, b));
    }
    __m128i const quad = _mm_unpacklo_epi16(xx_loadl_64(bands), xx_loadl_64(bands));
    return yy_set_m128i(_mm_unpackhi_epi32(quad, quad), _mm_unpacklo_epi32(quad, quad));
}

// dst = round((dst * w + second * (128 - w)) / 128) of 16 lanes.
[[nodiscard]] __m256i blend_16(__m256i first, __m256i second, __m256i weight) {
    __m256i const other =
        _mm256_sub_epi16(_mm256_set1_epi16(static_cast<int16_t>(ibp_weight_max)), weight);
    __m256i const rounding = _mm256_set1_epi32(1 << (ibp_weight_shift - 1));
    __m256i lo = _mm256_madd_epi16(
        _mm256_unpacklo_epi16(first, second),
        _mm256_unpacklo_epi16(weight, other)
    );
    __m256i hi = _mm256_madd_epi16(
        _mm256_unpackhi_epi16(first, second),
        _mm256_unpackhi_epi16(weight, other)
    );
    lo = _mm256_srli_epi32(_mm256_add_epi32(lo, rounding), ibp_weight_shift);
    hi = _mm256_srli_epi32(_mm256_add_epi32(hi, rounding), ibp_weight_shift);
    return _mm256_packus_epi32(lo, hi);
}

[[nodiscard]] __m256i load_blend_lanes(Sample const* src, int lanes) {
    if (lanes == 4) {
        return _mm256_zextsi128_si256(xx_loadl_64(src));
    }
    if (lanes == 8) {
        return _mm256_zextsi128_si256(xx_loadu_128(src));
    }
    return yy_loadu_256(src);
}

template<bool Z3>
void ibp_blend(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    int const width = dst.width;
    int const height = dst.height;
    auto const mode = static_cast<size_t>(mode_index);
    int const row_bands = band_count(height);
    int const column_bands = band_count(width);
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
    int const shift = band_shift(width);
    int const lanes = std::min(width, 16);
    for (int r = 0; r < height; ++r) {
        Sample* const out = dst.data + (r * dst.stride);
        Sample const* const other = second.data + (r * second.stride);
        Sample const* const bands = slice[r >> band_shift(height)];
        for (int c = 0; c < width; c += 16) {
            __m256i const weight = expand_weights(bands + (c >> shift), shift, lanes);
            store_lanes(
                out + c,
                blend_16(
                    load_blend_lanes(out + c, lanes),
                    load_blend_lanes(other + c, lanes),
                    weight
                ),
                lanes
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
    z1_idif(dst, above, dx, mrl_index, depth);
}

void predict_directional_z2_idif(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
) {
    z2_idif(dst, above, left, step, mrl_index, depth);
}

void predict_directional_z3_idif(
    PlaneView dst,
    ConstIntraEdge left,
    int dy,
    int mrl_index,
    BitDepth depth
) {
    z3_idif(dst, left, dy, mrl_index, depth);
}

void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    ibp_blend<false>(weights, mode_index, dst, second);
}

void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    ibp_blend<true>(weights, mode_index, dst, second);
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
