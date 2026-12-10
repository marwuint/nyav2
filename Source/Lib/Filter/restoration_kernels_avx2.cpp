// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/x86/highbd_wiener_convolve_avx2.c
// (round_power_of_two_signed_avx2, highbd_clamp_epi16, and the pairing of symmetric taps of
// convolve_symmetric_highbd_13tap_avx2, apply_6tap_filtering and
// av2_convolve_symmetric_dual_highbd_7plus13tap_avx2)
//
// AVX2 variants of `convolve_nonsep`, `convolve_nonsep_dual`, `pc_wiener_filter` and
// `pc_wiener_classify` (AV2 spec 7.20.3 and 7.20.4); the scalar kernels in restoration_kernels.cpp
// are their specification. What the port changes:
// - AVM has one routine per filter shape and block size (13, 16, 7 and 6 taps, 4x4 and 8x8, the
//   dual 7 plus 13 taps) and runs its C code for any other; none of them takes the signalled
//   filters of spec 7.20.3 with `subtract_center` on a luma block. This variant takes the tap
//   list of the config instead, as the scalar kernel does, for any list the scalar kernel
//   takes and any block from 1x1 to 8x8. Where AVM sums the two samples of a symmetric pair
//   first (`compute_buffer`), a run of consecutive taps with one coefficient position is one
//   term here, and two terms go through one `_mm256_madd_epi16` on interleaved samples, as
//   AVM's 16-bit pair of rows does. A term is the sum of at most two samples less the centre
//   once per sample, in 16 bits.
// - A 4 wide block filters two rows in one register (AVM's two rows of a 4x4 block); other
//   widths use one row per register, with the samples of a width that is not 4 or 8 loaded
//   through a small stack copy.
// - `pc_wiener_filter` builds its terms once for the whole region, for AVM's 4x4 blocks that
//   differ in their coefficients only.
// - The rounding is AVM's `round_power_of_two_signed_avx2`; the clamp saturates in
//   `_mm_packus_epi32` and takes the minimum with the sample maximum.
// - `pc_wiener_classify` is written from scratch: AVM computes the classifier's features for a
//   whole stripe into accumulator buffers (`av2_fill_directional_feature_accumulators_avx2`,
//   `av2_fill_tskip_feature_accumulator_avx2`), a layout this encoder's per-region kernel does
//   not have. Here every row of the region gives the three absolute gradients of its samples
//   (16 per register, in 16 bits), the rows of a block row are summed into 16 bit columns (the
//   six rows of a window sum to at most 6 * 8190), the columns of a block's window are summed
//   in scalar, and the two rows that the next block row's window shares are kept. The
//   transform-skip count and the class lookup are the scalar kernel's.
// - No access outside the views: the loads of a tap are the block's width wide, and a 4 wide
//   block with an odd number of rows loads its second row from the first.

#include "Common/bit_math.hpp"
#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/restoration_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr size_t max_terms = 48;

// One coefficient position and the offsets of up to two samples that share it (AVM's
// `pixel_offset_diffs` of a symmetric tap and its mirror). `second` is the plane of the tap:
// the samples are read from `src2` when set.
struct Term {
    int pos = 0;
    int count = 0;
    bool second = false;
    std::array<ptrdiff_t, 2> offset{};
};

struct Terms {
    std::array<Term, max_terms> term{};
    size_t count = 0;
    // The taps of (0, 0) that add their coefficient when the centre is subtracted.
    std::array<int, 4> dc_pos{};
    size_t dc_count = 0;
};

// Groups the consecutive taps of one position into terms of at most two samples.
void add_terms(
    Terms& terms,
    std::span<NonsepTap const> taps,
    ptrdiff_t stride,
    bool subtract_center,
    bool second
) {
    for (NonsepTap const& tap : taps) {
        if (subtract_center && tap.row == 0 && tap.col == 0) {
            terms.dc_pos[terms.dc_count++] = tap.pos;
            continue;
        }
        ptrdiff_t const offset = (static_cast<ptrdiff_t>(tap.row) * stride) + tap.col;
        if (terms.count > 0) {
            Term& last = terms.term[terms.count - 1];
            if (last.second == second && last.pos == tap.pos && last.count == 1) {
                last.count = 2;
                last.offset[1] = offset;
                continue;
            }
        }
        terms.term[terms.count++] = {
            .pos = tap.pos,
            .count = 1,
            .second = second,
            .offset = {offset, 0},
        };
    }
}

// AVM's ROUND_POWER_OF_TWO_SIGNED.
[[nodiscard]] __m256i round_power_of_two_signed_avx2(__m256i v_val_d, int bits) {
    __m256i const v_bias_d = _mm256_set1_epi32((1 << bits) >> 1);
    __m256i const v_sign_d = _mm256_srai_epi32(v_val_d, 31);
    __m256i const v_tmp_d = _mm256_add_epi32(_mm256_add_epi32(v_val_d, v_bias_d), v_sign_d);
    return _mm256_srai_epi32(v_tmp_d, bits);
}

// The samples of `width` columns, loaded as 8 lanes: one row, or two rows of 4 in the low and
// high halves of the register when `Width` is 4.
template<int Width>
[[nodiscard]] __m128i load_lanes(Sample const* row0, Sample const* row1, int width) {
    if constexpr (Width == 8) {
        return xx_loadu_128(row0);
    } else if constexpr (Width == 4) {
        return xx_loadh_64(row1, xx_loadl_64(row0));
    } else {
        alignas(16) std::array<Sample, 8> lanes{};
        std::memcpy(lanes.data(), row0, static_cast<size_t>(width) * sizeof(Sample));
        return xx_loadu_128(lanes.data());
    }
}

template<int Width>
void store_lanes(Sample* row0, Sample* row1, int width, __m128i value) {
    if constexpr (Width == 8) {
        xx_storeu_128(row0, value);
    } else if constexpr (Width == 4) {
        xx_storel_64(row0, value);
        if (row1 != nullptr) {
            xx_storeh_64(row1, value);
        }
    } else {
        alignas(16) std::array<Sample, 8> lanes; // NOLINT(cppcoreguidelines-pro-type-member-init)
        xx_storeu_128(lanes.data(), value);
        std::memcpy(row0, lanes.data(), static_cast<size_t>(width) * sizeof(Sample));
    }
}

struct Plan {
    Terms terms;
    // Two terms' coefficients, as the 16-bit pair `_mm256_madd_epi16` multiplies.
    std::array<int32_t, max_terms / 2> pairs{};
    int32_t dc = 0;
    int prec_bits = 0;
    bool subtract_center = false;
    bool dual = false;
};

// The coefficient of every term, from `filter`.
void set_coefficients(Plan& plan, std::span<int16_t const> filter) {
    auto const coefficient = [&](size_t i) -> uint32_t {
        if (i >= plan.terms.count) {
            return 0;
        }
        return static_cast<uint16_t>(filter[static_cast<size_t>(plan.terms.term[i].pos)]);
    };
    for (size_t p = 0; (2 * p) < plan.terms.count; ++p) {
        plan.pairs[p] = static_cast<int32_t>(coefficient(2 * p) | (coefficient((2 * p) + 1) << 16));
    }
    plan.dc = 0;
    for (size_t i = 0; i < plan.terms.dc_count; ++i) {
        plan.dc += filter[static_cast<size_t>(plan.terms.dc_pos[i])];
    }
}

[[nodiscard]] Plan make_plan(
    NonsepFilterConfig const& config,
    ptrdiff_t stride,
    ptrdiff_t stride2,
    bool dual
) {
    Plan plan;
    plan.prec_bits = config.prec_bits;
    plan.subtract_center = config.subtract_center;
    plan.dual = dual && !config.taps2.empty();
    add_terms(plan.terms, config.taps, stride, config.subtract_center, false);
    if (plan.dual) {
        add_terms(plan.terms, config.taps2, stride2, config.subtract_center, true);
    }
    return plan;
}

// One term of the 8 lanes of pixels at `at` (`at2` in the second plane): the sum of its
// samples, less the centre once for each when the centre is subtracted.
template<int Width>
[[nodiscard]] __m128i term_value(
    Term const& term,
    Sample const* at,
    Sample const* at_next,
    __m128i center,
    int width,
    bool subtract_center
) {
    __m128i value = load_lanes<Width>(at + term.offset[0], at_next + term.offset[0], width);
    if (term.count == 2) {
        value = _mm_add_epi16(
            value,
            load_lanes<Width>(at + term.offset[1], at_next + term.offset[1], width)
        );
        if (subtract_center) {
            center = _mm_add_epi16(center, center);
        }
    }
    return subtract_center ? _mm_sub_epi16(value, center) : value;
}

// Filters a block of `Width` columns (any width up to 8 when `Width` is 0) and `height` rows.
template<int Width>
void filter_block(
    Plan const& plan,
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    BitDepth depth
) {
    int const width = src.width;
    constexpr int rows_per_pass = Width == 4 ? 2 : 1;
    __m256i const dc = _mm256_set1_epi32(plan.dc);
    __m128i const zero = _mm_setzero_si128();
    __m128i const max = _mm_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    for (int r = 0; r < src.height; r += rows_per_pass) {
        // A 4 wide pass takes the next row as well, or this one again past the last row.
        bool const two_rows = rows_per_pass == 2 && r + 1 < src.height;
        ptrdiff_t const next = two_rows ? src.stride : 0;
        ptrdiff_t const next2 = two_rows ? src2.stride : 0;
        Sample const* const at = src.data + (r * src.stride);
        Sample const* const at2 = src2.data + (r * src2.stride);
        __m128i const center = load_lanes<Width>(at, at + next, width);
        __m128i const center2 = plan.dual ? load_lanes<Width>(at2, at2 + next2, width) : zero;

        // The centre sample at 2^prec_bits, and the constant of the taps at the centre.
        __m256i acc =
            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(center), plan.prec_bits), dc);
        auto const value = [&](size_t i) {
            Term const& term = plan.terms.term[i];
            if (term.second) {
                return term_value<Width>(
                    term,
                    at2,
                    at2 + next2,
                    center2,
                    width,
                    plan.subtract_center
                );
            }
            return term_value<Width>(term, at, at + next, center, width, plan.subtract_center);
        };
        for (size_t p = 0; (2 * p) < plan.terms.count; ++p) {
            __m128i const first = value(2 * p);
            __m128i const second = (2 * p) + 1 < plan.terms.count ? value((2 * p) + 1) : zero;
            __m256i const pair =
                yy_set_m128i(_mm_unpackhi_epi16(first, second), _mm_unpacklo_epi16(first, second));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pair, _mm256_set1_epi32(plan.pairs[p])));
        }

        // Round, and clip to the sample range.
        acc = round_power_of_two_signed_avx2(acc, plan.prec_bits);
        __m128i const packed =
            _mm_packus_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        __m128i const clipped = _mm_min_epu16(packed, max);
        Sample* const out = dst.data + (r * dst.stride);
        store_lanes<Width>(out, two_rows ? out + dst.stride : nullptr, width, clipped);
    }
}

void filter_blocks(
    Plan const& plan,
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    BitDepth depth
) {
    if (src.width == 8) {
        filter_block<8>(plan, dst, src, src2, depth);
    } else if (src.width == 4) {
        filter_block<4>(plan, dst, src, src2, depth);
    } else {
        filter_block<0>(plan, dst, src, src2, depth);
    }
}

// ---------------------------------------------------------------------------------------
// Classifier

constexpr std::array<int32_t, 5> normalizer = pc_wiener_normalizer;

// One window row: the absolute gradients of the samples of columns -1 to `width` of the row at
// `r0`, in three directions (vertical, anti-diagonal and diagonal; spec get_features), added
// to the 16-bit column sums. `rm`, `r0` and `rp` are the rows above, at and below, at column
// -2. The output `j` is column `j - 1`, so `n` = width + 2 outputs read samples 0 to n + 1.
constexpr int gradient_columns = pc_wiener_max_width + 2;
constexpr size_t column_capacity = 80; // gradient_columns rounded up to 16

using ColumnSums = std::array<std::array<uint16_t, column_capacity>, 3>;

void accumulate_row(Sample const* rm, Sample const* r0, Sample const* rp, int n, ColumnSums& sums) {
    // The samples of the last outputs are copied, so that no load reaches past column
    // `width` + 1 (sample n + 1).
    int const full = n >= 18 ? ((n - 2) / 16) * 16 : 0;
    for (int j = 0; j < full; j += 16) {
        __m256i const above = yy_loadu_256(rm + j + 1);
        __m256i const below = yy_loadu_256(rp + j + 1);
        __m256i const m2 = _mm256_slli_epi16(yy_loadu_256(r0 + j + 1), 1);
        __m256i const vert = _mm256_sub_epi16(_mm256_add_epi16(above, below), m2);
        __m256i const anti =
            _mm256_sub_epi16(_mm256_add_epi16(yy_loadu_256(rm + j + 2), yy_loadu_256(rp + j)), m2);
        __m256i const diag =
            _mm256_sub_epi16(_mm256_add_epi16(yy_loadu_256(rm + j), yy_loadu_256(rp + j + 2)), m2);
        auto const add = [&](size_t k, __m256i gradient) {
            uint16_t* const out = sums[k].data() + j;
            yy_storeu_256(out, _mm256_add_epi16(yy_loadu_256(out), _mm256_abs_epi16(gradient)));
        };
        add(0, vert);
        add(1, anti);
        add(2, diag);
    }
    if (full < n) {
        // Up to 17 more outputs, from at most 19 samples of each row.
        constexpr size_t tail_capacity = 40;
        alignas(32) std::array<Sample, tail_capacity> above{};
        alignas(32) std::array<Sample, tail_capacity> mid{};
        alignas(32) std::array<Sample, tail_capacity> below{};
        auto const count = static_cast<size_t>(n + 2 - full);
        std::memcpy(above.data(), rm + full, count * sizeof(Sample));
        std::memcpy(mid.data(), r0 + full, count * sizeof(Sample));
        std::memcpy(below.data(), rp + full, count * sizeof(Sample));
        for (int j = 0; j < n - full; j += 16) {
            __m256i const m2 = _mm256_slli_epi16(yy_loadu_256(mid.data() + j + 1), 1);
            __m256i const vert = _mm256_sub_epi16(
                _mm256_add_epi16(
                    yy_loadu_256(above.data() + j + 1),
                    yy_loadu_256(below.data() + j + 1)
                ),
                m2
            );
            __m256i const anti = _mm256_sub_epi16(
                _mm256_add_epi16(
                    yy_loadu_256(above.data() + j + 2),
                    yy_loadu_256(below.data() + j)
                ),
                m2
            );
            __m256i const diag = _mm256_sub_epi16(
                _mm256_add_epi16(
                    yy_loadu_256(above.data() + j),
                    yy_loadu_256(below.data() + j + 2)
                ),
                m2
            );
            auto const add = [&](size_t k, __m256i gradient) {
                uint16_t* const out = sums[k].data() + full + j;
                yy_storeu_256(out, _mm256_add_epi16(yy_loadu_256(out), _mm256_abs_epi16(gradient)));
            };
            add(0, vert);
            add(1, anti);
            add(2, diag);
        }
    }
}

void add_sums(ColumnSums& sum, ColumnSums const& other) {
    for (size_t k = 0; k < 3; ++k) {
        for (size_t j = 0; j < column_capacity; j += 16) {
            yy_storeu_256(
                sum[k].data() + j,
                _mm256_add_epi16(yy_loadu_256(sum[k].data() + j), yy_loadu_256(other[k].data() + j))
            );
        }
    }
}

// Round2(value, bits) of AVM's ROUND_POWER_OF_TWO, for bits of at least 0.
[[nodiscard]] constexpr int32_t round2(int32_t value, int bits) {
    return (value + ((1 << bits) >> 1)) >> bits;
}

// The class of one block from its feature sums and its transform-skip count (spec
// get_features and the quantizer-dependent thresholds; the scalar kernel's `classify_block`).
uint8_t classify_block(
    std::array<int32_t, pc_wiener_num_features> const& sum,
    int32_t skip_count,
    PcWienerQvalLut const& lut,
    int depth_shift
) {
    auto const skip =
        static_cast<size_t>(skip_count) * static_cast<size_t>(normalizer[pc_wiener_num_features]);
    uint32_t lut_input = 0;
    for (size_t i = 0; i < pc_wiener_num_features; ++i) {
        int32_t const feature = round2(sum[i] * normalizer[i], depth_shift);
        int32_t const value = feature + lut.value[skip][i];
        int32_t const qval = value < 0 ? -round2(-value, pc_wiener_prec_feature)
                                       : round2(value, pc_wiener_prec_feature);
        lut_input += static_cast<uint32_t>(std::clamp(qval, 0, 255) >> 5)
                     << (3 * (pc_wiener_num_features - 1 - i));
    }
    return pc_wiener_lut_to_class[lut_input];
}

} // namespace

void pc_wiener_classify(
    ByteView const classes,
    ConstPlaneView const src,
    ConstByteView const tskip,
    PcWienerQvalLut const& lut,
    BitDepth const depth
) {
    int const n = src.width + 2;
    auto const row = [&](int y) {
        return src.data + (static_cast<ptrdiff_t>(y) * src.stride) - 2;
    };
    // Adds the gradients of window row `y`.
    auto const add_row = [&](int y, ColumnSums& sums) {
        accumulate_row(row(y - 1), row(y), row(y + 1), n, sums);
    };
    // The sums of the two rows that two block rows share, kept for the next.
    ColumnSums head{};
    add_row(-1, head);
    add_row(0, head);
    for (int by = 0; by < classes.height; ++by) {
        ColumnSums total = head;
        ColumnSums tail{};
        add_row((4 * by) + 1, total);
        add_row((4 * by) + 2, total);
        add_row((4 * by) + 3, tail);
        add_row((4 * by) + 4, tail);
        add_sums(total, tail);
        head = tail;
        // The transform-skip flags of the 6x6 window of a block: the window covers the block
        // and one sample of the blocks around it, and clamps to the region, so a flag counts
        // 1 (the rows above and below) or 4 times in each direction.
        std::array<int32_t, (pc_wiener_max_width / pc_wiener_block_size) + 2> mixed{};
        for (int bx = 0; bx < classes.width; ++bx) {
            auto const flag = [&](int dy) {
                int const y = std::clamp(by + dy, 0, tskip.height - 1);
                return tskip.data[(static_cast<ptrdiff_t>(y) * tskip.stride) + bx];
            };
            mixed[static_cast<size_t>(bx) + 1] = flag(-1) + (4 * flag(0)) + flag(1);
        }
        mixed[0] = mixed[1];
        mixed[static_cast<size_t>(classes.width) + 1] = mixed[static_cast<size_t>(classes.width)];
        int const depth_shift = bit_count(depth) - 8;
        for (int bx = 0; bx < classes.width; ++bx) {
            std::array<int32_t, pc_wiener_num_features> sum{};
            for (size_t k = 0; k < 3; ++k) {
                int32_t value = 0;
                for (int j = 0; j < 6; ++j) {
                    value += total[k][(4 * static_cast<size_t>(bx)) + static_cast<size_t>(j)];
                }
                sum[k + 1] = value;
            }
            auto const b = static_cast<size_t>(bx);
            classes.data[(static_cast<ptrdiff_t>(by) * classes.stride) + bx] =
                classify_block(sum, mixed[b] + (4 * mixed[b + 1]) + mixed[b + 2], lut, depth_shift);
        }
    }
}

void convolve_nonsep(
    PlaneView const dst,
    ConstPlaneView const src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> const filter,
    BitDepth const depth
) {
    Plan plan = make_plan(config, src.stride, src.stride, false);
    set_coefficients(plan, filter);
    filter_blocks(plan, dst, src, src, depth);
}

void convolve_nonsep_dual(
    PlaneView const dst,
    ConstPlaneView const src,
    ConstPlaneView const src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> const filter,
    BitDepth const depth
) {
    Plan plan = make_plan(config, src.stride, src2.stride, true);
    set_coefficients(plan, filter);
    filter_blocks(plan, dst, src, src2, depth);
}

void pc_wiener_filter(
    PlaneView const dst,
    ConstPlaneView const src,
    ConstByteView const classes,
    int const set_index,
    BitDepth const depth
) {
    NonsepFilterConfig const config = pc_wiener_filter_config();
    auto const filters = pc_wiener_filter_set(set_index);
    auto const selector = pc_wiener_filter_selector(set_index);
    Plan plan = make_plan(config, src.stride, src.stride, false);
    for (int by = 0; by < classes.height; ++by) {
        for (int bx = 0; bx < classes.width; ++bx) {
            auto const cls = static_cast<size_t>(
                classes.data[(static_cast<ptrdiff_t>(by) * classes.stride) + bx]
            );
            auto const filter_number = static_cast<size_t>(selector[cls]);
            set_coefficients(
                plan,
                filters.subspan(filter_number * pc_wiener_coeffs, pc_wiener_coeffs)
            );
            ConstPlaneView const block = src.subview(
                bx * pc_wiener_block_size,
                by * pc_wiener_block_size,
                pc_wiener_block_size,
                pc_wiener_block_size
            );
            filter_block<4>(
                plan,
                dst.subview(
                    bx * pc_wiener_block_size,
                    by * pc_wiener_block_size,
                    pc_wiener_block_size,
                    pc_wiener_block_size
                ),
                block,
                block,
                depth
            );
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
