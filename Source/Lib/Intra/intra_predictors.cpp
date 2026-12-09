// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/intrapred.c, av2/common/warped_motion.h (div_lut,
// resolve_divisor_32). AV2 smooth prediction does not use sm_weight_arrays.

#include "Intra/intra_predictors.hpp"

#include "Intra/divisor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>

namespace nyav2 {

namespace {

using detail::resolve_divisor_32;

// AVM: BLEND_WEIGHT_MAX and its log2 (blk_size_log2 lookups at 32 and 64).
constexpr int blend_weight_max = 32;
constexpr int blend_max_log2 = 5;
constexpr int blend_max_shift = 6;

// AVM: divide_round(value, bits). Rounds half up; right shift of a negative value is
// arithmetic.
[[nodiscard]] constexpr int pow2(int bits) {
    return static_cast<int>(1U << static_cast<unsigned>(bits));
}

// Arithmetic right shift: floor(value / 2^bits), also for negative values.
[[nodiscard]] constexpr int shift_right(int value, int bits) {
    int const divisor = pow2(bits);
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

[[nodiscard]] constexpr int divide_round(int value, int bits) {
    return shift_right(value + pow2(bits - 1), bits);
}

// AVM: blk_size_log2[] for the power-of-two sizes used here.
[[nodiscard]] constexpr int log2_size(int size) {
    return std::countr_zero(static_cast<unsigned>(size));
}

// AVM: BLEND_WEIGHT_MAX >> min(6, (pos << 1) >> scale).
[[nodiscard]] constexpr int blend_weight(int pos, int scale) {
    auto const shifted = (pos * 2) / pow2(scale);
    int const shift = std::min(blend_max_shift, static_cast<int>(shifted));
    return shift_right(blend_weight_max, shift);
}

[[nodiscard]] constexpr int signed_diff(Sample a, Sample b) {
    return static_cast<int16_t>(a) - static_cast<int16_t>(b);
}

[[nodiscard]] constexpr int clip_to_depth(int value, BitDepth depth) {
    return std::clamp(value, 0, static_cast<int>(max_sample(depth)));
}

void fill_rows(PlaneView dst, int value) {
    for (int r = 0; r < dst.height; ++r) {
        std::ranges::fill(dst.row(r), static_cast<Sample>(value));
    }
}

[[nodiscard]] int sum_of(std::span<Sample const> samples, int count) {
    int sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += samples[static_cast<size_t>(i)];
    }
    return sum;
}

// AVM: paeth_predictor_single.
[[nodiscard]] Sample paeth_single(Sample left, Sample top, Sample top_left) {
    int const base = top + left - top_left;
    int const p_left = std::abs(base - left);
    int const p_top = std::abs(base - top);
    int const p_top_left = std::abs(base - top_left);
    if (p_left <= p_top && p_left <= p_top_left) {
        return left;
    }
    return p_top <= p_top_left ? top : top_left;
}

// AVM: highbd_dc_predictor_rect, used for every non-square size.
void dc_rect(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) {
    int const sum = sum_of(above, dst.width) + sum_of(left, dst.height);
    int shift = 0;
    auto const scale = static_cast<uint16_t>(
        resolve_divisor_32(static_cast<uint32_t>(dst.width + dst.height), shift)
    );
    auto const rounding = static_cast<uint16_t>(pow2(shift) / 2);
    int const expected_dc = clip_to_depth(shift_right((sum * scale) + rounding, shift), depth);
    fill_rows(dst, expected_dc);
}

} // namespace

void predict_dc(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge const left_edge,
    BitDepth depth
) {
    std::span<Sample const> const above = above_edge.from_origin();
    std::span<Sample const> const left = left_edge.from_origin();
    if (dst.width != dst.height) {
        dc_rect(dst, above, left, depth);
        return;
    }
    int const count = dst.width + dst.height;
    int const sum = sum_of(above, dst.width) + sum_of(left, dst.height);
    fill_rows(dst, (sum + (count / 2)) / count);
}

void predict_dc_top(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge /*left*/,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    fill_rows(dst, (sum_of(above, dst.width) + (dst.width / 2)) / dst.width);
}

void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const left = left_edge.from_origin();
    fill_rows(dst, (sum_of(left, dst.height) + (dst.height / 2)) / dst.height);
}

void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge /*left*/,
    BitDepth depth
) {
    fill_rows(dst, 128 * pow2(bit_count(depth) - 8));
}

void predict_v(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge /*left*/,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    for (int r = 0; r < dst.height; ++r) {
        std::ranges::copy_n(above.begin(), dst.width, dst.row(r).begin());
    }
}

void predict_h(
    PlaneView dst,
    ConstIntraEdge /*above*/,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const left = left_edge.from_origin();
    for (int r = 0; r < dst.height; ++r) {
        std::ranges::fill(dst.row(r), left[static_cast<size_t>(r)]);
    }
}

void predict_paeth(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    std::span<Sample const> const left = left_edge.from_origin();
    // `above_edge[-1]`, read through the span: the operator's contract is not a constant
    // expression for GCC 17 where it initializes a const integral.
    Sample const top_left = above_edge.data[above_edge.lead - 1];
    for (int r = 0; r < dst.height; ++r) {
        std::span<Sample> const row = dst.row(r);
        for (int c = 0; c < dst.width; ++c) {
            row[static_cast<size_t>(c)] =
                paeth_single(left[static_cast<size_t>(r)], above[static_cast<size_t>(c)], top_left);
        }
    }
}

void predict_smooth(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    std::span<Sample const> const left = left_edge.from_origin();
    int const bw = dst.width;
    int const bh = dst.height;
    Sample const bl = left[static_cast<size_t>(bh)];
    Sample const tr = above[static_cast<size_t>(bw)];
    int const scale = divide_round(log2_size(bh) - 2 + log2_size(bw) - 2, 2);
    for (int r = 0; r < bh; ++r) {
        std::span<Sample> const row = dst.row(r);
        int const s_top = blend_weight(r, scale);
        Sample const l = left[static_cast<size_t>(r)];
        for (int c = 0; c < bw; ++c) {
            int const s_left = blend_weight(c, scale);
            Sample const top = above[static_cast<size_t>(c)];
            auto predv = static_cast<Sample>(
                bl + divide_round(signed_diff(top, bl) * (bh - 1 - r), log2_size(bh))
            );
            auto predh = static_cast<Sample>(
                tr + divide_round(signed_diff(l, tr) * (bw - 1 - c), log2_size(bw))
            );
            predv = static_cast<Sample>(
                predv + divide_round(signed_diff(top, predv) * s_top, blend_max_log2 + 1)
            );
            predh = static_cast<Sample>(
                predh + divide_round(signed_diff(l, predh) * s_left, blend_max_log2 + 1)
            );
            row[static_cast<size_t>(c)] = static_cast<Sample>(divide_round(predv + predh, 1));
        }
    }
}

void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    std::span<Sample const> const left = left_edge.from_origin();
    int const bw = dst.width;
    int const bh = dst.height;
    Sample const bl = left[static_cast<size_t>(bh)];
    int const scale = divide_round(log2_size(bh) - 2 + log2_size(bw) - 2, 2);
    for (int r = 0; r < bh; ++r) {
        std::span<Sample> const row = dst.row(r);
        int const s_top = blend_weight(r, scale);
        for (int c = 0; c < bw; ++c) {
            Sample const top = above[static_cast<size_t>(c)];
            auto const predv = static_cast<Sample>(
                bl + divide_round(signed_diff(top, bl) * (bh - 1 - r), log2_size(bh))
            );
            row[static_cast<size_t>(c)] = static_cast<Sample>(
                predv + divide_round(signed_diff(top, predv) * s_top, blend_max_log2 + 1)
            );
        }
    }
}

void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge const above_edge,
    ConstIntraEdge const left_edge,
    BitDepth /*depth*/
) {
    std::span<Sample const> const above = above_edge.from_origin();
    std::span<Sample const> const left = left_edge.from_origin();
    int const bw = dst.width;
    int const bh = dst.height;
    Sample const tr = above[static_cast<size_t>(bw)];
    int const scale = divide_round(log2_size(bh) - 2 + log2_size(bw) - 2, 2);
    for (int r = 0; r < bh; ++r) {
        std::span<Sample> const row = dst.row(r);
        Sample const l = left[static_cast<size_t>(r)];
        for (int c = 0; c < bw; ++c) {
            int const s_left = blend_weight(c, scale);
            auto const predh = static_cast<Sample>(
                tr + divide_round(signed_diff(l, tr) * (bw - 1 - c), log2_size(bw))
            );
            row[static_cast<size_t>(c)] = static_cast<Sample>(
                predh + divide_round(signed_diff(l, predh) * s_left, blend_max_log2 + 1)
            );
        }
    }
}

} // namespace nyav2
