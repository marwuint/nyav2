// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/loopfilter.c, avm_dsp/loopfilter.h
#include "Filter/deblock_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>

namespace nyav2 {

namespace {

inline constexpr int deblock_df_shift = 8;
inline constexpr int deblock_df_6_thresh = 4;
inline constexpr int deblock_df_8_thresh = 3;
// AVM shifts by FILT_8_THRESH_SHIFT (3) and DF_Q_THRESH_SHIFT (4). The operands below are never
// negative, so the shifts are written as division and multiplication by the same powers of two.
inline constexpr int deblock_filt_8_thresh_divisor = 8;
inline constexpr int deblock_df_q_thresh_scale = 16;
inline constexpr int deblock_end_dir_divisor = 16;

// Arithmetic right shift. C++20 defines `>>` on negative values as an arithmetic shift, as
// AVM relies on.
constexpr int asr(int value, int shift) {
    return value >> shift; // NOLINT(bugprone-signed-bitwise)
}

// ROUND_POWER_OF_TWO on a signed value, for a shift of at least 1.
constexpr int round_power_of_two(int value, int shift) {
    int const half = static_cast<int>(1U << static_cast<unsigned>(shift - 1));
    return asr(value + half, shift);
}

// Table lookup by a non-negative int index.
template<size_t N>
constexpr int lookup(std::array<int, N> const& table, int index) {
    return table[static_cast<size_t>(index)];
}

// Clips to [0, max_sample(depth)] (AVM's clip_pixel_highbd).
int clip_pixel(int value, BitDepth depth) {
    return std::clamp(value, 0, static_cast<int>(max_sample(depth)));
}

// Filters one line across the edge (AVM's filt_generic_asym_highbd). `s` is the first sample
// on the q side, `pitch` steps across the edge, and the thresholds and lossless flags come from
// `params`.
void filter_generic_asym(
    DeblockEdgeParams const& params,
    int const width_neg,
    int const width_pos,
    Sample* const s,
    ptrdiff_t const pitch
) {
    if (width_neg < 1) {
        return;
    }
    if (width_pos < 1) {
        return;
    }

    int const width = std::max(width_neg, width_pos);
    int delta_m2 = ((3 * (s[0] - s[-pitch])) - (s[pitch] - s[-2 * pitch])) * 4;

    int const q_thresh_clamp = params.q_thresh * lookup(deblock_q_thresh_mults, width - 1);
    delta_m2 = std::clamp(delta_m2, -q_thresh_clamp, q_thresh_clamp);

    if (!params.is_lossless_neg) {
        int const delta_m2_neg = delta_m2 * lookup(deblock_w_mult, width_neg - 1);
        for (int i = 0; i < width_neg; i++) {
            Sample& sample = s[(-i - 1) * pitch];
            sample = static_cast<Sample>(clip_pixel(
                sample + round_power_of_two(delta_m2_neg * (width_neg - i), 3 + deblock_df_shift),
                params.depth
            ));
        }
    }
    if (!params.is_lossless_pos) {
        int const delta_m2_pos = delta_m2 * lookup(deblock_w_mult, width_pos - 1);
        for (int i = 0; i < width_pos; i++) {
            Sample& sample = s[i * pitch];
            sample = static_cast<Sample>(clip_pixel(
                sample - round_power_of_two(delta_m2_pos * (width_pos - i), 3 + deblock_df_shift),
                params.depth
            ));
        }
    }
}

// Deviation of the samples just inside the edge from a line of slope `k`, on the negative
// side. `t` is the same line of the fourth sample along the edge (AVM's `end_dir` tests).
int neg_end_deviation(
    Sample const* const s,
    Sample const* const t,
    ptrdiff_t const pitch,
    int const k
) {
    return (std::abs((s[-pitch] - s[(-k - 1) * pitch]) - (k * (s[-pitch] - s[-2 * pitch])))
            + std::abs((t[-pitch] - t[(-k - 1) * pitch]) - (k * (t[-pitch] - t[-2 * pitch]))) + 1)
           / 2;
}

// Deviation of the samples just past the edge from a line of slope `k`, on the positive side.
int pos_end_deviation(
    Sample const* const s,
    Sample const* const t,
    ptrdiff_t const pitch,
    int const k
) {
    return (std::abs((s[0] - s[k * pitch]) - (k * (s[0] - s[pitch])))
            + std::abs((t[0] - t[k * pitch]) - (k * (t[0] - t[pitch]))) + 1)
           / 2;
}

// AVM's filt_choice_highbd. `s` is the first sample of the segment, `t` the fourth, and
// `pitch` steps across the edge.
int filter_choice(
    Sample const* const s,
    ptrdiff_t const pitch,
    Sample const* const t,
    DeblockEdgeParams const& params
) {
    int const q_thresh = params.q_thresh;
    int const side_thresh = params.side_thresh;
    if (q_thresh == 0 || side_thresh == 0) {
        return 0;
    }

    int const max_samples_neg = params.filt_width_neg == 0 ? 0 : (params.filt_width_neg / 2) - 1;
    int const max_samples_pos = (params.filt_width_pos / 2) - 1;

    if (max_samples_pos < 1 || max_samples_pos < max_samples_neg) {
        return 0;
    }

    // Second derivatives of the two outermost lines on each side, averaged over `s` and `t`.
    // The values fit in 16 bits for samples of up to 12 bits, so AVM's int16 storage does not
    // change them.
    int const sd_m2 = (std::abs(s[-3 * pitch] - (2 * s[-2 * pitch]) + s[-pitch])
                       + std::abs(t[-3 * pitch] - (2 * t[-2 * pitch]) + t[-pitch]) + 1)
                      / 2;
    int const sd_p1 = (std::abs(s[0] - (2 * s[pitch]) + s[2 * pitch])
                       + std::abs(t[0] - (2 * t[pitch]) + t[2 * pitch]) + 1)
                      / 2;

    // Testing for 1 sample modification
    bool mask = sd_m2 > side_thresh || sd_p1 > side_thresh;
    if (mask) {
        return 0;
    }
    if (max_samples_pos == 1) {
        return 1;
    }

    // Testing for 2 sample modification
    int const side_thresh2 = side_thresh / 4;
    int const sd_m1 = (std::abs(s[-2 * pitch] - (2 * s[-pitch]) + s[0])
                       + std::abs(t[-2 * pitch] - (2 * t[-pitch]) + t[0]) + 1)
                      / 2;
    int const sd_0 = (std::abs(s[-pitch] - (2 * s[0]) + s[pitch])
                      + std::abs(t[-pitch] - (2 * t[0]) + t[pitch]) + 1)
                     / 2;

    mask = sd_m2 > side_thresh2 || sd_p1 > side_thresh2
           || (sd_m1 + sd_0) > q_thresh * deblock_df_6_thresh;
    if (mask) {
        return 1;
    }

    // Testing 3 sample modification
    int const side_thresh3 = side_thresh / deblock_filt_8_thresh_divisor;
    int const end_dir_thresh3 = (side_thresh * 3) / deblock_end_dir_divisor;

    mask = sd_m2 > side_thresh3 || sd_p1 > side_thresh3
           || (sd_m1 + sd_0) > q_thresh * deblock_df_8_thresh;
    if (max_samples_neg > 2) {
        mask = mask || neg_end_deviation(s, t, pitch, 3) > end_dir_thresh3;
    }
    mask = mask || pos_end_deviation(s, t, pitch, 3) > end_dir_thresh3;

    if (mask) {
        return 2;
    }
    if (max_samples_pos == 3) {
        return 3;
    }

    // Testing 4 sample modification and above
    int const transition = (sd_m1 + sd_0) * deblock_df_q_thresh_scale;

    for (int dist = 4; dist < deblock_max_filter_taps + 1; dist += 2) {
        int const q_thresh4 = q_thresh * lookup(deblock_q_first, dist - 4);
        int const end_dir_thresh = (side_thresh * dist) / deblock_end_dir_divisor;
        // AVM reads one sample less on each side for a length of 8, so the taps use 7.
        int const reach = dist == 8 ? 7 : dist;

        mask = transition > q_thresh4;
        if (max_samples_neg >= reach) {
            mask = mask || neg_end_deviation(s, t, pitch, reach) > end_dir_thresh;
        }
        mask = mask || pos_end_deviation(s, t, pitch, reach) > end_dir_thresh;

        if (mask) {
            return dist == 4 ? dist - 1 : dist - 2;
        }
        if (max_samples_pos <= dist) {
            return (dist / 2) * 2;
        }
    }
    return deblock_max_filter_taps;
}

} // namespace

int deblock_filter_choice(
    EdgeDirection const dir,
    PlaneView const edge,
    DeblockEdgeParams const& params
) {
    ptrdiff_t const across = dir == EdgeDirection::Horizontal ? edge.stride : 1;
    ptrdiff_t const along = dir == EdgeDirection::Horizontal ? 1 : edge.stride;
    return filter_choice(edge.data, across, edge.data + (3 * along), params);
}

void deblock_edge(EdgeDirection const dir, PlaneView const edge, DeblockEdgeParams const& params) {
    ptrdiff_t const across = dir == EdgeDirection::Horizontal ? edge.stride : 1;
    ptrdiff_t const along = dir == EdgeDirection::Horizontal ? 1 : edge.stride;
    int const filter = deblock_filter_choice(dir, edge, params);
    int const filt_neg = (params.filt_width_neg / 2) - 1;

    for (int i = 0; i < 4; ++i) {
        filter_generic_asym(
            params,
            std::min(filter, filt_neg),
            filter,
            edge.data + (i * along),
            across
        );
    }
}

} // namespace nyav2
