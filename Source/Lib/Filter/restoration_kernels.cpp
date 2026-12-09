// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/restoration.c, av2/common/convolve.c,
// av2/common/pc_wiener_filters.h
#include "Filter/restoration_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

// AV2 spec 7.20.3 (tap tables)
std::array<NonsepTap, 33> const wienerns_taps_y = std::to_array<NonsepTap>({
    {1, 0, 0},   {-1, 0, 0},   {0, 1, 1},   {0, -1, 1},  {2, 0, 2},   {-2, 0, 2}, {0, 2, 3},
    {0, -2, 3},  {1, 1, 4},    {-1, -1, 4}, {-1, 1, 5},  {1, -1, 5},  {2, 1, 6},  {-2, -1, 6},
    {2, -1, 7},  {-2, 1, 7},   {1, 2, 8},   {-1, -2, 8}, {1, -2, 9},  {-1, 2, 9}, {3, 0, 10},
    {-3, 0, 10}, {0, 3, 11},   {0, -3, 11}, {4, 0, 12},  {-4, 0, 12}, {0, 4, 13}, {0, -4, 13},
    {3, 3, 14},  {-3, -3, 14}, {3, -3, 15}, {-3, 3, 15}, {0, 0, 16},
});

// AV2 spec 7.20.4 (Pc_Wiener_Config; the coefficient index of tap i is i >> 1)
std::array<NonsepTap, 25> const wienerns_taps_pc = std::to_array<NonsepTap>({
    {1, 0, 0},   {-1, 0, 0}, {0, 1, 1},   {0, -1, 1},  {2, 0, 2},  {-2, 0, 2}, {0, 2, 3},
    {0, -2, 3},  {1, 1, 4},  {-1, -1, 4}, {-1, 1, 5},  {1, -1, 5}, {2, 1, 6},  {-2, -1, 6},
    {2, -1, 7},  {-2, 1, 7}, {1, 2, 8},   {-1, -2, 8}, {1, -2, 9}, {-1, 2, 9}, {3, 0, 10},
    {-3, 0, 10}, {0, 3, 11}, {0, -3, 11}, {0, 0, 12},
});

// AV2 spec 7.20.3 (Wiener_Ns_Config_Uv)
std::array<NonsepTap, 13> const wienerns_taps_uv_from_uv = std::to_array<NonsepTap>({
    {1, 0, 0},
    {-1, 0, 0},
    {0, 1, 1},
    {0, -1, 1},
    {1, 1, 2},
    {-1, -1, 2},
    {-1, 1, 3},
    {1, -1, 3},
    {2, 0, 4},
    {-2, 0, 4},
    {0, 2, 5},
    {0, -2, 5},
    {0, 0, 18},
});

std::array<NonsepTap, 13> const wienerns_taps_uv_from_uvonly = std::to_array<NonsepTap>({
    {1, 0, 0},
    {-1, 0, 0},
    {0, 1, 1},
    {0, -1, 1},
    {1, 1, 2},
    {-1, -1, 2},
    {-1, 1, 3},
    {1, -1, 3},
    {2, 0, 4},
    {-2, 0, 4},
    {0, 2, 5},
    {0, -2, 5},
    {0, 0, 6},
});

// The same geometry as `wienerns_taps_uv_from_uv`, with one coefficient per tap from index 6 on
// (spec: the luma taps use coefficient i + 6).
std::array<NonsepTap, 13> const wienerns_taps_uv_from_y = std::to_array<NonsepTap>({
    {1, 0, 6},
    {-1, 0, 7},
    {0, 1, 8},
    {0, -1, 9},
    {1, 1, 10},
    {-1, -1, 11},
    {-1, 1, 12},
    {1, -1, 13},
    {2, 0, 14},
    {-2, 0, 15},
    {0, 2, 16},
    {0, -2, 17},
    {0, 0, 19},
});

NonsepReach nonsep_reach(std::span<NonsepTap const> taps) {
    NonsepReach reach;
    for (NonsepTap const& tap : taps) {
        reach.rows = std::max(reach.rows, std::abs(tap.row));
        reach.cols = std::max(reach.cols, std::abs(tap.col));
    }
    return reach;
}

NonsepFilterConfig wienerns_filter_config(bool is_uv) {
    if (is_uv) {
        return {
            .prec_bits = wienerns_prec_bits,
            .taps = std::span{wienerns_taps_uv_from_uv}.first(wienerns_taps_uv_count),
            .taps2 = std::span{wienerns_taps_uv_from_y}.first(wienerns_taps_uv_count),
            .subtract_center = true,
        };
    }
    return {
        .prec_bits = wienerns_prec_bits,
        .taps = std::span{wienerns_taps_y}.first(wienerns_taps_y_count),
        .taps2 = {},
        .subtract_center = true,
    };
}

NonsepFilterConfig wienerns_filter_config_with_center(bool is_uv) {
    NonsepFilterConfig config = wienerns_filter_config(is_uv);
    config.subtract_center = false;
    config.taps = std::span{config.taps.data(), config.taps.size() + 1};
    if (!config.taps2.empty()) {
        config.taps2 = std::span{config.taps2.data(), config.taps2.size() + 1};
    }
    return config;
}

NonsepFilterConfig pc_wiener_filter_config() {
    return {
        .prec_bits = pc_wiener_prec_bits,
        .taps = wienerns_taps_pc,
        .taps2 = {},
        .subtract_center = false,
    };
}

namespace {

// Arithmetic right shift. C++20 defines `>>` on negative values as one, as AVM relies on.
constexpr int32_t asr(int32_t value, int shift) {
    return value >> shift; // NOLINT(bugprone-signed-bitwise)
}

constexpr int32_t power_of_two(int shift) {
    return static_cast<int32_t>(1U << static_cast<unsigned>(shift));
}

// AVM ROUND_POWER_OF_TWO: adds half before the shift.
constexpr int32_t round_shift(int32_t value, int bits) {
    return asr(value + (power_of_two(bits) / 2), bits);
}

// AVM ROUND_POWER_OF_TWO_SIGNED: rounds half away from zero.
constexpr int32_t round_shift_signed(int32_t value, int bits) {
    return value < 0 ? -round_shift(-value, bits) : round_shift(value, bits);
}

constexpr Sample clip_sample(int32_t value, BitDepth depth) {
    return static_cast<Sample>(std::clamp(value, 0, static_cast<int32_t>(max_sample(depth))));
}

// The sample at `row` and `col` from the view's origin; the position may lie outside the view.
constexpr int32_t sample_at(ConstPlaneView const& view, int row, int col) {
    return view.data[(static_cast<ptrdiff_t>(row) * view.stride) + col];
}

// The taps of one plane. With `subtract_center` a tap at (0, 0) adds its coefficient as an
// offset and the others weigh the difference from the pixel, as in spec 7.20.3.
int32_t filter_plane(
    ConstPlaneView plane,
    std::span<NonsepTap const> taps,
    std::span<int16_t const> filter,
    bool subtract_center,
    std::pair<int, int> position
) {
    auto const [r, c] = position;
    int32_t const center = sample_at(plane, r, c);
    int32_t sum = 0;
    for (NonsepTap const& tap : taps) {
        if (subtract_center && tap.row == 0 && tap.col == 0) {
            sum += filter[static_cast<size_t>(tap.pos)];
            continue;
        }
        int32_t sample = sample_at(plane, r + tap.row, c + tap.col);
        if (subtract_center) {
            sample -= center;
        }
        sum += filter[static_cast<size_t>(tap.pos)] * sample;
    }
    return sum;
}

} // namespace

void convolve_nonsep_dual(
    PlaneView dst,
    ConstPlaneView src,
    ConstPlaneView src2,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) {
    for (int r = 0; r < src.height; ++r) {
        for (int c = 0; c < src.width; ++c) {
            int32_t sum = sample_at(src, r, c) * power_of_two(config.prec_bits);
            sum += filter_plane(src, config.taps, filter, config.subtract_center, {r, c});
            if (!config.taps2.empty()) {
                sum += filter_plane(src2, config.taps2, filter, config.subtract_center, {r, c});
            }
            dst.data[(static_cast<ptrdiff_t>(r) * dst.stride) + c] =
                clip_sample(round_shift_signed(sum, config.prec_bits), depth);
        }
    }
}

void convolve_nonsep(
    PlaneView dst,
    ConstPlaneView src,
    NonsepFilterConfig const& config,
    std::span<int16_t const> filter,
    BitDepth depth
) {
    convolve_nonsep_dual(dst, src, src, config, filter, depth);
}

void wienerns_downsample_luma(PlaneView dst, ConstPlaneView src, int ds_type, int ss_x, int ss_y) {
    for (int r = 0; r < dst.height; ++r) {
        for (int c = 0; c < dst.width; ++c) {
            int32_t value = 0;
            if (ss_x == 1 && ss_y == 1 && ds_type == 1) {
                value = asr(sample_at(src, 2 * r, 2 * c) + sample_at(src, (2 * r) + 1, 2 * c), 1);
            } else if (ss_x == 1 && ss_y == 1 && ds_type != 2) {
                value =
                    asr(sample_at(src, 2 * r, 2 * c) + sample_at(src, 2 * r, (2 * c) + 1)
                            + sample_at(src, (2 * r) + 1, 2 * c)
                            + sample_at(src, (2 * r) + 1, (2 * c) + 1),
                        2);
            } else {
                value = sample_at(src, (1 + ss_y) * r, (1 + ss_x) * c);
            }
            dst.data[(static_cast<ptrdiff_t>(r) * dst.stride) + c] = static_cast<Sample>(value);
        }
    }
}

namespace {

// AVM `AVM_WIENERNS_COEFF(7, b, m, 0)` is {b + 1, m * 2, 0}.
constexpr auto coeff_ranges_y = std::to_array<WienerNsCoeffRange>({
    {.bits = 6, .min = -24, .par = 0},
    {.bits = 6, .min = -24, .par = 0},
    {.bits = 5, .min = -14, .par = 0},
    {.bits = 5, .min = -14, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
});

constexpr auto coeff_ranges_uv = std::to_array<WienerNsCoeffRange>({
    {.bits = 6, .min = -24, .par = 0},
    {.bits = 6, .min = -24, .par = 0},
    {.bits = 5, .min = -14, .par = 0},
    {.bits = 5, .min = -14, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 5, .min = -16, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
    {.bits = 4, .min = -8, .par = 0},
});

// Spec Wiener_Ns_Taps_Present[2][4][18], flattened.
constexpr auto taps_present = std::to_array<uint8_t>({
    1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1,
    1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
});

} // namespace

std::span<WienerNsCoeffRange const> wienerns_coeff_ranges(bool is_uv) {
    return is_uv ? std::span<WienerNsCoeffRange const>{coeff_ranges_uv}
                 : std::span<WienerNsCoeffRange const>{coeff_ranges_y};
}

std::span<uint8_t const, wienerns_coeffs_chroma> wienerns_subset(bool is_uv, int subset) {
    constexpr size_t row_size = wienerns_coeffs_chroma;
    constexpr size_t subsets = wienerns_subsets;
    size_t const row = (is_uv ? subsets : 0U) + static_cast<size_t>(subset);
    return std::span<uint8_t const, row_size>{taps_present.data() + (row * row_size), row_size};
}

// ---------------------------------------------------------------------------------------
// AV2 spec 7.20.4

std::span<int16_t const, pc_wiener_filters_per_set> pc_wiener_filter_set(int set_index) {
    constexpr size_t count = pc_wiener_filters_per_set;
    return std::span<int16_t const, count>{
        pc_wiener_filters.data() + (static_cast<size_t>(set_index) * count),
        count
    };
}

std::span<uint8_t const, pc_wiener_lut_classes> pc_wiener_filter_selector(int set_index) {
    constexpr size_t count = pc_wiener_lut_classes;
    return std::span<uint8_t const, count>{
        pc_wiener_sub_classify.data() + (static_cast<size_t>(set_index) * count),
        count
    };
}

std::span<uint8_t const, pc_wiener_lut_classes> pc_wiener_sub_classifier(
    int num_classes,
    int set_index
) {
    constexpr size_t count = pc_wiener_lut_classes;
    auto const code = static_cast<size_t>(encode_num_filter_classes(num_classes));
    return std::span<uint8_t const, count>{
        pc_wiener_sub_classify2.data() + (((static_cast<size_t>(set_index) * 8) + code) * count),
        count
    };
}

int encode_num_filter_classes(int num_classes) {
    switch (num_classes) {
    case 16:
        return 7;
    case 12:
        return 6;
    case 8:
        return 5;
    case 6:
        return 4;
    case 4:
        return 3;
    case 3:
        return 2;
    case 2:
        return 1;
    default:
        return 0;
    }
}

int decode_num_filter_classes(int code) {
    constexpr std::array<int, 8> classes{1, 2, 3, 4, 6, 8, 12, 16};
    return classes[static_cast<size_t>(code)];
}

PcWienerQvalLut make_pc_wiener_qval_lut(int qstep, BitDepth depth) {
    // Spec get_qval_given_tskip: the step has `quant_table_bits` of fraction and a gain of
    // 2^10 over the 8-bit sample range once it is scaled to 8 bits.
    constexpr int quant_table_bits = 3;
    constexpr int qstep_shift = quant_table_bits + 10;
    constexpr int tskip_shift = 8;
    constexpr int diff_shift = qstep_shift - tskip_shift;
    int const depth_shift = bit_count(depth) - 8;
    if (depth_shift > 0) {
        qstep = round_shift_signed(qstep, depth_shift);
    }
    PcWienerQvalLut lut;
    for (int tskip = 0; tskip < 256; ++tskip) {
        int32_t const shifted = tskip * power_of_two(diff_shift);
        int32_t const product = round_shift_signed(tskip * qstep, tskip_shift);
        for (size_t i = 0; i < pc_wiener_num_features; ++i) {
            auto const& weights = pc_wiener_mode_weights[i];
            int32_t qval = (weights[0] * shifted) + (weights[1] * qstep) + (weights[2] * product);
            qval = round_shift_signed(qval, qstep_shift) + pc_wiener_mode_offsets[i];
            lut.value[static_cast<size_t>(tskip)][i] = 255 * qval;
        }
    }
    return lut;
}

namespace {

// Spec get_box_features: the feature sums of the 6x6 window that starts one sample up and left of
// a 4x4 block, and the number of blocks in it that skip the transform.
struct BoxFeatures {
    std::array<int32_t, pc_wiener_num_features> sum{};
    int32_t skip = 0;
};

// Spec get_features and get_tx_skip for the sample at (`x`, `y`) of the region. The spec limits
// `x` to two samples after the 64x64 area. A window of a 4x4 block ends at most at the column
// after the region's last, so with the widths accepted here that limit never binds.
void add_features(
    ConstPlaneView src,
    ConstByteView tskip,
    std::pair<int, int> position,
    BoxFeatures& box
) {
    auto const [x, y] = position;
    int32_t const m = sample_at(src, y, x);
    int32_t const vert = sample_at(src, y - 1, x) - (2 * m) + sample_at(src, y + 1, x);
    int32_t const anti_diag = sample_at(src, y - 1, x + 1) - (2 * m) + sample_at(src, y + 1, x - 1);
    int32_t const diag = sample_at(src, y - 1, x - 1) - (2 * m) + sample_at(src, y + 1, x + 1);
    box.sum[1] += std::abs(vert);
    box.sum[2] += std::abs(anti_diag);
    box.sum[3] += std::abs(diag);
    int const skip_x = std::clamp(x, 0, src.width - 1) / pc_wiener_block_size;
    int const skip_y = std::clamp(y, 0, src.height - 1) / pc_wiener_block_size;
    box.skip += tskip.data[(static_cast<ptrdiff_t>(skip_y) * tskip.stride) + skip_x];
}

BoxFeatures box_features(ConstPlaneView src, ConstByteView tskip, int x, int y) {
    BoxFeatures box;
    for (int dy = -pc_wiener_lead; dy <= pc_wiener_lag; ++dy) {
        for (int dx = -pc_wiener_lead; dx <= pc_wiener_lag; ++dx) {
            add_features(src, tskip, {x + dx, y + dy}, box);
        }
    }
    return box;
}

uint8_t classify_block(BoxFeatures const& box, PcWienerQvalLut const& lut, BitDepth depth) {
    int const depth_shift = bit_count(depth) - 8;
    auto const skip = static_cast<size_t>(box.skip)
                      * static_cast<size_t>(pc_wiener_normalizer[pc_wiener_num_features]);
    int lut_input = 0;
    for (size_t i = 0; i < pc_wiener_num_features; ++i) {
        int32_t const feature = round_shift(box.sum[i] * pc_wiener_normalizer[i], depth_shift);
        int32_t const qval =
            round_shift_signed(feature + lut.value[skip][i], pc_wiener_prec_feature);
        lut_input += asr(std::clamp(qval, 0, 255), 5) * power_of_two(3 * (3 - static_cast<int>(i)));
    }
    return pc_wiener_lut_to_class[static_cast<size_t>(lut_input)];
}

} // namespace

void pc_wiener_classify(
    ByteView classes,
    ConstPlaneView src,
    ConstByteView tskip,
    PcWienerQvalLut const& lut,
    BitDepth depth
) {
    for (int by = 0; by < classes.height; ++by) {
        for (int bx = 0; bx < classes.width; ++bx) {
            BoxFeatures const box =
                box_features(src, tskip, bx * pc_wiener_block_size, by * pc_wiener_block_size);
            classes.data[(static_cast<ptrdiff_t>(by) * classes.stride) + bx] =
                classify_block(box, lut, depth);
        }
    }
}

void pc_wiener_filter(
    PlaneView dst,
    ConstPlaneView src,
    ConstByteView classes,
    int set_index,
    BitDepth depth
) {
    NonsepFilterConfig const config = pc_wiener_filter_config();
    auto const filters = pc_wiener_filter_set(set_index);
    auto const selector = pc_wiener_filter_selector(set_index);
    for (int by = 0; by < classes.height; ++by) {
        for (int bx = 0; bx < classes.width; ++bx) {
            auto const cls = static_cast<size_t>(
                classes.data[(static_cast<ptrdiff_t>(by) * classes.stride) + bx]
            );
            auto const filter_number = static_cast<size_t>(selector[cls]);
            convolve_nonsep(
                dst.subview(
                    bx * pc_wiener_block_size,
                    by * pc_wiener_block_size,
                    pc_wiener_block_size,
                    pc_wiener_block_size
                ),
                src.subview(
                    bx * pc_wiener_block_size,
                    by * pc_wiener_block_size,
                    pc_wiener_block_size,
                    pc_wiener_block_size
                ),
                config,
                filters.subspan(filter_number * pc_wiener_coeffs, pc_wiener_coeffs),
                depth
            );
        }
    }
}

} // namespace nyav2
