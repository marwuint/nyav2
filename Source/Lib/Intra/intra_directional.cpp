// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/reconintra.c (av2_highbd_dr_prediction_z{1,2,3}_c and
// their _idif_c forms, highbd_dr_predictor, highbd_dr_predictor_idif,
// highbd_second_dr_predictor, highbd_second_dr_predictor_idif,
// av2_highbd_ibp_dr_prediction_z{1,3}_c), av2/common/reconintra.h (av2_get_dx,
// av2_get_dy), av2/common/av2_common_int.h (init_ibp_info, av2_dr_prediction_z1_info),
// av2/common/warped_motion.h (div_lut, resolve_divisor_32).

#include "Intra/intra_directional.hpp"

#include "Intra/intra_directional_tables.hpp"

#include <algorithm>
#include <bit>

namespace nyav2 {

namespace {

// AVM: the 1/64 sample position of the directional predictors (frac_bits).
constexpr int frac_bits = 6;

// AVM: POWER_DR_INTERP_FILTER.
constexpr int interp_filter_bits = 7;

// AVM: the sample scale of positions, 1 << frac_bits.
constexpr int frac_scale = 64;

[[nodiscard]] constexpr int pow2(int bits) {
    return static_cast<int>(1U << static_cast<unsigned>(bits));
}

// AVM's `value >> bits` on int: floor(value / 2^bits), also for negative values.
[[nodiscard]] constexpr int shift_right(int value, int bits) {
    int const divisor = pow2(bits);
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

// AVM: ROUND_POWER_OF_TWO.
[[nodiscard]] constexpr int round_shift(int value, int bits) {
    return shift_right(value + (pow2(bits) / 2), bits);
}

[[nodiscard]] constexpr int derivative(int angle) {
    return dr_intra_derivative[static_cast<size_t>(angle)];
}

// AVM: DIV_LUT_BITS, DIV_LUT_PREC_BITS and div_lut, which is 2^16 / (128 + i) rounded to
// nearest. The oracle test checks that rule against every entry of AVM's table.
constexpr int div_lut_bits = 7;
constexpr int div_lut_prec_bits = 9;

constexpr int div_lut_num = 128; // AVM: DIV_LUT_NUM, 1 << DIV_LUT_BITS

constexpr std::array<uint16_t, div_lut_num + 1> div_lut = [] {
    std::array<uint16_t, div_lut_num + 1> lut{};
    auto const numerator = static_cast<uint32_t>(pow2(div_lut_bits + div_lut_prec_bits));
    for (size_t i = 0; i < lut.size(); ++i) {
        auto const d = static_cast<uint32_t>(div_lut_num + i);
        lut[i] = static_cast<uint16_t>((numerator + (d / 2)) / d);
    }
    return lut;
}();

// AVM: resolve_divisor_32. Returns y with 1 / d ~= y / 2^shift.
[[nodiscard]] constexpr int resolve_divisor_32(uint32_t d, int& shift) {
    shift = std::bit_width(d) - 1;
    auto const e = static_cast<int>(d - std::bit_floor(d));
    int const f = shift > div_lut_bits ? round_shift(e, shift - div_lut_bits)
                                       : e * pow2(div_lut_bits - shift);
    shift += div_lut_prec_bits;
    return div_lut[static_cast<size_t>(f)];
}

// AVM: mode_to_angle_map for V_PRED, D67_PRED and D45_PRED, and ANGLE_STEP.
constexpr int v_angle = 90;
constexpr int d67_angle = 67;
constexpr int d45_angle = 45;
constexpr int angle_step = 3;

// AVM: init_ibp_info_per_mode and av2_dr_prediction_z1_info.
constexpr void add_ibp_mode(IbpWeights& weights, int mode_angle, int delta) {
    int const angle = mode_angle + (delta * angle_step);
    auto const mode_index = ibp_angle_to_mode_index[static_cast<size_t>(angle)];
    int const dy = derivative(90 - angle);
    for (int r = 0; r < ibp_weight_size; ++r) {
        for (int c = 0; c < ibp_weight_size; ++c) {
            int const y = dy * (c + 1);
            auto const dist = static_cast<uint32_t>(((r + 1) * frac_scale) + y);
            int shift = 0;
            int const div = resolve_divisor_32(dist, shift);
            shift -= div_lut_bits;
            weights[static_cast<size_t>(r)][static_cast<size_t>(c)][mode_index] =
                static_cast<uint16_t>(round_shift(y * div, shift));
        }
    }
}

// AVM: init_ibp_info.
constexpr IbpWeights make_ibp_weights() {
    IbpWeights weights{};
    for (auto& row : weights) {
        for (auto& cell : row) {
            cell.fill(static_cast<uint16_t>(ibp_weight_max));
        }
    }
    for (int const mode_angle : {v_angle, d67_angle, d45_angle}) {
        add_ibp_mode(weights, mode_angle, -2);
    }
    for (int const delta : {0, 2}) {
        add_ibp_mode(weights, d67_angle, delta);
        add_ibp_mode(weights, d45_angle, delta);
    }
    return weights;
}

constexpr IbpWeights ibp_weight_table = make_ibp_weights();

// The 2-tap interpolation of the plain kernels.
[[nodiscard]] Sample interpolate(ConstIntraEdge edge, int base, int shift) {
    int const val = (edge[base] * (32 - shift)) + (edge[base + 1] * shift);
    return static_cast<Sample>(round_shift(val, 5));
}

// The 4-tap IDIF interpolation, clipped to the bit depth.
[[nodiscard]] Sample interpolate_idif(ConstIntraEdge edge, int base, int shift, BitDepth depth) {
    auto const& taps = dr_interp_filter[static_cast<size_t>(shift)];
    int const val = (taps[0] * edge[base - 1]) + (taps[1] * edge[base]) + (taps[2] * edge[base + 1])
                    + (taps[3] * edge[base + 2]);
    int const max = max_sample(depth);
    return static_cast<Sample>(std::clamp(round_shift(val, interp_filter_bits), 0, max));
}

// AVM: `position >> frac_bits`, the whole samples of a position.
[[nodiscard]] int whole(int position) {
    return shift_right(position, frac_bits);
}

// AVM: `(position & 0x3F) >> 1`, the 1/32 sample phase of a position.
[[nodiscard]] int phase(int position) {
    return (position - (whole(position) * frac_scale)) / 2;
}

void fill_rows_from(PlaneView dst, int first_row, Sample value) {
    for (int r = first_row; r < dst.height; ++r) {
        std::ranges::fill(dst.row(r), value);
    }
}

// Zone 2 has one body for both interpolations; `Interp` maps (edge, base, shift) to a
// sample.
template<typename Interp>
void zone2(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    Interp interp
) {
    int const min_base_x = -1 - mrl_index;
    for (int r = 0; r < dst.height; ++r) {
        auto const row = dst.row(r);
        for (int c = 0; c < dst.width; ++c) {
            int const x = (c * frac_scale) - ((r + 1 + mrl_index) * step.dx);
            int const base_x = whole(x);
            if (base_x >= min_base_x) {
                row[static_cast<size_t>(c)] = interp(above, base_x, phase(x));
            } else {
                int const y = (r * frac_scale) - ((c + 1 + mrl_index) * step.dy);
                row[static_cast<size_t>(c)] = interp(left, whole(y), phase(y));
            }
        }
    }
}

} // namespace

int directional_dx(int angle) {
    if (angle > 0 && angle < 90) {
        return derivative(angle);
    }
    if (angle > 90 && angle < 180) {
        return derivative(180 - angle);
    }
    return 1;
}

int directional_dy(int angle) {
    if (angle > 90 && angle < 180) {
        return derivative(angle - 90);
    }
    if (angle > 180 && angle < 270) {
        return derivative(270 - angle);
    }
    return 1;
}

void predict_directional_z1(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index) {
    int const max_base_x = directional_max_base(dst.width, dst.height, mrl_index);
    for (int r = 0; r < dst.height; ++r) {
        int const x = dx * (1 + mrl_index + r);
        int const shift = phase(x);
        int base = whole(x);
        if (base >= max_base_x) {
            fill_rows_from(dst, r, above[max_base_x]);
            return;
        }
        auto const row = dst.row(r);
        for (int c = 0; c < dst.width; ++c, ++base) {
            row[static_cast<size_t>(c)] =
                base < max_base_x ? interpolate(above, base, shift) : above[max_base_x];
        }
    }
}

void predict_directional_z2(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index
) {
    zone2(dst, above, left, step, mrl_index, interpolate);
}

void predict_directional_z3(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index) {
    int const max_base_y = directional_max_base(dst.width, dst.height, mrl_index);
    for (int c = 0; c < dst.width; ++c) {
        int const y = dy * (1 + mrl_index + c);
        int const shift = phase(y);
        int base = whole(y);
        for (int r = 0; r < dst.height; ++r, ++base) {
            dst.row(r)[static_cast<size_t>(c)] =
                base < max_base_y ? interpolate(left, base, shift) : left[max_base_y];
        }
    }
}

void predict_directional_z1_idif(
    PlaneView dst,
    ConstIntraEdge above,
    int dx,
    int mrl_index,
    BitDepth depth
) {
    int const max_base_x = directional_max_base(dst.width, dst.height, mrl_index);
    for (int r = 0; r < dst.height; ++r) {
        int const x = dx * (1 + mrl_index + r);
        int const shift = phase(x);
        int base = whole(x);
        if (base > max_base_x) {
            fill_rows_from(dst, r, above[max_base_x]);
            return;
        }
        auto const row = dst.row(r);
        for (int c = 0; c < dst.width; ++c, ++base) {
            row[static_cast<size_t>(c)] = base <= max_base_x
                                              ? interpolate_idif(above, base, shift, depth)
                                              : above[max_base_x];
        }
    }
}

void predict_directional_z2_idif(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
) {
    auto const interp = [depth](ConstIntraEdge edge, int base, int shift) {
        return interpolate_idif(edge, base, shift, depth);
    };
    zone2(dst, above, left, step, mrl_index, interp);
}

void predict_directional_z3_idif(
    PlaneView dst,
    ConstIntraEdge left,
    int dy,
    int mrl_index,
    BitDepth depth
) {
    int const max_base_y = directional_max_base(dst.width, dst.height, mrl_index);
    for (int c = 0; c < dst.width; ++c) {
        int const y = dy * (1 + mrl_index + c);
        int const shift = phase(y);
        int base = whole(y);
        for (int r = 0; r < dst.height; ++r, ++base) {
            dst.row(r)[static_cast<size_t>(c)] =
                base <= max_base_y ? interpolate_idif(left, base, shift, depth) : left[max_base_y];
        }
    }
}

void predict_directional(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    int angle,
    int mrl_index,
    BitDepth depth
) {
    int const dx = directional_dx(angle);
    int const dy = directional_dy(angle);
    if (angle < 90) {
        predict_directional_z1(dst, above, dx, mrl_index);
    } else if (angle > 90 && angle < 180) {
        predict_directional_z2(dst, above, left, {.dx = dx, .dy = dy}, mrl_index);
    } else if (angle > 180) {
        predict_directional_z3(dst, left, dy, mrl_index);
    } else if (angle == 90) {
        predict_v(dst, above.from_origin(), left.from_origin(), depth);
    } else {
        predict_h(dst, above.from_origin(), left.from_origin(), depth);
    }
}

void predict_directional_idif(
    PlaneView dst,
    IntraEdge above,
    IntraEdge left,
    int angle,
    int mrl_index,
    BitDepth depth
) {
    int const dx = directional_dx(angle);
    int const dy = directional_dy(angle);
    int const max_base = directional_max_base(dst.width, dst.height, mrl_index);
    int const min_base_z2 = -(1 + mrl_index);
    if (angle < 90) {
        above[max_base + 1] = above[max_base];
        above[max_base + 2] = above[max_base];
        predict_directional_z1_idif(dst, above, dx, mrl_index, depth);
    } else if (angle > 90 && angle < 180) {
        above[min_base_z2 - 1] = above[min_base_z2];
        left[min_base_z2 - 1] = left[min_base_z2];
        if (mrl_index == 0) {
            above[dst.width] = above[dst.width - 1];
            left[dst.height] = left[dst.height - 1];
        }
        predict_directional_z2_idif(dst, above, left, {.dx = dx, .dy = dy}, mrl_index, depth);
    } else if (angle > 180) {
        left[max_base + 1] = left[max_base];
        left[max_base + 2] = left[max_base];
        predict_directional_z3_idif(dst, left, dy, mrl_index, depth);
    } else if (angle == 90) {
        predict_v(dst, above.from_origin(), left.from_origin(), depth);
    } else {
        predict_h(dst, above.from_origin(), left.from_origin(), depth);
    }
}

IbpWeights const& ibp_weights() {
    return ibp_weight_table;
}

int ibp_mode_index(int angle) {
    return ibp_angle_to_mode_index[static_cast<size_t>(angle)];
}

bool ibp_mode_is_enabled(int mode_index) {
    return ibp_mode_enabled[static_cast<size_t>(mode_index)];
}

void predict_ibp_second(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, int angle) {
    if (angle < 90) {
        predict_directional_z3(dst, left, derivative(90 - angle), 0);
    } else {
        predict_directional_z1(dst, above, derivative(angle - 180), 0);
    }
}

void predict_ibp_second_idif(
    PlaneView dst,
    IntraEdge above,
    IntraEdge left,
    int angle,
    BitDepth depth
) {
    int const max_base = directional_max_base(dst.width, dst.height, 0);
    if (angle < 90) {
        left[max_base + 1] = left[max_base];
        left[max_base + 2] = left[max_base];
        predict_directional_z3_idif(dst, left, derivative(90 - angle), 0, depth);
    } else {
        above[max_base + 1] = above[max_base];
        above[max_base + 2] = above[max_base];
        predict_directional_z1_idif(dst, above, derivative(angle - 180), 0, depth);
    }
}

namespace {

// AVM: the band of a row or column in the IBP weight table. Blocks up to 16 samples use
// one band per sample, larger blocks group 2 or 4 samples.
[[nodiscard]] size_t ibp_band(int pos, int size) {
    return static_cast<size_t>(pos / pow2(size / 32));
}

[[nodiscard]] Sample ibp_blend(Sample first, Sample second, uint16_t stored_weight) {
    // AVM reads the weight as uint8_t.
    int const weight = static_cast<uint8_t>(stored_weight);
    int const blend = (first * weight) + (second * (ibp_weight_max - weight));
    return static_cast<Sample>(round_shift(blend, ibp_weight_shift));
}

} // namespace

void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    auto const mode = static_cast<size_t>(mode_index);
    for (int r = 0; r < dst.height; ++r) {
        auto const row = dst.row(r);
        auto const second_row = second.row(r);
        auto const& band = weights[ibp_band(r, dst.height)];
        for (size_t c = 0; c < row.size(); ++c) {
            auto const weight = band[ibp_band(static_cast<int>(c), dst.width)][mode];
            row[c] = ibp_blend(row[c], second_row[c], weight);
        }
    }
}

void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) {
    auto const mode = static_cast<size_t>(mode_index);
    for (int r = 0; r < dst.height; ++r) {
        auto const row = dst.row(r);
        auto const second_row = second.row(r);
        size_t const row_band = ibp_band(r, dst.height);
        for (size_t c = 0; c < row.size(); ++c) {
            auto const weight = weights[ibp_band(static_cast<int>(c), dst.width)][row_band][mode];
            row[c] = ibp_blend(row[c], second_row[c], weight);
        }
    }
}

} // namespace nyav2
