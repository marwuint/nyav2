// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/gdf_block.c, av2/common/gdf_block.h, av2/common/gdf.h
#include "Filter/gdf_block.hpp"

#include "Common/sample.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

namespace {

// Samples are 10 bit inside the network: lower bit depths are scaled up to 10 bits.
inline constexpr int gdf_inp_prec = 10;
// The curvature input is divided by 2^4 before it is clipped.
inline constexpr int gdf_grd_divisor = 16;
// Input values are clipped to this signed range after the two taps are added.
inline constexpr int gdf_inp_max = 511;
inline constexpr int gdf_inp_min = -512;
// Weights have five fractional bits on top of the ten bit input.
inline constexpr int gdf_idx_divisor = 32768;
inline constexpr int gdf_idx_divisor_half = gdf_idx_divisor / 2;
// The error tables hold 12-bit sample units.
inline constexpr int gdf_err_precision = 12;

[[nodiscard]] constexpr int pixel_shift(BitDepth depth) {
    return gdf_inp_prec - std::min(bit_count(depth), gdf_inp_prec);
}

// Samples of a unit and its margin. `at(0, 0)` is the unit's top-left sample, and `y` and `x`
// may reach `gdf_border` samples outside the unit.
class GdfWindow {
  public:
    explicit GdfWindow(ConstPlaneView window)
        : data_(window.data)
        , stride_(window.stride) {}

    [[nodiscard]] int at(int y, int x) const {
        return data_[((y + gdf_border) * stride_) + x + gdf_border];
    }

  private:
    Sample const* data_;
    ptrdiff_t stride_;
};

// Curvature |2 * b - a - c| of direction `dir` at the sample (y, x), where a and c are the
// neighbours on each side (spec `grad[d]`).
[[nodiscard]] int curvature(GdfWindow const& rec, int dir, int y, int x) {
    int dy = 0;
    int dx = 0;
    if (dir == gdf_vertical) {
        dy = 1;
    } else if (dir == gdf_horizontal) {
        dx = 1;
    } else if (dir == gdf_diagonal0) {
        dy = 1;
        dx = 1;
    } else {
        dy = -1;
        dx = 1;
    }
    return std::abs((rec.at(y, x) * 2) - rec.at(y - dy, x - dx) - rec.at(y + dy, x + dx));
}

[[nodiscard]] size_t table_group(int ref_dst_idx, int qp_idx) {
    // Intra tables have no ref_dst_idx dimension, inter ones start at ref_dst_idx 1.
    int const group = ref_dst_idx == 0 ? qp_idx : ((ref_dst_idx - 1) * gdf_qp_count) + qp_idx;
    return static_cast<size_t>(group);
}

template<typename T, size_t Count>
[[nodiscard]] std::span<T const, Count> select(
    std::span<T const> intra,
    std::span<T const> inter,
    int ref_dst_idx,
    int qp_idx
) {
    auto const group = table_group(ref_dst_idx, qp_idx);
    auto const table = ref_dst_idx == 0 ? intra : inter;
    return table.subspan(group * Count, Count).template first<Count>();
}

// Round2Signed(value, 15) on a product that fits in an int. The shifted operands are never
// negative, so the shift is a division.
[[nodiscard]] int round_signed(int value) {
    if (value > 0) {
        return (value + gdf_idx_divisor_half) / gdf_idx_divisor;
    }
    return -((-value + gdf_idx_divisor_half) / gdf_idx_divisor);
}

} // namespace

std::span<int16_t const, gdf_alpha_size> gdf_alpha(int ref_dst_idx, int qp_idx) {
    return select<int16_t, gdf_alpha_size>(
        gdf_intra_alpha_table,
        gdf_inter_alpha_table,
        ref_dst_idx,
        qp_idx
    );
}

std::span<int16_t const, gdf_weight_size> gdf_weight(int ref_dst_idx, int qp_idx) {
    return select<int16_t, gdf_weight_size>(
        gdf_intra_weight_table,
        gdf_inter_weight_table,
        ref_dst_idx,
        qp_idx
    );
}

std::span<int32_t const, gdf_bias_size> gdf_bias(int ref_dst_idx, int qp_idx) {
    return select<int32_t, gdf_bias_size>(
        gdf_intra_bias_table,
        gdf_inter_bias_table,
        ref_dst_idx,
        qp_idx
    );
}

std::span<int8_t const> gdf_error(int ref_dst_idx, int qp_idx) {
    auto const group = table_group(ref_dst_idx, qp_idx);
    if (ref_dst_idx == 0) {
        return std::span<int8_t const>(gdf_intra_error_table)
            .subspan(group * gdf_intra_error_size, gdf_intra_error_size);
    }
    return std::span<int8_t const>(gdf_inter_error_table)
        .subspan(group * gdf_inter_error_size, gdf_inter_error_size);
}

// AV2 spec 7.20.5, the grad and gdfCls derivation.
void gdf_set_lap_and_cls_unit(ConstPlaneView window, BitDepth depth, GdfFeatures const& out) {
    GdfWindow const rec(window);
    int const unit_width = window.width - (2 * gdf_border);
    int const unit_height = window.height - (2 * gdf_border);
    // The sums keep 16 bits at 10 and 12 bits, and fewer at 8 bits (AVM's `clip_mask`).
    uint32_t const clip_mask = (1U << static_cast<unsigned>(16 - pixel_shift(depth))) - 1U;

    for (int row = 0; row < unit_height / 2; ++row) {
        for (int col = 0; col < unit_width / 2; ++col) {
            std::array<uint32_t, gdf_num_dirs> sums{};
            for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
                uint32_t sum = 0;
                for (int dy = 0; dy < 4; ++dy) {
                    for (int dx = 0; dx < 4; ++dx) {
                        sum += static_cast<uint32_t>(curvature(
                            rec,
                            static_cast<int>(dir),
                            (2 * row) - 1 + dy,
                            (2 * col) - 1 + dx
                        ));
                    }
                }
                sums[dir] = sum & clip_mask;
                PlaneView const& lap = out.lap.at(dir);
                lap.data[(row * lap.stride) + col] = static_cast<Sample>(sums[dir]);
            }
            unsigned cls = sums[gdf_vertical] > sums[gdf_horizontal] ? 0U : 1U;
            cls |= sums[gdf_diagonal0] > sums[gdf_diagonal1] ? 0U : 2U;
            out.cls.data[(row * out.cls.stride) + col] = static_cast<uint8_t>(cls);
        }
    }
}

// AV2 spec 7.20.5, the loop over the samples of the unit up to the Gdf_*_Error lookup.
void gdf_inference_unit(
    ConstPlaneView window,
    BitDepth depth,
    int qp_idx,
    int ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView err
) {
    GdfWindow const rec(window);
    int const unit_width = window.width - (2 * gdf_border);
    int const unit_height = window.height - (2 * gdf_border);
    int const input_scale = static_cast<int>(1U << static_cast<unsigned>(pixel_shift(depth)));
    bool const is_intra = ref_dst_idx == 0;
    int const scale = is_intra ? gdf_intra_scale : gdf_inter_scale;

    auto const alpha = gdf_alpha(ref_dst_idx, qp_idx);
    auto const weight = gdf_weight(ref_dst_idx, qp_idx);
    auto const bias = gdf_bias(ref_dst_idx, qp_idx);
    auto const error_table = gdf_error(ref_dst_idx, qp_idx);

    for (int y = 0; y < unit_height; ++y) {
        for (int x = 0; x < unit_width; ++x) {
            size_t const cls = features.cls.data[((y / 2) * features.cls.stride) + (x / 2)];
            std::array<int, gdf_lut_indices> sums{};
            for (size_t input = 0; input < gdf_inputs; ++input) {
                size_t const offset = (input * gdf_classes) + cls;
                int const limit = alpha[offset];
                int combined = 0;
                if (input < gdf_rec_inputs) {
                    auto const& fwd = gdf_coordinates_fwd[input];
                    auto const& bwd = gdf_coordinates_bwd[input];
                    int const centre = rec.at(y, x);
                    int const before = (rec.at(y + fwd[0], x + fwd[1]) - centre) * input_scale;
                    int const after = (rec.at(y + bwd[0], x + bwd[1]) - centre) * input_scale;
                    combined = std::clamp(before, -limit, limit) + std::clamp(after, -limit, limit);
                } else {
                    auto const& lap = features.lap.at(input - gdf_rec_inputs);
                    // The curvature is not negative, so the division equals a shift.
                    int const value =
                        (static_cast<int>(lap.data[((y / 2) * lap.stride) + (x / 2)]) * input_scale)
                        / gdf_grd_divisor;
                    combined = std::clamp(value, -limit, limit);
                }
                combined = std::clamp(combined, gdf_inp_min, gdf_inp_max);
                for (size_t idx = 0; idx < gdf_lut_indices; ++idx) {
                    sums[idx] +=
                        combined
                        * static_cast<int>(weight[(idx * gdf_inputs * gdf_classes) + offset]);
                }
            }
            size_t position = 0;
            for (size_t idx = 0; idx < gdf_lut_indices; ++idx) {
                int const value =
                    round_signed((sums[idx] + bias[(idx * gdf_classes) + cls]) * scale);
                position = (position * static_cast<size_t>(scale) * 2)
                           + static_cast<size_t>(std::clamp(value, -scale, scale - 1) + scale);
            }
            err.data[(y * err.stride) + x] =
                static_cast<Residual>(static_cast<int>(error_table[position]));
        }
    }
}

// AV2 spec 7.20.5, the final Clip1 of the loop over the samples.
void gdf_compensation_unit(PlaneView rec, ConstResidualView err, BitDepth depth, int scale) {
    int const err_shift = gdf_err_precision - bit_count(depth);
    // The rounded operands are never negative, so the shift is a division.
    int const divisor = static_cast<int>(1U << static_cast<unsigned>(err_shift));
    int const half = divisor / 2;
    int const max = max_sample(depth);
    for (int y = 0; y < rec.height; ++y) {
        for (int x = 0; x < rec.width; ++x) {
            // The error lies in [-128, 127] and the scale is at most 4, so the product fits the
            // 16-bit variable that AVM keeps it in.
            int const scaled = scale * err.data[(y * err.stride) + x];
            int const rounded =
                scaled > 0 ? (scaled + half) / divisor : -((-scaled + half) / divisor);
            Sample& sample = rec.data[(y * rec.stride) + x];
            sample = static_cast<Sample>(std::clamp(rounded + sample, 0, max));
        }
    }
}

} // namespace nyav2
