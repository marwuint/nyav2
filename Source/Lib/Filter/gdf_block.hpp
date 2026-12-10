// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/gdf_block.c, av2/common/gdf_block.h, av2/common/gdf.h
//
// Guided detail filter (GDF) kernels. AV2 spec 7.20.5 "Apply GDF filter process" defines the
// result; `gdf_block.cpp` splits it the way AVM does into three kernels, each working on one
// GDF unit (a w x h luma rectangle, w and h even):
//
//   gdf_set_lap_and_cls_unit  curvature sums and filter class of every 2x2 sample group
//   gdf_inference_unit        expected coding error of every sample
//   gdf_compensation_unit     adds the scaled error to the samples
//
// The frame and stripe driver (`gdf_filter_frame` in AVM's gdf.c) is not ported here. It
// walks tiles, GDF blocks and units, copies the stripe boundary lines into the border of the
// source frame, and for every unit that is switched on calls the three kernels in the order
// above, once for the picture's quantizer index.
#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Network shape (gdf_block.h). A sample has 18 reconstruction inputs (one pair of taps each,
// above and below the sample) and 4 curvature inputs (one per direction), and each input has
// a weight per filter class.
inline constexpr int gdf_rec_inputs = 18;
inline constexpr int gdf_grd_inputs = 4;
inline constexpr int gdf_inputs = gdf_rec_inputs + gdf_grd_inputs;
inline constexpr int gdf_classes = 4;
inline constexpr int gdf_lut_indices = 3;
inline constexpr int gdf_qp_count = 6;
// `ref_dst_idx` 0 selects the intra tables, 1 to 5 the inter ones.
inline constexpr int gdf_ref_dst_count = 6;
inline constexpr int gdf_intra_lut_size = 16;
inline constexpr int gdf_inter_lut_size = 10;
inline constexpr int gdf_intra_scale = gdf_intra_lut_size / 2;
inline constexpr int gdf_inter_scale = gdf_inter_lut_size / 2;
// Largest GDF pixel scale: `gdf_pic_scale_idx + 1` with a two bit index.
inline constexpr int gdf_max_pixel_scale = 4;

// Curvature directions, in the order of AVM's `enum Direction`.
inline constexpr int gdf_num_dirs = 4;
inline constexpr int gdf_vertical = 0;
inline constexpr int gdf_horizontal = 1;
inline constexpr int gdf_diagonal0 = 2;
inline constexpr int gdf_diagonal1 = 3;

// Samples around a unit that the kernels may read: the reconstruction inputs reach six samples
// in any of the four straight directions. Kernels take the unit together with this margin as a
// single window (see `gdf_unit_extent`).
inline constexpr int gdf_border = 6;

// Offsets (row, column) of the first sample of each reconstruction input pair, relative to the
// filtered sample. `fwd` is the tap before the sample, `bwd` the tap after it, so
// `bwd[k] == -fwd[k]`. The spec's Gdf_Coords is `bwd`.
inline constexpr auto gdf_coordinates_fwd = std::to_array<std::array<int, 2>>({
    {-6, 0},
    {-5, 0},
    {-4, 0},
    {-3, 0},
    {-2, -1},
    {-2, 0},
    {-2, 1},
    {-1, -2},
    {-1, -1},
    {-1, 0},
    {-1, 1},
    {-1, 2},
    {0, -6},
    {0, -5},
    {0, -4},
    {0, -3},
    {0, -2},
    {0, -1},
});
inline constexpr auto gdf_coordinates_bwd = std::to_array<std::array<int, 2>>({
    {6, 0},
    {5, 0},
    {4, 0},
    {3, 0},
    {2, 1},
    {2, 0},
    {2, -1},
    {1, 2},
    {1, 1},
    {1, 0},
    {1, -1},
    {1, -2},
    {0, 6},
    {0, 5},
    {0, 4},
    {0, 3},
    {0, 2},
    {0, 1},
});

// Which inputs belong to the vertical, horizontal and mixed groups. AVM defines these next to
// the network and the encoder uses them; the kernels here do not.
inline constexpr std::array<int, gdf_inputs> gdf_vertical_masks{
    1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0,
};
inline constexpr std::array<int, gdf_inputs> gdf_horizontal_masks{
    0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
};
inline constexpr std::array<int, gdf_inputs> gdf_mixed_masks{
    0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
};

// Element counts of the tables below, and the number of networks they hold: one intra network
// per quantizer index, and one inter network per quantizer index and `ref_dst_idx` 1 to 5.
inline constexpr size_t gdf_alpha_size = size_t{gdf_inputs} * size_t{gdf_classes};
inline constexpr size_t gdf_weight_size = gdf_alpha_size * size_t{gdf_lut_indices};
inline constexpr size_t gdf_bias_size = size_t{gdf_classes} * size_t{gdf_lut_indices};
inline constexpr size_t gdf_intra_error_size =
    size_t{gdf_intra_lut_size} * size_t{gdf_intra_lut_size} * size_t{gdf_intra_lut_size};
inline constexpr size_t gdf_inter_error_size =
    size_t{gdf_inter_lut_size} * size_t{gdf_inter_lut_size} * size_t{gdf_inter_lut_size};
inline constexpr size_t gdf_intra_networks = size_t{gdf_qp_count};
inline constexpr size_t gdf_inter_networks = size_t{gdf_ref_dst_count - 1} * size_t{gdf_qp_count};

// Trained tables from av2/common/gdf_block.c, row-major with the upstream dimensions in the
// comments. They are generated by tools/gen_gdf_tables.py, and equal the spec's Gdf_Alpha,
// Gdf_Weight, Gdf_Bias, Gdf_Intra_Error and Gdf_Inter_Error entry for entry. The spec keeps
// the bias once per index, AVM once per class; the four values of a class row are equal.
//
// [qp][input * gdf_classes + class]; the inter table has a leading [ref_dst_idx - 1].
extern std::array<int16_t, gdf_intra_networks * gdf_alpha_size> const gdf_intra_alpha_table;
extern std::array<int16_t, gdf_inter_networks * gdf_alpha_size> const gdf_inter_alpha_table;
// [qp][index * gdf_inputs * gdf_classes + input * gdf_classes + class]
extern std::array<int16_t, gdf_intra_networks * gdf_weight_size> const gdf_intra_weight_table;
extern std::array<int16_t, gdf_inter_networks * gdf_weight_size> const gdf_inter_weight_table;
// [qp][index * gdf_classes + class]
extern std::array<int32_t, gdf_intra_networks * gdf_bias_size> const gdf_intra_bias_table;
extern std::array<int32_t, gdf_inter_networks * gdf_bias_size> const gdf_inter_bias_table;
// [qp][(first index * lut_size + second index) * lut_size + third index]
extern std::array<int8_t, gdf_intra_networks * gdf_intra_error_size> const gdf_intra_error_table;
extern std::array<int8_t, gdf_inter_networks * gdf_inter_error_size> const gdf_inter_error_table;

// The tables of one network, picked by `ref_dst_idx` (0 is intra) and `qp_idx`.
[[nodiscard]] std::span<int16_t const, gdf_alpha_size>
gdf_alpha(int ref_dst_idx, int qp_idx) NY_PRE(
    ref_dst_idx >= 0 && ref_dst_idx < gdf_ref_dst_count
) NY_PRE(qp_idx >= 0 && qp_idx < gdf_qp_count);
[[nodiscard]] std::span<int16_t const, gdf_weight_size>
gdf_weight(int ref_dst_idx, int qp_idx) NY_PRE(
    ref_dst_idx >= 0 && ref_dst_idx < gdf_ref_dst_count
) NY_PRE(qp_idx >= 0 && qp_idx < gdf_qp_count);
[[nodiscard]] std::span<int32_t const, gdf_bias_size> gdf_bias(int ref_dst_idx, int qp_idx) NY_PRE(
    ref_dst_idx >= 0 && ref_dst_idx < gdf_ref_dst_count
) NY_PRE(qp_idx >= 0 && qp_idx < gdf_qp_count);
// `gdf_intra_error_size` entries for the intra network, `gdf_inter_error_size` for an inter one.
[[nodiscard]] std::span<int8_t const> gdf_error(int ref_dst_idx, int qp_idx) NY_PRE(
    ref_dst_idx >= 0 && ref_dst_idx < gdf_ref_dst_count
) NY_PRE(qp_idx >= 0 && qp_idx < gdf_qp_count);

// Filter class of a 2x2 sample group, one byte per group.
using GdfClassView = BasicPlaneView<uint8_t>;
using ConstGdfClassView = BasicPlaneView<uint8_t const>;

// Per-group features of a unit: the 4x4 curvature sum in each direction and the filter class.
// Every view is (w / 2) x (h / 2) for a w x h unit. AVM stores each group twice in a row of
// 32-bit words so that a sample reads its group at its own column; we store it once.
struct GdfFeatures {
    std::array<PlaneView, gdf_num_dirs> lap;
    GdfClassView cls;
};

struct ConstGdfFeatures {
    std::array<ConstPlaneView, gdf_num_dirs> lap;
    ConstGdfClassView cls;

    constexpr ConstGdfFeatures() = default;

    constexpr ConstGdfFeatures(GdfFeatures const& features) // NOLINT(misc-explicit-constructor)
        : lap{features.lap[0], features.lap[1], features.lap[2], features.lap[3]}
        , cls(features.cls) {}
};

// A window that holds a unit and `gdf_border` samples around it has these dimensions for a
// unit of the given size, and the other way round. Unit sizes are even and positive.
[[nodiscard]] constexpr int gdf_window_extent(int unit_extent) {
    return unit_extent + (2 * gdf_border);
}

[[nodiscard]] constexpr bool is_gdf_window(ConstPlaneView window) {
    int const unit_width = window.width - (2 * gdf_border);
    int const unit_height = window.height - (2 * gdf_border);
    return unit_width > 0 && unit_height > 0 && unit_width % 2 == 0 && unit_height % 2 == 0;
}

// True when `features` has the (w / 2) x (h / 2) shape that a unit in `window` needs.
[[nodiscard]] constexpr bool matches_gdf_window(
    ConstGdfFeatures const& features,
    ConstPlaneView window
) {
    int const width = (window.width - (2 * gdf_border)) / 2;
    int const height = (window.height - (2 * gdf_border)) / 2;
    bool same = features.cls.width == width && features.cls.height == height;
    for (auto const& plane : features.lap) {
        same = same && plane.width == width && plane.height == height;
    }
    return same;
}

// Curvature sums and class of every 2x2 group of the unit (`gdf_set_lap_and_cls_unit_c`).
// `window` holds the reconstruction of the unit plus `gdf_border` samples on each side, where
// the samples outside the frame or stripe have been filled in by the caller. Only two samples
// of the margin are read. Samples must not exceed `max_sample(depth)`.
//
// Each sum is the 16 curvature values |2 * s - a - c| of the 4x4 samples centred on the group,
// reduced to 16 bits at 10 and 12 bits and to 14 bits at 8 bits. The spec keeps all bits at
// 12 bits, see Docs/avm-spec-divergences.md.
void gdf_set_lap_and_cls_unit(
    ConstPlaneView window,
    BitDepth depth,
    GdfFeatures const& out
) NY_PRE(is_gdf_window(window));

// Preconditions of `gdf_inference_unit`.
[[nodiscard]] constexpr bool gdf_inference_args_valid(
    ConstPlaneView window,
    int qp_idx,
    int ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView err
) {
    return is_gdf_window(window) && qp_idx >= 0 && qp_idx < gdf_qp_count && ref_dst_idx >= 0
           && ref_dst_idx < gdf_ref_dst_count && matches_gdf_window(features, window)
           && err.width == window.width - (2 * gdf_border)
           && err.height == window.height - (2 * gdf_border);
}

// Expected coding error of every sample of the unit (`gdf_inference_unit_c`). `ref_dst_idx` is
// 0 for an intra frame and 1 to 5 by the distance to the reference frames. `err` is the unit
// itself, w x h, and receives values in [-128, 127].
void gdf_inference_unit(
    ConstPlaneView window,
    BitDepth depth,
    int qp_idx,
    int ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView err
) NY_PRE(gdf_inference_args_valid(window, qp_idx, ref_dst_idx, features, err));

// Adds `err * scale` to the samples, rounded for the bit depth (`gdf_compensation_unit_c`).
// `scale` is `gdf_pic_scale_idx + 1`, 1 to 4. `rec` and `err` are the same size, and `err`
// holds values in [-128, 127], as `gdf_inference_unit` produces.
void gdf_compensation_unit(PlaneView rec, ConstResidualView err, BitDepth depth, int scale) NY_PRE(
    rec.width == err.width && rec.height == err.height
) NY_PRE(scale >= 1 && scale <= gdf_max_pixel_scale);

// The AVX2 variants (gdf_block_avx2.cpp): the same contracts and output.
namespace avx2 {

void gdf_set_lap_and_cls_unit(
    ConstPlaneView window,
    BitDepth depth,
    GdfFeatures const& out
) NY_PRE(is_gdf_window(window));

void gdf_inference_unit(
    ConstPlaneView window,
    BitDepth depth,
    int qp_idx,
    int ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView err
) NY_PRE(gdf_inference_args_valid(window, qp_idx, ref_dst_idx, features, err));

void gdf_compensation_unit(PlaneView rec, ConstResidualView err, BitDepth depth, int scale) NY_PRE(
    rec.width == err.width && rec.height == err.height
) NY_PRE(scale >= 1 && scale <= gdf_max_pixel_scale);

} // namespace avx2

// The AVX-512 variants (gdf_block_avx512.cpp): the same contracts and output.
namespace avx512 {

void gdf_set_lap_and_cls_unit(
    ConstPlaneView window,
    BitDepth depth,
    GdfFeatures const& out
) NY_PRE(is_gdf_window(window));

void gdf_inference_unit(
    ConstPlaneView window,
    BitDepth depth,
    int qp_idx,
    int ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView err
) NY_PRE(gdf_inference_args_valid(window, qp_idx, ref_dst_idx, features, err));

} // namespace avx512

// The kernels `gdf_filter_rows` runs: the scalar ones by default, the encoder's dispatch
// table's when it passes them (`gdf_kernels` in Kernel/kernel_table.hpp; Filter cannot include
// Kernel).
struct GdfKernels {
    void (*lap_and_cls)(ConstPlaneView, BitDepth, GdfFeatures const&) = gdf_set_lap_and_cls_unit;
    void (*inference)(ConstPlaneView, BitDepth, int, int, ConstGdfFeatures const&, ResidualView) =
        gdf_inference_unit;
    void (*compensation)(PlaneView, ConstResidualView, BitDepth, int) = gdf_compensation_unit;
};

} // namespace nyav2
