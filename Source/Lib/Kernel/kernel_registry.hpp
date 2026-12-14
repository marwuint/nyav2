#pragma once

// What an architecture's registration file (`Kernel/kernel_table_<arch>.cpp`) builds on and
// provides. Only the `Kernel/kernel_table*.cpp` files include this header.

#include "Dsp/hadamard.hpp"
#include "Inter/motion_search.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"

#include <span>

namespace nyav2 {

// The scalar kernels: the table every architecture's first level copies.
inline constexpr KernelTable scalar_kernel_table{
    .sad = sad,
    .sse = sse,
    .variance = variance,
    .hadamard_8x8 = hadamard_8x8,
    .satd = satd,
    .hadamard_satd = hadamard_satd,
    .min_dc_v_h_satd = min_dc_v_h_satd,
    .compute_residual = compute_residual,
    .compute_residual_sse = compute_residual_sse,
    .residual_abs_sum = residual_abs_sum,
    .downsample_2x2 = downsample_2x2,
    .sad_row_16 = sad_row_16,
    .cell_bounds = cell_bounds,
    .sad_grid = sad_grid,
    .sad_grid_row = sad_grid_row,
    .dequantize_block = dequantize_block,
    .scale_coefficients = scale_coefficients,
    .tcq_search = tcq_search,
    .tcq_block_candidates = tcq_block_candidates,
    .tcq_block_walk = tcq_block_walk,
    .coeff_error = coeff_error,
    .scan_end_scaled = scan_end_scaled,
    .round_plain_levels = round_plain_levels,
    .round_tcq_levels = round_tcq_levels,
    .tcq_indices = tcq_indices,
    .level_map_rate = level_map_rate,
    .predict_intra = scalar_intra_predictors,
    .predict_directional_z1_idif = predict_directional_z1_idif,
    .predict_directional_z2_idif = predict_directional_z2_idif,
    .predict_directional_z3_idif = predict_directional_z3_idif,
    .blend_ibp_z1 = blend_ibp_z1,
    .blend_ibp_z3 = blend_ibp_z3,
    .filter_intra_edge = filter_intra_edge,
    .dip_matrix = dip_matrix,
    .subsample_luma = subsample_luma,
    .subtract_luma_average = subtract_luma_average,
    .predict_cfl = predict_cfl,
    .predict_mhccp = predict_mhccp,
    .sample_sums = sample_sums,
    .cdef_find_dir = cdef_find_dir,
    .cdef_filter_block = cdef_filter_block,
    .cdef_pair_totals = cdef_pair_totals,
    .deblock_edge = deblock_edge,
    .ccso_filter_block = ccso_filter_block,
    .gdf_set_lap_and_cls_unit = gdf_set_lap_and_cls_unit,
    .gdf_inference_unit = gdf_inference_unit,
    .gdf_compensation_unit = gdf_compensation_unit,
    .convolve_nonsep = convolve_nonsep,
    .convolve_nonsep_dual = convolve_nonsep_dual,
    .pc_wiener_classify = pc_wiener_classify,
    .pc_wiener_filter = pc_wiener_filter,
    .filter_add = filter_add,
    .filter_finish = filter_finish,
    .forward_transform_2d = forward_transform_2d,
    .inverse_transform_2d_add = inverse_transform_2d_add,
    .forward_secondary_transform = forward_secondary_transform,
    .inverse_secondary_transform = inverse_secondary_transform,
    .convolve_horizontal = convolve_horizontal,
    .convolve_vertical = convolve_vertical,
    .convolve_vertical_distortion = convolve_vertical_distortion,
    .convolve_vertical_compound = convolve_vertical_compound,
    .compound_average = compound_average,
    .blend_compound = blend_compound,
    .blend_inter_intra = blend_inter_intra,
    .warp_affine = warp_affine,
    .warp_extended = warp_extended,
    .opfl_difference = opfl_difference,
    .opfl_gradients = opfl_gradients,
    .refinemv_sad = refinemv_sad,
    .apply_bawp = apply_bawp,
    .nn_dot = nn_dot,
    .nn_conv_row = nn_conv_row,
    .nn_dot_f32 = nn_dot_f32,
};

// One level's table as its architecture registers it.
struct LevelKernels {
    CpuLevel level = CpuLevel::Scalar;
    KernelTable const* table = nullptr;
};

// The tables of the build's architecture and its tunings. The build compiles exactly one
// `Kernel/kernel_table_<arch>.cpp`, which defines this (`Source/Lib/Kernel/meson.build`).
struct ArchKernels {
    std::span<LevelKernels const> levels;
    std::span<KernelTuning const> tunings;
};

[[nodiscard]] ArchKernels arch_kernels();

} // namespace nyav2
