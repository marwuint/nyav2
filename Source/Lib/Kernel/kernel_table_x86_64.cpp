// The kernels of the x86-64 levels, `avx2` and `avx512`, and the x86-64 tunings. The build
// compiles this file only when it builds those levels (`Source/Lib/Kernel/meson.build`).

#include "Kernel/kernel_registry.hpp"

#include <array>
#include <cstddef>

namespace nyav2 {

namespace {

// A level starts as a copy of its base (`cpu_levels`) and replaces the entries it has variants
// for, one line per entry: `table.<entry> = <level>::<fn>;`.
constexpr KernelTable avx2_table = [] {
    KernelTable table = scalar_kernel_table;
    table.sad = avx2::sad;
    table.sse = avx2::sse;
    table.variance = avx2::variance;
    table.hadamard_8x8 = avx2::hadamard_8x8;
    table.satd = avx2::satd;
    table.hadamard_satd = avx2::hadamard_satd;
    table.min_dc_v_h_satd = avx2::min_dc_v_h_satd;
    table.compute_residual = avx2::compute_residual;
    table.compute_residual_sse = avx2::compute_residual_sse;
    table.residual_abs_sum = avx2::residual_abs_sum;
    table.downsample_2x2 = avx2::downsample_2x2;
    table.sad_row_16 = avx2::sad_row_16;
    table.cell_bounds = avx2::cell_bounds;
    table.sad_grid = avx2::sad_grid;
    table.sad_grid_row = avx2::sad_grid_row;
    table.dequantize_block = avx2::dequantize_block;
    table.scale_coefficients = avx2::scale_coefficients;
    table.forward_transform_2d = avx2::forward_transform_2d;
    table.inverse_transform_2d_add = avx2::inverse_transform_2d_add;
    table.forward_secondary_transform = avx2::forward_secondary_transform;
    table.inverse_secondary_transform = avx2::inverse_secondary_transform;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Dc)] = avx2::predict_dc;
    table.predict_intra[static_cast<size_t>(IntraPredictor::DcTop)] = avx2::predict_dc_top;
    table.predict_intra[static_cast<size_t>(IntraPredictor::DcLeft)] = avx2::predict_dc_left;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Dc128)] = avx2::predict_dc_128;
    table.predict_intra[static_cast<size_t>(IntraPredictor::V)] = avx2::predict_v;
    table.predict_intra[static_cast<size_t>(IntraPredictor::H)] = avx2::predict_h;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Paeth)] = avx2::predict_paeth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Smooth)] = avx2::predict_smooth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothV)] = avx2::predict_smooth_v;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothH)] = avx2::predict_smooth_h;
    table.predict_directional_z1_idif = avx2::predict_directional_z1_idif;
    table.predict_directional_z2_idif = avx2::predict_directional_z2_idif;
    table.predict_directional_z3_idif = avx2::predict_directional_z3_idif;
    table.blend_ibp_z1 = avx2::blend_ibp_z1;
    table.blend_ibp_z3 = avx2::blend_ibp_z3;
    table.filter_intra_edge = avx2::filter_intra_edge;
    table.dip_matrix = avx2::dip_matrix;
    table.subsample_luma = avx2::subsample_luma;
    table.subtract_luma_average = avx2::subtract_luma_average;
    table.predict_cfl = avx2::predict_cfl;
    table.predict_mhccp = avx2::predict_mhccp;
    table.sample_sums = avx2::sample_sums;
    table.tcq_search = avx2::tcq_search;
    table.tcq_block_candidates = avx2::tcq_block_candidates;
    table.tcq_block_walk = avx2::tcq_block_walk;
    table.coeff_error = avx2::coeff_error;
    table.scan_end_scaled = avx2::scan_end_scaled;
    table.round_plain_levels = avx2::round_plain_levels;
    table.round_tcq_levels = avx2::round_tcq_levels;
    table.tcq_indices = avx2::tcq_indices;
    table.level_map_rate = avx2::level_map_rate;
    table.convolve_horizontal = avx2::convolve_horizontal;
    table.convolve_vertical = avx2::convolve_vertical;
    table.convolve_vertical_distortion = avx2::convolve_vertical_distortion;
    table.convolve_vertical_compound = avx2::convolve_vertical_compound;
    table.compound_average = avx2::compound_average;
    table.blend_compound = avx2::blend_compound;
    table.blend_inter_intra = avx2::blend_inter_intra;
    table.warp_affine = avx2::warp_affine;
    table.warp_extended = avx2::warp_extended;
    table.opfl_difference = avx2::opfl_difference;
    table.opfl_gradients = avx2::opfl_gradients;
    table.refinemv_sad = avx2::refinemv_sad;
    table.apply_bawp = avx2::apply_bawp;
    table.cdef_find_dir = avx2::cdef_find_dir;
    table.cdef_filter_block = avx2::cdef_filter_block;
    table.cdef_pair_totals = avx2::cdef_pair_totals;
    table.deblock_edge = avx2::deblock_edge;
    table.ccso_filter_block = avx2::ccso_filter_block;
    table.gdf_set_lap_and_cls_unit = avx2::gdf_set_lap_and_cls_unit;
    table.gdf_inference_unit = avx2::gdf_inference_unit;
    table.gdf_compensation_unit = avx2::gdf_compensation_unit;
    table.convolve_nonsep = avx2::convolve_nonsep;
    table.convolve_nonsep_dual = avx2::convolve_nonsep_dual;
    table.pc_wiener_classify = avx2::pc_wiener_classify;
    table.pc_wiener_filter = avx2::pc_wiener_filter;
    table.filter_add = avx2::filter_add;
    table.filter_finish = avx2::filter_finish;
    table.nn_dot = avx2::nn_dot;
    table.nn_conv_row = avx2::nn_conv_row;
    table.nn_dot_f32 = avx2::nn_dot_f32;
    return table;
}();

constexpr KernelTable avx512_table = [] {
    KernelTable table = avx2_table;
    table.sad = avx512::sad;
    table.sse = avx512::sse;
    table.hadamard_satd = avx512::hadamard_satd;
    table.compute_residual_sse = avx512::compute_residual_sse;
    table.residual_abs_sum = avx512::residual_abs_sum;
    table.downsample_2x2 = avx512::downsample_2x2;
    table.sad_row_16 = avx512::sad_row_16;
    table.sad_grid = avx512::sad_grid;
    table.sad_grid_row = avx512::sad_grid_row;
    table.dequantize_block = avx512::dequantize_block;
    table.scale_coefficients = avx512::scale_coefficients;
    table.coeff_error = avx512::coeff_error;
    table.scan_end_scaled = avx512::scan_end_scaled;
    table.round_tcq_levels = avx512::round_tcq_levels;
    table.tcq_block_candidates = avx512::tcq_block_candidates;
    table.tcq_block_walk = avx512::tcq_block_walk;
    table.level_map_rate = avx512::level_map_rate;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Paeth)] = avx512::predict_paeth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Smooth)] = avx512::predict_smooth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothV)] = avx512::predict_smooth_v;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothH)] = avx512::predict_smooth_h;
    table.predict_directional_z1_idif = avx512::predict_directional_z1_idif;
    table.predict_directional_z2_idif = avx512::predict_directional_z2_idif;
    table.predict_directional_z3_idif = avx512::predict_directional_z3_idif;
    table.blend_ibp_z1 = avx512::blend_ibp_z1;
    table.blend_ibp_z3 = avx512::blend_ibp_z3;
    table.dip_matrix = avx512::dip_matrix;
    table.subsample_luma = avx512::subsample_luma;
    table.subtract_luma_average = avx512::subtract_luma_average;
    table.predict_cfl = avx512::predict_cfl;
    table.predict_mhccp = avx512::predict_mhccp;
    table.sample_sums = avx512::sample_sums;
    table.compound_average = avx512::compound_average;
    table.blend_compound = avx512::blend_compound;
    table.blend_inter_intra = avx512::blend_inter_intra;
    table.convolve_horizontal = avx512::convolve_horizontal;
    table.convolve_vertical = avx512::convolve_vertical;
    table.convolve_vertical_distortion = avx512::convolve_vertical_distortion;
    table.convolve_vertical_compound = avx512::convolve_vertical_compound;
    table.deblock_edge = avx512::deblock_edge;
    table.filter_add = avx512::filter_add;
    table.filter_finish = avx512::filter_finish;
    table.ccso_filter_block = avx512::ccso_filter_block;
    table.gdf_set_lap_and_cls_unit = avx512::gdf_set_lap_and_cls_unit;
    table.gdf_inference_unit = avx512::gdf_inference_unit;
    table.cdef_filter_block = avx512::cdef_filter_block;
    table.cdef_pair_totals = avx512::cdef_pair_totals;
    table.convolve_nonsep = avx512::convolve_nonsep;
    table.convolve_nonsep_dual = avx512::convolve_nonsep_dual;
    table.apply_bawp = avx512::apply_bawp;
    table.forward_transform_2d = avx512::forward_transform_2d;
    table.inverse_transform_2d_add = avx512::inverse_transform_2d_add;
    table.forward_secondary_transform = avx512::forward_secondary_transform;
    table.inverse_secondary_transform = avx512::inverse_secondary_transform;
    table.nn_dot = avx512::nn_dot;
    table.nn_conv_row = avx512::nn_conv_row;
    table.nn_dot_f32 = avx512::nn_dot_f32;
    return table;
}();

constexpr std::array levels{
    LevelKernels{.level = CpuLevel::Avx2, .table = &avx2_table},
    LevelKernels{.level = CpuLevel::Avx512, .table = &avx512_table},
};

// Tunings: one table per microarchitecture and level, the level's table with single entries
// replaced, and one `KernelTuning` that says which CPUs run it.
constexpr std::array<KernelTuning, 0> tunings{};

} // namespace

ArchKernels arch_kernels() {
    return {.levels = levels, .tunings = tunings};
}

} // namespace nyav2
