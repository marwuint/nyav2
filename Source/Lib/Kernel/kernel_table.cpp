#include "Kernel/kernel_table.hpp"

#include "Dsp/hadamard.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace nyav2 {

namespace {

constexpr KernelTable scalar_table{
    .sad = sad,
    .sse = sse,
    .variance = variance,
    .hadamard_8x8 = hadamard_8x8,
    .satd = satd,
    .downsample_2x2 = downsample_2x2,
    .sad_grid = sad_grid,
    .dequantize_block = dequantize_block,
    .scale_coefficients = scale_coefficients,
    .predict_intra = scalar_intra_predictors,
    .predict_directional_z1_idif = predict_directional_z1_idif,
    .predict_directional_z2_idif = predict_directional_z2_idif,
    .predict_directional_z3_idif = predict_directional_z3_idif,
    .blend_ibp_z1 = blend_ibp_z1,
    .blend_ibp_z3 = blend_ibp_z3,
    .filter_intra_edge = filter_intra_edge,
    .subsample_luma = subsample_luma,
    .subtract_luma_average = subtract_luma_average,
    .predict_cfl = predict_cfl,
    .sample_sums = sample_sums,
    .cdef_find_dir = cdef_find_dir,
    .cdef_filter_block = cdef_filter_block,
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
    .convolve_vertical_compound = convolve_vertical_compound,
    .compound_average = compound_average,
    .blend_compound = blend_compound,
    .blend_inter_intra = blend_inter_intra,
    .warp_affine = warp_affine,
    .warp_extended = warp_extended,
};

// A level starts as a copy of the level below it and replaces the entries it has variants
// for, one line per entry. The variants exist only where their level's files are built.
constexpr KernelTable avx2_table = [] {
    KernelTable table = scalar_table;
#ifdef __x86_64__
    table.sad = avx2::sad;
    table.sse = avx2::sse;
    table.variance = avx2::variance;
    table.hadamard_8x8 = avx2::hadamard_8x8;
    table.satd = avx2::satd;
    table.downsample_2x2 = avx2::downsample_2x2;
    table.sad_grid = avx2::sad_grid;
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
    table.subsample_luma = avx2::subsample_luma;
    table.subtract_luma_average = avx2::subtract_luma_average;
    table.predict_cfl = avx2::predict_cfl;
    table.sample_sums = avx2::sample_sums;
    table.convolve_horizontal = avx2::convolve_horizontal;
    table.convolve_vertical = avx2::convolve_vertical;
    table.convolve_vertical_compound = avx2::convolve_vertical_compound;
    table.compound_average = avx2::compound_average;
    table.blend_compound = avx2::blend_compound;
    table.blend_inter_intra = avx2::blend_inter_intra;
    table.warp_affine = avx2::warp_affine;
    table.warp_extended = avx2::warp_extended;
    table.cdef_find_dir = avx2::cdef_find_dir;
    table.cdef_filter_block = avx2::cdef_filter_block;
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
#endif
    return table;
}();

constexpr KernelTable avx512_table = [] {
    KernelTable table = avx2_table;
#ifdef __x86_64__
    table.sad = avx512::sad;
    table.sse = avx512::sse;
    table.downsample_2x2 = avx512::downsample_2x2;
    table.sad_grid = avx512::sad_grid;
    table.dequantize_block = avx512::dequantize_block;
    table.scale_coefficients = avx512::scale_coefficients;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Dc)] = avx512::predict_dc;
    table.predict_intra[static_cast<size_t>(IntraPredictor::DcTop)] = avx512::predict_dc_top;
    table.predict_intra[static_cast<size_t>(IntraPredictor::DcLeft)] = avx512::predict_dc_left;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Dc128)] = avx512::predict_dc_128;
    table.predict_intra[static_cast<size_t>(IntraPredictor::V)] = avx512::predict_v;
    table.predict_intra[static_cast<size_t>(IntraPredictor::H)] = avx512::predict_h;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Paeth)] = avx512::predict_paeth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::Smooth)] = avx512::predict_smooth;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothV)] = avx512::predict_smooth_v;
    table.predict_intra[static_cast<size_t>(IntraPredictor::SmoothH)] = avx512::predict_smooth_h;
    table.predict_directional_z1_idif = avx512::predict_directional_z1_idif;
    table.predict_directional_z2_idif = avx512::predict_directional_z2_idif;
    table.predict_directional_z3_idif = avx512::predict_directional_z3_idif;
    table.blend_ibp_z1 = avx512::blend_ibp_z1;
    table.blend_ibp_z3 = avx512::blend_ibp_z3;
    table.convolve_horizontal = avx512::convolve_horizontal;
    table.convolve_vertical = avx512::convolve_vertical;
    table.convolve_vertical_compound = avx512::convolve_vertical_compound;
#endif
    return table;
}();

constexpr std::array<KernelTable const*, cpu_level_count> tables{
    &scalar_table,
    &avx2_table,
    &avx512_table,
};

} // namespace

KernelTable const& kernel_table(CpuLevel level) {
    return *tables[static_cast<size_t>(level)];
}

CpuLevel selected_cpu_level(CpuLevel limit) {
    // Read when an encoder starts, before it starts threads; nothing here sets the environment.
    char const* const cap = std::getenv(cpu_level_variable); // NOLINT(concurrency-mt-unsafe)
    CpuLevel const level = std::min(detect_cpu_level(), limit);
    return std::min(level, cpu_level_cap(cap).value_or(level));
}

KernelTable const& select_kernel_table(CpuLevel limit) {
    return kernel_table(selected_cpu_level(limit));
}

} // namespace nyav2
