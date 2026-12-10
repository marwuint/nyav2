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
    table.convolve_horizontal = avx2::convolve_horizontal;
    table.convolve_vertical = avx2::convolve_vertical;
    table.convolve_vertical_compound = avx2::convolve_vertical_compound;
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
