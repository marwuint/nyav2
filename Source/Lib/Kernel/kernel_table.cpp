#include "Kernel/kernel_table.hpp"

#include "Dsp/hadamard.hpp"

#include <algorithm>
#include <array>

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
    .predict_intra = scalar_intra_predictors,
    .cdef_find_dir = cdef_find_dir,
    .cdef_filter_block = cdef_filter_block,
    .deblock_edge = deblock_edge,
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
// for. No level has variants yet. An AVX2 SAD would be the one line
// `table.sad = avx2::sad;` in `avx2_table`.
constexpr KernelTable avx2_table = [] {
    KernelTable table = scalar_table;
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

KernelTable const& select_kernel_table(CpuLevel limit) {
    return kernel_table(std::min(detect_cpu_level(), limit));
}

} // namespace nyav2
