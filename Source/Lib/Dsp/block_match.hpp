#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// Block-matching kernels of the motion search (encoder only, no normative answer): the 2x2
// average that builds the picture hierarchy, and the SAD of every cell of a grid in one pass,
// from which the search sums the SAD of every block that the grid tiles. The structure is
// SVT-AV1's (`downsample_2d`, `ext_all_sad_calculation_8x8_16x16`); the code is not.
//
// Samples lie in [0, max_sample(depth)] for any depth up to 12 bits; the kernels need no depth
// because they neither clip nor scale.

namespace nyav2 {

// Width of a grid cell. A cell is 8 samples wide and `cell_rows` rows high.
inline constexpr int sad_grid_cell_width = 8;

// The largest area `sad_grid` covers: a 128x128 superblock in 8x8 cells.
inline constexpr int sad_grid_max_side = 128;
inline constexpr int sad_grid_max_cells =
    (sad_grid_max_side / sad_grid_cell_width) * (sad_grid_max_side / sad_grid_cell_width);

// `dst` is at most half of `src` in each dimension; every output sample reads the 2x2 samples
// at (2 * c, 2 * r) of `src`.
[[nodiscard]] constexpr bool downsample_2x2_args_valid(ConstPlaneView src, PlaneView dst) {
    return dst.width >= 1 && dst.height >= 1 && src.width >= 2 * dst.width
           && src.height >= 2 * dst.height;
}

// dst(r, c) = (src(2r, 2c) + src(2r, 2c + 1) + src(2r + 1, 2c) + src(2r + 1, 2c + 1) + 2) >> 2.
void downsample_2x2(ConstPlaneView src, PlaneView dst) NY_PRE(downsample_2x2_args_valid(src, dst));

// `src` and `ref` have the same size, a whole number of cells of 8 columns by `cell_rows` rows
// (4 or 8) and at most `sad_grid_max_side` on each side, and `sads` holds one value per cell.
[[nodiscard]] constexpr bool sad_grid_args_valid(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) {
    if (cell_rows != 4 && cell_rows != 8) {
        return false;
    }
    bool const shape_ok = src.width == ref.width && src.height == ref.height && src.width >= 1
                          && src.height >= 1 && src.width <= sad_grid_max_side
                          && src.height <= sad_grid_max_side / (8 / cell_rows)
                          && src.width % sad_grid_cell_width == 0 && src.height % cell_rows == 0;
    return shape_ok
           && sads.size() >= static_cast<size_t>(src.width / sad_grid_cell_width)
                                 * static_cast<size_t>(src.height / cell_rows);
}

// The SAD of each cell of `src` against the same cell of `ref`, row major with one entry per
// cell column: sads[(r * (width / 8)) + c] covers columns [8c, 8c + 8) and rows
// [r * cell_rows, (r + 1) * cell_rows). A row-subsampled search passes views with twice the
// stride and half the height, and cells of 4 rows, so each cell is an 8x8 block of the picture
// read on every other row.
void sad_grid(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) NY_PRE(sad_grid_args_valid(src, ref, cell_rows, sads));

// The AVX2 variants (block_match_avx2.cpp): the same contracts and results.
namespace avx2 {

void downsample_2x2(ConstPlaneView src, PlaneView dst) NY_PRE(downsample_2x2_args_valid(src, dst));

void sad_grid(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) NY_PRE(sad_grid_args_valid(src, ref, cell_rows, sads));

} // namespace avx2

// The AVX-512 variants (block_match_avx512.cpp): the same contracts and results.
namespace avx512 {

void downsample_2x2(ConstPlaneView src, PlaneView dst) NY_PRE(downsample_2x2_args_valid(src, dst));

void sad_grid(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) NY_PRE(sad_grid_args_valid(src, ref, cell_rows, sads));

} // namespace avx512

} // namespace nyav2
