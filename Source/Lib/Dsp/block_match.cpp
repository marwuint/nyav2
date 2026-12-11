#include "Dsp/block_match.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace nyav2 {

void downsample_2x2(ConstPlaneView const src, PlaneView const dst) {
    for (int r = 0; r < dst.height; ++r) {
        Sample const* const top = src.data + (src.stride * 2 * r);
        Sample const* const bottom = top + src.stride;
        Sample* const out = dst.data + (r * dst.stride);
        for (int c = 0; c < dst.width; ++c) {
            ptrdiff_t const x = ptrdiff_t{2} * c;
            uint32_t const sum = uint32_t{top[x]} + top[x + 1] + bottom[x] + bottom[x + 1];
            out[c] = static_cast<Sample>((sum + 2) >> 2U);
        }
    }
}

void sad_grid(
    ConstPlaneView const src,
    ConstPlaneView const ref,
    int const cell_rows,
    std::span<uint32_t> const sads
) {
    int const cols = src.width / sad_grid_cell_width;
    int const rows = src.height / cell_rows;
    // Cell by cell: the 8-sample inner loop is one vector of 16-bit samples, which the compiler
    // keeps in registers across the cell's rows.
    size_t cell = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            ptrdiff_t const column = ptrdiff_t{c} * sad_grid_cell_width;
            Sample const* a = src.data + (src.stride * cell_rows * r) + column;
            Sample const* b = ref.data + (ref.stride * cell_rows * r) + column;
            uint32_t sum = 0;
            for (int y = 0; y < cell_rows; ++y) {
                for (int x = 0; x < sad_grid_cell_width; ++x) {
                    sum += static_cast<uint32_t>(std::abs(a[x] - b[x]));
                }
                a += src.stride;
                b += ref.stride;
            }
            sads[cell++] = sum;
        }
    }
}

void sad_grid_row(
    ConstPlaneView const src,
    ConstPlaneView const ref,
    int const cell_rows,
    int const positions,
    std::span<uint32_t> const sads
) {
    int const cols = src.width / sad_grid_cell_width;
    int const cell_count = cols * (src.height / cell_rows);
    for (int p = 0; p < positions; ++p) {
        ConstPlaneView const shifted(ref.data + p, ref.stride, src.width, src.height);
        sad_grid(
            src,
            shifted,
            cell_rows,
            sads.subspan(
                static_cast<size_t>(p) * static_cast<size_t>(cell_count),
                static_cast<size_t>(cell_count)
            )
        );
    }
}

} // namespace nyav2
