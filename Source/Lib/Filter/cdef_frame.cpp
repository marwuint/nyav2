#include "Filter/cdef_frame.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// Cdef_Uv_Dir[sub_x][sub_y][dir] (spec 7.18.1): the luma direction seen by a chroma plane whose
// subsampling is not the same in both directions.
constexpr auto cdef_uv_dir = std::to_array<std::array<int, 8>>({
    {0, 1, 2, 3, 4, 5, 6, 7}, // sub_x 0, sub_y 0
    {1, 2, 2, 2, 3, 4, 6, 0}, // sub_x 0, sub_y 1
    {7, 0, 2, 4, 5, 6, 6, 6}, // sub_x 1, sub_y 0
    {0, 1, 2, 3, 4, 5, 6, 7}, // sub_x 1, sub_y 1
});

constexpr int cdef_max_var_shift = 12;

// The rectangle of one plane that a block may read: the whole CDEF frame, or the tile that
// holds the block (is_inside_filter_region, spec 5.20.9.3). Half open, in samples of the plane.
struct Region {
    int top = 0;
    int bottom = 0;
    int left = 0;
    int right = 0;
};

// The tile that contains `mi_pos`, as [start, end) in mode info units. `starts` is ascending.
struct TileSpan {
    int start = 0;
    int end = 0;
};

TileSpan cdef_tile_span(std::span<int const> starts, int mi_pos, int mi_limit) {
    if (starts.empty()) {
        return {.start = 0, .end = mi_limit};
    }
    TileSpan span{.start = 0, .end = mi_limit};
    for (size_t i = 0; i < starts.size(); ++i) {
        if (starts[i] <= mi_pos) {
            span.start = starts[i];
            span.end = i + 1 < starts.size() ? starts[i + 1] : mi_limit;
        }
    }
    return span;
}

// The samples a block reads, as a padded window the block kernel takes: two rows and columns
// around the block, taken from `src` where the position is inside the region and
// `cdef_very_large` where it is not. The kernel treats that value as "not available", which is
// the spec's CdefAvailable = 0. Columns beyond the two the taps reach stay `cdef_very_large`.
class CdefWindow {
  public:
    CdefWindow() {
        samples_.fill(cdef_very_large);
    }

    void load(ConstPlaneView const& plane, int x0, int y0, int width, int height, Region region) {
        for (int i = -cdef_vborder; i < height + cdef_vborder; ++i) {
            for (int j = -2; j < width + 2; ++j) {
                int const y = y0 + i;
                int const x = x0 + j;
                bool const available =
                    y >= region.top && y < region.bottom && x >= region.left && x < region.right;
                samples_[index(i, j)] =
                    available ? plane.data[(y * plane.stride) + x] : cdef_very_large;
            }
        }
    }

    [[nodiscard]] ConstPlaneView view(int width, int height) const {
        return {samples_.data() + index(0, 0), cdef_bstride, width, height};
    }

  private:
    static size_t index(int row, int col) {
        return (static_cast<size_t>(row + cdef_vborder) * static_cast<size_t>(cdef_bstride))
               + static_cast<size_t>(cdef_hborder + col);
    }

    std::array<Sample, static_cast<size_t>(cdef_bstride) * (8 + (2 * cdef_vborder))> samples_{};
};

// The primary strength of a luma block after the variance adjustment (spec 7.18.1).
int adjust_luma_primary(int pri_strength, int32_t var) {
    if (var == 0) {
        return 0;
    }
    int const var_shift = cdef_shr(var, 6);
    int const var_str =
        var_shift != 0
            ? std::min(std::bit_width(static_cast<unsigned>(var_shift)) - 1, cdef_max_var_shift)
            : 0;
    return cdef_shr((pri_strength * (4 + var_str)) + 8, 4);
}

// Position of an 8x8 luma block, in mode info units.
struct BlockPos {
    int r = 0;
    int c = 0;
};

// What CDEF decides for one 8x8 block from mode info (spec 7.18.1).
struct BlockSkips {
    bool luma = false; // `skip`: no plane is filtered
    bool chroma = false; // `skipChroma`
};

BlockSkips block_skips(CdefFrameInput const& input, BlockPos pos) {
    CdefFrameParams const& p = input.params;
    bool all_skip = true;
    bool any_lossless_luma = false;
    bool any_lossless_chroma = false;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            CdefMiFacts const& facts =
                input
                    .mi[(static_cast<size_t>(pos.r + i) * static_cast<size_t>(p.mi_cols))
                        + static_cast<size_t>(pos.c + j)];
            all_skip = all_skip && facts.skip_txfm;
            any_lossless_luma = any_lossless_luma || facts.lossless_luma;
            any_lossless_chroma = any_lossless_chroma || facts.lossless_chroma;
        }
    }
    bool const skip_on_skip_txfm = !p.on_skip_txfm && all_skip;
    return {
        .luma = skip_on_skip_txfm || any_lossless_luma,
        .chroma = p.num_planes > 1 && any_lossless_chroma,
    };
}

// The frames a block reads and writes, and the kernels that filter it.
struct BlockContext {
    CdefSource const& src;
    CdefDestination const& dst;
    CdefKernels const& kernels;
};

void filter_block(
    CdefFrameInput const& input,
    BlockContext const& context,
    CdefStrengths const& strength,
    BlockPos pos,
    CdefWindow& window
) {
    auto const& [src, dst, kernels] = context;
    CdefFrameParams const& p = input.params;
    BlockSkips const skips = block_skips(input, pos);
    if (skips.luma) {
        return;
    }
    int const coeff_shift = bit_count(p.depth) - 8;

    // Direction and variance come from the luma samples of the frame before CDEF.
    CdefDirection const luma_dir =
        kernels.find_dir(src[0].subview(pos.c * 4, pos.r * 4, 8, 8), p.depth);

    auto const run_plane =
        [&](int plane, int pri_strength, int sec_strength, int dir, int damping) {
            auto const i = static_cast<size_t>(plane);
            int const sub_x = plane == 0 ? 0 : p.sub_x;
            int const sub_y = plane == 0 ? 0 : p.sub_y;
            int const x0 = cdef_shr(pos.c * 4, sub_x);
            int const y0 = cdef_shr(pos.r * 4, sub_y);
            int const width = cdef_shr(8, sub_x);
            int const height = cdef_shr(8, sub_y);
            TileSpan const rows = cdef_tile_span(p.tile_mi_row_starts, pos.r, p.mi_rows);
            TileSpan const cols = cdef_tile_span(p.tile_mi_col_starts, pos.c, p.mi_cols);
            Region const region{
                .top = cdef_shr(rows.start * 4, sub_y),
                .bottom = cdef_shr(rows.end * 4, sub_y),
                .left = cdef_shr(cols.start * 4, sub_x),
                .right = cdef_shr(cols.end * 4, sub_x),
            };
            window.load(src[i], x0, y0, width, height, region);
            kernels.filter_block(
                cdef_filter_kind(pri_strength, sec_strength),
                dst[i].subview(x0, y0, width, height),
                window.view(width, height),
                {
                    .pri_strength = pri_strength,
                    .sec_strength = sec_strength,
                    .dir = dir,
                    .pri_damping = damping,
                    .sec_damping = damping,
                    .depth = p.depth,
                }
            );
        };

    // Luma. The direction is zero when the unadjusted primary strength is zero, so the
    // secondary taps then run along direction 0 and its neighbours.
    {
        int const pri = cdef_shl(strength.y_pri, coeff_shift);
        int const sec = cdef_shl(strength.y_sec, coeff_shift);
        int const dir = pri == 0 ? 0 : luma_dir.dir;
        run_plane(0, adjust_luma_primary(pri, luma_dir.var), sec, dir, p.damping + coeff_shift);
    }
    if (p.num_planes == 1 || skips.chroma) {
        return;
    }
    int const pri = cdef_shl(strength.uv_pri, coeff_shift);
    int const sec = cdef_shl(strength.uv_sec, coeff_shift);
    auto const uv_table = (static_cast<size_t>(p.sub_x) * 2U) + static_cast<size_t>(p.sub_y);
    int const dir = pri == 0 ? 0 : cdef_uv_dir[uv_table][static_cast<size_t>(luma_dir.dir)];
    for (int plane = 1; plane < 3; ++plane) {
        run_plane(plane, pri, sec, dir, p.damping + coeff_shift - 1);
    }
}

void copy_rows(ConstPlaneView const& src, PlaneView const& dst, CdefRowRange rows) {
    for (int y = rows.begin; y < rows.end; ++y) {
        std::ranges::copy(src.row(y), dst.row(y).begin());
    }
}

} // namespace

void cdef_filter_unit_rows(
    CdefFrameInput const& input,
    CdefSource const& src,
    CdefDestination const& dst,
    int const first_unit_row,
    int const unit_row_count,
    CdefKernels const& kernels
) {
    CdefFrameParams const& p = input.params;
    // Every sample of the written rows starts as a copy. The blocks that CDEF applies to
    // overwrite their part of it.
    for (int plane = 0; plane < p.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        copy_rows(src[i], dst[i], cdef_written_rows(p, plane, first_unit_row, unit_row_count));
    }

    int const unit_cols = cdef_unit_cols(p.mi_cols);
    CdefWindow window;
    BlockContext const context{.src = src, .dst = dst, .kernels = kernels};
    for (int unit_row = first_unit_row; unit_row < first_unit_row + unit_row_count; ++unit_row) {
        for (int unit_col = 0; unit_col < unit_cols; ++unit_col) {
            int8_t const unit =
                input.unit_idx
                    [(static_cast<size_t>(unit_row) * static_cast<size_t>(unit_cols))
                     + static_cast<size_t>(unit_col)];
            if (unit < 0) {
                continue;
            }
            auto const idx = static_cast<size_t>(static_cast<unsigned char>(unit));
            NY_ASSERT(idx < static_cast<size_t>(p.strength_count));
            CdefStrengths const& strength = p.strengths[idx];
            int const row_end = std::min((unit_row + 1) * cdef_unit_mi, p.mi_rows);
            int const col_end = std::min((unit_col + 1) * cdef_unit_mi, p.mi_cols);
            for (int r = unit_row * cdef_unit_mi; r < row_end; r += 2) {
                for (int c = unit_col * cdef_unit_mi; c < col_end; c += 2) {
                    filter_block(input, context, strength, {.r = r, .c = c}, window);
                }
            }
        }
    }
}

} // namespace nyav2
