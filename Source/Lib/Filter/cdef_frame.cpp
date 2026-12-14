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
        // A block whose whole window is inside the region copies rows.
        if (y0 - cdef_vborder >= region.top && y0 + height + cdef_vborder <= region.bottom
            && x0 - 2 >= region.left && x0 + width + 2 <= region.right) {
            for (int i = -cdef_vborder; i < height + cdef_vborder; ++i) {
                Sample const* const row = plane.data + ((y0 + i) * plane.stride) + x0 - 2;
                std::copy_n(row, width + 4, samples_.data() + index(i, -2));
            }
            return;
        }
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
int adjust_luma_primary(int pri_strength, CdefBlockAnalysis analysis) {
    return cdef_shr((pri_strength * analysis.var_strength) + 8, 4);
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

// The mode info facts of the four 4x4 units of an 8x8 block.
struct BlockFacts {
    bool all_skip = true;
    bool any_lossless_luma = false;
    bool any_lossless_chroma = false;
};

BlockFacts block_facts(CdefFrameParams const& p, std::span<CdefMiFacts const> mi, BlockPos pos) {
    BlockFacts result;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            CdefMiFacts const& facts =
                mi[(static_cast<size_t>(pos.r + i) * static_cast<size_t>(p.mi_cols))
                   + static_cast<size_t>(pos.c + j)];
            result.all_skip = result.all_skip && facts.skip_txfm;
            result.any_lossless_luma = result.any_lossless_luma || facts.lossless_luma;
            result.any_lossless_chroma = result.any_lossless_chroma || facts.lossless_chroma;
        }
    }
    return result;
}

BlockSkips block_skips(CdefFrameInput const& input, BlockPos pos) {
    CdefFrameParams const& p = input.params;
    BlockFacts const facts = block_facts(p, input.mi, pos);
    bool const skip_on_skip_txfm = !p.on_skip_txfm && facts.all_skip;
    return {
        .luma = skip_on_skip_txfm || facts.any_lossless_luma,
        .chroma = p.num_planes > 1 && facts.any_lossless_chroma,
    };
}

// The rectangle of `plane` the block at `pos` may read.
Region block_region(CdefFrameParams const& p, BlockPos pos, int plane) {
    int const sub_x = plane == 0 ? 0 : p.sub_x;
    int const sub_y = plane == 0 ? 0 : p.sub_y;
    TileSpan const rows = cdef_tile_span(p.tile_mi_row_starts, pos.r, p.mi_rows);
    TileSpan const cols = cdef_tile_span(p.tile_mi_col_starts, pos.c, p.mi_cols);
    return {
        .top = cdef_shr(rows.start * 4, sub_y),
        .bottom = cdef_shr(rows.end * 4, sub_y),
        .left = cdef_shr(cols.start * 4, sub_x),
        .right = cdef_shr(cols.end * 4, sub_x),
    };
}

// The index of the 8x8 block at `pos` in a frame's `CdefBlockAnalysis` array.
size_t analysis_index(CdefFrameParams const& p, BlockPos pos) {
    return (static_cast<size_t>(pos.r / 2) * static_cast<size_t>(p.mi_cols / 2))
           + static_cast<size_t>(pos.c / 2);
}

// The row of Cdef_Uv_Dir for the frame's subsampling.
size_t uv_table(CdefFrameParams const& p) {
    return (static_cast<size_t>(p.sub_x) * 2U) + static_cast<size_t>(p.sub_y);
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

    // Direction and variance come from the luma samples of the frame before CDEF, or from
    // the search that already measured them.
    CdefBlockAnalysis const analysis =
        input.analysis.empty()
            ? cdef_block_analysis(
                  kernels.find_dir(src[0].subview(pos.c * 4, pos.r * 4, 8, 8), p.depth)
              )
            : input.analysis[analysis_index(p, pos)];

    auto const run_plane =
        [&](int plane, int pri_strength, int sec_strength, int dir, int damping) {
            auto const i = static_cast<size_t>(plane);
            int const sub_x = plane == 0 ? 0 : p.sub_x;
            int const sub_y = plane == 0 ? 0 : p.sub_y;
            int const x0 = cdef_shr(pos.c * 4, sub_x);
            int const y0 = cdef_shr(pos.r * 4, sub_y);
            int const width = cdef_shr(8, sub_x);
            int const height = cdef_shr(8, sub_y);
            CdefFilterKind const kind = cdef_filter_kind(pri_strength, sec_strength);
            if (kind == CdefFilterKind::Copy) {
                // The rows already hold the copy.
                return;
            }
            window.load(src[i], x0, y0, width, height, block_region(p, pos, plane));
            kernels.filter_block(
                kind,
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
        int const dir = pri == 0 ? 0 : analysis.dir;
        run_plane(0, adjust_luma_primary(pri, analysis), sec, dir, p.damping + coeff_shift);
    }
    if (p.num_planes == 1 || skips.chroma) {
        return;
    }
    int const pri = cdef_shl(strength.uv_pri, coeff_shift);
    int const sec = cdef_shl(strength.uv_sec, coeff_shift);
    int const dir = pri == 0 ? 0 : cdef_uv_dir[uv_table(p)][analysis.dir];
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

namespace {

// One plane of a block under every candidate: the sum of squared errors against the source of
// the unfiltered block into `sums[0]` and of each filtered one into its entry.
struct CandidatePlane {
    int plane = 0;
    int damping = 0;
    int coeff_shift = 0;
    // The block's direction for a candidate with a primary strength.
    int dir = 0;
    // The variance scale of the luma primary strength, which chroma does not have.
    CdefBlockAnalysis analysis;
    bool scale_primary = false;
    std::span<CdefStrengthPair const> candidates;
};

void measure_plane(
    CdefSearchInput const& input,
    BlockPos pos,
    CandidatePlane const& what,
    std::span<uint64_t> sums,
    CdefWindow& window,
    CdefKernels const& kernels
) {
    CdefFrameParams const& p = input.params;
    auto const i = static_cast<size_t>(what.plane);
    ConstPlaneView const deblocked = input.deblocked[i];
    std::span<CdefStrengthPair const> const candidates = what.candidates;
    int const sub_x = what.plane == 0 ? 0 : p.sub_x;
    int const sub_y = what.plane == 0 ? 0 : p.sub_y;
    int const x0 = cdef_shr(pos.c * 4, sub_x);
    int const y0 = cdef_shr(pos.r * 4, sub_y);
    int const width = cdef_shr(8, sub_x);
    int const height = cdef_shr(8, sub_y);
    ConstPlaneView const original = input.source[i].subview(x0, y0, width, height);
    auto const unfiltered =
        static_cast<uint64_t>(kernels.sse(deblocked.subview(x0, y0, width, height), original));
    sums[0] += unfiltered;
    if (candidates.size() < 2) {
        return;
    }
    window.load(deblocked, x0, y0, width, height, block_region(p, pos, what.plane));
    alignas(32) std::array<Sample, 64> filtered{};
    PlaneView const out{filtered.data(), 8, width, height};
    for (size_t k = 1; k < candidates.size(); ++k) {
        int const pri = cdef_shl(candidates[k].primary, what.coeff_shift);
        int const sec = cdef_shl(candidates[k].secondary, what.coeff_shift);
        int const pri_strength = what.scale_primary ? adjust_luma_primary(pri, what.analysis) : pri;
        CdefFilterKind const kind = cdef_filter_kind(pri_strength, sec);
        if (kind == CdefFilterKind::Copy) {
            sums[k] += unfiltered;
            continue;
        }
        kernels.filter_block(
            kind,
            out,
            window.view(width, height),
            {
                .pri_strength = pri_strength,
                .sec_strength = sec,
                .dir = pri == 0 ? 0 : what.dir,
                .pri_damping = what.damping,
                .sec_damping = what.damping,
                .depth = p.depth,
            }
        );
        sums[k] += static_cast<uint64_t>(kernels.sse(out, original));
    }
}

} // namespace

void cdef_search_unit(
    CdefSearchInput const& input,
    int const unit_row,
    int const unit_col,
    std::span<CdefBlockAnalysis> const analysis,
    std::span<uint64_t> const sse,
    CdefKernels const& kernels
) {
    CdefFrameParams const& p = input.params;
    std::ranges::fill(sse, uint64_t{0});
    size_t const luma_count = input.luma.size();
    size_t const chroma_count = p.num_planes > 1 ? input.chroma.size() : 0;
    size_t const class_size = luma_count + input.chroma.size();
    int const coeff_shift = bit_count(p.depth) - 8;
    CdefWindow window;
    int const row_end = std::min((unit_row + 1) * cdef_unit_mi, p.mi_rows);
    int const col_end = std::min((unit_col + 1) * cdef_unit_mi, p.mi_cols);
    for (int r = unit_row * cdef_unit_mi; r < row_end; r += 2) {
        for (int c = unit_col * cdef_unit_mi; c < col_end; c += 2) {
            BlockPos const pos{.r = r, .c = c};
            BlockFacts const facts = block_facts(p, input.mi, pos);
            CdefBlockAnalysis& block = analysis[analysis_index(p, pos)];
            block = {};
            if (facts.any_lossless_luma) {
                continue;
            }
            block = cdef_block_analysis(
                kernels.find_dir(input.deblocked[0].subview(c * 4, r * 4, 8, 8), p.depth)
            );
            // Rows two apart measure columns two apart.
            int const lattice = (c / 2) + ((r / 2) * (input.block_step == 4 ? 2 : 1));
            if (lattice % input.block_step != 0) {
                continue;
            }
            std::span<uint64_t> const sums =
                sse.subspan((facts.all_skip ? 1 : 0) * class_size, class_size);
            measure_plane(
                input,
                pos,
                {
                    .plane = 0,
                    .damping = p.damping + coeff_shift,
                    .coeff_shift = coeff_shift,
                    .dir = block.dir,
                    .analysis = block,
                    .scale_primary = true,
                    .candidates = input.luma,
                },
                sums.first(luma_count),
                window,
                kernels
            );
            if (chroma_count == 0 || facts.any_lossless_chroma) {
                continue;
            }
            for (int plane = 1; plane < 3; ++plane) {
                measure_plane(
                    input,
                    pos,
                    {
                        .plane = plane,
                        .damping = p.damping + coeff_shift - 1,
                        .coeff_shift = coeff_shift,
                        .dir = cdef_uv_dir[uv_table(p)][block.dir],
                        .analysis = {},
                        .scale_primary = false,
                        .candidates = input.chroma,
                    },
                    sums.subspan(luma_count, chroma_count),
                    window,
                    kernels
                );
            }
        }
    }
}

} // namespace nyav2
