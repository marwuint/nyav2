#include "Filter/ccso_frame.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace nyav2 {

namespace {

// Shifts of non-negative values, as divisions and products, which `clang-tidy` accepts.
constexpr int shr(int value, int shift) {
    return value / ccso_pow2(shift);
}

constexpr int shl(int value, int shift) {
    return value * ccso_pow2(shift);
}

// The tile that holds `mi` (a column or row in units of 4 samples) as {start, end}, or the
// whole picture `{0, mi_count}` when tiles are off.
std::array<int, 2> tile_span(std::span<int const> starts, int mi, int mi_count) {
    if (starts.empty()) {
        return {0, mi_count};
    }
    size_t tile = 0;
    while (tile + 2 < starts.size() && starts[tile + 1] <= mi) {
        ++tile;
    }
    return {starts[tile], starts[tile + 1]};
}

// True when `view` is `columns` by `rows`.
template<typename T>
bool has_size(BasicPlaneView<T> const& view, int columns, int rows) {
    return view.width == columns && view.height == rows && view.data != nullptr;
}

// A rectangle of luma samples, `x1` and `y1` excluded.
struct Rect {
    int x0;
    int y0;
    int x1;
    int y1;
};

// The luma of a superblock and its reach, as `get_ccso_luma` returns it (7.19.1): a sample
// outside `clamp` is the nearest one inside. Returns the view of the superblock `area` itself
// inside `scratch`.
ConstPlaneView load_luma(
    ConstPlaneView const luma,
    Rect const area,
    Rect const clamp,
    std::span<Sample> const scratch
) {
    int const width = area.x1 - area.x0;
    int const height = area.y1 - area.y0;
    ptrdiff_t const stride = width + (2 * ccso_reach_x);
    for (int row = -ccso_reach_y; row < height + ccso_reach_y; ++row) {
        int const source_row = std::clamp(area.y0 + row, clamp.y0, clamp.y1 - 1);
        Sample const* const source = luma.data + (source_row * luma.stride);
        Sample* const target = scratch.data() + ((row + ccso_reach_y) * stride) + ccso_reach_x;
        for (int column = -ccso_reach_x; column < width + ccso_reach_x; ++column) {
            int const source_column = std::clamp(area.x0 + column, clamp.x0, clamp.x1 - 1);
            target[column] = source[source_column];
        }
    }
    return {scratch.data() + (ccso_reach_y * stride) + ccso_reach_x, stride, width, height};
}

// Whether a unit of `plane` is filtered: its `ccso_blk`.
bool unit_used(CcsoPlane const& plane, int unit_row, int unit_col) {
    return plane.unit_flags.data[(unit_row * plane.unit_flags.stride) + unit_col] != 0;
}

} // namespace

// AV2 spec 5.18.7.12: CcsoFilterOffset[plane][band][d0][d1] = Ccso_Offset[ccso_offset_idx] *
// (ccso_scale_idx + 1), read for d0, d1 below maxEdgeInterval and band below maxBand.
CcsoOffsets ccso_offsets(CcsoPlaneSyntax const& syntax) {
    CcsoOffsets offsets{};
    int const intervals = ccso_edge_intervals(syntax);
    int const bands = ccso_pow2(syntax.max_band_log2);
    size_t next = 0;
    for (int d0 = 0; d0 < intervals; ++d0) {
        for (int d1 = 0; d1 < intervals; ++d1) {
            for (int band = 0; band < bands; ++band) {
                int const offset = ccso_offset_table[syntax.offset_idx[next]]
                                   * (static_cast<int>(syntax.scale_idx) + 1);
                // AVM's index `(band << 4) + (d0 << 2) + d1`.
                size_t const index = (static_cast<size_t>(band) * 16U)
                                     + (static_cast<size_t>(d0) * 4U) + static_cast<size_t>(d1);
                offsets[index] = static_cast<int8_t>(offset);
                ++next;
            }
        }
    }
    return offsets;
}

CcsoPlaneFilter ccso_plane_filter(
    CcsoPlaneSyntax const& syntax,
    BitDepth const depth,
    int sub_x,
    int sub_y
) {
    return {
        .params =
            {
                .quant_step = ccso_quant_sz[syntax.scale_idx][syntax.quant_idx],
                .filter_support = syntax.ext_filter,
                .max_band_log2 = syntax.max_band_log2,
                .edge_clf = syntax.edge_clf ? 1 : 0,
                .bo_only = syntax.bo_only,
                .depth = depth,
                .sub_x = sub_x,
                .sub_y = sub_y,
            },
        .offsets = ccso_offsets(syntax),
    };
}

// AV2 spec 5.18.7.12
int ccso_luma_size_log2(
    int const sb_log2,
    bool const unit_matches_sb_size,
    std::span<int const> const tile_col_starts,
    std::span<int const> const tile_row_starts
) {
    if (unit_matches_sb_size) {
        return sb_log2;
    }
    // `a` of the spec: every tile start but the one that ends the picture.
    unsigned starts = 0;
    for (size_t i = 0; i + 1 < tile_col_starts.size(); ++i) {
        starts |= static_cast<unsigned>(tile_col_starts[i]);
    }
    for (size_t i = 0; i + 1 < tile_row_starts.size(); ++i) {
        starts |= static_cast<unsigned>(tile_row_starts[i]);
    }
    if (starts % 64U == 0U) {
        return 8;
    }
    return starts % 32U == 0U ? 7 : 6;
}

bool ccso_rows_args_valid(
    CcsoFrame const& frame,
    std::array<PlaneView, 3> const& cdef_frame,
    int const sb_row_begin,
    int const sb_row_end,
    size_t const scratch_size
) {
    CcsoGeometry const& g = frame.geometry;
    if (!ccso_geometry_valid(g) || sb_row_begin < 0 || sb_row_begin > sb_row_end
        || sb_row_end > ccso_sb_rows(g) || scratch_size < ccso_scratch_size(g.sb_log2)) {
        return false;
    }
    if (!has_size(frame.luma, g.mi_cols * 4, g.mi_rows * 4)) {
        return false;
    }
    if (std::optional<BasicPlaneView<uint8_t const>> const& active = frame.sb_active;
        active && !has_size(*active, ccso_sb_cols(g), ccso_sb_rows(g))) {
        return false;
    }
    for (size_t index = 0; index < frame.planes.size(); ++index) {
        std::optional<CcsoPlane> const& maybe = frame.planes[index];
        if (!maybe) {
            continue;
        }
        CcsoPlane const& plane = *maybe;
        int const sub_x = index == 0 ? 0 : g.sub_x;
        int const sub_y = index == 0 ? 0 : g.sub_y;
        CcsoBlockParams const& params = plane.filter.params;
        if (params.sub_x != sub_x || params.sub_y != sub_y || params.depth != g.depth
            || !has_size(cdef_frame[index], shr(g.mi_cols * 4, sub_x), shr(g.mi_rows * 4, sub_y))
            || !has_size(plane.unit_flags, ccso_unit_cols(g), ccso_unit_rows(g))
            || (plane.lossless && !has_size(*plane.lossless, g.mi_cols, g.mi_rows))) {
            return false;
        }
    }
    return true;
}

// AV2 spec 7.19.1. The spec visits each CCSO unit in raster order and, inside it, each
// superblock. A unit holds whole superblocks and every sample is independent, so this visits
// the superblocks of a range of rows directly.
void ccso_filter_rows(
    CcsoFrame const& frame,
    std::array<PlaneView, 3> const& cdef_frame,
    int const sb_row_begin,
    int const sb_row_end,
    std::span<Sample> const scratch
) {
    CcsoGeometry const& g = frame.geometry;
    int const sb_side = ccso_pow2(g.sb_log2);
    int const luma_width = g.mi_cols * 4;
    int const luma_height = g.mi_rows * 4;
    int const sb_cols = ccso_sb_cols(g);
    for (int sb_row = sb_row_begin; sb_row < sb_row_end; ++sb_row) {
        int const y0 = shl(sb_row, g.sb_log2);
        int const y1 = std::min(y0 + sb_side, luma_height);
        // Tile starts are in units of 4 samples.
        auto const tile_rows = tile_span(g.tile_row_starts, y0 / 4, g.mi_rows);
        for (int sb_col = 0; sb_col < sb_cols; ++sb_col) {
            if (std::optional<BasicPlaneView<uint8_t const>> const& active = frame.sb_active;
                active && active->data[(sb_row * active->stride) + sb_col] == 0) {
                continue;
            }
            int const x0 = shl(sb_col, g.sb_log2);
            int const x1 = std::min(x0 + sb_side, luma_width);
            int const unit_row = shr(y0, g.unit_log2);
            int const unit_col = shr(x0, g.unit_log2);
            bool const any =
                std::ranges::any_of(frame.planes, [&](std::optional<CcsoPlane> const& maybe) {
                    return maybe && unit_used(*maybe, unit_row, unit_col);
                });
            if (!any) {
                continue;
            }
            auto const tile_cols = tile_span(g.tile_col_starts, x0 / 4, g.mi_cols);
            Rect const clamp{
                .x0 = tile_cols[0] * 4,
                .y0 = tile_rows[0] * 4,
                .x1 = tile_cols[1] * 4,
                .y1 = tile_rows[1] * 4,
            };
            ConstPlaneView const luma =
                load_luma(frame.luma, {.x0 = x0, .y0 = y0, .x1 = x1, .y1 = y1}, clamp, scratch);
            for (size_t index = 0; index < frame.planes.size(); ++index) {
                std::optional<CcsoPlane> const& maybe = frame.planes[index];
                if (!maybe || !unit_used(*maybe, unit_row, unit_col)) {
                    continue;
                }
                CcsoPlane const& plane = *maybe;
                CcsoBlockParams const& params = plane.filter.params;
                // x0 and y0 are multiples of 64 and x1, y1 are even, so the shifts are exact.
                PlaneView const dst = cdef_frame[index].subview(
                    shr(x0, params.sub_x),
                    shr(y0, params.sub_y),
                    shr(x1 - x0, params.sub_x),
                    shr(y1 - y0, params.sub_y)
                );
                if (plane.lossless) {
                    BasicPlaneView<uint8_t const> const map =
                        plane.lossless->subview(x0 / 4, y0 / 4, (x1 - x0) / 4, (y1 - y0) / 4);
                    ccso_filter_block_4x4(dst, luma, map, plane.filter.offsets, params);
                } else {
                    ccso_filter_block(dst, luma, plane.filter.offsets, params);
                }
            }
        }
    }
}

} // namespace nyav2
