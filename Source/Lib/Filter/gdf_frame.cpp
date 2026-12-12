#include "Filter/gdf_frame.hpp"

#include "Common/sample.hpp"
#include "Filter/gdf_block.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

namespace {

// AV2 spec 7.20.1: the picture or tile extent that filtering may read, inclusive.
struct GdfExtent {
    int start = 0;
    int end = 0;
};

// One stripe of one tile row, with the vertical quantities of 7.20.1 that depend on it only.
struct Stripe {
    // Rows 2 * index and 2 * index + 1 of the saved boundary views.
    int index = 0;
    // The rows the stripe filters: [first_row, end_row), inside the tile.
    int first_row = 0;
    int end_row = 0;
    // The luma row that selects the GdfBlks row (stripeRow * MI_SIZE).
    int anchor = 0;
    // LumaStartY and LumaEndY, LumaStripeStartY and LumaStripeEndY.
    GdfExtent limit;
    GdfExtent stripe;
};

// Where get_source_sample finds a row.
enum class RowKind : uint8_t {
    Cdef,
    Above,
    Below,
};

struct RowSource {
    RowKind kind = RowKind::Cdef;
    // The picture row the sample stands for.
    int picture_row = 0;
    // Row of the plane `kind` names: the picture row, or a row of a boundary view.
    int row = 0;
};

// AV2 spec 7.20.2 for one row: clamp to the allowed extent, then take the sample from the
// stripe, or from the saved row beside it.
[[nodiscard]] RowSource locate_row(Stripe const& stripe, int y) {
    y = std::clamp(y, stripe.limit.start, stripe.limit.end);
    if (y < stripe.stripe.start) {
        y = std::max(stripe.stripe.start - gdf_boundary_rows, y);
        return {
            .kind = RowKind::Above,
            .picture_row = y,
            .row =
                (stripe.index * gdf_boundary_rows) + y - (stripe.stripe.start - gdf_boundary_rows),
        };
    }
    if (y > stripe.stripe.end) {
        y = std::min(stripe.stripe.end + gdf_boundary_rows, y);
        return {
            .kind = RowKind::Below,
            .picture_row = y,
            .row = (stripe.index * gdf_boundary_rows) + y - (stripe.stripe.end + 1),
        };
    }
    return {.kind = RowKind::Cdef, .picture_row = y, .row = y};
}

// Calls `visit` for every stripe whose last filtered row lies in the superblock rows
// [first_sb_row, first_sb_row + sb_row_count).
template<typename Visitor>
void for_each_stripe(
    GdfFrameParams const& params,
    GdfTileGrid const& tiles,
    int sb_size,
    int first_sb_row,
    int sb_row_count,
    Visitor&& visit
) {
    int const height = tiles.row_starts.back();
    int stripe_base = 0;
    for (size_t tile_row = 0; tile_row + 1 < tiles.row_starts.size(); ++tile_row) {
        int const top = tiles.row_starts[tile_row];
        int const bottom = tiles.row_starts[tile_row + 1];
        int const count = gdf_stripes_in_tile(bottom - top);
        for (int k = 0; k < count; ++k) {
            int const unclipped_start = top + (k * gdf_stripe_height) - gdf_stripe_offset;
            int const unclipped_end = unclipped_start + gdf_stripe_height;
            Stripe stripe;
            stripe.index = stripe_base + k;
            stripe.first_row = std::max(top, unclipped_start);
            stripe.end_row = std::min(bottom, unclipped_end);
            int const sb_row = (stripe.end_row - 1) / sb_size;
            if (sb_row < first_sb_row || sb_row >= first_sb_row + sb_row_count) {
                continue;
            }
            // stripeRow of 7.20.1: the stripe's 64-row anchor, held inside the tile.
            stripe.anchor = std::min(bottom - 4, top + (k * gdf_stripe_height));
            stripe.limit = params.across_tiles_disabled ? GdfExtent{.start = top, .end = bottom - 1}
                                                        : GdfExtent{.start = 0, .end = height - 1};
            stripe.stripe = {
                .start = std::max(stripe.limit.start, unclipped_start),
                .end = std::min(stripe.limit.end, unclipped_end - 1),
            };
            visit(stripe);
        }
        stripe_base += count;
    }
}

constexpr int max_window = gdf_window_extent(gdf_unit_width);
constexpr int max_group = gdf_unit_width / 2;

// A unit: `width` columns from `x` inside one tile column, and the columns that may be read.
struct UnitColumns {
    int x = 0;
    int width = 0;
    GdfExtent across;
};

// Working memory of one unit: its window, the features and the expected error.
struct GdfScratch {
    std::array<Sample, static_cast<size_t>(max_window) * max_window> window{};
    std::array<std::array<Sample, static_cast<size_t>(max_group) * max_group>, gdf_num_dirs> lap{};
    std::array<uint8_t, static_cast<size_t>(max_group) * max_group> cls{};
    std::array<Residual, static_cast<size_t>(gdf_unit_width) * gdf_unit_width> err{};
};

// Fills `scratch.window` with the unit at (x, stripe.first_row), `width` samples wide, and
// the `gdf_border` samples around it: get_gdf_sample for every one of them.
void fill_window(
    GdfPicture const& picture,
    Stripe const& stripe,
    UnitColumns const& unit,
    GdfScratch& scratch
) {
    int const width = unit.width;
    int const height = stripe.end_row - stripe.first_row;
    int const window_width = gdf_window_extent(width);
    for (int wy = 0; wy < gdf_window_extent(height); ++wy) {
        RowSource const source = locate_row(stripe, stripe.first_row - gdf_border + wy);
        Sample const* row = nullptr;
        if (source.kind == RowKind::Cdef) {
            row = picture.cdef_luma.row(source.row).data();
        } else if (source.kind == RowKind::Above) {
            row = picture.above.row(source.row).data();
        } else {
            row = picture.below.row(source.row).data();
        }
        Sample* out = scratch.window.data() + (static_cast<ptrdiff_t>(wy) * window_width);
        for (int wx = 0; wx < window_width; ++wx) {
            out[wx] = row[std::clamp(unit.x - gdf_border + wx, unit.across.start, unit.across.end)];
        }
    }
}

// Adds the expected error to the unit, leaving the 4x4 units of lossless segments alone.
void compensate(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    PlaneView unit,
    int x,
    int y,
    ConstResidualView err
) {
    if (picture.lossless.data == nullptr) {
        params.kernels.compensation(unit, err, params.depth, params.scale);
        return;
    }
    for (int row = 0; row < unit.height; row += 4) {
        for (int col = 0; col < unit.width; col += 4) {
            if (picture.lossless.data[(((y + row) / 4) * picture.lossless.stride) + ((x + col) / 4)]
                != 0) {
                continue;
            }
            int const rows = std::min(4, unit.height - row);
            int const cols = std::min(4, unit.width - col);
            params.kernels.compensation(
                unit.subview(col, row, cols, rows),
                err.subview(col, row, cols, rows),
                params.depth,
                params.scale
            );
        }
    }
}

// AV2 spec 7.20.1 for the part of a stripe in one tile column: apply_gdf_filter on a unit of
// the filtered rows and `width` columns from `x`.
void filter_unit(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    Stripe const& stripe,
    UnitColumns const& columns,
    GdfScratch& scratch,
    GdfAnalysis const* analysis
) {
    int const x = columns.x;
    int const width = columns.width;
    if (params.per_block) {
        auto const& flags = picture.block_flags;
        int const row = stripe.anchor / params.block_size;
        int const col = x / params.block_size;
        if (flags.data[(row * flags.stride) + col] == 0) {
            return;
        }
    }
    int const height = stripe.end_row - stripe.first_row;
    fill_window(picture, stripe, columns, scratch);
    int const window_width = gdf_window_extent(width);
    ConstPlaneView const window{
        scratch.window.data(),
        window_width,
        window_width,
        gdf_window_extent(height),
    };
    int const group_width = width / 2;
    int const group_height = height / 2;
    GdfFeatures features;
    for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
        features.lap.at(dir) =
            PlaneView{scratch.lap.at(dir).data(), group_width, group_width, group_height};
    }
    features.cls = GdfClassView{scratch.cls.data(), group_width, group_width, group_height};
    params.kernels.lap_and_cls(window, params.depth, features);
    ResidualView const err{scratch.err.data(), width, width, height};
    if (analysis != nullptr) {
        for (int qc = analysis->first_qc; qc < analysis->end_qc; ++qc) {
            params.kernels.inference(
                window,
                params.depth,
                params.qp_idx + qc,
                params.ref_dst_idx,
                features,
                err
            );
            analysis->observe(qc, x, stripe.first_row, err);
        }
        return;
    }
    params.kernels
        .inference(window, params.depth, params.qp_idx, params.ref_dst_idx, features, err);
    compensate(
        params,
        picture,
        picture.luma.subview(x, stripe.first_row, width, height),
        x,
        stripe.first_row,
        err
    );
}

} // namespace

int gdf_stripe_count(GdfTileGrid const& tiles) {
    int count = 0;
    for (size_t i = 0; i + 1 < tiles.row_starts.size(); ++i) {
        count += gdf_stripes_in_tile(tiles.row_starts[i + 1] - tiles.row_starts[i]);
    }
    return count;
}

bool gdf_picture_valid(GdfFrameParams const& params, GdfPicture const& picture, int sb_size) {
    int const width = picture.luma.width;
    int const height = picture.luma.height;
    bool valid = gdf_params_valid(params) && width > 0 && height > 0 && width % 8 == 0
                 && height % 8 == 0 && (sb_size == 64 || sb_size == 128 || sb_size == 256);
    valid = valid && picture.cdef_luma.width == width && picture.cdef_luma.height == height;
    valid = valid && picture.above.width >= width && picture.below.width >= width
            && picture.above.height >= gdf_boundary_rows && picture.above.height % 2 == 0
            && picture.below.height == picture.above.height;
    valid = valid && picture.tiles.col_starts.size() >= 2 && picture.tiles.row_starts.size() >= 2
            && picture.tiles.col_starts.front() == 0 && picture.tiles.col_starts.back() == width
            && picture.tiles.row_starts.front() == 0 && picture.tiles.row_starts.back() == height;
    if (params.per_block) {
        valid = valid && picture.block_flags.width >= gdf_blocks_across(width, params.block_size)
                && picture.block_flags.height >= gdf_blocks_across(height, params.block_size);
    }
    if (picture.lossless.data != nullptr) {
        valid =
            valid && picture.lossless.width >= width / 4 && picture.lossless.height >= height / 4;
    }
    return valid;
}

bool gdf_rows_args_valid(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) {
    return gdf_picture_valid(params, picture, sb_size) && first_sb_row >= 0 && sb_row_count >= 0;
}

int gdf_block_size(int sb_size, bool unit_matches_sb_size, GdfTileGrid const& tiles) {
    if (unit_matches_sb_size) {
        return sb_size;
    }
    if (sb_size == 64) {
        // gdf_params(): a tile edge at an odd number of superblocks gives 64.
        unsigned edges = 0;
        for (size_t i = 0; i + 1 < tiles.col_starts.size(); ++i) {
            edges |= static_cast<unsigned>(tiles.col_starts[i]);
        }
        for (size_t i = 0; i + 1 < tiles.row_starts.size(); ++i) {
            edges |= static_cast<unsigned>(tiles.row_starts[i]);
        }
        if ((edges & static_cast<unsigned>(gdf_unit_width)) != 0) {
            return gdf_unit_width;
        }
    }
    return std::max(sb_size, gdf_min_block_size);
}

int gdf_qp_idx(int base_q_idx, bool frame_is_intra, BitDepth depth, int pic_qc_idx) {
    int const base = frame_is_intra ? 85 : 110;
    int const diff = base_q_idx - base - (24 * (bit_count(depth) - 8));
    return std::clamp((diff - 37) / 25, 0, 2) + pic_qc_idx;
}

int gdf_ref_dst_idx(bool frame_is_intra, std::span<int const> distances) {
    if (frame_is_intra) {
        return 0;
    }
    int max_distance = 0;
    for (int const distance : distances) {
        max_distance = std::max(max_distance, std::abs(distance));
    }
    if (max_distance == 0) {
        return 5;
    }
    if (max_distance < 2) {
        return 1;
    }
    if (max_distance < 3) {
        return 2;
    }
    if (max_distance < 6) {
        return 3;
    }
    return max_distance < 11 ? 4 : 5;
}

GdfRowAccess gdf_row_access(
    GdfFrameParams const& params,
    GdfTileGrid const& tiles,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) {
    GdfRowAccess access;
    auto widen = [](GdfRowRange& range, int row) {
        if (range.empty()) {
            range = {.begin = row, .end = row + 1};
        } else {
            range = {.begin = std::min(range.begin, row), .end = std::max(range.end, row + 1)};
        }
    };
    for_each_stripe(params, tiles, sb_size, first_sb_row, sb_row_count, [&](Stripe const& stripe) {
        widen(access.write, stripe.first_row);
        widen(access.write, stripe.end_row - 1);
        for (int y = stripe.first_row - gdf_border; y < stripe.end_row + gdf_border; ++y) {
            RowSource const source = locate_row(stripe, y);
            widen(
                source.kind == RowKind::Cdef ? access.cdef_read : access.deblocked_read,
                source.picture_row
            );
        }
    });
    return access;
}

namespace {

void process_gdf_rows(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int first_sb_row,
    int sb_row_count,
    GdfAnalysis const* analysis
) {
    GdfScratch scratch;
    for_each_stripe(
        params,
        picture.tiles,
        sb_size,
        first_sb_row,
        sb_row_count,
        [&](Stripe const& stripe) {
            auto const& cols = picture.tiles.col_starts;
            for (size_t tile_col = 0; tile_col + 1 < cols.size(); ++tile_col) {
                int const left = cols[tile_col];
                int const right = cols[tile_col + 1];
                GdfExtent const across = params.across_tiles_disabled
                                             ? GdfExtent{.start = left, .end = right - 1}
                                             : GdfExtent{.start = 0, .end = picture.luma.width - 1};
                for (int x = left; x < right; x += gdf_unit_width) {
                    filter_unit(
                        params,
                        picture,
                        stripe,
                        {.x = x, .width = std::min(gdf_unit_width, right - x), .across = across},
                        scratch,
                        analysis
                    );
                }
            }
        }
    );
}

} // namespace

void gdf_filter_rows(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) {
    process_gdf_rows(params, picture, sb_size, first_sb_row, sb_row_count, nullptr);
}

void gdf_analyze_row(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int row,
    GdfAnalysis const& analysis
) {
    process_gdf_rows(params, picture, sb_size, row, 1, &analysis);
}

void gdf_filter_frame(GdfFrameParams const& params, GdfPicture const& picture, int sb_size) {
    // Every stripe ends in some superblock row of the picture.
    int const sb_rows = (picture.luma.height + sb_size - 1) / sb_size;
    gdf_filter_rows(params, picture, sb_size, 0, sb_rows);
}

} // namespace nyav2
