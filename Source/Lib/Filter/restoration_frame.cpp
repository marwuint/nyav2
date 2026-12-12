#include "Filter/restoration_frame.hpp"

#include "Common/bit_math.hpp"
#include "Common/syntax_limits.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace nyav2 {

namespace {

// Rows and columns a region reads around itself: the luma Wiener taps reach 4.
constexpr int region_border = 4;
// Luma samples at chroma resolution the cross-component taps read around a chroma region.
constexpr int luma_border = 2;

int plane_sub_x(ChromaFormat format, int plane) {
    return plane == 0 ? 0 : subsampling_x(format);
}

int plane_sub_y(ChromaFormat format, int plane) {
    return plane == 0 ? 0 : subsampling_y(format);
}

bool is_power_of_two(int value) {
    return value > 0 && std::has_single_bit(static_cast<unsigned>(value));
}

// AV2 spec 5.20.10.4: the units of a plane are the units of each tile, placed at the tile's
// lrRowOffset and lrColOffset. Tiles inside the picture hold whole units, so the grid ends with
// the units of the last tile.
int unit_count(std::span<int const> tile_starts, int unit_size, int sub) {
    size_t const last = tile_starts.size() - 2;
    int const start = asr(tile_starts[last] * mi_size, sub);
    int const size = asr((tile_starts[last + 1] - tile_starts[last]) * mi_size, sub);
    return (start / unit_size) + lr_count_units(unit_size, size);
}

bool tiles_valid(std::span<int const> starts, int mi_count, int max_unit) {
    // Tiles are whole superblocks of at least 64 luma samples (16 units of 4).
    constexpr int min_superblock = 16;
    if (starts.size() < 2 || starts.size() > 65 || starts.front() != 0
        || starts.back() != mi_count) {
        return false;
    }
    for (size_t i = 1; i < starts.size(); ++i) {
        if (starts[i] <= starts[i - 1]) {
            return false;
        }
        bool const inside = i + 1 < starts.size();
        // Spec check_ru_size: tiles inside the picture hold whole units.
        if (inside
            && (starts[i] % min_superblock != 0
                || (starts[i] - starts[i - 1]) * mi_size % max_unit != 0)) {
            return false;
        }
    }
    return true;
}

} // namespace

void init_lr_units(LrFrameParams& params, ChromaFormat format) {
    for (int plane = 0; plane < 3; ++plane) {
        LrPlaneParams& p = params.planes[static_cast<size_t>(plane)];
        if (plane >= plane_count(format) || p.frame_type == RestorationType::None) {
            p.unit_rows = 0;
            p.unit_cols = 0;
            p.units.clear();
            continue;
        }
        p.unit_rows =
            unit_count(params.tile_mi_row_starts, p.unit_size, plane_sub_y(format, plane));
        p.unit_cols =
            unit_count(params.tile_mi_col_starts, p.unit_size, plane_sub_x(format, plane));
        p.units.assign(area(p.unit_rows, p.unit_cols), LrUnit{});
    }
}

bool lr_frame_params_valid(
    LrFrameParams const& params,
    ChromaFormat format,
    int mi_rows,
    int mi_cols
) {
    constexpr std::array<int, 8> class_counts{1, 2, 3, 4, 6, 8, 12, 16};
    if (std::ranges::find(class_counts, params.num_filter_classes) == class_counts.end()) {
        return false;
    }
    if (params.base_q_idx < 0 || params.base_q_idx > 255 || params.ac_qstep <= 0
        || params.cfl_ds_filter_index > 3) {
        return false;
    }
    if (mi_rows <= 0 || mi_cols <= 0 || mi_rows % 2 != 0 || mi_cols % 2 != 0) {
        return false;
    }
    int const max_sub = std::max(subsampling_x(format), subsampling_y(format));
    // Spec check_ru_size: LoopRestorationSize of a plane without restoration is its smallest
    // size, which is 64 luma samples.
    int max_unit = 64;
    for (int plane = 0; plane < 3; ++plane) {
        LrPlaneParams const& p = params.planes[static_cast<size_t>(plane)];
        if (p.frame_type == RestorationType::None) {
            if (!p.units.empty()) {
                return false;
            }
            continue;
        }
        if (plane >= plane_count(format)) {
            return false;
        }
        int const sub_y = plane_sub_y(format, plane);
        int const smallest =
            plane == 0 ? 64 : std::max(asr(restoration_tilesize_max, 3 + max_sub), asr(64, sub_y));
        int const largest = asr(restoration_tilesize_max, plane == 0 ? 0 : max_sub);
        if (!is_power_of_two(p.unit_size) || p.unit_size < smallest || p.unit_size > largest) {
            return false;
        }
        if (plane > 0 && p.frame_type == RestorationType::PcWiener) {
            return false;
        }
        max_unit = std::max(max_unit, shl(p.unit_size, plane == 0 ? 0 : max_sub));
    }
    if (!tiles_valid(params.tile_mi_row_starts, mi_rows, max_unit)
        || !tiles_valid(params.tile_mi_col_starts, mi_cols, max_unit)) {
        return false;
    }
    for (int plane = 0; plane < plane_count(format); ++plane) {
        LrPlaneParams const& p = params.planes[static_cast<size_t>(plane)];
        if (p.frame_type == RestorationType::None) {
            continue;
        }
        int const rows =
            unit_count(params.tile_mi_row_starts, p.unit_size, plane_sub_y(format, plane));
        int const cols =
            unit_count(params.tile_mi_col_starts, p.unit_size, plane_sub_x(format, plane));
        if (p.unit_rows != rows || p.unit_cols != cols || p.units.size() != area(rows, cols)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// Stripe boundaries

namespace {

// The plane row of stripe boundary `k` (luma row 64 * (k + 1) - 8).
int boundary_row(int k, int sub_y) {
    return asr(((k + 1) * lr_stripe_height) - lr_stripe_offset, sub_y);
}

constexpr int boundary_rows = 4; // two above the boundary, two from it down

} // namespace

LrStripeBoundaries::LrStripeBoundaries(ChromaFormat format, int coded_width, int coded_height)
    : planes_used_(plane_count(format)) {
    for (int plane = 0; plane < planes_used_; ++plane) {
        Plane& p = planes_[static_cast<size_t>(plane)];
        p.width = asr(coded_width, plane_sub_x(format, plane));
        p.height = asr(coded_height, plane_sub_y(format, plane));
        p.sub_y = plane_sub_y(format, plane);
        // Boundaries at luma rows 64 * k - 8 for k >= 1 inside the picture.
        p.boundaries = (coded_height + lr_stripe_offset - 1) / lr_stripe_height;
        p.samples.assign(area(p.boundaries * boundary_rows, p.width), 0);
    }
}

void LrStripeBoundaries::save(Picture const& deblocked, int luma_row_begin, int luma_row_end) {
    NY_ASSERT(deblocked.plane_count() == planes_used_);
    for (int plane = 0; plane < planes_used_; ++plane) {
        Plane& p = planes_[static_cast<size_t>(plane)];
        ConstPlaneView const src = deblocked.coded_plane(plane);
        NY_ASSERT(src.width == p.width && src.height == p.height);
        int const begin = asr(luma_row_begin, p.sub_y);
        int const end = std::min(asr(luma_row_end, p.sub_y), p.height);
        for (int k = 0; k < p.boundaries; ++k) {
            int const first = boundary_row(k, p.sub_y) - 2;
            for (int slot = 0; slot < boundary_rows; ++slot) {
                int const y = first + slot;
                if (y < begin || y >= end) {
                    continue;
                }
                std::span<Sample const> const row = src.row(y);
                std::ranges::copy(
                    row,
                    p.samples.begin()
                        + static_cast<ptrdiff_t>(area((k * boundary_rows) + slot, p.width))
                );
            }
        }
    }
}

std::span<Sample const> LrStripeBoundaries::row(int plane, int y) const {
    Plane const& p = planes_[static_cast<size_t>(plane)];
    int const stripe = asr(lr_stripe_height, p.sub_y);
    int const offset = asr(lr_stripe_offset, p.sub_y);
    int const k = ((y + offset + 2) / stripe) - 1;
    int const slot = y - boundary_row(k, p.sub_y) + 2;
    NY_ASSERT(k >= 0 && k < p.boundaries && slot >= 0 && slot < boundary_rows);
    return std::span<Sample const>{p.samples}.subspan(
        area((k * boundary_rows) + slot, p.width),
        static_cast<size_t>(p.width)
    );
}

// ---------------------------------------------------------------------------------------
// AV2 spec 7.20.1 and 7.20.2

namespace {

// The luma rows and columns a block may read (spec LumaStartX, LumaEndX, LumaStartY, LumaEndY,
// LumaStripeStartY and LumaStripeEndY; the ends are inclusive).
struct RestorationExtent {
    int start_x = 0;
    int end_x = 0;
    int start_y = 0;
    int end_y = 0;
    int stripe_start_y = 0;
    int stripe_end_y = 0;
};

// Spec get_source_sample for a whole row: the row of CdefFrame or the saved CurrFrame row that
// row `y` of the plane reads.
Sample const* source_row(
    ConstPlaneView cdef,
    LrStripeBoundaries const& boundaries,
    int plane,
    int sub_y,
    RestorationExtent const& extent,
    int y
) {
    y = std::clamp(y, asr(extent.start_y, sub_y), asr(extent.end_y, sub_y));
    int const stripe_start = asr(extent.stripe_start_y, sub_y);
    int const stripe_end = asr(extent.stripe_end_y, sub_y);
    if (y < stripe_start) {
        return boundaries.row(plane, std::max(stripe_start - 2, y)).data();
    }
    if (y > stripe_end) {
        return boundaries.row(plane, std::min(stripe_end + 2, y)).data();
    }
    return cdef.row(y).data();
}

// A region of samples with a border around it, in a buffer reused across regions.
PlaneView padded_view(std::vector<Sample>& storage, int width, int height, int border) {
    int const stride = width + (2 * border);
    storage.resize(area(stride, height + (2 * border)));
    return {
        storage.data() + static_cast<ptrdiff_t>(area(border, stride)) + border,
        stride,
        width,
        height
    };
}

struct Plane {
    int index = 0;
    int sub_x = 0;
    int sub_y = 0;
    ConstPlaneView cdef;
    PlaneView lr;
};

struct RestorationFrameContext {
    LrFrameParams const& params;
    LrBlockInfo const& blocks;
    LrStripeBoundaries const& boundaries;
    ConstPlaneView luma_cdef;
    PcWienerQvalLut const& lut;
    int set_index = 0;
    RestorationKernels const& kernels;
};

// The samples of a region and of `region_border` around it as spec get_source_sample returns
// them.
void fetch_region(
    PlaneView buffer,
    Plane const& plane,
    LrStripeBoundaries const& boundaries,
    RestorationExtent const& extent,
    int x0,
    int y0
) {
    int const first_x = asr(extent.start_x, plane.sub_x);
    int const last_x = asr(extent.end_x, plane.sub_x);
    for (int r = -region_border; r < buffer.height + region_border; ++r) {
        Sample const* const src =
            source_row(plane.cdef, boundaries, plane.index, plane.sub_y, extent, y0 + r);
        Sample* const dst = buffer.data + (static_cast<ptrdiff_t>(r) * buffer.stride);
        for (int c = -region_border; c < buffer.width + region_border; ++c) {
            dst[c] = src[std::clamp(x0 + c, first_x, last_x)];
        }
    }
}

// Spec get_luma_sample for a chroma region and `luma_border` around it.
void fetch_luma(
    PlaneView buffer,
    RestorationFrameContext const& frame,
    Plane const& plane,
    RestorationExtent const& extent,
    std::pair<int, int> origin
) {
    auto const [x0, y0] = origin;
    ConstPlaneView const luma_cdef = frame.luma_cdef;
    LrStripeBoundaries const& boundaries = frame.boundaries;
    int filter_index = frame.params.cfl_ds_filter_index;
    int const last_y = luma_cdef.height - 1 - plane.sub_y;
    int const last_x = extent.end_x - plane.sub_x;
    if (filter_index == 3) {
        filter_index = 0;
    }
    bool const average = plane.sub_x == 1 && plane.sub_y == 1 && filter_index <= 1;
    for (int r = -luma_border; r < buffer.height + luma_border; ++r) {
        int const y = std::clamp(shl(y0 + r, plane.sub_y), 0, last_y);
        Sample const* const top = source_row(luma_cdef, boundaries, 0, 0, extent, y);
        Sample const* const bottom =
            average ? source_row(luma_cdef, boundaries, 0, 0, extent, y + 1) : top;
        Sample* const dst = buffer.data + (static_cast<ptrdiff_t>(r) * buffer.stride);
        for (int c = -luma_border; c < buffer.width + luma_border; ++c) {
            int const x = std::clamp(shl(x0 + c, plane.sub_x), extent.start_x, last_x);
            int value = top[x];
            if (average) {
                // Wiener_Filters_420: weights 1, 1, 1, 1 for filter 0 and 2, 0, 2, 0 for 1.
                value = filter_index == 0 ? (top[x] + top[x + 1] + bottom[x] + bottom[x + 1]) / 4
                                          : ((2 * top[x]) + (2 * bottom[x])) / 4;
            }
            dst[c] = static_cast<Sample>(value);
        }
    }
}

void copy_block(PlaneView dst, ConstPlaneView src) {
    for (int r = 0; r < dst.height; ++r) {
        std::ranges::copy(src.row(r), dst.row(r).begin());
    }
}

// Spec 7.20.4 with skipFilter equal to 1 over a luma region: the class of every 4x4 block. The
// classifier works on the 64-sample columns of the plane (BlockStartX), clamping the
// transform-skip reads to the column and the region, which is the stripe inside its tile.
ByteView classify_region(
    RestorationFrameContext const& frame,
    RestorationScratch& scratch,
    ConstPlaneView source,
    std::pair<int, int> origin
) {
    auto const [x0, y0] = origin;
    int const cols = source.width / pc_wiener_block_size;
    int const rows = source.height / pc_wiener_block_size;
    scratch.classes.resize(area(cols, rows));
    ByteView const classes{scratch.classes.data(), cols, cols, rows};
    for (int x = 0; x < source.width; x += pc_wiener_max_width) {
        int const width = std::min(pc_wiener_max_width, source.width - x);
        int const block_x = x / pc_wiener_block_size;
        int const block_w = width / pc_wiener_block_size;
        frame.kernels.classify(
            classes.subview(block_x, 0, block_w, rows),
            source.subview(x, 0, width, source.height),
            frame.blocks.tx_skip
                .subview((x0 + x) / pc_wiener_block_size, y0 / pc_wiener_block_size, block_w, rows),
            frame.lut,
            frame.params.depth
        );
    }
    return classes;
}

// Runs the non-separable Wiener filter `filter` over a region in blocks of up to 8x8 (the
// kernel's largest).
template<typename Convolve>
void convolve_blocks(PlaneView dst, Convolve const& convolve) {
    constexpr int block = 8;
    for (int r = 0; r < dst.height; r += block) {
        for (int c = 0; c < dst.width; c += block) {
            convolve(c, r, std::min(block, dst.width - c), std::min(block, dst.height - r));
        }
    }
}

// Leaves the lossless 4x4 blocks of a region as CDEF left them (spec 7.20.1 returns before
// filtering them).
void restore_lossless(
    Plane const& plane,
    ConstByteView lossless,
    int x0,
    int y0,
    int width,
    int height
) {
    if (lossless.data == nullptr) {
        return;
    }
    int const block_w = asr(mi_size, plane.sub_x);
    int const block_h = asr(mi_size, plane.sub_y);
    for (int y = y0; y < y0 + height; y += block_h) {
        int const mi_row = shl(y, plane.sub_y) / mi_size;
        for (int x = x0; x < x0 + width; x += block_w) {
            int const mi_col = shl(x, plane.sub_x) / mi_size;
            if (lossless.data[(static_cast<ptrdiff_t>(mi_row) * lossless.stride) + mi_col] != 0) {
                copy_block(
                    plane.lr.subview(x, y, block_w, block_h),
                    plane.cdef.subview(x, y, block_w, block_h)
                );
            }
        }
    }
}

// Spec 7.20.1 for one region: a stripe inside its tile, across one restoration unit.
void restore_region(
    RestorationFrameContext const& frame,
    RestorationScratch& scratch,
    Plane const& plane,
    LrUnit const& unit,
    RestorationExtent const& extent,
    std::array<int, 4> rect
) {
    auto const [x0, y0, width, height] = rect;
    PlaneView const dst = plane.lr.subview(x0, y0, width, height);
    if (unit.type == RestorationType::None) {
        copy_block(dst, plane.cdef.subview(x0, y0, width, height));
        return;
    }
    NY_ASSERT(
        unit.type == RestorationType::PcWiener || unit.type == RestorationType::WienerNonsep
    );
    LrPlaneParams const& params = frame.params.planes[static_cast<size_t>(plane.index)];
    BitDepth const depth = frame.params.depth;
    PlaneView const source = padded_view(scratch.source, width, height, region_border);
    fetch_region(source, plane, frame.boundaries, extent, x0, y0);

    if (unit.type == RestorationType::PcWiener) {
        NY_ASSERT(plane.index == 0);
        ByteView const classes = classify_region(frame, scratch, source, {x0, y0});
        frame.kernels.pc_filter(dst, source, classes, frame.set_index, depth);
    } else if (plane.index == 0) {
        NonsepFilterConfig const config = wienerns_filter_config(false);
        int const num_classes = frame.params.num_filter_classes;
        if (params.frame_filters_on && num_classes > 1) {
            ByteView const classes = classify_region(frame, scratch, source, {x0, y0});
            auto const subclass = pc_wiener_sub_classifier(num_classes, frame.set_index);
            constexpr int block = pc_wiener_block_size;
            for (int r = 0; r < height; r += block) {
                for (int c = 0; c < width; c += block) {
                    uint8_t const cls =
                        classes.data
                            [(static_cast<ptrdiff_t>(r / block) * classes.stride) + (c / block)];
                    WienerNsFilter const& filter = params.frame_filters[subclass[cls]];
                    frame.kernels.convolve(
                        dst.subview(c, r, block, block),
                        source.subview(c, r, block, block),
                        config,
                        filter,
                        depth
                    );
                }
            }
        } else {
            WienerNsFilter const& filter =
                params.frame_filters_on ? params.frame_filters[0] : unit.filter;
            convolve_blocks(dst, [&](int c, int r, int w, int h) {
                frame.kernels.convolve(
                    dst.subview(c, r, w, h),
                    source.subview(c, r, w, h),
                    config,
                    filter,
                    depth
                );
            });
        }
    } else {
        NonsepFilterConfig const config = wienerns_filter_config(true);
        WienerNsFilter const& filter =
            params.frame_filters_on ? params.frame_filters[0] : unit.filter;
        PlaneView const luma = padded_view(scratch.luma, width, height, luma_border);
        fetch_luma(luma, frame, plane, extent, {x0, y0});
        convolve_blocks(dst, [&](int c, int r, int w, int h) {
            frame.kernels.convolve_dual(
                dst.subview(c, r, w, h),
                source.subview(c, r, w, h),
                luma.subview(c, r, w, h),
                config,
                filter,
                depth
            );
        });
    }
    restore_lossless(
        plane,
        plane.index == 0 ? frame.blocks.luma_lossless : frame.blocks.chroma_lossless,
        x0,
        y0,
        width,
        height
    );
}

// The stripes of tile row `tile_row` that lie in luma rows [row_begin, row_end), each split
// into the units of every tile column.
template<typename Visit>
void visit_tile_row(
    LrFrameParams const& params,
    Plane const& plane,
    int tile_row,
    std::pair<int, int> rows,
    Visit const& visit
) {
    auto const [row_begin, row_end] = rows;
    LrPlaneParams const& plane_params = params.planes[static_cast<size_t>(plane.index)];
    int const unit_size = plane_params.unit_size;
    bool const within_tile = params.disable_loopfilters_across_tiles;
    int const picture_w = shl(plane.cdef.width, plane.sub_x);
    int const picture_h = shl(plane.cdef.height, plane.sub_y);
    auto const& row_starts = params.tile_mi_row_starts;
    auto const& col_starts = params.tile_mi_col_starts;
    int const top = row_starts[static_cast<size_t>(tile_row)] * mi_size;
    int const bottom = row_starts[static_cast<size_t>(tile_row) + 1] * mi_size;
    int const tile_unit_rows = lr_count_units(unit_size, asr(bottom - top, plane.sub_y));
    int const unit_row_offset = asr(top, plane.sub_y) / unit_size;

    for (int k = 0;; ++k) {
        int const unclipped = top + (k * lr_stripe_height) - lr_stripe_offset;
        int const stripe_top = std::max(top, unclipped);
        if (stripe_top >= bottom) {
            break;
        }
        int const stripe_bottom = std::min(bottom, unclipped + lr_stripe_height);
        if (stripe_bottom <= row_begin || stripe_top >= row_end) {
            continue;
        }
        NY_ASSERT(stripe_top >= row_begin && stripe_bottom <= row_end);
        int const unit_row = unit_row_offset
                             + std::min(
                                 tile_unit_rows - 1,
                                 asr((stripe_top - top) + lr_stripe_offset, plane.sub_y) / unit_size
                             );
        int const y0 = asr(stripe_top, plane.sub_y);
        int const height = asr(stripe_bottom, plane.sub_y) - y0;

        for (size_t tile_col = 0; tile_col + 1 < col_starts.size(); ++tile_col) {
            int const left = col_starts[tile_col] * mi_size;
            int const right = col_starts[tile_col + 1] * mi_size;
            RestorationExtent extent;
            extent.start_x = within_tile ? left : 0;
            extent.end_x = (within_tile ? right : picture_w) - 1;
            extent.start_y = within_tile ? top : 0;
            extent.end_y = (within_tile ? bottom : picture_h) - 1;
            extent.stripe_start_y = std::max(extent.start_y, unclipped);
            extent.stripe_end_y = std::min(extent.end_y, unclipped + lr_stripe_height - 1);

            int const x_begin = asr(left, plane.sub_x);
            int const x_end = asr(right, plane.sub_x);
            int const tile_unit_cols = lr_count_units(unit_size, x_end - x_begin);
            int const unit_col_offset = x_begin / unit_size;
            for (int j = 0; j < tile_unit_cols; ++j) {
                int const x0 = x_begin + (j * unit_size);
                int const x1 = j == tile_unit_cols - 1 ? x_end : x0 + unit_size;
                visit(unit_row, unit_col_offset + j, extent, std::array{x0, y0, x1 - x0, height});
            }
        }
    }
}

} // namespace

void visit_lr_regions(
    LrAnalysis const& input,
    RestorationScratch& scratch,
    int worker,
    int workers,
    std::function_ref<void(LrRegion const&) const> visit
) {
    auto const& params = input.params;
    auto const format = input.cdef.format();
    auto const lut = make_pc_wiener_qval_lut(params.ac_qstep, params.depth);
    RestorationFrameContext const frame{
        .params = params,
        .blocks = input.blocks,
        .boundaries = input.boundaries,
        .luma_cdef = input.cdef.coded_plane(0),
        .lut = lut,
        .set_index = pc_wiener_filter_set_index(params.base_q_idx),
        .kernels = input.kernels,
    };
    for (int index = 0; index < input.cdef.plane_count(); ++index) {
        auto const& units = params.planes[static_cast<size_t>(index)];
        if (units.frame_type == RestorationType::None) {
            continue;
        }
        Plane const plane{
            .index = index,
            .sub_x = plane_sub_x(format, index),
            .sub_y = plane_sub_y(format, index),
            .cdef = input.cdef.coded_plane(index),
            .lr = {},
        };
        auto const region =
            [&](int row, int col, RestorationExtent const& extent, std::array<int, 4> rect) {
                if (row % workers != worker) {
                    return;
                }
                auto const [x, y, w, h] = rect;
                auto const source = padded_view(scratch.source, w, h, region_border);
                fetch_region(source, plane, input.boundaries, extent, x, y);
                ByteView classes;
                PlaneView luma;
                if (index == 0) {
                    classes = classify_region(frame, scratch, source, {x, y});
                } else {
                    luma = padded_view(scratch.luma, w, h, region_border);
                    fetch_luma(luma, frame, plane, extent, {x, y});
                }
                visit({
                    .plane = index,
                    .unit = area(row, units.unit_cols) + static_cast<size_t>(col),
                    .x = x,
                    .y = y,
                    .source = source,
                    .luma = luma,
                    .classes = classes,
                });
            };
        for (size_t t = 0; t + 1 < params.tile_mi_row_starts.size(); ++t) {
            visit_tile_row(params, plane, static_cast<int>(t), {0, frame.luma_cdef.height}, region);
        }
    }
}

void loop_restore_sb_rows(
    Picture& lr,
    Picture const& cdef,
    LrStripeBoundaries const& boundaries,
    LrFrameParams const& params,
    LrBlockInfo const& blocks,
    LrSbRows rows
) {
    int const sb_size = rows.sb_size;
    int const sb_row_begin = rows.begin;
    int const sb_row_end = rows.end;
    ChromaFormat const format = cdef.format();
    ConstPlaneView const luma_cdef = cdef.coded_plane(0);
    int const picture_h = luma_cdef.height;
    NY_ASSERT(
        lr_frame_params_valid(params, format, picture_h / mi_size, luma_cdef.width / mi_size)
    );
    int const y0 = sb_row_begin * sb_size;
    int const y1 = std::min(sb_row_end * sb_size, picture_h);
    if (y0 >= y1) {
        return;
    }
    int const row_begin = sb_row_begin == 0 ? 0 : y0 - lr_stripe_offset;
    int const row_end = y1 == picture_h ? picture_h : y1 - lr_stripe_offset;

    PcWienerQvalLut const lut = make_pc_wiener_qval_lut(params.ac_qstep, params.depth);
    RestorationFrameContext const frame{
        .params = params,
        .blocks = blocks,
        .boundaries = boundaries,
        .luma_cdef = luma_cdef,
        .lut = lut,
        .set_index = pc_wiener_filter_set_index(params.base_q_idx),
        .kernels = rows.kernels,
    };
    RestorationScratch scratch;
    for (int index = 0; index < cdef.plane_count(); ++index) {
        Plane const plane{
            .index = index,
            .sub_x = plane_sub_x(format, index),
            .sub_y = plane_sub_y(format, index),
            .cdef = cdef.coded_plane(index),
            .lr = lr.coded_plane(index),
        };
        if (params.planes[static_cast<size_t>(index)].frame_type == RestorationType::None) {
            int const top = asr(row_begin, plane.sub_y);
            int const bottom = asr(row_end, plane.sub_y);
            copy_block(
                plane.lr.subview(0, top, plane.lr.width, bottom - top),
                plane.cdef.subview(0, top, plane.cdef.width, bottom - top)
            );
            continue;
        }
        for (size_t tile_row = 0; tile_row + 1 < params.tile_mi_row_starts.size(); ++tile_row) {
            visit_tile_row(
                params,
                plane,
                static_cast<int>(tile_row),
                {row_begin, row_end},
                [&](int row, int col, RestorationExtent const& extent, std::array<int, 4> rect) {
                    auto const& unit = params.planes[static_cast<size_t>(index)].unit(row, col);
                    restore_region(frame, scratch, plane, unit, extent, rect);
                }
            );
        }
    }
}

} // namespace nyav2
