#include "Filter/gdf_frame.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/alloccommon.h"
#include "av2/common/av2_common_int.h"
#include "av2/common/gdf.h"
#include "av2/common/gdf_block.h"
#include "av2/common/restoration.h"
#include "avm_mem/avm_mem.h"
#include "avm_scale/yv12config.h"
}

// AVM's gdf.o reaches the SIMD dispatch pointers. Defining them here (as the CCSO oracle does)
// keeps the linker from pulling in av2_rtcd.o and with it every optional AVM dependency. The
// pointers take the plain C kernels, which `gdf_block_oracle` ties to ours.
extern "C" {
// NOLINTBEGIN(readability-identifier-naming)
decltype(&gdf_set_lap_and_cls_unit_c) gdf_set_lap_and_cls_unit = gdf_set_lap_and_cls_unit_c;
decltype(&gdf_inference_unit_c) gdf_inference_unit = gdf_inference_unit_c;
decltype(&gdf_compensation_unit_c) gdf_compensation_unit = gdf_compensation_unit_c;
// NOLINTEND(readability-identifier-naming)
}

namespace {

using nyav2::BitDepth;
using nyav2::GdfFrameParams;
using nyav2::GdfPicture;
using nyav2::GdfRowAccess;
using nyav2::GdfTileGrid;
using nyav2::Sample;

constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};

// What the cases reached. The test fails if a branch the ticket names was never taken.
struct Coverage {
    std::array<int, nyav2::gdf_qp_count> qp_idx{};
    std::array<int, nyav2::gdf_ref_dst_count> ref_dst_idx{};
    std::array<int, nyav2::gdf_max_pixel_scale + 1> scale{};
    std::array<int, 2> depth{};
    int whole_frame = 0;
    int per_block_mixed = 0;
    int several_tile_cols = 0;
    int several_tile_rows = 0;
    int across_disabled = 0;
    int across_enabled_tiles = 0;
    int tile_rows_across_disabled = 0;
    int tile_rows_across_enabled = 0;
    int tile_cols_across_disabled = 0;
    int tile_cols_across_enabled = 0;
    int tiled_per_block = 0;
    int lossless_cases = 0;
    int boundary_rows_read = 0;
    int stripes_over_three = 0;
    int unit_matches_sb = 0;
    int block_64_from_odd_edge = 0;
    int block_256 = 0;
    std::array<int, nyav2::gdf_qp_count> qp_changed{};
    std::array<int, nyav2::gdf_ref_dst_count> ref_changed{};
    std::array<int, nyav2::gdf_max_pixel_scale + 1> scale_changed{};
    std::array<int, 2> depth_changed{};
    int row_calls = 0;
    int row_calls_with_boundary = 0;
    int row_calls_with_two_rows = 0;
};

Coverage coverage;

// ---------------------------------------------------------------------------------------------
// Content

enum class Content : uint8_t {
    Uniform,
    Smooth,
    Checkerboard,
    Maximum,
    Zero,
    Stripes,
    ExtremeNoise,
    LowNoise,
    Count,
};
constexpr int content_count = static_cast<int>(Content::Count);

uint32_t below(std::mt19937& rng, uint32_t bound) {
    return static_cast<uint32_t>(rng() % bound);
}

// Samples of a plane, row-major with row length `width`.
std::vector<Sample> make_plane(
    int width,
    int height,
    BitDepth depth,
    Content content,
    std::mt19937& rng
) {
    int const max = nyav2::max_sample(depth);
    int const base = static_cast<int>(below(rng, static_cast<uint32_t>(max) + 1));
    int const slope_x = static_cast<int>(below(rng, 9)) - 4;
    int const slope_y = static_cast<int>(below(rng, 9)) - 4;
    std::vector<Sample> plane(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int value = 0;
            switch (content) {
            case Content::Uniform:
                value = static_cast<int>(below(rng, static_cast<uint32_t>(max) + 1));
                break;
            case Content::Smooth:
                value = base + (slope_x * x) + (slope_y * y) + static_cast<int>(below(rng, 5)) - 2;
                break;
            case Content::Checkerboard:
                value = ((x + y) % 2 == 0) ? 0 : max;
                break;
            case Content::Maximum:
                value = max;
                break;
            case Content::Zero:
                value = 0;
                break;
            case Content::Stripes:
                value = (x % 2 == 0) ? 0 : max;
                break;
            case Content::ExtremeNoise:
                value = below(rng, 2) == 0 ? 0 : max;
                break;
            case Content::LowNoise:
                value = base + static_cast<int>(below(rng, 33)) - 16;
                break;
            case Content::Count:
                break;
            }
            plane[(static_cast<size_t>(y) * static_cast<size_t>(width)) + static_cast<size_t>(x)] =
                static_cast<Sample>(std::clamp(value, 0, max));
        }
    }
    return plane;
}

// The restored luma: the pre-restoration luma plus a little noise, as a Wiener filter leaves it.
std::vector<Sample> restore(std::vector<Sample> const& plane, BitDepth depth, std::mt19937& rng) {
    int const max = nyav2::max_sample(depth);
    std::vector<Sample> out = plane;
    for (Sample& sample : out) {
        sample = static_cast<Sample>(
            std::clamp(static_cast<int>(sample) + static_cast<int>(below(rng, 9)) - 4, 0, max)
        );
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Cases

struct Layout {
    int width = 0; // coded luma plane
    int height = 0;
    int sb = 64;
    std::vector<int> col_starts; // luma samples, the width last
    std::vector<int> row_starts;

    [[nodiscard]] GdfTileGrid grid() const {
        return {col_starts, row_starts};
    }
};

// Coded sizes are multiples of 8 (`MiCols * 4`); the visible size, which AVM allocates, is up
// to 7 samples less. Tile starts are superblock multiples.
std::vector<Layout> layouts() {
    return {
        {8, 8, 64, {0, 8}, {0, 8}},
        {16, 24, 64, {0, 16}, {0, 24}},
        {40, 24, 64, {0, 40}, {0, 24}},
        {72, 136, 64, {0, 72}, {0, 136}},
        {136, 200, 128, {0, 136}, {0, 200}},
        {200, 264, 64, {0, 200}, {0, 264}},
        {520, 72, 64, {0, 520}, {0, 72}},
        // Tile edges at an odd number of 64 sample superblocks, then at even ones.
        {200, 264, 64, {0, 64, 200}, {0, 128, 264}},
        {264, 264, 64, {0, 128, 264}, {0, 64, 192, 264}},
        {264, 200, 64, {0, 128, 264}, {0, 128, 200}},
        {272, 272, 128, {0, 128, 272}, {0, 128, 272}},
        {264, 264, 256, {0, 256, 264}, {0, 256, 264}},
        {136, 264, 64, {0, 64, 128, 136}, {0, 64, 128, 192, 264}},
    };
}

struct Config {
    Layout layout;
    BitDepth depth = BitDepth::Eight;
    bool intra = true;
    // Distances of the two leading references, -1 where absent.
    std::array<int, 2> distances{-1, -1};
    bool per_block = false;
    bool unit_matches_sb = false;
    bool across_disabled = false;
    bool lossless = false;
    int qc = 0;
    int scale_idx = 0;
    int base_q_idx = 0;
    Content cdef_content = Content::Smooth;
    Content deblocked_content = Content::Smooth;
};

// The two leading reference distances for each refDstIdx 1 to 5.
std::array<int, 2> distances_for(int target, std::mt19937& rng) {
    switch (target) {
    case 1:
        return {1, below(rng, 2) == 0 ? 1 : 0};
    case 2:
        return {2, 1};
    case 3:
        return {-1, 3 + static_cast<int>(below(rng, 3))};
    case 4:
        return {6 + static_cast<int>(below(rng, 5)), 2};
    default:
        return below(rng, 3) == 0 ? std::array<int, 2>{-1, -1}
                                  : std::array<int, 2>{11 + static_cast<int>(below(rng, 30)), 5};
    }
}

std::vector<int> present_distances(std::array<int, 2> const& distances) {
    std::vector<int> present;
    for (int const distance : distances) {
        if (distance >= 0) {
            present.push_back(distance);
        }
    }
    return present;
}

// ---------------------------------------------------------------------------------------------
// AVM side

int log2_of(int value) {
    int log = 0;
    while ((1 << log) < value) {
        ++log;
    }
    return log;
}

// The parts of AVM's frame state that the process reads, and the buffers it allocates.
struct AvmFrame {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<RefCntBuffer> current = std::make_unique<RefCntBuffer>();
    std::array<std::unique_ptr<RefCntBuffer>, 2> refs;
    std::vector<MB_MODE_INFO> infos;
    std::vector<MB_MODE_INFO*> grid;
    YV12_BUFFER_CONFIG deblocked{};

    AvmFrame() = default;
    AvmFrame(AvmFrame const&) = delete;
    AvmFrame& operator=(AvmFrame const&) = delete;

    ~AvmFrame() {
        free_gdf_buffers(&cm->gdf_info);
        avm_free_frame_buffer(&current->buf);
        avm_free_frame_buffer(&deblocked);
        avm_free(cm->rst_info[0].boundaries.stripe_boundary_above);
        avm_free(cm->rst_info[0].boundaries.stripe_boundary_below);
    }

    void set_tiles(Layout const& layout) {
        int const sb_mi = layout.sb / 4;
        cm->mib_size = sb_mi;
        cm->mib_size_log2 = log2_of(sb_mi);
        cm->tiles.mib_size_log2 = cm->mib_size_log2;
        cm->mi_params.mi_cols = layout.width / 4;
        cm->mi_params.mi_rows = layout.height / 4;
        cm->mi_params.mi_stride = layout.width / 4;
        cm->tiles.mi_cols = cm->mi_params.mi_cols;
        cm->tiles.mi_rows = cm->mi_params.mi_rows;
        cm->tiles.cols = static_cast<int>(layout.col_starts.size()) - 1;
        cm->tiles.rows = static_cast<int>(layout.row_starts.size()) - 1;
        for (size_t i = 0; i + 1 < layout.col_starts.size(); ++i) {
            cm->tiles.col_start_sb[i] = layout.col_starts[i] / layout.sb;
        }
        cm->tiles.col_start_sb[layout.col_starts.size() - 1] =
            (layout.width + layout.sb - 1) / layout.sb;
        for (size_t i = 0; i + 1 < layout.row_starts.size(); ++i) {
            cm->tiles.row_start_sb[i] = layout.row_starts[i] / layout.sb;
        }
        cm->tiles.row_start_sb[layout.row_starts.size() - 1] =
            (layout.height + layout.sb - 1) / layout.sb;
    }

    // Segment ids for the 4x4 units, with a random lossless flag per segment. Returns the
    // lossless map the process takes, one byte per unit.
    std::vector<uint8_t> set_segments(std::mt19937& rng, bool lossless) {
        size_t const units =
            static_cast<size_t>(cm->mi_params.mi_cols) * static_cast<size_t>(cm->mi_params.mi_rows);
        infos.assign(units, MB_MODE_INFO{});
        grid.assign(units, nullptr);
        std::vector<uint8_t> map(units, 0);
        cm->mi_params.mi_grid_base = grid.data();
        bool any = false;
        for (int segment = 0; segment < 4; ++segment) {
            cm->features.lossless_segment[segment] =
                lossless && (segment == 0 || below(rng, 2) == 0);
            any = any || cm->features.lossless_segment[segment];
        }
        cm->features.has_lossless_segment = any;
        for (size_t i = 0; i < units; ++i) {
            infos[i].segment_id = below(rng, 4) & 15U;
            grid[i] = &infos[i];
            map[i] = cm->features.lossless_segment[infos[i].segment_id] ? 1 : 0;
        }
        return map;
    }

    // The frame header and sequence header values, and the reference frames.
    void set_headers(Config const& config) {
        cm->cur_frame = current.get();
        cm->seq_params.disable_loopfilters_across_tiles = config.across_disabled ? 1 : 0;
        cm->seq_params.gdf_unit_matches_sb_size = config.unit_matches_sb ? 1 : 0;
        cm->seq_params.subsampling_x = 1;
        cm->seq_params.subsampling_y = 1;
        cm->quant_params.base_qindex = config.base_q_idx;
        cm->current_frame.frame_type = config.intra ? KEY_FRAME : INTER_FRAME;
        current->buf.bit_depth = static_cast<unsigned>(nyav2::bit_count(config.depth));
        set_references(config.distances);
    }

    // Reference 0 is a past frame and reference 1 a future one; a negative distance leaves the
    // reference out. A third reference with a huge distance must be ignored.
    void set_references(std::array<int, 2> const& distances) {
        for (int ref = 0; ref < 2; ++ref) {
            auto const slot = static_cast<size_t>(ref);
            cm->remapped_ref_idx[ref] = INVALID_IDX;
            if (distances[slot] < 0) {
                continue;
            }
            refs[slot] = std::make_unique<RefCntBuffer>();
            cm->ref_frame_map[ref] = refs[slot].get();
            cm->remapped_ref_idx[ref] = ref;
        }
        cm->ref_frames_info.num_past_refs = 1;
        cm->ref_frames_info.past_refs[0] = 0;
        cm->ref_frames_info.num_future_refs = 1;
        cm->ref_frames_info.future_refs[0] = 1;
        cm->ref_frames_info.ref_frame_distance[0] = std::max(distances[0], 0);
        cm->ref_frames_info.ref_frame_distance[1] = -std::max(distances[1], 0);
    }
};

// Everything AVM produced for one case.
struct AvmResult {
    std::vector<Sample> luma;
    // The saved deblocked rows: `boundary_rows` rows of the picture width.
    std::vector<Sample> above;
    std::vector<Sample> below;
    int boundary_rows = 0;
    int block_size = 0;
    int block_count = 0;
    int block_cols = 0;
    int block_rows = 0;
    int ref_dst_idx = 0;
    int qp_idx = 0;
};

void copy_to_avm(std::vector<Sample> const& plane, YV12_BUFFER_CONFIG& buf, Layout const& layout) {
    for (int y = 0; y < layout.height; ++y) {
        std::copy_n(
            plane.data() + (static_cast<ptrdiff_t>(y) * layout.width),
            layout.width,
            buf.buffers[0] + (static_cast<ptrdiff_t>(y) * buf.y_stride)
        );
    }
}

std::vector<Sample> copy_from_avm(YV12_BUFFER_CONFIG const& buf, Layout const& layout) {
    std::vector<Sample> plane(
        static_cast<size_t>(layout.width) * static_cast<size_t>(layout.height)
    );
    for (int y = 0; y < layout.height; ++y) {
        std::copy_n(
            buf.buffers[0] + (static_cast<ptrdiff_t>(y) * buf.y_stride),
            layout.width,
            plane.data() + (static_cast<ptrdiff_t>(y) * layout.width)
        );
    }
    return plane;
}

// The rows of saved boundary lines in AVM's buffer, copied out to `layout.width` columns.
std::vector<Sample> copy_boundary(
    RestorationStripeBoundaries const& boundaries,
    bool above,
    Layout const& layout,
    int rows
) {
    uint16_t const* base =
        (above ? boundaries.stripe_boundary_above : boundaries.stripe_boundary_below)
        + RESTORATION_BORDER_HORZ;
    std::vector<Sample> out(static_cast<size_t>(layout.width) * static_cast<size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        std::copy_n(
            base + (static_cast<ptrdiff_t>(row) * boundaries.stripe_boundary_stride),
            layout.width,
            out.data() + (static_cast<ptrdiff_t>(row) * layout.width)
        );
    }
    return out;
}

// Runs the decoder's GDF sequence: the deblocked rows are saved, the pre-restoration luma is
// copied, the after-CDEF rows are saved, then the frame holds the restored luma and
// `gdf_filter_frame` runs.
AvmResult run_avm(
    AvmFrame& frame,
    Config const& config,
    std::vector<Sample> const& cdef,
    std::vector<Sample> const& deblocked,
    std::vector<Sample> const& restored,
    std::vector<int32_t> const& block_flags,
    std::mt19937& rng
) {
    AV2_COMMON& cm = *frame.cm;
    Layout const& layout = config.layout;
    // The visible size is up to 7 samples below the coded size; AVM allocates the coded size.
    int const visible_width = layout.width - static_cast<int>(below(rng, 8));
    int const visible_height = layout.height - static_cast<int>(below(rng, 8));
    CHECK(
        avm_alloc_frame_buffer(
            &frame.current->buf,
            visible_width,
            visible_height,
            1,
            1,
            64,
            32,
            false
        )
        == 0
    );
    CHECK(
        avm_alloc_frame_buffer(&frame.deblocked, visible_width, visible_height, 1, 1, 64, 32, false)
        == 0
    );
    CHECK(frame.current->buf.y_width == layout.width);
    CHECK(frame.current->buf.y_height == layout.height);
    frame.current->buf.bit_depth = static_cast<unsigned>(nyav2::bit_count(config.depth));
    frame.deblocked.bit_depth = frame.current->buf.bit_depth;

    AvmResult result;
    result.ref_dst_idx = gdf_get_ref_dst_idx(&cm);
    result.qp_idx = gdf_get_qp_idx_base(&cm) + config.qc;
    result.block_size = cm.gdf_info.gdf_block_size;
    result.block_count = cm.gdf_info.gdf_block_num;
    result.block_cols = cm.gdf_info.gdf_block_num_w;
    result.block_rows = cm.gdf_info.gdf_block_num_h;
    for (size_t i = 0; i < block_flags.size() && std::cmp_less(i, result.block_count); ++i) {
        cm.gdf_info.gdf_block_flags[i] = block_flags[i];
    }

    av2_alloc_restoration_boundary_buffers(&cm, 1);
    RestorationStripeBoundaries& boundaries = cm.rst_info[0].boundaries;
    // Rows that no stripe uses hold garbage, so that reading one shows.
    for (uint16_t* buffer : {boundaries.stripe_boundary_above, boundaries.stripe_boundary_below}) {
        for (int64_t i = 0; i < boundaries.stripe_boundary_size / 2; ++i) {
            buffer[i] = static_cast<uint16_t>(
                below(rng, static_cast<uint32_t>(nyav2::max_sample(config.depth)) + 1)
            );
        }
    }
    copy_to_avm(deblocked, frame.deblocked, layout);
    save_tile_row_boundary_lines(&frame.deblocked, 0, &cm, 0);
    copy_to_avm(cdef, frame.current->buf, layout);
    gdf_copy_guided_frame(&cm);
    save_tile_row_boundary_lines(&frame.current->buf, 0, &cm, 1);
    copy_to_avm(restored, frame.current->buf, layout);
    result.boundary_rows = boundaries.num_stripes * RESTORATION_CTX_VERT;
    result.above = copy_boundary(boundaries, true, layout, result.boundary_rows);
    result.below = copy_boundary(boundaries, false, layout, result.boundary_rows);

    gdf_filter_frame(&cm);
    gdf_free_guided_frame(&cm);
    result.luma = copy_from_avm(frame.current->buf, layout);
    return result;
}

// ---------------------------------------------------------------------------------------------
// Our side

// A plane with a row stride that is not its width.
struct PaddedPlane {
    std::vector<Sample> data;
    ptrdiff_t stride = 0;
    int width = 0;
    int height = 0;

    PaddedPlane(std::vector<Sample> const& plane, int width_in, int height_in, int pad)
        : data(static_cast<size_t>(width_in + pad) * static_cast<size_t>(height_in), 0)
        , stride(width_in + pad)
        , width(width_in)
        , height(height_in) {
        for (int y = 0; y < height; ++y) {
            std::copy_n(
                plane.data() + (static_cast<ptrdiff_t>(y) * width),
                width,
                data.data() + (y * stride)
            );
        }
    }

    [[nodiscard]] nyav2::PlaneView view() {
        return {data.data(), stride, width, height};
    }

    [[nodiscard]] nyav2::ConstPlaneView const_view() const {
        return {data.data(), stride, width, height};
    }

    [[nodiscard]] std::vector<Sample> rows() const {
        std::vector<Sample> out(static_cast<size_t>(width) * static_cast<size_t>(height));
        for (int y = 0; y < height; ++y) {
            std::copy_n(
                data.data() + (y * stride),
                width,
                out.data() + (static_cast<ptrdiff_t>(y) * width)
            );
        }
        return out;
    }

    void poison_rows(int begin, int end, int max, std::mt19937& rng) {
        for (int y = std::max(begin, 0); y < std::min(end, height); ++y) {
            for (int x = 0; x < width; ++x) {
                data[static_cast<size_t>((y * stride) + x)] =
                    static_cast<Sample>(below(rng, static_cast<uint32_t>(max) + 1));
            }
        }
    }
};

// The inputs of one case in our types.
struct Ours {
    PaddedPlane luma;
    PaddedPlane cdef;
    PaddedPlane above;
    PaddedPlane below;
    std::vector<uint8_t> flags;
    int flag_cols = 0;
    std::vector<uint8_t> lossless;
    bool has_lossless = false;

    [[nodiscard]] GdfPicture picture(Layout const& layout) {
        GdfPicture picture;
        picture.luma = luma.view();
        picture.cdef_luma = cdef.const_view();
        picture.above = above.const_view();
        picture.below = below.const_view();
        picture.block_flags =
            {flags.data(), flag_cols, flag_cols, static_cast<int>(flags.size()) / flag_cols};
        if (has_lossless) {
            picture.lossless =
                {lossless.data(), layout.width / 4, layout.width / 4, layout.height / 4};
        }
        picture.tiles = layout.grid();
        return picture;
    }
};

Ours make_ours(
    Layout const& layout,
    std::vector<Sample> const& cdef,
    std::vector<Sample> const& restored,
    AvmResult const& avm,
    std::vector<uint8_t> const& flags,
    int flag_cols,
    std::vector<uint8_t> const& lossless,
    bool has_lossless,
    std::mt19937& rng
) {
    int const pad = 1 + static_cast<int>(below(rng, 9));
    return {
        PaddedPlane(restored, layout.width, layout.height, pad),
        PaddedPlane(cdef, layout.width, layout.height, pad + 2),
        PaddedPlane(avm.above, layout.width, avm.boundary_rows, pad),
        PaddedPlane(avm.below, layout.width, avm.boundary_rows, pad),
        flags,
        flag_cols,
        lossless,
        has_lossless,
    };
}

// A stripe as the test restates it from the spec: the rows it filters.
struct StripeRows {
    int index = 0;
    int first = 0;
    int end = 0;
};

std::vector<StripeRows> stripes_of(Layout const& layout) {
    std::vector<StripeRows> stripes;
    int index = 0;
    for (size_t tile_row = 0; tile_row + 1 < layout.row_starts.size(); ++tile_row) {
        int const top = layout.row_starts[tile_row];
        int const bottom = layout.row_starts[tile_row + 1];
        for (int start = top - 8; start < bottom; start += 64) {
            stripes.push_back({index++, std::max(start, top), std::min(start + 64, bottom)});
        }
    }
    return stripes;
}

// Splits a picture into calls on superblock rows, each on a copy in which every row the call
// is not entitled to read holds garbage, and checks the rows it writes against `expected`.
void check_row_access(
    Layout const& layout,
    GdfFrameParams const& params,
    Ours const& inputs,
    std::vector<Sample> const& expected,
    std::mt19937& rng
) {
    int const max = nyav2::max_sample(params.depth);
    int const sb_rows = (layout.height + layout.sb - 1) / layout.sb;
    auto const stripes = stripes_of(layout);
    for (int step : {1, 2}) {
        int next_begin = 0;
        for (int first = 0; first < sb_rows; first += step) {
            int const count = std::min(step, sb_rows - first);
            GdfRowAccess const access =
                nyav2::gdf_row_access(params, layout.grid(), layout.sb, first, count);
            ++coverage.row_calls;
            coverage.row_calls_with_two_rows += step == 2 ? 1 : 0;
            CHECK(!access.write.empty());
            if (step == 1) {
                CHECK(access.write.begin == next_begin);
                next_begin = access.write.end;
            }
            // The deblocked rows are only those beside a stripe edge.
            if (!access.deblocked_read.empty()) {
                ++coverage.row_calls_with_boundary;
                CHECK(access.deblocked_read.begin >= access.write.begin - 2);
                CHECK(access.deblocked_read.end <= access.write.end + 2);
            }
            CHECK(access.cdef_read.begin >= access.write.begin - nyav2::gdf_border);
            CHECK(access.cdef_read.end <= access.write.end + nyav2::gdf_border);

            Ours copy = inputs;
            copy.luma.poison_rows(0, access.write.begin, max, rng);
            copy.luma.poison_rows(access.write.end, layout.height, max, rng);
            std::vector<Sample> const before = copy.luma.rows();
            copy.cdef.poison_rows(0, access.cdef_read.begin, max, rng);
            copy.cdef.poison_rows(access.cdef_read.end, layout.height, max, rng);
            for (StripeRows const& stripe : stripes) {
                bool const included =
                    stripe.first >= access.write.begin && stripe.end <= access.write.end;
                if (!included) {
                    copy.above.poison_rows(2 * stripe.index, (2 * stripe.index) + 2, max, rng);
                    copy.below.poison_rows(2 * stripe.index, (2 * stripe.index) + 2, max, rng);
                }
            }
            nyav2::gdf_filter_rows(params, copy.picture(layout), layout.sb, first, count);
            std::vector<Sample> const after = copy.luma.rows();
            for (int y = 0; y < layout.height; ++y) {
                bool const inside = y >= access.write.begin && y < access.write.end;
                auto const& wanted = inside ? expected : before;
                for (int x = 0; x < layout.width; ++x) {
                    auto const i = (static_cast<size_t>(y) * static_cast<size_t>(layout.width))
                                   + static_cast<size_t>(x);
                    if (after[i] != wanted[i]) {
                        CHECK(after[i] == wanted[i]);
                        return;
                    }
                }
            }
        }
    }
}

// One case: AVM and ours on the same planes.
void run_case(Config const& config, std::mt19937& rng) {
    Layout const& layout = config.layout;
    GdfTileGrid const grid = layout.grid();
    AvmFrame frame;
    frame.set_tiles(layout);
    frame.set_headers(config);
    init_gdf(frame.cm.get());
    alloc_gdf_buffers(&frame.cm->gdf_info);
    frame.cm->gdf_info.gdf_mode = config.per_block ? 2 : 1;
    frame.cm->gdf_info.gdf_pic_qp_idx = config.qc;
    frame.cm->gdf_info.gdf_pic_scale_idx = config.scale_idx;
    std::vector<uint8_t> const lossless = frame.set_segments(rng, config.lossless);
    bool const has_lossless = frame.cm->features.has_lossless_segment != 0;

    int const block_size = nyav2::gdf_block_size(layout.sb, config.unit_matches_sb, grid);
    int const flag_cols = nyav2::gdf_blocks_across(layout.width, block_size);
    int const flag_rows = nyav2::gdf_blocks_across(layout.height, block_size);
    std::vector<uint8_t> flags(static_cast<size_t>(flag_cols) * static_cast<size_t>(flag_rows));
    int on = 0;
    for (uint8_t& flag : flags) {
        flag = static_cast<uint8_t>(below(rng, 3) != 0 ? 1 : 0);
        on += flag;
    }
    if (config.per_block && flags.size() > 1 && on == static_cast<int>(flags.size())) {
        flags[below(rng, static_cast<uint32_t>(flags.size()))] = 0;
    }
    std::vector<int32_t> const avm_flags(flags.begin(), flags.end());

    auto cdef = make_plane(layout.width, layout.height, config.depth, config.cdef_content, rng);
    auto deblocked =
        make_plane(layout.width, layout.height, config.depth, config.deblocked_content, rng);
    auto restored = restore(cdef, config.depth, rng);
    AvmResult const avm = run_avm(frame, config, cdef, deblocked, restored, avm_flags, rng);

    // The frame parameters in our terms, tied to AVM's own derivation.
    GdfFrameParams params;
    params.depth = config.depth;
    params.per_block = config.per_block;
    params.block_size = block_size;
    params.qp_idx = nyav2::gdf_qp_idx(config.base_q_idx, config.intra, config.depth, config.qc);
    auto const present = present_distances(config.distances);
    params.ref_dst_idx = nyav2::gdf_ref_dst_idx(config.intra, present);
    params.scale = config.scale_idx + 1;
    params.across_tiles_disabled = config.across_disabled;
    CHECK(params.qp_idx == avm.qp_idx);
    CHECK(params.ref_dst_idx == avm.ref_dst_idx);
    CHECK(block_size == avm.block_size);
    CHECK(flag_cols == avm.block_cols);
    CHECK(flag_rows == avm.block_rows);
    CHECK(flag_cols * flag_rows == avm.block_count);
    CHECK(avm.boundary_rows == 2 * nyav2::gdf_stripe_count(grid));

    Ours ours =
        make_ours(layout, cdef, restored, avm, flags, flag_cols, lossless, has_lossless, rng);
    nyav2::gdf_filter_frame(params, ours.picture(layout), layout.sb);
    std::vector<Sample> const result = ours.luma.rows();
    CHECK(result == avm.luma);

    // Samples the filter changed: the comparison proves little where it changes none.
    int changed = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        changed += result[i] != restored[i] ? 1 : 0;
    }
    coverage.qp_changed.at(static_cast<size_t>(params.qp_idx)) += changed;
    coverage.ref_changed.at(static_cast<size_t>(params.ref_dst_idx)) += changed;
    coverage.scale_changed.at(static_cast<size_t>(params.scale)) += changed;
    coverage.depth_changed.at(config.depth == BitDepth::Eight ? 0 : 1) += changed;

    // Row access: calls on superblock rows give the same picture with nothing else read.
    Ours pristine =
        make_ours(layout, cdef, restored, avm, flags, flag_cols, lossless, has_lossless, rng);
    check_row_access(layout, params, pristine, avm.luma, rng);

    // Coverage.
    ++coverage.qp_idx.at(static_cast<size_t>(params.qp_idx));
    ++coverage.ref_dst_idx.at(static_cast<size_t>(params.ref_dst_idx));
    ++coverage.scale.at(static_cast<size_t>(params.scale));
    ++coverage.depth.at(config.depth == BitDepth::Eight ? 0 : 1);
    coverage.whole_frame += config.per_block ? 0 : 1;
    coverage.per_block_mixed +=
        (config.per_block && on > 0 && on < static_cast<int>(flags.size())) ? 1 : 0;
    coverage.several_tile_cols += layout.col_starts.size() > 2 ? 1 : 0;
    coverage.several_tile_rows += layout.row_starts.size() > 2 ? 1 : 0;
    bool const tiled = layout.col_starts.size() > 2 || layout.row_starts.size() > 2;
    coverage.across_disabled += (config.across_disabled && tiled) ? 1 : 0;
    coverage.across_enabled_tiles += (!config.across_disabled && tiled) ? 1 : 0;
    bool const tile_rows = layout.row_starts.size() > 2;
    bool const tile_cols = layout.col_starts.size() > 2;
    coverage.tile_rows_across_disabled += (tile_rows && config.across_disabled) ? 1 : 0;
    coverage.tile_rows_across_enabled += (tile_rows && !config.across_disabled) ? 1 : 0;
    coverage.tile_cols_across_disabled += (tile_cols && config.across_disabled) ? 1 : 0;
    coverage.tile_cols_across_enabled += (tile_cols && !config.across_disabled) ? 1 : 0;
    coverage.tiled_per_block += (tiled && config.per_block) ? 1 : 0;
    coverage.lossless_cases += has_lossless ? 1 : 0;
    coverage.stripes_over_three += nyav2::gdf_stripe_count(grid) > 3 ? 1 : 0;
    coverage.unit_matches_sb += config.unit_matches_sb ? 1 : 0;
    coverage.block_64_from_odd_edge +=
        (layout.sb == 64 && !config.unit_matches_sb && block_size == 64) ? 1 : 0;
    coverage.block_256 += block_size == 256 ? 1 : 0;
    GdfRowAccess const whole = nyav2::gdf_row_access(
        params,
        grid,
        layout.sb,
        0,
        (layout.height + layout.sb - 1) / layout.sb
    );
    CHECK(whole.write.begin == 0 && whole.write.end == layout.height);
    coverage.boundary_rows_read += whole.deblocked_read.empty() ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// Derived parameters, against AVM's own functions

void check_qp_idx() {
    auto cm = std::make_unique<AV2_COMMON>();
    auto current = std::make_unique<RefCntBuffer>();
    cm->cur_frame = current.get();
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve}) {
        current->buf.bit_depth = static_cast<unsigned>(nyav2::bit_count(depth));
        for (int type : {KEY_FRAME, INTRA_ONLY_FRAME, INTER_FRAME}) {
            cm->current_frame.frame_type = static_cast<FRAME_TYPE>(type);
            bool const intra = type != INTER_FRAME;
            for (int base_q_idx = 0; base_q_idx < 400; ++base_q_idx) {
                cm->quant_params.base_qindex = base_q_idx;
                int const base = gdf_get_qp_idx_base(cm.get());
                for (int qc = 0; qc < 4; ++qc) {
                    CHECK(nyav2::gdf_qp_idx(base_q_idx, intra, depth, qc) == base + qc);
                }
            }
        }
    }
}

void check_ref_dst_idx() {
    auto cm = std::make_unique<AV2_COMMON>();
    auto current = std::make_unique<RefCntBuffer>();
    std::array<std::unique_ptr<RefCntBuffer>, 3> refs;
    for (auto& ref : refs) {
        ref = std::make_unique<RefCntBuffer>();
    }
    cm->cur_frame = current.get();
    // Intra frames ignore the references.
    for (FRAME_TYPE const type : {KEY_FRAME, INTRA_ONLY_FRAME}) {
        cm->current_frame.frame_type = type;
        CHECK(gdf_get_ref_dst_idx(cm.get()) == 0);
        std::array<int, 2> const distances{4, 9};
        CHECK(nyav2::gdf_ref_dst_idx(true, distances) == 0);
    }
    cm->current_frame.frame_type = INTER_FRAME;
    std::vector<int> const values{-1, 0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 30};
    for (bool const swap : {false, true}) {
        for (int const first : values) {
            for (int const second : values) {
                // References 0 and 1 in the past and future lists, or the other way round. A
                // third reference with a long distance is in the lists and must not count.
                std::array<int, 3> const distance{first, second, 40};
                for (int ref = 0; ref < 3; ++ref) {
                    auto const slot = static_cast<size_t>(ref);
                    cm->remapped_ref_idx[ref] = distance[slot] < 0 ? INVALID_IDX : ref;
                    cm->ref_frame_map[ref] = refs[slot].get();
                    cm->ref_frames_info.ref_frame_distance[ref] =
                        (ref == 1 ? -1 : 1) * std::max(distance[slot], 0);
                }
                auto& info = cm->ref_frames_info;
                info.num_past_refs = 2;
                info.past_refs[0] = swap ? 1 : 0;
                info.past_refs[1] = 2;
                info.num_future_refs = 1;
                info.future_refs[0] = swap ? 0 : 1;
                std::vector<int> present;
                for (int const d : {first, second}) {
                    if (d >= 0) {
                        present.push_back(d);
                    }
                }
                CHECK(nyav2::gdf_ref_dst_idx(false, present) == gdf_get_ref_dst_idx(cm.get()));
            }
        }
    }
}

// GdfBlkSize against `init_gdf` for tile layouts with and without odd edges.
void check_block_size() {
    for (Layout const& layout : layouts()) {
        for (bool const matches : {false, true}) {
            if (layout.sb != 64 && matches) {
                continue;
            }
            AvmFrame frame;
            frame.set_tiles(layout);
            frame.cm->seq_params.gdf_unit_matches_sb_size = matches ? 1 : 0;
            init_gdf(frame.cm.get());
            CHECK(
                frame.cm->gdf_info.gdf_block_size
                == nyav2::gdf_block_size(layout.sb, matches, layout.grid())
            );
        }
    }
    // A tile edge at 192 is an odd multiple of 64 too.
    Layout odd{264, 264, 64, {0, 192, 264}, {0, 264}};
    AvmFrame frame;
    frame.set_tiles(odd);
    init_gdf(frame.cm.get());
    CHECK(frame.cm->gdf_info.gdf_block_size == 64);
    CHECK(nyav2::gdf_block_size(64, false, odd.grid()) == 64);
}

// AVM's frame driver shifts 12-bit input down to 10 bits before the network sees it, the spec
// does not (Docs/avm-spec-divergences.md), so there is nothing to compare at 12 bits. Check
// that the spec's version stays in range and leaves flat content alone.
void check_twelve_bit() {
    std::mt19937 rng(12);
    Layout const layout{72, 136, 64, {0, 72}, {0, 136}};
    for (Content const content : {Content::ExtremeNoise, Content::Smooth, Content::Maximum}) {
        auto cdef = make_plane(layout.width, layout.height, BitDepth::Twelve, content, rng);
        auto restored = restore(cdef, BitDepth::Twelve, rng);
        size_t const rows = static_cast<size_t>(2 * nyav2::gdf_stripe_count(layout.grid()));
        std::vector<Sample> const boundary = make_plane(
            layout.width,
            static_cast<int>(rows),
            BitDepth::Twelve,
            Content::Uniform,
            rng
        );
        PaddedPlane luma(restored, layout.width, layout.height, 3);
        PaddedPlane cdef_plane(cdef, layout.width, layout.height, 5);
        PaddedPlane above(boundary, layout.width, static_cast<int>(rows), 1);
        PaddedPlane below(boundary, layout.width, static_cast<int>(rows), 2);
        GdfFrameParams params;
        params.depth = BitDepth::Twelve;
        params.qp_idx = 3;
        params.ref_dst_idx = 2;
        params.scale = 4;
        GdfPicture picture;
        picture.luma = luma.view();
        picture.cdef_luma = cdef_plane.const_view();
        picture.above = above.const_view();
        picture.below = below.const_view();
        picture.tiles = layout.grid();
        nyav2::gdf_filter_frame(params, picture, layout.sb);
        auto const out = luma.rows();
        int changed = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            CHECK(out[i] <= nyav2::max_sample(BitDepth::Twelve));
            changed += out[i] != restored[i] ? 1 : 0;
        }
        CHECK(content == Content::Maximum || changed > 0);
    }
}

void run_cases() {
    std::mt19937 rng(41);
    int number = 0;
    for (Layout const& layout : layouts()) {
        for (BitDepth const depth : depths) {
            for (int variant = 0; variant < 6; ++variant) {
                Config config;
                config.layout = layout;
                config.depth = depth;
                // Intra on the first variant, then each refDstIdx.
                config.intra = variant == 0;
                if (!config.intra) {
                    config.distances = distances_for(variant, rng);
                }
                config.per_block = (number % 2) == 1 || variant == 5;
                config.unit_matches_sb = layout.sb == 64 && (number % 5) == 0;
                config.across_disabled = ((number / 2) % 2) == 1;
                config.lossless = (number % 3) == 0;
                config.qc = (number / 3) % 4;
                config.scale_idx = (number / 2) % 4;
                config.base_q_idx = static_cast<int>(below(rng, 256));
                config.cdef_content = static_cast<Content>(below(rng, content_count));
                config.deblocked_content = static_cast<Content>(below(rng, content_count));
                // Mostly textured content keeps every filter class busy.
                if ((number % 4) != 0) {
                    config.cdef_content = (number % 2) == 0 ? Content::Smooth : Content::LowNoise;
                }
                run_case(config, rng);
                ++number;
            }
        }
    }
}

} // namespace

int main() {
    check_qp_idx();
    check_ref_dst_idx();
    check_block_size();
    check_twelve_bit();
    run_cases();

    for (int count : coverage.qp_idx) {
        CHECK(count > 0);
    }
    for (int count : coverage.ref_dst_idx) {
        CHECK(count > 0);
    }
    for (size_t scale = 1; scale < coverage.scale.size(); ++scale) {
        CHECK(coverage.scale[scale] > 0);
    }
    CHECK(coverage.depth[0] > 0 && coverage.depth[1] > 0);
    for (int count : coverage.qp_changed) {
        CHECK(count > 100);
    }
    for (int count : coverage.ref_changed) {
        CHECK(count > 100);
    }
    for (size_t scale = 1; scale < coverage.scale.size(); ++scale) {
        CHECK(coverage.scale_changed[scale] > 100);
    }
    CHECK(coverage.depth_changed[0] > 1000 && coverage.depth_changed[1] > 1000);
    CHECK(coverage.whole_frame > 0);
    CHECK(coverage.per_block_mixed > 0);
    CHECK(coverage.several_tile_cols > 0);
    CHECK(coverage.several_tile_rows > 0);
    CHECK(coverage.across_disabled > 0);
    CHECK(coverage.across_enabled_tiles > 0);
    CHECK(coverage.tile_rows_across_disabled > 0);
    CHECK(coverage.tile_rows_across_enabled > 0);
    CHECK(coverage.tile_cols_across_disabled > 0);
    CHECK(coverage.tile_cols_across_enabled > 0);
    CHECK(coverage.tiled_per_block > 0);
    CHECK(coverage.lossless_cases > 0);
    CHECK(coverage.boundary_rows_read > 0);
    CHECK(coverage.stripes_over_three > 0);
    CHECK(coverage.unit_matches_sb > 0);
    CHECK(coverage.block_64_from_odd_edge > 0);
    CHECK(coverage.block_256 > 0);
    CHECK(coverage.row_calls > 0);
    CHECK(coverage.row_calls_with_boundary > 0);
    CHECK(coverage.row_calls_with_two_rows > 0);
    return check_result();
}
