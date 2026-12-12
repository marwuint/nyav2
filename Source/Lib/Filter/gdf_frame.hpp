#pragma once

#include "Common/sample.hpp"
#include "Filter/gdf_block.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <functional>
#include <span>

namespace nyav2 {

// The guided detail filter (GDF) over a picture, AV2 spec 5.18.7.9 (`gdf_params`), 5.20.10.3
// (`read_gdf`) and 7.20 (the call in "Loop restore block process", with 7.20.2 and 7.20.5). The
// per-unit filter is `gdf_block.hpp`; this file decides which samples each unit reads, where it
// applies, with which tables, and in what order a pipeline may run it.
//
// What the filter reads. GDF runs after loop restoration, but classifies and predicts from the
// luma plane as it was before restoration (`CdefFrame`: after deblocking, CDEF and CCSO). It
// adds the expected coding error to the restored luma (`LrFrame`). Only luma is filtered.
//
// Stripes. Like loop restoration, GDF works in stripes of 64 luma rows, offset upwards by 8
// rows, counted from the top of each tile row: stripe k covers tile rows [64k - 8, 64k + 56),
// and the first covers [0, 56). A stripe fetches the samples inside it from `CdefFrame`. A
// sample above or below the stripe comes from the saved deblocked rows (`CurrFrame`, before
// CDEF): the two rows next to the stripe, and the nearer one again for every row farther away.
// A sample outside the picture, or outside the tile when `disable_loopfilters_across_tiles` is
// set, is replaced by the nearest one inside (the clamp of `get_source_sample`).
//
// Tile starts are superblock aligned, so the stripes of neighbouring tile rows coincide, and a
// stripe that crosses a tile edge with `disable_loopfilters_across_tiles` clear is one stripe.
// The first stripe of a tile therefore reads `CdefFrame` rows above the tile (at most six),
// and the last reads rows below it, as `disable_loopfilters_across_tiles` clear lets a filter
// cross a tile edge.
//
// Picture area. The process visits `MiRows * 4` rows of `MiCols * 4` samples, the coded plane
// (`Picture::coded_plane`): the visible size rounded up to a multiple of 8. Units are 2x2
// groups of samples, which the even stripe, tile and block boundaries never split, so the
// "adjust to even alignment" step of AVM's `gdf_block_adjust_and_validate` has nothing to do.
//
// Rows per superblock row. A superblock row r of `sb` luma rows, in a tile row that spans
// [T, B), owns the stripes whose last filtered row lies in it. Its call, `gdf_filter_rows(r,
// 1)`, touches these picture rows (`gdf_row_access` computes them for any range):
//
//   write and read `luma`   [W0, W1), where W0 is T for the tile row's first superblock row and
//                           r * sb - 8 otherwise, and W1 is B for its last superblock row and
//                           (r + 1) * sb - 8 otherwise. The eight rows below an interior
//                           superblock row's bottom edge belong to the next call.
//   read `cdef_luma`        the same rows. With `disable_loopfilters_across_tiles` clear, also
//                           the six rows above T where W0 is T, and the six below B where W1 is
//                           B, if the picture has them: they are in the neighbouring tile row's
//                           superblock row.
//   read deblocked rows     for each stripe the call filters, rows S - 2 and S - 1 above its
//                           first row S and rows e and e + 1 below its end e, from `above` and
//                           `below`. So rows W0 - 2, W0 - 1, W1 and W1 + 1 and the rows beside
//                           the stripe edges between them. A stripe edge on the edge of the
//                           picture, or of the tile when `disable_loopfilters_across_tiles` is
//                           set, reads none: the edge row is repeated. With the flag clear, a
//                           tile edge reads none either: the stripe continues over it.
//
// So a call needs `luma` (loop restoration) and `cdef_luma` (CDEF and CCSO) final through
// W1 - 1, and the saved deblocked rows, which a pipeline saves before CDEF overwrites them. It
// never reads or writes anything outside those rows, which the oracle checks by running every
// call on a copy in which all other rows hold garbage. The output does not depend on the order
// of calls.

// Stripe geometry, in luma rows.
inline constexpr int gdf_stripe_height = 64;
inline constexpr int gdf_stripe_offset = 8;
// Saved deblocked rows above and below each stripe.
inline constexpr int gdf_boundary_rows = 2;
// A unit is at most this many samples wide. Block sizes and tile starts are multiples of it.
inline constexpr int gdf_unit_width = 64;
// GDF_MIN_SIZE: the smallest GdfBlkSize when it does not follow the superblock size.
inline constexpr int gdf_min_block_size = 128;

// Tile edges in luma samples, `tile count + 1` entries per direction: the first is 0 and the
// last is the width or height of the coded luma plane. Every start is a multiple of the
// superblock size (and so of `gdf_stripe_height`).
struct GdfTileGrid {
    std::span<int const> col_starts;
    std::span<int const> row_starts;
};

// One byte per entry; non-zero is on.
using ConstGdfFlagView = BasicPlaneView<uint8_t const>;

// Everything the process takes from the sequence and frame headers.
struct GdfFrameParams {
    BitDepth depth = BitDepth::Eight;
    // gdf_per_block: filter only the blocks whose `use_gdf` flag is set.
    bool per_block = false;
    // GdfBlkSize in luma samples: a multiple of `gdf_unit_width`. See `gdf_block_size`.
    int block_size = gdf_min_block_size;
    // qpIdx: `gdf_qp_idx`, 0 to 5.
    int qp_idx = 0;
    // refDstIdx: `gdf_ref_dst_idx`, 0 to 5.
    int ref_dst_idx = 0;
    // GdfPixScale, `gdf_pic_scale_idx + 1`.
    int scale = 1;
    // disable_loopfilters_across_tiles
    bool across_tiles_disabled = false;
    // The kernels that filter a unit, the scalar ones by default.
    GdfKernels kernels = {};
};

[[nodiscard]] constexpr bool gdf_params_valid(GdfFrameParams const& params) {
    return params.block_size >= gdf_unit_width && params.block_size % gdf_unit_width == 0
           && params.qp_idx >= 0 && params.qp_idx < gdf_qp_count && params.ref_dst_idx >= 0
           && params.ref_dst_idx < gdf_ref_dst_count && params.scale >= 1
           && params.scale <= gdf_max_pixel_scale;
}

// The planes and side information of one picture. Views have the size of the coded luma plane
// unless noted. The fields are read only except `luma`.
struct GdfPicture {
    // LrFrame[0]: the output of loop restoration, filtered in place. Never aliases `cdef_luma`.
    PlaneView luma;
    // CdefFrame[0]: the luma before loop restoration, as `luma` was handed to it.
    ConstPlaneView cdef_luma;
    // Saved deblocked rows. Stripe s, counted over the tile rows from the top (see
    // `gdf_stripe_count`), owns rows 2s and 2s + 1 of each view, as many samples wide as the
    // picture. In `above`, row 2s is the row two above the stripe and 2s + 1 the row just above
    // it; in `below`, row 2s is the row just below the stripe and 2s + 1 the next. A stripe
    // that has no row beyond its picture or tile edge leaves its entries unread.
    ConstPlaneView above;
    ConstPlaneView below;
    // GdfBlks: one flag per `block_size` block, `ceil(height / block_size)` rows of
    // `ceil(width / block_size)`. Unread unless `per_block`.
    ConstGdfFlagView block_flags;
    // One flag per 4x4 luma unit (MiRows rows of MiCols), non-zero where the unit's segment is
    // lossless and GDF must leave it alone. An empty view (null data) means no unit is.
    ConstGdfFlagView lossless;
    GdfTileGrid tiles;
};

[[nodiscard]] constexpr int gdf_blocks_across(int extent, int block_size) {
    return (extent + block_size - 1) / block_size;
}

// Number of stripes of a tile row of this height.
[[nodiscard]] constexpr int gdf_stripes_in_tile(int tile_height) {
    return (tile_height + gdf_stripe_offset + gdf_stripe_height - 1) / gdf_stripe_height;
}

// Number of stripes of the picture, and so half the height of `above` and `below`.
[[nodiscard]] int gdf_stripe_count(GdfTileGrid const& tiles) NY_PRE(tiles.row_starts.size() >= 2);

// O(1) consistency of a picture with its parameters and the superblock size: view shapes and
// the tile grid's ends. It cannot see the data, nor that every tile start is superblock aligned.
[[nodiscard]] bool gdf_picture_valid(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size
);

// The arguments of `gdf_filter_rows`.
[[nodiscard]] bool gdf_rows_args_valid(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int first_sb_row,
    int sb_row_count
);

// GdfBlkSize (5.18.7.9), `sb_size` being the superblock width in luma samples (64, 128 or
// 256). `gdf_unit_matches_sb_size` is the sequence header flag. With a 64x64 superblock, a
// tile edge at an odd multiple of 64 forces 64.
[[nodiscard]] int gdf_block_size(
    int sb_size,
    bool unit_matches_sb_size,
    GdfTileGrid const& tiles
) NY_PRE(sb_size == 64 || sb_size == 128 || sb_size == 256);

// qpIdx (7.20.1): the picture's quantizer class plus `gdf_pic_qc_idx` (0 to 3).
[[nodiscard]] int gdf_qp_idx(
    int base_q_idx,
    bool frame_is_intra,
    BitDepth depth,
    int pic_qc_idx
) NY_PRE(pic_qc_idx >= 0 && pic_qc_idx <= 3);

// refDstIdx (7.20.1). `distances` holds FrameDistance of the (at most two) leading reference
// frames whose order hint is not RESTRICTED_OH; an intra frame ignores it.
[[nodiscard]] int gdf_ref_dst_idx(bool frame_is_intra, std::span<int const> distances) NY_PRE(
    distances.size() <= 2
);

[[nodiscard]] constexpr bool gdf_access_args_valid(
    GdfFrameParams const& params,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) {
    return gdf_params_valid(params) && sb_size >= gdf_unit_width && first_sb_row >= 0
           && sb_row_count >= 0;
}

// The picture rows a call touches, as ranges [begin, end).
struct GdfRowRange {
    int begin = 0;
    int end = 0;

    [[nodiscard]] constexpr bool empty() const {
        return begin >= end;
    }
};

struct GdfRowAccess {
    // Rows of `luma` that are filtered, and read.
    GdfRowRange write;
    // Rows of `cdef_luma` that are read.
    GdfRowRange cdef_read;
    // Picture rows that the saved boundary rows stand for. The call reads only the two rows
    // beside each stripe it filters, not everything in between.
    GdfRowRange deblocked_read;
};

// Rows touched by a call for `sb_row_count` superblock rows from `first_sb_row`, where a
// superblock row is `sb_size` luma rows. The ranges are empty when the rows hold no stripe.
[[nodiscard]] GdfRowAccess gdf_row_access(
    GdfFrameParams const& params,
    GdfTileGrid const& tiles,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) NY_PRE(gdf_access_args_valid(params, sb_size, first_sb_row, sb_row_count));

// Filters the stripes that belong to superblock rows [first_sb_row, first_sb_row + count). The
// result does not depend on the order of calls or their ranges: calls on disjoint ranges that
// together cover the picture give the same picture as one call on all of it.
void gdf_filter_rows(
    GdfFrameParams const& params,
    GdfPicture const& picture,
    int sb_size,
    int first_sb_row,
    int sb_row_count
) NY_PRE(gdf_rows_args_valid(params, picture, sb_size, first_sb_row, sb_row_count));

// Classify a unit once, then visit the predicted residual of each requested network
// without writing the reconstructed plane. qp_idx is the index for pic_qc_idx 0.
struct GdfAnalysis {
    int first_qc = 0;
    int end_qc = 4;
    std::function_ref<void(int qc, int x, int y, ConstResidualView error) const> observe;
};

void gdf_analyze_row(GdfFrameParams const& params, GdfPicture const& picture, int sb_size,
                     int row, GdfAnalysis const& analysis)
    NY_PRE(!params.per_block && gdf_rows_args_valid(params,picture,sb_size,row,1))
    NY_PRE(analysis.first_qc >= 0 && analysis.first_qc < analysis.end_qc && analysis.end_qc <= 4)
    NY_PRE(params.qp_idx + analysis.end_qc <= gdf_qp_count);

// The whole picture.
void gdf_filter_frame(GdfFrameParams const& params, GdfPicture const& picture, int sb_size) NY_PRE(
    gdf_picture_valid(params, picture, sb_size)
);

} // namespace nyav2
