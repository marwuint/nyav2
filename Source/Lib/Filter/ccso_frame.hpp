#pragma once

#include "Common/sample.hpp"
#include "Filter/ccso_block.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace nyav2 {

// AV2 spec 5.18.7.12 (CCSO params syntax), 5.20.10.2 (read CCSO syntax) and 7.19 (CCSO process).
//
// CCSO runs after CDEF. It adds an offset to every sample of a plane of `CdefFrame`. The offset
// comes from the luma of `CurrFrame`, the reconstruction after deblocking and before CDEF
// (`ccso_block.hpp` has the per sample rule). This file builds what that rule needs from the
// frame header, decides which samples of a picture it visits, and handles the picture and tile
// edges.
//
// Rows. Superblock row `r` covers the luma rows `[lo, hi)` with `lo = r << sb_log2` and `hi`
// the smaller of `lo + (1 << sb_log2)` and `MiRows * 4`, and in a plane the rows
// `[lo >> sub_y, hi >> sub_y)`. Filtering that row
//   - writes exactly those rows of each filtered plane of `CdefFrame`,
//   - reads exactly those rows of `CdefFrame` (it adds to what is there), and
//   - reads the luma of `CurrFrame` on the rows `[lo - 1, hi + 1)` and the columns
//     `[x0 - 2, x1 + 2)` of its superblocks, where a row or column beyond the picture, or
//     beyond the tile when loop filters do not cross tiles, is the nearest one inside.
// `CurrFrame` is a plane of its own that nothing writes during this process, so superblock
// rows have no order: any row can run before, after or beside any other. They need only that
// deblocking has finished the whole picture, which makes `CurrFrame` complete.

// The most luma columns and rows a classification reaches beyond the sample it classifies:
// `ccso_pos` has |dx| <= 2 and |dy| <= 1.
inline constexpr int ccso_reach_x = 2;
inline constexpr int ccso_reach_y = 1;
// CcsoLumaSizeLog2 is 6, 7 or 8 (5.18.7.12); a superblock is 64, 128 or 256 samples wide.
inline constexpr int ccso_min_unit_log2 = 6;
inline constexpr int ccso_max_unit_log2 = 8;
inline constexpr int ccso_offset_idx_count = 8; // ccso_offset_idx is tu(7)

// Ccso_Offset[ccso_offset_idx] (5.18.7.12); the plane scales it by `ccso_scale_idx + 1`.
inline constexpr auto ccso_offset_table = std::to_array<int8_t>({0, 1, -1, 3, -3, 7, -7, -10});

// The CCSO syntax of one plane with `ccso_planes[plane]` set and `reuse_ccso` clear, in the
// names and order of `CcsoPlaneParams` (`Bitstream/frame_header.hpp`), which `Filter` cannot
// include. `offset_idx` holds `ccso_offset_idx` in syntax order: `d0`, then `d1`, then band.
struct CcsoPlaneSyntax {
    bool bo_only = false; // ccso_bo_only
    uint8_t scale_idx = 0; // ccso_scale_idx, 0..3
    uint8_t quant_idx = 0; // ccso_quant_idx, 0..3; 0 with bo_only
    uint8_t ext_filter = 0; // ccso_ext_filter, 0..6; 0 with bo_only
    bool edge_clf = false; // ccso_edge_clf; 0 with bo_only or a zero CCSO_Quant_Sz
    uint8_t max_band_log2 = 0; // ccso_max_band_log2
    std::span<uint8_t const> offset_idx;
};

// maxEdgeInterval of 5.18.7.12: the number of classes of each neighbour.
[[nodiscard]] constexpr int ccso_edge_intervals(CcsoPlaneSyntax const& syntax) {
    return syntax.bo_only ? 1 : ccso_input_interval - (syntax.edge_clf ? 1 : 0);
}

// The number of `ccso_offset_idx` the plane codes.
[[nodiscard]] constexpr size_t ccso_coded_offset_count(CcsoPlaneSyntax const& syntax) {
    auto const intervals = static_cast<size_t>(ccso_edge_intervals(syntax));
    return intervals * intervals * (size_t{1} << syntax.max_band_log2);
}

// The syntax rules of 5.18.7.12 and 6.17.7.8 for one plane: the inferred values with band
// offset only, `ccso_ext_filter` below 7, `ccso_edge_clf` only where it is coded, 1 <<
// `ccso_max_band_log2` at most CCSO_BAND_NUM, and every coded offset index in its range.
[[nodiscard]] constexpr bool ccso_plane_syntax_valid(CcsoPlaneSyntax const& syntax) {
    if (syntax.scale_idx > 3 || syntax.quant_idx > 3
        || syntax.ext_filter >= ccso_filter_support_count) {
        return false;
    }
    // Band offset only infers the filter and codes `ccso_max_band_log2` in 3 bits; otherwise it
    // is f(2), and `ccso_edge_clf` is coded only for a quantizer step that is not 0.
    bool const inferred_ok = syntax.quant_idx == 0 && syntax.ext_filter == 0 && !syntax.edge_clf;
    bool const band_ok = syntax.max_band_log2 <= (syntax.bo_only ? 6 : 3);
    bool const edge_ok = !syntax.edge_clf || ccso_quant_sz[syntax.scale_idx][syntax.quant_idx] != 0;
    if ((syntax.bo_only && !inferred_ok) || !band_ok || !edge_ok) {
        return false;
    }
    if (syntax.offset_idx.size() < ccso_coded_offset_count(syntax)) {
        return false;
    }
    for (size_t i = 0; i < ccso_coded_offset_count(syntax); ++i) {
        if (syntax.offset_idx[i] >= ccso_offset_idx_count) {
            return false;
        }
    }
    return true;
}

// `CcsoFilterOffset[plane][band][d0][d1]` of a plane, stored at `ccso_block.hpp`'s index
// `(band << 4) + (d0 << 2) + d1`: `Ccso_Offset[ccso_offset_idx] * (ccso_scale_idx + 1)`. Entries
// the syntax does not code are 0.
[[nodiscard]] CcsoOffsets ccso_offsets(CcsoPlaneSyntax const& syntax) NY_PRE(
    ccso_plane_syntax_valid(syntax)
);

// What the block kernels need to filter one plane.
struct CcsoPlaneFilter {
    CcsoBlockParams params;
    CcsoOffsets offsets{};
};

// The plane's offsets and kernel parameters. `sub_x` and `sub_y` are the plane's subsampling
// shifts, 0 for luma.
[[nodiscard]] CcsoPlaneFilter
ccso_plane_filter(CcsoPlaneSyntax const& syntax, BitDepth depth, int sub_x, int sub_y) NY_PRE(
    ccso_plane_syntax_valid(syntax)
) NY_PRE(sub_x == 0 || sub_x == 1) NY_PRE(sub_y == 0 || sub_y == 1);

// CcsoLumaSizeLog2 (5.18.7.12): the superblock size with `ccso_unit_matches_sb_size`, else the
// largest of 8, 7 and 6 that every tile start is a multiple of. `tile_col_starts` and
// `tile_row_starts` are MiColStarts and MiRowStarts in units of 4 samples, followed by MiCols
// and MiRows; each holds at least the start 0 and its end. `sb_log2` is the log2 of SbSize in
// luma samples.
[[nodiscard]] int
ccso_luma_size_log2(int sb_log2, bool unit_matches_sb_size, std::span<int const> tile_col_starts, std::span<int const> tile_row_starts) NY_PRE(
    sb_log2 >= ccso_min_unit_log2 && sb_log2 <= ccso_max_unit_log2
) NY_PRE(tile_col_starts.size() >= 2 && tile_row_starts.size() >= 2);

// The picture and its tools. `mi_cols` and `mi_rows` are MiCols and MiRows, always even, so a
// plane is `mi_cols * 4 >> sub_x` by `mi_rows * 4 >> sub_y` samples: the picture rounded up
// to 8 luma samples, not the cropped size.
struct CcsoGeometry {
    int mi_cols = 0;
    int mi_rows = 0;
    int sb_log2 = 0; // log2 of SbSize in luma samples, 6 to 8
    int unit_log2 = 0; // CcsoLumaSizeLog2; at least `sb_log2`, so a superblock is in one unit
    int sub_x = 0; // SubsamplingX, SubsamplingY
    int sub_y = 0;
    BitDepth depth = BitDepth::Ten;
    // Tile edges in units of 4 samples when `disable_loopfilters_across_tiles` is set: the
    // first entry is 0, the last MiCols or MiRows, and every other one a multiple of the
    // superblock size. Both are empty when loop filters run across tiles.
    std::span<int const> tile_col_starts;
    std::span<int const> tile_row_starts;
};

[[nodiscard]] constexpr bool ccso_geometry_valid(CcsoGeometry const& g) {
    bool const tiles_off = g.tile_col_starts.empty() && g.tile_row_starts.empty();
    bool const tiles_ok = g.tile_col_starts.size() >= 2 && g.tile_row_starts.size() >= 2
                          && g.tile_col_starts.front() == 0 && g.tile_col_starts.back() == g.mi_cols
                          && g.tile_row_starts.front() == 0
                          && g.tile_row_starts.back() == g.mi_rows;
    return g.mi_cols > 0 && g.mi_rows > 0 && g.mi_cols % 2 == 0 && g.mi_rows % 2 == 0
           && g.sb_log2 >= ccso_min_unit_log2 && g.sb_log2 <= ccso_max_unit_log2
           && g.unit_log2 >= g.sb_log2 && g.unit_log2 <= ccso_max_unit_log2
           && (g.sub_x == 0 || g.sub_x == 1) && (g.sub_y == 0 || g.sub_y == 1)
           && (tiles_off || tiles_ok);
}

// 1 << `log2`, for a non-negative `log2` below 31.
[[nodiscard]] constexpr int ccso_pow2(int log2) {
    return static_cast<int>(1U << static_cast<unsigned>(log2));
}

// Superblocks across and down, and CCSO units across and down, of a picture.
[[nodiscard]] constexpr int ccso_sb_cols(CcsoGeometry const& g) NY_PRE(ccso_geometry_valid(g)) {
    return ((g.mi_cols * 4) + ccso_pow2(g.sb_log2) - 1) / ccso_pow2(g.sb_log2);
}

[[nodiscard]] constexpr int ccso_sb_rows(CcsoGeometry const& g) NY_PRE(ccso_geometry_valid(g)) {
    return ((g.mi_rows * 4) + ccso_pow2(g.sb_log2) - 1) / ccso_pow2(g.sb_log2);
}

[[nodiscard]] constexpr int ccso_unit_cols(CcsoGeometry const& g) NY_PRE(ccso_geometry_valid(g)) {
    return ((g.mi_cols * 4) + ccso_pow2(g.unit_log2) - 1) / ccso_pow2(g.unit_log2);
}

[[nodiscard]] constexpr int ccso_unit_rows(CcsoGeometry const& g) NY_PRE(ccso_geometry_valid(g)) {
    return ((g.mi_rows * 4) + ccso_pow2(g.unit_log2) - 1) / ccso_pow2(g.unit_log2);
}

// A plane that CCSO filters (`ccso_planes[plane]` is 1).
struct CcsoPlane {
    CcsoPlaneFilter filter;
    // CcsoBlks[plane][unitRow][unitCol] (`ccso_blk`, or the reused flags): one entry per CCSO
    // unit, `ccso_unit_cols` by `ccso_unit_rows`. Not zero means the unit is filtered.
    BasicPlaneView<uint8_t const> unit_flags;
    // One entry per 4x4 luma unit, `mi_cols` by `mi_rows`: not zero where the segment of that
    // unit is lossless and CCSO leaves it alone (`LosslessArray[SegmentIds[row][col]]`, and
    // `ChromaSegmentIds` for a chroma plane; the caller resolves the segment). Absent when no
    // segment of the frame is lossless.
    std::optional<BasicPlaneView<uint8_t const>> lossless;
};

// Everything CCSO reads except the samples it modifies. Read-only.
struct CcsoFrame {
    CcsoGeometry geometry;
    // CurrFrame[0], the luma after deblocking and before CDEF, `mi_cols * 4` by `mi_rows * 4`.
    ConstPlaneView luma;
    // `BruModes[row][col] == BRU_ACTIVE` per superblock, `ccso_sb_cols` by `ccso_sb_rows`;
    // other superblocks are left alone. Absent when the frame does not use BRU.
    std::optional<BasicPlaneView<uint8_t const>> sb_active;
    // The planes with CCSO on; absent entries are left alone.
    std::array<std::optional<CcsoPlane>, 3> planes;
    CcsoKernels kernels = {}; // the block kernel, the scalar one by default
};

// The luma samples of `CurrFrame` that one superblock needs, with the edges applied: the
// superblock plus `ccso_reach_x` columns on each side and `ccso_reach_y` rows above and below.
[[nodiscard]] constexpr size_t ccso_scratch_size(int sb_log2) NY_PRE(
    sb_log2 >= ccso_min_unit_log2 && sb_log2 <= ccso_max_unit_log2
) {
    auto const side = static_cast<size_t>(ccso_pow2(sb_log2));
    size_t const width = side + (2 * static_cast<size_t>(ccso_reach_x));
    size_t const height = side + (2 * static_cast<size_t>(ccso_reach_y));
    return width * height;
}

// `ccso_filter_rows` arguments: the frame is consistent, `cdef_frame` has the planes' sizes,
// the rows are inside the picture and `scratch` is large enough. O(1) in the picture.
[[nodiscard]] bool ccso_rows_args_valid(
    CcsoFrame const& frame,
    std::array<PlaneView, 3> const& cdef_frame,
    int sb_row_begin,
    int sb_row_end,
    size_t scratch_size
);

// Filters the superblock rows `[sb_row_begin, sb_row_end)` of the planes of `cdef_frame` in
// place (7.19.1; `ccso_filter_block` and `ccso_filter_block_4x4` do the samples). `cdef_frame`
// holds the three planes, whole, `mi_cols * 4 >> sub_x` by `mi_rows * 4 >> sub_y` samples (a
// plane that CCSO does not filter is not touched, so a monochrome picture passes any view).
// `scratch` is workspace of at least `ccso_scratch_size(sb_log2)` samples. See the top of the
// file for the rows read and written. Calls on disjoint row ranges may run at the same time
// given separate scratch.
void ccso_filter_rows(
    CcsoFrame const& frame,
    std::array<PlaneView, 3> const& cdef_frame,
    int sb_row_begin,
    int sb_row_end,
    std::span<Sample> scratch
) NY_PRE(ccso_rows_args_valid(frame, cdef_frame, sb_row_begin, sb_row_end, scratch.size()));

} // namespace nyav2
