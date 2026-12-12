#pragma once

#include "Common/sample.hpp"
#include "Filter/cdef_block.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// AV2 spec 7.18 (CDEF process), 5.18.7.10 (CDEF params syntax) and 5.20.9.3
// (is_inside_filter_region).
//
// CDEF filters each 8x8 block of luma samples and the co-located chroma blocks. The parameters
// are chosen per 64x64 block of luma samples (a "unit") by `cdef_idx`. Every read comes from
// the frame before CDEF, every write goes to a second frame, so units never see each other's
// output and any range of unit rows can run in any order, or at the same time as another.
//
// Plane geometry. The CDEF frame is the area that mode info covers: `mi_cols * 4` by
// `mi_rows * 4` luma samples, and each chroma plane is that size shifted right by the
// subsampling. `mi_rows` and `mi_cols` are even (the spec derives them from the size rounded
// up to 8), so every 8x8 block lies inside the frame and a chroma block is 4 or 8 samples
// wide and high. Samples between the picture size and the mode info size are decoded samples
// like any other, and CDEF reads them.

// One unit is 16 by 16 mode info units (64 by 64 luma samples), whatever the superblock size.
inline constexpr int cdef_unit_mi = 16;
inline constexpr int cdef_unit_luma_size = 64;
inline constexpr int cdef_max_strengths = 8; // cdef_strengths_minus_1 has three bits

// The strengths of one cdef_idx, a luma and a chroma pair as the frame header codes them:
// primary 0 to 15, secondary 0, 1, 2 or 4 (the coded value 3 is already mapped to 4, as in the
// syntax). Primary strength 0 turns the primary taps off, and so does secondary strength 0 for
// the secondary taps.
struct CdefStrengths {
    int y_pri = 0;
    int y_sec = 0;
    int uv_pri = 0;
    int uv_sec = 0;
};

// What CDEF reads from mode info at one 4x4 luma position. The caller has already resolved
// the segment: `lossless_luma` is LosslessArray[SegmentIds[r][c]] and `lossless_chroma` is
// LosslessArray[ChromaSegmentIds[r][c]]. Filter cannot read Codec's mode info, so this is the
// whole interface to it.
struct CdefMiFacts {
    bool skip_txfm = false;
    bool lossless_luma = false;
    bool lossless_chroma = false;
};

// What the direction search of an 8x8 luma block (spec 7.18.2) gives the filter, in two bytes
// so that a picture's worth can be kept between a search and the filter.
struct CdefBlockAnalysis {
    uint8_t dir = 0; // yDir
    // 0 when var is 0, otherwise 4 + varStr, 4 to 16: the luma primary strength of spec 7.18.1
    // is ( priStr * var_strength + 8 ) >> 4.
    uint8_t var_strength = 0;

    friend constexpr bool operator==(CdefBlockAnalysis const&, CdefBlockAnalysis const&) = default;
};

inline constexpr int cdef_max_var_shift = 12;

[[nodiscard]] constexpr CdefBlockAnalysis cdef_block_analysis(CdefDirection const& direction) {
    if (direction.var == 0) {
        return {.dir = static_cast<uint8_t>(direction.dir), .var_strength = 0};
    }
    auto const shifted = static_cast<uint32_t>(direction.var) >> 6U;
    int const var_str =
        shifted != 0 ? std::min(std::bit_width(shifted) - 1, cdef_max_var_shift) : 0;
    return {
        .dir = static_cast<uint8_t>(direction.dir),
        .var_strength = static_cast<uint8_t>(4 + var_str),
    };
}

// The 8x8 luma blocks of a frame: (mi_rows / 2) rows of (mi_cols / 2).
[[nodiscard]] constexpr size_t cdef_block_count(int mi_rows, int mi_cols) {
    return static_cast<size_t>(mi_rows / 2) * static_cast<size_t>(mi_cols / 2);
}

struct CdefFrameParams {
    BitDepth depth = BitDepth::Ten;
    int num_planes = 3; // 1 for monochrome
    int sub_x = 1;
    int sub_y = 1;
    int mi_rows = 0;
    int mi_cols = 0;
    int damping = 3; // CdefDamping, 3 to 6
    // cdef_on_skip_txfm_frame_enable: filter 8x8 blocks that are skipped as well.
    bool on_skip_txfm = false;
    int strength_count = 0; // CdefStrengths, 1 to 8
    std::array<CdefStrengths, cdef_max_strengths> strengths{};
    // Set both when disable_loopfilters_across_tiles is 1: the first mode info row and column
    // of each tile, ascending, starting with 0. CDEF then reads nothing outside the tile of
    // the block it filters. Leave both empty to let it read across tiles.
    std::span<int const> tile_mi_row_starts;
    std::span<int const> tile_mi_col_starts;
};

// Everything CDEF needs besides the samples.
struct CdefFrameInput {
    CdefFrameParams params;
    // `mi_rows * mi_cols` entries, row major with a stride of `mi_cols`.
    std::span<CdefMiFacts const> mi;
    // cdef_idx of each unit: `cdef_unit_rows(mi_rows) * cdef_unit_cols(mi_cols)` entries, row
    // major. -1 means no filtering (the unit was all skip, so no index was coded), otherwise
    // an index into `params.strengths`.
    std::span<int8_t const> unit_idx;
    // The direction search of every 8x8 luma block, `cdef_block_count` entries in raster order,
    // when a search has run it (`cdef_search_unit`); empty to run it here.
    std::span<CdefBlockAnalysis const> analysis;
};

// Shifts of a non-negative value. The values here are sizes and positions, never negative.
[[nodiscard]] constexpr int cdef_shr(int value, int shift) {
    return static_cast<int>(static_cast<unsigned>(value) >> static_cast<unsigned>(shift));
}

[[nodiscard]] constexpr int cdef_shl(int value, int shift) {
    return static_cast<int>(static_cast<unsigned>(value) << static_cast<unsigned>(shift));
}

[[nodiscard]] constexpr int cdef_unit_rows(int mi_rows) {
    return (mi_rows + cdef_unit_mi - 1) / cdef_unit_mi;
}

[[nodiscard]] constexpr int cdef_unit_cols(int mi_cols) {
    return (mi_cols + cdef_unit_mi - 1) / cdef_unit_mi;
}

// A half open range of sample rows in one plane.
struct CdefRowRange {
    int begin = 0;
    int end = 0;

    friend constexpr bool operator==(CdefRowRange const&, CdefRowRange const&) = default;
};

[[nodiscard]] constexpr int cdef_plane_width(CdefFrameParams const& params, int plane) {
    return cdef_shr(params.mi_cols * 4, plane == 0 ? 0 : params.sub_x);
}

[[nodiscard]] constexpr int cdef_plane_height(CdefFrameParams const& params, int plane) {
    return cdef_shr(params.mi_rows * 4, plane == 0 ? 0 : params.sub_y);
}

// Rows of `plane` that `cdef_filter_unit_rows` writes for unit rows [first, first + count):
// the rows of those units and nothing else. Consecutive ranges of unit rows write disjoint
// rows.
[[nodiscard]] constexpr CdefRowRange cdef_written_rows(
    CdefFrameParams const& params,
    int plane,
    int first_unit_row,
    int unit_row_count
) {
    int const sub = plane == 0 ? 0 : params.sub_y;
    int const height = cdef_plane_height(params, plane);
    int const begin = cdef_shr(first_unit_row * cdef_unit_luma_size, sub);
    int const end = cdef_shr((first_unit_row + unit_row_count) * cdef_unit_luma_size, sub);
    return {.begin = begin, .end = end < height ? end : height};
}

// Rows of `plane` that `cdef_filter_unit_rows` may read: the written rows and two more above
// and below, clipped to the plane. Two is `cdef_vborder`, the reach of the filter taps, in
// samples of the plane whatever its subsampling. A tile boundary can only make the reach
// shorter. The direction search reads luma inside the written rows.
[[nodiscard]] constexpr CdefRowRange cdef_read_rows(
    CdefFrameParams const& params,
    int plane,
    int first_unit_row,
    int unit_row_count
) {
    CdefRowRange const written = cdef_written_rows(params, plane, first_unit_row, unit_row_count);
    int const height = cdef_plane_height(params, plane);
    int const begin = written.begin - cdef_vborder;
    int const end = written.end + cdef_vborder;
    return {.begin = begin > 0 ? begin : 0, .end = end < height ? end : height};
}

// The planes, indexed by plane. Entries from `num_planes` on are not used. Each view is the
// whole CDEF frame of its plane, `cdef_plane_width` by `cdef_plane_height`.
using CdefSource = std::array<ConstPlaneView, 3>;
using CdefDestination = std::array<PlaneView, 3>;

// Preconditions of `cdef_filter_unit_rows`, all O(1): sizes, ranges, and that the views have
// the plane sizes. A `unit_idx` entry past `strength_count` is a contract violation caught
// when the unit is filtered, not here.
[[nodiscard]] constexpr bool cdef_args_valid(
    CdefFrameInput const& input,
    CdefSource const& src,
    CdefDestination const& dst,
    int first_unit_row,
    int unit_row_count
) {
    CdefFrameParams const& p = input.params;
    if (p.mi_rows <= 0 || p.mi_cols <= 0 || p.mi_rows % 2 != 0 || p.mi_cols % 2 != 0) {
        return false;
    }
    if (p.num_planes != 1 && p.num_planes != 3) {
        return false;
    }
    if (p.sub_x < 0 || p.sub_x > 1 || p.sub_y < 0 || p.sub_y > 1) {
        return false;
    }
    if (p.damping < 3 || p.damping > 6) {
        return false;
    }
    if (p.strength_count < 1 || p.strength_count > cdef_max_strengths) {
        return false;
    }
    if (p.tile_mi_row_starts.empty() != p.tile_mi_col_starts.empty()) {
        return false;
    }
    if (!p.tile_mi_row_starts.empty()
        && (p.tile_mi_row_starts.front() != 0 || p.tile_mi_col_starts.front() != 0)) {
        return false;
    }
    if (first_unit_row < 0 || unit_row_count < 0
        || first_unit_row + unit_row_count > cdef_unit_rows(p.mi_rows)) {
        return false;
    }
    if (input.mi.size() != static_cast<size_t>(p.mi_rows) * static_cast<size_t>(p.mi_cols)) {
        return false;
    }
    if (input.unit_idx.size()
        != static_cast<size_t>(cdef_unit_rows(p.mi_rows))
               * static_cast<size_t>(cdef_unit_cols(p.mi_cols))) {
        return false;
    }
    if (!input.analysis.empty()
        && input.analysis.size() != cdef_block_count(p.mi_rows, p.mi_cols)) {
        return false;
    }
    for (int plane = 0; plane < p.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        int const width = cdef_plane_width(p, plane);
        int const height = cdef_plane_height(p, plane);
        if (src[i].width != width || src[i].height != height || dst[i].width != width
            || dst[i].height != height) {
            return false;
        }
        if (src[i].stride < width || dst[i].stride < width) {
            return false;
        }
        // The two frames must be different buffers: a unit reads rows its neighbours write.
        if (src[i].data == dst[i].data) {
            return false;
        }
    }
    return true;
}

// Runs CDEF on unit rows [first_unit_row, first_unit_row + unit_row_count) and writes every
// sample of those rows of `dst`: filtered where CDEF applies and copied from `src` elsewhere.
// A superblock row of size S covers S / 64 unit rows.
//
// It reads `src` rows `cdef_read_rows` and writes `dst` rows `cdef_written_rows`, in every
// plane, and touches nothing else. The function keeps no state, so calls on different row
// ranges may run at the same time. `src` and `dst` are different frames.
void cdef_filter_unit_rows(
    CdefFrameInput const& input,
    CdefSource const& src,
    CdefDestination const& dst,
    int first_unit_row,
    int unit_row_count,
    CdefKernels const& kernels = {}
) NY_PRE(cdef_args_valid(input, src, dst, first_unit_row, unit_row_count));

// --- Strength search statistics -----------------------------------------------------------------
//
// An encoder that searches the strengths needs, for each unit, the distortion each candidate
// strength would leave. `cdef_search_unit` measures it for one unit: the direction search and
// the padded window of each block are made once, and each candidate costs one kernel call and
// one sum of squared errors on the block. Luma and chroma are measured apart, since a cdef_idx
// names a luma and a chroma strength and any pair may be signalled.

// A primary and a secondary strength as the frame header codes them (the secondary 0, 1, 2
// or 4).
struct CdefStrengthPair {
    uint8_t primary = 0;
    uint8_t secondary = 0;

    friend constexpr bool operator==(CdefStrengthPair const&, CdefStrengthPair const&) = default;
};

// The 8x8 blocks of a unit in two classes: 0 for the blocks CDEF filters whatever
// cdef_on_skip_txfm_frame_enable is, 1 for the blocks whose four 4x4 units are all skipped,
// which it filters only when the flag is 1 (spec 7.18.1).
inline constexpr size_t cdef_block_classes = 2;

struct CdefSearchInput {
    // `strength_count`, `strengths` and `on_skip_txfm` are not read.
    CdefFrameParams params;
    // The frame before CDEF and the picture being coded, both the size of the CDEF frame.
    CdefSource deblocked{};
    CdefSource source{};
    std::span<CdefMiFacts const> mi;
    // The candidates of luma and of chroma. Entry 0 of each is {0, 0}, no filtering.
    std::span<CdefStrengthPair const> luma;
    std::span<CdefStrengthPair const> chroma;
    // 1 measures every 8x8 block, 2 the blocks of a checkerboard, for half the work.
    int block_step = 1;
};

// The size of a unit's statistics: for each class, one sum per luma candidate and then one per
// chroma candidate (both chroma planes together).
[[nodiscard]] constexpr size_t cdef_unit_stats_size(size_t luma_count, size_t chroma_count) {
    return cdef_block_classes * (luma_count + chroma_count);
}

[[nodiscard]] constexpr bool cdef_search_args_valid(
    CdefSearchInput const& input,
    int unit_row,
    int unit_col,
    std::span<CdefBlockAnalysis const> analysis,
    std::span<uint64_t const> sse
) {
    CdefFrameParams const& p = input.params;
    if (p.mi_rows <= 0 || p.mi_cols <= 0 || p.mi_rows % 2 != 0 || p.mi_cols % 2 != 0) {
        return false;
    }
    if ((p.num_planes != 1 && p.num_planes != 3) || p.damping < 3 || p.damping > 6) {
        return false;
    }
    if (unit_row < 0 || unit_row >= cdef_unit_rows(p.mi_rows) || unit_col < 0
        || unit_col >= cdef_unit_cols(p.mi_cols)) {
        return false;
    }
    if (input.luma.empty() || input.luma.front() != CdefStrengthPair{}
        || (p.num_planes > 1
            && (input.chroma.empty() || input.chroma.front() != CdefStrengthPair{}))) {
        return false;
    }
    if (input.block_step != 1 && input.block_step != 2) {
        return false;
    }
    if (input.mi.size() != static_cast<size_t>(p.mi_rows) * static_cast<size_t>(p.mi_cols)
        || analysis.size() != cdef_block_count(p.mi_rows, p.mi_cols)
        || sse.size() != cdef_unit_stats_size(input.luma.size(), input.chroma.size())) {
        return false;
    }
    for (int plane = 0; plane < p.num_planes; ++plane) {
        auto const i = static_cast<size_t>(plane);
        int const width = cdef_plane_width(p, plane);
        int const height = cdef_plane_height(p, plane);
        if (input.deblocked[i].width != width || input.deblocked[i].height != height
            || input.source[i].width != width || input.source[i].height != height) {
            return false;
        }
    }
    return true;
}

// Measures unit (unit_row, unit_col). Writes the direction search of every 8x8 block of the
// unit to `analysis` (the frame's array, `cdef_block_count` entries), and to `sse` the sum of
// squared errors against `input.source` that each candidate leaves on the measured blocks of
// each class, laid out as `cdef_unit_stats_size` says. Reads `input.deblocked` as
// `cdef_filter_unit_rows` does for the unit's rows, and writes nothing else, so units may be
// measured at the same time.
void cdef_search_unit(
    CdefSearchInput const& input,
    int unit_row,
    int unit_col,
    std::span<CdefBlockAnalysis> analysis,
    std::span<uint64_t> sse,
    CdefKernels const& kernels = {}
) NY_PRE(cdef_search_args_valid(input, unit_row, unit_col, analysis, sse));

} // namespace nyav2
