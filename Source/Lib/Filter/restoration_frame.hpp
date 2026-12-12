#pragma once

#include "Common/picture.hpp"
#include "Common/restoration_type.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Filter/restoration_kernels.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace nyav2 {

// Loop restoration over a picture (AV2 spec 7.20 without the guided detail filter, which
// Filter/gdf_frame runs): restoration units, stripes, the samples fetched around a stripe, the
// unit's filter, the classifier and cross-component luma for chroma, and tile boundaries. The
// block kernels are in Filter/restoration_kernels.
//
// Stripes. A stripe is 64 luma rows high and starts 8 luma rows above a multiple of 64, counted
// from the top of its tile; the first stripe of a tile is 56 rows high. Inside its stripe a
// sample reads the CDEF output (spec CdefFrame, after CCSO). Above and below it reads at most two
// rows of the deblocked picture before CDEF (spec CurrFrame), which `LrStripeBoundaries` keeps,
// and the third and fourth rows repeat the second. Tile rows start at multiples of 64 luma rows,
// so every stripe boundary inside the picture is a row 64 * k - 8.
//
// Units. A unit covers `unit_size` samples of its plane each way, shifted up by the stripe offset
// (8 luma rows), and the last unit of a tile in each direction takes the remainder, up to 1.5
// units. Units never cross a tile (spec check_ru_size) and their rows start at stripe
// boundaries, so each stripe of a tile splits into whole units across.

inline constexpr int lr_stripe_height = 64; // luma rows; RESTORATION_PROC_UNIT_SIZE in AVM
inline constexpr int lr_stripe_offset = 8; // luma rows; RESTORATION_UNIT_OFFSET in AVM
inline constexpr int wienerns_classes = 16; // WIENER_NS_CLASSES

// Units of `unit_size` samples along `size` samples of a tile (spec count_units_in_frame): the
// last unit takes a remainder of at most half a unit.
[[nodiscard]] constexpr int lr_count_units(int unit_size, int size) NY_PRE(unit_size > 0) {
    return std::max((size + (unit_size / 2)) / unit_size, 1);
}

// The coefficients of one non-separable Wiener filter, as the stream carries them (spec
// LrWienerNs[plane][unitRow][unitCol] and FrameLrWienerNs[plane][c]): 16 for luma, the rest 0;
// for chroma 6 on chroma and then 12 on luma (index i + 6 for luma tap i).
using WienerNsFilter = std::array<int16_t, wienerns_coeffs_chroma>;

// The choice of one restoration unit (spec LrType and LrWienerNs). `type` is never Switchable,
// and `filter` is read only for WienerNonsep without frame filters.
struct LrUnit {
    RestorationType type = RestorationType::None;
    WienerNsFilter filter{};

    friend bool operator==(LrUnit const&, LrUnit const&) = default;
};

// Loop restoration of one plane as the frame header and the units signal it.
struct LrPlaneParams {
    RestorationType frame_type = RestorationType::None; // FrameRestorationType[plane]
    int unit_size = restoration_tilesize_max; // LoopRestorationSize[plane], in plane samples
    bool frame_filters_on = false; // frame_filters_on[plane]
    // FrameLrWienerNs[plane]: luma uses entry `c` for subclass c (num_filter_classes of
    // them), chroma uses entry 0.
    std::array<WienerNsFilter, wienerns_classes> frame_filters{};
    // The units of the picture, row-major. Units of tile row r and column c start at row
    // (MiRowStarts[r] * 4 >> subY) / unit_size and column (MiColStarts[c] * 4 >> subX) /
    // unit_size (spec lrRowOffset, lrColOffset). `init_lr_units` sizes them.
    int unit_rows = 0;
    int unit_cols = 0;
    std::vector<LrUnit> units;

    [[nodiscard]] LrUnit const& unit(int row, int col) const NY_PRE(
        row >= 0 && row < unit_rows && col >= 0 && col < unit_cols
    ) {
        return units
            [(static_cast<size_t>(row) * static_cast<size_t>(unit_cols))
             + static_cast<size_t>(col)];
    }

    [[nodiscard]] LrUnit& unit(int row, int col) NY_PRE(
        row >= 0 && row < unit_rows && col >= 0 && col < unit_cols
    ) {
        return units
            [(static_cast<size_t>(row) * static_cast<size_t>(unit_cols))
             + static_cast<size_t>(col)];
    }
};

// Loop restoration of a picture.
struct LrFrameParams {
    std::array<LrPlaneParams, 3> planes{}; // planes beyond NumPlanes stay None
    int num_filter_classes = 1; // NumFilterClasses: 1, 2, 3, 4, 6, 8, 12 or 16
    int base_q_idx = 0; // selects the pixel classified filter set
    // get_q(base_q_idx, 0): the AC quantizer step of base_q_idx at `depth`
    // (Quant/quantizer.hpp ac_quant(base_q_idx, 0, 0, depth)). Read by the classifier.
    int32_t ac_qstep = 1;
    BitDepth depth = BitDepth::Eight;
    uint8_t cfl_ds_filter_index = 0; // 0..3, from the sequence header
    bool disable_loopfilters_across_tiles = false; // from the sequence header
    // MiRowStarts and MiColStarts with MiRows and MiCols appended: TileRows + 1 and TileCols +
    // 1 entries.
    std::vector<int> tile_mi_row_starts;
    std::vector<int> tile_mi_col_starts;
};

// Sizes `units` of every plane that uses restoration for the tiles and unit sizes of `params`,
// and clears the units of the others. Units read as None until written.
void init_lr_units(LrFrameParams& params, ChromaFormat format) NY_PRE(
    params.tile_mi_row_starts.size() >= 2 && params.tile_mi_col_starts.size() >= 2
);

// What a picture of `format` with `mi_rows` x `mi_cols` 4x4 luma blocks needs from `params`:
// tiles that start at 0, end at the picture and are whole superblocks of 64 rows or more; unit
// sizes the syntax can signal (powers of two, luma 64..512 and chroma 32..256 but at least a
// stripe high), units that do not cross a tile (spec check_ru_size), units sized by
// `init_lr_units`, no pixel classified filter for chroma and a legal class count. Bounded by the
// tile count, at most 64 by 64.
[[nodiscard]] bool lr_frame_params_valid(
    LrFrameParams const& params,
    ChromaFormat format,
    int mi_rows,
    int mi_cols
);

// Facts per 4x4 luma block (MiRows x MiCols) that loop restoration reads.
struct LrBlockInfo {
    // LrTxSkip: 1 where the block's transform was skipped or coded no coefficient (spec
    // store_tx_info). Read by the classifier, so only when a luma unit uses the pixel classified
    // filter or frame filters with more than one class.
    ConstByteView tx_skip;
    // LosslessArray[SegmentIds] and LosslessArray[ChromaSegmentIds]: 1 where the block is
    // lossless, which loop restoration leaves as it is. Empty views when no segment is lossless.
    ConstByteView luma_lossless;
    ConstByteView chroma_lossless;
};

// The deblocked rows around every stripe boundary (spec CurrFrame as 7.20.2 reads it): for the
// boundary at luma row 64 * k - 8, the two plane rows above it and the two from it down, the
// full coded width. Save them after deblocking and before CDEF writes over them.
class LrStripeBoundaries {
  public:
    LrStripeBoundaries() = default;
    LrStripeBoundaries(ChromaFormat format, int coded_width, int coded_height) NY_PRE(
        coded_width > 0 && coded_height > 0 && coded_width % 8 == 0 && coded_height % 8 == 0
    );

    // Copies the saved rows that lie in luma rows [luma_row_begin, luma_row_end) (chroma rows
    // shifted by the subsampling) from `deblocked`, which has the geometry given at
    // construction.
    void save(Picture const& deblocked, int luma_row_begin, int luma_row_end) NY_PRE(
        luma_row_begin >= 0 && luma_row_begin <= luma_row_end
    ) NY_PRE(luma_row_begin % 8 == 0);

    // Saved row `y` of `plane`, which lies within two rows of a stripe boundary.
    [[nodiscard]] std::span<Sample const> row(int plane, int y) const NY_PRE(
        plane >= 0 && plane < 3
    );

  private:
    struct Plane {
        std::vector<Sample> samples;
        int width = 0;
        int height = 0;
        int sub_y = 0;
        int boundaries = 0;
    };

    std::array<Plane, 3> planes_{};
    int planes_used_ = 0;
};

// A range of superblock rows: [begin, end) in superblocks of `sb_size` luma samples.
// `kernels` are the block kernels that filter them, the scalar ones by default.
struct LrSbRows {
    int sb_size = 64;
    int begin = 0;
    int end = 0;
    RestorationKernels kernels = {};
};

struct RestorationScratch {
    std::vector<Sample> source;
    std::vector<Sample> luma;
    std::vector<uint8_t> classes;
};

// The same padded inputs and pixel classification the filter will use. A visit covers
// one stripe of a restoration unit, and the views live only for that call.
struct LrRegion {
    int plane = 0;
    size_t unit = 0;
    int x = 0;
    int y = 0;
    ConstPlaneView source;
    ConstPlaneView luma;
    ConstByteView classes;
};

struct LrAnalysis {
    Picture const& cdef;
    LrStripeBoundaries const& boundaries;
    LrFrameParams const& params;
    LrBlockInfo blocks;
    RestorationKernels kernels;
};

// Assign complete unit rows to workers, so even the last unit absorbing a partial
// superblock row has a single writer.
void visit_lr_regions(
    LrAnalysis const& input,
    RestorationScratch& scratch,
    int worker,
    int workers,
    std::function_ref<void(LrRegion const&) const> visit
) NY_PRE(worker >= 0 && worker < workers);

// Loop restoration of the stripes that end in the superblock rows `rows`:
// writes `lr` (spec LrFrame) from `cdef` (spec CdefFrame) for luma rows [Y0 - 8, Y1 - 8) of
// every plane, where Y0 = rows.begin * rows.sb_size and Y1 = rows.end * rows.sb_size; the first
// superblock row starts the range at row 0, and a range that reaches the bottom of the picture
// ends it there. Chroma rows are those luma rows shifted by the subsampling. A plane without
// restoration, a unit of type None and a lossless block are copied.
//
// Reads: `cdef` rows of the same range only, since that range is whole stripes and a stripe
// reads no CDEF output outside itself; from `boundaries` the two rows above the range and the
// two below it (luma rows Y0 - 10 to Y0 - 9 and Y1 - 8 to Y1 - 7, chroma shifted), where those
// are stripe boundaries inside the picture; `blocks` of luma rows [Y0 - 8, Y1 - 8). Columns are
// the full width. So superblock rows can be restored once CDEF has finished them and deblocking
// has finished two rows past Y1 - 8. `lr` and `cdef` are distinct pictures with the coded size
// of `blocks`.
void loop_restore_sb_rows(Picture& lr, Picture const& cdef, LrStripeBoundaries const& boundaries, LrFrameParams const& params, LrBlockInfo const& blocks, LrSbRows rows) NY_PRE(
    rows.sb_size == 64 || rows.sb_size == 128 || rows.sb_size == 256
) NY_PRE(rows.begin >= 0 && rows.begin <= rows.end) NY_PRE(lr.format() == cdef.format() && lr.width() == cdef.width() && lr.height() == cdef.height());

} // namespace nyav2
