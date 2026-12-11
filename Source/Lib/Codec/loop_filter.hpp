#pragma once

#include "Bitstream/frame_header.hpp"
#include "Codec/block_geometry.hpp"
#include "Codec/block_walk.hpp"
#include "Codec/ccso_search.hpp"
#include "Codec/gdf_search.hpp"
#include "Codec/restoration_search.hpp"
#include "Codec/sequence_control.hpp"
#include "Common/block_size.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Filter/cdef_frame.hpp"
#include "Filter/deblock_frame.hpp"
#include "Filter/restoration_frame.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

// The in-loop filters of a picture (AV2 spec 7.17 to 7.20) as the pipeline runs them: what each
// filter reads about the blocks, the parameters of the picture, the buffers the filters need
// besides the reconstruction, and one function per filter stage that filters one superblock
// row. The filters themselves are in `Filter`; this file feeds them from `Codec`'s state.
//
// Buffers. The reconstruction (`PictureControl::reconstruction`) is the spec's CurrFrame. The
// stages use it and one more picture, `LoopFilterState::cdef_frame`:
//
//   Deblock          reconstruction, in place
//   Cdef             reconstruction -> cdef_frame (CdefFrame); saves the deblocked rows that
//                    loop restoration and GDF read around each stripe
//   Ccso             cdef_frame, in place, reading the deblocked luma of the reconstruction
//   LoopRestoration  cdef_frame -> reconstruction (LrFrame)
//   Gdf              reconstruction, in place, reading the luma of cdef_frame
//
// so the reconstruction holds the final picture when Gdf is done. A filter that is off copies
// where the chain needs a copy: Cdef copies the reconstruction when CDEF is off, and
// LoopRestoration copies cdef_frame back when restoration is off.

namespace nyav2 {

struct CodingState;
struct PictureControl;

// The tile edges in the forms the filters take them. Fixed for the sequence.
struct LoopFilterTiles {
    explicit LoopFilterTiles(SequenceControl const& sequence);

    // MiRowStarts and MiColStarts, and the same with MiRows and MiCols appended.
    std::vector<int> mi_row_starts;
    std::vector<int> mi_col_starts;
    std::vector<int> mi_row_edges;
    std::vector<int> mi_col_edges;
    std::vector<uint16_t> mi_row_starts16;
    std::vector<uint16_t> mi_col_starts16;
    // The edges in luma samples (GDF).
    std::vector<int> luma_row_edges;
    std::vector<int> luma_col_edges;
};

// What the filters read about each 4x4 unit of the picture, stored as the spec's decoding
// process stores it (decode_block of 5.20.4.1 and store_tx_info of 5.20.7). Mode decision
// writes it block by block; every unit of the picture is written once per picture.
struct LoopFilterFacts {
    explicit LoopFilterFacts(SequenceControl const& sequence);

    void reset();

    // MiRows x MiCols, row-major.
    std::vector<DeblockUnit> deblock_units;
    std::vector<CdefMiFacts> cdef_units;
    std::vector<uint8_t> tx_skip; // LrTxSkip
    // (MiRows >> subY) x (MiCols >> subX) per plane.
    std::array<std::vector<DeblockTx>, 3> deblock_tx;
};

// The filter parameters of one picture: the frame header syntax and what the blocks signal per
// unit. `choose_loop_filters` sets them before mode decision.
struct LoopFilterParams {
    void reset();

    DeblockingParams deblocking;
    std::optional<GdfParams> gdf;
    std::optional<CdefParams> cdef;
    RestorationParams restoration;
    std::optional<CcsoParams> ccso;
    // cdef_idx of each 64x64 unit, `cdef_unit_cols` per row; -1 where no index is coded.
    std::vector<int8_t> cdef_idx;
    // CcsoLumaSizeLog2 and CcsoBlks of each plane, one entry per CCSO unit.
    int ccso_unit_log2 = 0;
    std::array<std::vector<uint8_t>, 3> ccso_blk;
    // GdfBlkSize and GdfBlks, one entry per GDF block.
    int gdf_block_size = 0;
    std::vector<uint8_t> gdf_blocks;
    // Loop restoration with the choice of every unit (LrType and LrWienerNs).
    LrFrameParams restoration_units;
};

// Everything a picture's filters need besides the reconstruction. Part of the coding state.
struct LoopFilterState {
    LoopFilterState(SequenceControl const& sequence, Picture cdef_frame_in);

    void recycle();

    LoopFilterTiles tiles;
    LoopFilterFacts facts;
    LoopFilterParams params;
    GdfSearch gdf_search;
    LoopRestorationSearch restoration_search;
    CcsoSearch ccso_search;
    // CdefFrame, a picture of the sequence's size.
    Picture cdef_frame;
    // The deblocked rows beside each stripe, for loop restoration and for GDF (luma only, two
    // rows above and two below each GDF stripe, see `GdfPicture`).
    LrStripeBoundaries lr_boundaries;
    std::vector<Sample> gdf_above;
    std::vector<Sample> gdf_below;
    int gdf_stripes = 0;
};

// df_par_bits of the sequence header: the fewest bits, 2 to 5, that hold every DfDeltaQ of
// `config`.
[[nodiscard]] int deblocking_par_bits(LoopFilterConfig const& config);

// Sets `picture.coding->filters.params` from the sequence's `LoopFilterConfig` and
// `picture.qindex`. Searches replace the fixed choices before the respective filter runs.
void choose_loop_filters(SequenceControl const& sequence, PictureControl& picture);

// Mode decision's record of a coded block of the shared tree, which carries its own chroma
// (ChromaMiRow, ChromaMiCol and ChromaMiSize are the block's), at quantizer index `qindex`,
// with its skip_flag (0 for an intra block). The block is predicted in one piece.
void record_filter_block(
    SequenceControl const& sequence,
    LoopFilterFacts& facts,
    BlockRect const& rect,
    int qindex,
    bool skip
) NY_PRE(is_valid(rect.size));

// Mode decision's record of a transform block with `eob` coded coefficients.
void record_filter_tx(
    SequenceControl const& sequence,
    LoopFilterFacts& facts,
    TxBlockPlace const& place,
    int eob
);

// One superblock row of each filter stage. See the top of the file for the buffers, and the
// definitions for what a row reads and so what it waits for.
void deblock_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    EdgeDirection edges,
    int sb_row
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows);
void cdef_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows);
void ccso_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows);
void restore_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows);
void gdf_superblock_row(
    SequenceControl const& sequence,
    PictureControl& picture,
    int sb_row
) NY_PRE(sb_row >= 0 && sb_row < sequence.sb_rows);

} // namespace nyav2
