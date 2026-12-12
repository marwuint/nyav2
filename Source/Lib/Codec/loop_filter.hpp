#pragma once

#include "Bitstream/frame_header.hpp"
#include "Codec/block_geometry.hpp"
#include "Codec/block_walk.hpp"
#include "Codec/ccso_search.hpp"
#include "Codec/filter_search.hpp"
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
#include <variant>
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
//
// Searches. A filter whose parameters are searched has a statistics pass in front of it
// (`FilterSearchPass`): units measure in parallel what candidates would do to the picture as
// the chain has it at that point, reading the reconstruction and the source and writing only
// statistics in `LoopFilterState`, and one decision sets the frame's parameters before the
// filter's first row starts. The passes keep no copy of the picture: the deblocking trials
// filter strips of a few superblock rows in a worker's scratch, and CDEF's are measured block
// by block.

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

// What the searches of a picture keep between their units and their decision. The vectors grow
// to what the sequence's pictures need and stay.
struct FilterSearchState {
    void reset();

    DeblockSearchPlan deblock_plan;
    // DfDeltaQ the search starts from, which the picture has without one.
    std::array<int8_t, 4> deblock_start{};
    DeblockCandidates deblock_candidates;
    // The thresholds of each edge kind (luma vertical, luma horizontal, U, V) at each tried
    // step from its start: entry kind * deblock_search_steps + step + deblock_search_radius.
    std::vector<DeblockLevelThresholds> deblock_tables;
    // `deblock_stats_size` sums for each superblock row.
    std::vector<int64_t> deblock_stats;

    CdefSearchPlan cdef_plan;
    int cdef_damping = 3;
    // `cdef_unit_stats_size` sums for each unit, and the direction search of each 8x8 block,
    // which the filter reuses.
    std::vector<uint64_t> cdef_stats;
    std::vector<CdefBlockAnalysis> cdef_analysis;
    std::vector<uint32_t> cdef_anchor;
    std::vector<uint8_t> cdef_coded;
    CdefDecisionScratch cdef_scratch;
};

// The most steps a deblocking search takes each way, and the offsets that makes per edge kind.
inline constexpr int deblock_search_radius = 2;
inline constexpr size_t deblock_search_steps = (2 * size_t{deblock_search_radius}) + 1;

// What one worker needs to measure a unit of a search. It grows to the sequence's sizes at its
// first use.
struct FilterSearchScratch {
    // Two strips of a plane at full width, a superblock row and the rows above it that its
    // edges read.
    std::vector<Sample> vertical;
    std::vector<Sample> trial;
    std::vector<DeblockEdgeRecord> vertical_edges;
    std::vector<DeblockEdgeRecord> horizontal_edges;
};

// Everything a picture's filters need besides the reconstruction. Part of the coding state.
struct LoopFilterState {
    LoopFilterState(SequenceControl const& sequence, Picture cdef_frame_in);

    void recycle();

    bool intra_sdp = false;
    LoopFilterTiles tiles;
    LoopFilterFacts facts;
    LoopFilterParams params;
    FilterSearchState search;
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
    // Disjoint workspaces for the CCSO rows in flight, shared by both frame grids.
    std::vector<Sample> ccso_scratch;
};

// The sequence has pictures whose feature levels search DfDeltaQ, or the CDEF strengths. The
// sequence header then leaves room for what a search may choose.
[[nodiscard]] bool deblocking_search_possible(SequenceControl const& sequence);
[[nodiscard]] bool cdef_search_possible(SequenceControl const& sequence);

// df_par_bits of the sequence header: the fewest bits, 2 to 5, that hold every configured
// DfDeltaQ, and all 5 when a search chooses the offsets.
[[nodiscard]] int deblocking_par_bits(SequenceControl const& sequence);

// CdefOnSkipTxfm of the sequence header: each frame chooses when the strengths are searched,
// and CDEF filters skipped blocks in every frame otherwise.
[[nodiscard]] CdefOnSkipTxfm cdef_on_skip_mode(SequenceControl const& sequence);

// Sets `picture.coding->filters.params` from the sequence's `LoopFilterConfig` and
// `picture.qindex`, by a fixed rule (see the definition for the per-unit choices), and plans
// the searches the picture's feature levels ask for: their passes then replace the fixed
// parameters with the chosen ones.
void choose_loop_filters(SequenceControl const& sequence, PictureControl& picture);

// What the picture's searches chose, for the pictures that refer to it.
[[nodiscard]] FilterMemory filter_memory(PictureControl const& picture);

// A statistics pass in front of a filter: `units` of work on a picture that may run at the same
// time, each writing its own statistics. The decision also saves reference parameters when
// the picture uses fixed settings.
template<class Scratch>
struct FilterSearchPass {
    // 0 when the picture does not search this filter.
    int (*units)(SequenceControl const& sequence, PictureControl const& picture);
    void (*measure)(
        SequenceControl const& sequence,
        PictureControl& picture,
        Scratch& scratch,
        int unit
    );
    void (*decide)(SequenceControl const& sequence, PictureControl& picture);
};

// DfDeltaQ: a unit trial-filters one of the sampled superblock rows of the reconstruction
// under each candidate. Runs after mode decision, before deblocking.
extern FilterSearchPass<FilterSearchScratch> const deblock_search_pass;
// The CDEF strengths, cdef_idx and CDEF on skipped blocks: a unit measures the 64x64 units of
// one superblock row of the deblocked reconstruction. Runs after deblocking, before CDEF.
extern FilterSearchPass<std::monostate> const cdef_search_pass;

extern FilterSearchPass<std::monostate> const ccso_search_pass;
extern FilterSearchPass<RestorationScratch> const restoration_search_pass;
extern FilterSearchPass<std::monostate> const gdf_search_pass;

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
