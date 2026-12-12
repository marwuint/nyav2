#pragma once

#include "Codec/block_geometry.hpp"
#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/tx_size.hpp"
#include "Common/zeroed_pages.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Globals/contracts.hpp"
#include "Inter/mv_prediction.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

// The chroma from luma prediction of a block whose UVMode is UV_CFL_PRED: cfl_index, then
// CflAlphaU and CflAlphaV of an explicit one (eighths, -8 to 8, not both 0) or cfl_mh_dir of
// a multi-hypothesis one.
struct CflChoice {
    CflType type = CflType::Explicit;
    int8_t alpha_u = 0;
    int8_t alpha_v = 0;
    uint8_t mh_dir = 0;

    friend constexpr bool operator==(CflChoice, CflChoice) = default;
};

[[nodiscard]] constexpr bool is_valid(CflChoice choice) {
    switch (choice.type) {
    case CflType::Explicit:
        return choice.alpha_u >= -cfl_alphabet_size && choice.alpha_u <= cfl_alphabet_size
               && choice.alpha_v >= -cfl_alphabet_size && choice.alpha_v <= cfl_alphabet_size
               && (choice.alpha_u != 0 || choice.alpha_v != 0) && choice.mh_dir == 0;
    case CflType::DerivedAlpha:
        return choice.alpha_u == 0 && choice.alpha_v == 0 && choice.mh_dir == 0;
    case CflType::MultiHypothesis:
        return choice.alpha_u == 0 && choice.alpha_v == 0 && choice.mh_dir < mhccp_direction_count;
    }
    return false;
}

// The transform of a luma transform block: its primary type and, for DCT_DCT and ADST_ADST of
// an intra block where the sequence turns IST on, its secondary transform.
struct TxChoice {
    TxType type = TxType::DctDct;
    // sec_tx_type: 0 none, else the kernel 1 to 3 of the set.
    uint8_t sec_tx_type = 0;
    // most_probable_stx_set, the coded kernel set (Transform/secondary_block.hpp); 0 without a
    // secondary transform.
    uint8_t stx_set = 0;

    friend constexpr bool operator==(TxChoice, TxChoice) = default;
};

// A secondary transform the search tries on the DCT_DCT and ADST_ADST types of a transform
// block: the kernel and the coded set. ADST_ADST blocks of 8x8 and larger have 4 sets, the
// others 7.
struct IstChoice {
    uint8_t sec_tx_type = 1;
    uint8_t stx_set = 0;

    friend constexpr bool operator==(IstChoice, IstChoice) = default;
};

inline constexpr int ist_kernel_count = 3;
inline constexpr int ist_set_count = 7;
// IstChoice values: stx_set * 3 + sec_tx_type - 1, the index decision maps and logs use.
inline constexpr size_t ist_choice_count = size_t{ist_set_count} * ist_kernel_count;

[[nodiscard]] constexpr bool is_valid(IstChoice choice) {
    return choice.sec_tx_type >= 1 && choice.sec_tx_type <= ist_kernel_count
           && choice.stx_set < ist_set_count;
}

[[nodiscard]] constexpr size_t ist_choice_index(IstChoice choice) NY_PRE(is_valid(choice)) {
    return (size_t{choice.stx_set} * ist_kernel_count) + choice.sec_tx_type - 1;
}

[[nodiscard]] constexpr IstChoice ist_choice_of_index(size_t index) NY_PRE(
    index < ist_choice_count
) {
    return {
        .sec_tx_type = static_cast<uint8_t>((index % ist_kernel_count) + 1),
        .stx_set = static_cast<uint8_t>(index / ist_kernel_count),
    };
}

// The syntax of uv mode `uv`, with the chroma from luma choice `cfl` when it is UV_CFL_PRED.
[[nodiscard]] constexpr ChromaModeSyntax chroma_mode_syntax(UvPredictionMode uv, CflChoice cfl) {
    if (uv != UvPredictionMode::Cfl) {
        return {.mode = uv};
    }
    return {
        .mode = uv,
        .cfl_type = cfl.type,
        .mh_dir = cfl.mh_dir,
        .alpha_u = cfl.alpha_u,
        .alpha_v = cfl.alpha_v,
    };
}

// What the bitstream says about one coded block. Mode decision fills it, entropy coding and
// the in-loop filters read it, and later blocks read it as neighbour context.
//
// The mode fields are raw numbers until the mode enums are ported.
// `BlockModeInfo::wedge` of a block that is not a wedge compound, and the bit of wedge_sign.
// `refined_no_wedge` is a block without a wedge whose vectors the decoder refines
// (use_refinemv): the record has no byte to spare, and such a block never has a wedge. Its
// vectors as refined are in the grid (`ModeInfoGrid::refined_mv`).
inline constexpr uint8_t no_wedge = 0x7F;
inline constexpr uint8_t refined_no_wedge = 0x7E;
inline constexpr uint8_t wedge_sign_bit = 0x80;

struct BlockModeInfo {
    uint16_t mi_row = 0;
    uint16_t mi_col = 0;
    BlockSize size = BlockSize::Invalid;
    // How the parent was divided to produce this block.
    PartitionType partition = PartitionType::None;
    uint8_t mode = 0;
    // AngleDeltaY; AngleDeltaUV follows from it (AV2 spec 5.20.5.8).
    int8_t angle_delta = 0;
    uint8_t uv_mode = 0;
    // The luma transform partition (TxPartition).
    uint8_t tx_partition = 0;
    uint8_t segment_id = 0;
    // skip_flag, skip_mode and is_inter: an intra block has all three 0.
    bool skip = false;
    bool fsc_mode : 1 = false;
    bool skip_mode : 1 = false;
    bool is_inter : 1 = false;
    uint8_t dip = 0; // As in LumaMode.
    std::array<int8_t, 2> ref_frame{-1, -1};
    std::array<Mv, 2> mv{};
    // YMode of an inter block (`mode` stays DC_PRED, as the intra mode contexts read it).
    PredictionMode inter_mode = PredictionMode::Dc;
    // CwpIdx of a compound: the first reference's weight of 16 (CWP_EQUAL without one).
    int8_t cwp = cwp_equal;
    // WedgeIndex of a COMPOUND_WEDGE compound with wedge_sign in bit 7, or `no_wedge`, or
    // `refined_no_wedge` (`has_wedge`, `has_refined_mvs`).
    uint8_t wedge = no_wedge;
    // mrl_index; mrl_sec_index is 0.
    uint8_t mrl_index = 0;
    // With UV_CFL_PRED.
    CflChoice cfl{};
};

// A picture holds a record per 4x4 position and plane group, so each byte costs 0.26 MB at
// 1080p.
static_assert(sizeof(BlockModeInfo) <= 40);

[[nodiscard]] constexpr bool has_wedge(BlockModeInfo const& block) {
    return block.is_inter && block.wedge != no_wedge && block.wedge != refined_no_wedge;
}

[[nodiscard]] constexpr bool has_refined_mvs(BlockModeInfo const& block) {
    return block.is_inter && block.wedge == refined_no_wedge;
}

// AV2 codes luma and chroma with separate partition trees in intra pictures (semi-decoupled
// partitioning). Each tree has its own neighbour context.
enum class PlaneGroup : uint8_t {
    Luma,
    Chroma,
};

inline constexpr size_t plane_group_count = 2;

// Block records of one picture and the map from a 4x4 position to the block that covers it.
//
// A block's record lives at the grid position of its top left corner, so the storage has one
// record per 4x4 position and needs no allocator. A second array of 32-bit indexes maps every
// position to the record of its block. A record is read only through that map, after its block
// placed it, so the records (and the motion records beside them) live in pages that read as
// zero until written: a page that no block starts in is never faulted in. Superblocks that are
// coded at the same time write different positions. A lookup may read any position whose superblock
// is already coded.
class ModeInfoGrid {
  public:
    ModeInfoGrid(int mi_rows, int mi_cols) NY_PRE(mi_rows > 0 && mi_cols > 0);

    [[nodiscard]] int mi_rows() const {
        return mi_rows_;
    }

    [[nodiscard]] int mi_cols() const {
        return mi_cols_;
    }

    // Forgets every block.
    void reset();

    // Registers a block and returns its record, with position and size filled in. The part of
    // the block outside the picture is ignored.
    BlockModeInfo& place(PlaneGroup group, BlockRect rect) NY_PRE(is_valid(rect.size)) NY_PRE(
        rect.mi_row >= 0 && rect.mi_row < mi_rows_ && rect.mi_col >= 0 && rect.mi_col < mi_cols_
    );

    // The block that covers a position. Null outside the picture and where no block has been
    // placed since the last reset.
    [[nodiscard]] BlockModeInfo const* find(PlaneGroup group, int mi_row, int mi_col) const;

    // The records of the blocks placed since the last reset, in raster order of their
    // top-left positions.
    [[nodiscard]] std::vector<BlockModeInfo> blocks(PlaneGroup group) const;

    // What motion vector prediction reads of the luma blocks placed since the last reset
    // (MiSizes, IsInters, RefFrames, Mvs and the rest of `MvRefBlock`). `place` records a luma
    // block as an intra block: RefFrames INTRA_FRAME and NONE, no vector. Its mode stays
    // DC_PRED; the process reads a mode only to find global motion blocks.
    [[nodiscard]] MvRefGrid mv_ref_grid() const;

    // The motion record of the luma block `info`, for inter mode decision to fill in when the
    // block is not intra.
    [[nodiscard]] MvRefBlock& motion(BlockModeInfo const& info);

    // Mode decision's view of a block it tries: makes `block` (its position and size give the
    // rectangle, the part outside the picture ignored) the block that covers its units, with
    // its vectors as their SubMvs, without placing a record. Motion vector prediction of later
    // blocks then reads it as a decoded block.
    void record_motion(MvRefBlock const& block);

    // Makes the units of `rect` (the part inside the picture) undecoded again, as motion
    // vector prediction must see a block's own area while the block's syntax is coded.
    void forget_motion(BlockRect rect) NY_PRE(is_valid(rect.size));

    // The cell of a position, and the motion state of a cell: the unit, and the motion record
    // of the block whose top-left lies there. Mode decision saves and restores them around
    // its trials.
    [[nodiscard]] size_t cell(int mi_row, int mi_col) const {
        return (static_cast<size_t>(mi_row) * static_cast<size_t>(mi_cols_))
               + static_cast<size_t>(mi_col);
    }

    // The units of `count` cells of one row, from `cell`.
    [[nodiscard]] std::span<MvRefUnit> motion_units(size_t cell, size_t count) {
        return std::span{motion_units_}.subspan(cell, count);
    }

    [[nodiscard]] MvRefBlock& motion_block(size_t cell) {
        return motion_[cell];
    }

    // RefineMvs of the 8x8 luma position that holds (`mi_row`, `mi_col`): the two vectors
    // refine MV left there, which the saved motion field keeps (7.22, mvMethod 2). Written by
    // the final pass for every 8x8 position of a block with `has_refined_mvs`, and read only
    // there.
    // The pages are untouched, so not resident, in a sequence without the tool: 16 bytes an
    // 8x8 position, 0.5 MB at 1080p.
    [[nodiscard]] std::array<Mv, 2>& refined_mv(int mi_row, int mi_col) NY_PRE(
        mi_row >= 0 && mi_row < mi_rows_ && mi_col >= 0 && mi_col < mi_cols_
    ) {
        return refined_[refined_cell(mi_row, mi_col)];
    }

    [[nodiscard]] std::array<Mv, 2> const& refined_mv(int mi_row, int mi_col) const NY_PRE(
        mi_row >= 0 && mi_row < mi_rows_ && mi_col >= 0 && mi_col < mi_cols_
    ) {
        return refined_[refined_cell(mi_row, mi_col)];
    }

  private:
    static constexpr uint32_t unset = UINT32_MAX;

    [[nodiscard]] size_t refined_cell(int mi_row, int mi_col) const {
        return (static_cast<size_t>(mi_row / 2) * static_cast<size_t>((mi_cols_ + 1) / 2))
               + static_cast<size_t>(mi_col / 2);
    }

    int mi_rows_;
    int mi_cols_;
    ZeroedPages record_pages_;
    std::array<std::span<BlockModeInfo>, plane_group_count> records_;
    std::array<std::vector<uint32_t>, plane_group_count> owner_;
    // Luma only, by the same positions as the records.
    ZeroedPages motion_pages_;
    std::span<MvRefBlock> motion_;
    std::vector<MvRefUnit> motion_units_;
    ZeroedPages refined_pages_;
    std::span<std::array<Mv, 2>> refined_;
};

} // namespace nyav2
