#pragma once

#include "Common/restoration_syntax.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Loop restoration syntax of a tile: AV2 spec 5.20.10.4 (read_lr), 5.20.10.5 (read_lr_unit) and
// the unit branch of 5.20.10.6 (read_wienerns_filter with readFrameFilters 0), with the CDFs of
// 8.3.2.
//
// Where it sits in a superblock: decode_partition calls read_lr at the superblock root, after
// bru_mode (decode_tile) and before the root's partition symbols, for the planes PlaneStart to
// PlaneEnd - 1. A 64x64 superblock of an intra frame with SDP splits into the luma and chroma
// trees first, so the order is the luma units, the luma tree, the chroma units, the chroma tree.
// cdef_idx, ccso_blk and use_gdf come later, from the blocks.

namespace nyav2 {

// The state read_wienerns_filter carries from unit to unit within a tile, per plane: the last
// LR_BANK_SIZE filters signalled (RefLrWienerNs, WienerNsPtr and WienerNsBankSize). Units code
// class 0 only (numClasses is 1 when the filters are not frame filters), so the other classes
// are not kept. The tile writer owns one and calls `reset` at the start of each tile, where
// decode_tile resets it.
class WienerNsBank {
  public:
    WienerNsBank() {
        reset();
    }

    // decode_tile: the first slot of every plane holds the default filter and the bank is
    // empty.
    void reset();

    // WienerNsBankSize[plane][0].
    [[nodiscard]] int size(int const plane) const NY_PRE(plane >= 0 && plane < 3) {
        return planes_[static_cast<size_t>(plane)].size;
    }

    // The filter `k` units before the newest: RefLrWienerNs[plane][0][(WienerNsPtr - k) mod
    // LR_BANK_SIZE]. With an empty bank, k = 0 is the default filter.
    [[nodiscard]] WienerNsCoeffs const& reference(int plane, int k) const NY_PRE(
        plane >= 0 && plane < 3
    ) NY_PRE(k >= 0 && k < max_reference(plane));

    // The smallest k whose filter equals `coeffs`, nullopt when none does.
    [[nodiscard]] std::optional<int> find(int plane, WienerNsCoeffs const& coeffs) const NY_PRE(
        plane >= 0 && plane < 3
    );

    // The bank update of a unit (read_wienerns_filter): a merged unit only marks the default
    // filter as used; a new filter becomes the newest entry, replacing the oldest when the bank
    // is full.
    void update(int plane, bool merged, WienerNsCoeffs const& coeffs) NY_PRE(
        plane >= 0 && plane < 3
    );

    // References a unit can name: k below Max(1, WienerNsBankSize).
    [[nodiscard]] int max_reference(int const plane) const NY_PRE(plane >= 0 && plane < 3) {
        return size(plane) > 0 ? size(plane) : 1;
    }

    [[nodiscard]] bool operator==(WienerNsBank const&) const = default;

  private:
    struct PlaneBank {
        std::array<WienerNsCoeffs, lr_bank_size> slots{};
        int ptr = 0;
        int size = 0;

        [[nodiscard]] bool operator==(PlaneBank const&) const = default;
    };

    std::array<PlaneBank, 3> planes_{};
};

// What read_lr_unit codes for one unit of one plane.
struct RestorationUnitSyntax {
    // FrameRestorationType[plane]: PcWiener, WienerNonsep or Switchable.
    RestorationType frame_type = RestorationType::WienerNonsep;
    // frame_filters_on[plane]: the unit takes its coefficients from the frame header and codes
    // none.
    bool frame_filters_on = false;
    // LrType of the unit: None, or the frame type, or with Switchable any of None, PcWiener and
    // WienerNonsep.
    RestorationType type = RestorationType::None;
    // LrWienerNs of a WienerNonsep unit without frame filters: 16 luma or 18 chroma
    // coefficients, each in its Wiener_Ns_Taps_Min / Wiener_Ns_Taps_K range.
    std::span<int16_t const> coeffs;
    // The bank entry the coefficients are coded against (k of WienerNsBank::reference). The
    // unit is merged (merged_param 1) exactly when the coefficients equal that entry.
    int reference = 0;
};

// True when write_restoration_unit can code `unit` for `plane` with `bank`.
[[nodiscard]] bool restoration_unit_codable(
    int plane,
    RestorationUnitSyntax const& unit,
    WienerNsBank const& bank
);

// read_lr_unit (5.20.10.5) and, for a WienerNonsep unit without frame filters,
// read_wienerns_filter(plane, unitRow, unitCol, 0): writes the unit's symbols, adapts the CDFs
// it codes with and updates `bank` as the decoder does.
void write_restoration_unit(
    RangeEncoder& encoder,
    FrameContext& fc,
    WienerNsBank& bank,
    int plane,
    RestorationUnitSyntax const& unit
) NY_PRE(restoration_unit_codable(plane, unit, bank));

// The tile and plane facts read_lr reads.
struct RestorationUnitArea {
    // MiRowStart, MiRowEnd, MiColStart and MiColEnd of the tile.
    int mi_row_start = 0;
    int mi_row_end = 0;
    int mi_col_start = 0;
    int mi_col_end = 0;
    // LoopRestorationSize[plane], in samples of the plane: 32 to 512.
    int unit_size = 64;
    // SubsamplingX and SubsamplingY of the plane (0 for luma).
    int ss_x = 0;
    int ss_y = 0;
};

// Restoration units by row and column in the frame's unit grid, [row_begin, row_end) by
// [col_begin, col_end). Empty when a bound is not above its start.
struct RestorationUnitRange {
    int row_begin = 0;
    int row_end = 0;
    int col_begin = 0;
    int col_end = 0;

    [[nodiscard]] bool operator==(RestorationUnitRange const&) const = default;
};

// read_lr(row, col, SbSize) for one plane: the units whose syntax the superblock at (mi_row,
// mi_col) carries, in the order read_lr_unit takes them (rows, then columns). `sb_size_mi` is
// Num_4x4_Blocks_Wide[SbSize].
[[nodiscard]] RestorationUnitRange
restoration_units_in_superblock(RestorationUnitArea const& area, int mi_row, int mi_col, int sb_size_mi) NY_PRE(
    area.mi_row_start >= 0 && area.mi_row_start < area.mi_row_end
) NY_PRE(area.mi_col_start >= 0 && area.mi_col_start < area.mi_col_end) NY_PRE(area.unit_size >= 32 && area.unit_size <= 512) NY_PRE(area.ss_x >= 0 && area.ss_x <= 1 && area.ss_y >= 0 && area.ss_y <= 1) NY_PRE(mi_row >= area.mi_row_start && mi_row < area.mi_row_end) NY_PRE(mi_col >= area.mi_col_start && mi_col < area.mi_col_end) NY_PRE(sb_size_mi == 16 || sb_size_mi == 32 || sb_size_mi == 64);

} // namespace nyav2
