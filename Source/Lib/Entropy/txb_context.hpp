// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/txb_common.h, av2/common/txb_common.c

#pragma once

#include "Common/block_size.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// Context derivation for coefficient coding. AV2 spec 5.20.7.27 (coefficients syntax,
// `get_lf_limits`), 8.3.2 (CDF selection: `all_zero`, `coeff_base`, `coeff_base_eob`,
// `coeff_base_bob`, `coeff_base_idtx`, `coeff_br`, `coeff_br_idtx`, `idtx_sign`, `dc_sign`)
// and 9.2 (`Sig_Ref_Diff_Offset`, `Mag_Ref_Offset_With_Tx_Class`).
//
// The spec reads `Level[row][col]` and tests `refRow < height && refCol < width`. AVM (and
// this port) instead keeps the levels in a zero padded buffer, so a neighbour outside the
// block reads as 0 and no bounds test is needed.
//
// Levels buffer. `width` is the coded width (`txb_width`: a 64 sample side is coded as 32),
// `bwl` its log2, and `stride = width + tx_pad_hor`. A level is `min(|coefficient|, 127)`.
// Position `idx` is a raster index into the coded `width x height` block.
//  - Right padded layout (`levels`, used by every `base_*`, `br_*` and `nz_*` function not
//    ending in `_skip`): element (row, col) is at `row * stride + col`, so
//    `padded_idx(idx, bwl)`. Each row is followed by `tx_pad_hor` zeros and `tx_pad_bottom`
//    zero rows follow the last row; the span must hold at least `(height + 4) * stride`
//    bytes. Only elements to the right and below a position are read.
//  - Left padded layout (`levels`/`signs` of the `_skip` functions, the identity-transform
//    "forward skip coding" path): `tx_pad_top` zero rows, then for each row `tx_pad_left`
//    zeros followed by the `width` levels, then `tx_pad_bottom` zero rows. Element (row, col)
//    is at `(tx_pad_top + row) * stride + tx_pad_left + col`, so the `tx_pad_left` zeros in
//    front of a row double as the zero pad behind the row above. Only elements to the left
//    and above a position are read. The span starts at the first padding row and must hold at
//    least `(tx_pad_top + height) * stride` bytes. AVM's `set_levels` pointer is that start
//    plus `tx_pad_top * stride`; here the offset is applied inside the functions.
//  - The `nz_mag*` functions take a span that already starts at the coefficient, as the
//    AVM ones take a pointer there.
//
// A context byte (`ENTROPY_CONTEXT`) carries the spec's `AboveLevelContext`/`LeftLevelContext`
// in bits 0..2 (`min(sum of levels, 7)`; the spec caps at 4, see Docs/avm-spec-divergences.md)
// and `AboveDcContext`/`LeftDcContext` in bits 3..4 (0: none, 1: negative DC, 2: positive DC).

// Every shift and mask below works on small non-negative values (block coordinates, levels
// and context bytes), where the signed operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

// AVM: TX_PAD_*.
inline constexpr int tx_pad_hor_log2 = 2;
inline constexpr int tx_pad_hor = 1 << tx_pad_hor_log2;
inline constexpr int tx_pad_left = 4;
inline constexpr int tx_pad_top = 4;
inline constexpr int tx_pad_bottom = 4;
inline constexpr int tx_pad_ver = tx_pad_top + tx_pad_bottom;
inline constexpr int tx_pad_end = 16;
// Bytes of the largest levels buffer (a 32x32 coded block); AVM: TX_PAD_2D.
inline constexpr size_t tx_pad_2d = ((32 + tx_pad_hor) * (32 + tx_pad_ver)) + tx_pad_end;

// AVM: NUM_BASE_LEVELS, LF_NUM_BASE_LEVELS, COEFF_BASE_RANGE, MAX_VAL_BR_CTX.
inline constexpr int num_base_levels = 2;
inline constexpr int lf_num_base_levels = 4;
inline constexpr int coeff_base_range = 3;
inline constexpr int max_val_br_ctx = coeff_base_range + num_base_levels;

// AVM: COEFF_CONTEXT_BITS, COEFF_CONTEXT_MASK.
inline constexpr int coeff_context_bits = 3;
inline constexpr int coeff_context_mask = (1 << coeff_context_bits) - 1;

// AVM: TXB_SKIP_CONTEXTS, V_TXB_SKIP_CONTEXT_OFFSET.
inline constexpr int txb_skip_contexts = 10;
inline constexpr int v_txb_skip_context_offset = 6;

// AVM: COEFF_BASE_PH_CONTEXTS, LF_SIG_COEF_CONTEXTS_2D, LF_SIG_COEF_CONTEXTS_2D_UV.
inline constexpr int coeff_base_ph_contexts = 5;
inline constexpr int lf_sig_coef_contexts_2d = 21;
inline constexpr int lf_sig_coef_contexts_2d_uv = 8;

// AVM: TX_CLASS. Numeric values equal AVM's.
enum class TxClass : uint8_t {
    Class2d, // both directions transformed
    Horiz, // identity vertically, transform horizontally (H_DCT, H_ADST, H_FLIPADST)
    Vert, // identity horizontally, transform vertically (V_DCT, V_ADST, V_FLIPADST)
};

// AVM: tx_type_to_class, spec `get_tx_class`.
[[nodiscard]] constexpr TxClass tx_class(TxType type) NY_PRE(is_valid(type)) {
    switch (type) {
    case TxType::VDct:
    case TxType::VAdst:
    case TxType::VFlipadst:
        return TxClass::Vert;
    case TxType::HDct:
    case TxType::HAdst:
    case TxType::HFlipadst:
        return TxClass::Horiz;
    default:
        return TxClass::Class2d;
    }
}

// Coded block geometry. AVM: get_txb_bwl, get_txb_wide, get_txb_high.
[[nodiscard]] constexpr int txb_bwl(TxSize size) NY_PRE(is_valid(size)) {
    return tx_width_log2(coded_tx_size(size));
}

[[nodiscard]] constexpr int txb_width(TxSize size) NY_PRE(is_valid(size)) {
    return tx_width(coded_tx_size(size));
}

[[nodiscard]] constexpr int txb_height(TxSize size) NY_PRE(is_valid(size)) {
    return tx_height(coded_tx_size(size));
}

// Distance in bytes between two rows of a levels buffer.
[[nodiscard]] constexpr int levels_stride(int bwl) NY_PRE(bwl >= 2 && bwl <= 5) {
    return (1 << bwl) + tx_pad_hor;
}

// Index of raster position `idx` in the right padded layout. AVM: get_padded_idx.
[[nodiscard]] constexpr int padded_idx(int idx, int bwl) NY_PRE(idx >= 0 && bwl >= 2 && bwl <= 5) {
    return idx + ((idx >> bwl) << tx_pad_hor_log2);
}

// Index of raster position `idx` in the left padded layout, counted from the first element of
// row 0 (that is, without the `tx_pad_top` rows in front). AVM: get_padded_idx_left.
[[nodiscard]] constexpr int padded_idx_left(int idx, int bwl) NY_PRE(
    idx >= 0 && bwl >= 2 && bwl <= 5
) {
    return tx_pad_left + idx + ((idx >> bwl) << tx_pad_hor_log2);
}

// True for a `bwl` a coded block can have (widths 4 to 32).
[[nodiscard]] constexpr bool is_valid_bwl(int bwl) {
    return bwl >= 2 && bwl <= 5;
}

// True when `levels` holds the element of `coeff_idx` in the right padded layout.
[[nodiscard]] constexpr bool covers_right_padded(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl
) {
    return is_valid_bwl(bwl) && coeff_idx >= 0
           && std::cmp_greater(levels.size(), padded_idx(coeff_idx, bwl));
}

// True when `levels` holds the element of `coeff_idx` in the left padded layout.
[[nodiscard]] constexpr bool covers_left_padded(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl
) {
    return is_valid_bwl(bwl) && coeff_idx >= 0
           && std::cmp_greater(
               levels.size(),
               (tx_pad_top * levels_stride(bwl)) + padded_idx_left(coeff_idx, bwl)
           );
}

// True when a coefficient lies in the low-frequency region, which has its own base and base
// range contexts. Spec `get_lf_limits`; AVM: get_lf_limits.
[[nodiscard]] constexpr bool lf_limits(int row, int col, TxClass cls, int plane) NY_PRE(
    row >= 0 && col >= 0 && plane >= 0 && plane < 3
) {
    switch (cls) {
    case TxClass::Class2d:
        return plane == 0 ? (row + col) < 4 : (row + col) < 1;
    case TxClass::Horiz:
        return plane == 0 ? col < 2 : col < 1;
    case TxClass::Vert:
        return plane == 0 ? row < 2 : row < 1;
    }
    return false;
}

// Same for a raster position of a block `1 << bwl` wide.
[[nodiscard]] constexpr bool is_lf_coeff(int coeff_idx, int bwl, TxClass cls, int plane) NY_PRE(
    coeff_idx >= 0 && bwl >= 2 && bwl <= 5 && plane >= 0 && plane < 3
) {
    int const row = coeff_idx >> bwl;
    return lf_limits(row, coeff_idx - (row << bwl), cls, plane);
}

// Group start and offset bits of the end-of-block position token; index is `eobPt` (the spec
// computes the same as `eobPt < 2 ? eobPt : (1 << (eobPt - 2)) + 1` and `max(0, eobPt - 2)`).
// AVM: av2_eob_group_start, av2_eob_offset_bits.
inline constexpr std::array<int16_t, 12> eob_group_start{
    0,
    1,
    2,
    3,
    5,
    9,
    17,
    33,
    65,
    129,
    257,
    513,
};

inline constexpr std::array<int16_t, 12> eob_offset_bits{
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
};

// `all_zero` context and `dc_sign` context of a transform block.
struct TxbCtx {
    int txb_skip_ctx; // all_zero: index into TxbSkipCdf (planes 0, 1) or VTxbSkipCdf (plane 2)
    int dc_sign_ctx; // dc_sign: index into DcSignCdf
};

// The context bytes of the columns above and the rows left of a transform block.
struct NeighbourContexts {
    std::span<uint8_t const> above;
    std::span<uint8_t const> left;
};

// Spec 8.3.2 `all_zero` and `dc_sign`. AVM: get_txb_ctx, get_txb_ctx_skip.
//
// `neighbours` holds the context bytes (see top of file); `tx_width_unit(tx_size)` of `above`
// and `tx_height_unit(tx_size)` of `left` are read. Entries past the frame edge must be 0 (the
// spec skips them, AVM stores zeros there). `fsc_mode` is the block's forward skip coding flag
// and only matters for luma. `eob_u_nonzero` is the spec's `EobU != 0` and only matters for
// plane 2: AVM adds it outside `get_txb_ctx` (in `av2_write_sig_txtype`), here the result
// already includes it.
[[nodiscard]] TxbCtx
txb_ctx(BlockSize plane_bsize, TxSize tx_size, int plane, NeighbourContexts const& neighbours, bool fsc_mode, bool eob_u_nonzero) NY_PRE(is_valid(plane_bsize) && is_valid(tx_size) && plane >= 0 && plane < 3) NY_PRE(
    std::cmp_greater_equal(neighbours.above.size(), tx_width_unit(tx_size))
) NY_PRE(std::cmp_greater_equal(neighbours.left.size(), tx_height_unit(tx_size)));

// Adds the DC sign category of `dc_val` to a context byte holding `cul_level`. AVM:
// set_dc_sign.
[[nodiscard]] constexpr int with_dc_sign(int cul_level, int dc_val) {
    if (dc_val < 0) {
        return cul_level | (1 << coeff_context_bits);
    }
    if (dc_val > 0) {
        return cul_level + (2 << coeff_context_bits);
    }
    return cul_level;
}

// Context of the coefficient at scan position `scan_idx` when it is the last one coded (the
// end of block), for a block `1 << bwl` wide and `height` high. AVM: get_lower_levels_ctx_eob.
// Spec `coeff_base_eob`, as `ctx - (SIG_COEF_CONTEXTS_EOB - 4)`.
[[nodiscard]] constexpr int base_ctx_eob(int bwl, int height, int scan_idx) NY_PRE(
    is_valid_bwl(bwl) && height >= 4 && scan_idx >= 0
) {
    if (scan_idx == 0) {
        return 0;
    }
    if (scan_idx <= (height << bwl) / 8) {
        return 1;
    }
    if (scan_idx <= (height << bwl) / 4) {
        return 2;
    }
    return 3;
}

// Context of the first coded coefficient of a forward skip coded block. AVM:
// get_lower_levels_ctx_bob. Spec `coeff_base_bob`.
[[nodiscard]] constexpr int base_ctx_bob(int bwl, int height, int scan_idx) NY_PRE(
    is_valid_bwl(bwl) && height >= 4 && scan_idx >= 0
) {
    if (scan_idx <= (height << bwl) / 8) {
        return 0;
    }
    if (scan_idx <= (height << bwl) / 4) {
        return 1;
    }
    return 2;
}

// Base range context of the last coded coefficient in the low-frequency region: all its
// neighbours are still 0. AVM: get_br_ctx_lf_eob. Spec `coeff_br` with `mag = 0`.
[[nodiscard]] constexpr int br_ctx_lf_eob(int coeff_idx, TxClass cls) NY_PRE(coeff_idx >= 0) {
    if (cls == TxClass::Class2d && coeff_idx == 0) {
        return 0;
    }
    return 7;
}

// Sum of the neighbouring levels used by the base contexts. Each `levels` span starts at the
// coefficient; the neighbours are (0,1), (1,0) and (1,1) for chroma, plus (0,2), (2,0) for
// luma 2D and three more steps along the transformed axis for luma 1D classes (spec
// `Sig_Ref_Diff_Offset`). The `_lf` forms use the low-frequency clipping (5 where the spec
// has `magLimit = 5`, else 3). AVM: get_nz_mag, get_nz_mag_lf, get_nz_mag_chroma,
// get_nz_mag_lf_chroma.
[[nodiscard]] int nz_mag(std::span<uint8_t const> levels, int bwl, TxClass cls) NY_PRE(
    is_valid_bwl(bwl)
);
[[nodiscard]] int nz_mag_lf(std::span<uint8_t const> levels, int bwl, TxClass cls) NY_PRE(
    is_valid_bwl(bwl)
);
[[nodiscard]] int nz_mag_chroma(std::span<uint8_t const> levels, int bwl, TxClass cls) NY_PRE(
    is_valid_bwl(bwl)
);
[[nodiscard]] int nz_mag_lf_chroma(std::span<uint8_t const> levels, int bwl, TxClass cls) NY_PRE(
    is_valid_bwl(bwl)
);

// Base context from a neighbourhood sum `stats`. The high-frequency form is for coefficients
// outside the low-frequency region, the `_lf` one for inside it (see `lf_limits`). Chroma has
// one form for both regions (AVM keeps two identical copies, `..._from_stats_chroma` and
// `..._from_stats_lf_chroma`); `plane` is 1 or 2. AVM: get_nz_map_ctx_from_stats[_lf]
// [_chroma]. AVM returns 0 for a high-frequency 2D DC, which the region split makes
// unreachable, so the region is a precondition here.
[[nodiscard]] int base_ctx_from_stats(int stats, int coeff_idx, int bwl, TxClass cls) NY_PRE(
    stats >= 0 && is_valid_bwl(bwl) && coeff_idx >= 0
) NY_PRE(!is_lf_coeff(coeff_idx, bwl, cls, 0));
[[nodiscard]] int base_ctx_lf_from_stats(int stats, int coeff_idx, int bwl, TxClass cls) NY_PRE(
    stats >= 0 && is_valid_bwl(bwl) && coeff_idx >= 0
) NY_PRE(is_lf_coeff(coeff_idx, bwl, cls, 0));
[[nodiscard]] int base_ctx_chroma_from_stats(int stats, TxClass cls, int plane) NY_PRE(
    stats >= 0 && plane > 0 && plane < 3
);

// `coeff_base` context of the coefficient at raster position `coeff_idx`, from the levels of
// the right padded layout. Luma and chroma, outside and inside the low-frequency region (the
// caller picks with `lf_limits`; the precondition checks it). Spec 8.3.2 `coeff_base`. AVM:
// get_lower_levels_ctx, get_lower_levels_lf_ctx, get_lower_levels_ctx_chroma,
// get_lower_levels_lf_ctx_chroma. AVM's 2D-only decoder shortcuts compute the same values.
[[nodiscard]] int base_ctx(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl)) NY_PRE(!is_lf_coeff(coeff_idx, bwl, cls, 0));
[[nodiscard]] int base_ctx_lf(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl)) NY_PRE(is_lf_coeff(coeff_idx, bwl, cls, 0));
[[nodiscard]] int
base_ctx_chroma(std::span<uint8_t const> levels, int coeff_idx, int bwl, TxClass cls, int plane) NY_PRE(
    covers_right_padded(levels, coeff_idx, bwl) && plane > 0 && plane < 3
) NY_PRE(!is_lf_coeff(coeff_idx, bwl, cls, plane));
[[nodiscard]] int
base_ctx_lf_chroma(std::span<uint8_t const> levels, int coeff_idx, int bwl, TxClass cls, int plane) NY_PRE(
    covers_right_padded(levels, coeff_idx, bwl) && plane > 0 && plane < 3
) NY_PRE(is_lf_coeff(coeff_idx, bwl, cls, plane));

// `coeff_base` context of a coefficient whose parity is hidden (the DC term of a 2D block with
// parity hiding). Spec `coeff_base` with `isHidden && c == 0`, which uses the high-frequency
// clipping. AVM: get_base_ctx_ph.
[[nodiscard]] int base_ctx_ph(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl));

// Position of a coefficient in coding order, and whether it is the last one coded.
struct ScanPosition {
    int scan_idx;
    bool is_last;
};

// Coded block shape: width `1 << bwl`, `height` rows.
struct BlockShape {
    int bwl;
    int height;
};

// Context of a coefficient for the encoder's rate estimation: the end of block context when
// `scan.is_last`, else the one `base_ctx*` picks by plane and region. AVM:
// get_lower_levels_ctx_general.
[[nodiscard]] int
base_ctx_general(ScanPosition scan, BlockShape shape, std::span<uint8_t const> levels, int coeff_idx, TxClass cls, int plane) NY_PRE(
    is_valid_bwl(shape.bwl) && shape.height >= 4 && scan.scan_idx >= 0 && plane >= 0
) NY_PRE(plane < 3 && (scan.is_last || covers_right_padded(levels, coeff_idx, shape.bwl)));

// Base range (`coeff_br`) contexts of the coefficient at `coeff_idx`: outside the
// low-frequency region (`br_ctx`, luma), inside it (`br_ctx_lf`, luma) and for chroma
// (`br_ctx_chroma`, which only has the outside form). Spec 8.3.2 `coeff_br`. AVM: get_br_ctx,
// get_br_lf_ctx, get_br_ctx_chroma.
[[nodiscard]] int br_ctx(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl));
[[nodiscard]] int br_ctx_lf(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl));
[[nodiscard]] int br_ctx_chroma(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls
) NY_PRE(covers_right_padded(levels, coeff_idx, bwl));

// Forward skip coding (identity transform, luma) contexts, from the left padded layout.
// `nz_mag_skip` and `upper_levels_ctx_2d` are the spec `coeff_base_idtx` `mag` (the sum of the
// left and above levels, each capped at 3), `br_ctx_skip` the `coeff_br_idtx` context and
// `sign_ctx_skip` the `idtx_sign` context; `signs` holds +1 / -1 in the same layout and only
// counts where the level is not 0. AVM: get_nz_mag_skip, get_upper_levels_ctx_2d,
// get_br_ctx_skip, get_sign_ctx_skip.
[[nodiscard]] int nz_mag_skip(std::span<uint8_t const> levels, int coeff_idx, int bwl) NY_PRE(
    covers_left_padded(levels, coeff_idx, bwl)
);
[[nodiscard]] int upper_levels_ctx_2d(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl
) NY_PRE(covers_left_padded(levels, coeff_idx, bwl));
[[nodiscard]] int br_ctx_skip(std::span<uint8_t const> levels, int coeff_idx, int bwl) NY_PRE(
    covers_left_padded(levels, coeff_idx, bwl)
);
[[nodiscard]] int sign_ctx_skip(
    std::span<int8_t const> signs,
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl
) NY_PRE(covers_left_padded(levels, coeff_idx, bwl)) NY_PRE(signs.size() == levels.size());

// Context of a forward skip coded coefficient for the encoder's rate estimation: the
// first-coded (`is_first`) context from the scan position, else `upper_levels_ctx_2d`. AVM:
// get_upper_levels_ctx_general.
[[nodiscard]] int upper_levels_ctx_general(
    bool is_first,
    int scan_idx,
    int bwl,
    int height,
    std::span<uint8_t const> levels,
    int coeff_idx
) NY_PRE(is_valid_bwl(bwl) && height >= 4 && scan_idx >= 0) NY_PRE(is_first || covers_left_padded(levels, coeff_idx, bwl));

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
