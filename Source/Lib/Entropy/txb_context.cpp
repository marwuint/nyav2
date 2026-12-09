// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/txb_common.h, av2/common/txb_common.c

#include "Entropy/txb_context.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Shifts and masks here work on small non-negative values (block coordinates, levels and
// context bytes), where the signed operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// Level of the element `idx` bytes into `levels`.
int level_at(std::span<uint8_t const> levels, int idx) {
    return levels[static_cast<size_t>(idx)];
}

int sign_at(std::span<int8_t const> signs, int idx) {
    return signs[static_cast<size_t>(idx)];
}

// Level capped at `limit`; AVM's clip_max3 / clip_max5 tables.
int capped_level(std::span<uint8_t const> levels, int idx, int limit) {
    return std::min(level_at(levels, idx), limit);
}

int stride_of(int bwl) {
    return levels_stride(bwl);
}

// Neighbour sum with every level capped at `limit` and the extra terms beyond the first two
// capped at `far_limit`.
int neighbour_sum(
    std::span<uint8_t const> levels,
    int bwl,
    TxClass cls,
    bool with_far_terms,
    int near_limit,
    int far_limit
) {
    int const stride = stride_of(bwl);
    int mag = capped_level(levels, 1, near_limit);
    mag += capped_level(levels, stride, near_limit);
    if (cls == TxClass::Class2d) {
        mag += capped_level(levels, stride + 1, near_limit);
        if (with_far_terms) {
            mag += capped_level(levels, 2, near_limit);
            mag += capped_level(levels, 2 * stride, near_limit);
        }
    } else if (with_far_terms && cls == TxClass::Vert) {
        mag += capped_level(levels, 2 * stride, far_limit);
        mag += capped_level(levels, 3 * stride, far_limit);
        mag += capped_level(levels, 4 * stride, far_limit);
    } else if (with_far_terms) {
        mag += capped_level(levels, 2, far_limit);
        mag += capped_level(levels, 3, far_limit);
        mag += capped_level(levels, 4, far_limit);
    }
    return mag;
}

int row_of(int coeff_idx, int bwl) {
    return coeff_idx >> bwl;
}

int col_of(int coeff_idx, int bwl) {
    return coeff_idx - (row_of(coeff_idx, bwl) << bwl);
}

// Position of a coefficient in the left padded layout.
int skip_pos(int coeff_idx, int bwl) {
    return (tx_pad_top * stride_of(bwl)) + padded_idx_left(coeff_idx, bwl);
}

} // namespace

namespace {

// Contribution of one context byte to the DC sign sum: category 1 is a negative DC, 2 a
// positive one.
int dc_sign_step(uint8_t const entry) {
    int const category = entry >> coeff_context_bits;
    if (category == 1) {
        return -1;
    }
    return category == 2 ? 1 : 0;
}

// Spec `dc_sign` context: 1 for a negative sum, 2 for a positive one, else 0.
int dc_sign_context(std::span<uint8_t const> const above, std::span<uint8_t const> const left) {
    int sum = 0;
    for (uint8_t const entry : above) {
        sum += dc_sign_step(entry);
    }
    for (uint8_t const entry : left) {
        sum += dc_sign_step(entry);
    }
    if (sum < 0) {
        return 1;
    }
    return sum > 0 ? 2 : 0;
}

// Level bits of the OR of the entries, capped at 4.
int capped_level_context(std::span<uint8_t const> const entries) {
    unsigned int merged = 0;
    for (uint8_t const entry : entries) {
        merged |= entry;
    }
    return std::min(static_cast<int>(merged & static_cast<unsigned int>(coeff_context_mask)), 4);
}

bool any_set(std::span<uint8_t const> const entries) {
    return std::ranges::any_of(entries, [](uint8_t entry) {
        return entry != 0;
    });
}

int luma_txb_skip_ctx(
    BlockSize const plane_bsize,
    TxSize const tx_size,
    std::span<uint8_t const> const above,
    std::span<uint8_t const> const left
) {
    if (block_width(plane_bsize) == tx_width(tx_size)
        && block_height(plane_bsize) == tx_height(tx_size)) {
        return 0;
    }
    return (capped_level_context(above) + capped_level_context(left) + 3) >> 1;
}

int chroma_txb_skip_ctx(
    BlockSize const plane_bsize,
    TxSize const tx_size,
    int const plane,
    std::span<uint8_t const> const above,
    std::span<uint8_t const> const left,
    bool const eob_u_nonzero
) {
    int ctx = (any_set(above) ? 1 : 0) + (any_set(left) ? 1 : 0);
    if (plane == 1) {
        return ctx + v_txb_skip_context_offset;
    }
    if (block_pels_log2(plane_bsize) > tx_width_log2(tx_size) + tx_height_log2(tx_size)) {
        ctx += v_txb_skip_context_offset >> 1;
    }
    return eob_u_nonzero ? ctx + v_txb_skip_context_offset : ctx;
}

} // namespace

TxbCtx txb_ctx(
    BlockSize const plane_bsize,
    TxSize const tx_size,
    int const plane,
    NeighbourContexts const& neighbours,
    bool const fsc_mode,
    bool const eob_u_nonzero
) {
    if (fsc_mode && plane == 0) {
        return {.txb_skip_ctx = txb_skip_contexts - 1, .dc_sign_ctx = 0};
    }
    auto const columns = neighbours.above.first(static_cast<size_t>(tx_width_unit(tx_size)));
    auto const rows = neighbours.left.first(static_cast<size_t>(tx_height_unit(tx_size)));
    return {
        .txb_skip_ctx =
            plane == 0
                ? luma_txb_skip_ctx(plane_bsize, tx_size, columns, rows)
                : chroma_txb_skip_ctx(plane_bsize, tx_size, plane, columns, rows, eob_u_nonzero),
        .dc_sign_ctx = dc_sign_context(columns, rows),
    };
}

int nz_mag(std::span<uint8_t const> const levels, int const bwl, TxClass const cls) {
    return neighbour_sum(levels, bwl, cls, true, 3, 3);
}

int nz_mag_lf(std::span<uint8_t const> const levels, int const bwl, TxClass const cls) {
    // The spec's magLimit is 5 for the 2D neighbours and the first two of a 1D class, else 3.
    return neighbour_sum(levels, bwl, cls, true, 5, 3);
}

int nz_mag_chroma(std::span<uint8_t const> const levels, int const bwl, TxClass const cls) {
    return neighbour_sum(levels, bwl, cls, false, 3, 3);
}

int nz_mag_lf_chroma(std::span<uint8_t const> const levels, int const bwl, TxClass const cls) {
    return neighbour_sum(levels, bwl, cls, false, 5, 5);
}

int base_ctx_from_stats(int const stats, int const coeff_idx, int const bwl, TxClass const cls) {
    int const ctx = std::min((stats + 1) >> 1, 4);
    if (cls != TxClass::Class2d) {
        return ctx + 15;
    }
    int const diagonal = row_of(coeff_idx, bwl) + col_of(coeff_idx, bwl);
    if (diagonal < 6) {
        return ctx;
    }
    if (diagonal < 8) {
        return ctx + 5;
    }
    return ctx + 10;
}

int base_ctx_lf_from_stats(int const stats, int const coeff_idx, int const bwl, TxClass const cls) {
    int const ctx = (stats + 1) >> 1;
    int const row = row_of(coeff_idx, bwl);
    int const col = col_of(coeff_idx, bwl);
    switch (cls) {
    case TxClass::Class2d:
        if (coeff_idx == 0) {
            return std::min(ctx, 8);
        }
        if (row + col < 2) {
            return std::min(ctx, 6) + 9;
        }
        return std::min(ctx, 4) + 16;
    case TxClass::Horiz:
        return col == 0 ? lf_sig_coef_contexts_2d + std::min(ctx, 6)
                        : lf_sig_coef_contexts_2d + 7 + std::min(ctx, 4);
    case TxClass::Vert:
        return row == 0 ? lf_sig_coef_contexts_2d + std::min(ctx, 6)
                        : lf_sig_coef_contexts_2d + 7 + std::min(ctx, 4);
    }
    return 0;
}

int base_ctx_chroma_from_stats(int const stats, TxClass const cls, int const plane) {
    int const ctx = std::min((stats + 1) >> 1, 3);
    if (cls == TxClass::Class2d) {
        return plane == 1 ? ctx : ctx + 4;
    }
    return ctx + lf_sig_coef_contexts_2d_uv;
}

int base_ctx(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    int const stats =
        nz_mag(levels.subspan(static_cast<size_t>(padded_idx(coeff_idx, bwl))), bwl, cls);
    return base_ctx_from_stats(stats, coeff_idx, bwl, cls);
}

int base_ctx_lf(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    int const stats =
        nz_mag_lf(levels.subspan(static_cast<size_t>(padded_idx(coeff_idx, bwl))), bwl, cls);
    return base_ctx_lf_from_stats(stats, coeff_idx, bwl, cls);
}

int base_ctx_chroma(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls,
    int const plane
) {
    int const stats =
        nz_mag_chroma(levels.subspan(static_cast<size_t>(padded_idx(coeff_idx, bwl))), bwl, cls);
    return base_ctx_chroma_from_stats(stats, cls, plane);
}

int base_ctx_lf_chroma(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls,
    int const plane
) {
    int const stats =
        nz_mag_lf_chroma(levels.subspan(static_cast<size_t>(padded_idx(coeff_idx, bwl))), bwl, cls);
    return base_ctx_chroma_from_stats(stats, cls, plane);
}

int base_ctx_ph(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    int const stats =
        nz_mag(levels.subspan(static_cast<size_t>(padded_idx(coeff_idx, bwl))), bwl, cls);
    return std::min((stats + 1) >> 1, coeff_base_ph_contexts - 1);
}

int base_ctx_general(
    ScanPosition const scan,
    BlockShape const shape,
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    TxClass const cls,
    int const plane
) {
    int const bwl = shape.bwl;
    if (scan.is_last) {
        return base_ctx_eob(bwl, shape.height, scan.scan_idx);
    }
    bool const lf = is_lf_coeff(coeff_idx, bwl, cls, plane);
    if (plane > 0) {
        return lf ? base_ctx_lf_chroma(levels, coeff_idx, bwl, cls, plane)
                  : base_ctx_chroma(levels, coeff_idx, bwl, cls, plane);
    }
    return lf ? base_ctx_lf(levels, coeff_idx, bwl, cls) : base_ctx(levels, coeff_idx, bwl, cls);
}

namespace {

// Sum of the base range neighbours, each capped at max_val_br_ctx: (0,1), (1,0) and then
// (1,1) for 2D, (2,0) for vertical or (0,2) for horizontal (spec `Mag_Ref_Offset_With_Tx_Class`).
// `chroma` drops the third neighbour of the 1D classes.
int br_neighbour_sum(
    std::span<uint8_t const> levels,
    int coeff_idx,
    int bwl,
    TxClass cls,
    bool chroma
) {
    int const stride = stride_of(bwl);
    int const pos = padded_idx(coeff_idx, bwl);
    int mag = capped_level(levels, pos + 1, max_val_br_ctx);
    mag += capped_level(levels, pos + stride, max_val_br_ctx);
    if (cls == TxClass::Class2d) {
        mag += capped_level(levels, pos + stride + 1, max_val_br_ctx);
    } else if (!chroma) {
        mag += capped_level(
            levels,
            cls == TxClass::Vert ? pos + (2 * stride) : pos + 2,
            max_val_br_ctx
        );
    }
    return mag;
}

} // namespace

int br_ctx(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    return std::min((br_neighbour_sum(levels, coeff_idx, bwl, cls, false) + 1) >> 1, 6);
}

int br_ctx_lf(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    int const mag = std::min((br_neighbour_sum(levels, coeff_idx, bwl, cls, false) + 1) >> 1, 6);
    // The 2D DC term shares the high-frequency contexts; every other low-frequency one is
    // offset by 7.
    if (cls == TxClass::Class2d && coeff_idx == 0) {
        return mag;
    }
    return mag + 7;
}

int br_ctx_chroma(
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl,
    TxClass const cls
) {
    // AVM does not cap each term here, the spec caps each at 5; both end in min(.., 3) of the
    // halved sum, and a term of 5 or more already reaches 3, so the results are equal.
    int const stride = stride_of(bwl);
    int const pos = padded_idx(coeff_idx, bwl);
    int mag = level_at(levels, pos + 1);
    mag += level_at(levels, pos + stride);
    if (cls == TxClass::Class2d) {
        mag += level_at(levels, pos + stride + 1);
    }
    return std::min((mag + 1) >> 1, 3);
}

int nz_mag_skip(std::span<uint8_t const> const levels, int const coeff_idx, int const bwl) {
    int const pos = skip_pos(coeff_idx, bwl);
    int const mag =
        capped_level(levels, pos - 1, 3) + capped_level(levels, pos - stride_of(bwl), 3);
    return std::min(mag, 6);
}

int upper_levels_ctx_2d(std::span<uint8_t const> const levels, int const coeff_idx, int const bwl) {
    return nz_mag_skip(levels, coeff_idx, bwl);
}

int br_ctx_skip(std::span<uint8_t const> const levels, int const coeff_idx, int const bwl) {
    int const pos = skip_pos(coeff_idx, bwl);
    int const mag = capped_level(levels, pos - 1, max_val_br_ctx)
                    + capped_level(levels, pos - stride_of(bwl), max_val_br_ctx);
    return std::min(mag, 6);
}

int sign_ctx_skip(
    std::span<int8_t const> const signs,
    std::span<uint8_t const> const levels,
    int const coeff_idx,
    int const bwl
) {
    int const pos = skip_pos(coeff_idx, bwl);
    int const above = pos - stride_of(bwl);
    int signc = 0;
    for (int const neighbour : {pos - 1, above, above - 1}) {
        if (level_at(levels, neighbour) != 0) {
            signc += sign_at(signs, neighbour);
        }
    }
    int ctx = 0;
    if (signc > 2) {
        ctx = 5;
    } else if (signc < -2) {
        ctx = 6;
    } else if (signc > 0) {
        ctx = 1;
    } else if (signc < 0) {
        ctx = 2;
    }
    if (level_at(levels, pos) > coeff_base_range && ctx != 0) {
        ctx += 2;
    }
    return ctx;
}

int upper_levels_ctx_general(
    bool const is_first,
    int const scan_idx,
    int const bwl,
    int const height,
    std::span<uint8_t const> const levels,
    int const coeff_idx
) {
    if (is_first) {
        return base_ctx_bob(bwl, height, scan_idx);
    }
    return upper_levels_ctx_2d(levels, coeff_idx, bwl);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
