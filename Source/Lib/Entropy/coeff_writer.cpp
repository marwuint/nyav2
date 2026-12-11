// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/encodetxb.c

#include "Entropy/coeff_writer.hpp"

#include "Entropy/rate_estimator.hpp"
#include "Entropy/scan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <utility>

// Shifts and masks below work on non-negative values: levels, bit counts, the end of block
// and the TCQ state.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// Inverse of spec 5.20.7.28 `read_quant` from `predLevel` on: the escape `x` in adaptive
// Golomb-Rice coding. AVM: write_adaptive_hr, write_truncated_rice, write_exp_golomb.
template<class Encoder>
void write_escape(Encoder& enc, int const x, int const pred_level) {
    EscapeParams const params = escape_params(pred_level);
    int const m = params.m;
    int const k = m + 1;
    int const c_max = params.c_max;
    int const q = x >> m;
    if (q < c_max) {
        enc.encode_literal(0, q);
        enc.encode_literal(1, 1);
        enc.encode_literal(static_cast<uint32_t>(x) & ((1U << m) - 1U), m);
        return;
    }
    enc.encode_literal(0, c_max);
    // Exp-Golomb of order k: `length - 1 - k` zeros, then `value` in `length` bits.
    auto const value = static_cast<uint32_t>(x - (c_max << m) + (1 << k));
    int const length = std::bit_width(value);
    enc.encode_literal(0, length - 1 - k);
    enc.encode_literal(value, length);
}

int abs_level(int32_t const coeff) {
    return std::abs(coeff);
}

struct BlockGeometry {
    int bwl;
    int height;
    int stride;
    int seg_eob;
};

BlockGeometry geometry(TxSize const size) {
    int const bwl = txb_bwl(size);
    int const height = txb_height(size);
    return {
        .bwl = bwl,
        .height = height,
        .stride = levels_stride(bwl),
        .seg_eob = height << bwl,
    };
}

ScanOrder block_scan(CoeffBlock const& block) {
    return scan_order(block.tx_size, block.tx_type);
}

template<class Encoder>
void write_eob(Encoder& enc, FrameContext& fc, int const eob, CoeffBlock const& block) {
    int const pt = eob_pos_token(eob);
    auto const ctx =
        static_cast<size_t>(block.plane > 0 ? 2 : static_cast<int>(block.flags.is_inter));
    int const multisize = eob_multisize(block.tx_size);
    switch (multisize) {
    case 0:
        enc.encode_symbol(pt - 1, fc.eob_flag_cdf16[ctx], 5);
        break;
    case 1:
        enc.encode_symbol(pt - 1, fc.eob_flag_cdf32[ctx], 6);
        break;
    case 2:
        enc.encode_symbol(pt - 1, fc.eob_flag_cdf64[ctx], 7);
        break;
    case 3:
        enc.encode_symbol(pt - 1, fc.eob_flag_cdf128[ctx], 8);
        break;
    default: {
        int const low = std::min(pt - 1, eob_pt_index_count - 1);
        if (multisize == 4) {
            enc.encode_symbol(low, fc.eob_flag_cdf256[ctx], 8);
        } else if (multisize == 5) {
            enc.encode_symbol(low, fc.eob_flag_cdf512[ctx], 8);
        } else {
            enc.encode_symbol(low, fc.eob_flag_cdf1024[ctx], 8);
        }
        if (low == eob_pt_index_count - 1) {
            enc.encode_literal(static_cast<uint32_t>(pt - 1 - low), multisize == 4 ? 1 : 2);
        }
        break;
    }
    }
    int const offset_bits = eob_offset_bits[static_cast<size_t>(pt)];
    if (offset_bits > 0) {
        int const extra = eob - eob_group_start[static_cast<size_t>(pt)];
        enc.encode_symbol((extra >> (offset_bits - 1)) & 1, fc.eob_extra_cdf, 2);
        enc.encode_literal(
            static_cast<uint32_t>(extra) & ((1U << (offset_bits - 1)) - 1U),
            offset_bits - 1
        );
    }
}

// Spec 5.20.7.27, forward skip coding branch (`useFsc`). AVM: av2_write_coeffs_txb_skip.
// Returns the sum of the levels.
template<class Encoder>
int write_levels_fsc(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    std::span<int16_t const> scan,
    int const bob
) {
    BlockGeometry const g = geometry(block.tx_size);
    auto const size_ctx = static_cast<size_t>(fsc_size_ctx(block.tx_size));
    // Left padded layout (see txb_context.hpp). Filled as coded, as the spec fills `Level` and
    // `QuantSign`, so each context sees exactly what the decoder has read.
    std::array<uint8_t, tx_pad_2d> levels{};
    std::array<int8_t, tx_pad_2d> signs{};
    auto const at = [&](int const pos) {
        int const row = pos >> g.bwl;
        return static_cast<size_t>(
            ((tx_pad_top + row) * g.stride) + tx_pad_left + pos - (row << g.bwl)
        );
    };
    for (int c = bob; c < g.seg_eob; ++c) {
        int const pos = scan[static_cast<size_t>(c)];
        int const coded =
            std::min(abs_level(block.coeffs[static_cast<size_t>(pos)]), max_base_br_range);
        if (c == bob) {
            auto const ctx = static_cast<size_t>(base_ctx_bob(g.bwl, g.height, c));
            enc.encode_symbol(std::min(coded, 3) - 1, fc.coeff_base_bob_cdf[size_ctx][ctx], 3);
        } else {
            auto const ctx = static_cast<size_t>(nz_mag_skip(levels, pos, g.bwl));
            enc.encode_symbol(std::min(coded, 3), fc.coeff_base_cdf_idtx[size_ctx][ctx], 4);
        }
        if (coded > num_base_levels) {
            auto const ctx = static_cast<size_t>(br_ctx_skip(levels, pos, g.bwl));
            enc.encode_symbol(coded - 3, fc.coeff_br_cdf_idtx[size_ctx][ctx], br_cdf_size);
        }
        levels[at(pos)] = static_cast<uint8_t>(coded);
    }
    int sum = 0;
    int hr_level_avg = 0;
    for (int c = 0; c < g.seg_eob; ++c) {
        int const pos = scan[static_cast<size_t>(c)];
        int32_t const coeff = block.coeffs[static_cast<size_t>(pos)];
        if (coeff == 0) {
            continue;
        }
        auto const ctx = static_cast<size_t>(sign_ctx_skip(signs, levels, pos, g.bwl));
        enc.encode_symbol(static_cast<int>(coeff < 0), fc.idtx_sign_cdf[size_ctx][ctx], 2);
        signs[at(pos)] = static_cast<int8_t>(coeff < 0 ? -1 : 1);
        int const level = abs_level(coeff);
        SplitLevel const split = split_level(level, max_base_br_range, false);
        if (split.escape >= 0) {
            write_escape(enc, split.escape, hr_level_avg);
            hr_level_avg = (split.escape + hr_level_avg) >> 1;
        }
        sum += level;
    }
    return sum;
}

// What the reverse scan branch of spec 5.20.7.27 keeps for the whole block.
struct ReverseScan {
    BlockGeometry g;
    int plane;
    TxClass cls;
    size_t txs_ctx;
    bool use_tcq; // spec `useTcq`
    HiddenParity hidden;

    // Spec `maxLevel` of a coefficient in (`lf`) or out of the low-frequency region.
    [[nodiscard]] int max_level(bool const lf) const {
        return coeff_max_level(lf, plane);
    }
};

using RightPaddedLevels = std::array<uint8_t, tx_pad_2d>;

// One coefficient of the level pass: its raster position, whether it is in the low-frequency
// region, its scan position, and the spec's `(tcqState >> 1) & 1`.
struct CoeffSite {
    int pos;
    bool lf;
    ScanPosition at;
    size_t q;
};

// `coeff_base_eob` (the coefficient at `eob - 1`) or `coeff_base`, with the CDF of 8.3.2.
template<class Encoder>
void write_base(
    Encoder& enc,
    FrameContext& fc,
    ReverseScan const& rs,
    RightPaddedLevels const& levels,
    CoeffSite const& site,
    int const base
) {
    int const pos = site.pos;
    bool const lf = site.lf;
    if (site.at.is_last) {
        auto const ctx = static_cast<size_t>(base_ctx_eob(rs.g.bwl, rs.g.height, site.at.scan_idx));
        if (rs.plane > 0 && lf) {
            enc.encode_symbol(base - 1, fc.coeff_base_lf_eob_uv_cdf[ctx], lf_base_symbols - 1);
        } else if (rs.plane > 0) {
            enc.encode_symbol(base - 1, fc.coeff_base_eob_uv_cdf[ctx], 3);
        } else if (lf) {
            enc.encode_symbol(
                base - 1,
                fc.coeff_base_lf_eob_cdf[rs.txs_ctx][ctx],
                lf_base_symbols - 1
            );
        } else {
            enc.encode_symbol(base - 1, fc.coeff_base_eob_cdf[rs.txs_ctx][ctx], 3);
        }
        return;
    }
    if (rs.plane > 0 && lf) {
        auto const ctx =
            static_cast<size_t>(base_ctx_lf_chroma(levels, pos, rs.g.bwl, rs.cls, rs.plane));
        enc.encode_symbol(base, fc.coeff_base_lf_uv_cdf[ctx], lf_base_symbols);
    } else if (rs.plane > 0) {
        auto const ctx =
            static_cast<size_t>(base_ctx_chroma(levels, pos, rs.g.bwl, rs.cls, rs.plane));
        enc.encode_symbol(base, fc.coeff_base_uv_cdf[ctx], 4);
    } else if (lf) {
        auto const ctx = static_cast<size_t>(base_ctx_lf(levels, pos, rs.g.bwl, rs.cls));
        enc.encode_symbol(base, fc.coeff_base_lf_cdf[rs.txs_ctx][ctx][site.q], lf_base_symbols);
    } else {
        auto const ctx = static_cast<size_t>(base_ctx(levels, pos, rs.g.bwl, rs.cls));
        enc.encode_symbol(base, fc.coeff_base_cdf[rs.txs_ctx][ctx][site.q], 4);
    }
}

// `coeff_br`, with the CDF of 8.3.2.
template<class Encoder>
void write_br(
    Encoder& enc,
    FrameContext& fc,
    ReverseScan const& rs,
    RightPaddedLevels const& levels,
    CoeffSite const& site,
    int const br
) {
    int const pos = site.pos;
    if (rs.plane > 0) {
        auto const ctx = static_cast<size_t>(br_ctx_chroma(levels, pos, rs.g.bwl, rs.cls));
        enc.encode_symbol(br, fc.coeff_br_uv_cdf[ctx], br_cdf_size);
    } else if (site.lf) {
        auto const ctx = static_cast<size_t>(br_ctx_lf(levels, pos, rs.g.bwl, rs.cls));
        enc.encode_symbol(br, fc.coeff_br_lf_cdf[ctx], br_cdf_size);
    } else {
        auto const ctx = static_cast<size_t>(br_ctx(levels, pos, rs.g.bwl, rs.cls));
        enc.encode_symbol(br, fc.coeff_br_cdf[ctx], br_cdf_size);
    }
}

// The level pass, from `eob - 1` down to 0. AVM: the magnitude loops of av2_write_coeffs_txb.
template<class Encoder>
void write_reverse_levels(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    ReverseScan const& rs,
    std::span<int16_t const> scan,
    int const eob
) {
    // Right padded layout, filled as coded (spec `Level`).
    RightPaddedLevels levels{};
    int tcq_state = 0;
    for (int c = eob - 1; c >= 0; --c) {
        int const pos = scan[static_cast<size_t>(c)];
        int const level = abs_level(block.coeffs[static_cast<size_t>(pos)]);
        if (rs.hidden.is_hidden && c == 0) {
            // The decoder rebuilds the level as 2 * coeff_base + sumAbs1 plus the escape.
            auto const ctx = static_cast<size_t>(base_ctx_ph(levels, pos, rs.g.bwl, rs.cls));
            enc.encode_symbol(std::min(level >> 1, 3), fc.coeff_base_ph_cdf[ctx], 4);
            continue;
        }
        int const row = pos >> rs.g.bwl;
        bool const lf = lf_limits(row, pos - (row << rs.g.bwl), rs.cls, rs.plane);
        int const coded = split_level(level, rs.max_level(lf), rs.use_tcq).coded;
        int const base_cap = (lf ? lf_num_base_levels : num_base_levels) + 1;
        CoeffSite const site{
            .pos = pos,
            .lf = lf,
            .at = {.scan_idx = c, .is_last = c == eob - 1},
            .q = static_cast<size_t>((tcq_state >> 1) & 1),
        };
        write_base(enc, fc, rs, levels, site, std::min(coded, base_cap));
        // A low-frequency chroma coefficient has no `coeff_br`: its base reaches `maxLevel`.
        if (coded >= base_cap && (!lf || rs.plane == 0)) {
            write_br(enc, fc, rs, levels, site, coded - base_cap);
        }
        if (rs.use_tcq) {
            tcq_state = next_tcq_state(tcq_state, coded);
        }
        levels[static_cast<size_t>(padded_idx(pos, rs.g.bwl))] = static_cast<uint8_t>(coded);
    }
}

// The sign and escape pass, from `eob - 1` down to 0. Returns the sum of the levels. AVM: the
// sign loop of av2_write_coeffs_txb.
template<class Encoder>
int write_reverse_signs(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    ReverseScan const& rs,
    std::span<int16_t const> scan,
    int const eob
) {
    CoeffCodingFlags const& flags = block.flags;
    auto const dc_sign_ctx = static_cast<size_t>(txb_ctx(
                                                     block.plane_bsize,
                                                     block.tx_size,
                                                     rs.plane,
                                                     block.neighbours,
                                                     flags.fsc_mode && flags.enable_fsc,
                                                     block.eob_u_nonzero
    )
                                                     .dc_sign_ctx);
    auto const hidden_idx = static_cast<size_t>(rs.hidden.is_hidden);
    int sum = 0;
    int hr_level_avg = 0;
    for (int c = eob - 1; c >= 0; --c) {
        int const pos = scan[static_cast<size_t>(c)];
        int32_t const coeff = block.coeffs[static_cast<size_t>(pos)];
        if (coeff == 0) {
            continue;
        }
        int const sign = static_cast<int>(coeff < 0);
        int const row = pos >> rs.g.bwl;
        int const col = pos - (row << rs.g.bwl);
        bool const dc_horz_vert =
            (rs.cls == TxClass::Horiz && col == 0) || (rs.cls == TxClass::Vert && row == 0);
        if (rs.plane == 0 && pos == 0) {
            enc.encode_symbol(sign, fc.dc_sign_cdf[0][hidden_idx][dc_sign_ctx], 2);
        } else if (rs.plane == 0 && dc_horz_vert) {
            enc.encode_symbol(sign, fc.dc_sign_cdf[0][hidden_idx][0], 2);
        } else {
            enc.encode_literal(static_cast<uint32_t>(sign), 1);
        }
        int const level = abs_level(coeff);
        sum += level;
        if (rs.hidden.is_hidden && c == 0) {
            // maxLevel = NUM_BASE_LEVELS + 1 on the halved level, predicted from half the
            // average. The average is not read again (DC is the last coefficient).
            int const half = level >> 1;
            if (half >= num_base_levels + 1) {
                write_escape(enc, half - (num_base_levels + 1), hr_level_avg >> 1);
            }
            continue;
        }
        SplitLevel const split =
            split_level(level, rs.max_level(lf_limits(row, col, rs.cls, rs.plane)), rs.use_tcq);
        if (split.escape >= 0) {
            write_escape(enc, split.escape, hr_level_avg);
            hr_level_avg = (split.escape + hr_level_avg) >> 1;
        }
    }
    return sum;
}

// Spec 5.20.7.27, reverse scan branch. AVM: av2_write_coeffs_txb. Returns the sum of the
// levels.
template<class Encoder>
int write_levels_reverse(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    std::span<int16_t const> scan,
    int const eob
) {
    TxClass const cls = tx_class(block.tx_type);
    ReverseScan const rs{
        .g = geometry(block.tx_size),
        .plane = block.plane,
        .cls = cls,
        .txs_ctx = static_cast<size_t>(tx_size_ctx(block.tx_size)),
        .use_tcq = uses_tcq(block),
        .hidden = hidden_parity(block, scan, eob),
    };
    write_reverse_levels(enc, fc, block, rs, scan, eob);
    return write_reverse_signs(enc, fc, block, rs, scan, eob);
}

} // namespace

// Spec `txSzCtx`. AVM: get_txsize_entropy_ctx.
int tx_size_ctx(TxSize const size) {
    auto const sqr = static_cast<int>(to_index(square_tx_size(size)));
    auto const sqr_up = static_cast<int>(to_index(square_up_tx_size(size)));
    return (sqr + sqr_up + 1) >> 1;
}

// Spec `Min(TX_16X16, txSzCtx)`, the size context of the forward skip coding CDFs.
int fsc_size_ctx(TxSize const size) {
    return std::min(tx_size_ctx(size), static_cast<int>(to_index(TxSize::Tx16x16)));
}

// Spec `eobPt`: the group of the end of block. Group `t` starts at `eob_group_start[t]`.
// AVM: get_eob_pos_token (by table).
// Spec `MultiSizes` of the end of block syntax.
int eob_multisize(TxSize const size) {
    return std::min(tx_width_log2(size), 5) + std::min(tx_height_log2(size), 5) - 4;
}

bool uses_tcq(CoeffBlock const& block) {
    CoeffCodingFlags const& flags = block.flags;
    return flags.allow_tcq && block.plane == 0 && !flags.lossless
           && tx_class(block.tx_type) == TxClass::Class2d;
}

NonZeroRange non_zero_range(std::span<int32_t const> const coeffs, std::span<int16_t const> scan) {
    NonZeroRange range{.first = 0, .end = 0};
    bool found = false;
    for (size_t c = 0; c < coeffs.size(); ++c) {
        if (coeffs[static_cast<size_t>(scan[c])] != 0) {
            if (!found) {
                range.first = static_cast<int>(c);
                found = true;
            }
            range.end = static_cast<int>(c) + 1;
        }
    }
    return range;
}

NonZeroRange non_zero_range(std::span<int32_t const> const coeffs, ScanOrder const& scan) {
    constexpr size_t group = 16;
    int first = 0;
    int end = 0;
    for (size_t at = 0; at < coeffs.size(); at += group) {
        std::span<int32_t const> const here =
            coeffs.subspan(at, std::min(group, coeffs.size() - at));
        uint32_t any = 0;
        for (int32_t const coeff : here) {
            any |= static_cast<uint32_t>(coeff);
        }
        if (any == 0) {
            continue;
        }
        for (size_t i = 0; i < here.size(); ++i) {
            if (here[i] == 0) {
                continue;
            }
            int const c = scan.iscan[at + i];
            first = end == 0 ? c : std::min(first, c);
            end = std::max(end, c + 1);
        }
    }
    return {.first = first, .end = end};
}

HiddenParity hidden_parity(CoeffBlock const& block, std::span<int16_t const> scan, int const eob) {
    CoeffCodingFlags const& flags = block.flags;
    bool const parity_hiding = flags.allow_parity_hiding && !flags.lossless && block.plane == 0
                               && block.tx_type != TxType::Idtx;
    if (!parity_hiding) {
        return {.is_hidden = false, .sum_parity = 0};
    }
    int num_nz = 0;
    int sum_parity = 0;
    for (int c = eob - 1; c > 0; --c) {
        int const level =
            abs_level(block.coeffs[static_cast<size_t>(scan[static_cast<size_t>(c)])]);
        sum_parity ^= std::min(level, max_base_br_range) & 1;
        num_nz += static_cast<int>(level != 0);
    }
    return {.is_hidden = num_nz >= ph_thresh, .sum_parity = sum_parity};
}

bool is_codable(CoeffBlock const& block) {
    if (!is_valid(block.tx_size) || !is_valid(block.tx_type) || !is_valid(block.plane_bsize)
        || block.plane < 0 || block.plane > 2) {
        return false;
    }
    if (std::cmp_not_equal(
            block.coeffs.size(),
            txb_width(block.tx_size) * txb_height(block.tx_size)
        )
        || std::cmp_less(block.neighbours.above.size(), tx_width_unit(block.tx_size))
        || std::cmp_less(block.neighbours.left.size(), tx_height_unit(block.tx_size))) {
        return false;
    }
    if (!std::ranges::all_of(block.coeffs, [](int32_t const v) {
            return v >= -max_coeff_level && v <= max_coeff_level;
        })) {
        return false;
    }
    CoeffCodingFlags const& flags = block.flags;
    // Spec 5.9.2: a frame never has both (allow_parity_hiding is 0 when allow_tcq is 1).
    if (flags.allow_tcq && flags.allow_parity_hiding) {
        return false;
    }
    ScanOrder const scan = block_scan(block);
    NonZeroRange const nz = non_zero_range(block.coeffs, scan);
    if (block.plane == 0 && nz.end > 0) {
        // Spec 5.20.8.2: the decoder takes IDTX for forward skip coding and DCT_DCT for an
        // intra block whose only coefficient is the first, without reading a type.
        if (flags.fsc_mode && block.tx_type != TxType::Idtx) {
            return false;
        }
        if (!flags.fsc_mode && !flags.is_inter && nz.end == 1 && block.tx_type != TxType::DctDct) {
            return false;
        }
    }
    if (!uses_fsc(block) && nz.end > 0) {
        HiddenParity const hidden = hidden_parity(block, scan.scan, nz.end);
        if (hidden.is_hidden && (abs_level(block.coeffs[0]) & 1) != hidden.sum_parity) {
            return false;
        }
    }
    return true;
}

int coded_eob(CoeffBlock const& block) {
    NonZeroRange const nz = non_zero_range(block.coeffs, block_scan(block));
    if (nz.end == 0) {
        return 0;
    }
    if (uses_fsc(block)) {
        return static_cast<int>(block.coeffs.size()) - nz.first;
    }
    return nz.end;
}

// AV2 spec 5.20.7.27 (`all_zero`, end of block) and 8.3.2. AVM: av2_write_sig_txtype (the
// transform type and cctx_type parts excluded), code_eob.
template<class Encoder>
void write_all_zero_and_eob(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    int const eob
) {
    CoeffCodingFlags const& flags = block.flags;
    int const ctx = txb_ctx(
                        block.plane_bsize,
                        block.tx_size,
                        block.plane,
                        block.neighbours,
                        flags.fsc_mode && flags.enable_fsc,
                        block.eob_u_nonzero
    )
                        .txb_skip_ctx;
    int const all_zero = static_cast<int>(eob == 0);
    if (block.plane == 2) {
        enc.encode_symbol(all_zero, fc.v_txb_skip_cdf[static_cast<size_t>(ctx)], 2);
    } else {
        auto const pred_ctx = static_cast<size_t>(flags.is_inter || flags.fsc_mode);
        auto const txs_ctx = static_cast<size_t>(tx_size_ctx(block.tx_size));
        enc.encode_symbol(
            all_zero,
            fc.txb_skip_cdf[pred_ctx][txs_ctx][static_cast<size_t>(ctx)],
            2
        );
    }
    if (eob > 0) {
        write_eob(enc, fc, eob, block);
    }
}

// AV2 spec 5.20.7.27 (levels, signs), 5.20.7.28 and 8.3.2. AVM: av2_write_coeffs_txb (the
// sec_tx_type part excluded), av2_write_coeffs_txb_skip.
template<class Encoder>
uint8_t write_coeff_levels(Encoder& enc, FrameContext& fc, CoeffBlock const& block, int const eob) {
    std::span<int16_t const> const scan = block_scan(block).scan;
    // `coded_eob` backwards: forward skip coding counts from the first level to the end.
    int const sum =
        uses_fsc(block)
            ? write_levels_fsc(enc, fc, block, scan, static_cast<int>(block.coeffs.size()) - eob)
            : write_levels_reverse(enc, fc, block, scan, eob);
    return static_cast<uint8_t>(with_dc_sign(std::min(sum, coeff_context_mask), block.coeffs[0]));
}

// The syntax is written by the range encoder and costed by the rate estimator.
template void write_all_zero_and_eob<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    CoeffBlock const&,
    int
);
template uint8_t write_coeff_levels<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    CoeffBlock const&,
    int
);
template void write_all_zero_and_eob<CostCounter>(
    CostCounter&,
    FrameContext&,
    CoeffBlock const&,
    int
);
template uint8_t write_coeff_levels<CostCounter>(
    CostCounter&,
    FrameContext&,
    CoeffBlock const&,
    int
);

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
