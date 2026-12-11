// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/encodetxb.c

#pragma once

#include "Common/block_size.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/txb_context.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// Coefficient writer: the encoder side of the coefficients syntax, AV2 spec 5.20.7.27
// (`coeffs`), 5.20.7.28 (`read_quant`) and the CDF selection of 8.3.2.
//
// The syntax puts the transform type between the end of block and the levels: `coeffs` reads
// `all_zero` and the end of block, then `transform_type()` (5.20.8.2, plane 0, which also
// holds `sec_tx_type`) or `cctx_type` (plane 1), then the levels, signs and escapes. So the
// writer is two halves, `write_all_zero_and_eob` and `write_coeff_levels`, and
// `write_coefficients` runs both around a caller-supplied transform type writer.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// Largest magnitude a quantized coefficient may have: AVM's decoder rejects a level of 2^20 or
// more ("Invalid coeff level beyond 20 bits").
inline constexpr int32_t max_coeff_level = 1'048'575; // 2^20 - 1

// The coding tools in effect for one transform block, as the spec names them.
struct CoeffCodingFlags {
    bool is_inter = false; // `is_inter` of the block
    bool fsc_mode = false; // `fsc_mode` of the block (forward skip coding chosen)
    bool enable_fsc = false; // sequence `enable_fsc`
    bool lossless = false; // `Lossless` of the block's segment
    bool allow_tcq = false; // frame `allow_tcq`
    bool allow_parity_hiding = false; // frame `allow_parity_hiding`
};

// What the coefficients syntax of one transform block needs.
struct CoeffBlock {
    // Quantized coefficients (TCQ indices when TCQ is used) in raster order of the coded size
    // (`txb_width(tx_size)` x `txb_height(tx_size)`, a 64 sample side counts as 32). With
    // parity hiding the DC parity must already be the hidden one (see `write_coeff_levels`).
    std::span<int32_t const> coeffs;
    TxSize tx_size = TxSize::Tx4x4;
    // `PlaneTxType` (spec `compute_tx_type`), which picks the scan and the transform class.
    TxType tx_type = TxType::DctDct;
    int plane = 0;
    // The plane's residual block size (spec `get_plane_residual_size`), for the `all_zero`
    // context.
    BlockSize plane_bsize = BlockSize::Block4x4;
    // Context bytes of the columns above and the rows left (see `txb_context.hpp`).
    NeighbourContexts neighbours;
    // Plane 2 only: the U block of the same position had coefficients (spec `EobU != 0`).
    bool eob_u_nonzero = false;
    CoeffCodingFlags flags;
};

// Spec `useFsc`: the block codes its levels forward from the first non-zero coefficient.
[[nodiscard]] constexpr bool uses_fsc(CoeffBlock const& block) {
    return block.flags.enable_fsc && block.tx_type == TxType::Idtx && block.plane == 0
           && (block.flags.fsc_mode || block.flags.is_inter);
}

// AVM: LF_BASE_SYMBOLS, BR_CDF_SIZE, PHTHRESH, EOB_PT_INDEX_COUNT.
inline constexpr int lf_base_symbols = 6;
inline constexpr int br_cdf_size = 4;
inline constexpr int ph_thresh = 4;
inline constexpr int eob_pt_index_count = 8;
// Spec: the largest value `coeff_base` plus `coeff_br` reaches outside the low-frequency
// region (MAX_BASE_BR_RANGE), and the cap the parity sum applies to each level.
inline constexpr int max_base_br_range = num_base_levels + coeff_base_range + 1;

// The rules below are shared by the writer and the rate estimator (rate_estimator.hpp).

// Spec `txSzCtx`. AVM: get_txsize_entropy_ctx.
[[nodiscard]] int tx_size_ctx(TxSize size) NY_PRE(is_valid(size));

// Spec `Min(TX_16X16, txSzCtx)`, the size context of the forward skip coding CDFs.
[[nodiscard]] int fsc_size_ctx(TxSize size) NY_PRE(is_valid(size));

// Spec `eobPt`: the group of the end of block. Group `t` starts at `eob_group_start[t]`.
// AVM: get_eob_pos_token (by table).
[[nodiscard]] constexpr int eob_pos_token(int const eob) NY_PRE(eob >= 1) {
    if (eob <= 2) {
        return eob;
    }
    return std::bit_width(static_cast<unsigned>(eob - 1)) + 1;
}

// Spec `eobMultisize`: 0 codes the end of block with `eob_flag_cdf16`, 1 with
// `eob_flag_cdf32`, and so on up to 6 for `eob_flag_cdf1024`.
[[nodiscard]] int eob_multisize(TxSize size) NY_PRE(is_valid(size));

// Spec `Tcq_Next_State[state][coded_level & 1]`.
[[nodiscard]] constexpr int next_tcq_state(int const state, int const coded_level) NY_PRE(
    state >= 0 && state < 8
) NY_PRE(coded_level >= 0) {
    constexpr std::array<std::array<uint8_t, 2>, 8> table{
        {
            {0, 4},
            {4, 0},
            {1, 5},
            {5, 1},
            {6, 2},
            {2, 6},
            {7, 3},
            {3, 7},
        },
    };
    return table[static_cast<size_t>(state)][static_cast<size_t>(coded_level & 1)];
}

// Spec `maxLevel` of a coefficient in (`lf`) or out of the low-frequency region.
[[nodiscard]] constexpr int coeff_max_level(bool const lf, int const plane) NY_PRE(
    plane >= 0 && plane < 3
) {
    if (!lf) {
        return max_base_br_range;
    }
    return plane == 0 ? lf_num_base_levels + coeff_base_range + 1 : lf_num_base_levels + 1;
}

// Spec `useTcq`.
[[nodiscard]] bool uses_tcq(CoeffBlock const& block);

// A level split into what `coeff_base` and `coeff_br` carry (spec `Level`) and the escape
// `read_quant` adds. `level_cap` is the spec's `maxLevel`. With TCQ the escape counts in steps
// of 2 and starts one below `level_cap`, so the coded part keeps the parity of the level.
struct SplitLevel {
    int coded;
    int escape; // -1 when there is none
};

[[nodiscard]] constexpr SplitLevel split_level(
    int const level,
    int const level_cap,
    bool const tcq
) NY_PRE(level >= 0) {
    int const start = level_cap - static_cast<int>(tcq);
    if (level < start) {
        return {.coded = level, .escape = -1};
    }
    int const over = level - start;
    if (tcq) {
        return {.coded = start + (over & 1), .escape = over >> 1};
    }
    return {.coded = start, .escape = over};
}

// The Golomb-Rice parameters of an escape predicted from `pred_level` (spec 5.20.7.28): `m`
// low bits after a unary prefix shorter than `c_max`, else Exp-Golomb of order `m + 1`.
struct EscapeParams {
    int m;
    int c_max;
};

[[nodiscard]] constexpr EscapeParams escape_params(int const pred_level) NY_PRE(pred_level >= 0) {
    // m = Clip3(1, 6, GetMsb(predLevel)); GetMsb(0) clips to 1 as well.
    int const m = std::clamp(std::bit_width(static_cast<unsigned>(pred_level)) - 1, 1, 6);
    return {.m = m, .c_max = std::min(m + 4, 6)};
}

// One past the last non-zero coefficient in scan order, and the first non-zero one.
struct NonZeroRange {
    int first;
    int end;
};

[[nodiscard]] NonZeroRange non_zero_range(
    std::span<int32_t const> coeffs,
    std::span<int16_t const> scan
) NY_PRE(scan.size() >= coeffs.size());

// The same range from both directions of the scan: the block is read in raster order, where the
// zeros of most of it are skipped by groups, and only the coefficients that are not zero look up
// their place in the scan.
[[nodiscard]] NonZeroRange non_zero_range(
    std::span<int32_t const> coeffs,
    ScanOrder const& scan
) NY_PRE(scan.iscan.size() >= coeffs.size());

// Spec `parityHiding` and the `isHidden` it leads to: at least PHTHRESH non-zero coefficients
// after the DC in scan order. `sum_parity` is the spec's `sumAbs1`.
struct HiddenParity {
    bool is_hidden;
    int sum_parity;
};

[[nodiscard]] HiddenParity hidden_parity(
    CoeffBlock const& block,
    std::span<int16_t const> scan,
    int eob
) NY_PRE(eob >= 0 && std::cmp_less_equal(eob, block.coeffs.size()));

// True when `block` is something the coefficients syntax can carry; the writers require it.
[[nodiscard]] bool is_codable(CoeffBlock const& block);

// The end of block value the syntax codes, which the transform type syntax also reads (spec
// `eob` after the end of block syntax): 0 for an all-zero block, else one past the last
// non-zero coefficient in scan order, or for forward skip coding the number of scan positions
// from the first non-zero coefficient to the end.
[[nodiscard]] int coded_eob(CoeffBlock const& block) NY_PRE(is_codable(block));

// `Encoder` is `RangeEncoder`, or `CostCounter` (rate_estimator.hpp) to cost the syntax
// without coding it; the .cpp instantiates both. The writers take the block's end of block,
// `coded_eob(block)`, from the caller, who mostly knows it: finding it reads every level.
// Writes `all_zero` and, when the block has coefficients, the end of block. When `eob` is not
// 0 the caller writes the transform type syntax next and then calls `write_coeff_levels`.
template<class Encoder>
void write_all_zero_and_eob(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    int eob
) NY_PRE(is_codable(block) && eob == coded_eob(block));

// Writes the levels, signs and escapes of a block with coefficients and returns the context
// byte to store above and left of it: `min(sum of levels, 7)` plus the DC sign (see
// `with_dc_sign`).
//
// Parity hiding (spec `isHidden`): the DC level is coded as `level >> 1`, and the decoder takes
// the parity from the other levels, so `|coeffs[0]| & 1` must equal the parity of the sum of
// `min(level, 6)` over the other non-zero coefficients.
template<class Encoder>
[[nodiscard]] uint8_t write_coeff_levels(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    int eob
) NY_PRE(is_codable(block) && eob > 0 && eob == coded_eob(block));

// The whole coefficients syntax of one transform block whose end of block is `eob`.
// `write_tx_type(eob)` is called between the end of block and the levels when the block has
// coefficients, and must write the transform type syntax that goes there (or nothing).
// Returns the context byte, 0 for an all-zero block.
template<class Encoder, std::invocable<int> WriteTxType>
[[nodiscard]] uint8_t write_coefficients(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    int const eob,
    WriteTxType&& write_tx_type
) NY_PRE(is_codable(block) && eob == coded_eob(block)) {
    write_all_zero_and_eob(enc, fc, block, eob);
    if (eob == 0) {
        return 0;
    }
    std::forward<WriteTxType>(write_tx_type)(eob);
    return write_coeff_levels(enc, fc, block, eob);
}

// The same for a caller that does not know the end of block.
template<class Encoder, std::invocable<int> WriteTxType>
[[nodiscard]] uint8_t write_coefficients(
    Encoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    WriteTxType&& write_tx_type
) NY_PRE(is_codable(block)) {
    return write_coefficients(
        enc,
        fc,
        block,
        coded_eob(block),
        std::forward<WriteTxType>(write_tx_type)
    );
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
