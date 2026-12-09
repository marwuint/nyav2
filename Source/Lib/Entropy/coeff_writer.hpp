// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/encodetxb.c

#pragma once

#include "Common/block_size.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/txb_context.hpp"
#include "Globals/contracts.hpp"

#include <concepts>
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

// True when `block` is something the coefficients syntax can carry; the writers require it.
[[nodiscard]] bool is_codable(CoeffBlock const& block);

// The end of block value the syntax codes, which the transform type syntax also reads (spec
// `eob` after the end of block syntax): 0 for an all-zero block, else one past the last
// non-zero coefficient in scan order, or for forward skip coding the number of scan positions
// from the first non-zero coefficient to the end.
[[nodiscard]] int coded_eob(CoeffBlock const& block) NY_PRE(is_codable(block));

// Writes `all_zero` and, when the block has coefficients, the end of block. Returns
// `coded_eob(block)`; when it is not 0 the caller writes the transform type syntax next and
// then calls `write_coeff_levels`.
[[nodiscard]] int write_all_zero_and_eob(
    RangeEncoder& enc,
    FrameContext& fc,
    CoeffBlock const& block
) NY_PRE(is_codable(block));

// Writes the levels, signs and escapes of a block with coefficients and returns the context
// byte to store above and left of it: `min(sum of levels, 7)` plus the DC sign (see
// `with_dc_sign`).
//
// Parity hiding (spec `isHidden`): the DC level is coded as `level >> 1`, and the decoder takes
// the parity from the other levels, so `|coeffs[0]| & 1` must equal the parity of the sum of
// `min(level, 6)` over the other non-zero coefficients.
[[nodiscard]] uint8_t write_coeff_levels(
    RangeEncoder& enc,
    FrameContext& fc,
    CoeffBlock const& block
) NY_PRE(is_codable(block) && coded_eob(block) > 0);

// The whole coefficients syntax of one transform block. `write_tx_type(eob)` is called with
// `coded_eob(block)` between the end of block and the levels when the block has coefficients,
// and must write the transform type syntax that goes there (or nothing). Returns the context
// byte, 0 for an all-zero block.
template<std::invocable<int> WriteTxType>
[[nodiscard]] uint8_t write_coefficients(
    RangeEncoder& enc,
    FrameContext& fc,
    CoeffBlock const& block,
    WriteTxType&& write_tx_type
) NY_PRE(is_codable(block)) {
    int const eob = write_all_zero_and_eob(enc, fc, block);
    if (eob == 0) {
        return 0;
    }
    std::forward<WriteTxType>(write_tx_type)(eob);
    return write_coeff_levels(enc, fc, block);
}

} // namespace nyav2
