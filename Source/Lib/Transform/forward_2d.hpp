// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (fwd_txfm_c, av2_lossless_fwd_idtx_c,
// av2_fwht4x4_c)

#pragma once

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Prediction residual, original minus prediction. AVM stores it as int16 at every bit
// depth; a residual lies in [-max_sample, max_sample].
using ConstResidualView = BasicPlaneView<int16_t const>;

// The `TxfmParam` fields `fwd_txfm_c` reads, plus the bit depth that bounds the residual.
struct ForwardTransformParams {
    TxSize tx_size;
    TxType tx_type;
    BitDepth bit_depth;
    // Selects the 4x4 Walsh-Hadamard transform; `tx_size` must be 4x4 and `tx_type` DCT_DCT.
    bool lossless;
    // Replace ADST and FLIPADST by the data-driven DDTX and FDDT in directions of 8 or 16
    // samples.
    bool use_ddt;
};

// True when every residual lies in [-max_sample(depth), max_sample(depth)].
[[nodiscard]] bool residual_in_range(ConstResidualView residual, BitDepth depth);

// True when the 1D kernels `tx_type` selects exist for the width and height of `tx_size`.
// The kernels AVM has: DCT2 up to 64, IDTX up to 32, the rest up to 16.
[[nodiscard]] bool forward_transform_supported(TxSize tx_size, TxType tx_type);

// Dimensions of the coded coefficient block: the transform size capped at 32 on each side.
// Coefficients beyond a 32 sample side are zero and are not stored.
[[nodiscard]] constexpr int forward_coeff_width(TxSize const tx_size) NY_PRE(is_valid(tx_size)) {
    return tx_width(tx_size) < 32 ? tx_width(tx_size) : 32;
}

[[nodiscard]] constexpr int forward_coeff_height(TxSize const tx_size) NY_PRE(is_valid(tx_size)) {
    return tx_height(tx_size) < 32 ? tx_height(tx_size) : 32;
}

// True when `forward_transform_2d` accepts these arguments: valid enums, a residual view of
// the transform's size within the bit depth's range, an output buffer that holds the coded
// block, and, unless lossless, kernels that exist for the size and type. A lossless call needs
// a 4x4 DCT_DCT transform.
[[nodiscard]] bool forward_transform_args_valid(
    ConstResidualView residual,
    size_t coeffs_length,
    ForwardTransformParams const& params
);

// Upstream: fwd_txfm_c. Transforms the residual (columns first, then rows) into
// `forward_coeff_width` x `forward_coeff_height` coefficients, row-major with a row stride
// of `forward_coeff_width`. Entries of `coeffs` beyond that block are not written. The
// 1/sqrt(2) scaling of 2:1 rectangular sizes is applied. In the lossless case the output is
// the 16 values of `forward_wht4x4`.
//
// The residual view has the width and height of the transform. `coeffs` is an output
// buffer: AVM asks for the transform area, this needs only the coded block.
void forward_transform_2d(
    ConstResidualView residual,
    std::span<int> coeffs,
    ForwardTransformParams const& params
) NY_PRE(forward_transform_args_valid(residual, coeffs.size(), params));

// Upstream: av2_highbd_fwht4x4_c. Reversible 4x4 Walsh-Hadamard transform, 16 outputs
// scaled by 8, row-major.
void forward_wht4x4(ConstResidualView residual, std::span<int> coeffs) NY_PRE(
    residual.width == 4 && residual.height == 4
) NY_PRE(coeffs.size() >= 16);

// Upstream: av2_lossless_fwd_idtx_c. Identity transform for lossless coding: every residual
// scaled by 2^(3 - scale) with scale 0, 1 or 2 for areas up to 256, 1024 or more.
// `coeffs` has the transform area, row-major.
void forward_lossless_idtx(ConstResidualView residual, std::span<int> coeffs, TxSize tx_size) NY_PRE(is_valid(tx_size)) NY_PRE(
    residual.width == tx_width(tx_size)
) NY_PRE(residual.height == tx_height(tx_size)) NY_PRE(coeffs.size() >= static_cast<size_t>(tx_area(tx_size)));

} // namespace nyav2
