// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (fwd_txfm_c, av2_lossless_fwd_idtx_c,
// av2_fwht4x4_c)

#pragma once

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Transform/forward_1d.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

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

// The 1D kernel family AVM's `fwd_txfm_c` uses for a 1D transform type.
[[nodiscard]] constexpr Kernel1d kernel_of(TxType1d const type) {
    switch (type) {
    case TxType1d::Dct1d:
        return Kernel1d::Dct2;
    case TxType1d::Adst1d:
        return Kernel1d::Adst;
    case TxType1d::Flipadst1d:
        return Kernel1d::Fdst;
    case TxType1d::Idtx1d:
        return Kernel1d::Idtx;
    case TxType1d::Ddt1d:
        return Kernel1d::Ddtx;
    }
    return Kernel1d::Dct2;
}

// AVM: REPLACE_ADST4, REPLACE_ADST8, REPLACE_ADST16.
[[nodiscard]] constexpr bool replaces_adst_with_ddt(int const length) {
    return length == 8 || length == 16;
}

// Kernel for one direction of `length` samples: `use_ddt` swaps ADST and FLIPADST for the
// data-driven kernels where AVM does.
[[nodiscard]] constexpr Kernel1d forward_direction_kernel(
    TxType1d const type,
    int const length,
    bool const use_ddt
) {
    Kernel1d const kernel = kernel_of(type);
    if (!use_ddt || !replaces_adst_with_ddt(length)) {
        return kernel;
    }
    if (kernel == Kernel1d::Adst) {
        return Kernel1d::Ddtx;
    }
    if (kernel == Kernel1d::Fdst) {
        return Kernel1d::Fddt;
    }
    return kernel;
}

// AVM: fwd_tx_shift[tx_size][0] and [1], the rounding shifts of the column and the row pass,
// indexed by TxSize.
// clang-format off
inline constexpr std::array<int, tx_size_count> forward_column_shifts{
    1, 2, 2, 3, 3, 1, 1, 1, 2, 2, 3, 3, 3, 1, 1, 1, 3, 2, 3, 1, 1, 2, 4, 1, 1,
};

inline constexpr std::array<int, tx_size_count> forward_row_shifts{
    10, 10, 11, 12, 14, 11, 11, 12, 11, 13, 12, 14, 14, 11, 11, 12, 10, 13, 12, 12, 12, 13, 11, 12, 12,
};
// clang-format on

// True when the 1D kernels `tx_type` selects exist for the width and height of `tx_size`.
// The kernels AVM has: DCT2 up to 64, IDTX up to 32, the rest up to 16.
[[nodiscard]] constexpr bool forward_transform_supported(TxSize tx_size, TxType tx_type) {
    if (!is_valid(tx_size) || !is_valid(tx_type)) {
        return false;
    }
    return forward_kernel_supports_size(kernel_of(horizontal_kernel(tx_type)), tx_width(tx_size))
           && forward_kernel_supports_size(kernel_of(vertical_kernel(tx_type)), tx_height(tx_size));
}

// True when `forward_transform_2d` accepts these arguments: valid enums, a residual view of
// the transform's size, an output buffer that holds the coded block, and, unless lossless,
// kernels that exist for the size and type and, at 12 bits, no side of 64 (the passes would
// overflow `int`). A lossless call needs a 4x4 DCT_DCT transform.
//
// This is O(1). Every residual must also lie in [-max_sample(depth), max_sample(depth)]; that
// is a property of the data the caller produced (original minus prediction), and the oracle
// test checks it.
[[nodiscard]] constexpr bool forward_transform_args_valid(
    ConstResidualView residual,
    size_t coeffs_length,
    ForwardTransformParams const& params
) {
    if (!is_valid(params.tx_size) || !is_valid(params.tx_type)) {
        return false;
    }
    TxSize const size = params.tx_size;
    bool const shape_ok = residual.width == tx_width(size) && residual.height == tx_height(size)
                          && coeffs_length >= static_cast<size_t>(coded_tx_width(size))
                                                  * static_cast<size_t>(coded_tx_height(size));
    bool const type_ok = params.lossless ? size == TxSize::Tx4x4 && params.tx_type == TxType::DctDct
                                         : forward_transform_supported(size, params.tx_type);
    // At 12 bits a 64-point pass overflows `int` for residuals near the range limit, in AVM too
    // (Docs/avm-spec-divergences.md). The spec has no 12-bit stream, so we do not define it.
    bool const no_overflow = params.lossless || params.bit_depth != BitDepth::Twelve
                             || (tx_width(size) < 64 && tx_height(size) < 64);
    return shape_ok && type_ok && no_overflow;
}

// Upstream: fwd_txfm_c. Transforms the residual (columns first, then rows) into
// `coded_tx_width` x `coded_tx_height` coefficients, row-major with a row stride
// of `coded_tx_width`. Entries of `coeffs` beyond that block are not written. The
// 1/sqrt(2) scaling of 2:1 rectangular sizes is applied. In the lossless case the output is
// the 16 values of `forward_wht4x4`.
//
// The residual view has the width and height of the transform, and every residual is within
// the bit depth's range (see `forward_transform_args_valid`). `coeffs` is an output
// buffer: AVM asks for the transform area, this needs only the coded block.
void forward_transform_2d(
    ConstResidualView residual,
    std::span<Coeff> coeffs,
    ForwardTransformParams const& params
) NY_PRE(forward_transform_args_valid(residual, coeffs.size(), params));

// `forward_transform_args_valid`, compiled with the scalar kernel. A variant's precondition
// calls this one: the predicate indexes the tables of Common/tx_size.hpp, and inlined into an
// AVX2 file it would emit a copy of them into that level's library.
[[nodiscard]] bool forward_transform_args_hold(
    ConstResidualView residual,
    size_t coeffs_length,
    ForwardTransformParams const& params
);

// The AVX2 variant (forward_avx2.cpp): the same contract and output at every transform size
// and type, 8 to 12 bits. A lossless call runs the scalar Walsh-Hadamard transform.
namespace avx2 {

void forward_transform_2d(
    ConstResidualView residual,
    std::span<Coeff> coeffs,
    ForwardTransformParams const& params
) NY_PRE(forward_transform_args_hold(residual, coeffs.size(), params));

} // namespace avx2

// The AVX-512 variant (forward_avx512.cpp): the same contract and output. Blocks with a side
// of 4, and 8 by 8, run the AVX2 variant.
namespace avx512 {

void forward_transform_2d(
    ConstResidualView residual,
    std::span<Coeff> coeffs,
    ForwardTransformParams const& params
) NY_PRE(forward_transform_args_hold(residual, coeffs.size(), params));

} // namespace avx512

// Upstream: av2_highbd_fwht4x4_c. Reversible 4x4 Walsh-Hadamard transform, 16 outputs
// scaled by 8, row-major.
void forward_wht4x4(ConstResidualView residual, std::span<Coeff> coeffs) NY_PRE(
    residual.width == 4 && residual.height == 4
) NY_PRE(coeffs.size() >= 16);

// Upstream: av2_lossless_fwd_idtx_c. Identity transform for lossless coding: every residual
// scaled by 2^(3 - scale) with scale 0, 1 or 2 for areas up to 256, 1024 or more.
// `coeffs` has the transform area, row-major.
void forward_lossless_idtx(ConstResidualView residual, std::span<Coeff> coeffs, TxSize tx_size) NY_PRE(is_valid(tx_size)) NY_PRE(
    residual.width == tx_width(tx_size)
) NY_PRE(residual.height == tx_height(tx_size)) NY_PRE(coeffs.size() >= static_cast<size_t>(tx_area(tx_size)));

} // namespace nyav2
