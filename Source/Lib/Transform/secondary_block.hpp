// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (av2_fwd_stxfm), av2/common/idct.c
// (av2_inv_stxfm), av2/encoder/bitstream.c (write_sec_tx_set), av2/decoder/decodemv.c
// (read_secondary_tx_set)

#pragma once

#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Transform/secondary.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// The secondary transform (IST) of one luma transform block: which kernel set a block uses,
// where its coefficients sit, and the transform itself on top of the kernels of
// `secondary.hpp`. AV2 spec 7.15.3.

namespace nyav2 {

inline constexpr int max_sec_tx_type = 3; // kernels per set; spec `sec_tx_type` is 1 to 3

// True when the secondary transform can follow primary type `tx_type` (spec 5.20.8.2).
[[nodiscard]] constexpr bool has_secondary_tx(TxType const tx_type) {
    return tx_type == TxType::DctDct || tx_type == TxType::AdstAdst;
}

// True when an intra block of this size and type codes `most_probable_stx_set` against the 4
// entry ADST_ADST table (8x8 and larger ADST_ADST) rather than the 7 entry table.
[[nodiscard]] constexpr bool uses_reduced_stx_sets(TxSize const size, TxType const tx_type) {
    return tx_type == TxType::AdstAdst && tx_width(size) >= 8 && tx_height(size) >= 8;
}

// Number of `most_probable_stx_set` values (and kernel sets) an intra block can use.
[[nodiscard]] constexpr int stx_set_choices(TxSize const size, TxType const tx_type) {
    return uses_reduced_stx_sets(size, tx_type) ? 4 : 7;
}

// AV2 spec 7.15.3, `kernel`: the kernel set of a block. Inter blocks use set 0; intra blocks map
// the coded `most_probable_stx_set` through the mode's Inv_Most_Probable_Stx_Mapping row, and
// ADST_ADST sets follow the 7 DCT_DCT sets. `intra_mode` is spec `mode`, the luma mode after
// wide_angle_mapping. AVM: read_secondary_tx_set.
[[nodiscard]] int
stx_kernel_set(TxSize size, TxType tx_type, bool is_inter, PredictionMode intra_mode, int most_probable_stx_set) NY_PRE(is_valid(size)) NY_PRE(has_secondary_tx(tx_type)) NY_PRE(
    is_inter || to_index(intra_mode) < to_index(PredictionMode::Paeth)
) NY_PRE(is_inter ? most_probable_stx_set == 0 : most_probable_stx_set >= 0) NY_PRE(most_probable_stx_set < stx_set_choices(size, tx_type));

// The inverse for an intra block: the `most_probable_stx_set` that codes `kernel_set`. AVM:
// write_sec_tx_set.
[[nodiscard]] int
most_probable_stx_set(TxSize size, TxType tx_type, PredictionMode intra_mode, int kernel_set) NY_PRE(is_valid(size)) NY_PRE(has_secondary_tx(tx_type)) NY_PRE(
    to_index(intra_mode) < to_index(PredictionMode::Paeth)
) NY_PRE(kernel_set >= (tx_type == TxType::AdstAdst ? 7 : 0)) NY_PRE(kernel_set < (tx_type == TxType::AdstAdst ? 7 : 0) + stx_set_choices(size, tx_type));

// What the secondary transform of a block reads. AVM: the TxfmParam fields of av2_fwd_stxfm.
struct SecondaryTxBlock {
    TxSize tx_size = TxSize::Tx4x4;
    TxType tx_type = TxType::DctDct; // primary type
    int sec_tx_type = 1; // spec `sec_tx_type`, the kernel inside the set
    int kernel_set = 0; // spec `kernel` (see `stx_kernel_set`)
    bool is_inter = false;
    // Intra blocks: the luma mode after wide_angle_mapping. It picks the transposed layout.
    PredictionMode intra_mode = PredictionMode::Dc;
    BitDepth bit_depth = BitDepth::Ten;
};

[[nodiscard]] bool is_valid(SecondaryTxBlock const& block);

// Number of coefficients of the coded size (a 64 sample side counts as 32).
[[nodiscard]] constexpr size_t stx_block_area(TxSize const size) NY_PRE(is_valid(size)) {
    return static_cast<size_t>(coded_tx_width(size)) * static_cast<size_t>(coded_tx_height(size));
}

// True when the block's coefficients are placed transposed (spec `transpose`).
[[nodiscard]] bool stx_transposed(SecondaryTxBlock const& block) NY_PRE(is_valid(block));

// Number of coefficients, in primary scan order, the secondary transform produces (spec `n`,
// also the largest end of block that codes `sec_tx_type`).
[[nodiscard]] int stx_coded_count(TxSize size, TxType tx_type) NY_PRE(is_valid(size)) NY_PRE(
    has_secondary_tx(tx_type)
);

// Forward secondary transform in place. `coeffs` holds the primary transform output in raster
// order of the coded size (`coded_tx_width` x `coded_tx_height`); `scan` is the coefficient
// scan of the block (`scan_order(tx_size, tx_type).scan`). Afterwards the first
// `stx_coded_count` scan positions hold the secondary coefficients and every other
// coefficient is 0. Returns the energy of the secondary coefficients, scaled like the
// primary transform's (AVM `sec_tx_sse`). AVM: av2_fwd_stxfm.
int64_t
forward_secondary_block(std::span<int> coeffs, SecondaryTxBlock const& block, std::span<int16_t const> scan, SecondaryKernels const& kernels = {}) NY_PRE(is_valid(block)) NY_PRE(
    coeffs.size() >= stx_block_area(block.tx_size)
) NY_PRE(scan.size() >= stx_block_area(block.tx_size));

// The same out of place: reads `primary`, writes only the first `stx_coded_count` scan
// positions of `secondary`, so a caller that keeps the rest of `secondary` zero (and clears
// those positions again) never rewrites the whole block.
int64_t forward_secondary_block(
    std::span<int const> primary,
    std::span<int> secondary,
    SecondaryTxBlock const& block,
    std::span<int16_t const> scan,
    SecondaryKernels const& kernels = {}
) NY_PRE(is_valid(block)) NY_PRE(
    primary.size() >= stx_block_area(block.tx_size)
) NY_PRE(secondary.size() >= stx_block_area(block.tx_size)) NY_PRE(scan.size() >= stx_block_area(block.tx_size));

// AV2 spec 7.15.3: inverse secondary transform in place, on dequantized coefficients whose end
// of block is at most `stx_coded_count`. AVM: av2_inv_stxfm.
void inverse_secondary_block(std::span<int> coeffs, SecondaryTxBlock const& block, std::span<int16_t const> scan, SecondaryKernels const& kernels = {}) NY_PRE(is_valid(block)) NY_PRE(
    coeffs.size() >= stx_block_area(block.tx_size)
) NY_PRE(scan.size() >= stx_block_area(block.tx_size));

} // namespace nyav2
