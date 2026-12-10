// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (av2_fwd_stxfm), av2/common/idct.c
// (av2_inv_stxfm), av2/encoder/bitstream.c (write_sec_tx_set), av2/decoder/decodemv.c
// (read_secondary_tx_set)

#include "Transform/secondary_block.hpp"

#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Transform/secondary.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// Kernel sets of ADST_ADST blocks follow the DCT_DCT ones (spec `kernel += 7`).
constexpr int adst_set_offset = ist_set_size;

[[nodiscard]] int set_base(TxType const tx_type) {
    return tx_type == TxType::AdstAdst ? adst_set_offset : 0;
}

// AVM st_size_class: the kernel shape of a block.
[[nodiscard]] int size_class(TxSize const size, TxType const tx_type) {
    int const w = coded_tx_width(size);
    int const h = coded_tx_height(size);
    bool const dct = tx_type == TxType::DctDct;
    if (w == 8 && h == 8 && dct) {
        return stx_size_8x8_dct;
    }
    if (w >= 8 && h >= 8) {
        return dct ? stx_size_large_dct : stx_size_adst;
    }
    return stx_size_4x4;
}

// AV2 spec 7.15.3, the raster position (in the coded size) of IST coefficient `i`: Stx_Scan_Order
// (AVM's 4- and 8-wide stx_scan_orders rows), through Stx_Scan_Map (AVM coeff8x8_mapping) for
// the 8x8 kernels, and transposed for the horizontal-like modes.
[[nodiscard]] size_t stx_position(SecondaryTxBlock const& block, int const cls, int const i) {
    bool const large = cls != stx_size_4x4;
    int pos = 0;
    if (large) {
        size_t const map_row = extent(block.kernel_set, stx_kernels_per_set)
                               + static_cast<size_t>(block.sec_tx_type - 1);
        int const mapped = coeff8x8_mapping
            [extent(static_cast<int>(map_row), ist_8x8_width) + static_cast<size_t>(i)];
        pos = stx_scan_orders_8x8[ist_8x8_width_max + static_cast<size_t>(mapped)];
    } else {
        pos = stx_scan_orders_4x4[static_cast<size_t>(i)];
    }
    auto const scan_width = static_cast<size_t>(large ? 8 : 4);
    size_t const x = static_cast<size_t>(pos) % scan_width;
    size_t const y = static_cast<size_t>(pos) / scan_width;
    auto const w = static_cast<size_t>(coded_tx_width(block.tx_size));
    if (stx_transposed(block)) {
        return (x * w) + y;
    }
    return (y * w) + x;
}

} // namespace

// AV2 spec 7.15.3
int stx_kernel_set(
    TxSize const size,
    TxType const tx_type,
    bool const is_inter,
    PredictionMode const intra_mode,
    int const most_probable_stx_set
) {
    if (is_inter) {
        return set_base(tx_type);
    }
    auto const coded = static_cast<size_t>(most_probable_stx_set);
    size_t const mode = to_index(intra_mode);
    int kernel = 0;
    if (uses_reduced_stx_sets(size, tx_type)) {
        kernel = inv_most_probable_stx_mapping_adst_adst
            [extent(static_cast<int>(mode), ist_reduced_set_size) + coded];
    } else {
        kernel =
            inv_most_probable_stx_mapping[extent(static_cast<int>(mode), ist_set_size) + coded];
    }
    return kernel + set_base(tx_type);
}

int most_probable_stx_set(
    TxSize const size,
    TxType const tx_type,
    PredictionMode const intra_mode,
    int const kernel_set
) {
    auto const set = static_cast<size_t>(kernel_set - set_base(tx_type));
    size_t const mode = to_index(intra_mode);
    if (uses_reduced_stx_sets(size, tx_type)) {
        return most_probable_stx_mapping_adst_adst
            [extent(static_cast<int>(mode), ist_reduced_set_size) + set];
    }
    return most_probable_stx_mapping[extent(static_cast<int>(mode), ist_set_size) + set];
}

bool is_valid(SecondaryTxBlock const& block) {
    if (!is_valid(block.tx_size) || !has_secondary_tx(block.tx_type)) {
        return false;
    }
    if (block.sec_tx_type < 1 || block.sec_tx_type > max_sec_tx_type) {
        return false;
    }
    if (block.bit_depth != BitDepth::Eight && block.bit_depth != BitDepth::Ten
        && block.bit_depth != BitDepth::Twelve) {
        return false;
    }
    int const base = set_base(block.tx_type);
    if (block.is_inter) {
        return block.tx_type == TxType::DctDct && block.kernel_set == base;
    }
    return to_index(block.intra_mode) < to_index(PredictionMode::Paeth) && block.kernel_set >= base
           && block.kernel_set < base + stx_set_choices(block.tx_size, block.tx_type);
}

bool stx_transposed(SecondaryTxBlock const& block) {
    if (block.is_inter) {
        return false;
    }
    using enum PredictionMode;
    PredictionMode const mode = block.intra_mode;
    return mode == H || mode == D157 || mode == D67 || mode == SmoothH;
}

int stx_coded_count(TxSize const size, TxType const tx_type) {
    return stx_output_count(size_class(size, tx_type));
}

namespace {

// The secondary transform of the primary coefficients `coeffs` into `out`, whose first
// `stx_output_count` entries it sets; returns their energy (see `forward_secondary_block`).
int64_t secondary_outputs(
    std::span<int const> const coeffs,
    SecondaryTxBlock const& block,
    std::array<int, ist_8x8_width_max>& out,
    SecondaryKernels const& kernels
) {
    int const cls = size_class(block.tx_size, block.tx_type);
    int const inputs = stx_input_count(cls);
    std::array<int, ist_8x8_width_max> in{};
    for (int i = 0; i < inputs; ++i) {
        in[static_cast<size_t>(i)] = coeffs[stx_position(block, cls, i)];
    }
    kernels.forward(in, out, block.kernel_set, block.sec_tx_type - 1, cls, block.bit_depth);

    // AVM sec_tx_sse: the energy of the outputs, scaled to 8 bits and to the primary
    // transform's coefficient scale (MAX_TX_SCALE is 1).
    uint64_t energy = 0;
    for (int i = 0; i < stx_output_count(cls); ++i) {
        int64_t const v = out[static_cast<size_t>(i)];
        energy += static_cast<uint64_t>(v * v);
    }
    int const bd_shift = 2 * (bit_count(block.bit_depth) - 8);
    uint64_t const rounding = bd_shift > 0 ? uint64_t{1} << static_cast<unsigned>(bd_shift - 1) : 0;
    energy = (energy + rounding) >> static_cast<unsigned>(bd_shift);
    int const tx_shift = (1 - tx_scale(block.tx_size)) * 2;
    if (tx_shift < 0) {
        energy <<= static_cast<unsigned>(-tx_shift);
    } else {
        energy >>= static_cast<unsigned>(tx_shift);
    }
    return static_cast<int64_t>(energy);
}

} // namespace

int64_t forward_secondary_block(
    std::span<int> const coeffs,
    SecondaryTxBlock const& block,
    std::span<int16_t const> const scan,
    SecondaryKernels const& kernels
) {
    std::array<int, ist_8x8_width_max> out{};
    int64_t const energy = secondary_outputs(coeffs, block, out, kernels);
    std::ranges::fill(coeffs.first(stx_block_area(block.tx_size)), 0);
    int const outputs = stx_coded_count(block.tx_size, block.tx_type);
    for (int i = 0; i < outputs; ++i) {
        coeffs[static_cast<size_t>(scan[static_cast<size_t>(i)])] = out[static_cast<size_t>(i)];
    }
    return energy;
}

int64_t forward_secondary_block(
    std::span<int const> const primary,
    std::span<int> const secondary,
    SecondaryTxBlock const& block,
    std::span<int16_t const> const scan,
    SecondaryKernels const& kernels
) {
    std::array<int, ist_8x8_width_max> out{};
    int64_t const energy = secondary_outputs(primary, block, out, kernels);
    int const outputs = stx_coded_count(block.tx_size, block.tx_type);
    for (int i = 0; i < outputs; ++i) {
        secondary[static_cast<size_t>(scan[static_cast<size_t>(i)])] = out[static_cast<size_t>(i)];
    }
    return energy;
}

// AV2 spec 7.15.3
void inverse_secondary_block(
    std::span<int> const coeffs,
    SecondaryTxBlock const& block,
    std::span<int16_t const> const scan,
    SecondaryKernels const& kernels
) {
    int const cls = size_class(block.tx_size, block.tx_type);
    int const n = stx_output_count(cls);
    std::array<int, ist_8x8_height> coefs{};
    for (int i = 0; i < n; ++i) {
        auto const pos = static_cast<size_t>(scan[static_cast<size_t>(i)]);
        coefs[static_cast<size_t>(i)] = coeffs[pos];
        coeffs[pos] = 0;
    }
    std::array<int, ist_8x8_width> out{};
    kernels.inverse(coefs, out, block.kernel_set, block.sec_tx_type - 1, cls, block.bit_depth);
    for (int i = 0; i < stx_input_count(cls); ++i) {
        coeffs[stx_position(block, cls, i)] = out[static_cast<size_t>(i)];
    }
}

} // namespace nyav2
