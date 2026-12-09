// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (fwd_txfm_c, av2_lossless_fwd_idtx_c,
// av2_fwht4x4_c)

#include "Transform/forward_2d.hpp"

#include "Transform/forward_1d.hpp"
#include "Transform/inverse_1d.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// AVM: MAX_TX_SQUARE.
constexpr size_t max_tx_area = size_t{64} * 64;
// AVM: NewSqrt2 (2^12 * sqrt(2)) and NewSqrt2Bits, with the rounding term 1 << (bits - 1).
constexpr int64_t sqrt2_scale = 5793;
constexpr int64_t sqrt2_rounding = 2048;
constexpr int sqrt2_bits = 12;
// AVM: UNIT_QUANT_FACTOR.
constexpr int wht_unit_quant_factor = 8;
// Transform sides above this are coded with 32 coefficients.
constexpr int max_coded_side = 32;

// AVM: REPLACE_ADST4, REPLACE_ADST8, REPLACE_ADST16.
[[nodiscard]] constexpr bool replaces_adst_with_ddt(int const length) {
    return length == 8 || length == 16;
}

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

// Kernel for one direction of `length` samples: `use_ddt` swaps ADST and FLIPADST for the
// data-driven kernels where AVM does.
[[nodiscard]] constexpr Kernel1d direction_kernel(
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

// AVM: fwd_tx_shift[tx_size][0] and [1], the rounding shifts of the column and the row pass.
// clang-format off
constexpr std::array<int, tx_size_count> column_shifts{
    1, 2, 2, 3, 3, 1, 1, 1, 2, 2, 3, 3, 3, 1, 1, 1, 3, 2, 3, 1, 1, 2, 4, 1, 1,
};

constexpr std::array<int, tx_size_count> row_shifts{
    10, 10, 11, 12, 14, 11, 11, 12, 11, 13, 12, 14, 14, 11, 11, 12, 10, 13, 12, 12, 12, 13, 11, 12, 12,
};
// clang-format on

// The 3 - av2_get_tx_scale shift of the lossless identity transform, as the multiplier
// 1 << (3 - scale) indexed by av2_get_tx_scale.
constexpr std::array<int, 3> lossless_idtx_multiplier = {8, 4, 2};

// Arithmetic right shift by one (floor division by two), as upstream.
[[nodiscard]] int64_t half(int64_t const value) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    return value >> 1;
}

// 2:1 rectangles (an odd log2 area) carry an extra 1/sqrt(2) factor.
[[nodiscard]] int scale_by_inverse_sqrt2(int const value) {
    // Arithmetic shift of a negative value, as upstream.
    // NOLINTBEGIN(bugprone-signed-bitwise)
    return static_cast<int>(
        ((static_cast<int64_t>(value) * sqrt2_scale) + sqrt2_rounding) >> sqrt2_bits
    );
    // NOLINTEND(bugprone-signed-bitwise)
}

} // namespace

bool residual_in_range(ConstResidualView const residual, BitDepth const depth) {
    int const limit = max_sample(depth);
    for (int y = 0; y < residual.height; ++y) {
        auto const row = residual.row(y);
        bool const in_range = std::ranges::all_of(row, [limit](int16_t const v) {
            return v >= -limit && v <= limit;
        });
        if (!in_range) {
            return false;
        }
    }
    return true;
}

bool forward_transform_supported(TxSize const tx_size, TxType const tx_type) {
    if (!is_valid(tx_size) || !is_valid(tx_type)) {
        return false;
    }
    return forward_kernel_supports_size(kernel_of(horizontal_kernel(tx_type)), tx_width(tx_size))
           && forward_kernel_supports_size(kernel_of(vertical_kernel(tx_type)), tx_height(tx_size));
}

bool forward_transform_args_valid(
    ConstResidualView const residual,
    size_t const coeffs_length,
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
    return shape_ok && type_ok && no_overflow && residual_in_range(residual, params.bit_depth);
}

void forward_transform_2d(
    ConstResidualView const residual,
    std::span<int> const coeffs,
    ForwardTransformParams const& params
) {
    if (params.lossless) {
        forward_wht4x4(residual, coeffs);
        return;
    }

    auto const width = static_cast<size_t>(tx_width(params.tx_size));
    Kernel1d const row_kernel = direction_kernel(
        horizontal_kernel(params.tx_type),
        tx_width(params.tx_size),
        params.use_ddt
    );
    Kernel1d const col_kernel = direction_kernel(
        vertical_kernel(params.tx_type),
        tx_height(params.tx_size),
        params.use_ddt
    );

    // Sides of 64 keep only their first 32 coefficients.
    int const skip_width = std::max(tx_width(params.tx_size) - max_coded_side, 0);
    int const skip_height = std::max(tx_height(params.tx_size) - max_coded_side, 0);

    std::array<int, max_tx_area> block{};
    for (int y = 0; y < residual.height; ++y) {
        auto const row = residual.row(y);
        std::ranges::copy(
            row,
            block.begin() + (static_cast<ptrdiff_t>(y) * tx_width(params.tx_size))
        );
    }

    size_t const size_index = to_index(params.tx_size);

    std::array<int, max_tx_area> columns{};
    forward_transform_1d(
        col_kernel,
        tx_height(params.tx_size),
        block,
        columns,
        {
            .shift = column_shifts[size_index],
            .line = tx_width(params.tx_size),
            .skip_line = 0,
            .zero_line = skip_height,
        }
    );
    std::array<int, max_tx_area> rows{};
    forward_transform_1d(
        row_kernel,
        tx_width(params.tx_size),
        columns,
        rows,
        {
            .shift = row_shifts[size_index],
            .line = tx_height(params.tx_size),
            .skip_line = skip_height,
            .zero_line = skip_width,
        }
    );

    // Re-pack the non-zero coefficients into the first 32x32 indices, applying the
    // 1/sqrt(2) scale of 2:1 rectangles on the way.
    auto const coded_width = static_cast<size_t>(coded_tx_width(params.tx_size));
    auto const coded_height = static_cast<size_t>(coded_tx_height(params.tx_size));
    bool const scale_sqrt2 =
        (tx_width_log2(params.tx_size) + tx_height_log2(params.tx_size)) % 2 != 0;
    for (size_t y = 0; y < coded_height; ++y) {
        for (size_t x = 0; x < coded_width; ++x) {
            int const value = rows[(y * width) + x];
            coeffs[(y * coded_width) + x] = scale_sqrt2 ? scale_by_inverse_sqrt2(value) : value;
        }
    }
}

void forward_wht4x4(ConstResidualView const residual, std::span<int> const coeffs) {
    // Upstream names; the first pass runs down the columns, the second along the rows.
    std::array<int64_t, 16> first{};
    for (int i = 0; i < 4; ++i) {
        auto const column = static_cast<size_t>(i);
        int64_t a1 = residual.row(0)[column];
        int64_t b1 = residual.row(1)[column];
        int64_t c1 = residual.row(2)[column];
        int64_t d1 = residual.row(3)[column];

        a1 += b1;
        d1 = d1 - c1;
        int64_t const e1 = half(a1 - d1);
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= c1;
        d1 += b1;
        first[column] = a1;
        first[4 + column] = c1;
        first[8 + column] = d1;
        first[12 + column] = b1;
    }
    for (size_t i = 0; i < 4; ++i) {
        int64_t a1 = first[(i * 4) + 0];
        int64_t b1 = first[(i * 4) + 1];
        int64_t c1 = first[(i * 4) + 2];
        int64_t d1 = first[(i * 4) + 3];

        a1 += b1;
        d1 -= c1;
        int64_t const e1 = half(a1 - d1);
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= c1;
        d1 += b1;
        coeffs[(i * 4) + 0] = static_cast<int>(a1 * wht_unit_quant_factor);
        coeffs[(i * 4) + 1] = static_cast<int>(c1 * wht_unit_quant_factor);
        coeffs[(i * 4) + 2] = static_cast<int>(d1 * wht_unit_quant_factor);
        coeffs[(i * 4) + 3] = static_cast<int>(b1 * wht_unit_quant_factor);
    }
}

void forward_lossless_idtx(
    ConstResidualView const residual,
    std::span<int> const coeffs,
    TxSize const tx_size
) {
    int const multiplier = lossless_idtx_multiplier[static_cast<size_t>(tx_scale(tx_size))];
    auto const width = static_cast<size_t>(tx_width(tx_size));
    for (int y = 0; y < residual.height; ++y) {
        auto const row = residual.row(y);
        for (size_t x = 0; x < width; ++x) {
            coeffs[(static_cast<size_t>(y) * width) + x] = row[x] * multiplier;
        }
    }
}

} // namespace nyav2
