// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/idct.c (inv_txfm_c, av2_get_tx_scale, av2_lossless_inv_idtx_add*),
// av2/common/av2_inv_txfm2d.c (av2_highbd_iwht4x4_*)

#include "Transform/inverse_2d.hpp"

#include "Transform/inverse_1d.hpp"
#include "Transform/sqrt2.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// AVM: UNIT_QUANT_SHIFT. Lossless coefficients carry three extra bits.
constexpr int unit_quant_shift = 3;
// AVM: MAX_TX_SQUARE, the coded 32x32 coefficient area.
constexpr size_t max_coded_area = 1024;

// AVM: inv_tx_shift. The rounding shift after the row pass and after the column pass,
// indexed by TxSize.
constexpr std::array<int, tx_size_count> first_shift{
    7, 7, 6, 6, 6, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 6, 6, 6, 6,
};

constexpr std::array<int, tx_size_count> second_shift{
    10, 11, 13, 13, 13, 10, 10, 11, 11, 12, 12, 12, 12,
    12, 12, 13, 13, 13, 13, 11, 11, 12, 12, 13, 13,
};

// AVM: REPLACE_ADST4, REPLACE_ADST8, REPLACE_ADST16.
[[nodiscard]] constexpr bool ddt_replaces_adst(int const length) {
    return length == 8 || length == 16;
}

// AVM's tx_type_index for a 1D kernel, after the optional ADST -> DDT replacement.
[[nodiscard]] Kernel1d select_kernel(TxType1d const kernel, int const length, bool const use_ddt) {
    bool const ddt = use_ddt && ddt_replaces_adst(length);
    switch (kernel) {
    case TxType1d::Adst1d:
        return ddt ? Kernel1d::Ddtx : Kernel1d::Adst;
    case TxType1d::Flipadst1d:
        return ddt ? Kernel1d::Fddt : Kernel1d::Fdst;
    case TxType1d::Idtx1d:
        return Kernel1d::Idtx;
    case TxType1d::Dct1d:
    case TxType1d::Ddt1d:
        break;
    }
    return Kernel1d::Dct2;
}

// AVM: round_shift. Adds half the divisor before the arithmetic shift.
[[nodiscard]] int64_t round_shift(int64_t const value, int const bits) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    return (value + (int64_t{1} << (bits - 1))) >> bits;
}

[[nodiscard]] Sample clip_add(Sample const dest, int const residual, BitDepth const depth) {
    return static_cast<Sample>(std::clamp(dest + residual, 0, static_cast<int>(max_sample(depth))));
}

// Residual of one 4x4 block, indexed [row][column].
using Residual4x4 = std::array<std::array<int, 4>, 4>;

// One butterfly of the 4-point inverse Walsh-Hadamard transform on (a, c, d, b), returning
// the four outputs in order.
[[nodiscard]] std::array<int, 4> wht4(int a, int c, int d, int b) {
    a += c;
    d -= b;
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    int const e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    return {a, b, c, d};
}

// Upstream: av2_highbd_iwht4x4_16_*_add_c before the DPCM accumulation.
[[nodiscard]] Residual4x4 wht4x4_residual(std::span<Coeff const> const coeffs) {
    std::array<std::array<int, 4>, 4> rows{};
    for (size_t y = 0; y < 4; ++y) {
        // NOLINTBEGIN(bugprone-signed-bitwise)
        rows[y] = wht4(
            coeffs[(y * 4) + 0] >> unit_quant_shift,
            coeffs[(y * 4) + 1] >> unit_quant_shift,
            coeffs[(y * 4) + 2] >> unit_quant_shift,
            coeffs[(y * 4) + 3] >> unit_quant_shift
        );
        // NOLINTEND(bugprone-signed-bitwise)
    }
    Residual4x4 residual{};
    for (size_t x = 0; x < 4; ++x) {
        std::array<int, 4> const column = wht4(rows[0][x], rows[1][x], rows[2][x], rows[3][x]);
        for (size_t y = 0; y < 4; ++y) {
            residual[y][x] = column[y];
        }
    }
    return residual;
}

void add_residual4x4(
    Residual4x4 residual,
    PlaneView const dest,
    BitDepth const depth,
    DpcmMode const mode
) {
    if (mode == DpcmMode::Vertical) {
        for (size_t y = 1; y < 4; ++y) {
            for (size_t x = 0; x < 4; ++x) {
                residual[y][x] += residual[y - 1][x];
            }
        }
    } else if (mode == DpcmMode::Horizontal) {
        for (size_t y = 0; y < 4; ++y) {
            for (size_t x = 1; x < 4; ++x) {
                residual[y][x] += residual[y][x - 1];
            }
        }
    }
    for (int y = 0; y < 4; ++y) {
        std::span<Sample> const row = dest.row(y);
        for (size_t x = 0; x < 4; ++x) {
            row[x] = clip_add(row[x], residual[static_cast<size_t>(y)][x], depth);
        }
    }
}

} // namespace

void inverse_wht4x4_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    int const eob,
    BitDepth const bit_depth,
    DpcmMode const mode
) {
    if (eob > 1) {
        add_residual4x4(wht4x4_residual(coeffs), dest, bit_depth, mode);
        return;
    }
    // Upstream's `_1` variants read only the DC coefficient. Their arithmetic is the full
    // transform with every other coefficient zero.
    std::array<int, 16> dc_only{};
    dc_only[0] = coeffs[0];
    add_residual4x4(wht4x4_residual(dc_only), dest, bit_depth, mode);
}

void lossless_inverse_idtx_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    TxSize const tx_size,
    BitDepth const bit_depth,
    DpcmMode const mode
) {
    auto const width = static_cast<size_t>(tx_width(tx_size));
    int const scale_bits = 3 - tx_scale(tx_size);
    auto const scaled = [&](size_t const y, size_t const x) {
        // NOLINTNEXTLINE(bugprone-signed-bitwise)
        return coeffs[(y * width) + x] >> scale_bits;
    };
    for (int y = 0; y < dest.height; ++y) {
        std::span<Sample> const row = dest.row(y);
        for (size_t x = 0; x < width; ++x) {
            auto const yy = static_cast<size_t>(y);
            int delay = 0;
            if (mode == DpcmMode::Vertical) {
                for (size_t k = 0; k < yy; ++k) {
                    delay += scaled(k, x);
                }
            } else if (mode == DpcmMode::Horizontal) {
                for (size_t k = 0; k < x; ++k) {
                    delay += scaled(yy, k);
                }
            }
            row[x] = clip_add(row[x], scaled(yy, x) + delay, bit_depth);
        }
    }
}

void lossless_inverse_transform_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    Inverse2dParams const& params,
    DpcmMode const mode
) {
    if (params.tx_type == TxType::Idtx) {
        lossless_inverse_idtx_add(coeffs, dest, params.tx_size, params.bit_depth, mode);
        return;
    }
    inverse_wht4x4_add(coeffs, dest, params.eob, params.bit_depth, mode);
}

void inverse_transform_2d_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    Inverse2dParams const& params
) {
    if (params.lossless) {
        inverse_wht4x4_add(coeffs, dest, params.eob, params.bit_depth, DpcmMode::None);
        return;
    }

    TxSize const tx_size = params.tx_size;
    int const full_width = tx_width(tx_size);
    int const full_height = tx_height(tx_size);
    int const width = coded_tx_width(tx_size);
    int const height = coded_tx_height(tx_size);
    auto const coded_area = static_cast<size_t>(width) * static_cast<size_t>(height);
    int const bd = bit_count(params.bit_depth);

    // Intermediate values use bd + 8 bits; the column pass output is clamped to bd + 1.
    int const row_bound = static_cast<int>(1U << static_cast<unsigned>(bd + 7));
    int const row_min = -row_bound;
    int const row_max = row_bound - 1;
    int const col_bound = static_cast<int>(1U << static_cast<unsigned>(bd));
    int const col_min = -col_bound;
    int const col_max = col_bound - 1;

    bool const sqrt2 = ((tx_width_log2(tx_size) + tx_height_log2(tx_size)) % 2) != 0;

    // Both passes write the whole coded area before it is read (inverse_1d.hpp).
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<int, max_coded_area> block;
    [[gnu::uninitialized]] std::array<int, max_coded_area> tmp;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)

    for (size_t i = 0; i < coded_area; ++i) {
        int value = coeffs[i];
        if (sqrt2) {
            // round_shift((int64_t)value * NewInvSqrt2, NewSqrt2Bits)
            value = static_cast<int>(
                round_shift(static_cast<int64_t>(value) * inv_sqrt2_scale, sqrt2_bits)
            );
        }
        block[i] = std::clamp(value, row_min, row_max);
    }

    bool const ddt = params.use_ddt;

    // Rows: `height` vectors of `width` coefficients; the result is transposed into tmp.
    inverse_transform_1d(
        select_kernel(horizontal_kernel(params.tx_type), width, ddt),
        width,
        block,
        tmp,
        Inverse1dParams{
            .shift = first_shift[to_index(tx_size)],
            .line = height,
            .skip_line = 0,
            .zero_line = 0,
            .coef_min = row_min,
            .coef_max = row_max,
        }
    );
    // Columns: `width` vectors of `height` values; the result is back in raster order.
    inverse_transform_1d(
        select_kernel(vertical_kernel(params.tx_type), height, ddt),
        height,
        tmp,
        block,
        Inverse1dParams{
            .shift = second_shift[to_index(tx_size)],
            .line = width,
            .skip_line = 0,
            .zero_line = 0,
            .coef_min = col_min,
            .coef_max = col_max,
        }
    );

    // A 64-sample dimension repeats each result of the 32-point transform twice.
    int const repeat_x = full_width / width;
    int const repeat_y = full_height / height;
    for (int y = 0; y < full_height; ++y) {
        std::span<Sample> const row = dest.row(y);
        auto const src_y = static_cast<size_t>(y / repeat_y);
        for (int x = 0; x < full_width; ++x) {
            auto const src_x = static_cast<size_t>(x / repeat_x);
            row[static_cast<size_t>(x)] = clip_add(
                row[static_cast<size_t>(x)],
                block[(src_y * static_cast<size_t>(width)) + src_x],
                params.bit_depth
            );
        }
    }
}

} // namespace nyav2
