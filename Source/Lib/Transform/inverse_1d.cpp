// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/idct.c (inv_txfm_*_size*_c, inv_transform_1d_c)

#include "Transform/inverse_1d.hpp"

#include "Transform/tx_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

namespace nyav2 {

namespace {

// Rounding term upstream adds before the shift: 1 << (shift - 1).
[[nodiscard]] int rounding_offset(Inverse1dParams const& p) {
    return static_cast<int>(1U << static_cast<unsigned>(p.shift - 1));
}

// `value` already includes the rounding term. Right shift of a negative int is an
// arithmetic shift (specified since C++20), as in upstream.
[[nodiscard]] int round_shift_clamp(int const value, Inverse1dParams const& p) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    return std::clamp(value >> p.shift, p.coef_min, p.coef_max);
}

// Output `k` of input vector `j` goes to dst[k * line + j] (transposed layout).
[[nodiscard]] size_t dst_index(size_t const k, size_t const j, Inverse1dParams const& p) {
    return (k * static_cast<size_t>(p.line)) + j;
}

// Even/odd decomposition of the DCT2 matrix `m` (`full` x `full`). Returns the `n`
// outputs of the n-point sub-transform that reads every (full / n)-th input; the
// top-level call (n == full) is the whole transform. Each level is the butterfly
// a[k] +/- b[k] that upstream writes out by hand for every size.
template<size_t full, size_t n>
[[nodiscard]] std::array<int, n> dct2_partial(
    std::array<int, full * full> const& m,
    int const* const src
) {
    constexpr size_t step = full / n;
    std::array<int, n> out{};
    if constexpr (n == 2) {
        for (size_t k = 0; k < 2; ++k) {
            out[k] = (m[k] * src[0]) + (m[(step * full) + k] * src[step]);
        }
    } else {
        std::array<int, n / 2> const a = dct2_partial<full, n / 2>(m, src);
        std::array<int, n / 2> b{};
        for (size_t k = 0; k < n / 2; ++k) {
            int sum = 0;
            for (size_t i = 1; i < n; i += 2) {
                sum += m[(i * step * full) + k] * src[i * step];
            }
            b[k] = sum;
        }
        for (size_t k = 0; k < n / 2; ++k) {
            out[k] = a[k] + b[k];
            out[n - 1 - k] = a[k] - b[k];
        }
    }
    return out;
}

template<size_t size>
void dct2_impl(
    std::array<int, size * size> const& m,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Inverse1dParams const& p
) {
    int const add = rounding_offset(p);
    auto const nz_line = static_cast<size_t>(p.line - p.skip_line);
    for (size_t j = 0; j < nz_line; ++j) {
        std::array<int, size> const out = dct2_partial<size, size>(m, src.data() + (j * size));
        for (size_t k = 0; k < size; ++k) {
            dst[dst_index(k, j, p)] = round_shift_clamp(out[k] + add, p);
        }
    }
}

template<size_t size>
void idtx_impl(
    int const scale,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Inverse1dParams const& p
) {
    int const offset = rounding_offset(p);
    auto const nz_line = static_cast<size_t>(p.line - p.skip_line);
    for (size_t i = 0; i < nz_line; ++i) {
        for (size_t j = 0; j < size; ++j) {
            dst[dst_index(j, i, p)] = round_shift_clamp((src[(i * size) + j] * scale) + offset, p);
        }
    }
}

// ADST, FDST, DDTX and FDDT: dst = src * matrix, optionally reading matrix columns in
// reverse order.
template<size_t size, bool reverse_columns>
void matrix_impl(
    std::array<int, size * size> const& m,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Inverse1dParams const& p
) {
    int const offset = rounding_offset(p);
    auto const nz_line = static_cast<size_t>(p.line - p.skip_line);
    for (size_t i = 0; i < nz_line; ++i) {
        for (size_t j = 0; j < size; ++j) {
            size_t const column = reverse_columns ? size - 1 - j : j;
            int sum = 0;
            for (size_t k = 0; k < size; ++k) {
                sum += src[(i * size) + k] * m[(k * size) + column];
            }
            dst[dst_index(j, i, p)] = round_shift_clamp(sum + offset, p);
        }
    }
}

} // namespace

void inverse_dct2(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        dct2_impl<4>(tx_kernel::dct2_size4, src, dst, p);
        break;
    case 8:
        dct2_impl<8>(tx_kernel::dct2_size8, src, dst, p);
        break;
    case 16:
        dct2_impl<16>(tx_kernel::dct2_size16, src, dst, p);
        break;
    default:
        dct2_impl<32>(tx_kernel::dct2_size32, src, dst, p);
        break;
    }
}

void inverse_idtx(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        idtx_impl<4>(128, src, dst, p);
        break;
    case 8:
        idtx_impl<8>(181, src, dst, p);
        break;
    case 16:
        idtx_impl<16>(256, src, dst, p);
        break;
    default:
        idtx_impl<32>(362, src, dst, p);
        break;
    }
}

void inverse_adst(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        matrix_impl<4, false>(tx_kernel::adst_size4, src, dst, p);
        break;
    case 8:
        matrix_impl<8, false>(tx_kernel::adst_size8, src, dst, p);
        break;
    default:
        matrix_impl<16, false>(tx_kernel::adst_size16, src, dst, p);
        break;
    }
}

void inverse_fdst(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        matrix_impl<4, false>(tx_kernel::fdst_size4, src, dst, p);
        break;
    case 8:
        matrix_impl<8, false>(tx_kernel::fdst_size8, src, dst, p);
        break;
    default:
        matrix_impl<16, false>(tx_kernel::fdst_size16, src, dst, p);
        break;
    }
}

void inverse_ddtx(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        matrix_impl<4, false>(tx_kernel::ddtx_size4, src, dst, p);
        break;
    case 8:
        matrix_impl<8, false>(tx_kernel::ddtx_size8, src, dst, p);
        break;
    default:
        matrix_impl<16, false>(tx_kernel::ddtx_size16, src, dst, p);
        break;
    }
}

void inverse_fddt(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (size) {
    case 4:
        matrix_impl<4, true>(tx_kernel::ddtx_size4, src, dst, p);
        break;
    case 8:
        matrix_impl<8, true>(tx_kernel::ddtx_size8, src, dst, p);
        break;
    default:
        matrix_impl<16, true>(tx_kernel::ddtx_size16, src, dst, p);
        break;
    }
}

void inverse_transform_1d(
    Kernel1d const kernel,
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Inverse1dParams const& p
) {
    switch (kernel) {
    case Kernel1d::Dct2:
        inverse_dct2(size, src, dst, p);
        break;
    case Kernel1d::Idtx:
        inverse_idtx(size, src, dst, p);
        break;
    case Kernel1d::Adst:
        inverse_adst(size, src, dst, p);
        break;
    case Kernel1d::Fdst:
        inverse_fdst(size, src, dst, p);
        break;
    case Kernel1d::Ddtx:
        inverse_ddtx(size, src, dst, p);
        break;
    case Kernel1d::Fddt:
        inverse_fddt(size, src, dst, p);
        break;
    }
}

} // namespace nyav2
