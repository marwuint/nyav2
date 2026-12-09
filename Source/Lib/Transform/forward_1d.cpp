// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (fwd_txfm_*_size*_c, fwd_transform_1d_c)

#include "Transform/forward_1d.hpp"

#include "Transform/dct2_size64.hpp"
#include "Transform/tx_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

namespace nyav2 {

namespace {

// Rounding term upstream adds before the shift: 1 << (shift - 1), or 0 for a shift of 0.
[[nodiscard]] int rounding_offset(Forward1dParams const& p) {
    return p.shift > 0 ? static_cast<int>(1U << static_cast<unsigned>(p.shift - 1)) : 0;
}

// `value` is the unrounded sum. Right shift of a negative int is an arithmetic shift
// (specified since C++20), as in upstream.
[[nodiscard]] int round_shift(int const value, int const offset, Forward1dParams const& p) {
    // NOLINTNEXTLINE(bugprone-signed-bitwise)
    return (value + offset) >> p.shift;
}

// Element `k` of input vector `i`.
[[nodiscard]] int input_at(
    std::span<Coeff const> const src,
    size_t const k,
    size_t const i,
    Forward1dParams const& p
) {
    return src[(k * static_cast<size_t>(p.line)) + i];
}

[[nodiscard]] size_t nonzero_lines(Forward1dParams const& p) {
    return static_cast<size_t>(p.line - p.skip_line);
}

// The vectors past the non-zero ones are written as zeros.
void zero_skipped_lines(size_t const size, std::span<Coeff> const dst, Forward1dParams const& p) {
    auto const first = static_cast<ptrdiff_t>(nonzero_lines(p) * size);
    auto const last = static_cast<ptrdiff_t>(static_cast<size_t>(p.line) * size);
    std::fill(dst.begin() + first, dst.begin() + last, 0);
}

// Even/odd decomposition of the DCT2 matrix `m` (`full` x `full`). `x` holds the `n` inputs
// of an n-point sub-transform; the result is its `n` outputs, output `k` belonging to matrix
// row `k * (full / n)`. Each level folds the input into sums `a` (feeding the even outputs,
// one level down) and differences `b` (feeding the odd outputs directly). The two-point
// base case uses both matrix entries of every row, as upstream does.
template<size_t full, size_t n>
[[nodiscard]] std::array<int, n> dct2_forward_partial(
    std::array<int, full * full> const& m,
    std::array<int, n> const& x
) {
    constexpr size_t step = full / n;
    std::array<int, n> out{};
    if constexpr (n == 2) {
        for (size_t k = 0; k < 2; ++k) {
            out[k] = (m[k * step * full] * x[0]) + (m[(k * step * full) + 1] * x[1]);
        }
    } else {
        std::array<int, n / 2> a{};
        std::array<int, n / 2> b{};
        for (size_t k = 0; k < n / 2; ++k) {
            a[k] = x[k] + x[n - 1 - k];
            b[k] = x[k] - x[n - 1 - k];
        }
        std::array<int, n / 2> const even = dct2_forward_partial<full, n / 2>(m, a);
        for (size_t k = 0; k < n / 2; ++k) {
            out[2 * k] = even[k];
        }
        for (size_t k = 1; k < n; k += 2) {
            int sum = 0;
            for (size_t i = 0; i < n / 2; ++i) {
                sum += m[(k * step * full) + i] * b[i];
            }
            out[k] = sum;
        }
    }
    return out;
}

template<size_t size>
void dct2_impl(
    std::array<int, size * size> const& m,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Forward1dParams const& p
) {
    int const add = rounding_offset(p);
    size_t const nz_line = nonzero_lines(p);
    for (size_t i = 0; i < nz_line; ++i) {
        std::array<int, size> x{};
        for (size_t k = 0; k < size; ++k) {
            x[k] = input_at(src, k, i, p);
        }
        std::array<int, size> const out = dct2_forward_partial<size, size>(m, x);
        for (size_t k = 0; k < size; ++k) {
            dst[(i * size) + k] = round_shift(out[k], add, p);
        }
        if constexpr (size == 64) {
            // Upstream does not compute these outputs when `zero_line` is set.
            for (size_t k = size - static_cast<size_t>(p.zero_line); k < size; ++k) {
                dst[(i * size) + k] = 0;
            }
        }
    }
    zero_skipped_lines(size, dst, p);
}

template<size_t size>
void idtx_impl(
    int const scale,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Forward1dParams const& p
) {
    int const offset = rounding_offset(p);
    size_t const nz_line = nonzero_lines(p);
    for (size_t i = 0; i < nz_line; ++i) {
        for (size_t j = 0; j < size; ++j) {
            dst[(i * size) + j] = round_shift(input_at(src, j, i, p) * scale, offset, p);
        }
    }
    zero_skipped_lines(size, dst, p);
}

// ADST, FDST, DDTX and FDDT: output `j` is the input dotted with row `j` of the matrix,
// optionally read in reverse column order.
template<size_t size, bool reverse_columns>
void matrix_impl(
    std::array<int, size * size> const& m,
    std::span<Coeff const> const src,
    std::span<Coeff> const dst,
    Forward1dParams const& p
) {
    int const offset = rounding_offset(p);
    size_t const nz_line = nonzero_lines(p);
    for (size_t i = 0; i < nz_line; ++i) {
        for (size_t j = 0; j < size; ++j) {
            int sum = 0;
            for (size_t k = 0; k < size; ++k) {
                size_t const column = reverse_columns ? size - 1 - k : k;
                sum += input_at(src, k, i, p) * m[(j * size) + column];
            }
            dst[(i * size) + j] = round_shift(sum, offset, p);
        }
    }
    zero_skipped_lines(size, dst, p);
}

} // namespace

void forward_dct2(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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
    case 32:
        dct2_impl<32>(tx_kernel::dct2_size32, src, dst, p);
        break;
    default:
        dct2_impl<64>(tx_kernel::dct2_size64, src, dst, p);
        break;
    }
}

void forward_idtx(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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

void forward_adst(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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

void forward_fdst(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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

void forward_ddtx(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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

void forward_fddt(
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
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

void forward_transform_1d(
    Kernel1d const kernel,
    int const size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
) {
    switch (kernel) {
    case Kernel1d::Dct2:
        forward_dct2(size, src, dst, p);
        break;
    case Kernel1d::Idtx:
        forward_idtx(size, src, dst, p);
        break;
    case Kernel1d::Adst:
        forward_adst(size, src, dst, p);
        break;
    case Kernel1d::Fdst:
        forward_fdst(size, src, dst, p);
        break;
    case Kernel1d::Ddtx:
        forward_ddtx(size, src, dst, p);
        break;
    case Kernel1d::Fddt:
        forward_fddt(size, src, dst, p);
        break;
    }
}

} // namespace nyav2
