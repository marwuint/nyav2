// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/encoder/hybrid_fwd_txfm.c (fwd_txfm_*_size*_c, fwd_transform_1d_c)

#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Transform/inverse_1d.hpp"

#include <cstddef>
#include <span>

namespace nyav2 {

// Transform lengths each forward kernel family is defined for. Unlike the inverse, DCT2 has
// a 64-point kernel; IDTX stops at 32 and the other families at 16.
[[nodiscard]] constexpr bool forward_kernel_supports_size(Kernel1d const kernel, int const size) {
    bool const power_of_two_up_to_16 = size == 4 || size == 8 || size == 16;
    switch (kernel) {
    case Kernel1d::Dct2:
        return power_of_two_up_to_16 || size == 32 || size == 64;
    case Kernel1d::Idtx:
        return power_of_two_up_to_16 || size == 32;
    case Kernel1d::Adst:
    case Kernel1d::Fdst:
    case Kernel1d::Ddtx:
    case Kernel1d::Fddt:
        return power_of_two_up_to_16;
    }
    return false;
}

// Arguments shared by every forward kernel, with the meaning they have upstream.
//
// `line` vectors of `size` samples are transformed, but only the first `line - skip_line`
// are read. Vector `i` is strided: element `k` is `src[k * line + i]`, so the input is laid out
// like a `size` x `line` row-major block whose columns are transformed. Output `k` of vector
// `i` lands in `dst[i * size + k]`, so the result is the transpose of that layout. Rounding
// adds `1 << (shift - 1)` before the arithmetic right shift by `shift` (nothing is added when
// `shift` is 0). Unlike the inverse, nothing is clamped, so the 64-point sums can overflow `int`
// for 12-bit input (`forward_transform_args_valid` keeps callers out of that range).
struct Forward1dParams {
    int shift;
    int line;
    int skip_line;
    // Used only by the 64-point DCT2: the upper `zero_line` outputs of every vector are zero.
    // Upstream passes 0 or 32 and leaves other values undefined; so do we.
    int zero_line;
};

// True when `p` and the span lengths describe a call every kernel accepts.
[[nodiscard]] constexpr bool forward_args_valid(
    int const size,
    size_t const src_length,
    size_t const dst_length,
    Forward1dParams const& p
) {
    if (p.shift < 0 || p.shift >= 31 || p.line < 1 || p.skip_line < 0 || p.skip_line > p.line) {
        return false;
    }
    if (p.zero_line != 0 && p.zero_line != 32) {
        return false;
    }
    auto const usize = static_cast<size_t>(size);
    auto const uline = static_cast<size_t>(p.line);
    return src_length >= (usize * uline) - static_cast<size_t>(p.skip_line)
           && dst_length >= usize * uline;
}

// Each kernel reads the `size * (line - skip_line)` values described above and writes all
// `size * line` outputs: the non-zero vectors, then `skip_line` vectors of zeros.
//
// `src` and `dst` must not overlap. The caller keeps intermediate values inside the range AVM
// guarantees, which is what keeps the int arithmetic from overflowing, exactly as upstream.

// Upstream: fwd_txfm_dct2_size{4,8,16,32,64}_c.
void forward_dct2(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Dct2, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_txfm_idtx_size{4,8,16,32}_c. Scales by 128, 181, 256, 362.
void forward_idtx(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Idtx, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_txfm_adst_size{4,8,16}_c.
void forward_adst(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Adst, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_txfm_fdst_size{4,8,16}_c.
void forward_fdst(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Fdst, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_txfm_ddtx_size{4,8,16}_c.
void forward_ddtx(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Ddtx, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_txfm_fddt_size{4,8,16}_c (the DDTX matrix read with reversed columns).
void forward_fddt(int size, std::span<Coeff const> src, std::span<Coeff> dst, Forward1dParams const& p) NY_PRE(
    forward_kernel_supports_size(Kernel1d::Fddt, size)
) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

// Upstream: fwd_transform_1d_c, with the family and size given directly.
void forward_transform_1d(
    Kernel1d kernel,
    int size,
    std::span<Coeff const> src,
    std::span<Coeff> dst,
    Forward1dParams const& p
) NY_PRE(forward_kernel_supports_size(kernel, size)) NY_PRE(forward_args_valid(size, src.size(), dst.size(), p));

} // namespace nyav2
