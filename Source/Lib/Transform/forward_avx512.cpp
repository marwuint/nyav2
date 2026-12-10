// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/x86/highbd_fwd_txfm_avx2.c (fwd_txfm_avx2,
// fwd_transform_1d_avx2, fwd_txfm_dct2_size{4,8,16,32,64}_avx2, fwd_txfm_idtx_size*_avx2,
// fwd_txfm_{adst,fdst,ddtx,fddt}_size*_avx2)
//
// AVX-512 variant of `forward_transform_2d` (forward_2d.cpp is its specification): forward_avx2.cpp
// on 512-bit registers, which has the changes from AVM that both share (one template per 1D
// kernel with the even/odd split of the scalar kernel, 16-bit residuals widened as they are
// loaded, the sqrt(2) scale of 2:1 rectangles done on the row pass's outputs in registers, the
// scratch block between the passes). Neither SVT-AV1 nor AVM has AVX-512 code for AV2's
// transforms. What the widening changes:
// - A pass takes sixteen lines (columns of the residual, then rows of the intermediate block)
//   a step, with the 16x16 transposes of `transform_avx512.hpp`. A pass of eight lines, the
//   column pass of a block 8 wide and the row pass of a block 8 high, runs on 256-bit
//   registers in this file; the two passes of a block choose their register independently.
// - The DCT's column pass at 8 and 10 bits multiplies the odd outputs in pairs of 16-bit values
//   with `vpmaddwd` (`dct2_forward`, which has the bound that makes it exact): it halves the
//   multiplies and adds of the dominant part of the pass and is 13 to 18% faster at 16x16 and
//   64x64. The same form for the ADST-like kernels measured no faster and was dropped; the row
//   pass has operands of more than 16 bits.
// - A block with a side of 4, or 8 by 8, has no pass with sixteen lines to gain from and runs
//   the AVX2 variant, which costs one call; so does the lossless 4x4 block.
// - No 4-point kernel is instantiated, as the passes of those blocks are never run here.

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Transform/dct2_size64.hpp"
#include "Transform/forward_1d.hpp"
#include "Transform/forward_2d.hpp"
#include "Transform/sqrt2.hpp"
#include "Transform/transform_avx512.hpp"
#include "Transform/tx_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

// The implementation sits in the family namespace of `transform_avx512.hpp`, in its anonymous
// namespace: a name here cannot meet one of another variant file (the lint builds them as one
// translation unit).
namespace nyav2::avx512::txfm {

namespace {

namespace fwd {

// The matrices, copied so that the variant references nothing that has external linkage.
constexpr std::array<int, 16> dct2_size4 = tx_kernel::dct2_size4;
constexpr std::array<int, 64> dct2_size8 = tx_kernel::dct2_size8;
constexpr std::array<int, 256> dct2_size16 = tx_kernel::dct2_size16;
constexpr std::array<int, 1024> dct2_size32 = tx_kernel::dct2_size32;
constexpr std::array<int, 4096> dct2_size64 = tx_kernel::dct2_size64;
constexpr std::array<int, 16> adst_size4 = tx_kernel::adst_size4;
constexpr std::array<int, 64> adst_size8 = tx_kernel::adst_size8;
constexpr std::array<int, 256> adst_size16 = tx_kernel::adst_size16;
constexpr std::array<int, 16> fdst_size4 = tx_kernel::fdst_size4;
constexpr std::array<int, 64> fdst_size8 = tx_kernel::fdst_size8;
constexpr std::array<int, 256> fdst_size16 = tx_kernel::fdst_size16;
constexpr std::array<int, 16> ddtx_size4 = tx_kernel::ddtx_size4;
constexpr std::array<int, 64> ddtx_size8 = tx_kernel::ddtx_size8;
constexpr std::array<int, 256> ddtx_size16 = tx_kernel::ddtx_size16;

// The matrix entries that `vpmaddwd` takes as 16-bit values.
template<size_t count>
[[nodiscard]] constexpr bool fits_16_bits(std::array<int, count> const& entries) {
    return std::ranges::all_of(entries, [](int const entry) {
        return entry >= -32768 && entry <= 32767;
    });
}

static_assert(
    fits_16_bits(dct2_size8) && fits_16_bits(dct2_size16) && fits_16_bits(dct2_size32)
    && fits_16_bits(dct2_size64)
);

// The shifts of the passes, copied for the same reason.
constexpr std::array<int, tx_size_count> column_shifts = forward_column_shifts;
constexpr std::array<int, tx_size_count> row_shifts = forward_row_shifts;

template<size_t size>
[[nodiscard]] constexpr int const* dct2_matrix() {
    if constexpr (size == 4) {
        return dct2_size4.data();
    } else if constexpr (size == 8) {
        return dct2_size8.data();
    } else if constexpr (size == 16) {
        return dct2_size16.data();
    } else if constexpr (size == 32) {
        return dct2_size32.data();
    } else {
        return dct2_size64.data();
    }
}

// The matrix of a 4, 8 or 16 point kernel.
template<size_t size>
[[nodiscard]] constexpr int const* by_size(int const* four, int const* eight, int const* sixteen) {
    if constexpr (size == 4) {
        return four;
    } else if constexpr (size == 8) {
        return eight;
    } else {
        return sixteen;
    }
}

// The scale of the identity kernel of `length` points.
[[nodiscard]] constexpr int idtx_scale(size_t const length) {
    if (length == 4) {
        return 128;
    }
    if (length == 8) {
        return 181;
    }
    return length == 16 ? 256 : 362;
}

template<size_t size, Kernel1d kernel>
[[nodiscard]] constexpr int const* matrix_of() {
    if constexpr (kernel == Kernel1d::Adst) {
        return by_size<size>(adst_size4.data(), adst_size8.data(), adst_size16.data());
    } else if constexpr (kernel == Kernel1d::Fdst) {
        return by_size<size>(fdst_size4.data(), fdst_size8.data(), fdst_size16.data());
    } else {
        return by_size<size>(ddtx_size4.data(), ddtx_size8.data(), ddtx_size16.data());
    }
}

// Rounding of one pass: add `1 << (shift - 1)` (nothing for a shift of 0), then shift right.
template<class R>
struct Round {
    R offset;
    int shift;

    [[nodiscard]] R operator()(R const value) const {
        return shift_right(add(value, offset), shift);
    }
};

template<class R>
[[nodiscard]] Round<R> make_round(int const shift) {
    return {splat<R>(shift > 0 ? 1 << (shift - 1) : 0), shift};
}

// With `narrow`, the odd outputs are sums of pairs of products, two terms to a `vpmaddwd` on
// the pairs of 16-bit differences `b` that are packed once per level and used by every odd
// output. That is exact when the matrix entries and every difference fit 16 bits: the
// residuals are at most `max_sample` (1023 at 10 bits, which the caller guarantees), the
// inputs at level `n` of a `full`-point transform are sums of `full / n` of them, and their
// differences are at most `2 * (full / n) * 1023`, which is 32736 at the most (`n` of 4 in a
// 64-point transform). At 12 bits that bound is 4 times larger: those blocks multiply in 32
// bits.
//
// The first `need` outputs of the `n`-point sub-transform of the DCT2 matrix `m` (`full` by
// `full`), whose output `k` is matrix row `k * (full / n)`: the even/odd split of
// `dct2_forward_partial` in forward_1d.cpp, on one register per input. `x` has `n` inputs;
// the outputs are the unrounded sums.
template<size_t full, size_t n, size_t need, bool narrow, class R>
void dct2_forward(int const* const m, R const* const x, R* const out) {
    constexpr size_t step = full / n;
    static_assert(need >= 1 && need <= n);
    if constexpr (n == 2) {
        // Rows 0 and `step` start with 64, 64 and 64, -64.
        out[0] = shift_left(add(x[0], x[1]), 6);
        if constexpr (need > 1) {
            out[1] = shift_left(sub(x[0], x[1]), 6);
        }
    } else {
        constexpr size_t half = n / 2;
        constexpr size_t even_need = (need + 1) / 2;
        [[gnu::uninitialized]] R a[half];
        [[gnu::uninitialized]] R b[half];
        for (size_t k = 0; k < half; ++k) {
            a[k] = add(x[k], x[n - 1 - k]);
            b[k] = sub(x[k], x[n - 1 - k]);
        }
        [[gnu::uninitialized]] R even[even_need];
        dct2_forward<full, half, even_need, narrow>(m, a, even);
        for (size_t k = 0; k < even_need; ++k) {
            out[2 * k] = even[k];
        }
        if constexpr (narrow) {
            // The odd outputs as sums of pairs of products, two terms to a `vpmaddwd`.
            [[gnu::uninitialized]] R pairs[half / 2];
            for (size_t i = 0; i < half / 2; ++i) {
                pairs[i] = pack_pair(b[2 * i], b[(2 * i) + 1]);
            }
            for (size_t k = 1; k < need; k += 2) {
                int const* const row = m + (k * step * full);
                R sum = madd_pair(pairs[0], row[0], row[1]);
                for (size_t i = 1; i < half / 2; ++i) {
                    sum = add(sum, madd_pair(pairs[i], row[2 * i], row[(2 * i) + 1]));
                }
                out[k] = sum;
            }
        } else {
            for (size_t k = 1; k < need; k += 2) {
                int const* const row = m + (k * step * full);
                R sum = mul_by(b[0], row[0]);
                for (size_t i = 1; i < half; ++i) {
                    sum = add(sum, mul_by(b[i], row[i]));
                }
                out[k] = sum;
            }
        }
    }
}

// Upstream fwd_txfm_dct2_size{4,...,64}_avx2: the 64-point transform keeps 32 outputs, as the
// coded block does.
template<size_t length>
struct Dct2 {
    // The column pass has a form with `vpmaddwd` (see `dct2_forward`).
    static constexpr bool pairs = true;
    static constexpr size_t size = length;
    static constexpr size_t outputs = length > 32 ? 32 : length;

    template<bool narrow, class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        dct2_forward<length, length, outputs, narrow>(dct2_matrix<length>(), x, out);
        for (size_t k = 0; k < outputs; ++k) {
            out[k] = round(out[k]);
        }
    }
};

// Upstream fwd_txfm_idtx_size{4,8,16,32}_avx2.
template<size_t length>
struct Idtx {
    static constexpr bool pairs = false;
    static constexpr size_t size = length;
    static constexpr size_t outputs = length;
    static constexpr int scale = idtx_scale(length);

    template<bool, class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        for (size_t k = 0; k < length; ++k) {
            out[k] = round(mul_by(x[k], scale));
        }
    }
};

// Upstream fwd_txfm_{adst,fdst,ddtx,fddt}_size{4,8,16}_avx2: output `j` is the input dotted
// with row `j` of the matrix, which FDDT reads in reverse column order.
template<size_t length, Kernel1d kernel>
struct MatrixKernel {
    static constexpr bool pairs = false;
    static constexpr size_t size = length;
    static constexpr size_t outputs = length;

    template<bool, class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        constexpr bool reversed = kernel == Kernel1d::Fddt;
        int const* const m = matrix_of<length, kernel>();
        for (size_t j = 0; j < length; ++j) {
            int const* const row = m + (j * length);
            R sum = mul_by(x[0], row[reversed ? length - 1 : 0]);
            for (size_t k = 1; k < length; ++k) {
                sum = add(sum, mul_by(x[k], row[reversed ? length - 1 - k : k]));
            }
            out[j] = round(sum);
        }
    }
};

// Calls `f` with the kernel type of `kernel` at `size`.
template<class F>
void with_kernel(Kernel1d const kernel, int const size, F const& f) {
    switch (kernel) {
    case Kernel1d::Dct2:
        switch (size) {
        case 8:
            f(Dct2<8>{});
            return;
        case 16:
            f(Dct2<16>{});
            return;
        case 32:
            f(Dct2<32>{});
            return;
        default:
            f(Dct2<64>{});
            return;
        }
    case Kernel1d::Idtx:
        switch (size) {
        case 8:
            f(Idtx<8>{});
            return;
        case 16:
            f(Idtx<16>{});
            return;
        default:
            f(Idtx<32>{});
            return;
        }
    case Kernel1d::Adst:
        if (size == 8) {
            f(MatrixKernel<8, Kernel1d::Adst>{});
        } else {
            f(MatrixKernel<16, Kernel1d::Adst>{});
        }
        return;
    case Kernel1d::Fdst:
        if (size == 8) {
            f(MatrixKernel<8, Kernel1d::Fdst>{});
        } else {
            f(MatrixKernel<16, Kernel1d::Fdst>{});
        }
        return;
    case Kernel1d::Ddtx:
        if (size == 8) {
            f(MatrixKernel<8, Kernel1d::Ddtx>{});
        } else {
            f(MatrixKernel<16, Kernel1d::Ddtx>{});
        }
        return;
    case Kernel1d::Fddt:
        if (size == 8) {
            f(MatrixKernel<8, Kernel1d::Fddt>{});
        } else {
            f(MatrixKernel<16, Kernel1d::Fddt>{});
        }
        return;
    }
}

// Sixteen (or eight) residuals widened to 32 bits.
template<class R>
[[nodiscard]] R load_residual(Residual const* const src) {
    if constexpr (is_zmm<R>) {
        return _mm512_cvtepi16_epi32(yy_loadu_256(src));
    } else {
        return _mm256_cvtepi16_epi32(xx_loadu_128(src));
    }
}

template<class R>
[[nodiscard]] R load_values(int const* const src) {
    if constexpr (is_zmm<R>) {
        return zz_loadu_512(src);
    } else {
        return yy_loadu_256(src);
    }
}

// The pass down the columns (`Kern::size` is the height). Each group of lanes is that many
// columns; the outputs, transposed, are `scratch[column * Kern::outputs + k]`.
template<class R, class Kern, bool narrow>
void column_pass(ConstResidualView const residual, int* const scratch, int const shift) {
    constexpr size_t height = Kern::size;
    constexpr size_t outputs = Kern::outputs;
    constexpr int lanes = lane_count<R>;
    Round<R> const round = make_round<R>(shift);
    for (int x = 0; x < residual.width; x += lanes) {
        [[gnu::uninitialized]] R in[height];
        [[gnu::uninitialized]] R out[outputs];
        for (size_t y = 0; y < height; ++y) {
            in[y] =
                load_residual<R>(residual.data + (static_cast<ptrdiff_t>(y) * residual.stride) + x);
        }
        Kern::template apply<narrow>(in, out, round);
        store_transposed<R, outputs>(
            out,
            scratch + (static_cast<ptrdiff_t>(x) * static_cast<ptrdiff_t>(outputs)),
            static_cast<ptrdiff_t>(outputs)
        );
    }
}

// The pass along the rows (`Kern::size` is the width) of `lines` vectors, each the `lines`
// outputs of the column pass at one position: `scratch[k * lines + line]`. The outputs,
// transposed, are the coefficients row by row; with `scale_sqrt2` they are scaled by
// sqrt(2) / 2^sqrt2_bits first, as scale_by_inverse_sqrt2 in forward_2d.cpp.
template<class R, class Kern>
void row_pass(
    int const* const scratch,
    int* const coeffs,
    int const lines,
    int const shift,
    bool const scale_sqrt2
) {
    constexpr size_t width = Kern::size;
    constexpr size_t outputs = Kern::outputs;
    constexpr int lanes = lane_count<R>;
    Round<R> const round = make_round<R>(shift);
    for (int line = 0; line < lines; line += lanes) {
        [[gnu::uninitialized]] R in[width];
        [[gnu::uninitialized]] R out[outputs];
        for (size_t k = 0; k < width; ++k) {
            in[k] = load_values<R>(scratch + (static_cast<ptrdiff_t>(k) * lines) + line);
        }
        Kern::template apply<false>(in, out, round);
        if (scale_sqrt2) {
            for (size_t k = 0; k < outputs; ++k) {
                out[k] = scale_round_shift(
                    out[k],
                    static_cast<int>(sqrt2_scale),
                    1 << (sqrt2_bits - 1),
                    sqrt2_bits
                );
            }
        }
        store_transposed<R, outputs>(
            out,
            coeffs + (static_cast<ptrdiff_t>(line) * static_cast<ptrdiff_t>(outputs)),
            static_cast<ptrdiff_t>(outputs)
        );
    }
}

// The column pass on the register that fits the width: 256 bits for a block 8 wide, else 512,
// with the `vpmaddwd` form where `Kern` has one and `narrow` says the residuals fit it.
template<class Kern>
void column_pass_with(
    ConstResidualView const residual,
    int* const scratch,
    int const shift,
    bool const narrow
) {
    auto const run = [&]<bool pairs> {
        if (residual.width == 8) {
            column_pass<__m256i, Kern, pairs>(residual, scratch, shift);
        } else {
            column_pass<__m512i, Kern, pairs>(residual, scratch, shift);
        }
    };
    if constexpr (Kern::pairs) {
        if (narrow) {
            run.template operator()<true>();
            return;
        }
    }
    run.template operator()<false>();
}

// The two passes of one block with `scratch` of at least `coded height * width` values.
void transform_block(
    ConstResidualView const residual,
    int* const coeffs,
    int* const scratch,
    ForwardTransformParams const& params
) {
    size_t const index = to_index(params.tx_size);
    txfm::BlockShape const& shape = txfm::block_shapes[index];
    int const width = shape.width;
    int const height = shape.height;
    int const coded_height = shape.coded_height;
    Kernel1d const column_kernel = forward_direction_kernel(
        vertical_kernels[to_index(params.tx_type)],
        height,
        params.use_ddt
    );
    Kernel1d const row_kernel = forward_direction_kernel(
        horizontal_kernels[to_index(params.tx_type)],
        width,
        params.use_ddt
    );
    bool const scale_sqrt2 = shape.odd_log2_area;
    // The residuals of 8 and 10 bits, and the sums and differences of up to 32 of them that
    // the DCT forms, fit 16 bits: the column pass multiplies in pairs (see `dct2_forward`).
    bool const narrow = params.bit_depth != BitDepth::Twelve;

    with_kernel(column_kernel, height, [&](auto kernel) {
        using Kern = decltype(kernel);
        column_pass_with<Kern>(residual, scratch, column_shifts[index], narrow);
    });
    with_kernel(row_kernel, width, [&](auto kernel) {
        using Kern = decltype(kernel);
        if (coded_height == 8) {
            row_pass<__m256i, Kern>(scratch, coeffs, coded_height, row_shifts[index], scale_sqrt2);
        } else {
            row_pass<__m512i, Kern>(scratch, coeffs, coded_height, row_shifts[index], scale_sqrt2);
        }
    });
}

template<size_t scratch_size>
void transform_with_scratch(
    ConstResidualView const residual,
    int* const coeffs,
    ForwardTransformParams const& params
) {
    [[gnu::uninitialized]] int scratch[scratch_size];
    transform_block(residual, coeffs, scratch, params);
}

} // namespace fwd

} // namespace

} // namespace nyav2::avx512::txfm

namespace nyav2::avx512 {

void forward_transform_2d(
    ConstResidualView const residual,
    std::span<Coeff> const coeffs,
    ForwardTransformParams const& params
) {
    txfm::BlockShape const& shape = txfm::block_shapes[to_index(params.tx_size)];
    // A side of 4 leaves a pass with four lines, and 8 by 8 two passes of eight: those run the
    // AVX2 variant (the lossless 4x4 block is one, and AVX2 hands it to the scalar kernel).
    if (shape.width == 4 || shape.coded_height == 4
        || (shape.width == 8 && shape.coded_height == 8)) {
        avx2::forward_transform_2d(residual, coeffs, params);
        return;
    }
    // The intermediate block: the coded height (at most 32) by the width.
    int const area = shape.width * shape.coded_height;
    if (area <= 256) {
        txfm::fwd::transform_with_scratch<256>(residual, coeffs.data(), params);
    } else if (area <= 1024) {
        txfm::fwd::transform_with_scratch<1024>(residual, coeffs.data(), params);
    } else {
        txfm::fwd::transform_with_scratch<2048>(residual, coeffs.data(), params);
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
