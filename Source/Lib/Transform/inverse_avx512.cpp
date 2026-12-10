// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/x86/highbd_inv_txfm_avx2.c (inv_txfm_avx2,
// inv_transform_1d_avx2, inv_txfm_dct2_size{4,8,16,32}_avx2, inv_txfm_idtx_size*_avx2,
// inv_txfm_{adst,fdst,ddtx,fddt}_size*_avx2)
//
// AVX-512 variant of `inverse_transform_2d_add` (inverse_2d.cpp is its specification):
// inverse_avx2.cpp on 512-bit registers, which has the changes from AVM that both share (one
// template per 1D kernel with the even/odd split of the scalar kernel, the row pass writing
// into the layout the column pass loads, the column pass adding each output row to the
// destination as it makes it). Neither SVT-AV1 nor AVM has AVX-512 code for AV2's transforms.
// What the widening changes:
// - A pass takes sixteen lines a step, with the 16x16 transposes of `transform_avx512.hpp`. A
//   pass of eight lines, the row pass of a block 8 high and the column pass of a block 8 wide,
//   runs on 256-bit registers in this file; the two passes of a block choose independently.
// - The sixteen results of a column pass narrow to 16-bit with one `vpmovsdw`, and a 64-wide
//   block repeats them twice along the row with one `vpermw`.
// - No `vpmaddwd` form: the operands of both passes have bd + 8 bits, which fit 16 only at 8
//   bits, and the kernel bench runs 10-bit blocks.
// - A block with a coded side of 4, or 8 by 8, has no pass with sixteen lines to gain from and
//   runs the AVX2 variant, which costs one call; so does the lossless 4x4 block.
// - No 4-point kernel is instantiated, as the passes of those blocks are never run here.

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Transform/dct2_size64.hpp"
#include "Transform/inverse_1d.hpp"
#include "Transform/inverse_2d.hpp"
#include "Transform/sqrt2.hpp"
#include "Transform/transform_avx512.hpp"
#include "Transform/tx_kernels.hpp"

#include <immintrin.h>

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

namespace inv {

// The matrices, copied so that the variant references nothing that has external linkage.
constexpr std::array<int, 16> dct2_size4 = tx_kernel::dct2_size4;
constexpr std::array<int, 64> dct2_size8 = tx_kernel::dct2_size8;
constexpr std::array<int, 256> dct2_size16 = tx_kernel::dct2_size16;
constexpr std::array<int, 1024> dct2_size32 = tx_kernel::dct2_size32;
constexpr std::array<int, 16> adst_size4 = tx_kernel::adst_size4;
constexpr std::array<int, 64> adst_size8 = tx_kernel::adst_size8;
constexpr std::array<int, 256> adst_size16 = tx_kernel::adst_size16;
constexpr std::array<int, 16> fdst_size4 = tx_kernel::fdst_size4;
constexpr std::array<int, 64> fdst_size8 = tx_kernel::fdst_size8;
constexpr std::array<int, 256> fdst_size16 = tx_kernel::fdst_size16;
constexpr std::array<int, 16> ddtx_size4 = tx_kernel::ddtx_size4;
constexpr std::array<int, 64> ddtx_size8 = tx_kernel::ddtx_size8;
constexpr std::array<int, 256> ddtx_size16 = tx_kernel::ddtx_size16;

// The shifts of the passes, copied for the same reason.
constexpr std::array<int, tx_size_count> first_shifts = inverse_first_shifts;
constexpr std::array<int, tx_size_count> second_shifts = inverse_second_shifts;

template<size_t size>
[[nodiscard]] constexpr int const* dct2_matrix() {
    if constexpr (size == 4) {
        return dct2_size4.data();
    } else if constexpr (size == 8) {
        return dct2_size8.data();
    } else if constexpr (size == 16) {
        return dct2_size16.data();
    } else {
        return dct2_size32.data();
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

// The rounding shift and the clamp that end every output of a pass: AVM's
// `round_shift_clamp`.
template<class R>
struct Round {
    R offset;
    int shift;
    R low;
    R high;

    [[nodiscard]] R operator()(R const value) const {
        return min(max(shift_right(add(value, offset), shift), low), high);
    }
};

template<class R>
[[nodiscard]] Round<R> make_round(int const shift, int const low, int const high) {
    return {splat<R>(1 << (shift - 1)), shift, splat<R>(low), splat<R>(high)};
}

// The `n` outputs of the `n`-point sub-transform of the DCT2 matrix `m` (`full` by `full`)
// over the inputs `x[0]`, `x[step]`, ... with `step = full / n`: `dct2_partial` in
// inverse_1d.cpp. The even inputs make the sub-transform one level down, the odd inputs
// the sums `b` that are added to it for the first half of the outputs and subtracted for the
// second. The outputs are the unrounded sums.
template<size_t full, size_t n, class R>
void dct2_inverse(int const* const m, R const* const x, R* const out) {
    constexpr size_t step = full / n;
    if constexpr (n == 2) {
        // Row 0 starts with 64, 64 and row `step` with 64, -64.
        out[0] = shift_left(add(x[0], x[step]), 6);
        out[1] = shift_left(sub(x[0], x[step]), 6);
    } else {
        constexpr size_t half = n / 2;
        [[gnu::uninitialized]] R even[half];
        dct2_inverse<full, half>(m, x, even);
        for (size_t k = 0; k < half; ++k) {
            R sum = mul_by(x[step], m[(step * full) + k]);
            for (size_t i = 3; i < n; i += 2) {
                sum = add(sum, mul_by(x[i * step], m[(i * step * full) + k]));
            }
            out[k] = add(even[k], sum);
            out[n - 1 - k] = sub(even[k], sum);
        }
    }
}

// Upstream inv_txfm_dct2_size{4,8,16,32}_avx2.
template<size_t length>
struct Dct2 {
    static constexpr size_t size = length;

    template<class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        dct2_inverse<length, length>(dct2_matrix<length>(), x, out);
        for (size_t k = 0; k < length; ++k) {
            out[k] = round(out[k]);
        }
    }
};

// Upstream inv_txfm_idtx_size{4,8,16,32}_avx2.
template<size_t length>
struct Idtx {
    static constexpr size_t size = length;
    static constexpr int scale = idtx_scale(length);

    template<class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        for (size_t k = 0; k < length; ++k) {
            out[k] = round(mul_by(x[k], scale));
        }
    }
};

// Upstream inv_txfm_{adst,fdst,ddtx,fddt}_size{4,8,16}_avx2: output `j` is the sum of the
// inputs against column `j` of the matrix, which FDDT reads in reverse order.
template<size_t length, Kernel1d kernel>
struct MatrixKernel {
    static constexpr size_t size = length;

    template<class R>
    static void apply(R const* const x, R* const out, Round<R> const& round) {
        constexpr bool reversed = kernel == Kernel1d::Fddt;
        int const* const m = matrix_of<length, kernel>();
        for (size_t j = 0; j < length; ++j) {
            size_t const column = reversed ? length - 1 - j : j;
            R sum = mul_by(x[0], m[column]);
            for (size_t k = 1; k < length; ++k) {
                sum = add(sum, mul_by(x[k], m[(k * length) + column]));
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
        default:
            f(Dct2<32>{});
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

template<class R>
void store_values(int* const dst, R const value) {
    if constexpr (is_zmm<R>) {
        zz_storeu_512(dst, value);
    } else {
        yy_storeu_256(dst, value);
    }
}

// The pass along the rows (`Kern::size` is the coded width), one vector per line, `lines`
// of them. The coefficients are scaled by 1 / sqrt(2) for 2:1 rectangles and clamped to the
// range of the pass before the kernel, as `inverse_transform_2d_add` does. Output `k` of the
// kernel for line `line` is `tmp[k * lines + line]`.
template<class R, class Kern>
void row_pass(
    int const* const coeffs,
    int* const tmp,
    int const lines,
    bool const scale_sqrt2,
    Round<R> const& round
) {
    constexpr size_t width = Kern::size;
    constexpr int lanes = lane_count<R>;
    for (int line = 0; line < lines; line += lanes) {
        [[gnu::uninitialized]] R in[width];
        [[gnu::uninitialized]] R out[width];
        load_transposed<R, width>(
            coeffs + (static_cast<ptrdiff_t>(line) * static_cast<ptrdiff_t>(width)),
            static_cast<ptrdiff_t>(width),
            in
        );
        for (size_t k = 0; k < width; ++k) {
            R value = in[k];
            if (scale_sqrt2) {
                value = scale_round_shift(
                    value,
                    static_cast<int>(inv_sqrt2_scale),
                    1 << (sqrt2_bits - 1),
                    sqrt2_bits
                );
            }
            in[k] = min(max(value, round.low), round.high);
        }
        Kern::apply(in, out, round);
        for (size_t k = 0; k < width; ++k) {
            store_values<R>(tmp + (static_cast<ptrdiff_t>(k) * lines) + line, out[k]);
        }
    }
}

// The outputs of a column pass as 16-bit values: they are clamped to bd + 1 bits.
[[nodiscard]] inline __m256i pack_residual(__m512i const value) {
    return _mm512_cvtsepi32_epi16(value);
}

[[nodiscard]] inline __m128i pack_residual(__m256i const value) {
    return _mm256_cvtsepi32_epi16(value);
}

// The 16-bit lane that each of 32 lanes copies, to repeat sixteen residuals twice.
[[nodiscard]] inline __m512i repeat_twice_indices() {
    return _mm512_set_epi16(
        15,
        15,
        14,
        14,
        13,
        13,
        12,
        12,
        11,
        11,
        10,
        10,
        9,
        9,
        8,
        8,
        7,
        7,
        6,
        6,
        5,
        5,
        4,
        4,
        3,
        3,
        2,
        2,
        1,
        1,
        0,
        0
    );
}

// `dst[0 .. repeat * lanes)` plus the residual `res` (16-bit, one per lane, each repeated
// `repeat` times), clamped to the sample range.
inline void add_clamped(
    Sample* const dst,
    __m256i const res,
    int const repeat,
    __m512i const max_value
) {
    if (repeat == 2) {
        __m512i const both =
            _mm512_permutexvar_epi16(repeat_twice_indices(), _mm512_castsi256_si512(res));
        __m512i sum = _mm512_add_epi16(zz_loadu_512(dst), both);
        sum = _mm512_max_epi16(sum, _mm512_setzero_si512());
        sum = _mm512_min_epi16(sum, max_value);
        zz_storeu_512(dst, sum);
    } else {
        __m256i sum = _mm256_add_epi16(yy_loadu_256(dst), res);
        sum = _mm256_max_epi16(sum, _mm256_setzero_si256());
        sum = _mm256_min_epi16(sum, _mm512_castsi512_si256(max_value));
        yy_storeu_256(dst, sum);
    }
}

// The eight lanes of a 256-bit pass are a block 8 wide, which repeats nothing.
inline void add_clamped(
    Sample* const dst,
    __m128i const res,
    [[maybe_unused]] int const repeat,
    __m512i const max_value
) {
    __m128i sum = _mm_add_epi16(xx_loadu_128(dst), res);
    sum = _mm_max_epi16(sum, _mm_setzero_si128());
    sum = _mm_min_epi16(sum, _mm512_castsi512_si128(max_value));
    xx_storeu_128(dst, sum);
}

// Where a column pass adds its output: each result repeats `repeat_x` times along the row and
// `repeat_y` times down the column.
struct ColumnTarget {
    PlaneView dest;
    int repeat_x;
    int repeat_y;
    Sample max_value;
};

// Adds the `height` output rows of a column pass to the destination, from column `column`.
template<class R, size_t height>
void add_rows(
    R const* const out,
    ColumnTarget const& target,
    int const column,
    __m512i const max_vector
) {
    for (size_t y = 0; y < height; ++y) {
        auto const res = pack_residual(out[y]);
        for (int r = 0; r < target.repeat_y; ++r) {
            Sample* const row =
                target.dest.data
                + (((static_cast<ptrdiff_t>(y) * target.repeat_y) + r) * target.dest.stride)
                + (static_cast<ptrdiff_t>(column) * target.repeat_x);
            add_clamped(row, res, target.repeat_x, max_vector);
        }
    }
}

// The pass down the columns (`Kern::size` is the coded height) over `columns` vectors of the
// row pass's `tmp`, one per lane, added to `dest`. Each result repeats `repeat_x` times along
// the row and `repeat_y` times down the column.
template<class R, class Kern>
void column_pass_add(
    int const* const tmp,
    int const columns,
    ColumnTarget const& target,
    Round<R> const& round
) {
    constexpr size_t height = Kern::size;
    constexpr int lanes = lane_count<R>;
    __m512i const max_vector = _mm512_set1_epi16(static_cast<int16_t>(target.max_value));
    for (int column = 0; column < columns; column += lanes) {
        [[gnu::uninitialized]] R in[height];
        [[gnu::uninitialized]] R out[height];
        load_transposed<R, height>(
            tmp + (static_cast<ptrdiff_t>(column) * static_cast<ptrdiff_t>(height)),
            static_cast<ptrdiff_t>(height),
            in
        );
        Kern::apply(in, out, round);
        add_rows<R, height>(out, target, column, max_vector);
    }
}

void transform_block(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    int* const tmp,
    Inverse2dParams const& params
) {
    size_t const index = to_index(params.tx_size);
    txfm::BlockShape const& shape = txfm::block_shapes[index];
    int const width = shape.coded_width;
    int const height = shape.coded_height;
    int const repeat_x = shape.width / width;
    int const repeat_y = shape.height / height;
    int const bd = bit_count(params.bit_depth);
    bool const scale_sqrt2 = shape.odd_log2_area;
    Kernel1d const row_kernel = inverse_direction_kernel(
        horizontal_kernels[to_index(params.tx_type)],
        width,
        params.use_ddt
    );
    Kernel1d const column_kernel = inverse_direction_kernel(
        vertical_kernels[to_index(params.tx_type)],
        height,
        params.use_ddt
    );
    // Intermediate values have bd + 8 bits; the column pass clamps to bd + 1.
    int const row_bound = 1 << (bd + 7);
    int const column_bound = 1 << bd;

    with_kernel(row_kernel, width, [&](auto kernel) {
        using Kern = decltype(kernel);
        if (height == 8) {
            row_pass<__m256i, Kern>(
                coeffs.data(),
                tmp,
                height,
                scale_sqrt2,
                make_round<__m256i>(first_shifts[index], -row_bound, row_bound - 1)
            );
        } else {
            row_pass<__m512i, Kern>(
                coeffs.data(),
                tmp,
                height,
                scale_sqrt2,
                make_round<__m512i>(first_shifts[index], -row_bound, row_bound - 1)
            );
        }
    });
    ColumnTarget const target{
        .dest = dest,
        .repeat_x = repeat_x,
        .repeat_y = repeat_y,
        .max_value = max_sample(params.bit_depth),
    };
    with_kernel(column_kernel, height, [&](auto kernel) {
        using Kern = decltype(kernel);
        if (width == 8) {
            column_pass_add<__m256i, Kern>(
                tmp,
                width,
                target,
                make_round<__m256i>(second_shifts[index], -column_bound, column_bound - 1)
            );
        } else {
            column_pass_add<__m512i, Kern>(
                tmp,
                width,
                target,
                make_round<__m512i>(second_shifts[index], -column_bound, column_bound - 1)
            );
        }
    });
}

template<size_t scratch_size>
void transform_with_scratch(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    Inverse2dParams const& params
) {
    [[gnu::uninitialized]] int tmp[scratch_size];
    transform_block(coeffs, dest, tmp, params);
}

} // namespace inv

} // namespace

} // namespace nyav2::avx512::txfm

namespace nyav2::avx512 {

void inverse_transform_2d_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    Inverse2dParams const& params
) {
    txfm::BlockShape const& shape = txfm::block_shapes[to_index(params.tx_size)];
    // A coded side of 4 leaves a pass with four lines, and 8 by 8 two passes of eight: those
    // run the AVX2 variant (the lossless 4x4 block is one, and AVX2 hands it to the scalar
    // kernel).
    if (shape.coded_width == 4 || shape.coded_height == 4
        || (shape.coded_width == 8 && shape.coded_height == 8)) {
        avx2::inverse_transform_2d_add(coeffs, dest, params);
        return;
    }
    // The coded block is the scratch between the passes.
    if (shape.coded_width * shape.coded_height <= 256) {
        txfm::inv::transform_with_scratch<256>(coeffs, dest, params);
    } else {
        txfm::inv::transform_with_scratch<1024>(coeffs, dest, params);
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
