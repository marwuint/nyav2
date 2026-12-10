// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/x86/highbd_inv_txfm_avx2.c (inv_txfm_avx2,
// inv_transform_1d_avx2, inv_txfm_dct2_size{4,8,16,32}_avx2, inv_txfm_idtx_size*_avx2,
// inv_txfm_{adst,fdst,ddtx,fddt}_size*_avx2)
//
// AVX2 variant of `inverse_transform_2d_add` (inverse_2d.cpp is its specification). SVT-AV1's
// inverse transforms are AV1's butterflies, and its AVX2 ones are lowbd/highbd versions of
// those, so as for the forward transform (forward_avx2.cpp) the port is AVM's AVX2 file. What
// it changes:
// - AVM's 1D kernels are separate, hand-unrolled functions per size. Here each is one template
//   with the same arithmetic, the even/odd split of the scalar kernel (the sums of the odd
//   inputs against the odd rows, added to and subtracted from the even half's outputs).
// - Vectors run along the 8 (or 4) lines of a pass, as in AVM, which transposes the
//   coefficients on the way in. The row pass writes its result, in registers, straight into the
//   layout the column pass loads; there is no block of 32-bit residuals. AVM runs both passes
//   on int buffers the size of a 32x32 block and then a third loop over a 64-wide or 64-high
//   block that copies it out doubled and a fourth that adds to the picture. Here the column
//   pass adds each output row to the destination as it makes it, repeating each result twice
//   along a 64-sample side, in 16-bit arithmetic.
// - The scratch between the passes is the coded block, on the stack, never cleared.
// - 8 to 12 bits take the same paths: the sums are the scalar's `int` sums.
// - The lossless Walsh-Hadamard transform calls the scalar one.

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Transform/dct2_size64.hpp"
#include "Transform/inverse_1d.hpp"
#include "Transform/inverse_2d.hpp"
#include "Transform/sqrt2.hpp"
#include "Transform/transform_avx2.hpp"
#include "Transform/tx_kernels.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

using namespace txfm;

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
        case 4:
            f(Dct2<4>{});
            return;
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
        case 4:
            f(Idtx<4>{});
            return;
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
        switch (size) {
        case 4:
            f(MatrixKernel<4, Kernel1d::Adst>{});
            return;
        case 8:
            f(MatrixKernel<8, Kernel1d::Adst>{});
            return;
        default:
            f(MatrixKernel<16, Kernel1d::Adst>{});
            return;
        }
    case Kernel1d::Fdst:
        switch (size) {
        case 4:
            f(MatrixKernel<4, Kernel1d::Fdst>{});
            return;
        case 8:
            f(MatrixKernel<8, Kernel1d::Fdst>{});
            return;
        default:
            f(MatrixKernel<16, Kernel1d::Fdst>{});
            return;
        }
    case Kernel1d::Ddtx:
        switch (size) {
        case 4:
            f(MatrixKernel<4, Kernel1d::Ddtx>{});
            return;
        case 8:
            f(MatrixKernel<8, Kernel1d::Ddtx>{});
            return;
        default:
            f(MatrixKernel<16, Kernel1d::Ddtx>{});
            return;
        }
    case Kernel1d::Fddt:
        switch (size) {
        case 4:
            f(MatrixKernel<4, Kernel1d::Fddt>{});
            return;
        case 8:
            f(MatrixKernel<8, Kernel1d::Fddt>{});
            return;
        default:
            f(MatrixKernel<16, Kernel1d::Fddt>{});
            return;
        }
    }
}

template<class R>
void store_values(int* const dst, R const value) {
    if constexpr (is_wide<R>) {
        yy_storeu_256(dst, value);
    } else {
        xx_storeu_128(dst, value);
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
[[nodiscard]] inline __m128i pack_residual(__m256i const value) {
    return _mm_packs_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
}

[[nodiscard]] inline __m128i pack_residual(__m128i const value) {
    return _mm_packs_epi32(value, value);
}

// `dst[0 .. repeat * lanes)` plus the residual `res` (16-bit, one per lane, each repeated
// `repeat` times), clamped to the sample range.
template<class R>
void add_clamped(Sample* const dst, __m128i const res, int const repeat, __m128i const max_value) {
    __m128i const zero = _mm_setzero_si128();
    if (repeat == 2) {
        __m128i const low = _mm_unpacklo_epi16(res, res);
        if constexpr (is_wide<R>) {
            __m128i const high = _mm_unpackhi_epi16(res, res);
            __m256i sum = _mm256_add_epi16(yy_loadu_256(dst), yy_set_m128i(high, low));
            sum = _mm256_max_epi16(sum, _mm256_setzero_si256());
            sum = _mm256_min_epi16(sum, yy_set_m128i(max_value, max_value));
            yy_storeu_256(dst, sum);
        } else {
            __m128i sum = _mm_add_epi16(xx_loadl_64(dst), low);
            sum = _mm_min_epi16(_mm_max_epi16(sum, zero), max_value);
            xx_storel_64(dst, sum);
        }
    } else if constexpr (is_wide<R>) {
        __m128i sum = _mm_add_epi16(xx_loadu_128(dst), res);
        sum = _mm_min_epi16(_mm_max_epi16(sum, zero), max_value);
        xx_storeu_128(dst, sum);
    } else {
        __m128i sum = _mm_add_epi16(xx_loadl_64(dst), res);
        sum = _mm_min_epi16(_mm_max_epi16(sum, zero), max_value);
        xx_storel_64(dst, sum);
    }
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
    __m128i const max_vector
) {
    for (size_t y = 0; y < height; ++y) {
        __m128i const res = pack_residual(out[y]);
        for (int r = 0; r < target.repeat_y; ++r) {
            Sample* const row =
                target.dest.data
                + (((static_cast<ptrdiff_t>(y) * target.repeat_y) + r) * target.dest.stride)
                + (static_cast<ptrdiff_t>(column) * target.repeat_x);
            add_clamped<R>(row, res, target.repeat_x, max_vector);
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
    __m128i const max_vector = _mm_set1_epi16(static_cast<int16_t>(target.max_value));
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
    BlockShape const& shape = block_shapes[index];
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
        if (height == 4) {
            row_pass<__m128i, Kern>(
                coeffs.data(),
                tmp,
                height,
                scale_sqrt2,
                make_round<__m128i>(first_shifts[index], -row_bound, row_bound - 1)
            );
        } else {
            row_pass<__m256i, Kern>(
                coeffs.data(),
                tmp,
                height,
                scale_sqrt2,
                make_round<__m256i>(first_shifts[index], -row_bound, row_bound - 1)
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
        if (width == 4) {
            column_pass_add<__m128i, Kern>(
                tmp,
                width,
                target,
                make_round<__m128i>(second_shifts[index], -column_bound, column_bound - 1)
            );
        } else {
            column_pass_add<__m256i, Kern>(
                tmp,
                width,
                target,
                make_round<__m256i>(second_shifts[index], -column_bound, column_bound - 1)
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

void inverse_transform_2d_add(
    std::span<Coeff const> const coeffs,
    PlaneView const dest,
    Inverse2dParams const& params
) {
    if (params.lossless) {
        nyav2::inverse_transform_2d_add(coeffs, dest, params);
        return;
    }
    // The coded block is the scratch between the passes.
    BlockShape const& shape = block_shapes[to_index(params.tx_size)];
    if (shape.coded_width * shape.coded_height <= 256) {
        inv::transform_with_scratch<256>(coeffs, dest, params);
    } else {
        inv::transform_with_scratch<1024>(coeffs, dest, params);
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
