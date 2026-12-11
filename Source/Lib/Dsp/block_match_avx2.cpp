// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (svt_sad_loop_kernel_avx2_intrin, svt_ext_all_sad_calculation_8x8_16x16_avx2)
// clang-format on
//
// AVX2 variants of the block-matching kernels in block_match.cpp, which are their
// specification. Samples are below 2^12.
//
// Written here, not ported: SVT-AV1 has no 16-bit counterpart that fits. Its grid SADs
// (`svt_ext_all_sad_calculation_8x8_16x16_avx2` and kin) take 8-bit samples through
// `_mm256_sad_epu8`, and calling its 16-bit `sad_kernel_8xm_16bit_avx2` once per cell
// reduces every cell on its own, which ran at half this speed (nyav2-kernel-bench
// `sad_grid_64x64_rows8`: 2.5 times scalar against 4.7). Its `svt_aom_downsample_2d_avx2`
// is 8-bit as well, and widened to 16 bits its `hadd` sums ran at 3.7 times scalar against
// 4.8 for the `madd` pairs below (ticket 67's report).
//
// `sad_grid` sums the absolute differences of a cell's rows in 16-bit lanes (at most eight rows
// of values below 2^12 fit), then pairs them into 32 bits with `madd` and adds across each half
// of a register, which holds one cell. `downsample_2x2` adds the sample pairs of two rows with
// `madd` as well.
//
// `sad_grid_row` is that reduction for several horizontally adjacent positions. SVT-AV1 scores
// eight positions per call with `mpsadbw` (`svt_sad_loop_kernel_avx2_intrin` when the block is
// 8 wide, and `svt_ext_all_sad_calculation_8x8_16x16_avx2`). Those kernels take 8-bit samples
// and read one byte past the window. Here the source row is loaded once and each position loads
// exactly its own reference samples (16 for two cells, 8 for the last cell), then the same
// 16-bit absolute difference as `sad_grid`. A single position calls `sad_grid`.

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(modernize-avoid-c-arrays, portability-simd-intrinsics)
namespace nyav2::avx2 {

namespace {

// The 16-bit sums of |a - b| over the `rows` rows of two cells side by side (16 columns).
__m256i cell_pair(
    Sample const* a,
    ptrdiff_t a_stride,
    Sample const* b,
    ptrdiff_t b_stride,
    int rows
) {
    __m256i sum = _mm256_setzero_si256();
    for (int y = 0; y < rows; ++y) {
        sum = _mm256_add_epi16(
            sum,
            _mm256_abs_epi16(
                _mm256_sub_epi16(yy_loadu_256(a + (y * a_stride)), yy_loadu_256(b + (y * b_stride)))
            )
        );
    }
    return sum;
}

// The same for one cell (eight columns), in the low half.
__m128i cell(Sample const* a, ptrdiff_t a_stride, Sample const* b, ptrdiff_t b_stride, int rows) {
    __m128i sum = _mm_setzero_si128();
    for (int y = 0; y < rows; ++y) {
        __m128i const x = xx_loadu_128(a + (y * a_stride));
        __m128i const z = xx_loadu_128(b + (y * b_stride));
        sum = _mm_add_epi16(sum, _mm_abs_epi16(_mm_sub_epi16(x, z)));
    }
    return sum;
}

// The pointers of one cell-row group. A helper stays under the six-parameter limit.
struct RowGroup {
    Sample const* src = nullptr;
    ptrdiff_t src_stride = 0;
    Sample const* ref = nullptr;
    ptrdiff_t ref_stride = 0;
    int cell_rows = 0;
    uint32_t* out = nullptr;
    ptrdiff_t grid = 0;
};

// Two cells (16 samples) of `Positions` horizontal offsets. Position `p` reads samples
// [p, p + 16), which stays inside a reference that is `src.width + positions - 1` wide when
// the 16 samples start on a cell pair of `src`.
template<unsigned Positions>
void sad_grid_row_pair(RowGroup group, __m256i const ones) {
    __m256i acc[Positions];
    for (unsigned p = 0; p < Positions; ++p) {
        acc[p] = _mm256_setzero_si256();
    }
    for (int y = 0; y < group.cell_rows; ++y) {
        __m256i const samples = yy_loadu_256(group.src + (y * group.src_stride));
        Sample const* const row = group.ref + (y * group.ref_stride);
        for (unsigned p = 0; p < Positions; ++p) {
            __m256i const reference = yy_loadu_256(row + p);
            acc[p] =
                _mm256_add_epi16(acc[p], _mm256_abs_epi16(_mm256_sub_epi16(samples, reference)));
        }
    }
    uint32_t* out = group.out;
    for (unsigned p = 0; p < Positions; ++p) {
        __m256i const pairs = _mm256_madd_epi16(acc[p], ones);
        __m256i const totals = _mm256_hadd_epi32(_mm256_hadd_epi32(pairs, pairs), pairs);
        out[0] = static_cast<uint32_t>(_mm256_extract_epi32(totals, 0));
        out[1] = static_cast<uint32_t>(_mm256_extract_epi32(totals, 4));
        out += group.grid;
    }
}

// One cell (eight samples). The load is exactly those eight; position `p` reads [p, p + 8).
template<unsigned Positions>
void sad_grid_row_cell(RowGroup group, __m128i const ones) {
    __m128i acc[Positions];
    for (unsigned p = 0; p < Positions; ++p) {
        acc[p] = _mm_setzero_si128();
    }
    for (int y = 0; y < group.cell_rows; ++y) {
        __m128i const samples = xx_loadu_128(group.src + (y * group.src_stride));
        Sample const* const row = group.ref + (y * group.ref_stride);
        for (unsigned p = 0; p < Positions; ++p) {
            __m128i const reference = xx_loadu_128(row + p);
            acc[p] = _mm_add_epi16(acc[p], _mm_abs_epi16(_mm_sub_epi16(samples, reference)));
        }
    }
    uint32_t* out = group.out;
    for (unsigned p = 0; p < Positions; ++p) {
        __m128i const pairs = _mm_madd_epi16(acc[p], ones);
        __m128i const totals = _mm_hadd_epi32(_mm_hadd_epi32(pairs, pairs), pairs);
        *out = static_cast<uint32_t>(_mm_cvtsi128_si32(totals));
        out += group.grid;
    }
}

template<unsigned Positions>
void sad_grid_row_n(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) {
    __m256i const ones = _mm256_set1_epi16(1);
    int const cols = src.width / sad_grid_cell_width;
    int const cell_row_count = src.height / cell_rows;
    ptrdiff_t const grid = static_cast<ptrdiff_t>(cols) * cell_row_count;
    for (int r = 0; r < cell_row_count; ++r) {
        Sample const* const src_base = src.data + (src.stride * cell_rows * r);
        Sample const* const ref_base = ref.data + (ref.stride * cell_rows * r);
        int c = 0;
        for (; c + 2 <= cols; c += 2) {
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            sad_grid_row_pair<Positions>(
                {
                    .src = src_base + x,
                    .src_stride = src.stride,
                    .ref = ref_base + x,
                    .ref_stride = ref.stride,
                    .cell_rows = cell_rows,
                    .out = sads.data() + static_cast<size_t>((r * cols) + c),
                    .grid = grid,
                },
                ones
            );
        }
        if (c < cols) {
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            sad_grid_row_cell<Positions>(
                {
                    .src = src_base + x,
                    .src_stride = src.stride,
                    .ref = ref_base + x,
                    .ref_stride = ref.stride,
                    .cell_rows = cell_rows,
                    .out = sads.data() + static_cast<size_t>((r * cols) + c),
                    .grid = grid,
                },
                _mm256_castsi256_si128(ones)
            );
        }
    }
}

} // namespace

void sad_grid(ConstPlaneView src, ConstPlaneView ref, int cell_rows, std::span<uint32_t> sads) {
    __m256i const ones = _mm256_set1_epi16(1);
    // Cells 0, 2, 4, 6 come out of the reduction in the low lane and 1, 3, 5, 7 in the high one.
    __m256i const order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int const cols = src.width / sad_grid_cell_width;
    int const rows = src.height / cell_rows;
    uint32_t* out = sads.data();
    for (int r = 0; r < rows; ++r) {
        Sample const* const a = src.data + (src.stride * cell_rows * r);
        Sample const* const b = ref.data + (ref.stride * cell_rows * r);
        auto const pair_sums = [&](int c) {
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            return _mm256_madd_epi16(
                cell_pair(a + x, src.stride, b + x, ref.stride, cell_rows),
                ones
            );
        };
        int c = 0;
        // Eight cells at a time: three rounds of pairwise sums leave one sum per cell.
        for (; c + 8 <= cols; c += 8) {
            __m256i const s01 = pair_sums(c);
            __m256i const s23 = pair_sums(c + 2);
            __m256i const s45 = pair_sums(c + 4);
            __m256i const s67 = pair_sums(c + 6);
            __m256i const h =
                _mm256_hadd_epi32(_mm256_hadd_epi32(s01, s23), _mm256_hadd_epi32(s45, s67));
            yy_storeu_256(out, _mm256_permutevar8x32_epi32(h, order));
            out += 8;
        }
        for (; c + 2 <= cols; c += 2) {
            __m256i const s = pair_sums(c);
            __m256i const h = _mm256_hadd_epi32(_mm256_hadd_epi32(s, s), s);
            out[0] = static_cast<uint32_t>(_mm256_extract_epi32(h, 0));
            out[1] = static_cast<uint32_t>(_mm256_extract_epi32(h, 4));
            out += 2;
        }
        if (c < cols) {
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            __m128i const s = _mm_madd_epi16(
                cell(a + x, src.stride, b + x, ref.stride, cell_rows),
                _mm256_castsi256_si128(ones)
            );
            __m128i const h = _mm_hadd_epi32(_mm_hadd_epi32(s, s), s);
            *out = static_cast<uint32_t>(_mm_cvtsi128_si32(h));
            ++out;
        }
    }
}

void sad_grid_row(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    int positions,
    std::span<uint32_t> sads
) {
    if (positions == 1) {
        ConstPlaneView const one(ref.data, ref.stride, src.width, src.height);
        avx2::sad_grid(src, one, cell_rows, sads);
        return;
    }
    switch (positions) {
    case 2:
        sad_grid_row_n<2>(src, ref, cell_rows, sads);
        return;
    case 3:
        sad_grid_row_n<3>(src, ref, cell_rows, sads);
        return;
    case 4:
        sad_grid_row_n<4>(src, ref, cell_rows, sads);
        return;
    case 5:
        sad_grid_row_n<5>(src, ref, cell_rows, sads);
        return;
    case 6:
        sad_grid_row_n<6>(src, ref, cell_rows, sads);
        return;
    case 7:
        sad_grid_row_n<7>(src, ref, cell_rows, sads);
        return;
    case 8:
        sad_grid_row_n<8>(src, ref, cell_rows, sads);
        return;
    default:
        // Contracts are off in the timing build. The search only passes 1..8.
        nyav2::sad_grid_row(src, ref, cell_rows, positions, sads);
        return;
    }
}

void downsample_2x2(ConstPlaneView src, PlaneView dst) {
    __m256i const ones = _mm256_set1_epi16(1);
    __m256i const two = _mm256_set1_epi32(2);
    for (int r = 0; r < dst.height; ++r) {
        Sample const* const top = src.data + (src.stride * 2 * r);
        Sample const* const bottom = top + src.stride;
        Sample* const out = dst.data + (r * dst.stride);
        // The pair sums of 2c and 2c + 1 in both rows, rounded: eight outputs from 16 columns.
        auto const eight = [&](int c) {
            ptrdiff_t const x = ptrdiff_t{2} * c;
            __m256i const s = _mm256_add_epi32(
                _mm256_madd_epi16(yy_loadu_256(top + x), ones),
                _mm256_madd_epi16(yy_loadu_256(bottom + x), ones)
            );
            return _mm256_srli_epi32(_mm256_add_epi32(s, two), 2);
        };
        int c = 0;
        for (; c + 16 <= dst.width; c += 16) {
            // packus interleaves the lanes of its two inputs; the permute puts them in order.
            __m256i const packed = _mm256_packus_epi32(eight(c), eight(c + 8));
            yy_storeu_256(out + c, _mm256_permute4x64_epi64(packed, 0xD8));
        }
        if (c + 8 <= dst.width) {
            __m256i const packed =
                _mm256_permute4x64_epi64(_mm256_packus_epi32(eight(c), eight(c)), 0xD8);
            xx_storeu_128(out + c, _mm256_castsi256_si128(packed));
            c += 8;
        }
        for (; c < dst.width; ++c) {
            ptrdiff_t const x = ptrdiff_t{2} * c;
            uint32_t const sum = uint32_t{top[x]} + top[x + 1] + bottom[x] + bottom[x + 1];
            out[c] = static_cast<Sample>((sum + 2) >> 2U);
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(modernize-avoid-c-arrays, portability-simd-intrinsics)
