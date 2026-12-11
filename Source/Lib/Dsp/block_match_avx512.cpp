// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause

// clang-format off
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (svt_sad_loop_kernel_avx2_intrin) and Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c (svt_sad_loop_kernel_avx512_intrin)
// clang-format on
//
// AVX-512 variants of the block-matching kernels in block_match.cpp, which are their
// specification. Samples are below 2^12.
//
// Written here, not ported, as the AVX2 variants are (block_match_avx2.cpp has the reasons):
// SVT-AV1's AVX-512 grid SADs (`svt_ext_all_sad_calculation_8x8_16x16_avx512` and kin in
// compute_sad_intrin_avx512.c) take 8-bit samples. The AVX2 variants widened to a register of
// 32 samples, which is four cells of a row, or 16 output samples of the downsampling:
//
// `sad_grid` sums the absolute differences of four cells' rows in 16-bit lanes (at most eight
// rows of values below 2^12 fit), pairs them into 32 bits with `madd`, and adds across the
// four 32-bit lanes of each 128-bit lane, which holds one cell. `downsample_2x2` adds the pairs
// of two rows with `madd` and narrows the 32-bit results with one truncating convert. A row
// that ends inside a register is loaded and stored under a mask. Blocks less than 32 samples
// wide (16 for the downsampling's output) run the AVX2 variants.
//
// `sad_grid_row` is the AVX2 routine on 512-bit registers: four cells, and up to eight
// horizontal positions, per accumulator. SVT-AV1's AVX-512 sad loop is 8-bit. A position loads
// exactly the samples its cells cover (a masked load when the row ends inside the register).
// Blocks narrower than 32 samples run `avx2::sad_grid_row`.

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(modernize-avoid-c-arrays, portability-simd-intrinsics)
namespace nyav2::avx512 {

namespace {

// Four cells, or a shorter tail, of `Positions` horizontal offsets. A full group loads 32
// samples; the tail loads `cells * 8`, which is exactly the reference columns position
// `Positions - 1` may read when the group is the last one on the row.
template<unsigned Positions>
void sad_grid_row_avx512_n(
    ConstPlaneView src,
    ConstPlaneView ref,
    int cell_rows,
    std::span<uint32_t> sads
) {
    __m512i const ones = _mm512_set1_epi16(1);
    __m512i const gather = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    int const cols = src.width / sad_grid_cell_width;
    int const cell_row_count = src.height / cell_rows;
    ptrdiff_t const grid = static_cast<ptrdiff_t>(cols) * cell_row_count;
    for (int r = 0; r < cell_row_count; ++r) {
        Sample const* const src_base = src.data + (src.stride * cell_rows * r);
        Sample const* const ref_base = ref.data + (ref.stride * cell_rows * r);
        for (int c = 0; c < cols; c += 4) {
            int const cells = std::min(4, cols - c);
            auto const count =
                static_cast<size_t>(cells) * static_cast<size_t>(sad_grid_cell_width);
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            __m512i acc[Positions];
            for (unsigned p = 0; p < Positions; ++p) {
                acc[p] = _mm512_setzero_si512();
            }
            // Two loops, not a lambda that returns a register: in the jumbo build that return
            // is compiled without AVX-512 and changes the ABI.
            if (cells == 4) {
                for (int y = 0; y < cell_rows; ++y) {
                    __m512i const samples = zz_loadu_512(src_base + (y * src.stride) + x);
                    Sample const* const row = ref_base + (y * ref.stride) + x;
                    for (unsigned p = 0; p < Positions; ++p) {
                        __m512i const reference = zz_loadu_512(row + p);
                        acc[p] = _mm512_add_epi16(
                            acc[p],
                            _mm512_abs_epi16(_mm512_sub_epi16(samples, reference))
                        );
                    }
                }
            } else {
                for (int y = 0; y < cell_rows; ++y) {
                    __m512i const samples =
                        zz_loadu_mask_16(src_base + (y * src.stride) + x, count);
                    Sample const* const row = ref_base + (y * ref.stride) + x;
                    for (unsigned p = 0; p < Positions; ++p) {
                        __m512i const reference = zz_loadu_mask_16(row + p, count);
                        acc[p] = _mm512_add_epi16(
                            acc[p],
                            _mm512_abs_epi16(_mm512_sub_epi16(samples, reference))
                        );
                    }
                }
            }
            uint32_t* out = sads.data() + static_cast<size_t>((r * cols) + c);
            auto const mask = static_cast<__mmask8>(lanes_mask_32(static_cast<size_t>(cells)));
            for (unsigned p = 0; p < Positions; ++p) {
                __m512i const pairs = _mm512_madd_epi16(acc[p], ones);
                __m512i const quads = _mm512_add_epi32(pairs, _mm512_bsrli_epi128(pairs, 8));
                __m512i const totals = _mm512_add_epi32(quads, _mm512_bsrli_epi128(quads, 4));
                __m128i const four =
                    _mm512_castsi512_si128(_mm512_permutexvar_epi32(gather, totals));
                _mm_mask_storeu_epi32(out, mask, four);
                out += grid;
            }
        }
    }
}

} // namespace

void sad_grid(ConstPlaneView src, ConstPlaneView ref, int cell_rows, std::span<uint32_t> sads) {
    if (src.width < 4 * sad_grid_cell_width) {
        avx2::sad_grid(src, ref, cell_rows, sads);
        return;
    }
    __m512i const ones = _mm512_set1_epi16(1);
    // The first 32-bit lane of each of the four 128-bit lanes, to the low 128 bits.
    __m512i const gather = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    int const cols = src.width / sad_grid_cell_width;
    int const rows = src.height / cell_rows;
    uint32_t* out = sads.data();
    for (int r = 0; r < rows; ++r) {
        Sample const* const a = src.data + (src.stride * cell_rows * r);
        Sample const* const b = ref.data + (ref.stride * cell_rows * r);
        // Four cells at a time, the last group's samples under a mask.
        for (int c = 0; c < cols; c += 4) {
            int const cells = std::min(4, cols - c);
            auto const count =
                static_cast<size_t>(cells) * static_cast<size_t>(sad_grid_cell_width);
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            __m512i sum = _mm512_setzero_si512();
            auto const rows_sum = [&] [[gnu::always_inline]] (auto const& load) {
                for (int y = 0; y < cell_rows; ++y) {
                    __m512i const va = load(a + (y * src.stride) + x);
                    __m512i const vb = load(b + (y * ref.stride) + x);
                    sum = _mm512_add_epi16(sum, _mm512_abs_epi16(_mm512_sub_epi16(va, vb)));
                }
            };
            if (cells == 4) {
                rows_sum([](Sample const* p) {
                    return zz_loadu_512(p);
                });
            } else {
                rows_sum([count](Sample const* p) {
                    return zz_loadu_mask_16(p, count);
                });
            }
            // One cell per 128-bit lane: add its four 32-bit lanes.
            __m512i const pairs = _mm512_madd_epi16(sum, ones);
            __m512i const quads = _mm512_add_epi32(pairs, _mm512_bsrli_epi128(pairs, 8));
            __m512i const totals = _mm512_add_epi32(quads, _mm512_bsrli_epi128(quads, 4));
            __m128i const four = _mm512_castsi512_si128(_mm512_permutexvar_epi32(gather, totals));
            _mm_mask_storeu_epi32(
                out,
                static_cast<__mmask8>(lanes_mask_32(static_cast<size_t>(cells))),
                four
            );
            out += cells;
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
    if (src.width < 4 * sad_grid_cell_width) {
        avx2::sad_grid_row(src, ref, cell_rows, positions, sads);
        return;
    }
    if (positions == 1) {
        ConstPlaneView const one(ref.data, ref.stride, src.width, src.height);
        avx512::sad_grid(src, one, cell_rows, sads);
        return;
    }
    switch (positions) {
    case 2:
        sad_grid_row_avx512_n<2>(src, ref, cell_rows, sads);
        return;
    case 3:
        sad_grid_row_avx512_n<3>(src, ref, cell_rows, sads);
        return;
    case 4:
        sad_grid_row_avx512_n<4>(src, ref, cell_rows, sads);
        return;
    case 5:
        sad_grid_row_avx512_n<5>(src, ref, cell_rows, sads);
        return;
    case 6:
        sad_grid_row_avx512_n<6>(src, ref, cell_rows, sads);
        return;
    case 7:
        sad_grid_row_avx512_n<7>(src, ref, cell_rows, sads);
        return;
    case 8:
        sad_grid_row_avx512_n<8>(src, ref, cell_rows, sads);
        return;
    default:
        nyav2::sad_grid_row(src, ref, cell_rows, positions, sads);
        return;
    }
}

void downsample_2x2(ConstPlaneView src, PlaneView dst) {
    if (dst.width < 16) {
        avx2::downsample_2x2(src, dst);
        return;
    }
    __m512i const ones = _mm512_set1_epi16(1);
    __m512i const two = _mm512_set1_epi32(2);
    for (int r = 0; r < dst.height; ++r) {
        Sample const* const top = src.data + (src.stride * 2 * r);
        Sample const* const bottom = top + src.stride;
        Sample* const out = dst.data + (r * dst.stride);
        // Sixteen outputs from 32 columns of both rows; the last group's under a mask.
        auto const sixteen = [&](__m512i top_row, __m512i bottom_row) {
            __m512i const s = _mm512_add_epi32(
                _mm512_madd_epi16(top_row, ones),
                _mm512_madd_epi16(bottom_row, ones)
            );
            return _mm512_srli_epi32(_mm512_add_epi32(s, two), 2);
        };
        int c = 0;
        for (; c + 16 <= dst.width; c += 16) {
            ptrdiff_t const x = ptrdiff_t{2} * c;
            __m256i const narrowed =
                _mm512_cvtepi32_epi16(sixteen(zz_loadu_512(top + x), zz_loadu_512(bottom + x)));
            yy_storeu_256(out + c, narrowed);
        }
        if (c < dst.width) {
            int const columns = dst.width - c;
            auto const count = 2 * static_cast<size_t>(columns);
            ptrdiff_t const x = ptrdiff_t{2} * c;
            _mm512_mask_cvtepi32_storeu_epi16(
                out + c,
                lanes_mask_32(static_cast<size_t>(columns)),
                sixteen(zz_loadu_mask_16(top + x, count), zz_loadu_mask_16(bottom + x, count))
            );
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(modernize-avoid-c-arrays, portability-simd-intrinsics)
