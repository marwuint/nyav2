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

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/synonyms_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX-512 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
namespace nyav2::avx512 {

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

// NOLINTEND(portability-simd-intrinsics)
