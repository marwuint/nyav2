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

#include "Common/sample.hpp"
#include "Dsp/block_match.hpp"
#include "Dsp/synonyms_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The intrinsics are the point of an AVX2 file: x86 SIMD by design.
// NOLINTBEGIN(portability-simd-intrinsics)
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

// NOLINTEND(portability-simd-intrinsics)
