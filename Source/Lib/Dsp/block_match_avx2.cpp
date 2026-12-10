// Copyright(c) 2019 Intel Corporation.
// SPDX-License-Identifier: BSD-2-Clause
// Derived from svt-av1: Source/Lib/ASM_AVX2/compute_sad_intrin_avx2.c (sad_final_8_val_avx2,
// sad_kernel_8xm_16bit_avx2), Source/Lib/ASM_AVX2/transforms_intrin_avx2.c (compute_sum,
// svt_aom_downsample_2d_avx2)
//
// AVX2 variants of the block-matching kernels in block_match.cpp, which are their
// specification. Samples are below 2^12.
//
// What the port changes:
// - `sad_kernel_8xm_16bit_avx2` is upstream's 16-bit SAD of a block 8 wide; a grid cell is
//   one such block, so `sad_grid` calls it once per cell. Strides are `ptrdiff_t` and
//   pointers are `const`. Nothing else differs: `min`, `max` and a saturating subtract give
//   |a - b| exactly for samples below 2^12, and the unpacks against zero widen it to 32 bits.
// - `svt_aom_downsample_2d_avx2` is upstream's 8-bit routine for a decimation step of 2, which
//   is the only step `downsample_2x2` takes (the parameter is gone, which brings the routine
//   to six). Samples are 16 bits wide, so upstream's `unpack` of bytes to words is gone, a
//   load is 16 samples instead of 32, and a row pair sums to at most 2 * 4095 and a 2x2
//   block to 4 * 4095 + 2, which a signed 16-bit lane holds. `compute_sum` takes four loads
//   (32 samples of each row) and returns 16 outputs, in order: a 256-bit `hadd` works within
//   each 128-bit lane, which the final `permute4x64` undoes (upstream's `packus` of the two
//   lanes did that).
// - Upstream loads a whole vector past the end of a row and copies `count` bytes of the
//   result for the last columns. The tests reject reads outside the view, so the last
//   columns are handled in steps of 8, 4, 2 and 1 outputs by narrower loads of the same sum.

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

uint32_t sad_final_8_val_avx2(__m256i const sad) {
    __m128i const sad_lo = _mm256_castsi256_si128(sad);
    __m128i const sad_hi = _mm256_extracti128_si256(sad, 1);
    __m128i const sum = _mm_add_epi32(sad_lo, sad_hi);
    __m128i const sum_hi = _mm_srli_si128(sum, 8);
    __m128i const d = _mm_add_epi32(sum, sum_hi);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(d))
           + static_cast<uint32_t>(_mm_extract_epi32(d, 1));
}

uint32_t sad_kernel_8xm_16bit_avx2(
    Sample const* src, // input parameter, source samples Ptr
    ptrdiff_t const src_stride, // input parameter, source stride
    Sample const* ref, // input parameter, reference samples Ptr
    ptrdiff_t const ref_stride, // input parameter, reference stride
    uint32_t const height, // input parameter, block height (M), even
    uint32_t const width // input parameter, block width (N), 8
) {
    (void)width;
    __m256i sad = _mm256_setzero_si256();
    __m256i const zero = _mm256_setzero_si256();

    for (uint32_t y = 0; y < height; y += 2) {
        __m256i const src0 = yy_loadu2_128(src + src_stride, src);
        __m256i const ref0 = yy_loadu2_128(ref + ref_stride, ref);

        __m256i const min = _mm256_min_epu16(src0, ref0);
        __m256i const max = _mm256_max_epu16(src0, ref0);
        __m256i const sad_tmp = _mm256_subs_epu16(max, min);

        __m256i const diff_l = _mm256_unpacklo_epi16(sad_tmp, zero);
        __m256i const diff_h = _mm256_unpackhi_epi16(sad_tmp, zero);

        __m256i const diff = _mm256_add_epi32(diff_l, diff_h);
        sad = _mm256_add_epi32(sad, diff);

        src += 2 * src_stride;
        ref += 2 * ref_stride;
    }

    return sad_final_8_val_avx2(sad);
}

// The rounded 2x2 averages of 32 columns of two rows, in order: 16 samples. `in_lo` and
// `in_hi` are the first and last 16 columns of one row, `prev_*` those of the row above.
__m256i compute_sum(
    __m256i const in_lo,
    __m256i const in_hi,
    __m256i const prev_lo,
    __m256i const prev_hi
) {
    __m256i const round_2 = _mm256_set1_epi16(2);

    __m256i sum =
        _mm256_add_epi16(_mm256_hadd_epi16(prev_lo, prev_hi), _mm256_hadd_epi16(in_lo, in_hi));
    sum = _mm256_add_epi16(sum, round_2);
    sum = _mm256_srli_epi16(sum, 2);

    return _mm256_permute4x64_epi64(sum, 0xD8);
}

// The same for 16 columns, in 128-bit registers: eight samples. Four columns of a register
// that holds fewer give four, two or one valid samples in the low lanes.
__m128i compute_sum_128(
    __m128i const in_lo,
    __m128i const in_hi,
    __m128i const prev_lo,
    __m128i const prev_hi
) {
    __m128i const round_2 = _mm_set1_epi16(2);

    __m128i sum = _mm_add_epi16(_mm_hadd_epi16(prev_lo, prev_hi), _mm_hadd_epi16(in_lo, in_hi));
    sum = _mm_add_epi16(sum, round_2);
    return _mm_srli_epi16(sum, 2);
}

// The last `count` outputs of a row pair, `count` below 16, in steps of 8, 4, 2 and 1 outputs.
// `prev_in_line` and `in_ptr` point at the first of them.
void downsample_tail(
    Sample const* prev_in_line,
    Sample const* in_ptr,
    Sample* out_ptr,
    uint32_t count
) {
    if ((count & 8U) != 0) {
        __m128i const sum = compute_sum_128(
            xx_loadu_128(in_ptr),
            xx_loadu_128(in_ptr + 8),
            xx_loadu_128(prev_in_line),
            xx_loadu_128(prev_in_line + 8)
        );
        xx_storeu_128(out_ptr, sum);
        prev_in_line += 16;
        in_ptr += 16;
        out_ptr += 8;
    }
    if ((count & 4U) != 0) {
        __m128i const in = xx_loadu_128(in_ptr);
        __m128i const prev = xx_loadu_128(prev_in_line);
        xx_storel_64(out_ptr, compute_sum_128(in, in, prev, prev));
        prev_in_line += 8;
        in_ptr += 8;
        out_ptr += 4;
    }
    if ((count & 2U) != 0) {
        __m128i const in = xx_loadl_64(in_ptr);
        __m128i const prev = xx_loadl_64(prev_in_line);
        xx_storel_32(out_ptr, compute_sum_128(in, in, prev, prev));
        prev_in_line += 4;
        in_ptr += 4;
        out_ptr += 2;
    }
    if ((count & 1U) != 0) {
        __m128i const in = xx_loadl_32(in_ptr);
        __m128i const prev = xx_loadl_32(prev_in_line);
        *out_ptr = static_cast<Sample>(_mm_extract_epi16(compute_sum_128(in, in, prev, prev), 0));
    }
}

void svt_aom_downsample_2d_avx2(
    Sample const* input_samples, // input parameter, input samples Ptr
    ptrdiff_t const input_stride, // input parameter, input stride
    int const input_area_width, // input parameter, input area width, even
    int const input_area_height, // input parameter, input area height, even
    Sample* decim_samples, // output parameter, decimated samples Ptr
    ptrdiff_t const decim_stride // input parameter, output stride
) {
    ptrdiff_t const input_stripe_stride = input_stride * 2;
    Sample const* in_ptr = input_samples;
    Sample* out_ptr = decim_samples;
    int const width_align32 = input_area_width - (input_area_width % 32);

    in_ptr += input_stride;
    for (int vert_idx = 1; vert_idx < input_area_height; vert_idx += 2) {
        Sample const* prev_in_line = in_ptr - input_stride;
        int decim_horizontal_index = 0;
        for (int horiz_idx = 0; horiz_idx < width_align32; horiz_idx += 32) {
            __m256i const prev_lo = yy_loadu_256(prev_in_line + horiz_idx);
            __m256i const prev_hi = yy_loadu_256(prev_in_line + horiz_idx + 16);
            __m256i const in_lo = yy_loadu_256(in_ptr + horiz_idx);
            __m256i const in_hi = yy_loadu_256(in_ptr + horiz_idx + 16);
            yy_storeu_256(
                out_ptr + decim_horizontal_index,
                compute_sum(in_lo, in_hi, prev_lo, prev_hi)
            );
            decim_horizontal_index += 16;
        }
        // complement when input_area_width is not multiple of 32
        if (width_align32 < input_area_width) {
            downsample_tail(
                prev_in_line + width_align32,
                in_ptr + width_align32,
                out_ptr + decim_horizontal_index,
                static_cast<uint32_t>((input_area_width - width_align32) / 2)
            );
        }
        in_ptr += input_stripe_stride;
        out_ptr += decim_stride;
    }
}

} // namespace

void sad_grid(ConstPlaneView src, ConstPlaneView ref, int cell_rows, std::span<uint32_t> sads) {
    int const cols = src.width / sad_grid_cell_width;
    int const rows = src.height / cell_rows;
    size_t cell = 0;
    for (int r = 0; r < rows; ++r) {
        Sample const* const a = src.data + (src.stride * cell_rows * r);
        Sample const* const b = ref.data + (ref.stride * cell_rows * r);
        for (int c = 0; c < cols; ++c) {
            ptrdiff_t const x = ptrdiff_t{c} * sad_grid_cell_width;
            sads[cell++] = sad_kernel_8xm_16bit_avx2(
                a + x,
                src.stride,
                b + x,
                ref.stride,
                static_cast<uint32_t>(cell_rows),
                sad_grid_cell_width
            );
        }
    }
}

void downsample_2x2(ConstPlaneView src, PlaneView dst) {
    svt_aom_downsample_2d_avx2(
        src.data,
        src.stride,
        2 * dst.width,
        2 * dst.height,
        dst.data,
        dst.stride
    );
}

} // namespace nyav2::avx2

// NOLINTEND(portability-simd-intrinsics)
