// Written for this encoder: neither SVT-AV1 nor AVM has an AVX-512 routine for these loops
// (see temporal_kernels_avx2.cpp for what their AVX2 and SSE2 temporal filters do instead).
//
// AVX-512 variants of `filter_add` and `filter_finish`; the scalar kernels in
// temporal_kernels.cpp are their specification and temporal_kernels_avx2.cpp, which this file
// widens, has the arithmetic both share (squared differences summed across and down, `3 * sum /
// samples` from shifts and one division by 3, a floating-point division in `filter_finish`).
// What 512 bits change:
// - A row of the block (at most 16 samples) is one register of 32-bit lanes, where AVX2 has
//   two. The neighbour columns of a window sum come from `alignr` against zero, so the squares
//   need no scratch array, no zero columns and no stores and reloads; the sums down are a
//   window of three row registers that slides one row a step.
// - Which lanes exist is a mask: a row narrower than 16 is loaded and stored under it and
//   nothing outside a view is read or written, with no copy through a small array.
// - Which of the six window sizes a lane has is a mask compare, and each divisor's result a
//   masked move, where AVX2 blends.
// - The count, a 16-bit value, is the truncation (`vpmovdw`) of the lanes' weights.
// - `filter_finish` takes 16 samples of a row a step and does the division on 512 bits.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/temporal_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int temporal512_lanes = filter_block_max_side;

// floor(value / 3) of sixteen unsigned 32-bit lanes: the high half of the product with
// 0xAAAAAAAB, shifted by one more bit.
[[nodiscard]] __m512i temporal512_divide_by_3(__m512i value) {
    __m512i const magic = _mm512_set1_epi64(0xAAAAAAABLL);
    __m512i const even = _mm512_srli_epi64(_mm512_mul_epu32(value, magic), 33);
    __m512i const odd =
        _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(value, 32), magic), 33);
    return _mm512_or_si512(even, _mm512_slli_epi64(odd, 32));
}

// floor(3 * window / samples) for the lanes whose window holds `samples` squares (1, 2, 3, 4, 6
// or 9).
[[nodiscard]] __m512i temporal512_scaled_window(__m512i window, __m512i samples) {
    __m512i const triple = _mm512_add_epi32(_mm512_add_epi32(window, window), window);
    auto const is = [&](int n) {
        return _mm512_cmpeq_epi32_mask(samples, _mm512_set1_epi32(n));
    };
    __m512i result = triple; // 1 sample
    result = _mm512_mask_srli_epi32(result, is(2), triple, 1);
    result = _mm512_mask_mov_epi32(result, is(3), window);
    result = _mm512_mask_srli_epi32(result, is(4), triple, 2);
    result = _mm512_mask_srli_epi32(result, is(6), window, 1);
    return _mm512_mask_mov_epi32(result, is(9), temporal512_divide_by_3(window));
}

// The sums of three squared differences across, of a row of `live` lanes (zero outside it).
[[nodiscard]] __m512i temporal512_across_sums(
    Sample const* const centre_row,
    Sample const* const predicted_row,
    __mmask16 const live
) {
    __m256i const diff = _mm256_sub_epi16(
        _mm256_maskz_loadu_epi16(live, centre_row),
        _mm256_maskz_loadu_epi16(live, predicted_row)
    );
    __m512i const wide = _mm512_cvtepi16_epi32(diff);
    __m512i const square = _mm512_mullo_epi32(wide, wide);
    __m512i const zero = _mm512_setzero_si512();
    // Lane c takes lane c - 1, and lane c + 1; lane 0 and the lane past the last have zero.
    return _mm512_add_epi32(
        _mm512_add_epi32(square, _mm512_alignr_epi32(square, zero, 15)),
        _mm512_alignr_epi32(zero, square, 1)
    );
}

} // namespace

void filter_add(
    ConstPlaneView const centre,
    ConstPlaneView const predicted,
    FilterCountView const count,
    FilterTotalView const total,
    int const block_weight,
    int const strength
) {
    int const width = centre.width;
    int const height = centre.height;
    __mmask16 const live = lanes_mask_32(static_cast<size_t>(width));

    // The number of squares in the window of each column: 1, plus 1 with a column to the left,
    // plus 1 with a column to the right.
    __m512i const one = _mm512_set1_epi32(1);
    __m512i columns = one;
    columns =
        _mm512_mask_add_epi32(columns, static_cast<__mmask16>(live & ~__mmask16{1}), columns, one);
    columns = _mm512_mask_add_epi32(columns, static_cast<__mmask16>(live >> 1), columns, one);
    __m512i const rounding =
        _mm512_set1_epi32(strength > 0 ? static_cast<int>(1U << (strength - 1)) : 0);
    __m128i const shift = _mm_cvtsi32_si128(strength);
    __m512i const sixteen = _mm512_set1_epi32(16);
    __m512i const block = _mm512_set1_epi32(block_weight);

    // The sums across of row `r`; the rows above and below the block have none.
    auto const across = [&](int r) {
        if (r < 0 || r >= height) {
            return _mm512_setzero_si512();
        }
        return temporal512_across_sums(
            centre.data + (r * centre.stride),
            predicted.data + (r * predicted.stride),
            live
        );
    };
    __m512i above = _mm512_setzero_si512();
    __m512i here = across(0);
    for (int r = 0; r < height; ++r) {
        __m512i const below = across(r + 1);
        int const rows = 1 + (r > 0 ? 1 : 0) + (r < height - 1 ? 1 : 0);
        __m512i const window = _mm512_add_epi32(_mm512_add_epi32(above, here), below);
        __m512i const samples = _mm512_mullo_epi32(_mm512_set1_epi32(rows), columns);
        __m512i const modifier = _mm512_min_epi32(
            _mm512_srl_epi32(
                _mm512_add_epi32(temporal512_scaled_window(window, samples), rounding),
                shift
            ),
            sixteen
        );
        __m512i const weight = _mm512_mullo_epi32(_mm512_sub_epi32(sixteen, modifier), block);
        above = here;
        here = below;

        // total += weight * moved sample, on the lanes inside the block.
        __m512i const moved = _mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(live, predicted.data + (r * predicted.stride))
        );
        uint32_t* const total_row = total.data + (r * total.stride);
        _mm512_mask_storeu_epi32(
            total_row,
            live,
            _mm512_add_epi32(
                _mm512_maskz_loadu_epi32(live, total_row),
                _mm512_mullo_epi32(weight, moved)
            )
        );

        // count += weight, in 16 bits.
        uint16_t* const count_row = count.data + (r * count.stride);
        _mm256_mask_storeu_epi16(
            count_row,
            live,
            _mm256_add_epi16(
                _mm256_maskz_loadu_epi16(live, count_row),
                _mm512_cvtepi32_epi16(weight)
            )
        );
    }
}

void filter_finish(
    ConstFilterCountView const count,
    ConstFilterTotalView const total,
    PlaneView const target
) {
    for (int r = 0; r < count.height; ++r) {
        uint16_t const* const count_row = count.data + (r * count.stride);
        uint32_t const* const total_row = total.data + (r * total.stride);
        Sample* const out = target.data + (r * target.stride);
        for (int c = 0; c < count.width; c += temporal512_lanes) {
            __mmask16 const live =
                lanes_mask_32(static_cast<size_t>(std::min(temporal512_lanes, count.width - c)));
            // The lanes outside the row divide 0 by 1.
            __m512i const divisor = _mm512_cvtepu16_epi32(
                _mm256_mask_loadu_epi16(_mm256_set1_epi16(1), live, count_row + c)
            );
            __m512i const numerator = _mm512_add_epi32(
                _mm512_maskz_loadu_epi32(live, total_row + c),
                _mm512_srli_epi32(divisor, 1)
            );
            __m512i const quotient = _mm512_cvttps_epi32(
                _mm512_div_ps(_mm512_cvtepi32_ps(numerator), _mm512_cvtepi32_ps(divisor))
            );
            // The mean is a sample, so truncating it to 16 bits loses nothing.
            _mm256_mask_storeu_epi16(out + c, live, _mm512_cvtepi32_epi16(quotient));
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
