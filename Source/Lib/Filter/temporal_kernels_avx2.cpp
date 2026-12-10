// Written for this encoder: neither SVT-AV1 nor AVM has an AVX2 routine for these loops.
// SVT-AV1's temporal filter (Source/Lib/ASM_AVX2/temporal_filtering_avx2.c,
// svt_av1_apply_temporal_filter_planewise_medium_hbd_avx2) weights a whole sub-block from its
// summed error with floating-point tables, and AVM's (av2/encoder/x86/
// highbd_temporal_filter_sse2.c) takes a 5x5 window and a double-precision exponential; the
// weights here are libvpx's integer ones, per sample from the 3x3 window of squared
// differences.
//
// AVX2 variants of `filter_add` and `filter_finish`; the scalar kernels in temporal_kernels.cpp
// are their specification. The shape is that of the scalar one, 16 samples of a row at a time:
// - Squared differences go into a scratch array with a zero column on each side, the sums of
//   three of them across (a second array with a zero row on each side) and three of those
//   down give the window sum of every sample, as AVM's `get_squared_error` and its window loop
//   do for the 5x5 window.
// - `3 * sum / samples` has only six divisors: 1, 2, 3, 4, 6 and 9. All but 9 are shifts or
//   the sum itself; the division of the sum by 3 is exact as the high half of a multiplication
//   by 0xAAAAAAAB.
// - `filter_finish` divides in floating point: the numerator is at most 255 * 4095 + 127, below
//   2^24, and the divisor at most 255, so the quotient is correctly rounded and the truncation
//   exact. The mean is a sample, so it packs to 16 bits without saturating.
// - No access outside the views: a row narrower than 16 loads and stores through a small copy
//   or a masked access.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/temporal_kernels.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int area_side = filter_block_max_side;

// `width` samples of a row as 16 lanes; the lanes past the width are zero.
[[nodiscard]] __m256i load_row(Sample const* row, int width) {
    if (width == area_side) {
        return yy_loadu_256(row);
    }
    alignas(32) std::array<Sample, area_side> lanes{};
    std::memcpy(lanes.data(), row, static_cast<size_t>(width) * sizeof(Sample));
    return yy_loadu_256(lanes.data());
}

// floor(value / 3) of eight unsigned 32-bit lanes: the high half of the product with
// 0xAAAAAAAB, shifted by one more bit.
[[nodiscard]] __m256i divide_by_3(__m256i value) {
    __m256i const magic = _mm256_set1_epi64x(0xAAAAAAABLL);
    __m256i const even = _mm256_srli_epi64(_mm256_mul_epu32(value, magic), 33);
    __m256i const odd =
        _mm256_srli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(value, 32), magic), 33);
    return _mm256_or_si256(even, _mm256_slli_epi64(odd, 32));
}

// floor(3 * window / samples) for the lanes whose window holds `samples` squares.
[[nodiscard]] __m256i scaled_window(__m256i window, __m256i samples) {
    __m256i const triple = _mm256_add_epi32(_mm256_add_epi32(window, window), window);
    auto const is = [&](int n) {
        return _mm256_cmpeq_epi32(samples, _mm256_set1_epi32(n));
    };
    __m256i result = triple; // 1 sample
    result = _mm256_blendv_epi8(result, _mm256_srli_epi32(triple, 1), is(2));
    result = _mm256_blendv_epi8(result, window, is(3));
    result = _mm256_blendv_epi8(result, _mm256_srli_epi32(triple, 2), is(4));
    result = _mm256_blendv_epi8(result, _mm256_srli_epi32(window, 1), is(6));
    return _mm256_blendv_epi8(result, divide_by_3(window), is(9));
}

// The sums of three squared differences across, for every row of the block with a zero row above
// and below, in `across`.
using AcrossSums = std::array<std::array<int32_t, area_side>, area_side + 2>;

void across_sums(ConstPlaneView const centre, ConstPlaneView const predicted, AcrossSums& across) {
    int const width = centre.width;
    int const height = centre.height;
    // Squares with a zero column each side, and the sums of three of them across, with a zero
    // row above and below.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    alignas(32) std::array<std::array<int32_t, 24>, area_side + 2> squares [[gnu::uninitialized]];
    for (int r = 0; r < height; ++r) {
        __m256i const diff = _mm256_sub_epi16(
            load_row(centre.data + (r * centre.stride), width),
            load_row(predicted.data + (r * predicted.stride), width)
        );
        __m256i const low = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(diff));
        __m256i const high = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(diff, 1));
        auto& row = squares[static_cast<size_t>(r) + 1];
        yy_storeu_256(row.data() + 1, _mm256_mullo_epi32(low, low));
        yy_storeu_256(row.data() + 9, _mm256_mullo_epi32(high, high));
        row[0] = 0;
        row[static_cast<size_t>(width) + 1] = 0;
        auto& sums = across[static_cast<size_t>(r) + 1];
        for (size_t c = 0; c < area_side; c += 8) {
            __m256i const sum = _mm256_add_epi32(
                _mm256_add_epi32(yy_loadu_256(row.data() + c), yy_loadu_256(row.data() + c + 1)),
                yy_loadu_256(row.data() + c + 2)
            );
            yy_storeu_256(sums.data() + c, sum);
        }
    }
    for (size_t c = 0; c < area_side; c += 8) {
        yy_storeu_256(across[0].data() + c, _mm256_setzero_si256());
        yy_storeu_256(across[static_cast<size_t>(height) + 1].data() + c, _mm256_setzero_si256());
    }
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
    alignas(32) AcrossSums across
        [[gnu::uninitialized]]; // NOLINT(cppcoreguidelines-pro-type-member-init)
    across_sums(centre, predicted, across);

    // The number of squares in the window of each column, and which lanes exist.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    alignas(32) std::array<int32_t, area_side> columns [[gnu::uninitialized]];
    for (int c = 0; c < area_side; ++c) {
        columns[static_cast<size_t>(c)] =
            c < width ? 1 + (c > 0 ? 1 : 0) + (c < width - 1 ? 1 : 0) : 1;
    }
    __m256i const iota_low = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i const iota_high = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    __m256i const live_low = _mm256_cmpgt_epi32(_mm256_set1_epi32(width), iota_low);
    __m256i const live_high = _mm256_cmpgt_epi32(_mm256_set1_epi32(width), iota_high);
    __m256i const rounding =
        _mm256_set1_epi32(strength > 0 ? static_cast<int>(1U << (strength - 1)) : 0);
    __m128i const shift = _mm_cvtsi32_si128(strength);
    __m256i const sixteen = _mm256_set1_epi32(16);
    __m256i const block = _mm256_set1_epi32(block_weight);

    for (int r = 0; r < height; ++r) {
        int const rows = 1 + (r > 0 ? 1 : 0) + (r < height - 1 ? 1 : 0);
        auto const weights = [&](size_t c) {
            __m256i const window = _mm256_add_epi32(
                _mm256_add_epi32(
                    yy_loadu_256(across[static_cast<size_t>(r)].data() + c),
                    yy_loadu_256(across[static_cast<size_t>(r) + 1].data() + c)
                ),
                yy_loadu_256(across[static_cast<size_t>(r) + 2].data() + c)
            );
            __m256i const samples =
                _mm256_mullo_epi32(_mm256_set1_epi32(rows), yy_loadu_256(columns.data() + c));
            __m256i const modifier = _mm256_min_epi32(
                _mm256_srl_epi32(_mm256_add_epi32(scaled_window(window, samples), rounding), shift),
                sixteen
            );
            return _mm256_mullo_epi32(_mm256_sub_epi32(sixteen, modifier), block);
        };
        __m256i const weight_low = weights(0);
        __m256i const weight_high = weights(8);
        __m256i const moved = load_row(predicted.data + (r * predicted.stride), width);

        // total += weight * moved sample, on the lanes inside the block.
        uint32_t* const total_row = total.data + (r * total.stride);
        __m256i const old_low = _mm256_maskload_epi32(
            reinterpret_cast<int const*>(
                total_row
            ), // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            live_low
        );
        __m256i const old_high = _mm256_maskload_epi32(
            reinterpret_cast<int const*>(
                total_row + 8
            ), // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            live_high
        );
        __m256i const sum_low = _mm256_add_epi32(
            old_low,
            _mm256_mullo_epi32(weight_low, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(moved)))
        );
        __m256i const sum_high = _mm256_add_epi32(
            old_high,
            _mm256_mullo_epi32(
                weight_high,
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(moved, 1))
            )
        );
        _mm256_maskstore_epi32(
            reinterpret_cast<int*>(
                total_row
            ), // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            live_low,
            sum_low
        );
        _mm256_maskstore_epi32(
            reinterpret_cast<int*>(
                total_row + 8
            ), // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            live_high,
            sum_high
        );

        // count += weight, in 16 bits.
        __m256i const weight16 =
            _mm256_permute4x64_epi64(_mm256_packus_epi32(weight_low, weight_high), 0xD8);
        uint16_t* const count_row = count.data + (r * count.stride);
        if (width == area_side) {
            yy_storeu_256(count_row, _mm256_add_epi16(yy_loadu_256(count_row), weight16));
        } else {
            alignas(32) std::array<uint16_t, area_side> lanes{};
            std::memcpy(lanes.data(), count_row, static_cast<size_t>(width) * sizeof(uint16_t));
            yy_storeu_256(lanes.data(), _mm256_add_epi16(yy_loadu_256(lanes.data()), weight16));
            std::memcpy(count_row, lanes.data(), static_cast<size_t>(width) * sizeof(uint16_t));
        }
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
        for (int c = 0; c < count.width; c += 8) {
            int const lanes = std::min(8, count.width - c);
            __m128i counts = _mm_set1_epi16(1);
            __m256i totals = _mm256_setzero_si256();
            if (lanes == 8) {
                counts = xx_loadu_128(count_row + c);
                totals = yy_loadu_256(total_row + c);
            } else {
                alignas(16) std::array<uint16_t, 8> count_lanes{1, 1, 1, 1, 1, 1, 1, 1};
                alignas(32) std::array<uint32_t, 8> total_lanes{};
                std::memcpy(
                    count_lanes.data(),
                    count_row + c,
                    static_cast<size_t>(lanes) * sizeof(uint16_t)
                );
                std::memcpy(
                    total_lanes.data(),
                    total_row + c,
                    static_cast<size_t>(lanes) * sizeof(uint32_t)
                );
                counts = xx_loadu_128(count_lanes.data());
                totals = yy_loadu_256(total_lanes.data());
            }
            __m256i const divisor = _mm256_cvtepu16_epi32(counts);
            __m256i const numerator = _mm256_add_epi32(totals, _mm256_srli_epi32(divisor, 1));
            __m256i const quotient = _mm256_cvttps_epi32(
                _mm256_div_ps(_mm256_cvtepi32_ps(numerator), _mm256_cvtepi32_ps(divisor))
            );
            __m128i const packed = _mm_packus_epi32(
                _mm256_castsi256_si128(quotient),
                _mm256_extracti128_si256(quotient, 1)
            );
            if (lanes == 8) {
                xx_storeu_128(out + c, packed);
            } else {
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
                alignas(16) std::array<Sample, 8> out_lanes;
                xx_storeu_128(out_lanes.data(), packed);
                std::memcpy(out + c, out_lanes.data(), static_cast<size_t>(lanes) * sizeof(Sample));
            }
        }
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
