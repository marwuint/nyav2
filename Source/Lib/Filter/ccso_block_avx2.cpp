// Copyright (c) 2022, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/highbd_ccso_avx2.c (ccso_filter_block_hbd_wo_buf_avx2,
// ccso_filter_block_hbd_wo_buf_bo_only_avx2, cal_filter_support_edge0_avx2,
// cal_filter_support_edge1_avx2)
//
// AVX2 variant of `ccso_filter_block`; the scalar kernel in ccso_block.cpp is its specification.
// What the port changes:
// - One routine for both of upstream's: the band-offset-only case is a flag that zeroes the
//   classes, as the scalar kernel does, and the single-band case looks the offset up in the
//   first 16 table entries with a byte shuffle, as upstream.
// - The block's own samples and its two neighbours are 16 lanes of 16 bits. The luma of a
//   subsampled plane is every second sample of 32; the even ones are picked with a mask and a
//   pack, where upstream shuffles bytes.
// - The columns that do not fill a vector (upstream filters them one at a time inline) are the
//   scalar kernel's, called on the rest of the block.
// - The offsets of several bands come from a gather of 32-bit pieces of the 1024-entry table,
//   as upstream; the largest index is 1018, so a piece never ends past the table.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/ccso_block.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int ccso_lanes = 16;

// What every vector of a block shares.
struct Setup {
    __m256i threshold = _mm256_setzero_si256(); // the quantizer step
    __m256i negative = _mm256_setzero_si256(); // and its negative
    __m256i max_value = _mm256_setzero_si256();
    __m128i band_shift = _mm_setzero_si128();
    __m128i first_offsets = _mm_setzero_si128(); // table entries 0 to 15, for one band
    __m256i constant = _mm256_setzero_si256(); // the only offset of a band-only single band
    int8_t const* offsets = nullptr;
    std::array<ptrdiff_t, 2> taps{};
    bool edge_zero = false; // edge_clf 0: three classes per neighbour
    bool single_band = false;
    bool bo_only = false;
};

// 16 samples of luma for 16 samples of the plane: as they are, or every second of 32.
template<bool Subsampled>
[[nodiscard]] __m256i load_luma(Sample const* p) {
    if constexpr (Subsampled) {
        __m256i const even = _mm256_set1_epi32(0xFFFF);
        __m256i const low = _mm256_and_si256(yy_loadu_256(p), even);
        __m256i const high = _mm256_and_si256(yy_loadu_256(p + ccso_lanes), even);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(low, high), 0xD8);
    } else {
        return yy_loadu_256(p);
    }
}

// The class of a neighbour from its difference with the sample: 2 above the step (for edge_clf
// 0), 0 below minus the step, else 1.
[[nodiscard]] __m256i neighbour_class(__m256i diff, Setup const& setup) {
    __m256i const one = _mm256_set1_epi16(1);
    __m256i const below = _mm256_cmpgt_epi16(setup.negative, diff);
    if (!setup.edge_zero) {
        return _mm256_andnot_si256(below, one);
    }
    __m256i const above = _mm256_cmpgt_epi16(diff, setup.threshold);
    return _mm256_add_epi16(
        _mm256_and_si256(above, _mm256_set1_epi16(2)),
        _mm256_andnot_si256(_mm256_or_si256(above, below), one)
    );
}

// The offsets of 16 lanes from the table indices `index`.
[[nodiscard]] __m256i look_up(__m256i index, Setup const& setup) {
    if (setup.single_band) {
        __m128i const bytes =
            _mm_packus_epi16(_mm256_castsi256_si128(index), _mm256_extracti128_si256(index, 1));
        return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(setup.first_offsets, bytes));
    }
    auto const gather = [&](__m128i half) {
        __m256i const pieces = _mm256_i32gather_epi32(
            reinterpret_cast<int const*>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                setup.offsets
            ),
            _mm256_cvtepu16_epi32(half),
            1
        );
        // The offset is the low byte of the piece, signed.
        return _mm256_srai_epi32(_mm256_slli_epi32(pieces, 24), 24);
    };
    __m256i const merged = _mm256_packs_epi32(
        gather(_mm256_castsi256_si128(index)),
        gather(_mm256_extracti128_si256(index, 1))
    );
    return _mm256_permute4x64_epi64(merged, 0xD8);
}

// Filters `count` vectors of 16 samples of a row; `src` is the luma of its first sample.
template<bool Subsampled>
void filter_row(Sample* dst, Sample const* src, int count, Setup const& setup) {
    for (int i = 0; i < count; ++i) {
        Sample const* const at =
            src + (static_cast<ptrdiff_t>(i * ccso_lanes) << (Subsampled ? 1 : 0));
        __m256i index = _mm256_setzero_si256();
        if (!setup.bo_only) {
            __m256i const centre = load_luma<Subsampled>(at);
            __m256i const first = neighbour_class(
                _mm256_sub_epi16(load_luma<Subsampled>(at + setup.taps[0]), centre),
                setup
            );
            __m256i const second = neighbour_class(
                _mm256_sub_epi16(load_luma<Subsampled>(at + setup.taps[1]), centre),
                setup
            );
            index = _mm256_add_epi16(_mm256_slli_epi16(first, 2), second);
        }
        __m256i offset = setup.constant;
        if (!setup.bo_only || !setup.single_band) {
            if (!setup.single_band) {
                __m256i const band = _mm256_srl_epi16(load_luma<Subsampled>(at), setup.band_shift);
                index = _mm256_add_epi16(index, _mm256_slli_epi16(band, 4));
            }
            offset = look_up(index, setup);
        }
        Sample* const out = dst + (static_cast<ptrdiff_t>(i) * ccso_lanes);
        __m256i const sum = _mm256_add_epi16(offset, yy_loadu_256(out));
        yy_storeu_256(
            out,
            _mm256_max_epi16(_mm256_min_epi16(sum, setup.max_value), _mm256_setzero_si256())
        );
    }
}

} // namespace

void ccso_filter_block(
    PlaneView const dst,
    ConstPlaneView const luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) {
    int const max_value = (1 << bit_count(params.depth)) - 1;
    std::array<int, 2> const pos =
        ccso_sample_pos(static_cast<int>(luma.stride), params.filter_support);
    Setup const setup{
        .threshold = _mm256_set1_epi16(static_cast<int16_t>(params.quant_step)),
        .negative = _mm256_set1_epi16(static_cast<int16_t>(-params.quant_step)),
        .max_value = _mm256_set1_epi16(static_cast<int16_t>(max_value)),
        .band_shift = _mm_cvtsi32_si128(bit_count(params.depth) - params.max_band_log2),
        .first_offsets = xx_loadu_128(offsets.data()),
        .constant = _mm256_set1_epi16(offsets[0]),
        .offsets = offsets.data(),
        .taps = {pos[0], pos[1]},
        .edge_zero = params.edge_clf == 0,
        .single_band = params.max_band_log2 == 0,
        .bo_only = params.bo_only,
    };
    int const count = dst.width / ccso_lanes;
    int const done = count * ccso_lanes;
    for (int y = 0; y < dst.height; ++y) {
        Sample* const row = dst.data + (y * dst.stride);
        Sample const* const source = luma.data + ((y << params.sub_y) * luma.stride);
        if (params.sub_x != 0) {
            filter_row<true>(row, source, count, setup);
        } else {
            filter_row<false>(row, source, count, setup);
        }
    }
    if (done < dst.width) {
        // The columns that do not fill a vector.
        nyav2::ccso_filter_block(
            dst.subview(done, 0, dst.width - done, dst.height),
            luma.subview(done << params.sub_x, 0, (dst.width - done) << params.sub_x, luma.height),
            offsets,
            params
        );
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
