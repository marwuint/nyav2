// Copyright (c) 2022, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/x86/highbd_ccso_avx2.c (ccso_filter_block_hbd_wo_buf_avx2,
// ccso_filter_block_hbd_wo_buf_bo_only_avx2, cal_filter_support_edge0_avx2,
// cal_filter_support_edge1_avx2); neither AVM nor SVT-AV1 has an AVX-512 routine for CCSO.
//
// AVX-512 variant of `ccso_filter_block`; the scalar kernel in ccso_block.cpp is its
// specification and ccso_block_avx2.cpp, which this file widens, has the changes from AVM that
// both share (one routine for both of upstream's, the band-offset-only case a flag). What 512
// bits change:
// - A vector is 32 samples of a row. The columns past the last whole vector are one more
//   vector under a mask, and nothing outside the block, or the luma the scalar kernel reads,
//   is loaded or stored, so the tail is not left to the scalar kernel.
// - The luma of a subsampled plane is every second sample of 64: two loads and one
//   two-source word permute pick the even ones, where AVX2 masks, packs and permutes.
// - The class of a neighbour comes from compares into mask registers and masked moves.
// - The offset comes from the table without a gather for up to eight bands (128 entries): one
//   word permute of 32 entries, one two-source permute of 64, two of them and a blend for 128.
//   A gather of 512 bits is by far the slowest instruction of the kernel on the machine
//   measured (a 64x64 block took 8.9 us with two of them per vector and 0.6 us with a permute),
//   so more bands gather 32-bit pieces of the 1024-entry table, as upstream does, in 256-bit
//   gathers. The largest index is 1018, so a piece never ends past the table.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/ccso_block.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int ccso512_lanes = 32;

// What every vector of a block shares.
struct Ccso512Setup {
    __m512i threshold = _mm512_setzero_si512(); // the quantizer step
    __m512i negative = _mm512_setzero_si512(); // and its negative
    __m512i max_value = _mm512_setzero_si512();
    // Table entries 0 to 127 as words, for up to eight bands: 32 to a register.
    __m512i table_0 = _mm512_setzero_si512();
    __m512i table_1 = _mm512_setzero_si512();
    __m512i table_2 = _mm512_setzero_si512();
    __m512i table_3 = _mm512_setzero_si512();
    __m512i constant = _mm512_setzero_si512(); // the only offset of a band-only single band
    __m512i even_lanes = _mm512_setzero_si512(); // the word indices 0, 2, ... 62
    __m128i band_shift = _mm_setzero_si128();
    int8_t const* offsets = nullptr;
    std::array<ptrdiff_t, 2> taps{};
    bool edge_zero = false; // edge_clf 0: three classes per neighbour
    bool single_band = false;
    int band_log2 = 0;
    bool bo_only = false;
};

// The lanes of one vector: those of the plane, and those of the luma that they read.
struct Ccso512Lanes {
    __mmask32 plane = 0;
    __mmask32 luma_low = 0;
    __mmask32 luma_high = 0;
};

// The lanes of a vector of `count` samples (at most 32).
template<bool Subsampled>
[[nodiscard]] Ccso512Lanes ccso512_lanes_of(size_t count) {
    if constexpr (Subsampled) {
        size_t const luma = 2 * count;
        return {
            .plane = lanes_mask_16(count),
            .luma_low = lanes_mask_16(luma),
            .luma_high = lanes_mask_16(luma > 32 ? luma - 32 : 0),
        };
    } else {
        return {.plane = lanes_mask_16(count)};
    }
}

// 32 samples of luma for 32 samples of the plane: as they are, or every second of 64.
template<bool Subsampled>
[[nodiscard]] __m512i ccso512_load_luma(
    Sample const* const p,
    Ccso512Lanes const& lanes,
    Ccso512Setup const& setup
) {
    if constexpr (Subsampled) {
        __m512i const low = _mm512_maskz_loadu_epi16(lanes.luma_low, p);
        __m512i const high = _mm512_maskz_loadu_epi16(lanes.luma_high, p + ccso512_lanes);
        return _mm512_permutex2var_epi16(low, setup.even_lanes, high);
    } else {
        return _mm512_maskz_loadu_epi16(lanes.plane, p);
    }
}

// The class of a neighbour from its difference with the sample: 2 above the step (for edge_clf
// 0), 0 below minus the step, else 1.
[[nodiscard]] __m512i ccso512_neighbour_class(__m512i diff, Ccso512Setup const& setup) {
    __m512i const one = _mm512_set1_epi16(1);
    __mmask32 const below = _mm512_cmpgt_epi16_mask(setup.negative, diff);
    if (!setup.edge_zero) {
        return _mm512_maskz_mov_epi16(_knot_mask32(below), one);
    }
    __mmask32 const above = _mm512_cmpgt_epi16_mask(diff, setup.threshold);
    __m512i const result = _mm512_mask_mov_epi16(one, above, _mm512_set1_epi16(2));
    return _mm512_mask_mov_epi16(result, below, _mm512_setzero_si512());
}

// The offsets of 32 lanes from the table indices `index`.
[[nodiscard]] __m512i ccso512_look_up(__m512i index, Ccso512Setup const& setup) {
    if (setup.band_log2 <= 1) {
        return _mm512_permutexvar_epi16(index, setup.table_0);
    }
    if (setup.band_log2 == 2) {
        return _mm512_permutex2var_epi16(setup.table_0, index, setup.table_1);
    }
    if (setup.band_log2 == 3) {
        return _mm512_mask_blend_epi16(
            _mm512_test_epi16_mask(index, _mm512_set1_epi16(64)),
            _mm512_permutex2var_epi16(setup.table_0, index, setup.table_1),
            _mm512_permutex2var_epi16(setup.table_2, index, setup.table_3)
        );
    }
    auto const gather = [&](__m128i indices) {
        __m256i const pieces = _mm256_i32gather_epi32(
            reinterpret_cast<int const*>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                setup.offsets
            ),
            _mm256_cvtepu16_epi32(indices),
            1
        );
        // The offset is the low byte of the piece, signed.
        return _mm256_srai_epi32(_mm256_slli_epi32(pieces, 24), 24);
    };
    auto const sixteen = [&](__m256i indices) {
        __m256i const merged = _mm256_packs_epi32(
            gather(_mm256_castsi256_si128(indices)),
            gather(_mm256_extracti128_si256(indices, 1))
        );
        return _mm256_permute4x64_epi64(merged, 0xD8);
    };
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(sixteen(_mm512_castsi512_si256(index))),
        sixteen(_mm512_extracti64x4_epi64(index, 1)),
        1
    );
}

// Filters the row's `width` samples; `src` is the luma of its first sample.
template<bool Subsampled>
void ccso512_filter_row(Sample* dst, Sample const* src, int width, Ccso512Setup const& setup) {
    for (int x = 0; x < width; x += ccso512_lanes) {
        int const count = std::min(ccso512_lanes, width - x);
        Ccso512Lanes const lanes = ccso512_lanes_of<Subsampled>(static_cast<size_t>(count));
        Sample const* const at = src + (static_cast<ptrdiff_t>(x) << (Subsampled ? 1 : 0));
        __m512i index = _mm512_setzero_si512();
        if (!setup.bo_only) {
            __m512i const centre = ccso512_load_luma<Subsampled>(at, lanes, setup);
            __m512i const first = ccso512_neighbour_class(
                _mm512_sub_epi16(
                    ccso512_load_luma<Subsampled>(at + setup.taps[0], lanes, setup),
                    centre
                ),
                setup
            );
            __m512i const second = ccso512_neighbour_class(
                _mm512_sub_epi16(
                    ccso512_load_luma<Subsampled>(at + setup.taps[1], lanes, setup),
                    centre
                ),
                setup
            );
            index = _mm512_add_epi16(_mm512_slli_epi16(first, 2), second);
        }
        __m512i offset = setup.constant;
        if (!setup.bo_only || !setup.single_band) {
            if (!setup.single_band) {
                __m512i const band = _mm512_srl_epi16(
                    ccso512_load_luma<Subsampled>(at, lanes, setup),
                    setup.band_shift
                );
                index = _mm512_add_epi16(index, _mm512_slli_epi16(band, 4));
            }
            offset = ccso512_look_up(index, setup);
        }
        Sample* const out = dst + x;
        __m512i const sum = _mm512_add_epi16(offset, _mm512_maskz_loadu_epi16(lanes.plane, out));
        _mm512_mask_storeu_epi16(
            out,
            lanes.plane,
            _mm512_max_epi16(_mm512_min_epi16(sum, setup.max_value), _mm512_setzero_si512())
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
    std::array<uint16_t, 32> even{};
    for (size_t i = 0; i < even.size(); ++i) {
        even[i] = static_cast<uint16_t>(2 * i);
    }
    // The table has 1024 entries, so these reads stay inside it.
    auto const words = [&](ptrdiff_t first) {
        return _mm512_cvtepi8_epi16(yy_loadu_256(offsets.data() + first));
    };
    Ccso512Setup const setup{
        .threshold = _mm512_set1_epi16(static_cast<int16_t>(params.quant_step)),
        .negative = _mm512_set1_epi16(static_cast<int16_t>(-params.quant_step)),
        .max_value = _mm512_set1_epi16(static_cast<int16_t>(max_value)),
        .table_0 = words(0),
        .table_1 = words(32),
        .table_2 = words(64),
        .table_3 = words(96),
        .constant = _mm512_set1_epi16(offsets[0]),
        .even_lanes = zz_loadu_512(even.data()),
        .band_shift = _mm_cvtsi32_si128(bit_count(params.depth) - params.max_band_log2),
        .offsets = offsets.data(),
        .taps = {pos[0], pos[1]},
        .edge_zero = params.edge_clf == 0,
        .single_band = params.max_band_log2 == 0,
        .band_log2 = params.max_band_log2,
        .bo_only = params.bo_only,
    };
    for (int y = 0; y < dst.height; ++y) {
        Sample* const row = dst.data + (y * dst.stride);
        Sample const* const source = luma.data + ((y << params.sub_y) * luma.stride);
        if (params.sub_x != 0) {
            ccso512_filter_row<true>(row, source, dst.width, setup);
        } else {
            ccso512_filter_row<false>(row, source, dst.width, setup);
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
