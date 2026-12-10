// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/gdf_block_avx2.c (gdf_set_lap_and_cls_unit_avx2,
// gdf_inference_unit_avx2, gdf_compensation_unit_avx2); neither AVM nor SVT-AV1 has an AVX-512
// routine for GDF.
//
// AVX-512 variants of two of the three GDF kernels (`gdf_compensation_unit` stays on AVX2: it
// ran as fast there, 42 ns against 43 ns for a 64x16 unit, since it does a handful of
// operations on each vector it loads); the scalar ones in gdf_block.cpp are their
// specification and gdf_block_avx2.cpp, which this file widens, has the changes from AVM that
// both share (the spec's class order for the weights, the 4x4 curvature sums by shifted sums of
// rows). What 512 bits change:
// - Thirty-two samples of a row at a time as 16-bit lanes (sixteen groups of the curvature
//   and class views), and the columns that do not fill a vector are one more vector under a
//   mask: nothing outside the window or the views is loaded or stored, and the scalar kernel
//   is not called on a sub-window.
// - A row of groups shares two of its four sample rows with the row above, so the sums of
//   those two are kept from one row of groups to the next and each row of groups is summed
//   over two sample rows (half the loads), where AVX2 sums four. (An AVX-512 load of 64 bytes
//   at an offset of a few samples nearly always crosses a cache line, which makes the loads
//   the cost of the kernel.)
// - A group's sum is the low half of a 32-bit lane (`vpmovdw`), where AVX2 masks, packs and
//   permutes; classes are compares into mask registers and a narrowing move.
// - A sample's class selects its alpha with a byte shuffle, and its weights and bias with a
//   permute of a table of four 32-bit entries, as in AVX2.
// - A gather of 512 bits is slow on the machine measured, so the error table is read by
//   256-bit gathers, as AVX2 does, two for each half of a vector.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx512.hpp"
#include "Filter/gdf_block.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX-512 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx512 {

namespace {

constexpr int gdf512_lanes = 32;
constexpr int gdf512_input_pairs = gdf_inputs / 2;
// Samples are 10 bit inside the network; lower depths are scaled up.
constexpr int gdf512_input_precision = 10;
constexpr int gdf512_input_max = 511;
constexpr int gdf512_input_min = -512;
constexpr int gdf512_curvature_shift = 4; // the curvature input is divided by 2^4
// Weights have five fractional bits on top of the ten bit input: the sum is rounded by 15 bits.
constexpr int gdf512_idx_bits = 15;
constexpr int gdf512_idx_half = 1 << (gdf512_idx_bits - 1);

[[nodiscard]] constexpr int gdf512_pixel_shift(BitDepth depth) {
    return gdf512_input_precision - std::min(bit_count(depth), gdf512_input_precision);
}

// The lanes of the 32 samples of a vector that a row of `count` samples holds: the samples,
// and the groups (one per two samples) of the curvature and class views.
struct Gdf512Lanes {
    __mmask32 samples = 0;
    __mmask16 groups = 0;
};

[[nodiscard]] Gdf512Lanes gdf512_lanes_of(int count) {
    return {
        .samples = lanes_mask_16(static_cast<size_t>(count)),
        .groups = lanes_mask_32(static_cast<size_t>((count + 1) / 2)),
    };
}

// Sixteen 16-bit values, each twice in a row: one per sample of the two it covers.
[[nodiscard]] __m512i gdf512_spread(__m256i words) {
    static constexpr std::array<uint16_t, 32> twice{
        0, 0, 1, 1, 2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,
        8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15,
    };
    return _mm512_permutexvar_epi16(zz_loadu_512(twice.data()), _mm512_castsi256_si512(words));
}

// --- Curvature sums and classes -------------------------------------------------------------

// |2 * s - a - c| of 32 samples, the neighbours `before` and `after` the sample away.
[[nodiscard]] __m512i gdf512_curvature(
    Sample const* at,
    ptrdiff_t before,
    ptrdiff_t after,
    __mmask32 lanes
) {
    return _mm512_abs_epi16(_mm512_sub_epi16(
        _mm512_sub_epi16(
            _mm512_slli_epi16(_mm512_maskz_loadu_epi16(lanes, at), 1),
            _mm512_maskz_loadu_epi16(lanes, at + before)
        ),
        _mm512_maskz_loadu_epi16(lanes, at + after)
    ));
}

// The curvature of row `at` summed over the four columns of a lane (lane l holds the columns
// l - 1 to l + 2), for the neighbours `before` and `after` a sample away.
[[nodiscard]] __m512i gdf512_row_sums(
    Sample const* at,
    ptrdiff_t before,
    ptrdiff_t after,
    __mmask32 lanes
) {
    __m512i total = _mm512_setzero_si512();
    for (ptrdiff_t dx = -1; dx <= 2; ++dx) {
        total = _mm512_add_epi16(total, gdf512_curvature(at + dx, before, after, lanes));
    }
    return total;
}

// The sums of the groups, as 16-bit values: the even lanes of a lane's sums are the groups,
// which are the low halves of the 32-bit lanes.
[[nodiscard]] __m256i gdf512_groups_of(__m512i total) {
    return _mm512_cvtepi32_epi16(total);
}

} // namespace

void gdf_set_lap_and_cls_unit(
    ConstPlaneView const window,
    BitDepth const depth,
    GdfFeatures const& out
) {
    int const width = window.width - (2 * gdf_border);
    int const height = window.height - (2 * gdf_border);
    ptrdiff_t const stride = window.stride;
    Sample const* const origin = window.data + (gdf_border * stride) + gdf_border;
    // The sums keep 16 bits at 10 and 12 bits, and fewer at 8 bits.
    __m256i const clip =
        _mm256_set1_epi16(static_cast<int16_t>((1U << (16 - gdf512_pixel_shift(depth))) - 1U));
    std::array<std::array<ptrdiff_t, 2>, gdf_num_dirs> const neighbours{
        {
            {-stride, stride}, // vertical
            {-1, 1}, // horizontal
            {-stride - 1, stride + 1}, // diagonal 0
            {stride - 1, 1 - stride}, // diagonal 1
        },
    };
    // The sums of a group are over the rows 2 * row - 1 to 2 * row + 2, so a row of groups
    // shares two sample rows with the one above: `upper` holds the sums of the rows
    // 2 * row + 1 and 2 * row + 2 for the next.
    for (int x = 0; x < width; x += gdf512_lanes) {
        Gdf512Lanes const lanes = gdf512_lanes_of(std::min(gdf512_lanes, width - x));
        Sample const* const first = origin + x;
        __m512i upper[gdf_num_dirs];
        for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
            upper[dir] = _mm512_add_epi16(
                gdf512_row_sums(
                    first - stride,
                    neighbours[dir][0],
                    neighbours[dir][1],
                    lanes.samples
                ),
                gdf512_row_sums(first, neighbours[dir][0], neighbours[dir][1], lanes.samples)
            );
        }
        for (int row = 0; row < height / 2; ++row) {
            Sample const* const at = first + (static_cast<ptrdiff_t>(2 * row) * stride);
            __m256i sums[gdf_num_dirs];
            for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
                __m512i const lower = _mm512_add_epi16(
                    gdf512_row_sums(
                        at + stride,
                        neighbours[dir][0],
                        neighbours[dir][1],
                        lanes.samples
                    ),
                    gdf512_row_sums(
                        at + (2 * stride),
                        neighbours[dir][0],
                        neighbours[dir][1],
                        lanes.samples
                    )
                );
                sums[dir] =
                    _mm256_and_si256(gdf512_groups_of(_mm512_add_epi16(upper[dir], lower)), clip);
                upper[dir] = lower;
                PlaneView const& lap = out.lap.at(dir);
                _mm256_mask_storeu_epi16(
                    lap.data + (row * lap.stride) + (x / 2),
                    lanes.groups,
                    sums[dir]
                );
            }
            // Class bit 1 where the vertical sum is at most the horizontal, bit 2 where the
            // first diagonal's is at most the second's.
            __m256i const classes = _mm256_or_si256(
                _mm256_maskz_set1_epi16(
                    _mm256_cmple_epu16_mask(sums[gdf_vertical], sums[gdf_horizontal]),
                    1
                ),
                _mm256_maskz_set1_epi16(
                    _mm256_cmple_epu16_mask(sums[gdf_diagonal0], sums[gdf_diagonal1]),
                    2
                )
            );
            _mm_mask_storeu_epi8(
                out.cls.data + (row * out.cls.stride) + (x / 2),
                lanes.groups,
                _mm256_cvtepi16_epi8(classes)
            );
        }
    }
}

namespace {

// --- Inference ------------------------------------------------------------------------------

constexpr std::array<std::array<int, 2>, gdf_rec_inputs> gdf512_coordinates_before{
    {
        {-6, 0},
        {-5, 0},
        {-4, 0},
        {-3, 0},
        {-2, -1},
        {-2, 0},
        {-2, 1},
        {-1, -2},
        {-1, -1},
        {-1, 0},
        {-1, 1},
        {-1, 2},
        {0, -6},
        {0, -5},
        {0, -4},
        {0, -3},
        {0, -2},
        {0, -1},
    },
};

// What a network of one class table holds, as the registers the loop reads.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct Gdf512Network {
    // The four alpha limits of an input, as 16-bit values in each 128 bits, for a byte shuffle.
    __m512i alpha[gdf_inputs];
    // The weights of an input pair in a sum: a 32-bit entry per class (the first four lanes).
    __m512i weights[gdf_lut_indices][gdf512_input_pairs];
    // The bias of a sum: a 32-bit entry per class (the first four lanes).
    __m512i bias[gdf_lut_indices];
    int8_t const* errors = nullptr;
    int scale = 0;
};

[[nodiscard]] Gdf512Network gdf512_make_network(int ref_dst_idx, int qp_idx) {
    Gdf512Network network;
    auto const alpha = gdf_alpha(ref_dst_idx, qp_idx);
    auto const weight = gdf_weight(ref_dst_idx, qp_idx);
    auto const bias = gdf_bias(ref_dst_idx, qp_idx);
    network.errors = gdf_error(ref_dst_idx, qp_idx).data();
    network.scale = ref_dst_idx == 0 ? gdf_intra_scale : gdf_inter_scale;
    for (size_t input = 0; input < gdf_inputs; ++input) {
        std::array<int16_t, 8> limits{};
        for (size_t cls = 0; cls < gdf_classes; ++cls) {
            limits[cls] = alpha[(input * gdf_classes) + cls];
            limits[cls + gdf_classes] = limits[cls];
        }
        network.alpha[input] = _mm512_broadcast_i32x4(xx_loadu_128(limits.data()));
    }
    for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
        std::array<int32_t, 4> biases{};
        for (size_t cls = 0; cls < gdf_classes; ++cls) {
            biases[cls] = bias[(sum * gdf_classes) + cls];
        }
        network.bias[sum] = _mm512_broadcast_i32x4(xx_loadu_128(biases.data()));
        for (size_t pair = 0; pair < gdf512_input_pairs; ++pair) {
            std::array<uint32_t, 4> pairs{};
            for (size_t cls = 0; cls < gdf_classes; ++cls) {
                auto const at = [&](size_t input) {
                    return static_cast<uint32_t>(static_cast<uint16_t>(
                        weight[(sum * gdf_inputs * gdf_classes) + (input * gdf_classes) + cls]
                    ));
                };
                pairs[cls] = at(2 * pair) | (at((2 * pair) + 1) << 16U);
            }
            network.weights[sum][pair] = _mm512_broadcast_i32x4(xx_loadu_128(pairs.data()));
        }
    }
    return network;
}

// The class of each of 32 samples in the three forms the loop needs.
struct Gdf512ClassLanes {
    __m512i select; // byte selectors for the 16-bit alpha lookups
    __m512i low; // 32-bit lanes of the samples the low unpack halves hold
    __m512i high;
};

[[nodiscard]] Gdf512ClassLanes gdf512_class_lanes(uint8_t const* classes, __mmask16 groups) {
    __m512i const per_sample =
        gdf512_spread(_mm256_cvtepu8_epi16(_mm_maskz_loadu_epi8(groups, classes)));
    __m512i const twice = _mm512_slli_epi16(per_sample, 1);
    return {
        .select = _mm512_add_epi16(
            twice,
            _mm512_slli_epi16(_mm512_add_epi16(twice, _mm512_set1_epi16(1)), 8)
        ),
        .low = _mm512_unpacklo_epi16(per_sample, _mm512_setzero_si512()),
        .high = _mm512_unpackhi_epi16(per_sample, _mm512_setzero_si512()),
    };
}

// Where one chunk of 32 samples reads its inputs.
struct Gdf512ChunkInput {
    Sample const* rec = nullptr; // the first sample
    std::array<ptrdiff_t, gdf_rec_inputs> before{}; // offsets of the taps before and after
    std::array<ptrdiff_t, gdf_rec_inputs> after{};
    std::array<Sample const*, gdf_num_dirs> lap{}; // the first group of each curvature
    uint8_t const* classes = nullptr;
    Gdf512Lanes lanes;
    __m128i shift = _mm_setzero_si128(); // the pixel shift as a shift count
};

// Input `k` of 32 samples, clipped to its limits and to the input range.
[[nodiscard]] __m512i gdf512_network_input(
    Gdf512Network const& network,
    Gdf512ChunkInput const& in,
    int k,
    __m512i select
) {
    __m512i const limit = _mm512_shuffle_epi8(network.alpha[static_cast<size_t>(k)], select);
    __m512i const negative = _mm512_sub_epi16(_mm512_setzero_si512(), limit);
    __m512i combined = _mm512_setzero_si512();
    if (k < gdf_rec_inputs) {
        auto const index = static_cast<size_t>(k);
        __m512i const centre = _mm512_maskz_loadu_epi16(in.lanes.samples, in.rec);
        auto const clipped = [&](ptrdiff_t offset) {
            __m512i const diff = _mm512_sll_epi16(
                _mm512_sub_epi16(
                    _mm512_maskz_loadu_epi16(in.lanes.samples, in.rec + offset),
                    centre
                ),
                in.shift
            );
            return _mm512_min_epi16(_mm512_max_epi16(diff, negative), limit);
        };
        combined = _mm512_add_epi16(clipped(in.before[index]), clipped(in.after[index]));
    } else {
        __m512i const curve = gdf512_spread(_mm256_maskz_loadu_epi16(
            in.lanes.groups,
            in.lap[static_cast<size_t>(k - gdf_rec_inputs)]
        ));
        __m512i const value =
            _mm512_srli_epi16(_mm512_sll_epi16(curve, in.shift), gdf512_curvature_shift);
        combined = _mm512_min_epi16(_mm512_max_epi16(value, negative), limit);
    }
    return _mm512_min_epi16(
        _mm512_max_epi16(combined, _mm512_set1_epi16(static_cast<int16_t>(gdf512_input_min))),
        _mm512_set1_epi16(static_cast<int16_t>(gdf512_input_max))
    );
}

// The table position part of one weighted sum: Round2Signed((sum + bias) * scale, 15), clipped to
// the table's range and moved to start at zero.
[[nodiscard]] __m512i gdf512_quantize(
    Gdf512Network const& network,
    size_t sum_index,
    __m512i sums,
    __m512i classes
) {
    __m512i const total =
        _mm512_add_epi32(sums, _mm512_permutexvar_epi32(classes, network.bias[sum_index]));
    __m512i const scaled = _mm512_mullo_epi32(total, _mm512_set1_epi32(network.scale));
    __m512i const rounded = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_abs_epi32(scaled), _mm512_set1_epi32(gdf512_idx_half)),
        gdf512_idx_bits
    );
    __m512i const value = _mm512_mask_sub_epi32(
        rounded,
        _mm512_cmplt_epi32_mask(scaled, _mm512_setzero_si512()),
        _mm512_setzero_si512(),
        rounded
    );
    return _mm512_add_epi32(
        _mm512_min_epi32(
            _mm512_max_epi32(value, _mm512_set1_epi32(-network.scale)),
            _mm512_set1_epi32(network.scale - 1)
        ),
        _mm512_set1_epi32(network.scale)
    );
}

// The error of 32 samples: the table entry at the three quantized sums' position.
[[nodiscard]] __m512i gdf512_chunk_errors(
    Gdf512Network const& network,
    Gdf512ChunkInput const& in
) {
    Gdf512ClassLanes const classes = gdf512_class_lanes(in.classes, in.lanes.groups);
    __m512i low[gdf_lut_indices];
    __m512i high[gdf_lut_indices];
    for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
        low[sum] = _mm512_setzero_si512();
        high[sum] = _mm512_setzero_si512();
    }
    __m512i previous = _mm512_setzero_si512();
    for (int k = 0; k < gdf_inputs; ++k) {
        __m512i const combined = gdf512_network_input(network, in, k, classes.select);
        if (k % 2 == 0) {
            previous = combined;
            continue;
        }
        // The two inputs of the pair side by side, for the multiply-add of their weights.
        __m512i const first = _mm512_unpacklo_epi16(previous, combined);
        __m512i const second = _mm512_unpackhi_epi16(previous, combined);
        for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
            __m512i const weights = network.weights[sum][static_cast<size_t>(k / 2)];
            low[sum] = _mm512_add_epi32(
                low[sum],
                _mm512_madd_epi16(first, _mm512_permutexvar_epi32(classes.low, weights))
            );
            high[sum] = _mm512_add_epi32(
                high[sum],
                _mm512_madd_epi16(second, _mm512_permutexvar_epi32(classes.high, weights))
            );
        }
    }
    auto const position = [&](__m512i const* sums, __m512i cls) {
        __m512i const width = _mm512_set1_epi32(2 * network.scale);
        __m512i at = gdf512_quantize(network, 0, sums[0], cls);
        at = _mm512_add_epi32(
            _mm512_mullo_epi32(at, width),
            gdf512_quantize(network, 1, sums[1], cls)
        );
        return _mm512_add_epi32(
            _mm512_mullo_epi32(at, width),
            gdf512_quantize(network, 2, sums[2], cls)
        );
    };
    // The byte at a position: the 32-bit piece that holds it, shifted down and sign extended.
    auto const look_up = [&](__m512i at) {
        __m512i const three = _mm512_set1_epi32(3);
        __m512i const first = _mm512_andnot_si512(three, at);
        auto const gather = [&](__m256i indices) {
            return _mm256_i32gather_epi32(
                reinterpret_cast<int const*>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                    network.errors
                ),
                indices,
                1
            );
        };
        __m512i const piece = _mm512_inserti64x4(
            _mm512_castsi256_si512(gather(_mm512_castsi512_si256(first))),
            gather(_mm512_extracti64x4_epi64(first, 1)),
            1
        );
        __m512i const moved =
            _mm512_srlv_epi32(piece, _mm512_slli_epi32(_mm512_and_si512(at, three), 3));
        return _mm512_srai_epi32(_mm512_slli_epi32(moved, 24), 24);
    };
    return _mm512_packs_epi32(
        look_up(position(low, classes.low)),
        look_up(position(high, classes.high))
    );
}

} // namespace

void gdf_inference_unit(
    ConstPlaneView const window,
    BitDepth const depth,
    int const qp_idx,
    int const ref_dst_idx,
    ConstGdfFeatures const& features,
    ResidualView const err
) {
    int const width = window.width - (2 * gdf_border);
    int const height = window.height - (2 * gdf_border);
    ptrdiff_t const stride = window.stride;
    Gdf512Network const network = gdf512_make_network(ref_dst_idx, qp_idx);
    Gdf512ChunkInput input{};
    for (size_t k = 0; k < gdf_rec_inputs; ++k) {
        input.before[k] =
            (gdf512_coordinates_before[k][0] * stride) + gdf512_coordinates_before[k][1];
        input.after[k] = -input.before[k];
    }
    input.shift = _mm_cvtsi32_si128(gdf512_pixel_shift(depth));
    Sample const* const origin = window.data + (gdf_border * stride) + gdf_border;
    for (int y = 0; y < height; ++y) {
        for (int column = 0; column < width; column += gdf512_lanes) {
            input.lanes = gdf512_lanes_of(std::min(gdf512_lanes, width - column));
            input.rec = origin + (y * stride) + column;
            for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
                ConstPlaneView const& lap = features.lap.at(dir);
                input.lap.at(dir) = lap.data + ((y / 2) * lap.stride) + (column / 2);
            }
            input.classes = features.cls.data + ((y / 2) * features.cls.stride) + (column / 2);
            _mm512_mask_storeu_epi16(
                err.data + (y * err.stride) + column,
                input.lanes.samples,
                gdf512_chunk_errors(network, input)
            );
        }
    }
}

} // namespace nyav2::avx512

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
