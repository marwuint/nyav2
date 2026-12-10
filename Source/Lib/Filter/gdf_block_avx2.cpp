// Copyright (c) 2025, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/gdf_block_avx2.c (gdf_set_lap_and_cls_unit_avx2,
// gdf_inference_unit_avx2, gdf_compensation_unit_avx2)
//
// AVX2 variants of the three GDF kernels; the scalar ones in gdf_block.cpp are their
// specification. What the port changes:
// - Sixteen samples of a row at a time as 16-bit lanes, and no access outside the window: the
//   columns that do not fill a vector are done by the scalar kernel on a sub-window.
// - Curvature sums: upstream builds 2x2 sums of two rows and folds them; here every group's 4x4
//   sum is the sum of four rows of curvature at four column offsets, which wraps in 16 bits as
//   upstream's does, and the even lanes are the groups.
// - Inference: upstream swaps the vertical and horizontal weights and results of the odd
//   classes, because AVM's tables are laid out for that. The tables here are the spec's, so
//   the three weighted sums are taken in the spec's order for every class, over all 22
//   inputs, in pairs of inputs through `_mm256_madd_epi16`. A sample's class selects its
//   alpha with a byte shuffle and its weights and bias with a lane permutation of a table of
//   four entries.
// - Compensation is upstream's, with the rounding of the scalar kernel.

#include "Common/sample.hpp"
#include "Dsp/synonyms_avx2.hpp"
#include "Filter/gdf_block.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The intrinsics are the point of an AVX2 file.
// NOLINTBEGIN(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)

namespace nyav2::avx2 {

namespace {

constexpr int gdf_lanes = 16;
constexpr int input_pairs = gdf_inputs / 2;
// Samples are 10 bit inside the network; lower depths are scaled up.
constexpr int input_precision = 10;
constexpr int input_max = 511;
constexpr int input_min = -512;
constexpr int curvature_shift = 4; // the curvature input is divided by 2^4
constexpr int error_precision = 12;
// Weights have five fractional bits on top of the ten bit input: the sum is rounded by 15 bits.
constexpr int idx_bits = 15;
constexpr int idx_half = 1 << (idx_bits - 1);

[[nodiscard]] constexpr int pixel_shift(BitDepth depth) {
    return input_precision - std::min(bit_count(depth), input_precision);
}

// Eight 16-bit values, each twice in a row: one per sample of the two it covers.
[[nodiscard]] __m256i spread(__m128i words) {
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(words, words)),
        _mm_unpackhi_epi16(words, words),
        1
    );
}

// --- Curvature sums and classes -------------------------------------------------------------

// |2 * s - a - c| of 16 samples, the neighbours `before` and `after` the sample away.
[[nodiscard]] __m256i curvature(Sample const* at, ptrdiff_t before, ptrdiff_t after) {
    return _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_sub_epi16(_mm256_slli_epi16(yy_loadu_256(at), 1), yy_loadu_256(at + before)),
        yy_loadu_256(at + after)
    ));
}

// The sums of the groups of eight columns from `at` (the unit's sample at the group's column
// pair, row 2 * row): the curvature of the 4x4 samples around each group, for the neighbours
// `before` and `after` a sample away. The curvature is summed over the four rows and the four
// columns of a lane (lane l holds the columns l - 1 to l + 2), and the even lanes are the
// groups.
[[nodiscard]] __m128i group_sums(
    Sample const* at,
    ptrdiff_t stride,
    ptrdiff_t before,
    ptrdiff_t after
) {
    __m256i total = _mm256_setzero_si256();
    for (ptrdiff_t dy = -1; dy <= 2; ++dy) {
        for (ptrdiff_t dx = -1; dx <= 2; ++dx) {
            total = _mm256_add_epi16(total, curvature(at + (dy * stride) + dx, before, after));
        }
    }
    __m256i const even = _mm256_and_si256(total, _mm256_set1_epi32(0xFFFF));
    __m256i const packed = _mm256_packus_epi32(even, even);
    return _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08));
}

// `a > b` as a class bit for 16-bit unsigned lanes: set where `a <= b`.
[[nodiscard]] __m128i not_greater(__m128i a, __m128i b) {
    return _mm_cmpeq_epi16(_mm_max_epu16(a, b), b);
}

} // namespace

void gdf_set_lap_and_cls_unit(
    ConstPlaneView const window,
    BitDepth const depth,
    GdfFeatures const& out
) {
    int const width = window.width - (2 * gdf_border);
    int const height = window.height - (2 * gdf_border);
    int const chunks = width / gdf_lanes;
    ptrdiff_t const stride = window.stride;
    Sample const* const origin = window.data + (gdf_border * stride) + gdf_border;
    // The sums keep 16 bits at 10 and 12 bits, and fewer at 8 bits.
    __m128i const clip =
        _mm_set1_epi16(static_cast<int16_t>((1U << (16 - pixel_shift(depth))) - 1U));
    std::array<std::array<ptrdiff_t, 2>, gdf_num_dirs> const neighbours{
        {
            {-stride, stride}, // vertical
            {-1, 1}, // horizontal
            {-stride - 1, stride + 1}, // diagonal 0
            {stride - 1, 1 - stride}, // diagonal 1
        },
    };
    for (int row = 0; row < height / 2; ++row) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            Sample const* const at = origin + (static_cast<ptrdiff_t>(2 * row) * stride)
                                     + (static_cast<ptrdiff_t>(chunk) * gdf_lanes);
            __m128i sums[gdf_num_dirs]{};
            for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
                sums[dir] = _mm_and_si128(
                    group_sums(at, stride, neighbours[dir][0], neighbours[dir][1]),
                    clip
                );
                PlaneView const& lap = out.lap.at(dir);
                xx_storeu_128(lap.data + (row * lap.stride) + (chunk * gdf_lanes / 2), sums[dir]);
            }
            __m128i const classes = _mm_or_si128(
                _mm_and_si128(
                    not_greater(sums[gdf_vertical], sums[gdf_horizontal]),
                    _mm_set1_epi16(1)
                ),
                _mm_and_si128(
                    not_greater(sums[gdf_diagonal0], sums[gdf_diagonal1]),
                    _mm_set1_epi16(2)
                )
            );
            xx_storel_64(
                out.cls.data + (row * out.cls.stride) + (chunk * gdf_lanes / 2),
                _mm_packus_epi16(classes, classes)
            );
        }
    }
    int const done = chunks * gdf_lanes;
    if (done < width) {
        // The columns that do not fill a vector.
        int const rest = width - done;
        GdfFeatures tail;
        for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
            tail.lap.at(dir) = out.lap.at(dir).subview(done / 2, 0, rest / 2, height / 2);
        }
        tail.cls = out.cls.subview(done / 2, 0, rest / 2, height / 2);
        nyav2::gdf_set_lap_and_cls_unit(
            window.subview(done, 0, rest + (2 * gdf_border), window.height),
            depth,
            tail
        );
    }
}

namespace {

// --- Inference ------------------------------------------------------------------------------

constexpr std::array<std::array<int, 2>, gdf_rec_inputs> coordinates_before{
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
struct Network {
    // The four alpha limits of an input twice, as 16-bit values, for a byte shuffle.
    __m256i alpha[gdf_inputs];
    // The weights of an input pair in a sum: a 32-bit entry per class, twice.
    __m256i weights[gdf_lut_indices][input_pairs];
    // The bias of a sum: a 32-bit entry per class, twice.
    __m256i bias[gdf_lut_indices];
    int8_t const* errors = nullptr;
    int scale = 0;
};

[[nodiscard]] Network make_network(int ref_dst_idx, int qp_idx) {
    Network network;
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
        network.alpha[input] = _mm256_broadcastsi128_si256(xx_loadu_128(limits.data()));
    }
    for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
        std::array<int32_t, 8> biases{};
        for (size_t cls = 0; cls < gdf_classes; ++cls) {
            biases[cls] = bias[(sum * gdf_classes) + cls];
            biases[cls + gdf_classes] = biases[cls];
        }
        network.bias[sum] = yy_loadu_256(biases.data());
        for (size_t pair = 0; pair < input_pairs; ++pair) {
            std::array<uint32_t, 8> pairs{};
            for (size_t cls = 0; cls < gdf_classes; ++cls) {
                auto const at = [&](size_t input) {
                    return static_cast<uint32_t>(static_cast<uint16_t>(
                        weight[(sum * gdf_inputs * gdf_classes) + (input * gdf_classes) + cls]
                    ));
                };
                pairs[cls] = at(2 * pair) | (at((2 * pair) + 1) << 16U);
                pairs[cls + gdf_classes] = pairs[cls];
            }
            network.weights[sum][pair] = yy_loadu_256(pairs.data());
        }
    }
    return network;
}

// The class of each of 16 samples in the three forms the loop needs.
struct ClassLanes {
    __m256i select; // byte selectors for the 16-bit alpha lookups
    __m256i low; // 32-bit lanes of the samples the low unpack halves hold
    __m256i high;
};

[[nodiscard]] ClassLanes class_lanes(uint8_t const* classes) {
    __m256i const per_sample = spread(_mm_cvtepu8_epi16(xx_loadl_64(classes)));
    __m256i const twice = _mm256_slli_epi16(per_sample, 1);
    return {
        .select = _mm256_add_epi16(
            twice,
            _mm256_slli_epi16(_mm256_add_epi16(twice, _mm256_set1_epi16(1)), 8)
        ),
        .low = _mm256_unpacklo_epi16(per_sample, _mm256_setzero_si256()),
        .high = _mm256_unpackhi_epi16(per_sample, _mm256_setzero_si256()),
    };
}

// Where one chunk of 16 samples reads its inputs.
struct ChunkInput {
    Sample const* rec; // the first sample
    std::array<ptrdiff_t, gdf_rec_inputs> before; // offsets of the taps before and after
    std::array<ptrdiff_t, gdf_rec_inputs> after;
    std::array<Sample const*, gdf_num_dirs> lap; // the first group of each curvature
    uint8_t const* classes;
    __m128i shift; // the pixel shift as a shift count
};

// Input `k` of 16 samples, clipped to its limits and to the input range.
[[nodiscard]] __m256i network_input(
    Network const& network,
    ChunkInput const& in,
    int k,
    __m256i select
) {
    __m256i const limit = _mm256_shuffle_epi8(network.alpha[static_cast<size_t>(k)], select);
    __m256i const negative = _mm256_sub_epi16(_mm256_setzero_si256(), limit);
    __m256i combined = _mm256_setzero_si256();
    if (k < gdf_rec_inputs) {
        auto const index = static_cast<size_t>(k);
        __m256i const centre = yy_loadu_256(in.rec);
        auto const clipped = [&](ptrdiff_t offset) {
            __m256i const diff =
                _mm256_sll_epi16(_mm256_sub_epi16(yy_loadu_256(in.rec + offset), centre), in.shift);
            return _mm256_min_epi16(_mm256_max_epi16(diff, negative), limit);
        };
        combined = _mm256_add_epi16(clipped(in.before[index]), clipped(in.after[index]));
    } else {
        __m256i const curve = spread(xx_loadu_128(in.lap[static_cast<size_t>(k - gdf_rec_inputs)]));
        __m256i const value = _mm256_srli_epi16(_mm256_sll_epi16(curve, in.shift), curvature_shift);
        combined = _mm256_min_epi16(_mm256_max_epi16(value, negative), limit);
    }
    return _mm256_min_epi16(
        _mm256_max_epi16(combined, _mm256_set1_epi16(static_cast<int16_t>(input_min))),
        _mm256_set1_epi16(static_cast<int16_t>(input_max))
    );
}

// The table position part of one weighted sum: Round2Signed((sum + bias) * scale, 15), clipped to
// the table's range and moved to start at zero.
[[nodiscard]] __m256i quantize(
    Network const& network,
    size_t sum_index,
    __m256i sums,
    __m256i classes
) {
    __m256i const total =
        _mm256_add_epi32(sums, _mm256_permutevar8x32_epi32(network.bias[sum_index], classes));
    __m256i const scaled = _mm256_mullo_epi32(total, _mm256_set1_epi32(network.scale));
    __m256i const negative = _mm256_cmpgt_epi32(_mm256_setzero_si256(), scaled);
    __m256i const rounded = _mm256_srli_epi32(
        _mm256_add_epi32(_mm256_abs_epi32(scaled), _mm256_set1_epi32(idx_half)),
        idx_bits
    );
    __m256i const value = _mm256_sub_epi32(_mm256_xor_si256(rounded, negative), negative);
    return _mm256_add_epi32(
        _mm256_min_epi32(
            _mm256_max_epi32(value, _mm256_set1_epi32(-network.scale)),
            _mm256_set1_epi32(network.scale - 1)
        ),
        _mm256_set1_epi32(network.scale)
    );
}

// The error of 16 samples: the table entry at the three quantized sums' position.
[[nodiscard]] __m256i chunk_errors(Network const& network, ChunkInput const& in) {
    ClassLanes const classes = class_lanes(in.classes);
    __m256i low[gdf_lut_indices];
    __m256i high[gdf_lut_indices];
    for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
        low[sum] = _mm256_setzero_si256();
        high[sum] = _mm256_setzero_si256();
    }
    __m256i previous = _mm256_setzero_si256();
    for (int k = 0; k < gdf_inputs; ++k) {
        __m256i const combined = network_input(network, in, k, classes.select);
        if (k % 2 == 0) {
            previous = combined;
            continue;
        }
        // The two inputs of the pair side by side, for the multiply-add of their weights.
        __m256i const first = _mm256_unpacklo_epi16(previous, combined);
        __m256i const second = _mm256_unpackhi_epi16(previous, combined);
        for (size_t sum = 0; sum < gdf_lut_indices; ++sum) {
            __m256i const weights = network.weights[sum][static_cast<size_t>(k / 2)];
            low[sum] = _mm256_add_epi32(
                low[sum],
                _mm256_madd_epi16(first, _mm256_permutevar8x32_epi32(weights, classes.low))
            );
            high[sum] = _mm256_add_epi32(
                high[sum],
                _mm256_madd_epi16(second, _mm256_permutevar8x32_epi32(weights, classes.high))
            );
        }
    }
    auto const position = [&](__m256i const* sums, __m256i cls) {
        __m256i const width = _mm256_set1_epi32(2 * network.scale);
        __m256i at = quantize(network, 0, sums[0], cls);
        at = _mm256_add_epi32(_mm256_mullo_epi32(at, width), quantize(network, 1, sums[1], cls));
        return _mm256_add_epi32(_mm256_mullo_epi32(at, width), quantize(network, 2, sums[2], cls));
    };
    // The byte at a position: the 32-bit piece that holds it, shifted down and sign extended.
    auto const look_up = [&](__m256i at) {
        __m256i const three = _mm256_set1_epi32(3);
        __m256i const piece = _mm256_i32gather_epi32(
            reinterpret_cast<int const*>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                network.errors
            ),
            _mm256_andnot_si256(three, at),
            1
        );
        __m256i const moved =
            _mm256_srlv_epi32(piece, _mm256_slli_epi32(_mm256_and_si256(at, three), 3));
        return _mm256_srai_epi32(_mm256_slli_epi32(moved, 24), 24);
    };
    return _mm256_packs_epi32(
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
    int const chunks = width / gdf_lanes;
    ptrdiff_t const stride = window.stride;
    Network const network = make_network(ref_dst_idx, qp_idx);
    ChunkInput input{};
    for (size_t k = 0; k < gdf_rec_inputs; ++k) {
        input.before[k] = (coordinates_before[k][0] * stride) + coordinates_before[k][1];
        input.after[k] = -input.before[k];
    }
    input.shift = _mm_cvtsi32_si128(pixel_shift(depth));
    Sample const* const origin = window.data + (gdf_border * stride) + gdf_border;
    for (int y = 0; y < height; ++y) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            int const column = chunk * gdf_lanes;
            input.rec = origin + (y * stride) + column;
            for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
                ConstPlaneView const& lap = features.lap.at(dir);
                input.lap.at(dir) = lap.data + ((y / 2) * lap.stride) + (column / 2);
            }
            input.classes = features.cls.data + ((y / 2) * features.cls.stride) + (column / 2);
            yy_storeu_256(err.data + (y * err.stride) + column, chunk_errors(network, input));
        }
    }
    int const done = chunks * gdf_lanes;
    if (done < width) {
        // The columns that do not fill a vector.
        int const rest = width - done;
        ConstGdfFeatures tail;
        for (size_t dir = 0; dir < gdf_num_dirs; ++dir) {
            tail.lap.at(dir) = features.lap.at(dir).subview(done / 2, 0, rest / 2, height / 2);
        }
        tail.cls = features.cls.subview(done / 2, 0, rest / 2, height / 2);
        nyav2::gdf_inference_unit(
            window.subview(done, 0, rest + (2 * gdf_border), window.height),
            depth,
            qp_idx,
            ref_dst_idx,
            tail,
            err.subview(done, 0, rest, height)
        );
    }
}

void gdf_compensation_unit(
    PlaneView const rec,
    ConstResidualView const err,
    BitDepth const depth,
    int const scale
) {
    int const err_shift = error_precision - bit_count(depth);
    int const half = (1 << err_shift) / 2;
    __m256i const scale_lanes = _mm256_set1_epi16(static_cast<int16_t>(scale));
    __m256i const half_lanes = _mm256_set1_epi16(static_cast<int16_t>(half));
    __m256i const max_lanes = _mm256_set1_epi16(static_cast<int16_t>(max_sample(depth)));
    __m128i const shift = _mm_cvtsi32_si128(err_shift);
    int const chunks = rec.width / gdf_lanes;
    for (int y = 0; y < rec.height; ++y) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            int const column = chunk * gdf_lanes;
            __m256i const error = yy_loadu_256(err.data + (y * err.stride) + column);
            __m256i const negative = _mm256_cmpgt_epi16(_mm256_setzero_si256(), error);
            // Round2(scale * |error|, shift) with the sign of the error.
            __m256i const magnitude = _mm256_srl_epi16(
                _mm256_add_epi16(
                    _mm256_mullo_epi16(_mm256_abs_epi16(error), scale_lanes),
                    half_lanes
                ),
                shift
            );
            __m256i const delta = _mm256_sub_epi16(_mm256_xor_si256(magnitude, negative), negative);
            Sample* const sample = rec.data + (y * rec.stride) + column;
            __m256i const sum = _mm256_add_epi16(delta, yy_loadu_256(sample));
            yy_storeu_256(
                sample,
                _mm256_min_epi16(_mm256_max_epi16(sum, _mm256_setzero_si256()), max_lanes)
            );
        }
    }
    int const done = chunks * gdf_lanes;
    if (done < rec.width) {
        // The columns that do not fill a vector.
        nyav2::gdf_compensation_unit(
            rec.subview(done, 0, rec.width - done, rec.height),
            err.subview(done, 0, rec.width - done, rec.height),
            depth,
            scale
        );
    }
}

} // namespace nyav2::avx2

// NOLINTEND(bugprone-signed-bitwise, modernize-avoid-c-arrays, portability-simd-intrinsics)
