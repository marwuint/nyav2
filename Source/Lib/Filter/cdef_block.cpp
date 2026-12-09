// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/cdef_block.c, av2/common/cdef.h
#include "Filter/cdef_block.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>

namespace nyav2 {

namespace {

// Arithmetic right shift. C++20 defines `>>` on negative values as an arithmetic shift, as
// AVM relies on.
constexpr int asr(int value, int shift) {
    return value >> shift; // NOLINT(bugprone-signed-bitwise)
}

constexpr auto very_large = static_cast<int16_t>(cdef_very_large);

constexpr int sign_int(int i) {
    return i < 0 ? -1 : 1;
}

int constrain(int diff, int threshold, int damping) {
    if (threshold == 0) {
        return 0;
    }
    int const shift = std::max(0, damping - (std::bit_width(static_cast<unsigned>(threshold)) - 1));
    return sign_int(diff)
           * std::min(std::abs(diff), std::max(0, threshold - asr(std::abs(diff), shift)));
}

int coeff_shift_of(BitDepth depth) {
    return bit_count(depth) - 8;
}

void filter_block_internal(
    PlaneView dst,
    ConstPlaneView in,
    CdefFilterParams const& params,
    bool enable_primary,
    bool enable_secondary
) {
    bool const clipping_required = enable_primary && enable_secondary;
    int const coeff_shift = coeff_shift_of(params.depth);
    std::array<int, 2> const& pri_taps =
        cdef_pri_taps[static_cast<size_t>(asr(params.pri_strength, coeff_shift) % 2)];
    for (int i = 0; i < in.height; i++) {
        for (int j = 0; j < in.width; j++) {
            Sample const* const center = in.data + (i * in.stride) + j;
            int16_t sum = 0;
            int16_t y = 0;
            auto const x = static_cast<int16_t>(*center);
            int max = x;
            int min = x;
            for (size_t k = 0; k < 2; k++) {
                if (enable_primary) {
                    auto const p0 = static_cast<int16_t>(center[cdef_direction(params.dir)[k]]);
                    auto const p1 = static_cast<int16_t>(center[-cdef_direction(params.dir)[k]]);
                    sum = static_cast<int16_t>(
                        sum
                        + (pri_taps[k] * constrain(p0 - x, params.pri_strength, params.pri_damping))
                    );
                    sum = static_cast<int16_t>(
                        sum
                        + (pri_taps[k] * constrain(p1 - x, params.pri_strength, params.pri_damping))
                    );
                    if (clipping_required) {
                        if (p0 != very_large) {
                            max = std::max<int>(p0, max);
                        }
                        if (p1 != very_large) {
                            max = std::max<int>(p1, max);
                        }
                        min = std::min<int>(p0, min);
                        min = std::min<int>(p1, min);
                    }
                }
                if (enable_secondary) {
                    std::array<int, 2> const plus = cdef_direction(params.dir + 2);
                    std::array<int, 2> const minus = cdef_direction(params.dir - 2);
                    auto const s0 = static_cast<int16_t>(center[plus[k]]);
                    auto const s1 = static_cast<int16_t>(center[-plus[k]]);
                    auto const s2 = static_cast<int16_t>(center[minus[k]]);
                    auto const s3 = static_cast<int16_t>(center[-minus[k]]);
                    if (clipping_required) {
                        for (int16_t const s : {s0, s1, s2, s3}) {
                            if (s != very_large) {
                                max = std::max<int>(s, max);
                            }
                            min = std::min<int>(s, min);
                        }
                    }
                    for (int16_t const s : {s0, s1, s2, s3}) {
                        sum = static_cast<int16_t>(
                            sum
                            + (cdef_sec_taps[k]
                               * constrain(s - x, params.sec_strength, params.sec_damping))
                        );
                    }
                }
            }
            y = static_cast<int16_t>(x + asr(8 + sum - (sum < 0 ? 1 : 0), 4));
            if (clipping_required) {
                y = static_cast<int16_t>(std::clamp<int>(y, min, max));
            }
            dst.data[(i * dst.stride) + j] = static_cast<Sample>(y);
        }
    }
}

} // namespace

CdefDirection cdef_find_dir(ConstPlaneView const block, BitDepth const depth) {
    int const coeff_shift = coeff_shift_of(depth);
    std::array<int32_t, 8> cost{};
    std::array<std::array<int, 15>, 8> partial{};
    int32_t best_cost = 0;
    int best_dir = 0;
    // Instead of dividing by n between 2 and 8, multiply by 3*5*7*8/n. The output is 840 times
    // larger, which does not matter when searching for the maximum.
    static constexpr std::array<int, 9> div_table{0, 840, 420, 280, 210, 168, 140, 120, 105};
    for (size_t i = 0; i < 8; i++) {
        for (size_t j = 0; j < 8; j++) {
            // Subtracting 128 reduces the range of the squared partial sums.
            int const x =
                asr(block.data
                        [(static_cast<ptrdiff_t>(i) * block.stride) + static_cast<ptrdiff_t>(j)],
                    coeff_shift)
                - 128;
            partial[0][i + j] += x;
            partial[1][i + (j / 2)] += x;
            partial[2][i] += x;
            partial[3][3 + i - (j / 2)] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - (i / 2) + j] += x;
            partial[6][j] += x;
            partial[7][(i / 2) + j] += x;
        }
    }
    for (size_t i = 0; i < 8; i++) {
        cost[2] += partial[2][i] * partial[2][i];
        cost[6] += partial[6][i] * partial[6][i];
    }
    cost[2] *= div_table[8];
    cost[6] *= div_table[8];
    for (size_t i = 0; i < 7; i++) {
        cost[0] += ((partial[0][i] * partial[0][i]) + (partial[0][14 - i] * partial[0][14 - i]))
                   * div_table[i + 1];
        cost[4] += ((partial[4][i] * partial[4][i]) + (partial[4][14 - i] * partial[4][14 - i]))
                   * div_table[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * div_table[8];
    cost[4] += partial[4][7] * partial[4][7] * div_table[8];
    for (size_t i = 1; i < 8; i += 2) {
        for (size_t j = 0; j < 4 + 1; j++) {
            cost[i] += partial[i][3 + j] * partial[i][3 + j];
        }
        cost[i] *= div_table[8];
        for (size_t j = 0; j < 4 - 1; j++) {
            cost[i] += ((partial[i][j] * partial[i][j]) + (partial[i][10 - j] * partial[i][10 - j]))
                       * div_table[(2 * j) + 2];
        }
    }
    for (size_t i = 0; i < 8; i++) {
        if (cost[i] > best_cost) {
            best_cost = cost[i];
            best_dir = static_cast<int>(i);
        }
    }
    // Difference between the optimal variance and the variance along the orthogonal direction.
    // The sum(x^2) terms cancel out.
    int32_t var = best_cost - cost[static_cast<size_t>((best_dir + 4) % 8)];
    // Normally a division by 840, but 1024 is close enough for how the result is used.
    var = asr(var, 10);
    return {.dir = best_dir, .var = var};
}

void cdef_filter_block(
    CdefFilterKind const kind,
    PlaneView const dst,
    ConstPlaneView const in,
    CdefFilterParams const& params
) {
    switch (kind) {
    case CdefFilterKind::PrimaryAndSecondary:
        filter_block_internal(dst, in, params, true, true);
        break;
    case CdefFilterKind::PrimaryOnly:
        filter_block_internal(dst, in, params, true, false);
        break;
    case CdefFilterKind::SecondaryOnly:
        filter_block_internal(dst, in, params, false, true);
        break;
    case CdefFilterKind::Copy:
        filter_block_internal(dst, in, params, false, false);
        break;
    }
}

} // namespace nyav2
