// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: avm_dsp/avg.c

#include "Dsp/hadamard.hpp"

#include "Common/bit_math.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

namespace {

// One 8-point butterfly over a column or row (hadamard_highbd_col8_{first,second}_pass). T is the
// intermediate width: int16_t for the first pass, int32_t for the second. Each stage is stored
// back in T, as upstream's typed locals are, so the first pass wraps at 16 bits.
template<typename T>
[[nodiscard]] std::array<T, 8> hadamard_8_point(std::array<T, 8> const& in) {
    T const b0 = static_cast<T>(in[0] + in[1]);
    T const b1 = static_cast<T>(in[0] - in[1]);
    T const b2 = static_cast<T>(in[2] + in[3]);
    T const b3 = static_cast<T>(in[2] - in[3]);
    T const b4 = static_cast<T>(in[4] + in[5]);
    T const b5 = static_cast<T>(in[4] - in[5]);
    T const b6 = static_cast<T>(in[6] + in[7]);
    T const b7 = static_cast<T>(in[6] - in[7]);

    T const c0 = static_cast<T>(b0 + b2);
    T const c1 = static_cast<T>(b1 + b3);
    T const c2 = static_cast<T>(b0 - b2);
    T const c3 = static_cast<T>(b1 - b3);
    T const c4 = static_cast<T>(b4 + b6);
    T const c5 = static_cast<T>(b5 + b7);
    T const c6 = static_cast<T>(b4 - b6);
    T const c7 = static_cast<T>(b5 - b7);

    // Output order is upstream's: coeff[0], [1], ... [7] in that sequence.
    return {
        static_cast<T>(c0 + c4),
        static_cast<T>(c2 - c6),
        static_cast<T>(c0 - c4),
        static_cast<T>(c2 + c6),
        static_cast<T>(c3 + c7),
        static_cast<T>(c3 - c7),
        static_cast<T>(c1 - c5),
        static_cast<T>(c1 + c5),
    };
}

// Butterfly across the four quadrants of `coeff`, each `quarter` entries long. Position i
// combines i, i + quarter, i + 2 * quarter and i + 3 * quarter, shifted right by `shift`.
void combine_quadrants(std::span<Coeff> coeff, size_t quarter, int shift) {
    for (size_t i = 0; i < quarter; ++i) {
        int32_t const a0 = coeff[i];
        int32_t const a1 = coeff[i + quarter];
        int32_t const a2 = coeff[i + (2 * quarter)];
        int32_t const a3 = coeff[i + (3 * quarter)];

        int32_t const b0 = asr(a0 + a1, shift);
        int32_t const b1 = asr(a0 - a1, shift);
        int32_t const b2 = asr(a2 + a3, shift);
        int32_t const b3 = asr(a2 - a3, shift);

        coeff[i] = b0 + b2;
        coeff[i + quarter] = b1 + b3;
        coeff[i + (2 * quarter)] = b0 - b2;
        coeff[i + (3 * quarter)] = b1 - b3;
    }
}

// Sum of a block's samples, accumulated in int as upstream does.
int block_sum(ConstPlaneView const block) {
    int sum = 0;
    for (int y = 0; y < block.height; ++y) {
        Sample const* const row = block.data + (y * block.stride);
        for (int x = 0; x < block.width; ++x) {
            sum += row[x];
        }
    }
    return sum;
}

} // namespace

void hadamard_8x8(ConstResidualView const diff, std::span<Coeff> const coeff) {
    // Column pass: column x of the residual becomes buffer[8x .. 8x + 7]. 16 bits throughout.
    std::array<int16_t, 64> buffer{};
    for (size_t x = 0; x < 8; ++x) {
        std::array<int16_t, 8> column{};
        for (size_t y = 0; y < 8; ++y) {
            column[y] =
                diff.data[(static_cast<ptrdiff_t>(y) * diff.stride) + static_cast<ptrdiff_t>(x)];
        }
        std::array<int16_t, 8> const out = hadamard_8_point<int16_t>(column);
        for (size_t k = 0; k < 8; ++k) {
            buffer[(8 * x) + k] = out[k];
        }
    }

    // Row pass: column x of buffer (entries buffer[x], buffer[x + 8], ...). 32 bits throughout.
    for (size_t x = 0; x < 8; ++x) {
        std::array<int32_t, 8> column{};
        for (size_t k = 0; k < 8; ++k) {
            column[k] = buffer[x + (8 * k)];
        }
        std::array<int32_t, 8> const out = hadamard_8_point<int32_t>(column);
        for (size_t k = 0; k < 8; ++k) {
            coeff[(8 * x) + k] = out[k];
        }
    }
}

void hadamard_16x16(ConstResidualView const diff, std::span<Coeff> const coeff) {
    // Quadrants in AVM order: top-left, top-right, bottom-left, bottom-right.
    for (int idx = 0; idx < 4; ++idx) {
        ConstResidualView const quadrant = diff.subview((idx % 2) * 8, (idx / 2) * 8, 8, 8);
        hadamard_8x8(quadrant, coeff.subspan(static_cast<size_t>(idx) * 64, 64));
    }
    combine_quadrants(coeff, 64, 1);
}

void hadamard_32x32(ConstResidualView const diff, std::span<Coeff> const coeff) {
    // Quadrants in AVM order: top-left, top-right, bottom-left, bottom-right.
    for (int idx = 0; idx < 4; ++idx) {
        ConstResidualView const quadrant = diff.subview((idx % 2) * 16, (idx / 2) * 16, 16, 16);
        hadamard_16x16(quadrant, coeff.subspan(static_cast<size_t>(idx) * 256, 256));
    }
    combine_quadrants(coeff, 256, 2);
}

int satd(std::span<Coeff const> const coeff) {
    int total = 0;
    for (int32_t const value : coeff) {
        total += std::abs(value);
    }
    return total;
}

int64_t hadamard_satd(ConstResidualView const diff) {
    std::array<Coeff, 64> coeff{};
    int64_t total = 0;
    for (int y = 0; y < diff.height; y += 8) {
        for (int x = 0; x < diff.width; x += 8) {
            hadamard_8x8(diff.subview(x, y, 8, 8), coeff);
            total += satd(coeff);
        }
    }
    return total;
}

uint32_t min_dc_v_h_satd(
    ConstPlaneView const source,
    Sample const dc,
    std::span<Sample const> const above,
    std::span<Sample const> const left
) {
    // The transform of a repeated row or column has just one nonzero row or column,
    // eight times the edge's 1D transform. Start with the source SATD and accumulate
    // just the changes on those axes. The best predictor must be the same on every tile.
    auto const edge = [](Sample const* samples) {
        std::array<Coeff, 8> values{};
        std::copy_n(samples, 8, values.begin());
        return hadamard_8_point(values);
    };
    int total = 0;
    int constant = 0;
    int vertical = 0;
    int horizontal = 0;
    for (int y = 0; y < source.height; y += 8) {
        auto const column = edge(left.data() + y);
        for (int x = 0; x < source.width; x += 8) {
            auto const row = edge(above.data() + x);
            std::array<Residual, 64> tile{};
            for (int r = 0; r < 8; ++r) {
                std::copy_n(source.row(y + r).data() + x, 8, tile.data() + (ptrdiff_t{8} * r));
            }
            std::array<Coeff, 64> coeff{};
            hadamard_8x8({tile.data(), 8, 8, 8}, coeff);
            total += satd(coeff);
            constant += std::abs(coeff[0] - (64 * dc)) - coeff[0];
            for (size_t i = 0; i < 8; ++i) {
                vertical += std::abs(coeff[i] - (8 * row[i])) - std::abs(coeff[i]);
                horizontal += std::abs(coeff[8 * i] - (8 * column[i])) - std::abs(coeff[8 * i]);
            }
        }
    }
    return static_cast<uint32_t>(total + std::min({constant, vertical, horizontal}));
}

uint32_t avg_4x4(ConstPlaneView const block) {
    return static_cast<uint32_t>(asr(block_sum(block) + 8, 4));
}

uint32_t avg_8x8(ConstPlaneView const block) {
    return static_cast<uint32_t>(asr(block_sum(block) + 32, 6));
}

MinMax minmax_8x8(ConstPlaneView const a, ConstPlaneView const b) {
    // AVM starts the minimum at 255, not at the largest possible difference. A block whose
    // differences all exceed 255 therefore reports min 255. Kept for bit-exact parity.
    MinMax result{.min = 255, .max = 0};
    for (int y = 0; y < 8; ++y) {
        Sample const* const row_a = a.data + (y * a.stride);
        Sample const* const row_b = b.data + (y * b.stride);
        for (int x = 0; x < 8; ++x) {
            int const diff = std::abs(row_a[x] - row_b[x]);
            result.min = diff < result.min ? diff : result.min;
            result.max = diff > result.max ? diff : result.max;
        }
    }
    return result;
}

} // namespace nyav2
