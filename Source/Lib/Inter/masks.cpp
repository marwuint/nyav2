#include "Inter/masks.hpp"

#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Inter/inter_types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

namespace {

// ----- Wedge mask tables, as defined in 7.13.3.27 -----

// The spec's wedge angle names are the angle in degrees.
enum WedgeAngle : uint8_t {
    Wedge0,
    Wedge14,
    Wedge27,
    Wedge45,
    Wedge63,
    Wedge90,
    Wedge117,
    Wedge135,
    Wedge153,
    Wedge166,
    Wedge180,
    Wedge194,
    Wedge207,
    Wedge225,
    Wedge243,
    Wedge270,
    Wedge297,
    Wedge315,
    Wedge333,
    Wedge346,
};

constexpr std::array<int8_t, wedge_angle_count> wedge_cos_lut{
    4, 4, 4, 2, 2, 0, -2, -2, -4, -4, -4, -4, -4, -2, -2, 0, 2, 2, 4, 4,
};

constexpr std::array<int8_t, wedge_angle_count> wedge_sin_lut{
    0, -1, -2, -2, -4, -4, -4, -2, -2, -1, 0, 1, 2, 2, 4, 4, 4, 2, 2, 1,
};

constexpr int wedge_bld_lut_size = 32;

constexpr std::array<uint8_t, wedge_bld_lut_size> pos_dist_2_bld_weight{
    8,  8,  9,  9,  10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14,
    14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16,
};

constexpr std::array<uint8_t, wedge_bld_lut_size> neg_dist_2_bld_weight{
    8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
};

// The direction of a wedge and the offsets of its line in eighths of the block.
struct WedgeCode {
    WedgeAngle direction;
    uint8_t x_offset;
    uint8_t y_offset;

    constexpr WedgeCode(WedgeAngle direction_in, uint8_t x_offset_in, uint8_t y_offset_in)
        : direction(direction_in)
        , x_offset(x_offset_in)
        , y_offset(y_offset_in) {}
};

// clang-format off
constexpr auto wedge_codebook = std::to_array<WedgeCode>({
    {Wedge0, 5, 4},   {Wedge0, 6, 4},   {Wedge0, 7, 4},
    {Wedge14, 4, 4},  {Wedge14, 5, 4},  {Wedge14, 6, 4},
    {Wedge14, 7, 4},  {Wedge27, 4, 4},  {Wedge27, 5, 4},
    {Wedge27, 6, 4},  {Wedge27, 7, 4},  {Wedge45, 4, 4},
    {Wedge45, 5, 4},  {Wedge45, 6, 4},  {Wedge45, 7, 4},
    {Wedge63, 4, 4},  {Wedge63, 4, 3},  {Wedge63, 4, 2},
    {Wedge63, 4, 1},  {Wedge90, 4, 3},  {Wedge90, 4, 2},
    {Wedge90, 4, 1},  {Wedge117, 4, 4}, {Wedge117, 4, 3},
    {Wedge117, 4, 2}, {Wedge117, 4, 1}, {Wedge135, 4, 4},
    {Wedge135, 3, 4}, {Wedge135, 2, 4}, {Wedge135, 1, 4},
    {Wedge153, 4, 4}, {Wedge153, 3, 4}, {Wedge153, 2, 4},
    {Wedge153, 1, 4}, {Wedge166, 4, 4}, {Wedge166, 3, 4},
    {Wedge166, 2, 4}, {Wedge166, 1, 4}, {Wedge180, 3, 4},
    {Wedge180, 2, 4}, {Wedge180, 1, 4}, {Wedge194, 3, 4},
    {Wedge194, 2, 4}, {Wedge194, 1, 4}, {Wedge207, 3, 4},
    {Wedge207, 2, 4}, {Wedge207, 1, 4}, {Wedge225, 3, 4},
    {Wedge225, 2, 4}, {Wedge225, 1, 4}, {Wedge243, 4, 5},
    {Wedge243, 4, 6}, {Wedge243, 4, 7}, {Wedge270, 4, 5},
    {Wedge270, 4, 6}, {Wedge270, 4, 7}, {Wedge297, 4, 5},
    {Wedge297, 4, 6}, {Wedge297, 4, 7}, {Wedge315, 5, 4},
    {Wedge315, 6, 4}, {Wedge315, 7, 4}, {Wedge333, 5, 4},
    {Wedge333, 6, 4}, {Wedge333, 7, 4}, {Wedge346, 5, 4},
    {Wedge346, 6, 4}, {Wedge346, 7, 4},
});
static_assert(wedge_codebook.size() == wedge_count);
// clang-format on

// MasterMask[boundary][angle][n][m] of 7.13.3.27, for one position of the master mask.
[[nodiscard]] constexpr int master_mask(WedgeBoundary boundary, int angle, int n, int m) {
    auto const index = static_cast<size_t>(angle);
    int const y = ((n * 2) - wedge_master_size + 1) * wedge_sin_lut[index];
    int d = (((m * 2) - wedge_master_size + 1) * wedge_cos_lut[index]) + y;
    if (boundary == WedgeBoundary::Sharp) {
        d *= 2;
    }
    int const clamp_d = std::clamp(d, -(wedge_bld_lut_size - 1), wedge_bld_lut_size - 1);
    auto const weight = clamp_d >= 0 ? pos_dist_2_bld_weight[static_cast<size_t>(clamp_d)]
                                     : neg_dist_2_bld_weight[static_cast<size_t>(-clamp_d)];
    return weight * 4;
}

// ----- Intra mode variant mask table, as defined in 7.13.3.29 -----

constexpr int ii_weights_size = 128;

constexpr std::array<uint8_t, ii_weights_size> ii_weights_1d{
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31, 30, 29,
    28, 27, 26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16, 16, 15, 15, 14, 14, 13,
    13, 12, 12, 12, 11, 11, 10, 10, 10, 9,  9,  9,  8,  8,  8,  8,  7,  7,  7,  7,  6,  6,
    6,  6,  6,  5,  5,  5,  5,  5,  4,  4,  4,  4,  4,  4,  4,  4,  3,  3,  3,  3,  3,  3,
    3,  3,  3,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
};

} // namespace

void wedge_mask(BlockSize size, int wedge_index, int sign, MaskView out) {
    wedge_mask_at(size, wedge_index, sign, 0, 0, out);
}

void wedge_mask_at(BlockSize size, int wedge_index, int sign, int x, int y, MaskView out) {
    int const width = block_width(size);
    int const height = block_height(size);
    WedgeBoundary const boundary = wedge_boundary(size);
    WedgeCode const& code = wedge_codebook[static_cast<size_t>(wedge_index)];
    int const x_offset = (wedge_master_size / 2) - ((code.x_offset * width) / 8) + x;
    int const y_offset = (wedge_master_size / 2) - ((code.y_offset * height) / 8) + y;
    for (int i = 0; i < out.height; ++i) {
        std::span<MaskWeight> const row = out.row(i);
        for (int j = 0; j < out.width; ++j) {
            int const weight = master_mask(boundary, code.direction, y_offset + i, x_offset + j);
            row[static_cast<size_t>(j)] =
                static_cast<MaskWeight>(sign == 0 ? weight : mask_weight_max - weight);
        }
    }
}

namespace {

// The rows of every wedge of every block size that carries one, a block size's wedges at
// `first[size]`, `block_height` runs each.
struct WedgeRunTable {
    // The heights of the sixteen sizes of `wedge_allowed` sum to 480.
    static constexpr size_t rows = size_t{480} * wedge_count;
    std::array<WedgeRun, rows> runs{};
    std::array<uint32_t, block_size_count> first{};
};

[[nodiscard]] WedgeRunTable build_wedge_runs() {
    WedgeRunTable table;
    size_t next = 0;
    std::array<MaskWeight, 64> weights{};
    for (size_t index = 0; index < block_size_count; ++index) {
        auto const size = static_cast<BlockSize>(index);
        if (!wedge_allowed(size)) {
            continue;
        }
        table.first[index] = static_cast<uint32_t>(next);
        int const width = block_width(size);
        for (int wedge = 0; wedge < wedge_count; ++wedge) {
            for (int row = 0; row < block_height(size); ++row) {
                wedge_mask_at(size, wedge, 0, 0, row, MaskView(weights.data(), width, width, 1));
                auto const first = [&](int x) {
                    return weights[static_cast<size_t>(x)] > mask_weight_max / 2;
                };
                int begin = 0;
                while (begin < width && !first(begin)) {
                    ++begin;
                }
                int end = begin;
                while (end < width && first(end)) {
                    ++end;
                }
                table.runs[next++] = {
                    .begin = static_cast<uint8_t>(begin),
                    .end = static_cast<uint8_t>(end),
                };
            }
        }
    }
    NY_ASSERT(next == WedgeRunTable::rows);
    return table;
}

} // namespace

std::span<WedgeRun const> wedge_runs(BlockSize size, int wedge_index) {
    static WedgeRunTable const table = build_wedge_runs();
    auto const height = static_cast<size_t>(block_height(size));
    return std::span(table.runs)
        .subspan(table.first[to_index(size)] + (static_cast<size_t>(wedge_index) * height), height);
}

void diff_weight_mask(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    BitDepth depth,
    bool inverted,
    MaskView out
) {
    int const round_bits = (bit_count(depth) - 8) + inter_rounding(depth, true).post_round;
    for (int i = 0; i < out.height; ++i) {
        std::span<InterPred const> const row0 = pred0.row(i);
        std::span<InterPred const> const row1 = pred1.row(i);
        std::span<MaskWeight> const row = out.row(i);
        for (size_t j = 0; j < row.size(); ++j) {
            auto const diff = static_cast<int>(round2(std::abs(row0[j] - row1[j]), round_bits));
            int const weight = std::clamp(38 + (diff / 16), 0, mask_weight_max);
            row[j] = static_cast<MaskWeight>(inverted ? mask_weight_max - weight : weight);
        }
    }
}

void smooth_inter_intra_mask(InterIntraMode mode, MaskView out) {
    int const size_scale = ii_weights_size / std::max(out.height, out.width);
    for (int i = 0; i < out.height; ++i) {
        std::span<MaskWeight> const row = out.row(i);
        for (int j = 0; j < out.width; ++j) {
            int weight = mask_weight_max / 2;
            switch (mode) {
            case InterIntraMode::V:
                weight = ii_weights_1d[static_cast<size_t>(i) * static_cast<size_t>(size_scale)];
                break;
            case InterIntraMode::H:
                weight = ii_weights_1d[static_cast<size_t>(j) * static_cast<size_t>(size_scale)];
                break;
            case InterIntraMode::Smooth:
                weight = ii_weights_1d
                    [static_cast<size_t>(std::min(i, j)) * static_cast<size_t>(size_scale)];
                break;
            case InterIntraMode::Dc:
                break;
            }
            row[static_cast<size_t>(j)] = static_cast<MaskWeight>(weight);
        }
    }
}

} // namespace nyav2
