#include "Filter/temporal_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

void filter_add(
    ConstPlaneView const centre,
    ConstPlaneView const predicted,
    FilterCountView const count,
    FilterTotalView const total,
    int const block_weight,
    int const strength
) {
    int const block_width = centre.width;
    int const block_height = centre.height;
    auto const index = [&](int row, int column) {
        return (static_cast<size_t>(row) * static_cast<size_t>(block_width))
               + static_cast<size_t>(column);
    };
    std::array<int32_t, static_cast<size_t>(filter_block_max_side) * filter_block_max_side>
        squares{};
    for (int r = 0; r < block_height; ++r) {
        for (int c = 0; c < block_width; ++c) {
            int32_t const diff = static_cast<int32_t>(centre.row(r)[static_cast<size_t>(c)])
                                 - static_cast<int32_t>(predicted.row(r)[static_cast<size_t>(c)]);
            squares[index(r, c)] = diff * diff;
        }
    }
    int const rounding =
        strength > 0 ? static_cast<int>(1U << static_cast<unsigned>(strength - 1)) : 0;
    for (int r = 0; r < block_height; ++r) {
        for (int c = 0; c < block_width; ++c) {
            int64_t window = 0;
            int samples = 0;
            for (int dr = std::max(r - 1, 0); dr <= std::min(r + 1, block_height - 1); ++dr) {
                for (int dc = std::max(c - 1, 0); dc <= std::min(c + 1, block_width - 1); ++dc) {
                    window += squares[index(dr, dc)];
                    ++samples;
                }
            }
            auto const scaled = static_cast<uint64_t>((window * 3 / samples) + rounding);
            int64_t const modifier = std::min<int64_t>(
                static_cast<int64_t>(scaled >> static_cast<unsigned>(strength)),
                16
            );
            auto const weight = static_cast<uint32_t>((16 - modifier) * block_weight);
            uint16_t& sum_count = count.row(r)[static_cast<size_t>(c)];
            sum_count = static_cast<uint16_t>(sum_count + weight);
            total.row(r)[static_cast<size_t>(c)] +=
                weight * predicted.row(r)[static_cast<size_t>(c)];
        }
    }
}

void filter_finish(
    ConstFilterCountView const count,
    ConstFilterTotalView const total,
    PlaneView const target
) {
    for (int r = 0; r < count.height; ++r) {
        for (int c = 0; c < count.width; ++c) {
            auto const at = static_cast<size_t>(c);
            target.row(r)[at] = static_cast<Sample>(
                (total.row(r)[at] + (count.row(r)[at] / 2U)) / count.row(r)[at]
            );
        }
    }
}

} // namespace nyav2
