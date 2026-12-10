// The source statistics terms of one block of samples, moved here from the candidate policy so
// that the dispatch table can hold a variant (ticket 72).

#include "Intra/sample_sums.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace nyav2 {

SampleSums& SampleSums::operator+=(SampleSums const& other) {
    sum += other.sum;
    sum_squares += other.sum_squares;
    gradient_x += other.gradient_x;
    gradient_y += other.gradient_y;
    for (size_t i = 0; i < gradient_bins; ++i) {
        gradient_histogram[i] += other.gradient_histogram[i];
    }
    return *this;
}

namespace {

// The bin of the orientation of the edge through a sample with gradient (gx, gy), gy pointing
// down. The gradient is perpendicular to the edge. Bins are 22.5 degrees wide and centred on
// multiples of 22.5, in the intra mode convention (counter-clockwise from the x axis, y up).
[[nodiscard]] size_t edge_bin(int gx, int gy_down) {
    // The gradient's orientation in [0, 180) with y up.
    int x = gx;
    int y = -gy_down;
    if (y < 0 || (y == 0 && x < 0)) {
        x = -x;
        y = -y;
    }
    // tan(11.25), tan(33.75), tan(56.25) and tan(78.75) in 1/1024.
    constexpr std::array<int64_t, 4> tangents{204, 684, 1533, 5148};
    int64_t const ax = std::abs(x);
    size_t bin = 4;
    for (size_t i = 0; i < tangents.size(); ++i) {
        if (int64_t{y} * 1024 < tangents[i] * ax) {
            bin = i;
            break;
        }
    }
    if (x < 0) {
        bin = (gradient_bins - bin) % gradient_bins;
    }
    // The edge is 90 degrees from the gradient.
    return (bin + (gradient_bins / 2)) % gradient_bins;
}

} // namespace

SampleSums sample_sums(ConstPlaneView plane, int x, int y, int width, int height) {
    SampleSums sums;
    for (int row = y; row < y + height; ++row) {
        std::span<Sample const> const line = plane.row(row);
        std::span<Sample const> const below = plane.row(std::min(row + 1, plane.height - 1));
        for (int col = x; col < x + width; ++col) {
            auto const c = static_cast<size_t>(col);
            int const value = line[c];
            int const right = line[static_cast<size_t>(std::min(col + 1, plane.width - 1))];
            int const gx = right - value;
            int const gy = below[c] - value;
            sums.sum += static_cast<uint64_t>(value);
            sums.sum_squares += static_cast<uint64_t>(value) * static_cast<uint64_t>(value);
            auto const ax = static_cast<uint64_t>(std::abs(gx));
            auto const ay = static_cast<uint64_t>(std::abs(gy));
            sums.gradient_x += ax;
            sums.gradient_y += ay;
            if (ax + ay != 0) {
                sums.gradient_histogram[edge_bin(gx, gy)] += ax + ay;
            }
        }
    }
    return sums;
}

} // namespace nyav2
