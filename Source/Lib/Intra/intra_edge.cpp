// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/reconintra.c (intra_edge_filter_strength,
// av2_filter_intra_edge_high_c, filter_intra_edge_corner_high).

#include "Intra/intra_edge.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace nyav2 {

namespace {

// AVM: INTRA_EDGE_TAPS and the kernels of av2_filter_intra_edge_high_c, one per strength.
constexpr int edge_taps = 5;

using EdgeKernel = std::array<int, edge_taps>;

constexpr std::array<EdgeKernel, 3> edge_kernels = {
    EdgeKernel{0, 4, 8, 4, 0},
    EdgeKernel{0, 5, 6, 5, 0},
    EdgeKernel{2, 4, 4, 4, 2},
};

} // namespace

int intra_edge_filter_strength(int width, int height, int delta, IntraEdgeFilterType type) {
    int const d = std::abs(delta);
    int const blk_wh = width + height;
    int strength = 0;
    if (type == IntraEdgeFilterType::Normal) {
        if (blk_wh <= 8) {
            if (d >= 56) {
                strength = 1;
            }
        } else if (blk_wh <= 16) { // AVM splits this at 12 into two identical branches.
            if (d >= 40) {
                strength = 1;
            }
        } else if (blk_wh <= 24) {
            if (d >= 8) {
                strength = 1;
            }
            if (d >= 16) {
                strength = 2;
            }
            if (d >= 32) {
                strength = 3;
            }
        } else if (blk_wh <= 32) {
            if (d >= 1) {
                strength = 1;
            }
            if (d >= 4) {
                strength = 2;
            }
            if (d >= 32) {
                strength = 3;
            }
        } else if (d >= 1) {
            strength = 3;
        }
    } else {
        if (blk_wh <= 8) {
            if (d >= 40) {
                strength = 1;
            }
            if (d >= 64) {
                strength = 2;
            }
        } else if (blk_wh <= 16) {
            if (d >= 20) {
                strength = 1;
            }
            if (d >= 48) {
                strength = 2;
            }
        } else if (blk_wh <= 24) {
            if (d >= 4) {
                strength = 3;
            }
        } else if (d >= 1) {
            strength = 3;
        }
    }
    return strength;
}

void filter_intra_edge(std::span<Sample> edge, int strength) {
    if (strength == 0) {
        return;
    }
    auto const& kernel = edge_kernels[static_cast<size_t>(strength - 1)];
    int const size = static_cast<int>(edge.size());
    std::array<Sample, intra_edge_max_samples> source{};
    std::ranges::copy(edge, source.begin());
    for (int i = 1; i < size; ++i) {
        int sum = 0;
        for (int j = 0; j < edge_taps; ++j) {
            int const k = std::clamp(i - 2 + j, 0, size - 1);
            sum += source[static_cast<size_t>(k)] * kernel[static_cast<size_t>(j)];
        }
        edge[static_cast<size_t>(i)] = static_cast<Sample>((sum + 8) / 16);
    }
}

Sample filter_intra_edge_corner(Sample above_left, Sample above, Sample left) {
    int const sum = (left * 5) + (above_left * 6) + (above * 5);
    return static_cast<Sample>((sum + 8) / 16);
}

} // namespace nyav2
