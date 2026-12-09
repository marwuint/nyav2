#pragma once

#include "Entropy/cdf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

// A random valid adaptive CDF for an alphabet of `nsymbs` symbols: sorted cumulative counts in
// [1, 32767] (ties allowed, as in AVM's default tables), a random counter and random rate slots.
// Cumulative counts are spread uniformly or clustered at either end to cover skewed models.
inline std::vector<nyav2::CdfProb> random_cdf(std::mt19937& rng, int const nsymbs) {
    std::vector<nyav2::CdfProb> cdf(nyav2::cdf_size(nsymbs), 0);
    std::vector<int> cumulative(static_cast<size_t>(nsymbs) - 1);
    int const style = static_cast<int>(rng() % 4);
    for (int& c : cumulative) {
        switch (style) {
        case 0:
            c = static_cast<int>(rng() % 32767) + 1;
            break;
        case 1:
            c = static_cast<int>(rng() % 300) + 1;
            break;
        case 2:
            c = 32767 - static_cast<int>(rng() % 300);
            break;
        default:
            c = (rng() & 1U) != 0 ? 32767 - static_cast<int>(rng() % 40)
                                  : static_cast<int>(rng() % 40) + 1;
            break;
        }
    }
    std::ranges::sort(cumulative);
    for (size_t i = 0; i < cumulative.size(); ++i) {
        cdf[i] = nyav2::icdf(cumulative[i]);
    }
    auto const n = static_cast<size_t>(nsymbs);
    cdf[n - 1] = 0;
    cdf[n] = static_cast<nyav2::CdfProb>(rng() % 33);
    for (size_t i = 1; i <= 3; ++i) {
        cdf[n + i] = static_cast<nyav2::CdfProb>(rng() % 7);
    }
    return cdf;
}
