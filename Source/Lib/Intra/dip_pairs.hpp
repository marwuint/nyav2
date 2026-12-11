#pragma once

#include <array>
#include <cstdint>

namespace nyav2 {

// One read-only table shared by the AVX2 and AVX-512 kernels.
using DipPairs = std::array<std::array<std::array<int16_t, 128>, 6>, 6>;
extern DipPairs const dip_pairs;

} // namespace nyav2
