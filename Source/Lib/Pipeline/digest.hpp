#pragma once

#include <cstdint>

namespace nyav2 {

// Skeleton only. The stages have no codec logic yet, so each one folds what it read and
// computed into a 64-bit hash. Two runs produce the same hashes exactly when every stage saw
// the same data, which is what the determinism test checks.
[[nodiscard]] constexpr uint64_t digest_mix(uint64_t digest, uint64_t value) {
    uint64_t x = digest ^ (value + 0x9e3779b97f4a7c15ULL + (digest << 6U) + (digest >> 2U));
    x ^= x >> 30U;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27U;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31U;
    return x;
}

} // namespace nyav2
