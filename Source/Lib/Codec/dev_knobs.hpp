#pragma once
// DEVELOPMENT ONLY, never committed: tuning values from the environment for benchmark sweeps.
#include <cstdlib>
namespace nyav2 {
inline int dev_knob(char const* name, int fallback) {
    char const* const value = std::getenv(name); // NOLINT
    return value != nullptr ? std::atoi(value) : fallback; // NOLINT
}
} // namespace nyav2
