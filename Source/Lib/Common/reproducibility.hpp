#pragma once

#include <cstdint>

namespace nyav2 {

// Whether a model's or a policy's answers are a function of its inputs on every machine and at
// every thread count (see "Two reproducibility classes" in Docs/architecture.md).
enum class Reproducibility : uint8_t {
    Reproducible,
    NonReproducible,
};

} // namespace nyav2
