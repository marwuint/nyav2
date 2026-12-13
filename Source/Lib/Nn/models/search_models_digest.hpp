#pragma once

#include <cstdint>

// Written by `tools/train/partition.py export`: FNV-1a (`embedded_digest`, Nn/avm_models.hpp)
// over the model files in the order of `SearchModel`.

namespace nyav2 {

inline constexpr uint64_t search_models_digest = 0x703F64F33CA96AED;

} // namespace nyav2
