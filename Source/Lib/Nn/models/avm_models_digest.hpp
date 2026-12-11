#pragma once

#include <cstdint>

// Written by `tools/nn_export.py avm-models --write`: FNV-1a (`embedded_digest`,
// Nn/avm_models.hpp) over the model files in the order of `AvmModel`, and over
// test/Nn/vectors/avm_models.svnt.

namespace nyav2 {

inline constexpr uint64_t avm_models_digest = 0x05CA642B68E6C5AC;
inline constexpr uint64_t avm_model_vectors_digest = 0x88272A9A5D8712F9;

} // namespace nyav2
