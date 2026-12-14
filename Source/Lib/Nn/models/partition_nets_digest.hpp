#pragma once

#include <cstdint>

// Written by `tools/nn_export.py partition-nets`: FNV-1a (`embedded_digest`, Nn/avm_models.hpp)
// over partition_joint_intra.nynn and then partition_joint_inter.nynn, and over
// test/Codec/vectors/partition_nets.svnt.

namespace nyav2 {

inline constexpr uint64_t partition_nets_digest = 0x227111AFC2823EE3;
inline constexpr uint64_t partition_net_vectors_digest = 0x1EE9F9CAEA080BD2;

} // namespace nyav2
