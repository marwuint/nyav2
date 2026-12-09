// Copyright (c) 2024, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm-enc: av2/encoder/intra_mode_mlp_weights.h

#include "Nn/avm_intra_mode_mlp.hpp"

namespace nyav2 {

namespace {

// Written by `tools/nn_export.py avm-intra-mlp --write`.
// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t model_bytes[] = {
#embed "avm_intra_mode_mlp.nynn"
};

} // namespace

ModelSignature avm_intra_mode_mlp_signature() {
    return {
        .feature_set = "avm_intra_mode_mlp_v1",
        .feature_count = 104,
        .patch_channels = 0,
        .patch_height = 0,
        .patch_width = 0,
        .output_count = 13,
    };
}

std::span<uint8_t const> avm_intra_mode_mlp_model() {
    return model_bytes;
}

} // namespace nyav2
