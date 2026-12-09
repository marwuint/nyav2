// Copyright (c) 2024, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm-enc: av2/encoder/intra_mode_mlp_weights.h, av2/encoder/intra_mode_mlp.c

#pragma once

#include "Nn/nn_model.hpp"

#include <cstdint>
#include <span>

namespace nyav2 {

// AVM's intra mode MLP (104 -> 128 -> 64 -> 32 -> 13, ReLU), quantised by
// `tools/nn_export.py avm-intra-mlp`: an example of a model embedded in the library and the
// reference model of the tests. It is not used by the encoder. Its 13 scores rank the
// non-directional and directional luma modes in AVM's order; AVM keeps the top 5.
//
// Features, in the integer units of the decision point:
//   0..63    the block downsampled to 8x8 by nearest neighbour, as samples
//   64, 66   above and left mode, 0 to 12, or 13 when unavailable
//   65, 67   above and left angle delta, -3 to 3, or 0 when unavailable
//   68, 69   block width and height in samples
//   70       qindex, 0 to 255
//   71       1 in an inter frame, else 0
//   72..103  32-bin histogram of Sobel gradient angles, each bin's share of the total gradient
//            magnitude in Q16 (65536 is all of it)
[[nodiscard]] ModelSignature avm_intra_mode_mlp_signature();

// The model file, integer numeric kind.
[[nodiscard]] std::span<uint8_t const> avm_intra_mode_mlp_model();

} // namespace nyav2
