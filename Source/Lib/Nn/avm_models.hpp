// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from AVM and avm-enc: av2/encoder/tx_prune_model_weights.h,
// av2/encoder/partition_mlp_kf_weights.h, av2/encoder/partition_mlp_inter_weights.h,
// av2/encoder/intra_mode_mlp_weights.h (the weights, quantised by tools/nn_export.py)

#pragma once

#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Nn/models/avm_models_digest.hpp"
#include "Nn/nn_model.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace nyav2 {

// The decision models of AVM and avm-enc whose inputs the encoder can work out at a decision
// point (Codec/learned_features.hpp), embedded as integer models. `tools/nn_export.py
// avm-models --write` and `avm-intra-mlp --write` write the files under Nn/models; the order
// here is the order of the exporter's list and of the records in test/Nn/vectors.
//
//   IntraModeMlp           104 -> 128 -> 64 -> 32 -> 13: a score per luma mode without its
//                          angle delta; avm-enc keeps the best five (Nn/avm_intra_mode_mlp.hpp)
//   TxType<size><Hor|Ver>  4 -> 8 -> 4 or 8 -> 16 -> 4: a score per 1-D transform (DCT, ADST,
//                          FLIPADST, identity) of one direction of an inter residual. AVM
//                          multiplies a vertical and a horizontal score into the score of a
//                          2-D type and drops the types whose softmax share is small
//   PartitionMlpKey,       38 -> 64 -> 32 -> 4: a score for NONE, HORZ, VERT and SPLIT of a
//   PartitionMlpInter      block at least 32 samples wide and high, in intra and in inter
//                          pictures; avm-enc drops HORZ or VERT when NONE leads by a margin
enum class AvmModel : uint8_t {
    IntraModeMlp,
    TxType4x4Hor,
    TxType4x4Ver,
    TxType8x8Hor,
    TxType8x8Ver,
    TxType16x16,
    TxType4x8Hor,
    TxType4x8Ver,
    TxType8x4Hor,
    TxType8x4Ver,
    TxType8x16Hor,
    TxType8x16Ver,
    TxType16x8Hor,
    TxType16x8Ver,
    TxType4x16Hor,
    TxType4x16Ver,
    TxType16x4Hor,
    TxType16x4Ver,
    PartitionMlpKey,
    PartitionMlpInter,
};

inline constexpr size_t avm_model_count = 20;

[[nodiscard]] constexpr size_t to_index(AvmModel model) {
    return static_cast<size_t>(model);
}

[[nodiscard]] constexpr bool is_valid(AvmModel model) {
    return to_index(model) < avm_model_count;
}

// FNV-1a over `bytes`, continuing from `digest`. An object that embeds a file the exporter
// writes asserts the file's digest (Nn/models/avm_models_digest.hpp): the header changes with
// the file, which a compiler cache that does not follow #embed needs in order to miss.
[[nodiscard]] constexpr uint64_t embedded_digest(
    std::span<uint8_t const> bytes,
    uint64_t digest = 0xCBF29CE484222325
) {
    for (uint8_t const byte : bytes) {
        digest = (digest ^ byte) * 0x100000001B3;
    }
    return digest;
}

// The exporter's name of the model, and the name of its file under Nn/models.
[[nodiscard]] std::string_view avm_model_name(AvmModel model) NY_PRE(is_valid(model));

// What the model reads and writes: the signature of its feature set.
[[nodiscard]] ModelSignature avm_model_signature(AvmModel model) NY_PRE(is_valid(model));

// The model file, integer numeric kind.
[[nodiscard]] std::span<uint8_t const> avm_model_bytes(AvmModel model) NY_PRE(is_valid(model));

// The two networks of a transform size, where AVM has them: both sides 4, 8 or 16.
struct TxTypeNets {
    AvmModel horizontal = AvmModel::TxType4x4Hor;
    AvmModel vertical = AvmModel::TxType4x4Ver;
};

[[nodiscard]] std::optional<TxTypeNets> avm_tx_type_nets(TxSize size) NY_PRE(is_valid(size));

} // namespace nyav2
