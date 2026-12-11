// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from AVM and avm-enc: av2/encoder/tx_prune_model_weights.h,
// av2/encoder/partition_mlp_kf_weights.h, av2/encoder/partition_mlp_inter_weights.h

#include "Nn/avm_models.hpp"

#include "Nn/avm_intra_mode_mlp.hpp"

#include <array>

namespace nyav2 {

namespace {

// Written by `tools/nn_export.py avm-models --write`. #embed fills an array of deduced size
// (see Nn/avm_intra_mode_mlp.cpp).
// NOLINTBEGIN(modernize-avoid-c-arrays)
constexpr uint8_t tx_type_4x4_hor[] = {
#embed "models/avm_tx_type_4x4_hor.nynn"
};
constexpr uint8_t tx_type_4x4_ver[] = {
#embed "models/avm_tx_type_4x4_ver.nynn"
};
constexpr uint8_t tx_type_8x8_hor[] = {
#embed "models/avm_tx_type_8x8_hor.nynn"
};
constexpr uint8_t tx_type_8x8_ver[] = {
#embed "models/avm_tx_type_8x8_ver.nynn"
};
constexpr uint8_t tx_type_16x16[] = {
#embed "models/avm_tx_type_16x16.nynn"
};
constexpr uint8_t tx_type_4x8_hor[] = {
#embed "models/avm_tx_type_4x8_hor.nynn"
};
constexpr uint8_t tx_type_4x8_ver[] = {
#embed "models/avm_tx_type_4x8_ver.nynn"
};
constexpr uint8_t tx_type_8x4_hor[] = {
#embed "models/avm_tx_type_8x4_hor.nynn"
};
constexpr uint8_t tx_type_8x4_ver[] = {
#embed "models/avm_tx_type_8x4_ver.nynn"
};
constexpr uint8_t tx_type_8x16_hor[] = {
#embed "models/avm_tx_type_8x16_hor.nynn"
};
constexpr uint8_t tx_type_8x16_ver[] = {
#embed "models/avm_tx_type_8x16_ver.nynn"
};
constexpr uint8_t tx_type_16x8_hor[] = {
#embed "models/avm_tx_type_16x8_hor.nynn"
};
constexpr uint8_t tx_type_16x8_ver[] = {
#embed "models/avm_tx_type_16x8_ver.nynn"
};
constexpr uint8_t tx_type_4x16_hor[] = {
#embed "models/avm_tx_type_4x16_hor.nynn"
};
constexpr uint8_t tx_type_4x16_ver[] = {
#embed "models/avm_tx_type_4x16_ver.nynn"
};
constexpr uint8_t tx_type_16x4_hor[] = {
#embed "models/avm_tx_type_16x4_hor.nynn"
};
constexpr uint8_t tx_type_16x4_ver[] = {
#embed "models/avm_tx_type_16x4_ver.nynn"
};
constexpr uint8_t partition_mlp_key[] = {
#embed "models/avm_partition_mlp_key.nynn"
};
constexpr uint8_t partition_mlp_inter[] = {
#embed "models/avm_partition_mlp_inter.nynn"
};
// NOLINTEND(modernize-avoid-c-arrays)

// The feature sets of Codec/learned_features.hpp.
enum class FeatureSet : uint8_t {
    IntraModeMlp,
    TxType4,
    TxType8,
    PartitionMlp,
};

struct Entry {
    std::string_view name;
    FeatureSet features = FeatureSet::TxType4;
    std::span<uint8_t const> bytes;
};

// In the order of `AvmModel`. The intra mode MLP keeps its own file and accessor.
constexpr std::array<Entry, avm_model_count> entries{
    {
        {.name = "avm_intra_mode_mlp", .features = FeatureSet::IntraModeMlp, .bytes = {}},
        {
            .name = "avm_tx_type_4x4_hor",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_4x4_hor,
        },
        {
            .name = "avm_tx_type_4x4_ver",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_4x4_ver,
        },
        {
            .name = "avm_tx_type_8x8_hor",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_8x8_hor,
        },
        {
            .name = "avm_tx_type_8x8_ver",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_8x8_ver,
        },
        {
            .name = "avm_tx_type_16x16",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_16x16,
        },
        {
            .name = "avm_tx_type_4x8_hor",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_4x8_hor,
        },
        {
            .name = "avm_tx_type_4x8_ver",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_4x8_ver,
        },
        {
            .name = "avm_tx_type_8x4_hor",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_8x4_hor,
        },
        {
            .name = "avm_tx_type_8x4_ver",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_8x4_ver,
        },
        {
            .name = "avm_tx_type_8x16_hor",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_8x16_hor,
        },
        {
            .name = "avm_tx_type_8x16_ver",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_8x16_ver,
        },
        {
            .name = "avm_tx_type_16x8_hor",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_16x8_hor,
        },
        {
            .name = "avm_tx_type_16x8_ver",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_16x8_ver,
        },
        {
            .name = "avm_tx_type_4x16_hor",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_4x16_hor,
        },
        {
            .name = "avm_tx_type_4x16_ver",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_4x16_ver,
        },
        {
            .name = "avm_tx_type_16x4_hor",
            .features = FeatureSet::TxType8,
            .bytes = tx_type_16x4_hor,
        },
        {
            .name = "avm_tx_type_16x4_ver",
            .features = FeatureSet::TxType4,
            .bytes = tx_type_16x4_ver,
        },
        {
            .name = "avm_partition_mlp_key",
            .features = FeatureSet::PartitionMlp,
            .bytes = partition_mlp_key,
        },
        {
            .name = "avm_partition_mlp_inter",
            .features = FeatureSet::PartitionMlp,
            .bytes = partition_mlp_inter,
        },
    },
};

// The embedded bytes are the ones the exporter wrote.
constexpr uint64_t models_digest = [] {
    uint64_t digest = embedded_digest({});
    for (Entry const& entry : entries) {
        digest = embedded_digest(entry.bytes, digest);
    }
    return digest;
}();
static_assert(
    models_digest == avm_models_digest,
    "run tools/nn_export.py avm-models --write: the models and their digest differ"
);

} // namespace

std::string_view avm_model_name(AvmModel model) {
    return entries[to_index(model)].name;
}

ModelSignature avm_model_signature(AvmModel model) {
    switch (entries[to_index(model)].features) {
    case FeatureSet::IntraModeMlp:
        return avm_intra_mode_mlp_signature();
    case FeatureSet::TxType4:
        return {.feature_set = "avm_tx_type_4_v1", .feature_count = 4, .output_count = 4};
    case FeatureSet::TxType8:
        return {.feature_set = "avm_tx_type_8_v1", .feature_count = 8, .output_count = 4};
    case FeatureSet::PartitionMlp:
        break;
    }
    return {.feature_set = "avm_partition_mlp_v1", .feature_count = 38, .output_count = 4};
}

std::span<uint8_t const> avm_model_bytes(AvmModel model) {
    return model == AvmModel::IntraModeMlp ? avm_intra_mode_mlp_model()
                                           : entries[to_index(model)].bytes;
}

std::optional<TxTypeNets> avm_tx_type_nets(TxSize size) {
    using enum AvmModel;
    switch (size) {
    case TxSize::Tx4x4:
        return TxTypeNets{.horizontal = TxType4x4Hor, .vertical = TxType4x4Ver};
    case TxSize::Tx8x8:
        return TxTypeNets{.horizontal = TxType8x8Hor, .vertical = TxType8x8Ver};
    case TxSize::Tx16x16:
        return TxTypeNets{.horizontal = TxType16x16, .vertical = TxType16x16};
    case TxSize::Tx4x8:
        return TxTypeNets{.horizontal = TxType4x8Hor, .vertical = TxType4x8Ver};
    case TxSize::Tx8x4:
        return TxTypeNets{.horizontal = TxType8x4Hor, .vertical = TxType8x4Ver};
    case TxSize::Tx8x16:
        return TxTypeNets{.horizontal = TxType8x16Hor, .vertical = TxType8x16Ver};
    case TxSize::Tx16x8:
        return TxTypeNets{.horizontal = TxType16x8Hor, .vertical = TxType16x8Ver};
    case TxSize::Tx4x16:
        return TxTypeNets{.horizontal = TxType4x16Hor, .vertical = TxType4x16Ver};
    case TxSize::Tx16x4:
        return TxTypeNets{.horizontal = TxType16x4Hor, .vertical = TxType16x4Ver};
    default:
        break;
    }
    return std::nullopt;
}

} // namespace nyav2
