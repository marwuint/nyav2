#pragma once

#include "Globals/contracts.hpp"
#include "Nn/nn_model.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace nyav2 {

// The decision models trained on this encoder's own exhaustive searches (tools/train,
// Docs/learned-models.md), embedded as integer models. `tools/train/partition.py export`
// writes the files under Nn/models and their digest.
//
//   PartitionIntra,   56 -> 32 -> 16 -> 1: whether to try one partition of a block, in intra
//   PartitionInter    and in inter pictures (Codec/learned_partition.hpp)
enum class SearchModel : uint8_t {
    PartitionIntra,
    PartitionInter,
};

inline constexpr size_t search_model_count = 2;

[[nodiscard]] constexpr size_t to_index(SearchModel model) {
    return static_cast<size_t>(model);
}

[[nodiscard]] constexpr bool is_valid(SearchModel model) {
    return to_index(model) < search_model_count;
}

// The name of the model's file under Nn/models, without the extension.
[[nodiscard]] std::string_view search_model_name(SearchModel model) NY_PRE(is_valid(model));

// What the model reads and writes.
[[nodiscard]] ModelSignature search_model_signature(SearchModel model) NY_PRE(is_valid(model));

// The model file, integer numeric kind.
[[nodiscard]] std::span<uint8_t const> search_model_bytes(SearchModel model) NY_PRE(
    is_valid(model)
);

} // namespace nyav2
