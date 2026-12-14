#include "Nn/search_models.hpp"

#include "Nn/avm_models.hpp"
#include "Nn/models/search_models_digest.hpp"

#include <array>

namespace nyav2 {

namespace {

// Written by `tools/train/partition.py export`. #embed fills an array of deduced size.
// NOLINTBEGIN(modernize-avoid-c-arrays)
constexpr uint8_t partition_intra[] = {
#embed "models/partition_intra.nynn"
};
constexpr uint8_t partition_inter[] = {
#embed "models/partition_inter.nynn"
};
// NOLINTEND(modernize-avoid-c-arrays)

struct SearchEntry {
    std::string_view name;
    std::span<uint8_t const> bytes;
};

// In the order of `SearchModel`.
constexpr std::array<SearchEntry, search_model_count> search_entries{
    {
        {.name = "partition_intra", .bytes = partition_intra},
        {.name = "partition_inter", .bytes = partition_inter},
    },
};

constexpr uint64_t embedded_models_digest = [] {
    uint64_t digest = embedded_digest({});
    for (SearchEntry const& entry : search_entries) {
        digest = embedded_digest(entry.bytes, digest);
    }
    return digest;
}();
static_assert(
    embedded_models_digest == search_models_digest,
    "run tools/train/partition.py export: the models and their digest differ"
);

} // namespace

std::string_view search_model_name(SearchModel model) {
    return search_entries[to_index(model)].name;
}

ModelSignature search_model_signature(SearchModel /*model*/) {
    return {.feature_set = "nyav2_partition_v1", .feature_count = 56, .output_count = 1};
}

std::span<uint8_t const> search_model_bytes(SearchModel model) {
    return search_entries[to_index(model)].bytes;
}

} // namespace nyav2
