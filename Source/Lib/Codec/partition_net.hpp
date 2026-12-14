#pragma once

#include "Codec/candidate_policy.hpp"
#include "Codec/learned_partition.hpp"
#include "Globals/contracts.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

// The joint partition nets (Docs/learned-models.md): float networks embedded in the library,
// one for intra and one for inter pictures. A net reads the 56 inputs of the integer partition
// model (Codec/learned_partition.hpp) and a few of the picture, and answers for all the
// partitions of a block at once: one output for each of `partition_model_types`, the logarithm
// of the chance that the partition costs about as little as the best one of a search that
// tries them all. It is asked with the inputs as they are before anything of the block is
// searched and again once PARTITION_NONE is coded, and the search tries the likeliest
// partitions whose chances reach a mass together (`partition_net_tries`).
//
// Float inference: the scores depend on the machine and the compiler, so a stream coded with a
// net is not reproducible.

namespace nyav2 {

// The picture inputs (`DecisionPicture::net_picture`) reach a net as integers with this many
// fraction bits.
inline constexpr int partition_net_fraction_bits = 12;

inline constexpr size_t partition_net_outputs = partition_model_types.size();

// The embedded nets, parsed once.
class PartitionNets {
  public:
    // The message names the net that failed.
    [[nodiscard]] static std::expected<PartitionNets, std::string> load();

    [[nodiscard]] Model const& net(bool inter_picture) const NY_PRE(nets_.size() == 2) {
        return nets_[inter_picture ? 1 : 0];
    }

  private:
    // The net of intra pictures, then that of inter pictures.
    std::vector<Model> nets_;
};

// What a net said of one block, kept while the block's partitions are tried.
struct PartitionNetAnswer {
    bool valid = false;
    std::array<int32_t, partition_model_inputs> inputs{};
    std::array<float, partition_net_outputs> logits{};
};

// The buffers one thread's inferences use.
struct PartitionNetScratch {
    std::vector<float> activations;
    std::vector<float> accumulators;
    // The answers for the blocks being searched, by their depth in the tree: a block is asked
    // about each of its partitions, with the blocks below it in between.
    std::array<PartitionNetAnswer, 16> answers{};

    void forget_answers() {
        for (PartitionNetAnswer& answer : answers) {
            answer.valid = false;
        }
    }
};

// What a picture tells a net, each value with `partition_net_fraction_bits` fraction bits:
//   0   1 for an intra picture
//   1   temporal layer / 5
//   2   base qindex / 255
//   3   log2 of the rate multiplier / 20
//   4   1 when coded as screen content
// The format of a net has `partition_net_picture_inputs` of them. The embedded nets were
// fitted with zeros in the others, and read zeros there.
struct PartitionNetPicture {
    bool intra = false;
    int temporal_layer = 0;
    int qindex = 0;
    int64_t rdmult = 1;
    bool screen_content = false;
};

[[nodiscard]] std::array<int32_t, partition_net_picture_inputs> partition_net_picture_inputs_of(
    PartitionNetPicture const& picture
);

// What a net reads beside the 56 inputs, and the asking thread's buffers.
struct PartitionNetBlock {
    std::span<int32_t const, partition_net_picture_inputs> picture;
    PartitionNetScratch& scratch;
};

// A net's logits for the partitions of the block, in the order of `partition_model_types`.
// `inputs` are those of the integer model. `depth` is the block's depth in the tree: the
// answer stays in the scratch under it, so the same question at the same depth costs one
// comparison of the inputs.
[[nodiscard]] std::array<float, partition_net_outputs> partition_net_logits(
    Model const& net,
    NnKernels const& kernels,
    std::span<int32_t const, partition_model_inputs> inputs,
    PartitionNetBlock const& block,
    int depth
) NY_PRE(depth >= 0);

// The mass of a level of `PictureFeatures::partition_model` for a net: the first level tries
// every partition the net gives one chance in two thousand, the last the likeliest alone.
[[nodiscard]] constexpr float partition_net_mass(size_t level) NY_PRE(level >= 1) {
    constexpr std::array<float, 16> masses{
        0.9995F,
        0.999F,
        0.998F,
        0.995F,
        0.99F,
        0.98F,
        0.97F,
        0.95F,
        0.93F,
        0.9F,
        0.85F,
        0.8F,
        0.7F,
        0.6F,
        0.5F,
        0.0F,
    };
    return masses[std::min(level, masses.size()) - 1];
}

// The mass of the answer before PARTITION_NONE at a level: it leaves out a quarter of what the
// level's mass does. Leaving NONE out forgoes what its outcome tells the second answer.
[[nodiscard]] constexpr float partition_net_first_mass(size_t level) NY_PRE(level >= 1) {
    return 1.0F - ((1.0F - partition_net_mass(level)) / 4.0F);
}

// Whether partition `slot` is one of the likeliest of `proposed` whose chances reach `mass`
// together: the likeliest always is, and the next ones while those before them fall short.
// Equal chances rank by slot.
[[nodiscard]] bool partition_net_tries(
    std::span<float const, partition_net_outputs> logits,
    std::span<bool const, partition_net_outputs> proposed,
    float mass,
    size_t slot
) NY_PRE(slot < partition_net_outputs) NY_PRE(proposed[slot]);

} // namespace nyav2
