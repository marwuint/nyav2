#include "Codec/partition_net.hpp"

#include "Nn/avm_models.hpp"
#include "Nn/models/partition_nets_digest.hpp"
#include "Nn/nn_float.hpp"

#include <cmath>
#include <format>
#include <string_view>
#include <utility>

namespace nyav2 {

namespace {

constexpr size_t net_inputs = partition_model_inputs + partition_net_picture_inputs;

// #embed fills an array of deduced size.
// NOLINTBEGIN(modernize-avoid-c-arrays)
constexpr uint8_t joint_intra[] = {
#embed "../Nn/models/partition_joint_intra.nynn"
};
constexpr uint8_t joint_inter[] = {
#embed "../Nn/models/partition_joint_inter.nynn"
};
// NOLINTEND(modernize-avoid-c-arrays)

struct NetEntry {
    std::string_view name;
    std::span<uint8_t const> bytes;
};

// The net of intra pictures, then that of inter pictures.
constexpr std::array<NetEntry, 2> net_entries{
    {
        {.name = "partition_joint_intra", .bytes = joint_intra},
        {.name = "partition_joint_inter", .bytes = joint_inter},
    },
};

constexpr uint64_t embedded_nets_digest = [] {
    uint64_t digest = embedded_digest({});
    for (NetEntry const& entry : net_entries) {
        digest = embedded_digest(entry.bytes, digest);
    }
    return digest;
}();
static_assert(
    embedded_nets_digest == partition_nets_digest,
    "the partition nets under Nn/models and their digest differ"
);

void fit(std::vector<float>& buffer, size_t size) {
    if (buffer.size() < size) {
        buffer.resize(size);
    }
}

int32_t fixed(float value) {
    constexpr auto one =
        static_cast<float>(1U << static_cast<unsigned>(partition_net_fraction_bits));
    return static_cast<int32_t>(std::lround(value * one));
}

} // namespace

std::expected<PartitionNets, std::string> PartitionNets::load() {
    ModelSignature const signature{
        .feature_set = "nyav2_partition_joint_head_v1",
        .feature_count = static_cast<int>(net_inputs),
        .output_count = static_cast<int>(partition_net_outputs),
    };
    PartitionNets out;
    for (NetEntry const& entry : net_entries) {
        std::expected<Model, std::string> model = load_model(entry.bytes, signature);
        if (!model) {
            return std::unexpected(std::format("{}: {}", entry.name, model.error()));
        }
        if (model->numeric() != Numeric::Float) {
            return std::unexpected(std::format("{}: not a float model", entry.name));
        }
        out.nets_.push_back(std::move(*model));
    }
    return out;
}

std::array<int32_t, partition_net_picture_inputs> partition_net_picture_inputs_of(
    PartitionNetPicture const& picture
) {
    return {
        fixed(picture.intra ? 1.0F : 0.0F),
        fixed(static_cast<float>(picture.temporal_layer) / 5.0F),
        fixed(static_cast<float>(picture.qindex) / 255.0F),
        fixed(std::log2(static_cast<float>(std::max<int64_t>(picture.rdmult, 1))) / 20.0F),
        fixed(picture.screen_content ? 1.0F : 0.0F),
    };
}

std::array<float, partition_net_outputs> partition_net_logits(
    Model const& net,
    NnKernels const& kernels,
    std::span<int32_t const, partition_model_inputs> inputs,
    PartitionNetBlock const& block,
    int depth
) {
    PartitionNetScratch& scratch = block.scratch;
    PartitionNetAnswer& answer =
        scratch.answers[static_cast<size_t>(depth) % scratch.answers.size()];
    if (answer.valid && std::ranges::equal(answer.inputs, inputs)) {
        return answer.logits;
    }
    std::array<int32_t, net_inputs> features{};
    std::ranges::copy(block.picture, std::ranges::copy(inputs, features.begin()).out);
    ScratchSize const size = net.scratch_size();
    fit(scratch.activations, size.activations());
    fit(scratch.accumulators, size.accumulators());
    run_float(
        net,
        {.features = features, .patch = {}, .bit_depth = BitDepth::Ten},
        {.activations = scratch.activations, .accumulators = scratch.accumulators},
        answer.logits,
        kernels
    );
    std::ranges::copy(inputs, answer.inputs.begin());
    answer.valid = true;
    return answer.logits;
}

bool partition_net_tries(
    std::span<float const, partition_net_outputs> logits,
    std::span<bool const, partition_net_outputs> proposed,
    float mass,
    size_t slot
) {
    // Chances relative to the asked partition's: the sum of those ranked before it against the
    // sum of all.
    float ahead = 0.0F;
    float total = 0.0F;
    for (size_t other = 0; other < partition_net_outputs; ++other) {
        if (!proposed[other]) {
            continue;
        }
        float const chance = std::exp(std::min(logits[other] - logits[slot], 60.0F));
        total += chance;
        if (logits[other] > logits[slot] || (logits[other] == logits[slot] && other < slot)) {
            ahead += chance;
        }
    }
    return ahead == 0.0F || ahead < mass * total;
}

} // namespace nyav2
