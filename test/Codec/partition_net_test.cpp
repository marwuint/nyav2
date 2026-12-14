// The joint partition nets (Codec/partition_net.hpp) against the tool that packs them: the
// vectors hold rows of inputs for each embedded net and the logits tools/nn_export.py gives
// them. Regenerate them with `tools/nn_export.py partition-nets` when a net changes.

#include "Codec/candidate_policy.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/partition_net.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Kernel/cpu_features.hpp"
#include "Kernel/kernel_table.hpp"
#include "Nn/avm_models.hpp"
#include "Nn/models/partition_nets_digest.hpp"
#include "Nn/nn_kernels.hpp"
#include "Nn/nn_model.hpp"
#include "Nn/tensor_file.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace nyav2;

// #embed fills an array of deduced size; std::to_array of a large file exceeds GCC's constexpr
// loop limit.
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
constexpr uint8_t vectors[] = {
#embed "vectors/partition_nets.svnt"
};

// The header changes with the vectors, which a compiler cache that does not follow #embed needs
// in order to miss.
static_assert(
    embedded_digest(vectors) == partition_net_vectors_digest,
    "the partition nets' vectors and their digest differ"
);

PartitionNets const& embedded_nets() {
    static std::expected<PartitionNets, std::string> const nets = PartitionNets::load();
    if (!nets) {
        std::println(stderr, "the partition nets do not load: {}", nets.error());
        std::abort();
    }
    return *nets;
}

Tensor const& need(PictureTensors const& record, std::string_view name) {
    Tensor const* tensor = record.find(name);
    if (tensor == nullptr) {
        std::println(stderr, "vector record {} has no tensor '{}'", record.picture, name);
        std::abort();
    }
    return *tensor;
}

// The scalar kernels and those of every level this machine runs.
std::vector<std::pair<std::string_view, NnKernels>> kernel_levels() {
    std::vector<std::pair<std::string_view, NnKernels>> levels;
    CpuDescription const cpu = detect_cpu();
    for (CpuLevelInfo const& info : cpu_levels) {
        if (info.level == CpuLevel::Scalar) {
            levels.emplace_back(info.name, nn_kernels_scalar);
        } else if (cpu_runs(cpu, info.level)) {
            levels.emplace_back(info.name, nn_kernels(kernel_table(info.level)));
        }
    }
    return levels;
}

// The tool sums in double precision and in another order.
bool close(float got, float want) {
    return std::abs(got - want) <= 1e-3F * (1.0F + std::abs(want));
}

using Logits = std::array<float, partition_net_outputs>;

bool same_bits(Logits const& a, Logits const& b) {
    return std::ranges::equal(a, b, [](float x, float y) {
        return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    });
}

// The logits of every row of a record at one kernel level, each asked twice: the second answer
// comes from the scratch.
std::vector<Logits> logits_of(PictureTensors const& record, NnKernels const& kernels) {
    Model const& net = embedded_nets().net(record.picture == 1);
    constexpr size_t width = partition_model_inputs + partition_net_picture_inputs;
    std::span<int32_t const> const features = need(record, "features").values<int32_t>();
    CHECK(features.size() % width == 0);
    PartitionNetScratch scratch;
    std::vector<Logits> out;
    for (size_t row = 0; row < features.size() / width; ++row) {
        std::span<int32_t const> const inputs = features.subspan(row * width, width);
        PartitionNetBlock const block{
            .picture = inputs.last<partition_net_picture_inputs>(),
            .scratch = scratch,
        };
        auto const depth = static_cast<int>(row % 5);
        Logits const first = partition_net_logits(
            net,
            kernels,
            inputs.first<partition_model_inputs>(),
            block,
            depth
        );
        Logits const again = partition_net_logits(
            net,
            kernels,
            inputs.first<partition_model_inputs>(),
            block,
            depth
        );
        CHECK(same_bits(first, again));
        out.push_back(first);
    }
    return out;
}

// The logits are the tool's within the rounding of float sums, and the same bits at every
// kernel level: a stream does not depend on which level coded it.
void the_logits_are_those_of_the_tool() {
    TensorFile const file = *parse_tensor_file(vectors);
    CHECK(file.records.size() == 2);
    for (PictureTensors const& record : file.records) {
        std::span<float const> const expected = need(record, "logits").values<float>();
        std::vector<Logits> const scalar = logits_of(record, nn_kernels_scalar);
        CHECK(!scalar.empty());
        CHECK(expected.size() == scalar.size() * partition_net_outputs);
        int wrong = 0;
        for (size_t row = 0; row < scalar.size(); ++row) {
            for (size_t k = 0; k < partition_net_outputs; ++k) {
                float const want = expected[(row * partition_net_outputs) + k];
                wrong += close(scalar[row][k], want) ? 0 : 1;
            }
        }
        CHECK(wrong == 0);
        for (auto const& [level, kernels] : kernel_levels()) {
            std::vector<Logits> const got = logits_of(record, kernels);
            bool const same = std::ranges::equal(got, scalar, same_bits);
            if (!same) {
                std::println(stderr, "net {} differs at {}", record.picture, level);
            }
            CHECK(same);
        }
    }
}

void a_net_tries_the_likeliest_up_to_the_mass() {
    // Chances 0.1, 0.6, 0.05 and 0.25 of NONE, HORZ, VERT and SPLIT.
    std::array const logits{std::log(0.1F), std::log(0.6F), std::log(0.05F), std::log(0.25F)};
    std::array const all{true, true, true, true};
    auto const tried = [&](std::span<bool const, 4> proposed, float mass) {
        std::array<bool, 4> out{};
        for (size_t slot = 0; slot < out.size(); ++slot) {
            out[slot] = proposed[slot] && partition_net_tries(logits, proposed, mass, slot);
        }
        return out;
    };
    // The likeliest alone, however little mass is asked for.
    CHECK((tried(all, 0.0F) == std::array{false, true, false, false}));
    CHECK((tried(all, 0.5F) == std::array{false, true, false, false}));
    // 0.6 falls short of 0.7, 0.85 does not; 0.9 needs the third.
    CHECK((tried(all, 0.7F) == std::array{false, true, false, true}));
    CHECK((tried(all, 0.9F) == std::array{true, true, false, true}));
    CHECK((tried(all, 0.99F) == std::array{true, true, true, true}));
    // Without HORZ the chances are 0.25, 0.125 and 0.625 of what is left.
    std::array const no_horz{true, false, true, true};
    CHECK((tried(no_horz, 0.6F) == std::array{false, false, false, true}));
    CHECK((tried(no_horz, 0.7F) == std::array{true, false, false, true}));
    // Equal chances rank by slot.
    std::array const even{0.0F, 0.0F, 0.0F, 0.0F};
    CHECK(partition_net_tries(even, all, 0.3F, 0));
    CHECK(partition_net_tries(even, all, 0.3F, 1));
    CHECK(!partition_net_tries(even, all, 0.3F, 2));
    // The levels go from nearly everything to the likeliest alone.
    CHECK(partition_net_mass(1) > 0.999F);
    CHECK(partition_net_mass(16) == 0.0F);
    CHECK(partition_net_mass(40) == 0.0F);
    for (size_t level = 2; level <= 16; ++level) {
        CHECK(partition_net_mass(level) < partition_net_mass(level - 1));
    }
    // The answer before NONE leaves out a quarter of what the level's mass does.
    CHECK(partition_net_first_mass(16) == 0.75F);
    CHECK(std::abs(partition_net_first_mass(12) - 0.95F) < 1e-6F);
}

// Calls `use` with a 64x64 block of an inter picture whose PARTITION_NONE is coded, under
// `speed` and the embedded nets.
void with_a_coded_block(
    bool screen_content,
    PictureFeatures const& speed,
    std::invocable<PartitionFeatures const&, PartitionProgress const&> auto const& use
) {
    static LearnedModels const models = *LearnedModels::load();
    LearnedScratch scratch(models.scratch_size());
    PartitionNetScratch net_scratch;
    DecisionPicture const picture{
        .speed = speed,
        .learned =
            {
                .models = &models,
                .kernels = nn_kernels_scalar,
                .scratch = &scratch,
                .nets = &embedded_nets(),
                .net_scratch = &net_scratch,
            },
        .inter_picture = true,
        .screen_content = screen_content,
        .qindex = 145,
        .bit_depth = BitDepth::Ten,
        .mi_rows = 270,
        .mi_cols = 480,
        .net_picture = partition_net_picture_inputs_of({
            .intra = false,
            .temporal_layer = 2,
            .qindex = 145,
            .rdmult = 576000,
            .screen_content = screen_content,
        }),
    };
    std::vector<Sample> const luma(size_t{64} * 64, Sample{512});
    PartitionFeatures features;
    features.block.picture = &picture;
    features.block.rect = {.mi_row = 16, .mi_col = 16, .size = BlockSize::Block64x64};
    features.block.left_size = BlockSize::Block64x64;
    features.block.above_size = BlockSize::Block64x64;
    features.block.source[0] = ConstPlaneView(luma.data(), 64, 64, 64);
    features.rdmult = 576000;
    RdCost const none = 1'000'000;
    PartitionProgress progress{
        .none_cost = none,
        .none_has_coefficients = true,
        .none_eob_sum = 40,
        .none_sse = {900, 100, 100, 100},
        .best = PartitionType::None,
        .best_cost = none,
        .static_inputs = {},
    };
    for (PartitionType const type :
         {PartitionType::None, PartitionType::Horz, PartitionType::Vert}) {
        features.legal.insert(type);
        progress.proposed.insert(type);
    }
    use(features, progress);
}

// How many of HORZ and VERT the policy tries after PARTITION_NONE of that block, at the level
// that takes the likeliest partition alone.
int rectangles_tried(bool screen_content, uint8_t net, uint8_t motion_search_level = 2) {
    PictureFeatures speed;
    speed.partition_model = 16;
    speed.partition_net = net;
    speed.motion_search_level = motion_search_level;
    int tried = 0;
    with_a_coded_block(screen_content, speed, [&](auto const& features, auto const& progress) {
        for (PartitionType const next : {PartitionType::Horz, PartitionType::Vert}) {
            tried += PresetPolicy{}.try_partition(features, progress, next) ? 1 : 0;
        }
    });
    return tried;
}

// The nets were fitted on camera material: on inter pictures of screen content they are not
// asked.
void a_net_stays_out_of_inter_screen_content() {
    for (uint8_t net = 1; net <= 3; ++net) {
        CHECK(rectangles_tried(false, net) <= 1);
        CHECK(rectangles_tried(true, net) == 2);
    }
}

// Most of the inter net's inputs are the matches of the motion estimation before the search.
// A picture that runs none keeps the preset's rules.
void a_net_stays_out_of_inter_pictures_without_motion_estimation() {
    for (uint8_t net = 1; net <= 3; ++net) {
        CHECK(rectangles_tried(false, net, 1) <= 1);
        CHECK(rectangles_tried(false, net, 0) == 2);
    }
}

// Whether the policy's answers for HORZ and VERT after PARTITION_NONE change with what NONE
// came to: a NONE that is nearly free against one that leaves most of its error in the upper
// half of the block and costs a million times as much.
bool answers_move_with_none(uint8_t level) {
    PictureFeatures speed;
    speed.partition_model = level;
    speed.partition_net = 1;
    bool moved = false;
    with_a_coded_block(false, speed, [&](auto const& features, auto const& progress) {
        PartitionProgress cheap = progress;
        cheap.none_cost = 1'000;
        cheap.best_cost = 1'000;
        cheap.none_has_coefficients = false;
        cheap.none_eob_sum = 0;
        cheap.none_sse = {0, 0, 0, 0};
        PartitionProgress dear = progress;
        dear.none_cost = 1'000'000'000;
        dear.best_cost = 1'000'000'000;
        dear.none_eob_sum = 3000;
        dear.none_sse = {4'000'000, 4'000'000, 1'000, 1'000};
        for (PartitionType const next : {PartitionType::Horz, PartitionType::Vert}) {
            moved = moved
                    || PresetPolicy{}.try_partition(features, dear, next)
                           != PresetPolicy{}.try_partition(features, cheap, next);
        }
    });
    return moved;
}

// The answer after PARTITION_NONE reads what NONE came to.
void a_net_reads_the_outcome_of_none() {
    bool moved = false;
    for (uint8_t level = 1; level <= 16; ++level) {
        moved = moved || answers_move_with_none(level);
    }
    CHECK(moved);
}

// Whether the preset's stop after a PARTITION_NONE without coefficients applies to that block.
bool stops_without_coefficients(bool screen_content, uint8_t net) {
    PictureFeatures speed;
    speed.partition_model = 12;
    speed.partition_early_exit = 1;
    speed.partition_net = net;
    bool stops = false;
    with_a_coded_block(screen_content, speed, [&](auto const& features, auto const&) {
        stops = PresetPolicy{}.partitions(features).early_exit == EarlyExit::OnZeroResidual;
    });
    return stops;
}

// From 2 on `partition_net` lets the net decide in place of the preset's stop, wherever it is
// asked: not on inter pictures of screen content, where the stop stays.
void a_net_takes_the_place_of_the_stop() {
    CHECK(stops_without_coefficients(false, 0));
    CHECK(stops_without_coefficients(false, 1));
    CHECK(!stops_without_coefficients(false, 2));
    CHECK(!stops_without_coefficients(false, 3));
    CHECK(stops_without_coefficients(true, 2));
}

// Whether the preset proposes VERT for that block, whose flat luma makes the gradient rule keep
// HORZ alone of the two.
bool proposes_vert(bool screen_content, uint8_t net) {
    PictureFeatures speed;
    speed.partition_model = 12;
    speed.partition_shape_pruning = 3;
    speed.partition_net = net;
    bool proposed = false;
    with_a_coded_block(screen_content, speed, [&](auto const& features, auto const&) {
        proposed =
            std::ranges::contains(PresetPolicy{}.partitions(features).items, PartitionType::Vert);
    });
    return proposed;
}

// At 3 `partition_net` also hands the net the preset's choice of shapes, again only where the
// net is asked.
void a_net_takes_the_place_of_the_shape_rule() {
    CHECK(!proposes_vert(false, 0));
    CHECK(!proposes_vert(false, 1));
    CHECK(!proposes_vert(false, 2));
    CHECK(proposes_vert(false, 3));
    CHECK(!proposes_vert(true, 3));
}

void the_picture_inputs_are_fixed_point() {
    constexpr auto one =
        static_cast<int32_t>(1U << static_cast<unsigned>(partition_net_fraction_bits));
    auto const plain = partition_net_picture_inputs_of({});
    CHECK(std::ranges::all_of(plain, [](int32_t value) {
        return value == 0;
    }));
    auto const full = partition_net_picture_inputs_of({
        .intra = true,
        .temporal_layer = 5,
        .qindex = 255,
        .rdmult = 1048576,
        .screen_content = true,
    });
    for (size_t at = 0; at < full.size(); ++at) {
        CHECK(full[at] == (at < 5 ? one : 0));
    }
}

} // namespace

int main() {
    the_logits_are_those_of_the_tool();
    a_net_tries_the_likeliest_up_to_the_mass();
    a_net_stays_out_of_inter_screen_content();
    a_net_stays_out_of_inter_pictures_without_motion_estimation();
    a_net_reads_the_outcome_of_none();
    a_net_takes_the_place_of_the_stop();
    a_net_takes_the_place_of_the_shape_rule();
    the_picture_inputs_are_fixed_point();
    return check_result();
}
