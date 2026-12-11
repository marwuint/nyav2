#pragma once

#include "Codec/candidate_policy.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

// Inputs of the decision models ported from AVM and avm-enc (Nn/avm_models.hpp), worked out
// from what the search has at each decision point. Every feature is an int32 in fixed point
// and every function here is integer arithmetic, so a policy that feeds them to the integer
// runtime stays reproducible. The model file holds the scale that turns each integer into the
// real value AVM's float code computes; where AVM takes a logarithm the feature is the
// logarithm, since the runtime scales its inputs linearly.
//
// The feature sets and the AVM code each one follows:
//   avm_tx_type_4_v1, avm_tx_type_8_v1   prune_tx_2D (av2/encoder/tx_search.c)
//   avm_intra_mode_mlp_v1                intra_mode_mlp_prepare_features (intra_mode_mlp.c)
//   avm_partition_mlp_v1                 av2_partition_mlp_predict (partition_mlp.c)

namespace nyav2 {

// A fraction or a correlation of 1.
inline constexpr int32_t learned_one = static_cast<int32_t>(1U << 16U);

// floor(sqrt(v)).
[[nodiscard]] constexpr uint64_t integer_sqrt(uint64_t v) {
    uint64_t root = 0;
    uint64_t bit = uint64_t{1} << 62U;
    while (bit > v) {
        bit >>= 2U;
    }
    while (bit != 0) {
        if (v >= root + bit) {
            v -= root + bit;
            root = (root >> 1U) + bit;
        } else {
            root >>= 1U;
        }
        bit >>= 2U;
    }
    return root;
}

// log2(v) with 16 fractional bits, rounded down.
[[nodiscard]] constexpr int32_t learned_log2(uint64_t v) NY_PRE(v > 0) {
    int const whole = std::bit_width(v) - 1;
    // The mantissa in [1, 2) with 31 fractional bits; squaring it yields one result bit a turn.
    uint64_t mantissa = whole >= 31 ? v >> static_cast<unsigned>(whole - 31)
                                    : v << static_cast<unsigned>(31 - whole);
    auto result = static_cast<uint32_t>(whole) << 16U;
    for (unsigned bit = 16; bit-- > 0;) {
        mantissa = (mantissa * mantissa) >> 31U;
        if (mantissa >= (uint64_t{2} << 31U)) {
            mantissa >>= 1U;
            result |= uint32_t{1} << bit;
        }
    }
    return static_cast<int32_t>(result);
}

// ln(1 + v) with 16 fractional bits.
[[nodiscard]] constexpr int32_t log1p_q16(uint64_t v) NY_PRE(v < UINT64_MAX) {
    // ln 2 with 32 fractional bits.
    constexpr int64_t ln2 = 2977044472;
    return static_cast<int32_t>(static_cast<uint64_t>(int64_t{learned_log2(v + 1)} * ln2) >> 32U);
}

// AVM's histogram of gradient orientations (compute_hog of partition_mlp.c and
// intra_mode_mlp.c, the same code): the Sobel gradient of each sample that has all eight
// neighbours inside the block, its |dx| + |dy| added to the bin of its orientation, 32 bins
// over half a turn. Each bin is its share of the total, `learned_one` for all of it; an
// all-flat block and a block under 3 samples wide or high give zeros. A sample with dx 0
// splits between the first and the last bin, as AVM's does. AVM finds the bin with atan2f;
// this one compares dy with dx times the tangent of each bin edge. The two agree on the
// gradients that lie exactly on an edge (the diagonals, and the horizontal ones); a gradient
// within float rounding of another edge can land in the neighbouring bin.
inline constexpr size_t orientation_bins = 32;
void orientation_histogram(ConstPlaneView luma, std::span<int32_t, orientation_bins> bins);

// The transform sizes AVM's transform type networks cover: both sides 4, 8 or 16.
[[nodiscard]] constexpr bool tx_type_net_covers(TxSize size) NY_PRE(is_valid(size)) {
    return tx_width(size) <= 16 && tx_height(size) <= 16;
}

// Inputs of the two networks of one transform block. `horizontal` goes to the network that
// scores the horizontal 1-D transforms: the share of the residual's energy in each column
// but the last (columns in pairs for a 16-wide block), then the correlation of horizontal
// neighbours, negative ones as 0; `vertical` is the same over rows. Fractions of
// `learned_one`. A side of 4 gives 4 inputs, of 8 or 16 gives 8.
inline constexpr size_t tx_type_net_max_inputs = 8;

struct TxTypeNetInputs {
    std::array<int32_t, tx_type_net_max_inputs> horizontal{};
    std::array<int32_t, tx_type_net_max_inputs> vertical{};
    int horizontal_count = 0;
    int vertical_count = 0;
};

// True when `tx_type_net_inputs` accepts the residual: a block of a covered size.
[[nodiscard]] constexpr bool tx_type_net_args_valid(ConstResidualView residual) {
    auto const side_ok = [](int side) {
        return side == 4 || side == 8 || side == 16;
    };
    return residual.data != nullptr && side_ok(residual.width) && side_ok(residual.height);
}

[[nodiscard]] TxTypeNetInputs tx_type_net_inputs(ConstResidualView residual) NY_PRE(
    tx_type_net_args_valid(residual)
);

// What the search knows at a decision point and `BlockFeatures` does not carry yet. A
// policy that cannot tell leaves the defaults, which are what AVM feeds its models when the
// fact is missing.
struct LearnedContext {
    // The picture is an inter picture.
    bool inter_picture = false;
    // Whether the left and above neighbours exist and are intra blocks.
    bool left_intra = true;
    bool above_intra = true;
    // The cost of PARTITION_NONE for the block (`rd_cost`), -1 before the search has it.
    RdCost none_cost = -1;
};

// avm_intra_mode_mlp_v1, in the layout of Nn/avm_intra_mode_mlp.hpp.
inline constexpr size_t intra_mode_mlp_inputs = 104;
void intra_mode_mlp_features(
    BlockFeatures const& block,
    LearnedContext const& context,
    std::span<int32_t, intra_mode_mlp_inputs> features
) NY_PRE(block.picture != nullptr && block.source[0].data != nullptr);

// avm_partition_mlp_v1:
//   0..31   `orientation_histogram` of the block's luma source
//   32      ln(1 + variance per sample at 8 bits), 16 fractional bits
//   33      the block size as AVM numbers it (BLOCK_SIZE, which `BlockSize` follows)
//   34      qindex at 8 bits
//   35      ln(1 + cost of PARTITION_NONE as avm-enc scales it), 16 fractional bits; 0 when
//           unknown
//   36, 37  1 where the above and the left neighbour exist, else 0. avm-enc feeds the
//           neighbour's partition plus 1, and every coded block of its recursive tree
//           carries PARTITION_NONE
inline constexpr size_t partition_mlp_inputs = 38;
void partition_mlp_features(
    BlockFeatures const& block,
    LearnedContext const& context,
    std::span<int32_t, partition_mlp_inputs> features
) NY_PRE(block.picture != nullptr && block.source[0].data != nullptr);

// Input 35 again, once the search has the cost of PARTITION_NONE (`rd_cost`; -1 for
// unknown): the other inputs do not change while a block's partitions are tried, so a model
// asked after PARTITION_NONE needs only this.
inline constexpr size_t partition_mlp_none_cost_input = 35;
void partition_mlp_none_cost(
    RdCost none_cost,
    BitDepth depth,
    std::span<int32_t, partition_mlp_inputs> features
);

// qindex as AVM's models take it: at the scale of 8-bit video, 0 to 255.
[[nodiscard]] constexpr int qindex_at_8_bits(int qindex, BitDepth depth) {
    int offset = 96;
    if (depth == BitDepth::Eight) {
        offset = 0;
    } else if (depth == BitDepth::Ten) {
        offset = 48;
    }
    return std::clamp(qindex - offset, 0, 255);
}

} // namespace nyav2
