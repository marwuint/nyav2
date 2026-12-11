#include "Codec/learned_features.hpp"

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"

#include <algorithm>
#include <cstdlib>

// Shifts here scale non-negative sums, where the signed operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// tan(k * pi / 32) with 16 fractional bits for k = 1 to 15: the edges between the
// orientation bins of the first quarter turn.
constexpr std::array<int64_t, 15> bin_edge_tangent{
    6455,  13036,  19880,  27146,  35030,  43790,  53784,  65536,
    79856, 98082,  122609, 158218, 216043, 329472, 665398,
};

// The bin of a gradient with dx != 0: floor(atan2(dy, dx) * 32 / pi) with the angle folded
// into [0, pi], as AVM computes it.
[[nodiscard]] size_t orientation_bin(int dx, int dy) {
    int64_t const run = std::abs(dx);
    int64_t const rise = int64_t{std::abs(dy)} << 16;
    // Where dx and dy have one sign the angle is in the first quarter turn and its bin counts
    // the edges at or below it. Otherwise the angle is pi minus its mirror image, and the bin
    // counts down from the last one by the edges strictly below the image: an angle on an
    // edge belongs to the bin above the edge either way, and a gradient straight to the left
    // is the half turn, which AVM clamps into the last bin.
    bool const rising = dy == 0 ? dx > 0 : (dx > 0) == (dy > 0);
    size_t quarter = 0;
    while (quarter < bin_edge_tangent.size()
           && (rising ? rise >= run * bin_edge_tangent[quarter]
                      : rise > run * bin_edge_tangent[quarter])) {
        ++quarter;
    }
    return rising ? quarter : orientation_bins - 1 - quarter;
}

// `value` out of `total` as a fraction of `learned_one`, rounded to the nearest.
[[nodiscard]] int32_t fraction(uint64_t value, uint64_t total) {
    return static_cast<int32_t>(((value << 16U) + (total / 2)) / total);
}

// Sums over one direction of a residual block for AVM's av2_get_horver_correlation_full:
// each sample x that has a neighbour y one step before it along the direction.
struct NeighbourSums {
    int64_t x = 0;
    int64_t y = 0;
    int64_t xx = 0;
    int64_t yy = 0;
    int64_t xy = 0;
    int64_t count = 0;
};

// The correlation coefficient of the pairs as a fraction of `learned_one`: negative ones are
// 0, and a side with no variance gives 1, as AVM's does.
[[nodiscard]] int32_t correlation(NeighbourSums const& sums) {
    // Each variance and the covariance, times the count.
    int64_t const var_x = (sums.xx * sums.count) - (sums.x * sums.x);
    int64_t const var_y = (sums.yy * sums.count) - (sums.y * sums.y);
    int64_t const covariance = (sums.xy * sums.count) - (sums.x * sums.y);
    if (var_x <= 0 || var_y <= 0) {
        return learned_one;
    }
    if (covariance <= 0) {
        return 0;
    }
    // sqrt(var_x * var_y) with the product kept inside 64 bits: each factor loses the bits
    // above 31, and the shifts sum to an even count so that half of it scales the root.
    auto const excess = [](int64_t v) {
        return std::max(0, std::bit_width(static_cast<uint64_t>(v)) - 31);
    };
    int shift_x = excess(var_x);
    int shift_y = excess(var_y);
    if (((shift_x + shift_y) & 1) != 0) {
        if (shift_x >= shift_y) {
            ++shift_x;
        } else {
            ++shift_y;
        }
    }
    uint64_t const product = static_cast<uint64_t>(var_x >> shift_x)
                             * static_cast<uint64_t>(var_y >> shift_y);
    uint64_t const root = integer_sqrt(product) << static_cast<unsigned>((shift_x + shift_y) / 2);
    if (root == 0) {
        return learned_one;
    }
    uint64_t const ratio = (static_cast<uint64_t>(covariance) << 16U) / root;
    return static_cast<int32_t>(std::min<uint64_t>(ratio, learned_one));
}

// The 13 intra modes AVM's model numbers 0 to 12, and 13 for a neighbour without one.
constexpr int32_t no_neighbour_mode = 13;

struct NeighbourMode {
    int32_t mode = no_neighbour_mode;
    int32_t angle_delta = 0;
};

[[nodiscard]] NeighbourMode neighbour_mode(bool available, int joint) {
    if (!available) {
        return {};
    }
    LumaMode const luma = luma_mode_of_joint(joint);
    return {
        .mode = static_cast<int32_t>(to_index(luma.mode)),
        .angle_delta = luma.angle_delta,
    };
}

} // namespace

void orientation_histogram(ConstPlaneView luma, std::span<int32_t, orientation_bins> bins) {
    std::array<uint64_t, orientation_bins> sums{};
    uint64_t total = 0;
    for (int y = 1; y + 1 < luma.height; ++y) {
        Sample const* const above = luma.data + ((y - 1) * luma.stride);
        Sample const* const row = above + luma.stride;
        Sample const* const below = row + luma.stride;
        for (int x = 1; x + 1 < luma.width; ++x) {
            int const dx = (above[x + 1] + (2 * row[x + 1]) + below[x + 1])
                           - (above[x - 1] + (2 * row[x - 1]) + below[x - 1]);
            int const dy = (below[x - 1] + (2 * below[x]) + below[x + 1])
                           - (above[x - 1] + (2 * above[x]) + above[x + 1]);
            // Twice the magnitude, so that the halves of a vertical gradient are whole.
            auto const magnitude = static_cast<uint64_t>(std::abs(dx) + std::abs(dy));
            total += 2 * magnitude;
            if (dx == 0) {
                sums.front() += magnitude;
                sums.back() += magnitude;
            } else {
                sums[orientation_bin(dx, dy)] += 2 * magnitude;
            }
        }
    }
    for (size_t i = 0; i < orientation_bins; ++i) {
        bins[i] = total == 0 ? 0 : fraction(sums[i], total);
    }
}

TxTypeNetInputs tx_type_net_inputs(ConstResidualView residual) {
    int const width = residual.width;
    int const height = residual.height;
    // A 16-sample side is taken in pairs, so that each side has at most 8 energy sums.
    unsigned const shift_x = width > 8 ? 1 : 0;
    unsigned const shift_y = height > 8 ? 1 : 0;
    std::array<uint64_t, tx_type_net_max_inputs> columns{};
    std::array<uint64_t, tx_type_net_max_inputs> rows{};
    NeighbourSums across;
    NeighbourSums down;
    for (int y = 0; y < height; ++y) {
        Residual const* const row = residual.data + (y * residual.stride);
        for (int x = 0; x < width; ++x) {
            int64_t const value = row[x];
            auto const energy = static_cast<uint64_t>(value * value);
            columns[static_cast<unsigned>(x) >> shift_x] += energy;
            rows[static_cast<unsigned>(y) >> shift_y] += energy;
            if (x > 0) {
                int64_t const left = row[x - 1];
                across.x += value;
                across.y += left;
                across.xx += value * value;
                across.yy += left * left;
                across.xy += value * left;
            }
            if (y > 0) {
                int64_t const above = row[x - residual.stride];
                down.x += value;
                down.y += above;
                down.xx += value * value;
                down.yy += above * above;
                down.xy += value * above;
            }
        }
    }
    across.count = int64_t{height} * (width - 1);
    down.count = int64_t{height - 1} * width;

    TxTypeNetInputs out;
    out.horizontal_count = width >> shift_x;
    out.vertical_count = height >> shift_y;
    uint64_t total = 0;
    for (uint64_t const column : columns) {
        total += column;
    }
    auto const shares = [&](
                            std::span<uint64_t const> sums,
                            int count,
                            std::span<int32_t> inputs,
                            int32_t last
                        ) {
        auto const n = static_cast<size_t>(count);
        for (size_t i = 0; i + 1 < n; ++i) {
            // A block without energy spreads it evenly, as AVM's does.
            inputs[i] = total == 0 ? learned_one / count : fraction(sums[i], total);
        }
        inputs[n - 1] = last;
    };
    shares(columns, out.horizontal_count, out.horizontal, correlation(across));
    shares(rows, out.vertical_count, out.vertical, correlation(down));
    return out;
}

void intra_mode_mlp_features(
    BlockFeatures const& block,
    LearnedContext const& context,
    std::span<int32_t, intra_mode_mlp_inputs> features
) {
    ConstPlaneView const luma = block.source[0];
    int const width = block_width(block.rect.size);
    int const height = block_height(block.rect.size);
    // The block at 8x8 by nearest neighbour; a block the picture's edge cuts repeats its last
    // row and column.
    size_t at = 0;
    for (int i = 0; i < 8; ++i) {
        int const y = std::min((i * height) >> 3, luma.height - 1);
        for (int j = 0; j < 8; ++j) {
            int const x = std::min((j * width) >> 3, luma.width - 1);
            features[at++] = luma.data[(y * luma.stride) + x];
        }
    }
    NeighbourMode const above = neighbour_mode(
        block.above_size != BlockSize::Invalid && context.above_intra,
        block.above_joint_mode
    );
    NeighbourMode const left = neighbour_mode(
        block.left_size != BlockSize::Invalid && context.left_intra,
        block.left_joint_mode
    );
    features[at++] = above.mode;
    features[at++] = above.angle_delta;
    features[at++] = left.mode;
    features[at++] = left.angle_delta;
    features[at++] = width;
    features[at++] = height;
    features[at++] = qindex_at_8_bits(block.picture->qindex, block.picture->bit_depth);
    features[at++] = context.inter_picture ? 1 : 0;
    orientation_histogram(luma, features.subspan<intra_mode_mlp_inputs - orientation_bins>());
}

void partition_mlp_context(
    LearnedContext const& context,
    BitDepth depth,
    std::span<int32_t, partition_mlp_inputs> features
) {
    // Twice the bits above 8: what a squared error loses on its way to 8-bit units.
    unsigned const to_8_bits = 2 * static_cast<unsigned>(bit_count(depth) - 8);
    size_t at = partition_mlp_context_first;
    features[at++] = context.none_cost > 0
                         ? log1p_q16(static_cast<uint64_t>(context.none_cost) >> to_8_bits)
                         : 0;
    features[at++] = context.above_partition + 1;
    features[at++] = context.left_partition + 1;
}

void partition_mlp_features(
    BlockFeatures const& block,
    LearnedContext const& context,
    std::span<int32_t, partition_mlp_inputs> features
) {
    BitDepth const depth = block.picture->bit_depth;
    unsigned const to_8_bits = 2 * static_cast<unsigned>(bit_count(depth) - 8);
    orientation_histogram(block.source[0], features.first<orientation_bins>());
    size_t at = orientation_bins;
    features[at++] = log1p_q16(block.luma.variance >> to_8_bits);
    features[at++] = static_cast<int32_t>(to_index(block.rect.size));
    features[at++] = qindex_at_8_bits(block.picture->qindex, depth);
    partition_mlp_context(context, depth, features);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
