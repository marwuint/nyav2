#include "Codec/learned_partition.hpp"

#include "Codec/learned_features.hpp"
#include "Codec/motion_estimation.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>

namespace nyav2 {

namespace {

[[nodiscard]] int32_t log2_of_side(int side) {
    return std::countr_zero(static_cast<unsigned>(side));
}

[[nodiscard]] int32_t flag(bool value) {
    return value ? 1 : 0;
}

// Motion estimation's squares under one block.
struct BlockMotion {
    bool valid = false;
    bool has_smaller = false;
    int64_t coarse = 0;
    int64_t fine = 0;
    std::array<int64_t, 4> quadrants{};
    int row_range = 0;
    int col_range = 0;
    int other_refs = 0;
    int64_t top_bottom = 0;
    int64_t left_right = 0;
    int64_t length = 0;
};

[[nodiscard]] BlockMotion block_motion(PartitionFeatures const& features) {
    BlockRect const& rect = features.block.rect;
    int const w = block_width(rect.size);
    int const h = block_height(rect.size);
    int const side = std::min(w, h);
    int const x = (rect.mi_col * 4) % motion_area_side;
    int const y = (rect.mi_row * 4) % motion_area_side;
    if (features.motion.size() != motion_square_count || side < 8 || x % side != 0 || y % side != 0
        || w > motion_area_side || h > motion_area_side) {
        return {};
    }
    BlockMotion out{.has_smaller = side >= 16};
    for (int sy = 0; sy < h; sy += side) {
        for (int sx = 0; sx < w; sx += side) {
            SquareMotion const& square = features.motion[motion_square_slot(side, x + sx, y + sy)];
            if (square.sad == no_motion_sad) {
                return {};
            }
            out.coarse += square.sad;
        }
    }
    int const fine = out.has_smaller ? side / 2 : side;
    int count = 0;
    int row_low = 0;
    int row_high = 0;
    int col_low = 0;
    int col_high = 0;
    uint8_t first_ref = 0;
    // Sums of the vectors of the top, bottom, left and right halves, and how many squares.
    std::array<std::array<int64_t, 2>, 4> halves{};
    std::array<int, 4> members{};
    for (int sy = 0; sy < h; sy += fine) {
        for (int sx = 0; sx < w; sx += fine) {
            SquareMotion const& square = features.motion[motion_square_slot(fine, x + sx, y + sy)];
            if (square.sad == no_motion_sad) {
                return {};
            }
            out.fine += square.sad;
            if (out.has_smaller) {
                size_t const quadrant = (sy >= h / 2 ? 2U : 0U) + (sx >= w / 2 ? 1U : 0U);
                out.quadrants[quadrant] += square.sad;
            }
            if (count == 0) {
                row_low = row_high = square.row;
                col_low = col_high = square.col;
                first_ref = square.ref;
            }
            row_low = std::min<int>(row_low, square.row);
            row_high = std::max<int>(row_high, square.row);
            col_low = std::min<int>(col_low, square.col);
            col_high = std::max<int>(col_high, square.col);
            out.other_refs += square.ref != first_ref ? 1 : 0;
            ++count;
            std::array<bool, 4> const in{
                (2 * sy) + fine <= h,
                (2 * sy) + fine > h,
                (2 * sx) + fine <= w,
                (2 * sx) + fine > w,
            };
            for (size_t half = 0; half < 4; ++half) {
                if (in[half]) {
                    halves[half][0] += square.row;
                    halves[half][1] += square.col;
                    ++members[half];
                }
            }
        }
    }
    if (!out.has_smaller) {
        out.quadrants.fill(out.coarse / 4);
    }
    out.row_range = row_high - row_low;
    out.col_range = col_high - col_low;
    // The halves hold the same number of squares, or one of them none.
    auto const apart = [&](size_t a, size_t b) -> int64_t {
        if (members[a] == 0 || members[b] == 0) {
            return 0;
        }
        return ((std::abs(halves[a][0] - halves[b][0]) + std::abs(halves[a][1] - halves[b][1])) * 4)
               / members[a];
    };
    out.top_bottom = apart(0, 1);
    out.left_right = apart(2, 3);
    out.length =
        ((std::abs(halves[0][0] + halves[1][0]) + std::abs(halves[0][1] + halves[1][1])) * 4)
        / count;
    out.valid = true;
    return out;
}

} // namespace

int32_t log2_q4(uint64_t v) {
    return learned_log2(v + 1) / 4096;
}

void partition_static_features(
    PartitionFeatures const& features,
    std::span<int32_t, partition_static_inputs> out
) {
    BlockFeatures const& block = features.block;
    PartitionSource const& source = features.source;
    BlockSize const size = block.rect.size;
    int const log_w = log2_of_side(block_width(size));
    int const log_h = log2_of_side(block_height(size));
    auto const samples = static_cast<uint64_t>(std::max(source.samples, 1));
    std::ranges::fill(out, 0);
    out[0] = log_w;
    out[1] = log_h;
    out[2] = features.rect_depth;
    out[3] = block.picture->qindex;
    out[4] = log2_q4(static_cast<uint64_t>(features.rdmult));
    out[5] = features.temporal_layer;
    out[6] = log2_q4(block.luma.variance);
    for (size_t i = 0; i < 4; ++i) {
        out[7 + i] = log2_q4(source.quadrant_variance[i]);
    }
    out[11] = log2_q4((block.luma.gradient_x * 16) / samples);
    out[12] = log2_q4((block.luma.gradient_y * 16) / samples);
    auto const neighbour = [&](BlockSize other, size_t at) {
        if (is_valid(other)) {
            out[at] = 1;
            out[at + 1] = log2_of_side(block_width(other)) + log2_of_side(block_height(other))
                          - log_w - log_h;
        }
    };
    neighbour(block.left_size, 13);
    neighbour(block.above_size, 15);
    if (features.colocated_side > 0) {
        out[17] = 1;
        out[18] = std::bit_width(static_cast<unsigned>(features.colocated_side)) - 1
                  - std::min(log_w, log_h);
    }
    BlockMotion const motion = block_motion(features);
    if (motion.valid) {
        uint64_t const area = uint64_t{static_cast<unsigned>(block_width(size))}
                              * static_cast<unsigned>(block_height(size));
        out[19] = 1;
        out[20] = log2_q4((static_cast<uint64_t>(motion.coarse) * 16) / area);
        out[21] = log2_q4((static_cast<uint64_t>(motion.fine) * 16) / area);
        for (size_t i = 0; i < 4; ++i) {
            out[22 + i] = log2_q4((static_cast<uint64_t>(motion.quadrants[i]) * 64) / area);
        }
        out[26] = log2_q4(static_cast<uint64_t>(motion.row_range));
        out[27] = log2_q4(static_cast<uint64_t>(motion.col_range));
        out[28] = motion.other_refs;
        out[29] = log2_q4(static_cast<uint64_t>(motion.top_bottom));
        out[30] = log2_q4(static_cast<uint64_t>(motion.left_right));
        out[31] = log2_q4(static_cast<uint64_t>(motion.length));
        out[32] = log2_q4(static_cast<uint64_t>(std::max<int64_t>(features.sad_lambda_q8, 0)));
        out[33] = flag(motion.has_smaller);
    }
    out[34] = flag(source.screen_content);
}

void partition_progress_features(
    BlockSize size,
    int64_t rdmult,
    PartitionProgress const& progress,
    PartitionType next,
    std::span<int32_t, partition_progress_inputs> out
) {
    std::ranges::fill(out, 0);
    uint64_t const area = uint64_t{static_cast<unsigned>(block_width(size))}
                          * static_cast<unsigned>(block_height(size));
    bool const has_none = progress.none_cost < infeasible_cost;
    if (has_none) {
        // rd_cost: a cost over the multiplier is a number of bits.
        auto const cost = static_cast<uint64_t>(std::max<RdCost>(progress.none_cost, 0));
        out[0] = 1;
        out[1] = log2_q4(((cost / area) * 8192) / static_cast<uint64_t>(rdmult));
        out[2] = flag(progress.none_has_coefficients);
        out[3] = log2_q4((static_cast<uint64_t>(std::max(progress.none_eob_sum, 0)) * 256) / area);
        out[4] = flag(progress.none_skip);
        out[5] = flag(progress.none_inter);
        for (size_t i = 0; i < 4; ++i) {
            out[6 + i] = log2_q4(
                (static_cast<uint64_t>(std::max<int64_t>(progress.none_sse[i], 0)) * 64) / area
            );
        }
    }
    out[10] = progress.splits_tried;
    if (progress.best != PartitionType::Invalid && progress.best != PartitionType::None) {
        out[11] = 1;
        if (has_none) {
            int const gap =
                log2_q4(static_cast<uint64_t>(std::max<RdCost>(progress.best_cost, 0)))
                - log2_q4(static_cast<uint64_t>(std::max<RdCost>(progress.none_cost, 0)));
            out[12] = std::clamp(gap, -128, 128);
        }
        int const slot = partition_model_slot(progress.best);
        if (slot > 0) {
            out[12 + static_cast<size_t>(slot)] = 1;
        }
        out[16] = progress.best_children_split;
    }
    out[17 + static_cast<size_t>(partition_model_slot(next))] = 1;
}

} // namespace nyav2
