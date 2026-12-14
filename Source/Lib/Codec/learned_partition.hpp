#pragma once

#include "Codec/candidate_policy.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/block_size.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// The inputs of the partition model, which is asked before each partition of a block whether
// trying it is worth its work. The model is trained on this encoder's own searches
// (Docs/learned-models.md); its score is the logarithm of the expected cost of leaving the
// partition out per unit of search work, so one threshold on it trades speed for quality.
//
// Every input is an integer the search computes the same way on every machine. A logarithm
// here is `log2_q4`: sixteenths of an octave.

namespace nyav2 {

// floor(16 * log2(v + 1)).
[[nodiscard]] int32_t log2_q4(uint64_t v);

// The partitions the model scores, in the order of its candidate inputs. Other partitions
// are always tried.
inline constexpr std::array partition_model_types{
    PartitionType::None,
    PartitionType::Horz,
    PartitionType::Vert,
    PartitionType::Split,
};

// The slot of `p` in `partition_model_types`, or -1.
[[nodiscard]] constexpr int partition_model_slot(PartitionType p) {
    for (size_t i = 0; i < partition_model_types.size(); ++i) {
        if (partition_model_types[i] == p) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// Inputs that do not change while the partitions of a block are tried:
//   0, 1     log2 of the width and the height
//   2        `PartitionFeatures::rect_depth`
//   3        the superblock's qindex
//   4        log of the rate multiplier
//   5        temporal layer
//   6        log of the luma variance per sample
//   7..10    the same of the four quadrants, raster order
//   11, 12   log of sixteen times the mean absolute horizontal and vertical gradient
//   13, 14   whether the left neighbour exists, and log2 of its area over the block's
//   15, 16   the same of the above neighbour
//   17, 18   whether the nearest reference has a block here, and log2 of its short side over
//            the block's
//   19       whether motion estimation covers the block; 20 to 33 are zero without it
//   20       log of sixteen times its SAD per sample, summed over the squares of the block's
//            short side
//   21       the same over the squares of half that side
//   22..25   log of sixty-four times the SAD of each quadrant over the block's samples, from
//            the smaller squares
//   26, 27   log of the range of the smaller squares' vector rows, and of their columns
//   28       the smaller squares whose reference is not the first square's
//   29, 30   log of the distance (L1) between the mean vectors of the top and bottom halves,
//            and of the left and right halves, in quarters of the vector unit
//   31       log of the mean vector's length (L1) in the same unit
//   32       log of the cost of a bit in SAD units (`sad_lambda_q8`)
//   33       whether the smaller squares exist (a short side of 16 or more)
//   34       whether the picture is coded as screen content
inline constexpr size_t partition_static_inputs = 35;

// Inputs from the search so far and the partition asked about:
//   0        whether PARTITION_NONE was tried and can be coded; 1 to 10 are zero otherwise
//   1        log of its cost in 1/8192 bit per sample at the search's lambda
//   2        whether it codes a coefficient
//   3        log of 256 times its luma EOB sum over the block's samples
//   4, 5     whether it is a skipped block, and an inter block
//   6..9     log of sixty-four times each quadrant's SSE over the block's samples
//   10       number of other partitions tried
//   11       whether the best so far is one of them; 12 to 16 are zero otherwise
//   12       log of the best cost minus log of PARTITION_NONE's cost, where both exist
//   13..15   whether the best is HORZ, VERT, SPLIT
//   16       how many blocks of the best are split again
//   17..20   the partition asked about: NONE, HORZ, VERT, SPLIT
inline constexpr size_t partition_progress_inputs = 21;

inline constexpr size_t partition_model_inputs =
    partition_static_inputs + partition_progress_inputs;

// The score below which a partition is left out at `level` of `partition_model` (1 and up), in
// the scale of `learned_score_one`. A score is the natural logarithm of the expected cost of
// leaving the partition out per unit of search work saved, both relative to the clip's mean
// per sample: each level accepts about 1.28 times the loss per saving of the one before.
[[nodiscard]] constexpr int32_t partition_model_threshold(size_t level) NY_PRE(level >= 1) {
    constexpr int32_t first = -4 * 1024;
    return first + (static_cast<int32_t>(std::min<size_t>(level, 16) - 1) * 256);
}

void partition_static_features(
    PartitionFeatures const& features,
    std::span<int32_t, partition_static_inputs> out
) NY_PRE(features.block.picture != nullptr);

void partition_progress_features(
    BlockSize size,
    int64_t rdmult,
    PartitionProgress const& progress,
    PartitionType next,
    std::span<int32_t, partition_progress_inputs> out
) NY_PRE(partition_model_slot(next) >= 0) NY_PRE(rdmult > 0);

} // namespace nyav2
