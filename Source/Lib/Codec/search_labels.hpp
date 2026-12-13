#pragma once

#include "Codec/learned_partition.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

// Training rows of the decision models: what a search of sampled superblocks that tries every
// candidate of the preset to the end found, with the model inputs as the encoder computes them.
// tools/train reads the files.
//
// A file is the 16-byte header "NYAVLBL1" | u32 kind | u32 columns, then rows of `columns`
// little-endian int64.

namespace nyav2 {

enum class LabelKind : uint8_t {
    Partition,
};

inline constexpr size_t label_kind_count = 1;

[[nodiscard]] constexpr std::string_view label_kind_name(LabelKind kind) {
    constexpr std::array<std::string_view, label_kind_count> names{"partition"};
    return names[static_cast<size_t>(kind)];
}

// A partition row is one block of a sampled superblock. The partitions the preset proposes were
// each searched to the end, without a cost bound from the others and without the preset's exit
// after PARTITION_NONE:
//   0        display order
//   1..4     x, y, width and height in luma samples
//   5        1 in an inter picture, plus 2 where the block has several legal partitions, plus
//            4 where the preset would have stopped after PARTITION_NONE
//   6        temporal layer
//   7        qindex of the superblock
//   8        rate multiplier of the search
//   9, 10    depth and `rect_depth`
//   then     `partition_static_inputs` inputs
//   then     of PARTITION_NONE: has coefficients, luma EOB sum, skipped, inter, and the luma
//            SSE of its four quadrants (zeros when it was not coded)
//   then     the cost of NONE, HORZ, VERT and SPLIT (`partition_model_types`): -1 where the
//            partition is not a candidate, -2 where it cannot be coded
//   then     nanoseconds the search of each of the four took, after the ones before it:
//            blocks those had searched cost it nothing
//   then     the same, counting of a partition's blocks only those a search bounded by the
//            best cost so far would have reached
//   then     `partition_progress_inputs` inputs as they stood before the last candidate, and
//            that candidate's slot in `partition_model_types` (-1 when it has none): a check
//            for the reader's own computation of those inputs
inline constexpr size_t partition_label_meta = 11;
inline constexpr size_t partition_label_none = 8;
inline constexpr size_t partition_label_columns =
    partition_label_meta + partition_static_inputs + partition_label_none
    + (3 * partition_model_types.size()) + partition_progress_inputs + 1;

[[nodiscard]] constexpr size_t label_columns(LabelKind kind) {
    constexpr std::array<size_t, label_kind_count> columns{partition_label_columns};
    return columns[static_cast<size_t>(kind)];
}

// The rows of one superblock or one picture, per kind.
struct LabelRows {
    std::array<std::vector<int64_t>, label_kind_count> rows;

    [[nodiscard]] std::vector<int64_t>& of(LabelKind kind) {
        return rows[static_cast<size_t>(kind)];
    }

    [[nodiscard]] std::vector<int64_t> const& of(LabelKind kind) const {
        return rows[static_cast<size_t>(kind)];
    }

    void clear() {
        for (auto& kind : rows) {
            kind.clear();
        }
    }
};

} // namespace nyav2
