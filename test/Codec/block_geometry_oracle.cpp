#include "Codec/block_geometry.hpp"
#include "check.hpp"

#include <cstddef>
#include <utility>

extern "C" {
#include "av2/common/blockd.h"
#include "av2/common/common_data.h"
}

namespace {

using nyav2::BlockSize;
using nyav2::PartitionChildren;
using nyav2::PartitionType;

BLOCK_SIZE avm_size(BlockSize size) {
    return static_cast<BLOCK_SIZE>(std::to_underlying(size));
}

// PARTITION_HORZ_3 and PARTITION_VERT_3 against AVM's get_h_partition_* helpers.
void three_way(PartitionType partition, BlockSize size) {
    auto const avm_partition = static_cast<PARTITION_TYPE>(std::to_underlying(partition));
    PartitionChildren const children = nyav2::partition_children(partition, size);
    if (get_h_partition_subsize(avm_size(size), 0, avm_partition) == BLOCK_INVALID) {
        CHECK(children.empty());
        return;
    }
    CHECK(children.size() == 4);
    if (children.size() != 4) {
        return;
    }
    for (int i = 0; i < 4; ++i) {
        nyav2::PartitionChild const& child = children[static_cast<size_t>(i)];
        CHECK(avm_size(child.size) == get_h_partition_subsize(avm_size(size), i, avm_partition));
        CHECK(
            child.row_offset_mi == get_h_partition_offset_mi_row(avm_size(size), i, avm_partition)
        );
        CHECK(
            child.col_offset_mi == get_h_partition_offset_mi_col(avm_size(size), i, avm_partition)
        );
    }
}

// The 4-way types against the sizes and steps of AVM's decode_partition: the parts are an
// eighth, a quarter, a half and an eighth of the block, in the order A or B gives them.
void four_way(PartitionType partition, BlockSize size) {
    bool const horizontal =
        partition == PartitionType::Horz4A || partition == PartitionType::Horz4B;
    bool const a_order = partition == PartitionType::Horz4A || partition == PartitionType::Vert4A;
    auto const avm_partition = static_cast<PARTITION_TYPE>(std::to_underlying(partition));
    PARTITION_TYPE const two_way = horizontal ? PARTITION_HORZ : PARTITION_VERT;
    PartitionChildren const children = nyav2::partition_children(partition, size);
    BLOCK_SIZE const small = subsize_lookup[avm_partition][avm_size(size)];
    if (small == BLOCK_INVALID) {
        CHECK(children.empty());
        return;
    }
    CHECK(children.size() == 4);
    if (children.size() != 4) {
        return;
    }
    BLOCK_SIZE const big = subsize_lookup[two_way][avm_size(size)];
    BLOCK_SIZE const medium = subsize_lookup[two_way][big];
    int const eighth =
        (horizontal ? mi_size_high[avm_size(size)] : mi_size_wide[avm_size(size)]) / 8;
    CHECK(avm_size(children[0].size) == small);
    CHECK(avm_size(children[1].size) == (a_order ? medium : big));
    CHECK(avm_size(children[2].size) == (a_order ? big : medium));
    CHECK(avm_size(children[3].size) == small);
    int offset = 0;
    for (size_t i = 0; i < 4; ++i) {
        CHECK((horizontal ? children[i].row_offset_mi : children[i].col_offset_mi) == offset);
        CHECK((horizontal ? children[i].col_offset_mi : children[i].row_offset_mi) == 0);
        offset += (i == 0 ? 1 : (i == 1) == a_order ? 2 : 4) * eighth;
    }
}

// PARTITION_NONE, HORZ, VERT and SPLIT against subsize_lookup and decode_partition's steps.
void simple(PartitionType partition, BlockSize size) {
    auto const avm_partition = static_cast<PARTITION_TYPE>(std::to_underlying(partition));
    PartitionChildren const children = nyav2::partition_children(partition, size);
    BLOCK_SIZE const sub = subsize_lookup[avm_partition][avm_size(size)];
    if (sub == BLOCK_INVALID) {
        CHECK(children.empty());
        return;
    }
    int const half_high = mi_size_high[avm_size(size)] / 2;
    int const half_wide = mi_size_wide[avm_size(size)] / 2;
    for (nyav2::PartitionChild const& child : children) {
        CHECK(avm_size(child.size) == sub);
    }
    switch (partition) {
    case PartitionType::None:
        CHECK(children.size() == 1);
        break;
    case PartitionType::Horz:
        CHECK(children.size() == 2);
        CHECK(children.back().row_offset_mi == half_high && children.back().col_offset_mi == 0);
        break;
    case PartitionType::Vert:
        CHECK(children.size() == 2);
        CHECK(children.back().row_offset_mi == 0 && children.back().col_offset_mi == half_wide);
        break;
    default:
        CHECK(children.size() == 4);
        CHECK(children[1].row_offset_mi == 0 && children[1].col_offset_mi == half_wide);
        CHECK(children[2].row_offset_mi == half_high && children[2].col_offset_mi == 0);
        CHECK(children[3].row_offset_mi == half_high && children[3].col_offset_mi == half_wide);
        break;
    }
}

} // namespace

int main() {
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        for (PartitionType const partition :
             {PartitionType::None,
              PartitionType::Horz,
              PartitionType::Vert,
              PartitionType::Split}) {
            simple(partition, size);
        }
        three_way(PartitionType::Horz3, size);
        three_way(PartitionType::Vert3, size);
        for (PartitionType const partition : {
                 PartitionType::Horz4A,
                 PartitionType::Horz4B,
                 PartitionType::Vert4A,
                 PartitionType::Vert4B,
             }) {
            four_way(partition, size);
        }
    }
    return check_result();
}
