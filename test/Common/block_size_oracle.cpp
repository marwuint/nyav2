#include "Common/block_size.hpp"
#include "check.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

extern "C" {
#include "av2/common/common_data.h"
}

namespace {

using nyav2::BlockSize;
using nyav2::PartitionType;

#define SAME(ours, theirs) static_assert(std::to_underlying(ours) == (theirs))

// Every enumerator has the numeric value AVM gives it.
SAME(BlockSize::Block4x4, BLOCK_4X4);
SAME(BlockSize::Block4x8, BLOCK_4X8);
SAME(BlockSize::Block8x4, BLOCK_8X4);
SAME(BlockSize::Block8x8, BLOCK_8X8);
SAME(BlockSize::Block8x16, BLOCK_8X16);
SAME(BlockSize::Block16x8, BLOCK_16X8);
SAME(BlockSize::Block16x16, BLOCK_16X16);
SAME(BlockSize::Block16x32, BLOCK_16X32);
SAME(BlockSize::Block32x16, BLOCK_32X16);
SAME(BlockSize::Block32x32, BLOCK_32X32);
SAME(BlockSize::Block32x64, BLOCK_32X64);
SAME(BlockSize::Block64x32, BLOCK_64X32);
SAME(BlockSize::Block64x64, BLOCK_64X64);
SAME(BlockSize::Block64x128, BLOCK_64X128);
SAME(BlockSize::Block128x64, BLOCK_128X64);
SAME(BlockSize::Block128x128, BLOCK_128X128);
SAME(BlockSize::Block128x256, BLOCK_128X256);
SAME(BlockSize::Block256x128, BLOCK_256X128);
SAME(BlockSize::Block256x256, BLOCK_256X256);
SAME(BlockSize::Block4x16, BLOCK_4X16);
SAME(BlockSize::Block16x4, BLOCK_16X4);
SAME(BlockSize::Block8x32, BLOCK_8X32);
SAME(BlockSize::Block32x8, BLOCK_32X8);
SAME(BlockSize::Block16x64, BLOCK_16X64);
SAME(BlockSize::Block64x16, BLOCK_64X16);
SAME(BlockSize::Block4x32, BLOCK_4X32);
SAME(BlockSize::Block32x4, BLOCK_32X4);
SAME(BlockSize::Block8x64, BLOCK_8X64);
SAME(BlockSize::Block64x8, BLOCK_64X8);
SAME(BlockSize::Invalid, BLOCK_INVALID);

SAME(PartitionType::None, PARTITION_NONE);
SAME(PartitionType::Horz, PARTITION_HORZ);
SAME(PartitionType::Vert, PARTITION_VERT);
SAME(PartitionType::Horz3, PARTITION_HORZ_3);
SAME(PartitionType::Vert3, PARTITION_VERT_3);
SAME(PartitionType::Horz4A, PARTITION_HORZ_4A);
SAME(PartitionType::Horz4B, PARTITION_HORZ_4B);
SAME(PartitionType::Vert4A, PARTITION_VERT_4A);
SAME(PartitionType::Vert4B, PARTITION_VERT_4B);
SAME(PartitionType::Split, PARTITION_SPLIT);
SAME(PartitionType::Invalid, PARTITION_INVALID);

static_assert(nyav2::block_size_count == BLOCK_SIZES_ALL);
static_assert(nyav2::basic_partition_type_count == PARTITION_TYPES);
static_assert(nyav2::ext_partition_type_count == EXT_PARTITION_TYPES);
static_assert(nyav2::partition_type_count == ALL_PARTITION_TYPES);

BlockSize ours(size_t index) {
    return static_cast<BlockSize>(index);
}

PartitionType ours_partition(size_t index) {
    return static_cast<PartitionType>(index);
}

BLOCK_SIZE theirs(BlockSize size) {
    return static_cast<BLOCK_SIZE>(std::to_underlying(size));
}

BLOCK_SIZE theirs_index(size_t index) {
    return static_cast<BLOCK_SIZE>(index);
}

} // namespace

int main() {
    for (size_t i = 0; i < BLOCK_SIZES_ALL; ++i) {
        BlockSize const size = ours(i);
        CHECK(nyav2::is_valid(size));
        CHECK(nyav2::block_width_mi(size) == mi_size_wide[i]);
        CHECK(nyav2::block_height_mi(size) == mi_size_high[i]);
        CHECK(nyav2::block_width_mi_log2(size) == mi_size_wide_log2[i]);
        CHECK(nyav2::block_height_mi_log2(size) == mi_size_high_log2[i]);
        CHECK(nyav2::block_width(size) == block_size_wide[i]);
        CHECK(nyav2::block_height(size) == block_size_high[i]);
        CHECK(nyav2::block_pels_log2(size) == num_pels_log2_lookup[i]);
    }
    CHECK(!nyav2::is_valid(BlockSize::Invalid));

    for (size_t p = 0; p < ALL_PARTITION_TYPES; ++p) {
        CHECK(nyav2::is_valid(ours_partition(p)));
        for (size_t i = 0; i < BLOCK_SIZES_ALL; ++i) {
            CHECK(theirs(nyav2::subsize(ours_partition(p), ours(i))) == subsize_lookup[p][i]);
        }
    }
    CHECK(!nyav2::is_valid(PartitionType::Invalid));

    for (size_t i = 0; i < BLOCK_SIZES_ALL; ++i) {
        for (int ss_x = 0; ss_x < 2; ++ss_x) {
            for (int ss_y = 0; ss_y < 2; ++ss_y) {
                CHECK(
                    theirs(nyav2::subsampled_size(ours(i), ss_x, ss_y))
                    == ss_size_lookup[i][ss_x][ss_y]
                );
            }
        }
    }

    // All pairs, including Invalid on either side.
    for (size_t a = 0; a <= BLOCK_SIZES_ALL; ++a) {
        for (size_t b = 0; b <= BLOCK_SIZES_ALL; ++b) {
            BLOCK_SIZE const their_a = a == BLOCK_SIZES_ALL ? BLOCK_INVALID : theirs_index(a);
            BLOCK_SIZE const their_b = b == BLOCK_SIZES_ALL ? BLOCK_INVALID : theirs_index(b);
            BlockSize const our_a = a == BLOCK_SIZES_ALL ? BlockSize::Invalid : ours(a);
            BlockSize const our_b = b == BLOCK_SIZES_ALL ? BlockSize::Invalid : ours(b);
            CHECK(nyav2::is_block_geq(our_a, our_b) == is_bsize_geq(their_a, their_b));
            CHECK(nyav2::is_block_gt(our_a, our_b) == is_bsize_gt(their_a, their_b));
        }
    }
    return check_result();
}
