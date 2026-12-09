#include "Codec/block_geometry.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>

namespace {

using nyav2::BlockSize;
using nyav2::PartitionChildren;
using nyav2::PartitionType;

constexpr int max_mi = 64;

// The parts of a partitioned block cover the block exactly once.
void children_tile_the_parent(PartitionType partition, BlockSize size) {
    PartitionChildren const children = nyav2::partition_children(partition, size);
    bool const applies = nyav2::is_valid(nyav2::subsize(partition, size));
    CHECK(children.empty() == !applies);
    if (children.empty()) {
        return;
    }
    CHECK(children.front().size == nyav2::subsize(partition, size));
    CHECK(children.front().row_offset_mi == 0);
    CHECK(children.front().col_offset_mi == 0);

    int const height = nyav2::block_height_mi(size);
    int const width = nyav2::block_width_mi(size);
    std::array<int, static_cast<size_t>(max_mi) * max_mi> covered{};
    for (nyav2::PartitionChild const& child : children) {
        CHECK(nyav2::is_valid(child.size));
        if (!nyav2::is_valid(child.size)) {
            return;
        }
        int const row_end = child.row_offset_mi + nyav2::block_height_mi(child.size);
        int const col_end = child.col_offset_mi + nyav2::block_width_mi(child.size);
        CHECK(child.row_offset_mi >= 0);
        CHECK(row_end <= height);
        CHECK(child.col_offset_mi >= 0);
        CHECK(col_end <= width);
        for (int row = child.row_offset_mi; row < row_end; ++row) {
            for (int col = child.col_offset_mi; col < col_end; ++col) {
                ++covered[(static_cast<size_t>(row) * max_mi) + static_cast<size_t>(col)];
            }
        }
    }
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            CHECK(covered[(static_cast<size_t>(row) * max_mi) + static_cast<size_t>(col)] == 1);
        }
    }
}

// The function is usable in constant expressions.
static_assert(nyav2::partition_children(PartitionType::Split, BlockSize::Block8x8).size() == 4);
static_assert(nyav2::partition_children(PartitionType::Horz3, BlockSize::Block4x4).empty());
static_assert(nyav2::is_superblock_size(BlockSize::Block256x256));
static_assert(!nyav2::is_superblock_size(BlockSize::Block32x32));

} // namespace

int main() {
    for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
        for (size_t s = 0; s < nyav2::block_size_count; ++s) {
            children_tile_the_parent(static_cast<PartitionType>(p), static_cast<BlockSize>(s));
        }
    }
    // A 3-way partition has four parts: the middle band is two blocks side by side.
    PartitionChildren const horz3 =
        nyav2::partition_children(PartitionType::Horz3, BlockSize::Block64x64);
    CHECK(horz3.size() == 4);
    CHECK(horz3[0].size == BlockSize::Block64x16);
    CHECK(horz3[1].size == BlockSize::Block32x32);
    CHECK(horz3[2].size == BlockSize::Block32x32);
    CHECK(horz3[2].row_offset_mi == 4);
    CHECK(horz3[2].col_offset_mi == 8);
    CHECK(horz3[3].row_offset_mi == 12);
    return check_result();
}
