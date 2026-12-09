#include "Codec/mode_info.hpp"
#include "check.hpp"

namespace {

using nyav2::BlockModeInfo;
using nyav2::BlockSize;
using nyav2::ModeInfoGrid;
using nyav2::PlaneGroup;

void lookup_finds_the_covering_block() {
    ModeInfoGrid grid(10, 12);
    CHECK(grid.find(PlaneGroup::Luma, 0, 0) == nullptr);

    BlockModeInfo& first =
        grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block16x8});
    first.mode = 5;
    CHECK(first.mi_row == 0);
    CHECK(first.mi_col == 0);
    CHECK(first.size == BlockSize::Block16x8);
    BlockModeInfo& second =
        grid.place(PlaneGroup::Luma, {.mi_row = 2, .mi_col = 4, .size = BlockSize::Block8x8});
    second.mode = 9;

    // Every 4x4 position of a block leads to the block's one record.
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 4; ++col) {
            CHECK(grid.find(PlaneGroup::Luma, row, col) == &first);
        }
    }
    CHECK(grid.find(PlaneGroup::Luma, 3, 5) == &second);
    CHECK(grid.find(PlaneGroup::Luma, 3, 5)->mode == 9);
    // Neighbour lookups: above and left of the second block.
    CHECK(grid.find(PlaneGroup::Luma, 1, 4) == nullptr);
    CHECK(grid.find(PlaneGroup::Luma, 1, 3) == &first);
    CHECK(grid.find(PlaneGroup::Luma, 2, 3) == nullptr);
}

void positions_outside_the_picture_have_no_block() {
    ModeInfoGrid grid(10, 12);
    CHECK(grid.mi_rows() == 10);
    CHECK(grid.mi_cols() == 12);
    CHECK(grid.find(PlaneGroup::Luma, -1, 0) == nullptr);
    CHECK(grid.find(PlaneGroup::Luma, 0, -1) == nullptr);
    CHECK(grid.find(PlaneGroup::Luma, 10, 0) == nullptr);
    CHECK(grid.find(PlaneGroup::Luma, 0, 12) == nullptr);

    // A block that crosses the picture edge is kept, clipped.
    BlockModeInfo const& edge =
        grid.place(PlaneGroup::Luma, {.mi_row = 8, .mi_col = 8, .size = BlockSize::Block32x32});
    CHECK(edge.size == BlockSize::Block32x32);
    CHECK(grid.find(PlaneGroup::Luma, 9, 11) == &edge);
    CHECK(grid.find(PlaneGroup::Luma, 7, 8) == nullptr);
}

// Luma and chroma have separate partition trees in intra pictures.
void plane_groups_are_independent() {
    ModeInfoGrid grid(8, 8);
    BlockModeInfo const& luma =
        grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block8x8});
    CHECK(grid.find(PlaneGroup::Chroma, 0, 0) == nullptr);
    BlockModeInfo const& chroma =
        grid.place(PlaneGroup::Chroma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block32x32});
    CHECK(grid.find(PlaneGroup::Luma, 1, 1) == &luma);
    CHECK(grid.find(PlaneGroup::Luma, 2, 2) == nullptr);
    CHECK(grid.find(PlaneGroup::Chroma, 7, 7) == &chroma);
}

void reset_forgets_every_block() {
    ModeInfoGrid grid(8, 8);
    grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block32x32}).mode =
        3;
    grid.reset();
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            CHECK(grid.find(PlaneGroup::Luma, row, col) == nullptr);
        }
    }
    // A record placed again starts clean.
    CHECK(
        grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block8x8}).mode
        == 0
    );
}

} // namespace

int main() {
    lookup_finds_the_covering_block();
    positions_outside_the_picture_have_no_block();
    plane_groups_are_independent();
    reset_forgets_every_block();
    return check_result();
}
