#include "Codec/mode_info.hpp"
#include "check.hpp"

#include <algorithm>

namespace {

using nyav2::BlockModeInfo;
using nyav2::BlockSize;
using nyav2::ModeInfoGrid;
using nyav2::PlaneGroup;
using nyav2::RefFrame;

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

// The motion record covering a position, which must be covered.
nyav2::MvRefBlock const& record_at(nyav2::MvRefGrid const& view, int row, int col) {
    int32_t const index = view.unit(row, col).block;
    CHECK(index >= 0);
    return view.blocks[static_cast<size_t>(std::max(index, 0))];
}

// Motion vector prediction sees every placed luma block as an intra block until inter mode
// decision fills its record in.
void motion_records_follow_the_luma_blocks() {
    ModeInfoGrid grid(10, 12);
    CHECK(nyav2::mv_ref_grid_valid(grid.mv_ref_grid()));
    CHECK(grid.mv_ref_grid().block_at(0, 0) == nullptr);

    BlockModeInfo const& first =
        grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block16x8});
    grid.place(PlaneGroup::Chroma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block32x32});
    BlockModeInfo const& edge =
        grid.place(PlaneGroup::Luma, {.mi_row = 8, .mi_col = 8, .size = BlockSize::Block32x32});

    nyav2::MvRefGrid const view = grid.mv_ref_grid();
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 4; ++col) {
            CHECK(&record_at(view, row, col) == &record_at(view, 0, 0));
        }
    }
    nyav2::MvRefBlock const& intra = record_at(view, 1, 3);
    CHECK(intra.mi_row == 0);
    CHECK(intra.mi_col == 0);
    CHECK(intra.size == BlockSize::Block16x8);
    CHECK(!intra.is_inter);
    CHECK(intra.ref_frame[0] == RefFrame::Intra);
    CHECK(intra.ref_frame[1] == RefFrame::None);
    CHECK(intra.mv[0] == nyav2::Mv{});
    // A chroma block leaves no motion record.
    CHECK(view.block_at(2, 0) == nullptr);
    CHECK(record_at(view, 9, 11).mi_row == 8);
    CHECK(view.block_at(7, 8) == nullptr);

    // Inter mode decision writes the record the prediction process reads.
    nyav2::MvRefBlock& filled = grid.motion(first);
    filled.is_inter = true;
    filled.ref_frame = {RefFrame{0}, RefFrame::None};
    filled.mv[0] = {.row = 12, .col = -40};
    CHECK(record_at(view, 1, 2).is_inter);
    CHECK(record_at(view, 1, 2).mv[0] == (nyav2::Mv{.row = 12, .col = -40}));
    CHECK(&grid.motion(edge) == &record_at(view, 8, 8));

    grid.reset();
    for (int row = 0; row < 10; ++row) {
        for (int col = 0; col < 12; ++col) {
            CHECK(view.block_at(row, col) == nullptr);
        }
    }
    // A block placed again is intra again.
    grid.place(PlaneGroup::Luma, {.mi_row = 0, .mi_col = 0, .size = BlockSize::Block8x8});
    CHECK(!record_at(view, 0, 0).is_inter);
}

} // namespace

int main() {
    lookup_finds_the_covering_block();
    positions_outside_the_picture_have_no_block();
    plane_groups_are_independent();
    reset_forgets_every_block();
    motion_records_follow_the_luma_blocks();
    return check_result();
}
