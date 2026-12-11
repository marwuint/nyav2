#include "Codec/mode_info.hpp"
#include "Codec/warp_search.hpp"
#include "check.hpp"

namespace {
using namespace nyav2;

void fit_neighbours() {
    ModeInfoGrid grid(16, 16);
    MvPredFrame const frame{.mi_rows = 16, .mi_cols = 16};
    MvPredBlock const target{
        .mi_row = 4,
        .mi_col = 4,
        .size = BlockSize::Block16x16,
        .ref_frame = {inter_ref(0), RefFrame::None},
        .tile = {0, 16, 0, 16}
    };
    auto const context = [&] {
        return warp_context(target, frame, grid.mv_ref_grid());
    };
    CHECK(!context().found[0]);
    MvRefBlock n{
        .mi_row = 4,
        .mi_col = 0,
        .size = target.size,
        .mode = PredictionMode::WarpNewMv,
        .is_inter = true,
        .is_warp = true,
        .ref_frame = target.ref_frame,
        .mv = {Mv{0, -4}, Mv{}}
    };
    grid.record_motion(n);
    n.mi_row = 0;
    n.mi_col = 4;
    n.mv[0] = {-4, 0};
    grid.record_motion(n);
    auto const ctx = context();
    CHECK(ctx.found[0]);
    CHECK(ctx.count == 4);
    CHECK(ctx.row_offset == 3 && ctx.col_offset == -1);
    auto const model = local_warp_candidate(target, frame, grid.mv_ref_grid(), ctx, {});
    CHECK(model.has_value());
    CHECK(model->params[2] > warpedmodel_one);
    CHECK(model->params[5] > warpedmodel_one);
    CHECK(*model == set_warp_translation(*model, {4, 4, target.size}, {}));
    CHECK(!local_warp_candidate(target, frame, grid.mv_ref_grid(), {}, {}));
}

void subblock_centres() {
    ModeInfoGrid grid(8, 8);
    MvRefBlock const n{
        .size = BlockSize::Block16x16,
        .is_inter = true,
        .is_warp = true,
        .warp = rot_zoom_model(0, 0, warpedmodel_one + 2048, 0)
    };
    grid.record_motion(n);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            auto const mv = grid.mv_ref_grid().unit(row, col).sub_mv[0];
            CHECK(mv.row == (row / 2) * 2 + 1);
            CHECK(mv.col == (col / 2) * 2 + 1);
        }
    }
}
} // namespace

int main() {
    fit_neighbours();
    subblock_centres();
}
