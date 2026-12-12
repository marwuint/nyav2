#include "Codec/mode_info.hpp"
#include "Codec/warp_delta.hpp"
#include "check.hpp"

namespace {
using namespace nyav2;

constexpr RefFrame first_reference = inter_ref(0);

void fit_neighbours() {
    ModeInfoGrid grid(16, 16);
    MvPredFrame const frame{.mi_rows = 16, .mi_cols = 16};
    MvPredBlock const target{
        .mi_row = 4,
        .mi_col = 4,
        .size = BlockSize::Block16x16,
        .ref_frame = {first_reference, RefFrame::None},
        .tile = {.row_start = 0, .row_end = 16, .col_start = 0, .col_end = 16},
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
        .mv = {Mv{.row = 0, .col = -4}, Mv{}},
    };
    grid.record_motion(n);
    n.mi_row = 0;
    n.mi_col = 4;
    n.mv[0] = {.row = -4, .col = 0};
    grid.record_motion(n);
    auto const ctx = context();
    CHECK(ctx.found[0]);
    CHECK(ctx.count == 4);
    CHECK(ctx.row_offset == 3);
    CHECK(ctx.col_offset == -1);
    auto const model =
        checked_value(local_warp_candidate(target, frame, grid.mv_ref_grid(), ctx, {}));
    CHECK(model.params[2] > warpedmodel_one);
    CHECK(model.params[5] > warpedmodel_one);
    CHECK(
        model == set_warp_translation(model, {.mi_row = 4, .mi_col = 4, .size = target.size}, {})
    );
    CHECK(!local_warp_candidate(target, frame, grid.mv_ref_grid(), {}, {}));
    auto const extended = checked_value(
        extended_model(target, frame, grid.mv_ref_grid(), ctx, {}, {.row = 0, .col = 8})
    );
    CHECK(
        extended
        == extend_warp_model(
            n.warp,
            false,
            {.mi_row = 4, .mi_col = 4, .size = target.size},
            {.row = 0, .col = 8}
        )
    );
    CHECK(!extended_model(target, frame, grid.mv_ref_grid(), {}, {}, {.row = 0, .col = 8}));
}

// A horizontal ramp with a known change of slope along each axis.
// The two increments are exactly representable in the bitstream.
void gradient_solve() {
    std::array<Sample, 256> pred{};
    std::array<Sample, 256> src{};
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            auto const i = area(16, y) + static_cast<size_t>(x);
            pred[i] = static_cast<Sample>(32 + (64 * x));
            src[i] = static_cast<Sample>(pred[i] + (2 * (x - 7)) - (y - 7));
        }
    }
    auto const delta = gradient_warp_delta({src.data(), 16, 16, 16}, {pred.data(), 16, 16, 16}, {});
    CHECK(delta.steps[0] == 2);
    CHECK(delta.steps[1] == -1);
    WarpBlock const block{.mi_row = 0, .mi_col = 0, .size = BlockSize::Block16x16};
    auto const model = delta_warp_model(block, {}, {}, delta);
    CHECK(model.params[2] == warpedmodel_one + 2048);
    CHECK(model.params[4] == 1024);
    CHECK(model.params[5] == model.params[2]);
    auto const affine = delta_warp_model(block, {}, {}, {.index = 1, .steps = {1, 2, 3, 4}});
    CHECK(affine.params[4] == 3072);
    CHECK(affine.params[5] == warpedmodel_one + 4096);
    MvPredBlock const target{
        .size = block.size,
        .ref_frame = {first_reference, RefFrame::None},
        .tile = {.row_start = 0, .row_end = 8, .col_start = 0, .col_end = 8},
    };
    CHECK(warp_predictor_mv(model, target, {.mi_rows = 8, .mi_cols = 8}) == Mv{});
}

void subblock_centres() {
    ModeInfoGrid grid(8, 8);
    MvRefBlock const n{
        .size = BlockSize::Block16x16,
        .is_inter = true,
        .is_warp = true,
        .warp = rot_zoom_model(0, 0, warpedmodel_one + 2048, 0),
    };
    grid.record_motion(n);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            auto const mv = grid.mv_ref_grid().unit(row, col).sub_mv[0];
            CHECK(mv.row == ((row / 2) * 2) + 1);
            CHECK(mv.col == ((col / 2) * 2) + 1);
        }
    }
}
} // namespace

int main() {
    fit_neighbours();
    gradient_solve();
    subblock_centres();
    return check_result();
}
