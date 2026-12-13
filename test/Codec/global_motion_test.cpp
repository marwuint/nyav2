#include "Codec/global_motion.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/tpl.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace {
using namespace nyav2;

void fit_with_outliers(GlobalMotionType type) {
    std::array<MotionMatch, 64> matches{};
    bool const affine = type == GlobalMotionType::Affine;
    for (size_t i = 0; i < matches.size(); ++i) {
        double const x = static_cast<double>(i % 8) * 32;
        size_t const row = i / 8;
        double const y = static_cast<double>(row) * 32;
        matches[i] = {
            .x = x,
            .y = y,
            .dx = 1.25 + ((x + (2 * y)) / 64),
            .dy = -2.5 + ((((affine ? 1 : -2) * x) + ((affine ? -2 : 1) * y)) / 64),
        };
        if (i % 5 == 1) {
            matches[i].dx = -32;
        }
    }
    auto const model = fit_global_motion(matches, type);
    CHECK(model.type == type);
    CHECK(model.params[0] == 81920);
    CHECK(model.params[1] == -163840);
    CHECK(model.params[2] == gm_params_one + 1024);
    CHECK(model.params[3] == 2048);
    CHECK(model.params[4] == (affine ? 1024 : -2048));
    CHECK(model.params[5] == gm_params_one + (affine ? -2048 : 1024));
    // Recentered symbols 20, 39, 32, 64 use 7, 9, 9, 11 bits.
    // AFFINE adds symbols 32 and 63, both with nine bits.
    CHECK(global_motion_bits(model) == (affine ? 56 : 38));
    CHECK(global_motion_bits({}) == 1);
    CHECK(global_motion_bits({.type = GlobalMotionType::RotZoom}) == 18);
    CHECK(global_motion_bits({.type = GlobalMotionType::Affine}) == 26);
}

// Three adjacent blocks share a reference with a global model. Section 7.22
// picks the temporal vectors from a different source in each block.
void save_mixed_motion() {
    ModeInfoGrid grid(4, 12);
    auto& block = grid.place(PlaneGroup::Luma, {.size = BlockSize::Block16x16});
    block.is_inter = true;
    block.inter_mode = PredictionMode::GlobalMv;
    block.ref_frame = {0, no_ref_frame};
    block.mv[0] = {.row = 2, .col = 2};
    FrameSetup frame;
    auto& model = frame.inter.global_motion.emplace().models[0];
    model.type = GlobalMotionType::RotZoom;
    model.params[2] += 2048;
    model.params[5] += 2048;

    auto& warped = grid.place(PlaneGroup::Luma, {.mi_col = 4, .size = block.size});
    warped.is_inter = true;
    warped.inter_mode = PredictionMode::WarpNewMv;
    warped.ref_frame = block.ref_frame;
    warped.mv[0] = {.row = -2, .col = -6};
    grid.record_motion({
        .mi_col = 4,
        .size = block.size,
        .mode = warped.inter_mode,
        .is_inter = true,
        .is_warp = true,
        .motion_mode = MotionMode::LocalWarp,
        .mv = warped.mv,
        .warp = rot_zoom_model(0, 0, warpedmodel_one - 2048, 0),
    });

    auto& compound = grid.place(PlaneGroup::Luma, {.mi_col = 8, .size = block.size});
    compound.is_inter = true;
    compound.inter_mode = PredictionMode::NearNearMv;
    compound.ref_frame = {0, 1};
    compound.wedge = refined_no_wedge;
    frame.order_hint = 10;
    frame.derived.order_hints = {9, 11};
    for (int row = 0; row < 4; row += 2) {
        for (int col = 8; col < 12; col += 2) {
            grid.refined_mv(row, col) = {Mv{.col = -8}, Mv{.col = 8}};
        }
    }

    SavedMotionField saved;
    saved.width8 = 6;
    saved.height8 = 2;
    saved.mvs.resize(12);
    save_block_motion(grid, frame, saved);
    CHECK(saved.at(0, 0).mv[0].row == 1);
    CHECK(saved.at(1, 1).mv[0].row == 3);
    CHECK(saved.at(1, 1).mv[1].col == 3);
    CHECK(saved.at(0, 2).mv[0].row == -1);
    CHECK(saved.at(1, 3).mv[0].row == -3);
    CHECK(saved.at(1, 3).mv[1].col == -7);
    CHECK(saved.at(0, 4).mv[0].col == -8);
    CHECK(saved.at(1, 5).mv[1].col == 8);
}

// A pan beyond the corner matcher's 24 pixel radius plus zoom or shear.
// The lookahead reference is second in display-order storage. Outliers
// represent a moving foreground and can never supply the model by themselves.
void lookahead_deformation(GlobalMotionType type) {
    constexpr int width = 256;
    constexpr int height = 192;
    constexpr int side = tpl_block_side;
    std::array<Sample, area(width, height)> src{};
    std::array<Sample, area(width, height)> ref{};
    uint32_t random = 17;
    for (auto& sample : ref) {
        random = (random * 1664525U) + 1013904223U;
        sample = static_cast<Sample>(random >> 22U);
    }
    bool const shear = type == GlobalMotionType::Affine;
    TplStats stats;
    stats.width = width;
    stats.height = height;
    stats.cols = width / side;
    stats.rows = height / side;
    stats.references = {22, 7};
    stats.analysed = true;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int const dx = 32 + ((shear ? y : x) / side);
            int const dy = shear ? 0 : y / side;
            int const u = std::min(x + dx, width - 1);
            int const v = std::min(y + dy, height - 1);
            src[area(width, y) + static_cast<size_t>(x)] =
                ref[area(width, v) + static_cast<size_t>(u)];
            if (x % side == 0 && y % side == 0) {
                bool const outside = x + dx + side > width || y + dy + side > height;
                bool const outlier = stats.blocks.size() % 7 == 0;
                stats.blocks.push_back({
                    .intra_cost = 300,
                    .inter_cost = outside ? 300U : 10U,
                    .mv =
                        {
                            .row = static_cast<int16_t>(dy),
                            .col = static_cast<int16_t>(outlier ? -80 : dx),
                        },
                    .reference = 1,
                });
            }
        }
    }
    ConstPlaneView const s(src.data(), width, width, height);
    ConstPlaneView const r(ref.data(), width, width, height);
    auto const ordinary = estimate_global_motion(s, r, 1024, 3);
    auto const estimate = [&](int64_t order, bool replace) {
        return estimate_global_motion(
            s,
            r,
            1024,
            3,
            {.lookahead = &stats, .display_order = order, .replace = replace}
        );
    };
    CHECK(estimate(22, true) == ordinary);
    CHECK(estimate(12, true) == ordinary);
    auto const model = estimate(7, true);
    CHECK(model != ordinary);
    CHECK(model.type == type);
    CHECK(model.params[0] == 63 * (gm_params_one / 2));
    CHECK(model.params[2] == gm_params_one + (shear ? 0 : gm_params_one / side));
    CHECK(model.params[3] == (shear ? gm_params_one / side : 0));
    CHECK(model.params[5] == model.params[2]);
    CHECK(estimate(7, false) == model);
    // The full-resolution reconstruction can veto even a well-supported fit.
    CHECK(
        estimate_global_motion(
            r,
            r,
            1024,
            3,
            {.lookahead = &stats, .display_order = 7, .replace = true}
        )
            .type
        == GlobalMotionType::Identity
    );
    stats.analysed = false;
    CHECK(estimate(7, true) == ordinary);
    stats.analysed = true;
    for (size_t i = 0; i < stats.blocks.size(); ++i) {
        if (i >= stats.blocks.size() / 2) {
            stats.blocks[i].reference = 0;
        }
    }
    CHECK(estimate(7, true) == ordinary);
}

void image_fit() {
    constexpr int width = 192;
    constexpr int height = 128;
    std::array<Sample, area(width, height)> src{};
    std::array<Sample, area(width, height)> ref{};
    uint32_t state = 17;
    for (auto& sample : ref) {
        state = (state * 1664525U) + 1013904223U;
        sample = static_cast<Sample>(state >> 22U);
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int const u = x * 63;
            int const v = y * 63;
            auto const i = area(width, v / 64) + static_cast<size_t>(u / 64);
            int const a = (ref[i] * (64 - (u % 64))) + (ref[i + 1] * (u % 64));
            int const b = (ref[i + width] * (64 - (u % 64))) + (ref[i + width + 1] * (u % 64));
            src[area(width, y) + static_cast<size_t>(x)] =
                static_cast<Sample>(((a * (64 - (v % 64))) + (b * (v % 64)) + 2048) / 4096);
        }
    }
    ConstPlaneView const s(src.data(), width, width, height);
    ConstPlaneView const r(ref.data(), width, width, height);
    CHECK(estimate_global_motion(s, r, 1024, 3).type != GlobalMotionType::Identity);
    CHECK(estimate_global_motion(r, r, 1024, 3).type == GlobalMotionType::Identity);
}
} // namespace

int main() {
    fit_with_outliers(GlobalMotionType::RotZoom);
    fit_with_outliers(GlobalMotionType::Affine);
    lookahead_deformation(GlobalMotionType::RotZoom);
    lookahead_deformation(GlobalMotionType::Affine);
    save_mixed_motion();
    image_fit();
    return check_result();
}
