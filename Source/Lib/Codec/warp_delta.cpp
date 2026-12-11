#include "Codec/warp_delta.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace nyav2 {

// With translation pinned at the block centre, solve the two or four remaining
// normal equations for the change in the warp. The Sobel filters have gain 8
// on a unit ramp. A signalled step displaces a sample by 1/64 of its distance
// from the centre. Sample every other pixel in large blocks.
WarpDelta gradient_warp_delta(ConstPlaneView src, ConstPlaneView prediction, WarpDelta initial) {
    std::array<std::array<double, 5>, 4> a{};
    size_t const n = initial.index == 0 ? 2 : 4;
    int const step = src.width * src.height >= 1024 ? 2 : 1;
    for (int y = 1; y < src.height - 1; y += step) {
        auto const top = prediction.row(y - 1);
        auto const mid = prediction.row(y);
        auto const bottom = prediction.row(y + 1);
        auto const samples = src.row(y);
        double const dy = y - (src.height / 2.0) + 1;
        for (int x = 1; x < src.width - 1; x += step) {
            auto const i = static_cast<size_t>(x);
            double const gx = (top[i + 1] - top[i - 1]) + (2 * (mid[i + 1] - mid[i - 1]))
                              + (bottom[i + 1] - bottom[i - 1]);
            double const gy = (bottom[i - 1] - top[i - 1]) + (2 * (bottom[i] - top[i]))
                              + (bottom[i + 1] - top[i + 1]);
            double const dx = x - (src.width / 2.0) + 1;
            std::array<double, 4> d{gx * dx, gx * dy, gy * dx, gy * dy};
            if (n == 2) {
                d[0] += d[3];
                d[1] -= d[2];
            }
            double const error = (samples[i] - mid[i]) * 512;
            for (size_t j = 0; j < n; ++j) {
                for (size_t k = 0; k < n; ++k) {
                    a[j][k] += d[j] * d[k];
                }
                a[j][n] += d[j] * error;
            }
        }
    }
    // Reject singular fits rather than coding an arbitrary step on a flat patch.
    for (size_t i = 0; i < n; ++i) {
        double const pivot = a[i][i];
        if (pivot < 1.0) {
            return initial;
        }
        for (size_t j = i; j <= n; ++j) {
            a[i][j] /= pivot;
        }
        for (size_t k = 0; k < n; ++k) {
            if (k == i) {
                continue;
            }
            double const factor = a[k][i];
            for (size_t j = i; j <= n; ++j) {
                a[k][j] -= factor * a[i][j];
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        initial.steps[i] =
            static_cast<int>(std::round(std::clamp(initial.steps[i] + a[i][n], -14.0, 14.0)));
    }
    return initial;
}

// AV2 spec 5.20.7.7, read_warp_delta.
WarpModel delta_warp_model(WarpBlock block, Mv mv, WarpModel base, WarpDelta delta) {
    for (size_t i = 0; i < 4; ++i) {
        base.params[i + 2] += delta.steps[i] * 1024;
    }
    if (delta.index == 0) {
        base.params[4] = -base.params[3];
        base.params[5] = base.params[2];
    }
    return set_warp_translation(reduce_warp_model(base), block, mv);
}

// AV2 spec 7.13.3.24. Extend the stack predictor across the shared edge,
// falling back to the first point in the context scan for a distant predictor.
std::optional<WarpModel> extended_model(
    MvPredBlock const& target,
    MvPredFrame const& frame,
    MvRefGrid const& grid,
    WarpContext const& context,
    MvCandidate const& candidate,
    Mv mv
) {
    if (!context.found[0]) {
        return std::nullopt;
    }
    bool const adjacent = candidate.row_offset == -1 || candidate.col_offset == -1;
    int const dr = adjacent ? candidate.row_offset : context.row_offset;
    int const dc = adjacent ? candidate.col_offset : context.col_offset;
    int const row = target.mi_row + dr;
    int const col = target.mi_col + dc;
    auto const& tile = target.tile;
    if (row < tile.row_start || col < tile.col_start || row >= tile.row_end
        || col >= tile.col_end) {
        return std::nullopt;
    }
    auto const* n = grid.block_at(row, col);
    RefFrame const ref = target.ref_frame[0];
    if ((n == nullptr) || !std::ranges::contains(n->ref_frame, ref)) {
        return std::nullopt;
    }
    WarpModel base;
    if (n->is_warp) {
        base = n->warp;
    } else if (
        (n->mode == PredictionMode::GlobalMv || n->mode == PredictionMode::GlobalGlobalMv)
        && std::min(block_width(n->size), block_height(n->size)) >= 8
        && frame.gm_type[ref_index(ref)] != WarpModelType::Identity
    ) {
        base = frame.gm_params[ref_index(ref)];
    } else {
        Mv const vector = n->mv[n->ref_frame[0] == ref ? 0U : 1U];
        base.params[0] = vector.col * 8192;
        base.params[1] = vector.row * 8192;
    }
    return extend_warp_model(
        base,
        dr == -1 && dc >= 0,
        {.mi_row = target.mi_row, .mi_col = target.mi_col, .size = target.size},
        mv
    );
}
} // namespace nyav2
