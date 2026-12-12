#include "Codec/tip_field.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace nyav2 {
namespace {

constexpr int tip_unit_side = 8; // get_tmvp_shift() is 3 with ProjStep 1.
constexpr std::array<Mv, 4>
    tip_directions{Mv{.row = -1}, Mv{.col = -1}, Mv{.row = 1}, Mv{.col = 1}};

void fill_unit(MotionField& field, int row, int col) {
    auto const height = std::min(tip_unit_side, field.height8 - row);
    auto const width = std::min(tip_unit_side, field.width8 - col);
    auto const sample = [&](int y, int x) -> MotionFieldSample& {
        return field.samples
            [(static_cast<size_t>(row + y) * static_cast<size_t>(field.width8))
             + static_cast<size_t>(col + x)];
    };
    auto const neighbours = [&](int y, int x, auto const& visit) {
        for (auto const d : tip_directions) {
            int const r = y + d.row;
            int const c = x + d.col;
            if (r >= 0 && r < height && c >= 0 && c < width) {
                visit(sample(r, c));
            }
        }
    };
    // Filling propagates in raster order. The averaging pass reads the filled
    // field throughout, so keep its results separate until the unit is complete.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto const src = sample(y, x);
            if (src.valid) {
                neighbours(y, x, [&](MotionFieldSample& dst) {
                    if (!dst.valid) {
                        dst = src;
                    }
                });
            }
        }
    }
    std::array<MotionFieldSample, size_t{tip_unit_side} * tip_unit_side> smoothed{};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            Mv sum{};
            size_t count = 0;
            auto const add = [&](MotionFieldSample const& s) {
                if (s.valid) {
                    sum.row += s.mv.row;
                    sum.col += s.mv.col;
                    ++count;
                }
            };
            add(sample(y, x));
            neighbours(y, x, add);
            constexpr std::array weight{0, 65536, 32768, 21845, 16384, 13107};
            auto const average = [&](int v) {
                int const mag = ((std::abs(v) * weight[count]) + 32768) / 65536;
                return v < 0 ? -mag : mag;
            };
            smoothed[(static_cast<size_t>(y) * tip_unit_side) + static_cast<size_t>(x)] = {
                .valid = count != 0,
                .offset = sample(y, x).offset,
                .mv = {.row = average(sum.row), .col = average(sum.col)},
            };
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            sample(y, x) =
                smoothed[(static_cast<size_t>(y) * tip_unit_side) + static_cast<size_t>(x)];
        }
    }
}

} // namespace

void setup_tip_field(MotionField& field, int offset, bool fill) {
    for (auto& sample : field.samples) {
        if (sample.valid) {
            auto const scaled = get_mv_projection(sample.mv, offset, sample.offset);
            constexpr int limit = 2047; // REFMVS_LIMIT
            sample.mv = {
                .row = std::clamp(scaled.row, -limit, limit),
                .col = std::clamp(scaled.col, -limit, limit),
            };
        }
        sample.offset = static_cast<int8_t>(offset);
    }
    if (fill) {
        for (int row = 0; row < field.height8; row += tip_unit_side) {
            for (int col = 0; col < field.width8; col += tip_unit_side) {
                fill_unit(field, row, col);
            }
        }
    }
}

// AV2 spec 7.22, get_tip_cand with the subblock origin already aligned.
std::array<Mv, 2> tip_vectors(
    MvPredFrame const& frame,
    MotionField const& field,
    int y8,
    int x8,
    Mv base
) {
    auto const& sample = field.at(y8, x8);
    auto const project = [&](RefFrame ref) {
        int const distance = relative_dist(frame.order_hint, frame.order_hints[ref_index(ref)]);
        auto const mv = sample.valid ? get_mv_projection(sample.mv, distance, sample.offset) : Mv{};
        return Mv{
            .row = std::clamp(mv.row + base.row, mv_low + 1, mv_upp - 1),
            .col = std::clamp(mv.col + base.col, mv_low + 1, mv_upp - 1),
        };
    };
    return {project(frame.closest_past), project(frame.closest_future)};
}

} // namespace nyav2
