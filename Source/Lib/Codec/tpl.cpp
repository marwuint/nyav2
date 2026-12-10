#include "Codec/tpl.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Intra/intra_predictors.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <utility>

// Shifts here work on non-negative costs, sizes and fixed-point ratios, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

constexpr size_t block_samples = static_cast<size_t>(tpl_block_side) * tpl_block_side;

// The SATD of `source` - `prediction` in 8x8 Hadamard transforms; both are whole 8x8 cells.
[[nodiscard]] uint32_t block_hadamard_cost(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    KernelTable const& kernels
) {
    std::array<Residual, 64> residual{};
    std::array<Coeff, 64> transformed{};
    uint32_t sum = 0;
    for (int y = 0; y < source.height; y += 8) {
        for (int x = 0; x < source.width; x += 8) {
            for (int r = 0; r < 8; ++r) {
                std::span<Sample const> const from =
                    source.row(y + r).subspan(static_cast<size_t>(x), 8);
                std::span<Sample const> const predicted =
                    prediction.row(y + r).subspan(static_cast<size_t>(x), 8);
                for (size_t c = 0; c < 8; ++c) {
                    residual[(static_cast<size_t>(r) * 8) + c] =
                        static_cast<Residual>(from[c] - predicted[c]);
                }
            }
            kernels.hadamard_8x8(ConstResidualView(residual.data(), 8, 8, 8), transformed);
            sum += static_cast<uint32_t>(kernels.satd(transformed));
        }
    }
    return sum;
}

// The least SATD of the intra predictors the block's source neighbours allow: DC, vertical,
// horizontal, Paeth and smooth inside the picture, fewer along its top and left edges.
[[nodiscard]] uint32_t intra_cost(
    ConstPlaneView const plane,
    PlaneRect const block,
    BitDepth const depth,
    KernelTable const& kernels
) {
    // Edges of twice the block's side, replicated past the coded area, after the corner.
    std::array<Sample, 1 + (2 * tpl_block_side)> above_samples{};
    std::array<Sample, 1 + (2 * tpl_block_side)> left_samples{};
    bool const has_above = block.y > 0;
    bool const has_left = block.x > 0;
    if (has_above || has_left) {
        Sample const corner =
            plane.row(std::max(block.y - 1, 0))[static_cast<size_t>(std::max(block.x - 1, 0))];
        above_samples[0] = corner;
        left_samples[0] = corner;
    }
    if (has_above) {
        std::span<Sample const> const row = plane.row(block.y - 1);
        for (int i = 0; i < 2 * block.width; ++i) {
            int const column = std::min(block.x + i, plane.width - 1);
            above_samples[static_cast<size_t>(i) + 1] = row[static_cast<size_t>(column)];
        }
    }
    if (has_left) {
        int const column = block.x - 1;
        for (int i = 0; i < 2 * block.height; ++i) {
            left_samples[static_cast<size_t>(i) + 1] =
                plane.row(std::min(block.y + i, plane.height - 1))[static_cast<size_t>(column)];
        }
    }
    ConstIntraEdge const above = has_above
                                     ? ConstIntraEdge(
                                           std::span<Sample const>(above_samples)
                                               .first((2 * static_cast<size_t>(block.width)) + 1),
                                           1
                                       )
                                     : ConstIntraEdge();
    ConstIntraEdge const left = has_left
                                    ? ConstIntraEdge(
                                          std::span<Sample const>(left_samples)
                                              .first((2 * static_cast<size_t>(block.height)) + 1),
                                          1
                                      )
                                    : ConstIntraEdge();

    static constexpr std::array inside{
        IntraPredictor::Dc,
        IntraPredictor::V,
        IntraPredictor::H,
        IntraPredictor::Paeth,
        IntraPredictor::Smooth,
    };
    static constexpr std::array top{IntraPredictor::DcTop, IntraPredictor::V};
    static constexpr std::array side{IntraPredictor::DcLeft, IntraPredictor::H};
    static constexpr std::array corner{IntraPredictor::Dc128};
    std::span<IntraPredictor const> predictors = corner;
    if (has_above && has_left) {
        predictors = inside;
    } else if (has_above) {
        predictors = top;
    } else if (has_left) {
        predictors = side;
    }

    ConstPlaneView const source = plane.subview(block.x, block.y, block.width, block.height);
    std::array<Sample, block_samples> predicted{};
    PlaneView const prediction(predicted.data(), tpl_block_side, block.width, block.height);
    uint32_t best = UINT32_MAX;
    for (IntraPredictor const predictor : predictors) {
        kernels.intra_predictor(predictor)(prediction, above, left, depth);
        best = std::min(best, block_hadamard_cost(source, prediction, kernels));
    }
    return std::max<uint32_t>(best, 1);
}

// The motion search of the analysis: one kept vector per level and a small window around it,
// as the fastest presets search.
[[nodiscard]] MotionEstimationPlan tpl_motion_plan(int const levels) {
    return motion_estimation_plan(
        {
            .motion_search_level = 1,
            .motion_search_radius = 4,
            .inter_reference_count = max_tpl_references,
        },
        levels
    );
}

} // namespace

bool tpl_enabled(SequenceControl const& sequence) {
    return sequence.lookahead_tools.tpl && sequence.lookahead > 0
           && sequence.structure.key_interval != 1;
}

TplStats tpl_layout(SequenceControl const& sequence) {
    TplStats stats;
    stats.width = sequence.mi_cols * 4;
    stats.height = sequence.mi_rows * 4;
    stats.cols = (stats.width + tpl_block_side - 1) / tpl_block_side;
    stats.rows = (stats.height + tpl_block_side - 1) / tpl_block_side;
    stats.blocks.resize(static_cast<size_t>(stats.cols) * static_cast<size_t>(stats.rows));
    return stats;
}

int tpl_strip_count(SequenceControl const& sequence) {
    return ((sequence.mi_rows * 4) + tpl_strip_side - 1) / tpl_strip_side;
}

void analyse_tpl_strip(
    SequenceControl const& sequence,
    PictureControl& picture,
    int const strip,
    SuperblockMotion& motion
) {
    KernelTable const& kernels = *sequence.kernels;
    MotionSearchKernels const search_kernels = motion_kernels(kernels);
    Picture const& own = picture.source;
    ConstPlaneView const plane = own.coded_plane(0);
    TplStats& stats = picture.tpl;

    std::inplace_vector<MotionReference, max_tpl_references> references;
    for (size_t i = 0; i < picture.lookahead_sources.size(); ++i) {
        PictureControl const& reference = *picture.lookahead_sources[i].picture;
        // The window rule keeps the reference held; a recycled one would show another picture.
        NY_ASSERT(reference.display_order == picture.lookahead_sources[i].display_order);
        SearchPlane const reference_plane = search_plane(reference.source, 0);
        references.push_back({
            .ref = static_cast<int>(i),
            .plane = reference_plane,
            .pyramid = reference.source_pyramid.planes(reference_plane),
        });
    }
    std::inplace_vector<SearchPlane, max_pyramid_levels> const source_planes =
        picture.source_pyramid.planes(search_plane(own, 0));
    MotionEstimationPlan const plan = tpl_motion_plan(picture.source_pyramid.levels());

    int const top = strip * tpl_strip_side;
    int const height = std::min(tpl_strip_side, plane.height - top);
    for (int left = 0; left < plane.width; left += motion_area_side) {
        PlaneRect const area{
            .x = left,
            .y = top,
            .width = std::min(motion_area_side, plane.width - left),
            .height = height,
        };
        if (!references.empty()) {
            motion.estimate(area, plane, source_planes, references, plan, search_kernels);
        }
        for (int y = area.y; y < area.y + area.height; y += tpl_block_side) {
            for (int x = area.x; x < area.x + area.width; x += tpl_block_side) {
                PlaneRect const block{
                    .x = x,
                    .y = y,
                    .width = std::min(tpl_block_side, plane.width - x),
                    .height = std::min(tpl_block_side, plane.height - y),
                };
                TplBlock out;
                out.intra_cost = intra_cost(plane, block, sequence.bit_depth, kernels);
                out.inter_cost = out.intra_cost;
                ConstPlaneView const source = plane.subview(x, y, block.width, block.height);
                for (MotionReference const& reference : references) {
                    std::optional<MotionEstimate> const found =
                        motion.find(reference.ref, x, y, block.width, block.height);
                    if (!found) {
                        continue;
                    }
                    FullpelMv const mv = found->match.mv;
                    ConstPlaneView const predicted = reference.plane.padded.subview(
                        reference.plane.border_x + x + mv.col,
                        reference.plane.border_y + y + mv.row,
                        block.width,
                        block.height
                    );
                    uint32_t const cost = block_hadamard_cost(source, predicted, kernels);
                    if (cost < out.inter_cost) {
                        out.inter_cost = cost;
                        out.reference = reference.ref;
                        out.mv = mv;
                    }
                }
                int const row = y / tpl_block_side;
                int const col = x / tpl_block_side;
                stats.blocks
                    [(static_cast<size_t>(row) * static_cast<size_t>(stats.cols))
                     + static_cast<size_t>(col)] = out;
            }
        }
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
