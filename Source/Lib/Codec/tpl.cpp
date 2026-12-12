#include "Codec/tpl.hpp"

#include "Codec/adaptive_quantization.hpp"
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
    constexpr size_t strip_size = 8U * static_cast<size_t>(tpl_block_side);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<Residual, strip_size> strip;
    uint32_t sum = 0;
    for (int y = 0; y < source.height; y += 8) {
        ResidualView const residual(strip.data(), source.width, source.width, 8);
        kernels.compute_residual(
            source.subview(0, y, source.width, 8),
            prediction.subview(0, y, source.width, 8),
            residual
        );
        sum += static_cast<uint32_t>(kernels.hadamard_satd(residual));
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

[[nodiscard]] int floor_div(int const value, int const divisor) {
    int const quotient = value / divisor;
    return (value % divisor != 0 && value < 0) ? quotient - 1 : quotient;
}

// Adds `flow` to the blocks of `stats`' layout that `moved`, a block moved by its vector,
// covers, each by the share of `moved` it covers; what falls outside the picture is lost.
void spread(
    TplStats const& layout,
    PlaneRect const moved,
    int64_t const flow,
    std::span<int64_t> const to
) {
    int64_t const whole = int64_t{moved.width} * moved.height;
    int const col_end = floor_div(moved.x + moved.width - 1, tpl_block_side);
    int const row_end = floor_div(moved.y + moved.height - 1, tpl_block_side);
    for (int row = std::max(floor_div(moved.y, tpl_block_side), 0);
         row <= std::min(row_end, layout.rows - 1);
         ++row) {
        int const top = std::max(moved.y, row * tpl_block_side);
        int const bottom =
            std::min({moved.y + moved.height, (row + 1) * tpl_block_side, layout.height});
        for (int col = std::max(floor_div(moved.x, tpl_block_side), 0);
             col <= std::min(col_end, layout.cols - 1);
             ++col) {
            int const left = std::max(moved.x, col * tpl_block_side);
            int const right =
                std::min({moved.x + moved.width, (col + 1) * tpl_block_side, layout.width});
            if (right > left && bottom > top) {
                to[(static_cast<size_t>(row) * static_cast<size_t>(layout.cols))
                   + static_cast<size_t>(col)] +=
                    flow * (int64_t{right - left} * (bottom - top)) / whole;
            }
        }
    }
}

[[nodiscard]] int64_t floor_sqrt(int64_t const value) {
    int64_t root = 0;
    for (int64_t bit = int64_t{1} << 30; bit > 0; bit >>= 1) {
        int64_t const candidate = root + bit;
        if (candidate * candidate <= value) {
            root = candidate;
        }
    }
    return root;
}

// The quantizer index in [1, MaxQ] whose AC step is nearest `step_q8`, a step in 1/256; of
// two equally near, the one nearer `from`.
[[nodiscard]] int qindex_of_step(int64_t const step_q8, int const from, BitDepth const depth) {
    int best = from;
    int64_t best_error = INT64_MAX;
    for (int distance = 0; distance <= max_qindex(depth); ++distance) {
        for (int const qindex : {from - distance, from + distance}) {
            if (qindex < 1 || qindex > max_qindex(depth)) {
                continue;
            }
            int64_t const error =
                std::abs((int64_t{ac_quant(qindex, 0, 0, depth)} * 256) - step_q8);
            if (error < best_error) {
                best = qindex;
                best_error = error;
            }
        }
    }
    return best;
}

// r = sum(intra) / sum(intra + inherited) in 1/65536, at least 1.
[[nodiscard]] int retained_q16(int64_t const intra, int64_t const dependent) {
    if (dependent <= 0) {
        return 65536;
    }
    return static_cast<int>(std::clamp<int64_t>((intra * 65536) / dependent, 1, 65536));
}

// The multiple of the delta q step nearest `wanted` within +-tpl_max_delta_q, halves away from
// zero.
[[nodiscard]] int8_t rounded_delta_q(int const wanted) {
    int const offset = std::clamp(wanted, -tpl_max_delta_q, tpl_max_delta_q);
    int const half = tpl_delta_q_step / 2;
    int const steps = (std::abs(offset) + half) / tpl_delta_q_step;
    return static_cast<int8_t>((offset >= 0 ? steps : -steps) * tpl_delta_q_step);
}

} // namespace

void propagate_tpl(
    std::span<TplWindowPicture const> const window,
    std::vector<int64_t>& workspace,
    std::vector<int64_t>& inherited,
    bool damp
) {
    TplStats const& layout = *window[0].stats;
    size_t const count = layout.blocks.size();
    inherited.assign(count, 0);
    workspace.assign((window.size() - 1) * count, 0);
    // The costs of picture i of the window.
    auto const costs = [&](size_t const i) {
        return i == 0 ? std::span<int64_t>(inherited)
                      : std::span<int64_t>(workspace).subspan((i - 1) * count, count);
    };
    for (size_t i = window.size() - 1; i > 0; --i) {
        TplStats const& stats = *window[i].stats;
        NY_ASSERT(stats.blocks.size() == count);
        std::span<int64_t const> const own = costs(i);
        // Where each reference sits in the window: before the picture, in decode order.
        std::array<std::span<int64_t>, max_tpl_references> targets{};
        bool any = false;
        for (size_t r = 0; r < stats.references.size(); ++r) {
            for (size_t j = 0; j < i; ++j) {
                if (window[j].display_order == stats.references[r]) {
                    targets[r] = costs(j);
                    any = true;
                }
            }
        }
        if (!any) {
            continue;
        }
        for (int row = 0; row < stats.rows; ++row) {
            for (int col = 0; col < stats.cols; ++col) {
                size_t const index = (static_cast<size_t>(row) * static_cast<size_t>(stats.cols))
                                     + static_cast<size_t>(col);
                TplBlock const& block = stats.blocks[index];
                if (block.reference < 0 || targets[static_cast<size_t>(block.reference)].empty()) {
                    continue;
                }
                // The share of the block that inter prediction removes, in 1/65536.
                int64_t const share =
                    (int64_t{block.intra_cost - block.inter_cost} * 65536) / block.intra_cost;
                int64_t const indirect = damp ? own[index] / 2 : own[index];
                int64_t const flow = ((int64_t{block.intra_cost} + indirect) * share) >> 16;
                if (flow == 0) {
                    continue;
                }
                int const x = col * tpl_block_side;
                int const y = row * tpl_block_side;
                spread(
                    layout,
                    {
                        .x = x + block.mv.col,
                        .y = y + block.mv.row,
                        .width = std::min(tpl_block_side, stats.width - x),
                        .height = std::min(tpl_block_side, stats.height - y),
                    },
                    flow,
                    targets[static_cast<size_t>(block.reference)]
                );
            }
        }
    }
}

std::optional<int> tpl_retained_q16(TplStats const& stats) {
    if (stats.inherited.empty()) {
        return std::nullopt;
    }
    int64_t intra = 0;
    int64_t dependent = 0;
    for (size_t i = 0; i < stats.blocks.size(); ++i) {
        intra += stats.blocks[i].intra_cost;
        dependent += stats.blocks[i].intra_cost + stats.inherited[i];
    }
    return retained_q16(intra, dependent);
}

int tpl_picture_offset(int const retained, int const leaf_qindex, BitDepth const depth) {
    int64_t const step_q8 = int64_t{ac_quant(leaf_qindex, 0, 0, depth)} * floor_sqrt(retained);
    return qindex_of_step(step_q8, leaf_qindex, depth) - leaf_qindex;
}

void tpl_superblock_priors(
    SequenceControl const& sequence,
    PictureControl& picture,
    std::vector<SuperblockCell>& priors
) {
    priors.clear();
    TplStats& stats = picture.tpl;
    bool const bounded = sequence.lookahead_tools.tpl_bounded;
    auto const& inherited = bounded ? stats.damped : stats.inherited;
    if (picture.temporal_layer != 0 || inherited.empty()
        || !(bounded || sequence.lookahead_tools.tpl_superblocks)
        || (bounded && !sequence.lookahead_tools.delta_q)) {
        return;
    }
    // A common scale cancels when centring the bounded offsets. Use the same
    // picture anchor as ordinary TPL to preserve the step-to-qindex conversion.
    auto const picture_retained = tpl_retained_q16(stats);
    if (!picture_retained) {
        return;
    }
    priors.resize(static_cast<size_t>(sequence.superblock_count()));
    int const sb_blocks = (sequence.superblock_size_mi * 4) / tpl_block_side;
    bool const delta_q = sequence.lookahead_tools.delta_q;
    int64_t const step = ac_quant(picture.qindex, 0, 0, sequence.bit_depth);
    for (int sb_row = 0; sb_row < sequence.sb_rows; ++sb_row) {
        for (int sb_col = 0; sb_col < sequence.sb_cols; ++sb_col) {
            int64_t intra = 0;
            int64_t dependent = 0;
            int error = 0;
            int blocks = 0;
            int const row_end = std::min((sb_row + 1) * sb_blocks, stats.rows);
            int const col_end = std::min((sb_col + 1) * sb_blocks, stats.cols);
            for (int row = sb_row * sb_blocks; row < row_end; ++row) {
                for (int col = sb_col * sb_blocks; col < col_end; ++col) {
                    size_t const index =
                        (static_cast<size_t>(row) * static_cast<size_t>(stats.cols))
                        + static_cast<size_t>(col);
                    intra += stats.blocks[index].intra_cost;
                    dependent += stats.blocks[index].intra_cost + inherited[index];
                    if (bounded) {
                        error += stats.filter_error[index];
                        ++blocks;
                    }
                }
            }
            // r_sb / r in 1/65536, within 1/16 and 16.
            int64_t const ratio = std::clamp<int64_t>(
                (int64_t{retained_q16(intra, dependent)} * 65536) / *picture_retained,
                65536 / 16,
                int64_t{65536} * 16
            );
            auto const sb = static_cast<size_t>(sequence.superblock_index(sb_row, sb_col));
            SuperblockCell& cell = priors[sb];
            if (bounded) {
                // In 8-bit MSE units, close to the filter's two rejection thresholds.
                // A missing match gives no confidence in the motion credit.
                int const mse = error / blocks;
                uint8_t const outer = mse < 75 ? 4 : 0;
                stats.sb_limits[sb] = mse < 30 ? 8 : outer;
            }
            if (delta_q) {
                // The fourth root of the ratio, in 1/256.
                int64_t const scale = floor_sqrt(floor_sqrt(ratio) << 8);
                int const target = qindex_of_step(step * scale, picture.qindex, sequence.bit_depth);
                int const offset = target - picture.qindex;
                cell.qindex_offset = bounded ? static_cast<int8_t>(std::clamp(offset, -32, 32))
                                             : rounded_delta_q(offset);
            } else {
                // libaom keeps the scaled lambda within half and one and a half times its own.
                cell.lambda_scale_q4 =
                    static_cast<uint8_t>(std::clamp<int64_t>((ratio * 16) >> 16, 8, 24));
            }
        }
    }
    if (bounded) {
        int const headroom =
            std::min(picture.qindex - 1, max_qindex(sequence.bit_depth) - picture.qindex);
        balance_offsets(priors, headroom, std::span{stats.sb_limits}.first(priors.size()));
    }
}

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
    if (tpl_enabled(sequence)) {
        stats.blocks.resize(tpl_block_count(sequence));
        stats.inherited.reserve(stats.blocks.size());
        if (sequence.lookahead_tools.tpl_bounded) {
            stats.damped.reserve(stats.blocks.size());
            stats.filter_error.resize(stats.blocks.size(), 255);
            stats.sb_limits.resize(static_cast<size_t>(sequence.superblock_count()));
        }
    }
    return stats;
}

size_t tpl_block_count(SequenceControl const& sequence) {
    auto const blocks = [](int const samples) {
        return static_cast<size_t>((samples + tpl_block_side - 1) / tpl_block_side);
    };
    return blocks(sequence.mi_cols * 4) * blocks(sequence.mi_rows * 4);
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
                        out.reference = static_cast<int16_t>(reference.ref);
                        out.mv = {
                            .row = static_cast<int16_t>(mv.row),
                            .col = static_cast<int16_t>(mv.col),
                        };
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
