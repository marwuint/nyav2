#include "Codec/temporal_filter.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/speed_features.hpp"
#include "Inter/convolve.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <inplace_vector>
#include <optional>
#include <vector>

// Shifts here work on non-negative sample differences, sizes and subsampling, where the
// signed operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

constexpr int sub_block_side = 16;
constexpr size_t area_samples = static_cast<size_t>(motion_area_side) * motion_area_side;
// libvpx's block SSE thresholds of the weights 2 and 1, for a 16x16 block at 8 bits.
constexpr int64_t low_error = 10000;
constexpr int64_t high_error = 20000;
// The weight of the picture's own samples: 16 times the best block weight.
constexpr uint32_t centre_weight = 32;

[[nodiscard]] size_t raster(int const row, int const col, int const width) {
    return (static_cast<size_t>(row) * static_cast<size_t>(width)) + static_cast<size_t>(col);
}

// The per-sample sums of one plane of one 64x64 luma area.
struct Accumulator {
    std::vector<uint32_t> count = std::vector<uint32_t>(area_samples);
    std::vector<uint64_t> total = std::vector<uint64_t>(area_samples);
    int width = 0;
    int height = 0;

    // Starts the area over with its own samples, `own`.
    void start(ConstPlaneView const own) {
        width = own.width;
        height = own.height;
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                count[raster(r, c, width)] = centre_weight;
                total[raster(r, c, width)] =
                    uint64_t{centre_weight} * own.row(r)[static_cast<size_t>(c)];
            }
        }
    }

    // Adds `predicted`, the moved block of a neighbour at (x, y) of the area, with libvpx's
    // per-sample weights against `centre`.
    void add(
        ConstPlaneView const centre,
        ConstPlaneView const predicted,
        int const x,
        int const y,
        int const block_weight,
        int const strength
    ) {
        int const block_width = centre.width;
        int const block_height = centre.height;
        std::array<int32_t, static_cast<size_t>(sub_block_side) * sub_block_side> squares{};
        for (int r = 0; r < block_height; ++r) {
            for (int c = 0; c < block_width; ++c) {
                int32_t const diff =
                    static_cast<int32_t>(centre.row(r)[static_cast<size_t>(c)])
                    - static_cast<int32_t>(predicted.row(r)[static_cast<size_t>(c)]);
                squares[raster(r, c, block_width)] = diff * diff;
            }
        }
        int const rounding = strength > 0 ? 1 << (strength - 1) : 0;
        for (int r = 0; r < block_height; ++r) {
            for (int c = 0; c < block_width; ++c) {
                int64_t window = 0;
                int samples = 0;
                for (int dr = std::max(r - 1, 0); dr <= std::min(r + 1, block_height - 1); ++dr) {
                    for (int dc = std::max(c - 1, 0); dc <= std::min(c + 1, block_width - 1);
                         ++dc) {
                        window += squares[raster(dr, dc, block_width)];
                        ++samples;
                    }
                }
                int64_t const modifier =
                    std::min<int64_t>(((window * 3 / samples) + rounding) >> strength, 16);
                auto const weight = static_cast<uint32_t>((16 - modifier) * block_weight);
                size_t const at = raster(y + r, x + c, width);
                count[at] += weight;
                total[at] += uint64_t{weight} * predicted.row(r)[static_cast<size_t>(c)];
            }
        }
    }

    // Writes the weighted means into `target`, the area of the filtered plane.
    void finish(PlaneView const target) const {
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                size_t const at = raster(r, c, width);
                target.row(r)[static_cast<size_t>(c)] =
                    static_cast<Sample>((total[at] + (count[at] / 2)) / count[at]);
            }
        }
    }
};

// libvpx's weight of a moved block from its SSE, normalised to a 16x16 block at 8 bits.
[[nodiscard]] int block_weight(int64_t const error) {
    if (error < low_error) {
        return 2;
    }
    return error < high_error ? 1 : 0;
}

// libaom's noise bands: below 0.75, 1.75 and 4 samples; nothing without an estimate.
[[nodiscard]] int noise_adjustment(int const noise_q8) {
    if (noise_q8 < 0) {
        return 0;
    }
    if (noise_q8 < 192) {
        return -2;
    }
    if (noise_q8 < 448) {
        return -1;
    }
    return noise_q8 < 1024 ? 0 : 1;
}

// The motion search of the filter: the analysis's (Codec/tpl.cpp).
[[nodiscard]] MotionEstimationPlan filter_motion_plan(int const levels) {
    return motion_estimation_plan(
        {
            .motion_search_level = 1,
            .motion_search_radius = 4,
            .inter_reference_count = refs_per_frame,
        },
        levels
    );
}

// The neighbours as references of the motion search, in the order of `filter_neighbours`.
[[nodiscard]] std::inplace_vector<MotionReference, max_filter_neighbours> neighbour_references(
    PictureControl const& picture
) {
    std::inplace_vector<MotionReference, max_filter_neighbours> references;
    for (size_t i = 0; i < picture.filter_neighbours.size(); ++i) {
        PictureControl const& neighbour = *picture.filter_neighbours[i].picture;
        NY_ASSERT(neighbour.display_order == picture.filter_neighbours[i].display_order);
        SearchPlane const plane = search_plane(neighbour.source, 0);
        references.push_back({
            .ref = static_cast<int>(i),
            .plane = plane,
            .pyramid = neighbour.source_pyramid.planes(plane),
        });
    }
    return references;
}

} // namespace

bool temporal_filter_enabled(SequenceControl const& sequence) {
    return sequence.lookahead_tools.temporal_filter && sequence.lookahead > 0
           && sequence.structure.key_interval != 1;
}

int filter_strip_count(SequenceControl const& sequence) {
    return ((sequence.mi_rows * 4) + filter_strip_side - 1) / filter_strip_side;
}

int estimate_noise_q8(ConstPlaneView const luma, BitDepth const depth) {
    int const shift = bit_count(depth) - 8;
    // libaom's edge threshold, at 8 bits.
    constexpr int edge = 50;
    int64_t total = 0;
    int64_t count = 0;
    for (int y = 1; y + 1 < luma.height; ++y) {
        std::span<Sample const> const above = luma.row(y - 1);
        std::span<Sample const> const row = luma.row(y);
        std::span<Sample const> const below = luma.row(y + 1);
        for (int x = 1; x + 1 < luma.width; ++x) {
            auto const at = [&](std::span<Sample const> line, int dx) {
                int const column = x + dx;
                return static_cast<int>(line[static_cast<size_t>(column)]);
            };
            int const gx = (at(above, 1) - at(above, -1)) + (2 * (at(row, 1) - at(row, -1)))
                           + (at(below, 1) - at(below, -1));
            int const gy = (at(below, -1) - at(above, -1)) + (2 * (at(below, 0) - at(above, 0)))
                           + (at(below, 1) - at(above, 1));
            if (((std::abs(gx) + std::abs(gy)) >> shift) >= edge) {
                continue;
            }
            int const laplacian = (4 * at(row, 0))
                                  - (2 * (at(above, 0) + at(below, 0) + at(row, -1) + at(row, 1)))
                                  + at(above, -1) + at(above, 1) + at(below, -1) + at(below, 1);
            total += std::abs(laplacian);
            ++count;
        }
    }
    if (count < 16) {
        return -1;
    }
    // sigma = sqrt(pi / 2) * total / (6 * count); sqrt(pi / 2) is 321 / 256.
    return static_cast<int>(((total * 321) / (6 * count)) >> shift);
}

int filter_strength(int const noise_q8, int const qindex, BitDepth const depth) {
    int strength = 5 + noise_adjustment(noise_q8);
    // libaom's q (av1_convert_qindex_to_q), which is twice AVM's: AV2's table is 8 times AV1's
    // and AVM divides it by 64 at 8 bits, and by 4 more for every 2 bits beyond.
    int const q = ac_quant(qindex, 0, 0, depth) >> (5 + bit_count(depth) - 8);
    if (q < 16) {
        strength -= (16 - q) / 2;
    }
    return std::clamp(strength, 0, 6);
}

void filter_strip(
    SequenceControl const& sequence,
    PictureControl const& picture,
    int const strength,
    int const strip,
    SuperblockMotion& motion,
    Picture& out
) {
    KernelTable const& kernels = *sequence.kernels;
    Picture const& centre = picture.source;
    int const planes = plane_count(sequence.format);
    int const shift = bit_count(sequence.bit_depth) - 8;
    PlaneSubsampling const chroma{
        .x = subsampling_x(sequence.format),
        .y = subsampling_y(sequence.format),
    };

    std::inplace_vector<MotionReference, max_filter_neighbours> const references =
        neighbour_references(picture);
    std::inplace_vector<SearchPlane, max_pyramid_levels> const source_planes =
        picture.source_pyramid.planes(search_plane(centre, 0));
    MotionEstimationPlan const plan = filter_motion_plan(picture.source_pyramid.levels());

    ConstPlaneView const luma = centre.coded_plane(0);
    std::array<Accumulator, 3> sums;
    std::array<Sample, static_cast<size_t>(sub_block_side) * sub_block_side> predicted{};
    int const top = strip * filter_strip_side;
    int const height = std::min(filter_strip_side, luma.height - top);
    for (int left = 0; left < luma.width; left += motion_area_side) {
        PlaneRect const area{
            .x = left,
            .y = top,
            .width = std::min(motion_area_side, luma.width - left),
            .height = height,
        };
        motion.estimate(area, luma, source_planes, references, plan, motion_kernels(kernels));
        for (int p = 0; p < planes; ++p) {
            int const ss_x = p == 0 ? 0 : chroma.x;
            int const ss_y = p == 0 ? 0 : chroma.y;
            sums[static_cast<size_t>(p)].start(centre.coded_plane(p).subview(
                area.x >> ss_x,
                area.y >> ss_y,
                area.width >> ss_x,
                area.height >> ss_y
            ));
        }
        for (int y = area.y; y < area.y + area.height; y += sub_block_side) {
            for (int x = area.x; x < area.x + area.width; x += sub_block_side) {
                int const width = std::min(sub_block_side, area.x + area.width - x);
                int const block_height = std::min(sub_block_side, area.y + area.height - y);
                ConstPlaneView const own = luma.subview(x, y, width, block_height);
                for (MotionReference const& reference : references) {
                    std::optional<MotionEstimate> const found =
                        motion.find(reference.ref, x, y, width, block_height);
                    if (!found) {
                        continue;
                    }
                    FullpelMv const mv = found->match.mv;
                    ConstPlaneView const moved = reference.plane.padded.subview(
                        reference.plane.border_x + x + mv.col,
                        reference.plane.border_y + y + mv.row,
                        width,
                        block_height
                    );
                    // The thresholds scale with the block's area.
                    int64_t const error = (kernels.sse(own, moved) >> (2 * shift)) * 256
                                          / (int64_t{width} * block_height);
                    int const weight = block_weight(error);
                    if (weight == 0) {
                        continue;
                    }
                    sums[0].add(own, moved, x - area.x, y - area.y, weight, strength + (2 * shift));
                    PictureControl const& neighbour =
                        *picture.filter_neighbours[static_cast<size_t>(reference.ref)].picture;
                    for (int p = 1; p < planes; ++p) {
                        int const cx = x >> chroma.x;
                        int const cy = y >> chroma.y;
                        int const cw = width >> chroma.x;
                        int const ch = block_height >> chroma.y;
                        PlaneView const prediction(predicted.data(), sub_block_side, cw, ch);
                        predict_inter(
                            neighbour.source.coded_plane(p),
                            inter_position(
                                cx,
                                cy,
                                {.row = mv.row * 8, .col = mv.col * 8},
                                MvUnit::EighthLuma,
                                chroma
                            ),
                            InterpFilter::EightTap,
                            prediction,
                            sequence.bit_depth
                        );
                        sums[static_cast<size_t>(p)].add(
                            centre.coded_plane(p).subview(cx, cy, cw, ch),
                            prediction,
                            cx - (area.x >> chroma.x),
                            cy - (area.y >> chroma.y),
                            weight,
                            strength + (2 * shift)
                        );
                    }
                }
            }
        }
        for (int p = 0; p < planes; ++p) {
            int const ss_x = p == 0 ? 0 : chroma.x;
            int const ss_y = p == 0 ? 0 : chroma.y;
            Accumulator const& plane_sums = sums[static_cast<size_t>(p)];
            plane_sums.finish(
                out.coded_plane(p)
                    .subview(area.x >> ss_x, area.y >> ss_y, plane_sums.width, plane_sums.height)
            );
        }
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
