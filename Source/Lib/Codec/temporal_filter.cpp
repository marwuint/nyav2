#include "Codec/temporal_filter.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Inter/convolve.hpp"
#include "Kernel/kernel_table.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <inplace_vector>
#include <optional>

// Shifts here work on non-negative sample differences, sizes and subsampling, where the
// signed operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

constexpr int sub_block_side = 16;
// libvpx's block SSE thresholds of the weights 2 and 1, for a 16x16 block at 8 bits.
constexpr int64_t low_error = 10000;
constexpr int64_t high_error = 20000;
// The weight of the picture's own samples: 16 times the best block weight.
constexpr uint16_t centre_weight = 32;

[[nodiscard]] size_t raster(int const row, int const col, int const width) {
    return (static_cast<size_t>(row) * static_cast<size_t>(width)) + static_cast<size_t>(col);
}

// libvpx's weight of a moved block from its SSE, normalised to a 16x16 block at 8 bits.
[[nodiscard]] int block_weight(int64_t const error) {
    if (error < low_error) {
        return 2;
    }
    return error < high_error ? 1 : 0;
}

// libaom's noise bands, with the lowest ending at half a sample in place of 0.75; nothing
// without an estimate.
[[nodiscard]] int noise_adjustment(int const noise_q8) {
    if (noise_q8 < 0) {
        return 0;
    }
    if (noise_q8 < 128) {
        return -2;
    }
    if (noise_q8 < 448) {
        return -1;
    }
    return noise_q8 < 1024 ? 0 : 1;
}

[[nodiscard]] MvPrecision filter_precision(uint8_t const level) {
    constexpr std::array precisions{
        MvPrecision::OnePel,
        MvPrecision::HalfPel,
        MvPrecision::QuarterPel,
        MvPrecision::EighthPel,
    };
    return precisions[std::min<size_t>(level, precisions.size() - 1)];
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

// A neighbour's block moved onto a block of the picture: its vector in eighths of a sample and
// libvpx's block weight.
struct MovedBlock {
    Mv mv;
    int weight = 0;
    int mse = 0;
};

// One step of the sub-sample search around the full-sample vector `start` of the block, on the
// error alone: a vector costs the filter nothing.
[[nodiscard]] MovedBlock refine(
    SearchBlock const block,
    FullpelMv const start,
    SearchPlane const reference,
    MvPrecision const precision,
    BitDepth const depth,
    MotionSearchKernels const& kernels
) {
    std::array<Mv, 1> const starts{to_mv(start)};
    SubpelMatch const fine = subpel_search(
        block,
        reference,
        {
            .starts = starts,
            .pattern = square_pattern,
            .precision = precision,
            .max_moves = 1,
            .metric = SubpelMetric::Sse,
        },
        depth,
        [](std::span<Mv const>, std::span<MotionCost> const costs) {
            std::ranges::fill(costs, MotionCost{0});
        },
        kernels
    );
    // The thresholds scale with the block's area.
    int const shift = bit_count(depth) - 8;
    int64_t const error = (static_cast<int64_t>(fine.distortion) >> (2 * shift)) * 256
                          / (int64_t{block.source.width} * block.source.height);
    return {
        .mv = fine.mv,
        .weight = block_weight(error),
        .mse = static_cast<int>(error / 256),
    };
}

} // namespace

void FilterAccumulator::start(ConstPlaneView const own, KernelTable const& kernels) {
    kernels_ = &kernels;
    width_ = own.width;
    height_ = own.height;
    for (int r = 0; r < height_; ++r) {
        for (int c = 0; c < width_; ++c) {
            count_[raster(r, c, width_)] = centre_weight;
            total_[raster(r, c, width_)] =
                uint32_t{centre_weight} * own.row(r)[static_cast<size_t>(c)];
        }
    }
}

void FilterAccumulator::add(
    ConstPlaneView const centre,
    ConstPlaneView const predicted,
    int const x,
    int const y,
    int const block_weight,
    int const strength
) {
    // The block's place in the sums of the area.
    auto const at = (static_cast<ptrdiff_t>(y) * width_) + x;
    kernels_->filter_add(
        centre,
        predicted,
        {count_.data() + at, width_, centre.width, centre.height},
        {total_.data() + at, width_, centre.width, centre.height},
        block_weight,
        strength
    );
}

void FilterAccumulator::finish(PlaneView const target) const {
    kernels_->filter_finish(
        {count_.data(), width_, width_, height_},
        {total_.data(), width_, width_, height_},
        target
    );
}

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
        strength -= (16 - q) / 3;
    }
    return std::clamp(strength, 0, 6);
}

namespace {

// Starts the sums of each plane's part of `area` with the picture's own samples.
void start_sums(
    std::array<FilterAccumulator, 3>& sums,
    Picture const& centre,
    PlaneRect const area,
    int const planes,
    PlaneSubsampling const chroma,
    KernelTable const& kernels
) {
    for (int p = 0; p < planes; ++p) {
        int const ss_x = p == 0 ? 0 : chroma.x;
        int const ss_y = p == 0 ? 0 : chroma.y;
        sums[static_cast<size_t>(p)].start(
            centre.coded_plane(p)
                .subview(area.x >> ss_x, area.y >> ss_y, area.width >> ss_x, area.height >> ss_y),
            kernels
        );
    }
}

} // namespace

void filter_strip(
    SequenceControl const& sequence,
    PictureControl& picture,
    int const strength,
    int const strip,
    FilterScratch& scratch,
    Picture& out
) {
    std::span<uint8_t> const filter_error = picture.tpl.filter_error;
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
    auto const plan = lookahead_motion_plan(picture.features, picture.source_pyramid.levels());
    MotionSearchKernels const search_kernels = motion_kernels(kernels);
    ConvolveKernels const convolve = convolve_kernels(kernels, &scratch.inter);
    MvPrecision const precision = filter_precision(picture.features.filter_mv_precision);

    ConstPlaneView const luma = centre.coded_plane(0);
    SuperblockMotion& motion = scratch.motion;
    std::array<FilterAccumulator, 3>& sums = scratch.planes;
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
        motion.estimate(area, luma, source_planes, references, plan, search_kernels);
        start_sums(sums, centre, area, planes, chroma, kernels);
        for (int y = area.y; y < area.y + area.height; y += sub_block_side) {
            for (int x = area.x; x < area.x + area.width; x += sub_block_side) {
                int const width = std::min(sub_block_side, area.x + area.width - x);
                int const block_height = std::min(sub_block_side, area.y + area.height - y);
                ConstPlaneView const own = luma.subview(x, y, width, block_height);
                int error = 0;
                int matches = 0;
                for (MotionReference const& reference : references) {
                    std::optional<MotionEstimate> const found =
                        motion.find(reference.ref, x, y, width, block_height);
                    if (!found) {
                        continue;
                    }
                    MovedBlock const moved = refine(
                        {.source = own, .x = x, .y = y},
                        found->match.mv,
                        reference.plane,
                        precision,
                        sequence.bit_depth,
                        search_kernels
                    );
                    if (!filter_error.empty() && reference.ref < 2) {
                        error += moved.mse;
                        ++matches;
                    }
                    if (moved.weight == 0) {
                        continue;
                    }
                    PictureControl const& neighbour =
                        *picture.filter_neighbours[static_cast<size_t>(reference.ref)].picture;
                    for (int p = 0; p < planes; ++p) {
                        PlaneSubsampling const sub = p == 0 ? PlaneSubsampling{} : chroma;
                        int const px = x >> sub.x;
                        int const py = y >> sub.y;
                        int const pw = width >> sub.x;
                        int const ph = block_height >> sub.y;
                        PlaneView const prediction(predicted.data(), sub_block_side, pw, ph);
                        predict_inter(
                            neighbour.source.coded_plane(p),
                            inter_position(px, py, moved.mv, MvUnit::EighthLuma, sub),
                            InterpFilter::EightTapSharp,
                            prediction,
                            sequence.bit_depth,
                            convolve
                        );
                        sums[static_cast<size_t>(p)].add(
                            centre.coded_plane(p).subview(px, py, pw, ph),
                            prediction,
                            px - (area.x >> sub.x),
                            py - (area.y >> sub.y),
                            moved.weight,
                            strength + (2 * shift)
                        );
                    }
                }
                if (matches > 0) {
                    static_assert(sub_block_side == tpl_block_side);
                    auto const index =
                        raster(y / sub_block_side, x / sub_block_side, picture.tpl.cols);
                    filter_error[index] = static_cast<uint8_t>(std::min(error / matches, 255));
                }
            }
        }
        for (int p = 0; p < planes; ++p) {
            int const ss_x = p == 0 ? 0 : chroma.x;
            int const ss_y = p == 0 ? 0 : chroma.y;
            FilterAccumulator const& plane_sums = sums[static_cast<size_t>(p)];
            plane_sums.finish(out.coded_plane(p).subview(
                area.x >> ss_x,
                area.y >> ss_y,
                plane_sums.width(),
                plane_sums.height()
            ));
        }
    }
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
