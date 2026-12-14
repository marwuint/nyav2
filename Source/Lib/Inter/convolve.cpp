#include "Inter/convolve.hpp"

#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// Positions, sums and offsets are signed; their shifts are the spec's arithmetic shifts
// (Round2, `>> 10` of a position that may be negative), which C++20 defines as floor.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// The block process runs on tiles of at most this side, so the source and intermediate
// buffers stay small (InterWorkspace). Each output sample depends only on its own position,
// and the kernels are chosen from the whole block's size, so tiling does not change the
// result.
constexpr int tile_side = InterWorkspace::tile_side;

using SourceBuffer = decltype(InterWorkspace::source);

// The `width` x `height` reference samples whose top-left is (left, top) in `reference`
// coordinates. Inside the reference that is a subview; otherwise `buffer` receives the
// samples at the coordinates clipped into the reference (Clip3 of 7.13.3.18).
ConstPlaneView source_region(
    ConstPlaneView reference,
    int left,
    int top,
    int width,
    int height,
    SourceBuffer& buffer
) {
    if (left >= 0 && top >= 0 && left + width <= reference.width
        && top + height <= reference.height) {
        return reference.subview(left, top, width, height);
    }
    PlaneView const padded(buffer.data(), width, width, height);
    int const first = std::clamp(-left, 0, width);
    int const last = std::clamp(reference.width - left, 0, width);
    for (int r = 0; r < height; ++r) {
        int const y = std::clamp(top + r, 0, reference.height - 1);
        auto const src = reference.row(y);
        auto const dst = padded.row(r);
        std::fill_n(dst.begin(), first, src.front());
        if (last > first) {
            std::copy_n(src.begin() + (left + first), last - first, dst.begin() + first);
        }
        std::fill(dst.begin() + last, dst.end(), src.back());
    }
    return padded;
}

// 7.13.3.18 for one block, one tile at a time, with the passes of `kernels` in `work`: the
// second pass is the single or the compound one by the type of `dst`.
template<typename View>
void predict_tiles(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    View dst,
    BitDepth depth,
    ConvolveKernels const& kernels
) {
    InterWorkspace& work = *kernels.workspace;
    constexpr int phase_shift = scale_subpel_bits - subpel_bits;
    int const x0 = position.x >> scale_subpel_bits;
    int const y0 = position.y >> scale_subpel_bits;
    SubpelKernel const kernel_x =
        subpel_kernel(filter, dst.width, (position.x >> phase_shift) & (subpel_phases - 1));
    SubpelKernel const kernel_y =
        subpel_kernel(filter, dst.height, (position.y >> phase_shift) & (subpel_phases - 1));
    constexpr int lead = (subpel_taps / 2) - 1;

    for (int ty = 0; ty < dst.height; ty += tile_side) {
        int const th = std::min(tile_side, dst.height - ty);
        for (int tx = 0; tx < dst.width; tx += tile_side) {
            int const tw = std::min(tile_side, dst.width - tx);
            ConstPlaneView const src = source_region(
                reference,
                x0 + tx - lead,
                y0 + ty - lead,
                tw + subpel_taps - 1,
                th + inter_extra_rows,
                work.source
            );
            InterIntermediateView const im(work.intermediate.data(), tw, tw, th + inter_extra_rows);
            kernels.horizontal(src, kernel_x, im, depth);
            View const out = dst.subview(tx, ty, tw, th);
            if constexpr (std::is_same_v<View, PlaneView>) {
                kernels.vertical(ConstInterIntermediateView(im), kernel_y, out, depth);
            } else {
                kernels.vertical_compound(ConstInterIntermediateView(im), kernel_y, out, depth);
            }
        }
    }
}

// Out of line so `predict_block`'s frame stays small.
template<typename View>
[[gnu::noinline]] void predict_with_stack_workspace(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    View dst,
    BitDepth depth,
    ConvolveKernels kernels
) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] InterWorkspace local;
    kernels.workspace = &local;
    predict_tiles(reference, position, filter, dst, depth, kernels);
}

template<typename View>
void predict_block(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    View dst,
    BitDepth depth,
    ConvolveKernels const& kernels
) {
    if (kernels.workspace == nullptr) {
        predict_with_stack_workspace(reference, position, filter, dst, depth, kernels);
    } else {
        predict_tiles(reference, position, filter, dst, depth, kernels);
    }
}

} // namespace

// AV2 spec 7.13.3.18, first loop.
void convolve_horizontal(
    ConstPlaneView src,
    SubpelKernel kernel,
    InterIntermediateView dst,
    BitDepth depth
) {
    int const round0 = inter_rounding(depth, false).round0;
    for (int r = 0; r < dst.height; ++r) {
        auto const in = src.row(r);
        auto const out = dst.row(r);
        for (int c = 0; c < dst.width; ++c) {
            int32_t sum = 0;
            for (int t = 0; t < subpel_taps; ++t) {
                sum += kernel[static_cast<size_t>(t)]
                       * in[static_cast<size_t>(c) + static_cast<size_t>(t)];
            }
            out[static_cast<size_t>(c)] = static_cast<InterIntermediate>(round2(sum, round0));
        }
    }
}

namespace {

// AV2 spec 7.13.3.18, second loop, before the output conversion.
template<typename Store>
void vertical_pass(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    int width,
    int height,
    Store store
) {
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            int32_t sum = 0;
            for (int t = 0; t < subpel_taps; ++t) {
                sum += kernel[static_cast<size_t>(t)] * src.data[((r + t) * src.stride) + c];
            }
            store(r, c, sum);
        }
    }
}

} // namespace

void convolve_vertical(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    PlaneView dst,
    BitDepth depth
) {
    int const round1 = inter_rounding(depth, false).round1;
    int const max_value = max_sample(depth);
    vertical_pass(src, kernel, dst.width, dst.height, [&](int r, int c, int32_t sum) {
        dst.data[(r * dst.stride) + c] =
            static_cast<Sample>(std::clamp<int64_t>(round2(sum, round1), 0, max_value));
    });
}

uint64_t convolve_vertical_distortion(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    ConstPlaneView original,
    BitDepth depth,
    SubpelMetric metric
) {
    int const round1 = inter_rounding(depth, false).round1;
    int const max_value = max_sample(depth);
    uint64_t total = 0;
    vertical_pass(src, kernel, original.width, original.height, [&](int r, int c, int32_t sum) {
        int const pred = std::clamp(static_cast<int>(round2(sum, round1)), 0, max_value);
        int const diff = pred - original.data[(r * original.stride) + c];
        total += static_cast<uint64_t>(metric == SubpelMetric::Sad ? std::abs(diff) : diff * diff);
    });
    return total;
}

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    InterPredView dst,
    BitDepth depth
) {
    int const round1 = inter_rounding(depth, true).round1;
    vertical_pass(src, kernel, dst.width, dst.height, [&](int r, int c, int32_t sum) {
        dst.data[(r * dst.stride) + c] = static_cast<InterPred>(round2(sum, round1));
    });
}

void compound_average(
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) {
    int const shift = cwp_weight_bits + inter_rounding(depth, true).post_round;
    int const other = (1 << cwp_weight_bits) - weight;
    int const max_value = max_sample(depth);
    for (int r = 0; r < dst.height; ++r) {
        auto const p0 = pred0.row(r);
        auto const p1 = pred1.row(r);
        auto const out = dst.row(r);
        for (int c = 0; c < dst.width; ++c) {
            auto const i = static_cast<size_t>(c);
            int32_t const sum = (weight * p0[i]) + (other * p1[i]);
            out[i] = static_cast<Sample>(std::clamp<int64_t>(round2(sum, shift), 0, max_value));
        }
    }
}

InterPosition inter_position(int x, int y, Mv mv, MvUnit unit, PlaneSubsampling sub) {
    constexpr int64_t scale = int64_t{1} << ref_scale_shift;
    constexpr int64_t half_sample = int64_t{1} << (subpel_bits - 1);
    constexpr int64_t off = (int64_t{1} << (scale_subpel_bits - subpel_bits)) / 2;
    constexpr int shift = ref_scale_shift + subpel_bits - scale_subpel_bits;
    auto const start = [&](int coordinate, int component, int subsampling) {
        int64_t const moved = unit == MvUnit::SixteenthLuma
                                  ? round2_signed(component, subsampling)
                                  : (int64_t{2} * component) >> subsampling;
        int64_t const orig = (int64_t{coordinate} << subpel_bits) + moved + half_sample;
        int64_t const base = (orig * scale) - (half_sample << ref_scale_shift);
        return static_cast<int>(round2_signed(base, shift) + off);
    };
    return {.x = start(x, mv.col, sub.x), .y = start(y, mv.row, sub.y)};
}

void predict_inter(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    PlaneView dst,
    BitDepth depth,
    ConvolveKernels const& kernels
) {
    predict_block(reference, position, filter, dst, depth, kernels);
}

void predict_inter_compound(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    InterPredView dst,
    BitDepth depth,
    ConvolveKernels const& kernels
) {
    predict_block(reference, position, filter, dst, depth, kernels);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
