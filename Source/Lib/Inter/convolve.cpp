#include "Inter/convolve.hpp"

#include "Common/sample.hpp"
#include "Inter/interp_filters.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// Positions, sums and offsets are signed; their shifts are the spec's arithmetic shifts
// (Round2, `>> 10` of a position that may be negative), which C++20 defines as floor.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

[[nodiscard]] constexpr int32_t round2(int32_t value, int shift) {
    return (value + (int32_t{1} << (shift - 1))) >> shift;
}

[[nodiscard]] constexpr int64_t round2_signed(int64_t value, int shift) {
    if (shift == 0) {
        return value;
    }
    int64_t const half = int64_t{1} << (shift - 1);
    return value >= 0 ? (value + half) >> shift : -((-value + half) >> shift);
}

// REF_SCALE_SHIFT: the scale factor of a reference of the current frame's size.
constexpr int ref_scale_shift = 14;

// The block process runs on tiles of at most this side, so the source and intermediate
// buffers stay small. Each output sample depends only on its own position, and the kernels
// are chosen from the whole block's size, so tiling does not change the result.
constexpr int tile_side = 64;
constexpr int tile_source_side = tile_side + subpel_taps - 1;

using SourceBuffer = std::array<Sample, static_cast<size_t>(tile_source_side) * tile_source_side>;
using IntermediateBuffer =
    std::array<InterIntermediate, static_cast<size_t>(tile_source_side) * tile_side>;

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
    for (int r = 0; r < height; ++r) {
        int const y = std::clamp(top + r, 0, reference.height - 1);
        auto const src = reference.row(y);
        auto const dst = padded.row(r);
        for (int c = 0; c < width; ++c) {
            dst[static_cast<size_t>(c)] =
                src[static_cast<size_t>(std::clamp(left + c, 0, reference.width - 1))];
        }
    }
    return padded;
}

// 7.13.3.18 for one block, one tile at a time; `vertical` is the second pass.
template<typename View, typename Vertical>
void predict_block(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    View dst,
    BitDepth depth,
    Vertical vertical
) {
    constexpr int phase_shift = scale_subpel_bits - subpel_bits;
    int const x0 = position.x >> scale_subpel_bits;
    int const y0 = position.y >> scale_subpel_bits;
    SubpelKernel const kernel_x =
        subpel_kernel(filter, dst.width, (position.x >> phase_shift) & (subpel_phases - 1));
    SubpelKernel const kernel_y =
        subpel_kernel(filter, dst.height, (position.y >> phase_shift) & (subpel_phases - 1));
    constexpr int lead = (subpel_taps / 2) - 1;

    SourceBuffer source{};
    IntermediateBuffer intermediate{};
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
                source
            );
            InterIntermediateView const im(intermediate.data(), tw, tw, th + inter_extra_rows);
            convolve_horizontal(src, kernel_x, im, depth);
            vertical(ConstInterIntermediateView(im), kernel_y, dst.subview(tx, ty, tw, th), depth);
        }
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
            static_cast<Sample>(std::clamp(round2(sum, round1), 0, max_value));
    });
}

void convolve_vertical_compound(
    ConstInterIntermediateView src,
    SubpelKernel kernel,
    CompoundView dst,
    BitDepth depth
) {
    int const round1 = inter_rounding(depth, true).round1;
    int const offset = compound_offset(depth);
    vertical_pass(src, kernel, dst.width, dst.height, [&](int r, int c, int32_t sum) {
        dst.data[(r * dst.stride) + c] = static_cast<CompoundSample>(round2(sum, round1) + offset);
    });
}

// AV2 spec 7.13.3.14, COMPOUND_AVERAGE.
void compound_average(
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    int weight,
    PlaneView dst,
    BitDepth depth
) {
    int const shift = cwp_weight_bits + inter_rounding(depth, true).post_round;
    int const offset = compound_offset(depth);
    int const other = (1 << cwp_weight_bits) - weight;
    int const max_value = max_sample(depth);
    for (int r = 0; r < dst.height; ++r) {
        auto const p0 = pred0.row(r);
        auto const p1 = pred1.row(r);
        auto const out = dst.row(r);
        for (int c = 0; c < dst.width; ++c) {
            auto const i = static_cast<size_t>(c);
            int32_t const sum = (weight * (p0[i] - offset)) + (other * (p1[i] - offset));
            out[i] = static_cast<Sample>(std::clamp(round2(sum, shift), 0, max_value));
        }
    }
}

// AV2 spec 7.13.3.17 with RefFrameWidth equal to FrameWidth, so xScale and yScale are
// 1 << REF_SCALE_SHIFT.
InterPosition inter_position(
    int x,
    int y,
    MotionVector mv,
    MvUnit unit,
    int subsampling_x,
    int subsampling_y
) {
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
    return {.x = start(x, mv.col, subsampling_x), .y = start(y, mv.row, subsampling_y)};
}

void predict_inter(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    PlaneView dst,
    BitDepth depth
) {
    predict_block(reference, position, filter, dst, depth, convolve_vertical);
}

void predict_inter_compound(
    ConstPlaneView reference,
    InterPosition position,
    InterpFilter filter,
    CompoundView dst,
    BitDepth depth
) {
    predict_block(reference, position, filter, dst, depth, convolve_vertical_compound);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
