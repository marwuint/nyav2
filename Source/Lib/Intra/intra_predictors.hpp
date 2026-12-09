#pragma once

#include "Common/sample.hpp"

#include <bit>
#include <span>

namespace nyav2 {

// Non-directional intra predictors of AV2. Each fills the whole of `dst` (width and height
// come from the view) from the already reconstructed neighbours.
//
// Block sizes: width and height are each one of 4, 8, 16, 32, 64 and the longer side is at
// most 16 times the shorter one (the 25 sizes AVM provides).
//
// `above[i]` is the sample directly above column i; `left[j]` is the sample directly left of
// row j. Predictors differ in how far into those spans they read; the requirement is stated
// per function as a minimum span size. Extra samples are ignored.

[[nodiscard]] constexpr bool is_intra_block_size(int width, int height) {
    auto const dim_ok = [](int v) {
        return v >= 4 && v <= 64 && std::has_single_bit(static_cast<unsigned>(v));
    };
    return dim_ok(width) && dim_ok(height) && width <= 16 * height && height <= 16 * width;
}

// DC from both edges. Needs above >= width, left >= height.
void predict_dc(PlaneView dst, std::span<Sample const> above, std::span<Sample const> left, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.size() >= static_cast<size_t>(dst.width)) NY_PRE(left.size() >= static_cast<size_t>(dst.height));

// DC from the top edge only. Needs above >= width; `left` is ignored.
void predict_dc_top(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(above.size() >= static_cast<size_t>(dst.width));

// DC from the left edge only. Needs left >= height; `above` is ignored.
void predict_dc_left(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(left.size() >= static_cast<size_t>(dst.height));

// DC with no neighbours: the mid-grey value 128 << (bit_depth - 8). Neither span is read.
void predict_dc_128(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) NY_PRE(is_intra_block_size(dst.width, dst.height));

// Vertical: every row copies `above`. Needs above >= width.
void predict_v(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(above.size() >= static_cast<size_t>(dst.width));

// Horizontal: every row repeats its `left` sample. Needs left >= height.
void predict_h(
    PlaneView dst,
    std::span<Sample const> above,
    std::span<Sample const> left,
    BitDepth depth
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(left.size() >= static_cast<size_t>(dst.height));

// Paeth. Needs above >= width, left >= height and the sample above-left of the block
// (`top_left`, AVM's above[-1]).
void predict_paeth(PlaneView dst, std::span<Sample const> above, std::span<Sample const> left, Sample top_left, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.size() >= static_cast<size_t>(dst.width)) NY_PRE(left.size() >= static_cast<size_t>(dst.height));

// Smooth (AV2 blend of vertical and horizontal ramps). Needs above >= width + 1 (the extra
// sample is the above-right one, above[width]) and left >= height + 1 (the extra sample is
// the below-left one, left[height]).
void predict_smooth(PlaneView dst, std::span<Sample const> above, std::span<Sample const> left, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.size() > static_cast<size_t>(dst.width)) NY_PRE(left.size() > static_cast<size_t>(dst.height));

// Smooth vertical. Needs above >= width and left >= height + 1 (left[height] is the
// below-left sample).
void predict_smooth_v(PlaneView dst, std::span<Sample const> above, std::span<Sample const> left, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.size() >= static_cast<size_t>(dst.width)) NY_PRE(left.size() > static_cast<size_t>(dst.height));

// Smooth horizontal. Needs above >= width + 1 (above[width] is the above-right sample) and
// left >= height.
void predict_smooth_h(PlaneView dst, std::span<Sample const> above, std::span<Sample const> left, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(above.size() > static_cast<size_t>(dst.width)) NY_PRE(left.size() >= static_cast<size_t>(dst.height));

} // namespace nyav2
