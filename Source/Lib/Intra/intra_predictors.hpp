#pragma once

#include "Common/sample.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace nyav2 {

// Non-directional intra predictors of AV2. Each fills the whole of `dst` (width and height
// come from the view) from the already reconstructed neighbours.
//
// Block sizes: width and height are each one of 4, 8, 16, 32, 64 and the longer side is at
// most 16 times the shorter one (the 25 sizes AVM provides).
//
// `above[i]` is the sample directly above column i; `left[j]` is the sample directly left of
// row j. Predictors differ in how far into those edges they read; `intra_predictor_args_valid`
// states the requirement of each, and a predictor does not look at an edge it does not use.

// The reference samples of one edge, indexed as AVM indexes its `above` and `left`
// pointers: edge[i] for -lead <= i < end(). Index -1 is the above-left sample, index 0 the
// sample next to the first row or column of the block.
//
// It lives here and not beside the directional predictors because those include this header
// and every predictor of both kinds takes edges.
//
// It holds a pointer and two 32-bit counts, 16 bytes, so that it travels in two registers. A
// `std::span` and an `int` would be 24 bytes and go through memory.
template<typename T>
struct BasicIntraEdge {
    T* data = nullptr;
    int size = 0;
    int lead = 0;

    constexpr BasicIntraEdge() = default;

    constexpr BasicIntraEdge(std::span<T> samples, int lead_in) NY_PRE(
        lead_in >= 0 && static_cast<size_t>(lead_in) <= samples.size()
    )
        : data(samples.data())
        , size(static_cast<int>(samples.size()))
        , lead(lead_in) {}

    // A mutable edge converts to a const one.
    template<typename U>
        requires std::is_const_v<T> && std::same_as<U const, T>
    constexpr BasicIntraEdge(BasicIntraEdge<U> other) // NOLINT(misc-explicit-constructor)
        : data(other.data)
        , size(other.size)
        , lead(other.lead) {}

    // One past the last valid index.
    [[nodiscard]] constexpr int end() const {
        return size - lead;
    }

    [[nodiscard]] constexpr T& operator[](int i) const NY_PRE(i >= -lead && i < end()) {
        return data[lead + i];
    }

    // The samples from index 0 on.
    [[nodiscard]] constexpr std::span<T> from_origin() const {
        return {data + lead, static_cast<size_t>(end())};
    }
};

using IntraEdge = BasicIntraEdge<Sample>;
using ConstIntraEdge = BasicIntraEdge<Sample const>;

[[nodiscard]] constexpr bool is_intra_block_size(int width, int height) {
    auto const dim_ok = [](int v) {
        return v >= 4 && v <= 64 && std::has_single_bit(static_cast<unsigned>(v));
    };
    return dim_ok(width) && dim_ok(height) && width <= 16 * height && height <= 16 * width;
}

// The ten predictors below, as an index into a table of `IntraPredictFn`.
enum class IntraPredictor : uint8_t {
    Dc,
    DcTop,
    DcLeft,
    Dc128,
    V,
    H,
    Paeth,
    Smooth,
    SmoothV,
    SmoothH,
};

inline constexpr size_t intra_predictor_count = 10;

// Every predictor has this type.
using IntraPredictFn =
    void (*)(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth);

// What a predictor reads of its edges: samples 0 to `width + above_extra - 1` of `above` and
// 0 to `height + left_extra - 1` of `left`, and the above-left sample `above[-1]` for Paeth.
struct IntraEdgeUse {
    bool above = false;
    bool left = false;
    bool corner = false;
    int above_extra = 0;
    int left_extra = 0;
};

[[nodiscard]] constexpr IntraEdgeUse intra_edge_use(IntraPredictor predictor) {
    switch (predictor) {
    case IntraPredictor::Dc:
        return {.above = true, .left = true};
    case IntraPredictor::DcTop:
    case IntraPredictor::V:
        return {.above = true};
    case IntraPredictor::DcLeft:
    case IntraPredictor::H:
        return {.left = true};
    case IntraPredictor::Dc128:
        return {};
    case IntraPredictor::Paeth:
        return {.above = true, .left = true, .corner = true};
    // The extra samples are above[width], the above-right one, and left[height], the
    // below-left one.
    case IntraPredictor::Smooth:
        return {.above = true, .left = true, .above_extra = 1, .left_extra = 1};
    case IntraPredictor::SmoothV:
        return {.above = true, .left = true, .left_extra = 1};
    case IntraPredictor::SmoothH:
        return {.above = true, .left = true, .above_extra = 1};
    }
    return {};
}

// True when `predictor` accepts these arguments: a block size AVM provides, and the edges it
// uses long enough, with the above-left sample present when Paeth needs it. O(1).
[[nodiscard]] constexpr bool intra_predictor_args_valid(
    IntraPredictor predictor,
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left
) {
    if (!is_intra_block_size(dst.width, dst.height)) {
        return false;
    }
    IntraEdgeUse const use = intra_edge_use(predictor);
    bool const above_ok = !use.above || above.end() >= dst.width + use.above_extra;
    bool const left_ok = !use.left || left.end() >= dst.height + use.left_extra;
    bool const corner_ok = !use.corner || above.lead >= 1;
    return above_ok && left_ok && corner_ok;
}

// DC from both edges.
void predict_dc(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::Dc, dst, above, left)
);

// DC from the top edge only; `left` is ignored.
void predict_dc_top(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcTop, dst, above, left));

// DC from the left edge only; `above` is ignored.
void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcLeft, dst, above, left));

// DC with no neighbours: the mid-grey value 128 << (bit_depth - 8). Neither edge is read.
void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Dc128, dst, above, left));

// Vertical: every row copies `above`.
void predict_v(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::V, dst, above, left)
);

// Horizontal: every row repeats its `left` sample.
void predict_h(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::H, dst, above, left)
);

// Paeth. Reads the sample above-left of the block, `above[-1]` (AVM's above[-1]).
void predict_paeth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Paeth, dst, above, left));

// Smooth (AV2 blend of vertical and horizontal ramps).
void predict_smooth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Smooth, dst, above, left));

// Smooth vertical.
void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothV, dst, above, left));

// Smooth horizontal.
void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothH, dst, above, left));

// The AVX2 variants (intra_predictors_avx2.cpp): the same contracts and output at every bit
// depth and block size.
namespace avx2 {

void predict_dc(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::Dc, dst, above, left)
);
void predict_dc_top(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcTop, dst, above, left));
void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcLeft, dst, above, left));
void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Dc128, dst, above, left));
void predict_v(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::V, dst, above, left)
);
void predict_h(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::H, dst, above, left)
);
void predict_paeth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Paeth, dst, above, left));
void predict_smooth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Smooth, dst, above, left));
void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothV, dst, above, left));
void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothH, dst, above, left));

} // namespace avx2

// The AVX-512 variants (intra_predictors_avx512.cpp): the same contracts and output; blocks
// narrower than 32 samples run the AVX2 ones.
namespace avx512 {

void predict_dc(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::Dc, dst, above, left)
);
void predict_dc_top(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcTop, dst, above, left));
void predict_dc_left(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::DcLeft, dst, above, left));
void predict_dc_128(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Dc128, dst, above, left));
void predict_v(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::V, dst, above, left)
);
void predict_h(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, BitDepth depth) NY_PRE(
    intra_predictor_args_valid(IntraPredictor::H, dst, above, left)
);
void predict_paeth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Paeth, dst, above, left));
void predict_smooth(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::Smooth, dst, above, left));
void predict_smooth_v(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothV, dst, above, left));
void predict_smooth_h(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    BitDepth depth
) NY_PRE(intra_predictor_args_valid(IntraPredictor::SmoothH, dst, above, left));

} // namespace avx512

// The scalar predictors, indexed by `IntraPredictor`. A SIMD level replaces entries of its
// own copy of this table.
inline constexpr std::array<IntraPredictFn, intra_predictor_count> scalar_intra_predictors{
    predict_dc,
    predict_dc_top,
    predict_dc_left,
    predict_dc_128,
    predict_v,
    predict_h,
    predict_paeth,
    predict_smooth,
    predict_smooth_v,
    predict_smooth_h,
};

} // namespace nyav2
