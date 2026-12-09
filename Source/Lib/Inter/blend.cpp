#include "Inter/blend.hpp"

#include "Common/sample.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/masks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// The weight of column `x` of a plane row, from the mask rows that cover it: `top` is the
// first, `bottom` the second when the plane is subsampled vertically.
[[nodiscard]] int plane_weight(
    std::span<MaskWeight const> top,
    std::span<MaskWeight const> bottom,
    int x,
    PlaneSubsampling subsampling
) {
    auto const col = static_cast<size_t>(x);
    if (subsampling.x == 0) {
        return top[col];
    }
    size_t const left = col * 2;
    if (subsampling.y == 0) {
        return static_cast<int>(round2(top[left] + top[left + 1], 1));
    }
    return static_cast<int>(round2(top[left] + top[left + 1] + bottom[left] + bottom[left + 1], 2));
}

// The mask rows that cover row `y` of the plane, as spans over the weights they use.
struct MaskRows {
    std::span<MaskWeight const> top;
    std::span<MaskWeight const> bottom;
};

[[nodiscard]] MaskRows mask_rows(
    ConstMaskView mask,
    int width,
    int y,
    PlaneSubsampling subsampling
) {
    auto const used = static_cast<size_t>(mask_extent(width, subsampling.x));
    int const first = subsampling.y == 0 ? y : y * 2;
    MaskRows rows;
    rows.top = mask.row(first).first(used);
    if (subsampling.y == 1) {
        rows.bottom = mask.row(first + 1).first(used);
    }
    return rows;
}

} // namespace

namespace {

// One row of `blend_compound`.
void blend_compound_row(
    std::span<Sample> out,
    std::span<InterPred const> row0,
    std::span<InterPred const> row1,
    MaskRows rows,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) {
    int const shift = mask_weight_bits + inter_rounding(depth, true).post_round;
    int const max_value = max_sample(depth);
    for (size_t col = 0; col < out.size(); ++col) {
        int const m = plane_weight(rows.top, rows.bottom, static_cast<int>(col), mask_subsampling);
        int64_t const blended =
            round2((m * row0[col]) + ((mask_weight_max - m) * row1[col]), shift);
        out[col] = static_cast<Sample>(std::clamp<int64_t>(blended, 0, max_value));
    }
}

} // namespace

void blend_compound(
    PlaneView dst,
    ConstInterPredView pred0,
    ConstInterPredView pred1,
    ConstMaskView mask,
    PlaneSubsampling mask_subsampling,
    BitDepth depth
) {
    for (int y = 0; y < dst.height; ++y) {
        blend_compound_row(
            dst.row(y),
            pred0.row(y),
            pred1.row(y),
            mask_rows(mask, dst.width, y, mask_subsampling),
            mask_subsampling,
            depth
        );
    }
}

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    PlaneSubsampling subsampling
) {
    for (int y = 0; y < dst.height; ++y) {
        std::span<Sample> const inter = dst.row(y);
        std::span<Sample const> const row_intra = intra.row(y);
        MaskRows const rows = mask_rows(mask, dst.width, y, subsampling);
        for (int x = 0; x < dst.width; ++x) {
            auto const col = static_cast<size_t>(x);
            int const m = plane_weight(rows.top, rows.bottom, x, subsampling);
            inter[col] = static_cast<Sample>(round2(
                (m * row_intra[col]) + ((mask_weight_max - m) * inter[col]),
                mask_weight_bits
            ));
        }
    }
}

} // namespace nyav2
