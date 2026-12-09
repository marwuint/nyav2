#include "Inter/blend.hpp"

#include "Common/sample.hpp"
#include "Inter/masks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

// floor(value / 2^bits), also for a negative value.
[[nodiscard]] constexpr int shift_right(int value, int bits) {
    int const divisor = static_cast<int>(1U << static_cast<unsigned>(bits));
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

// Round2 of a possibly negative value.
[[nodiscard]] constexpr int round2(int value, int bits) {
    return bits == 0 ? value
                     : shift_right(
                           value + (static_cast<int>(1U << static_cast<unsigned>(bits)) / 2),
                           bits
                       );
}

// The weight of column `x` of a plane row, from the mask rows that cover it: `top` is the
// first, `bottom` the second when the plane is subsampled vertically.
[[nodiscard]] int plane_weight(
    std::span<MaskWeight const> top,
    std::span<MaskWeight const> bottom,
    int x,
    MaskSubsampling subsampling
) {
    auto const col = static_cast<size_t>(x);
    if (subsampling.x == 0) {
        return top[col];
    }
    size_t const left = col * 2;
    if (subsampling.y == 0) {
        return round2(top[left] + top[left + 1], 1);
    }
    return round2(top[left] + top[left + 1] + bottom[left] + bottom[left + 1], 2);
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
    MaskSubsampling subsampling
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
    std::span<CompoundPred const> row0,
    std::span<CompoundPred const> row1,
    MaskRows rows,
    CompoundBlend params
) {
    int const shift = mask_weight_bits + params.post_round;
    int const max_value = max_sample(params.depth);
    for (size_t col = 0; col < out.size(); ++col) {
        int const m =
            plane_weight(rows.top, rows.bottom, static_cast<int>(col), params.subsampling);
        int const blended = round2((m * row0[col]) + ((mask_weight_max - m) * row1[col]), shift);
        out[col] = static_cast<Sample>(std::clamp(blended, 0, max_value));
    }
}

} // namespace

void blend_compound(
    PlaneView dst,
    ConstCompoundView pred0,
    ConstCompoundView pred1,
    ConstMaskView mask,
    CompoundBlend params
) {
    for (int y = 0; y < dst.height; ++y) {
        blend_compound_row(
            dst.row(y),
            pred0.row(y),
            pred1.row(y),
            mask_rows(mask, dst.width, y, params.subsampling),
            params
        );
    }
}

void blend_inter_intra(
    PlaneView dst,
    ConstPlaneView intra,
    ConstMaskView mask,
    MaskSubsampling subsampling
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
