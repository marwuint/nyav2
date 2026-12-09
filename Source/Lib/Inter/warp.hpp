// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/warped_motion.c (av2_warped_filter, av2_ext_warped_filter)

#pragma once

#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

// Warped motion: the affine model, its shear decomposition, the local least squares fit, and
// the two warp filters (AV2 spec 7.13.3.19 to 7.13.3.24).
//
// The spec's arithmetic shifts signed values (Round2 of negative sums, arithmetic right
// shifts of positions); C++20 defines both.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

// AV2 spec constants (section 3).
inline constexpr int warpedmodel_prec_bits = 16;
inline constexpr int32_t warpedmodel_one = 1 << warpedmodel_prec_bits;
inline constexpr int warp_param_reduce_bits = 6;
inline constexpr int32_t warpedmodel_trans_clamp = 1 << 27;
inline constexpr int warpeddiff_prec_bits = 10;
inline constexpr int warpedpixel_prec_shifts = 1 << 6;
inline constexpr int ext_warp_taps = 6;
inline constexpr int ext_warp_phases = 64;
inline constexpr int ext_warp_round_bits = warpedmodel_prec_bits - 6;
inline constexpr int least_squares_samples_max = 8;
inline constexpr int ls_mv_max = 256;
inline constexpr int ref_scale_shift = 14;

// Spec GmType values. A ROTZOOM model has four free parameters (see `rot_zoom_model`), an
// AFFINE model six.
enum class WarpModelType : uint8_t {
    Identity = 0,
    RotZoom = 1,
    Affine = 2,
};

// The spec's warpParams: a sample at luma position (x, y) of the current frame maps to
// (params[2] * x + params[3] * y + params[0], params[4] * x + params[5] * y + params[1]) of
// the reference, in units of 1 / 2^warpedmodel_prec_bits luma samples.
struct WarpModel {
    std::array<int32_t, 6> params{0, 0, warpedmodel_one, 0, 0, warpedmodel_one};

    friend constexpr bool operator==(WarpModel const&, WarpModel const&) = default;
};

// Spec Default_Warp_Params.
inline constexpr WarpModel default_warp_model{};

// The four parameter model: rotation and symmetric zoom, so params[4] = -params[3] and
// params[5] = params[2] (spec 5.18.9.1, global_motion_params, and 5.20.7.7, read_warp_delta).
[[nodiscard]] constexpr WarpModel rot_zoom_model(
    int32_t translation_x,
    int32_t translation_y,
    int32_t a,
    int32_t b
) {
    return WarpModel{{translation_x, translation_y, a, b, -b, a}};
}

// A motion vector in 1/8 luma samples, row first as in the spec's mv[0], mv[1].
// TODO(merge): replace with the `Mv` of Common/mv.hpp (ticket 45).
struct WarpMv {
    int32_t row = 0;
    int32_t col = 0;

    friend constexpr bool operator==(WarpMv const&, WarpMv const&) = default;
};

// Every model the spec builds has its four non-translational parameters within 2^15 of the
// identity: `reduce_warp_model` clamps them to 2^15 - 64, and coded global motion to
// 511 << 6. The shear derivation is exact for these and needs nothing wider than 64 bits.
[[nodiscard]] constexpr bool warp_model_in_range(WarpModel const& model) {
    for (size_t i = 2; i < 6; ++i) {
        int64_t const identity = (i == 2 || i == 5) ? warpedmodel_one : 0;
        int64_t const offset = int64_t{model.params[i]} - identity;
        if (offset < -(int64_t{1} << 15) || offset > (int64_t{1} << 15)) {
            return false;
        }
    }
    return true;
}

// Spec 7.13.3.21 outputs.
struct ShearParams {
    bool valid = false;
    int32_t alpha = 0;
    int32_t beta = 0;
    int32_t gamma = 0;
    int32_t delta = 0;

    friend constexpr bool operator==(ShearParams const&, ShearParams const&) = default;
};

namespace detail::warp {

// AVM: DIV_LUT_BITS, DIV_LUT_PREC_BITS; the spec's DIV_LUT_NUM is the table size.
inline constexpr int div_lut_bits = 7;
inline constexpr int div_lut_prec_bits = 9;

// AV2 spec 7.13.3.22, Div_Lut.
inline constexpr std::array<uint16_t, (1 << div_lut_bits) + 1> div_lut{
    // clang-format off
    512, 508, 504, 500, 496, 493, 489, 485, 482, 478, 475, 471, 468, 465, 462,
    458, 455, 452, 449, 446, 443, 440, 437, 434, 431, 428, 426, 423, 420, 417,
    415, 412, 410, 407, 405, 402, 400, 397, 395, 392, 390, 388, 386, 383, 381,
    379, 377, 374, 372, 370, 368, 366, 364, 362, 360, 358, 356, 354, 352, 350,
    349, 347, 345, 343, 341, 340, 338, 336, 334, 333, 331, 329, 328, 326, 324,
    323, 321, 320, 318, 317, 315, 314, 312, 311, 309, 308, 306, 305, 303, 302,
    301, 299, 298, 297, 295, 294, 293, 291, 290, 289, 287, 286, 285, 284, 282,
    281, 280, 279, 278, 277, 275, 274, 273, 272, 271, 270, 269, 267, 266, 265,
    264, 263, 262, 261, 260, 259, 258, 257, 256,
    // clang-format on
};

// Spec Round2 for a non-negative shift: rounds half up (towards +infinity).
[[nodiscard]] constexpr int64_t round2(int64_t value, int n) NY_PRE(n >= 0 && n < 63) {
    if (n < 0 || n >= 63) {
        std::unreachable();
    }
    if (n == 0) {
        return value;
    }
    return (value + (int64_t{1} << (n - 1))) >> n;
}

// Spec Round2Signed: rounds half away from zero.
[[nodiscard]] constexpr int64_t round2_signed(int64_t value, int n) {
    return value >= 0 ? round2(value, n) : -round2(-value, n);
}

[[nodiscard]] constexpr int64_t clip3(int64_t low, int64_t high, int64_t value) {
    return std::clamp(value, low, high);
}

struct Divisor {
    int shift = 0;
    int64_t factor = 0;
};

// AV2 spec 7.13.3.22, resolve divisor: 1 / d ~= factor / 2^shift.
[[nodiscard]] constexpr Divisor resolve_divisor(int64_t d) NY_PRE(d != 0) {
    auto const magnitude = static_cast<uint64_t>(d < 0 ? -d : d);
    int const n = std::bit_width(magnitude) - 1;
    auto const e = static_cast<int64_t>(magnitude - (uint64_t{1} << static_cast<unsigned>(n)));
    int64_t const f = n > div_lut_bits ? round2(e, n - div_lut_bits) : e << (div_lut_bits - n);
    int64_t const factor = div_lut[static_cast<size_t>(f)];
    return Divisor{.shift = n + div_lut_prec_bits, .factor = d < 0 ? -factor : factor};
}

} // namespace detail::warp

// AV2 spec 7.13.3.21, setup_shear. AVM: av2_get_shear_params, without its scaled reference
// case, which the caller decides (`uses_extended_warp`).
[[nodiscard]] constexpr ShearParams setup_shear(WarpModel const& model) NY_PRE(
    warp_model_in_range(model)
) {
    using namespace detail::warp;
    auto const& p = model.params;
    int64_t const max_value = 32767 - (1 << (warp_param_reduce_bits - 1));
    int64_t const alpha0 = clip3(-32768, max_value, int64_t{p[2]} - warpedmodel_one);
    int64_t const beta0 = clip3(-32768, max_value, p[3]);
    Divisor const divisor = resolve_divisor(p[2]);
    int64_t const v = int64_t{p[4]} * warpedmodel_one;
    int64_t const gamma0 =
        clip3(-32768, max_value, round2_signed(v * divisor.factor, divisor.shift));
    int64_t const w = int64_t{p[3]} * p[4];
    int64_t const delta0 = clip3(
        -32768,
        max_value,
        int64_t{p[5]} - round2_signed(w * divisor.factor, divisor.shift) - warpedmodel_one
    );
    auto const reduce = [](int64_t value) {
        return static_cast<int32_t>(
            round2_signed(value, warp_param_reduce_bits) * (1 << warp_param_reduce_bits)
        );
    };
    ShearParams shear{
        .valid = true,
        .alpha = reduce(alpha0),
        .beta = reduce(beta0),
        .gamma = reduce(gamma0),
        .delta = reduce(delta0),
    };
    auto const magnitude = [](int32_t value) {
        return int64_t{value < 0 ? -value : value};
    };
    int64_t const limit = int64_t{3} << warpedmodel_prec_bits;
    if ((4 * magnitude(shear.alpha)) + (7 * magnitude(shear.beta)) >= limit
        || (4 * magnitude(shear.gamma)) + (4 * magnitude(shear.delta)) >= limit) {
        shear.valid = false;
    }
    return shear;
}

// AV2 spec 7.13.3.23, reduce_warp_model. AVM: av2_reduce_warp_model.
[[nodiscard]] WarpModel reduce_warp_model(WarpModel const& model);

// A block of the luma tree: its position in 4x4 units and its size.
struct WarpBlock {
    int mi_row = 0;
    int mi_col = 0;
    BlockSize size = BlockSize::Block8x8;
};

[[nodiscard]] constexpr bool warp_block_valid(WarpBlock const& block) {
    return block.mi_row >= 0 && block.mi_col >= 0 && block.mi_row < (1 << 16)
           && block.mi_col < (1 << 16) && is_valid(block.size);
}

// AV2 spec 7.13.3.23, get_warp_translation: model's params[0] and params[1] replaced so that
// the centre of the block moves by `mv`. AVM: av2_set_warp_translation.
[[nodiscard]] WarpModel set_warp_translation(
    WarpModel const& model,
    WarpBlock block,
    WarpMv mv
) NY_PRE(warp_block_valid(block));

// One CandList entry of spec 7.12.3.2: the centre of a neighbouring block and where its
// motion vector moves it, in 1/8 luma samples of the frame. Row first, as in the spec.
struct WarpSample {
    int32_t src_row = 0;
    int32_t src_col = 0;
    int32_t dst_row = 0;
    int32_t dst_col = 0;
};

// The fit reads at most `least_squares_samples_max` samples. A sample from the spec's find
// warp samples process lies within 512 luma samples of the block centre and moves at most
// 2^16 / 8 samples, which keeps every product inside 64 bits.
[[nodiscard]] constexpr bool local_warp_args_valid(
    std::span<WarpSample const> samples,
    WarpBlock block,
    WarpMv mv
) {
    return samples.size() <= least_squares_samples_max && warp_block_valid(block)
           && mv.row > -(1 << 16) && mv.row < (1 << 16) && mv.col > -(1 << 16)
           && mv.col < (1 << 16);
}

// AV2 spec 7.13.3.23, the warp estimation process after find warp samples: the least squares
// fit of a model to `samples` that moves the centre of `block` by `mv`. The result is reduced
// and carries its translation. AVM: av2_find_projection.
[[nodiscard]] WarpModel estimate_local_warp(
    std::span<WarpSample const> samples,
    WarpBlock block,
    WarpMv mv
) NY_PRE(local_warp_args_valid(samples, block, mv));

// AV2 spec 7.13.3.24 from extendWarpParams on: the model that continues `neighbour` across the
// block's top edge (`neighbour_is_above`) or left edge and moves the centre of the block by
// `mv`. Choosing the neighbour and its parameters is the caller's. AVM: av2_extend_warp_model.
[[nodiscard]] WarpModel extend_warp_model(
    WarpModel const& neighbour,
    bool neighbour_is_above,
    WarpBlock block,
    WarpMv mv
) NY_PRE(warp_block_valid(block));

// ---------------------------------------------------------------------------------------------
// Prediction

// Spec 7.13.3.16. The spec's values do not depend on the bit depth; AVM's 12-bit path uses
// {5, 7} and {5, 9} (see Docs/avm-spec-divergences.md), which the kernels accept too.
struct InterRounding {
    int round0 = 3;
    int round1 = 11;
};

[[nodiscard]] constexpr InterRounding inter_rounding(bool is_compound) {
    return InterRounding{.round0 = 3, .round1 = is_compound ? 7 : 11};
}

[[nodiscard]] constexpr bool inter_rounding_valid(InterRounding rounding) {
    return rounding.round0 >= 1 && rounding.round0 <= 7 && rounding.round1 >= 1
           && rounding.round1 <= 14;
}

// The spec's Preds[refList]: the prediction before the final rounding. With
// `inter_rounding(false)` a value is the predicted sample before Clip1; with
// `inter_rounding(true)` it carries InterPostRound (4) more bits.
using PredValue = int32_t;
using PredView = BasicPlaneView<PredValue>;

// Reference scaling factors of spec 7.13.3.17 (xScale, yScale), in 1 / 2^ref_scale_shift.
// AV2 allows a reference from half to 16 times the frame size, so a factor lies in
// [2^10, 2^15].
struct RefScale {
    int32_t x = 1 << ref_scale_shift;
    int32_t y = 1 << ref_scale_shift;
};

[[nodiscard]] constexpr bool is_scaled(RefScale scale) {
    return scale.x != (1 << ref_scale_shift) || scale.y != (1 << ref_scale_shift);
}

[[nodiscard]] constexpr bool ref_scale_valid(RefScale scale) {
    return scale.x >= (1 << 10) && scale.x <= (1 << 15) && scale.y >= (1 << 10)
           && scale.y <= (1 << 15);
}

// Plane subsampling: 0 for luma, the stream's subsampling for chroma.
struct PlaneSubsampling {
    int x = 0;
    int y = 0;
};

[[nodiscard]] constexpr bool plane_subsampling_valid(PlaneSubsampling sub) {
    return (sub.x == 0 || sub.x == 1) && (sub.y == 0 || sub.y == 1);
}

// Spec 7.13.3.1: whether a block of the plane takes the extended warp filter (skipPred).
[[nodiscard]] constexpr bool uses_extended_warp(
    WarpModel const& model,
    int width,
    int height,
    RefScale scale
) NY_PRE(warp_model_in_range(model)) {
    return !setup_shear(model).valid || width < 8 || height < 8 || is_scaled(scale);
}

// The reference samples one 8x8 unit of an extended warp may read, inclusive, in samples of
// the plane (spec 7.13.3.20, the bounding box). The caller derives it from the unit's motion
// vector; it must lie inside the reference plane.
struct WarpBox {
    int first_x = 0;
    int first_y = 0;
    int last_x = 0;
    int last_y = 0;
};

// Number of 8x8 units, so of boxes, of a block of the plane.
[[nodiscard]] constexpr size_t warp_box_count(int width, int height) {
    return static_cast<size_t>((width + 7) / 8) * static_cast<size_t>((height + 7) / 8);
}

// The block a warp predicts: `pred` holds the spec's Preds[refList] for it, and (x, y) is its
// top left sample in the plane.
struct WarpTarget {
    PredView pred;
    int x = 0;
    int y = 0;
    PlaneSubsampling sub;
};

// `ref` is the whole reference plane; its width and height are the spec's lastX + 1 and
// lastY + 1.
[[nodiscard]] constexpr bool warp_args_valid(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    InterRounding rounding
) {
    PredView const& pred = target.pred;
    return ref.data != nullptr && ref.width > 0 && ref.height > 0 && ref.width < (1 << 16)
           && ref.height < (1 << 16) && pred.data != nullptr && pred.width >= 4 && pred.height >= 4
           && pred.width % 4 == 0 && pred.height % 4 == 0 && target.x >= 0 && target.y >= 0
           && target.x < (1 << 16) && target.y < (1 << 16) && warp_model_in_range(model)
           && plane_subsampling_valid(target.sub) && inter_rounding_valid(rounding);
}

[[nodiscard]] constexpr bool affine_warp_args_valid(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    InterRounding rounding
) {
    return warp_args_valid(ref, model, target, rounding) && target.pred.width >= 8
           && target.pred.height >= 8 && setup_shear(model).valid;
}

// AV2 spec 7.13.3.19, the prediction part of the block warp process, for every 8x8 unit of the
// block. Needs a model whose shear is valid and a block of at least 8x8. AVM:
// av2_highbd_warp_affine_c.
void warp_affine(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    InterRounding rounding
) NY_PRE(affine_warp_args_valid(ref, model, target, rounding));

[[nodiscard]] constexpr bool extended_warp_args_valid(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) {
    return warp_args_valid(ref, model, target, rounding) && ref_scale_valid(scale)
           && boxes.size() == warp_box_count(target.pred.width, target.pred.height);
}

// AV2 spec 7.13.3.20, the extended block warp process, for every 4x4 unit of the block. Each
// unit reads only the box of its 8x8 unit, `boxes` in raster order. AVM:
// av2_ext_highbd_warp_affine_c and av2_ext_highbd_warp_affine_scaled_c.
void warp_extended(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) NY_PRE(extended_warp_args_valid(ref, model, target, scale, boxes, rounding));

// The boxes may be left empty when the block takes the block warp process.
[[nodiscard]] constexpr bool warp_predict_args_valid(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) {
    int const width = target.pred.width;
    int const height = target.pred.height;
    return warp_args_valid(ref, model, target, rounding) && ref_scale_valid(scale)
           && (boxes.size() == warp_box_count(width, height)
               || (boxes.empty() && !uses_extended_warp(model, width, height, scale)));
}

// The warped branch of spec 7.13.3.1 for one reference: the block warp process, or the
// extended one when `uses_extended_warp`. AVM: av2_warp_plane.
void warp_predict(
    ConstPlaneView ref,
    WarpModel const& model,
    WarpTarget const& target,
    RefScale scale,
    std::span<WarpBox const> boxes,
    InterRounding rounding
) NY_PRE(warp_predict_args_valid(ref, model, target, scale, boxes, rounding));

// AV2 spec Warped_Filters (9.5, `warped_filters.h`): 8 taps per phase in 1/64 sample over
// [-3, 4), plus one row that repeats the last.
inline constexpr size_t warped_filter_count = (warpedpixel_prec_shifts * 7) + 1;
extern std::array<std::array<int16_t, 8>, warped_filter_count> const warped_filters;

// AV2 spec Ext_Warped_Filters (9.5, `ext_warped_filters.h`): 6 taps per phase in 1/64 sample.
inline constexpr size_t ext_warped_filter_count = ext_warp_phases + 1;
extern std::array<std::array<int16_t, ext_warp_taps>, ext_warped_filter_count> const
    ext_warped_filters;

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
