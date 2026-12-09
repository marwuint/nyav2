#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Inter/warp.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/convolve.h"
#include "av2/common/scale.h"
#include "av2/common/warped_motion.h"
#include "config/av2_rtcd.h"

// Not in a public header; it is a `T` symbol of libavm.a.
void av2_ext_highbd_warp_affine_scaled_c(
    int32_t const* mat,
    uint16_t const* ref,
    int width,
    int height,
    int stride,
    uint16_t* pred,
    int p_col,
    int p_row,
    int p_width,
    int p_height,
    int p_stride,
    int subsampling_x,
    int subsampling_y,
    int bd,
    ConvolveParams* conv_params,
    struct scale_factors const* sf,
    int use_warp_bd_box,
    PadBlock* warp_bd_box
);
}

namespace {

using nyav2::BitDepth;
using nyav2::BlockSize;
using nyav2::ConstPlaneView;
using nyav2::InterPred;
using nyav2::InterPredView;
using nyav2::InterRounding;
using nyav2::Mv;
using nyav2::PlaneSubsampling;
using nyav2::RefScale;
using nyav2::Sample;
using nyav2::ShearParams;
using nyav2::WarpBlock;
using nyav2::WarpBox;
using nyav2::WarpModel;
using nyav2::WarpSample;

constexpr int32_t one = nyav2::warpedmodel_one;

int uniform(std::mt19937& rng, int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

WarpedMotionParams to_avm(WarpModel const& model, TransformationType type = AFFINE) {
    WarpedMotionParams wm = default_warp_params;
    std::ranges::copy(model.params, wm.wmmat);
    wm.wmmat[6] = 0;
    wm.wmmat[7] = 0;
    wm.wmtype = type;
    return wm;
}

WarpModel from_avm(WarpedMotionParams const& wm) {
    WarpModel model;
    std::copy_n(wm.wmmat, 6, model.params.begin());
    return model;
}

BLOCK_SIZE to_avm(BlockSize size) {
    return static_cast<BLOCK_SIZE>(nyav2::to_index(size));
}

// Model families. Near identity models mostly pass the shear check, full range ones mostly
// fail it, the extremes sit on the range limits, and reduced ones are what the decoder stores.
enum class ModelKind : uint8_t {
    NearIdentity,
    FullRange,
    Extremes,
    Reduced,
    RotZoom,
};
constexpr int model_kind_count = 5;

int32_t offset_of(std::mt19937& rng, ModelKind kind) {
    switch (kind) {
    case ModelKind::NearIdentity:
        return uniform(rng, -2048, 2048);
    case ModelKind::Extremes: {
        constexpr std::array<int32_t, 9> values{
            -(1 << 15),
            -(1 << 15) + 1,
            -32704,
            -1,
            0,
            1,
            32704,
            32735,
            1 << 15,
        };
        return values[static_cast<size_t>(uniform(rng, 0, values.size() - 1))];
    }
    default:
        return uniform(rng, -(1 << 15), 1 << 15);
    }
}

// Translation left at 0; callers set it.
WarpModel random_matrix(std::mt19937& rng, ModelKind kind) {
    WarpModel model;
    for (size_t i = 2; i < 6; ++i) {
        model.params[i] = ((i == 2 || i == 5) ? one : 0) + offset_of(rng, kind);
    }
    if (kind == ModelKind::RotZoom) {
        model = nyav2::rot_zoom_model(0, 0, model.params[2], model.params[3]);
    }
    if (kind == ModelKind::Reduced) {
        model = nyav2::reduce_warp_model(model);
    }
    return model;
}

// ---------------------------------------------------------------------------------------------
// Tables

int test_tables() {
    int checked = 0;
    for (size_t r = 0; r < nyav2::warped_filter_count; ++r) {
        for (size_t t = 0; t < 8; ++t) {
            CHECK(nyav2::warped_filters[r][t] == av2_warped_filter[r][t]);
            ++checked;
        }
    }
    for (size_t r = 0; r < nyav2::ext_warped_filter_count; ++r) {
        for (size_t t = 0; t < EXT_WARP_STORAGE_TAPS; ++t) {
            int16_t const ours =
                t < nyav2::ext_warp_taps ? nyav2::ext_warped_filters[r][t] : int16_t{0};
            CHECK(ours == av2_ext_warped_filter[r][t]);
            ++checked;
        }
    }
    CHECK(nyav2::warped_filter_count == static_cast<size_t>((WARPEDPIXEL_PREC_SHIFTS * 7) + 1));
    CHECK(nyav2::ext_warp_taps == EXT_WARP_TAPS);
    CHECK(nyav2::warpedmodel_prec_bits == WARPEDMODEL_PREC_BITS);
    CHECK(nyav2::warp_param_reduce_bits == WARP_PARAM_REDUCE_BITS);
    CHECK(nyav2::warpedmodel_trans_clamp == WARPEDMODEL_TRANS_CLAMP);
    CHECK(nyav2::ls_mv_max == 256);
    CHECK(nyav2::least_squares_samples_max == LEAST_SQUARES_SAMPLES_MAX);
    for (size_t i = 0; i < nyav2::detail::warp::div_lut.size(); ++i) {
        CHECK(nyav2::detail::warp::div_lut[i] == div_lut[i]);
    }
    return checked;
}

// ---------------------------------------------------------------------------------------------
// Shear

struct ShearCoverage {
    int valid = 0;
    int invalid_horizontal = 0; // 4|alpha| + 7|beta| too large
    int invalid_vertical = 0; // 4|gamma| + 4|delta| too large
    int clamped_high = 0; // a parameter at the top of the 16-bit range
    int clamped_low = 0;
};

void check_shear(WarpModel const& model, TransformationType type, ShearCoverage& coverage) {
    ShearParams const ours = nyav2::setup_shear(model);
    WarpedMotionParams wm = to_avm(model, type);
    av2_get_shear_params(&wm, nullptr);
    CHECK(ours.alpha == wm.alpha);
    CHECK(ours.beta == wm.beta);
    CHECK(ours.gamma == wm.gamma);
    CHECK(ours.delta == wm.delta);
    CHECK(ours.valid == wm.use_affine_filter);
    if (ours.valid) {
        ++coverage.valid;
    } else {
        int64_t const limit = int64_t{3} << 16;
        auto const mag = [](int32_t v) {
            return int64_t{std::abs(v)};
        };
        coverage.invalid_horizontal += (4 * mag(ours.alpha)) + (7 * mag(ours.beta)) >= limit;
        coverage.invalid_vertical += (4 * mag(ours.gamma)) + (4 * mag(ours.delta)) >= limit;
    }
    for (int32_t const v : {ours.alpha, ours.beta, ours.gamma, ours.delta}) {
        coverage.clamped_high += v == 32704;
        coverage.clamped_low += v == -32768;
    }
}

int test_shear(std::mt19937& rng) {
    ShearCoverage coverage;
    int cases = 0;
    for (int kind = 0; kind < model_kind_count; ++kind) {
        for (int n = 0; n < 40000; ++n) {
            WarpModel model = random_matrix(rng, static_cast<ModelKind>(kind));
            model.params[0] = uniform(rng, -(1 << 27), 1 << 27);
            model.params[1] = uniform(rng, -(1 << 27), 1 << 27);
            check_shear(model, AFFINE, coverage);
            ++cases;
        }
    }
    // The identity and the corners of the range.
    check_shear(nyav2::default_warp_model, AFFINE, coverage);
    for (int mask = 0; mask < 256; ++mask) {
        WarpModel model;
        for (size_t i = 2; i < 6; ++i) {
            int const pick = (mask >> (2 * (i - 2))) & 3;
            int32_t const offset = pick == 0 ? -(1 << 15) : (pick == 1 ? 0 : (1 << 15));
            model.params[i] = ((i == 2 || i == 5) ? one : 0) + offset;
        }
        check_shear(model, AFFINE, coverage);
        ++cases;
    }
    CHECK(coverage.valid > 0);
    CHECK(coverage.invalid_horizontal > 0);
    CHECK(coverage.invalid_vertical > 0);
    CHECK(coverage.clamped_high > 0);
    CHECK(coverage.clamped_low > 0);
    std::println(
        "  shear: {} valid, {} fail alpha/beta, {} fail gamma/delta",
        coverage.valid,
        coverage.invalid_horizontal,
        coverage.invalid_vertical
    );
    return cases;
}

// ---------------------------------------------------------------------------------------------
// reduce_warp_model, set_warp_translation

int test_reduce(std::mt19937& rng) {
    int cases = 0;
    int clamped = 0;
    for (int n = 0; n < 200000; ++n) {
        WarpModel model;
        int const range = n % 3 == 0 ? (1 << 30) : (n % 3 == 1 ? (1 << 16) : (1 << 12));
        for (int32_t& p : model.params) {
            p = uniform(rng, -range, range);
        }
        model.params[2] += one;
        model.params[5] += one;
        WarpModel const ours = nyav2::reduce_warp_model(model);
        WarpedMotionParams wm = to_avm(model);
        av2_reduce_warp_model(&wm);
        CHECK(ours == from_avm(wm));
        CHECK(av2_is_warp_model_reduced(&wm));
        clamped += std::abs(ours.params[3]) == 32704;
        ++cases;
    }
    CHECK(clamped > 0);
    return cases;
}

Mv random_mv(std::mt19937& rng) {
    int const range = uniform(rng, 0, 1) == 0 ? 512 : (1 << 16) - 1;
    return Mv{uniform(rng, -range, range), uniform(rng, -range, range)};
}

WarpBlock random_block(std::mt19937& rng, BlockSize size) {
    int const range = uniform(rng, 0, 1) == 0 ? 64 : 4095;
    return WarpBlock{uniform(rng, 0, range), uniform(rng, 0, range), size};
}

int test_translation(std::mt19937& rng) {
    int cases = 0;
    int clamped = 0;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        for (int n = 0; n < 4000; ++n) {
            WarpModel const model =
                random_matrix(rng, static_cast<ModelKind>(n % model_kind_count));
            WarpBlock const block = random_block(rng, size);
            Mv const mv = random_mv(rng);
            WarpModel const ours = nyav2::set_warp_translation(model, block, mv);
            WarpedMotionParams wm = to_avm(model);
            av2_set_warp_translation(
                block.mi_row,
                block.mi_col,
                to_avm(size),
                {mv.row, mv.col},
                &wm
            );
            CHECK(ours == from_avm(wm));
            clamped += std::abs(ours.params[0]) >= (1 << 27) - 64;
            ++cases;
        }
    }
    CHECK(clamped > 0);
    return cases;
}

// ---------------------------------------------------------------------------------------------
// Least squares fit

struct FitCoverage {
    int det_zero = 0;
    int shift_negative = 0; // det < 128: the divisor is scaled up instead of the shift
    int excluded = 0; // a sample dropped by the LS_MV_MAX test
    int reduced_clamp = 0; // a parameter clamped by reduce_warp_model
    int full = 0; // LEAST_SQUARES_SAMPLES_MAX samples
};

// Test-side copy of the spec's matrix sums, for the coverage counters only.
int64_t spec_det(std::span<WarpSample const> samples, WarpBlock block, Mv mv, int& excluded) {
    int64_t const mid_y = (block.mi_row * 4) + (nyav2::block_height_mi(block.size) * 2) - 1;
    int64_t const mid_x = (block.mi_col * 4) + (nyav2::block_width_mi(block.size) * 2) - 1;
    auto const product = [](int64_t a, int64_t b) {
        return ((a * b) >> 2) + a + b;
    };
    int64_t a00 = 0;
    int64_t a01 = 0;
    int64_t a11 = 0;
    for (WarpSample const& s : samples) {
        int64_t const sy = s.src_row - (mid_y * 8);
        int64_t const sx = s.src_col - (mid_x * 8);
        int64_t const dy = s.dst_row - (mid_y * 8) - mv.row;
        int64_t const dx = s.dst_col - (mid_x * 8) - mv.col;
        if (std::abs(sx - dx) < 256 && std::abs(sy - dy) < 256) {
            a00 += product(sx, sx) + 8;
            a01 += product(sx, sy) + 4;
            a11 += product(sy, sy) + 8;
        } else {
            ++excluded;
        }
    }
    return (a00 * a11) - (a01 * a01);
}

// A neighbour centre as the spec's find warp samples process places it: a block of up to 256
// samples whose centre lies above, left of, or at a corner of the current block.
WarpSample random_sample(std::mt19937& rng, WarpBlock block, Mv mv, int style) {
    int const bw = nyav2::block_width(block.size);
    int const bh = nyav2::block_height(block.size);
    int const nw = 4 << uniform(rng, 0, 6);
    int const nh = 4 << uniform(rng, 0, 6);
    int row = 0;
    int col = 0;
    if (uniform(rng, 0, 1) == 0) { // above
        row = (block.mi_row * 4) - (nh / 2) - 1;
        col = (block.mi_col * 4) + uniform(rng, -nw / 2, bw + (nw / 2)) - 1;
    } else { // left
        col = (block.mi_col * 4) - (nw / 2) - 1;
        row = (block.mi_row * 4) + uniform(rng, -nh / 2, bh + (nh / 2)) - 1;
    }
    WarpSample sample{row * 8, col * 8, 0, 0};
    // Motion close to the block's (style 0), anywhere (style 1), or tiny positions (style 2).
    int const spread =
        style == 1 ? (1 << 12) : uniform(rng, 0, uniform(rng, 0, 7) == 0 ? 400 : 120);
    if (style == 2) {
        int64_t const mid_y = (block.mi_row * 4) + (bh / 2) - 1;
        int64_t const mid_x = (block.mi_col * 4) + (bw / 2) - 1;
        sample.src_row = static_cast<int32_t>((mid_y * 8) + uniform(rng, -2, 2));
        sample.src_col = static_cast<int32_t>((mid_x * 8) + uniform(rng, -2, 2));
    }
    sample.dst_row = sample.src_row + mv.row + uniform(rng, -spread, spread);
    sample.dst_col = sample.src_col + mv.col + uniform(rng, -spread, spread);
    return sample;
}

int test_fit(std::mt19937& rng) {
    FitCoverage coverage;
    int cases = 0;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        for (int n = 0; n < 6000; ++n) {
            WarpBlock block = random_block(rng, size);
            block.mi_row += 64; // room for neighbours above and to the left
            block.mi_col += 64;
            Mv const mv = random_mv(rng);
            int const count = uniform(rng, 0, nyav2::least_squares_samples_max);
            int const style = n % 3;
            std::vector<WarpSample> samples;
            for (int i = 0; i < count; ++i) {
                samples.push_back(random_sample(rng, block, mv, style));
            }
            if (n % 50 == 0 && count >= 2) { // a repeated sample, often a singular matrix
                std::fill(samples.begin() + 1, samples.end(), samples[0]);
            }
            WarpModel const ours = nyav2::estimate_local_warp(samples, block, mv);

            // AVM takes positions relative to the block's top left sample, x first.
            std::vector<int> pts(static_cast<size_t>(2 * count));
            std::vector<int> pts_inref(static_cast<size_t>(2 * count));
            int const origin_x = block.mi_col * 4 * 8;
            int const origin_y = block.mi_row * 4 * 8;
            for (size_t i = 0; i < samples.size(); ++i) {
                pts[2 * i] = samples[i].src_col - origin_x;
                pts[(2 * i) + 1] = samples[i].src_row - origin_y;
                pts_inref[2 * i] = samples[i].dst_col - origin_x;
                pts_inref[(2 * i) + 1] = samples[i].dst_row - origin_y;
            }
            WarpedMotionParams wm = default_warp_params;
            av2_find_projection(
                count,
                pts.data(),
                pts_inref.data(),
                to_avm(size),
                MV{mv.row, mv.col},
                &wm,
                block.mi_row,
                block.mi_col,
                nullptr
            );
            WarpModel const theirs = from_avm(wm);
            CHECK(ours == theirs);
            if (ours != theirs) {
                std::println(stderr, "  fit mismatch: size {} count {} style {}", s, count, style);
            }
            // AVM derives the shear of the fitted model too.
            ShearParams const shear = nyav2::setup_shear(ours);
            CHECK(shear.valid == wm.use_affine_filter);
            CHECK(shear.alpha == wm.alpha && shear.delta == wm.delta);

            int excluded = 0;
            int64_t const det = spec_det(samples, block, mv, excluded);
            coverage.det_zero += det == 0;
            coverage.shift_negative += det != 0 && std::abs(det) < 128;
            coverage.excluded += excluded > 0 && det != 0;
            coverage.full += count == nyav2::least_squares_samples_max && det != 0;
            for (size_t i = 2; i < 6; ++i) {
                int32_t const offset = ours.params[i] - ((i == 2 || i == 5) ? one : 0);
                coverage.reduced_clamp += std::abs(offset) == 32704;
            }
            ++cases;
        }
    }
    CHECK(coverage.det_zero > 0);
    CHECK(coverage.shift_negative > 0);
    CHECK(coverage.excluded > 0);
    CHECK(coverage.reduced_clamp > 0);
    CHECK(coverage.full > 0);
    std::println(
        "  fit: det 0 {}, det < 128 {}, with excluded samples {}, clamped {}",
        coverage.det_zero,
        coverage.shift_negative,
        coverage.excluded,
        coverage.reduced_clamp
    );
    return cases;
}

int test_extend(std::mt19937& rng) {
    int cases = 0;
    int invalid = 0;
    for (size_t s = 0; s < nyav2::block_size_count; ++s) {
        auto const size = static_cast<BlockSize>(s);
        for (int n = 0; n < 4000; ++n) {
            WarpBlock const block = random_block(rng, size);
            Mv const mv = random_mv(rng);
            // The neighbour's model as the decoder stores it: reduced, with a translation.
            WarpModel neighbour = nyav2::reduce_warp_model(
                random_matrix(rng, static_cast<ModelKind>(n % model_kind_count))
            );
            neighbour =
                nyav2::set_warp_translation(neighbour, random_block(rng, size), random_mv(rng));
            bool const above = (n & 1) != 0;
            WarpModel const ours = nyav2::extend_warp_model(neighbour, above, block, mv);
            WarpedMotionParams const wn = to_avm(neighbour);
            WarpedMotionParams wm{};
            MV const center{mv.row, mv.col};
            av2_extend_warp_model(
                above,
                to_avm(size),
                &center,
                block.mi_row,
                block.mi_col,
                &wn,
                &wm,
                nullptr
            );
            CHECK(ours == from_avm(wm));
            invalid += !nyav2::setup_shear(ours).valid;
            ++cases;
        }
    }
    CHECK(invalid > 0);
    return cases;
}

// ---------------------------------------------------------------------------------------------
// Prediction

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array<PlaneSubsampling, 4> subsamplings = {
    PlaneSubsampling{0, 0},
    PlaneSubsampling{1, 1},
    PlaneSubsampling{1, 0},
    PlaneSubsampling{0, 1},
};

struct PredCoverage {
    int affine = 0;
    int ext_shear = 0; // extended because the shear is invalid
    int ext_small = 0; // extended because the block is under 8 samples on a side
    int ext_scaled = 0;
    int partial_box = 0; // a box smaller than the plane
    int clipped = 0; // a non-compound output Clip1 changes
};

struct Plane {
    int width = 0;
    int height = 0;
    std::vector<Sample> samples;

    [[nodiscard]] ConstPlaneView view() const {
        return {samples.data(), width, width, height};
    }
};

Plane random_plane(std::mt19937& rng, int width, int height, BitDepth depth, int pattern) {
    int const max = nyav2::max_sample(depth);
    Plane plane{width, height, std::vector<Sample>(static_cast<size_t>(width * height))};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int v = 0;
            switch (pattern) {
            case 0:
                v = max;
                break;
            case 1:
                v = ((x + y) & 1) != 0 ? max : 0;
                break;
            case 2:
                v = (rng() & 1U) != 0 ? max : 0;
                break;
            default:
                v = uniform(rng, 0, max);
            }
            plane.samples[static_cast<size_t>((y * width) + x)] = static_cast<Sample>(v);
        }
    }
    return plane;
}

// AVM's conversion of our rounding: the vertical pass leaves 2^(bd + 14 - r0 - r1) plus half
// that as an offset in its compound buffer.
int compound_offset(int bd, InterRounding r) {
    int const bits = bd + (2 * FILTER_BITS) - r.round0 - r.round1;
    return (1 << bits) + (1 << (bits - 1));
}

struct PredCase {
    WarpModel model;
    bool rot_zoom = false;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    PlaneSubsampling sub;
    RefScale scale;
    // Luma frame sizes that give `scale` (spec is_scaled, AVM av2_setup_scale_factors_for_frame).
    int frame_width = 64;
    int frame_height = 64;
    int ref_frame_width = 64;
    int ref_frame_height = 64;
    std::vector<WarpBox> boxes;
};

int scale_factor(int ref_size, int size) {
    return ((ref_size << nyav2::ref_scale_shift) + (size / 2)) / size;
}

// Our prediction against AVM's `_c` kernels (picked as av2_highbd_warp_plane picks them), in
// both the single reference and the compound rounding, and through av2_warp_plane itself.
void check_prediction(
    Plane const& ref,
    PredCase const& c,
    BitDepth depth,
    bool compound,
    PredCoverage& coverage
) {
    int const bd = nyav2::bit_count(depth);
    // Our rounding is AVM's (get_conv_params_no_round) at every bit depth, and the spec's at
    // 8 and 10 bits.
    std::vector<CONV_BUF_TYPE> conv(static_cast<size_t>(c.width * c.height));
    ConvolveParams conv_params =
        get_conv_params_no_round(0, 0, conv.data(), c.width, compound ? 1 : 0, bd);
    InterRounding const rounding = nyav2::inter_rounding(depth, compound);
    CHECK(rounding.round0 == conv_params.round_0 && rounding.round1 == conv_params.round_1);
    if (depth != BitDepth::Twelve) {
        CHECK(rounding.round0 == 3 && rounding.round1 == (compound ? 7 : 11));
    }

    std::vector<InterPred> ours(static_cast<size_t>(c.width * c.height), -12345);
    InterPredView const pred{ours.data(), c.width, c.width, c.height};
    bool const ext = nyav2::uses_extended_warp(c.model, c.width, c.height, c.scale);
    nyav2::warp_predict(
        ref.view(),
        c.model,
        nyav2::WarpTarget{.pred = pred, .x = c.x, .y = c.y, .sub = c.sub},
        c.scale,
        c.boxes,
        rounding
    );

    WarpedMotionParams wm = to_avm(c.model, c.rot_zoom ? ROTZOOM : AFFINE);
    scale_factors sf{};
    av2_setup_scale_factors_for_frame(
        &sf,
        c.ref_frame_width,
        c.ref_frame_height,
        c.frame_width,
        c.frame_height
    );
    CHECK(sf.x_scale_fp == c.scale.x && sf.y_scale_fp == c.scale.y);
    av2_get_shear_params(&wm, &sf);
    if (c.rot_zoom) { // the warp rebuilds params 4 and 5 of a ROTZOOM model from 2 and 3
        wm.wmmat[4] = 12345;
        wm.wmmat[5] = -999;
    }
    std::array<PadBlock, MAX_WARP_BD_SQ> boxes{};
    size_t const per_row = static_cast<size_t>((c.width + 7) / 8);
    for (size_t i = 0; i < c.boxes.size(); ++i) {
        WarpBox const& b = c.boxes[i];
        boxes[((i / per_row) * MAX_WARP_BD_SIZE) + (i % per_row)] =
            PadBlock{b.first_x, b.last_x + 1, b.first_y, b.last_y + 1};
    }

    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint16_t> theirs(static_cast<size_t>(c.width * c.height), 0xBEEF);
        std::ranges::fill(conv, CONV_BUF_TYPE{0xBEEF});
        WarpedMotionParams w = wm;
        if (pass == 0) {
            if (w.wmtype == ROTZOOM) {
                w.wmmat[5] = w.wmmat[2];
                w.wmmat[4] = -w.wmmat[3];
            }
            bool const scaled = av2_is_scaled(&sf) != 0;
            if (!w.use_affine_filter || c.width < 8 || c.height < 8 || scaled) {
                CHECK(ext);
                if (scaled) {
                    av2_ext_highbd_warp_affine_scaled_c(
                        w.wmmat,
                        ref.samples.data(),
                        ref.width,
                        ref.height,
                        ref.width,
                        theirs.data(),
                        c.x,
                        c.y,
                        c.width,
                        c.height,
                        c.width,
                        c.sub.x,
                        c.sub.y,
                        bd,
                        &conv_params,
                        &sf,
                        1,
                        boxes.data()
                    );
                } else {
                    av2_ext_highbd_warp_affine_c(
                        w.wmmat,
                        ref.samples.data(),
                        ref.width,
                        ref.height,
                        ref.width,
                        theirs.data(),
                        c.x,
                        c.y,
                        c.width,
                        c.height,
                        c.width,
                        c.sub.x,
                        c.sub.y,
                        bd,
                        &conv_params,
                        1,
                        boxes.data()
                    );
                }
            } else {
                CHECK(!ext);
                av2_highbd_warp_affine_c(
                    w.wmmat,
                    ref.samples.data(),
                    ref.width,
                    ref.height,
                    ref.width,
                    theirs.data(),
                    c.x,
                    c.y,
                    c.width,
                    c.height,
                    c.width,
                    c.sub.x,
                    c.sub.y,
                    bd,
                    &conv_params,
                    w.alpha,
                    w.beta,
                    w.gamma,
                    w.delta
                );
            }
        } else {
            // The library entry point, through AVM's dispatch (SIMD where the CPU has it).
            av2_warp_plane(
                &w,
                bd,
                ref.samples.data(),
                ref.width,
                ref.height,
                ref.width,
                theirs.data(),
                c.x,
                c.y,
                c.width,
                c.height,
                c.width,
                c.sub.x,
                c.sub.y,
                &conv_params,
                &sf,
                ext ? 1 : 0,
                boxes.data()
            );
        }

        int const max = nyav2::max_sample(depth);
        int const offset = compound_offset(bd, rounding);
        int mismatches = 0;
        for (size_t i = 0; i < ours.size(); ++i) {
            int const expected =
                compound ? static_cast<int>(conv[i]) - offset : static_cast<int>(theirs[i]);
            int const got = compound ? ours[i] : std::clamp(ours[i], 0, max);
            if (got != expected) {
                ++mismatches;
            }
            if (!compound && pass == 0) {
                coverage.clipped += got != ours[i];
            }
        }
        CHECK(mismatches == 0);
        if (mismatches != 0) {
            std::println(
                stderr,
                "  prediction mismatch ({} of {}): pass {} bd {} {}x{} at ({}, {}) sub {}{} ext {} "
                "compound {} scaled {} rotzoom {}",
                mismatches,
                ours.size(),
                pass,
                bd,
                c.width,
                c.height,
                c.x,
                c.y,
                c.sub.x,
                c.sub.y,
                ext,
                compound,
                nyav2::is_scaled(c.scale),
                c.rot_zoom
            );
        }
    }

    if (!ext) {
        ++coverage.affine;
    } else if (nyav2::is_scaled(c.scale)) {
        ++coverage.ext_scaled;
    } else if (c.width < 8 || c.height < 8) {
        ++coverage.ext_small;
    } else {
        ++coverage.ext_shear;
    }
}

WarpBox random_box(std::mt19937& rng, Plane const& ref, PredCoverage& coverage) {
    if (uniform(rng, 0, 2) == 0) {
        return WarpBox{0, 0, ref.width - 1, ref.height - 1};
    }
    ++coverage.partial_box;
    int const x0 = uniform(rng, 0, ref.width - 1);
    int const y0 = uniform(rng, 0, ref.height - 1);
    return WarpBox{x0, y0, uniform(rng, x0, ref.width - 1), uniform(rng, y0, ref.height - 1)};
}

int test_prediction(std::mt19937& rng) {
    PredCoverage coverage;
    int cases = 0;
    for (BitDepth const depth : depths) {
        for (PlaneSubsampling const sub : subsamplings) {
            for (size_t s = 0; s < nyav2::block_size_count; ++s) {
                auto const size = static_cast<BlockSize>(s);
                int const width = nyav2::block_width(size) >> sub.x;
                int const height = nyav2::block_height(size) >> sub.y;
                if (width < 4 || height < 4) {
                    continue; // the spec predicts such chroma at a merged block size
                }
                for (int n = 0; n < 8; ++n) {
                    int const pattern = n < 3 ? n : 3;
                    int const luma_w = uniform(rng, 16, 300);
                    int const luma_h = uniform(rng, 16, 300);
                    PredCase c;
                    c.sub = sub;
                    c.width = width;
                    c.height = height;
                    c.frame_width = luma_w;
                    c.frame_height = luma_h;
                    c.ref_frame_width = luma_w;
                    c.ref_frame_height = luma_h;
                    if (n == 7) { // a scaled reference, from half to 16 times the frame
                        c.ref_frame_width = uniform(rng, (luma_w + 15) / 16, 2 * luma_w);
                        c.ref_frame_height = uniform(rng, (luma_h + 15) / 16, 2 * luma_h);
                        c.scale = RefScale{
                            scale_factor(c.ref_frame_width, luma_w),
                            scale_factor(c.ref_frame_height, luma_h),
                        };
                    }
                    int const ref_w = (c.ref_frame_width + sub.x) >> sub.x;
                    int const ref_h = (c.ref_frame_height + sub.y) >> sub.y;
                    Plane const ref =
                        random_plane(rng, std::max(ref_w, 1), std::max(ref_h, 1), depth, pattern);

                    // The block's luma position, in 4x4 units, on or near the frame.
                    WarpBlock const block{
                        uniform(rng, 0, (luma_h / 4) + 2) & ~((nyav2::block_height_mi(size)) - 1),
                        uniform(rng, 0, (luma_w / 4) + 2) & ~((nyav2::block_width_mi(size)) - 1),
                        size,
                    };
                    c.x = (block.mi_col * 4) >> sub.x;
                    c.y = (block.mi_row * 4) >> sub.y;
                    auto const kind = static_cast<ModelKind>(n % model_kind_count);
                    c.rot_zoom = kind == ModelKind::RotZoom;
                    Mv mv = random_mv(rng);
                    if (n % 2 == 0) {
                        mv = Mv{uniform(rng, -256, 256), uniform(rng, -256, 256)};
                    }
                    c.model = nyav2::set_warp_translation(random_matrix(rng, kind), block, mv);
                    for (size_t b = 0; b < nyav2::warp_box_count(width, height); ++b) {
                        c.boxes.push_back(random_box(rng, ref, coverage));
                    }
                    check_prediction(ref, c, depth, false, coverage);
                    check_prediction(ref, c, depth, true, coverage);
                    cases += 2;
                }
            }
        }
    }
    CHECK(coverage.affine > 0);
    CHECK(coverage.ext_shear > 0);
    CHECK(coverage.ext_small > 0);
    CHECK(coverage.ext_scaled > 0);
    CHECK(coverage.partial_box > 0);
    CHECK(coverage.clipped > 0);
    std::println(
        "  prediction: affine {}, extended for shear {}, small {}, scaled {}",
        coverage.affine,
        coverage.ext_shear,
        coverage.ext_small,
        coverage.ext_scaled
    );
    return cases;
}

} // namespace

int main() {
    av2_rtcd();
    std::mt19937 rng(20261209);
    int const tables = test_tables();
    int const shear = test_shear(rng);
    int const reduce = test_reduce(rng);
    int const translation = test_translation(rng);
    int const fit = test_fit(rng);
    int const extend = test_extend(rng);
    int const prediction = test_prediction(rng);
    std::println(
        "warp_oracle: tables {}, shear {}, reduce {}, translation {}, fit {}, extend {}, "
        "prediction {}",
        tables,
        shear,
        reduce,
        translation,
        fit,
        extend,
        prediction
    );
    return check_result();
}
