// Whole compound blocks through the Inter headers, against AVM's block prediction:
// - convolve twice, then COMPOUND_AVERAGE (equal and CWP weights): `predict_inter_compound`
//   twice and `compound_average` against `av2_make_inter_predictor` storing the first
//   prediction and averaging the second onto it;
// - convolve twice, then a wedge blend: `wedge_mask` and `blend_compound` against
//   `make_masked_inter_predictor` with COMPOUND_WEDGE, which predicts the second reference and
//   blends it with the stored first;
// - convolve twice, then a difference weight blend (luma, where AVM builds that mask):
//   `diff_weight_mask` and `blend_compound` against COMPOUND_DIFFWTD;
// - warp plus convolve, then COMPOUND_AVERAGE: `warp_predict` for the first reference
//   (block and extended warp) against `av2_make_inter_predictor` in WARP_PRED mode.
// Luma and 4:2:0 and 4:2:2 chroma, every block size that carries a wedge, every filter, 8, 10
// and 12 bits, vectors inside the reference and across its edges. The intermediate of every
// case passes from one kernel to the next as `InterPred`, with no conversion; AVM's offset
// appears only on AVM's side. Coverage counters fail the test when a tracked case is never
// reached. AVM's rtcd is pinned to C with AVM_SIMD_CAPS=0.

#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/masks.hpp"
#include "Inter/warp.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/blockd.h"
#include "av2/common/convolve.h"
#include "av2/common/filter.h"
#include "av2/common/reconinter.h"
#include "av2/common/scale.h"
#include "av2/common/warped_motion.h"
#include "avm_dsp/blend.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"

// av2/encoder/reconinter_enc.h, declared here to keep the encoder headers out.
void av2_enc_calc_subpel_params(
    const MV* src_mv,
    InterPredParams* inter_pred_params,
    MACROBLOCKD* xd,
    int mi_x,
    int mi_y,
    int ref,
    int use_optflow_refinement,
    uint16_t** mc_buf,
    uint16_t** pre,
    SubpelParams* subpel_params,
    int* src_stride
);
}

namespace {

using nyav2::BitDepth;
using nyav2::BlockSize;
using nyav2::ConstInterPredView;
using nyav2::ConstPlaneView;
using nyav2::InterPred;
using nyav2::InterPredView;
using nyav2::Mv;
using nyav2::PlaneSubsampling;
using nyav2::PlaneView;
using nyav2::Sample;
using Filter = nyav2::InterpFilter;

static_assert(nyav2::block_size_count == BLOCK_SIZES_ALL);
static_assert(nyav2::mask_weight_max == AVM_BLEND_A64_MAX_ALPHA);

constexpr std::array depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array<PlaneSubsampling, 3> planes = {{{0, 0}, {1, 1}, {1, 0}}};
constexpr std::array filters = {
    Filter::EightTap,
    Filter::EightTapSmooth,
    Filter::EightTapSharp,
    Filter::Bilinear,
};
constexpr std::array cwp_weights = {8, 12, 4, 10, 6, 20, -4, 18};

// Luma frame size, a multiple of 8 that holds the largest wedge block (64x64) twice.
constexpr int frame_width = 160;
constexpr int frame_height = 144;

// AVM reads up to AVM_INTERP_EXTEND + block side + 3 samples beyond the frame after its
// vector clamp; the border covers that for a 64 block.
constexpr int avm_border = 96;

int uniform(std::mt19937& rng, int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

// A coded plane with a border replicated from the coded edge, as AVM's frame buffers are.
struct Reference {
    int width = 0;
    int height = 0;
    int stride = 0;
    std::vector<Sample> samples;

    Reference(int w, int h, BitDepth depth, std::mt19937& rng)
        : width(w)
        , height(h)
        , stride(w + (2 * avm_border))
        , samples(static_cast<size_t>(stride) * static_cast<size_t>(h + (2 * avm_border))) {
        int const top = nyav2::max_sample(depth);
        // Random samples, with runs at both ends of the range so the sharp kernels overshoot.
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                int const kind = ((r / 8) + (c / 8)) % 3;
                int const v = kind == 0 ? uniform(rng, 0, top) : (uniform(rng, 0, 1) * top);
                at(c, r) = static_cast<Sample>(v);
            }
        }
        for (int r = -avm_border; r < height + avm_border; ++r) {
            for (int c = -avm_border; c < width + avm_border; ++c) {
                at(c, r) = at(std::clamp(c, 0, width - 1), std::clamp(r, 0, height - 1));
            }
        }
    }

    Sample& at(int x, int y) {
        return samples[static_cast<size_t>(((y + avm_border) * stride) + x + avm_border)];
    }

    [[nodiscard]] uint16_t* origin() {
        return samples.data() + (static_cast<ptrdiff_t>(avm_border) * stride) + avm_border;
    }

    // Ours sees the coded plane only, never the border.
    [[nodiscard]] ConstPlaneView coded() {
        return {origin(), stride, width, height};
    }
};

// One plane of a block: its position and size in the plane, the luma block size, the vector.
struct Block {
    BlockSize size = BlockSize::Block8x8;
    PlaneSubsampling sub;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    Mv mv;
    Filter filter = Filter::EightTap;

    [[nodiscard]] size_t count() const {
        return static_cast<size_t>(w) * static_cast<size_t>(h);
    }

    [[nodiscard]] int plane() const {
        return sub.x + sub.y == 0 ? 0 : 1;
    }
};

template<typename T>
nyav2::BasicPlaneView<T> view(std::vector<T>& v, Block const& b) {
    return {v.data(), b.w, b.w, b.h};
}

template<typename T>
nyav2::BasicPlaneView<T const> cview(std::vector<T> const& v, Block const& b) {
    return {v.data(), b.w, b.w, b.h};
}

// ---------------------------------------------------------------------------------------
// AVM's side.

// What av2_make_inter_predictor needs for one reference, at stable addresses.
struct AvmPrediction {
    scale_factors sf{};
    buf_2d buf{};
    InterPredParams params{};
    MACROBLOCKD xd{};
    SubpelParams subpel{};
    uint16_t* pre = nullptr;
    int pre_stride = 0;
};

// The translational prediction of `block` from `ref`, as reference `ref_index` of a compound
// block, into the compound buffer `d16`.
std::unique_ptr<AvmPrediction> avm_prepare(
    Reference& ref,
    Block const& block,
    BitDepth depth,
    int ref_index,
    uint16_t* d16
) {
    auto p = std::make_unique<AvmPrediction>();
    av2_setup_scale_factors_for_frame(&p->sf, frame_width, frame_height, frame_width, frame_height);
    p->buf.buf = ref.origin();
    p->buf.buf0 = ref.origin();
    p->buf.width = ref.width;
    p->buf.height = ref.height;
    p->buf.crop_width = ref.width;
    p->buf.crop_height = ref.height;
    p->buf.stride = ref.stride;
    int const bd = nyav2::bit_count(depth);
    av2_init_inter_params(
        &p->params,
        block.w,
        block.h,
        block.y,
        block.x,
        block.sub.x,
        block.sub.y,
        bd,
        0,
        &p->sf,
        &p->buf,
        static_cast<::InterpFilter>(block.filter)
    );
    p->params.conv_params = get_conv_params_no_round(0, block.plane(), d16, block.w, 1, bd);
    p->params.sb_type = static_cast<BLOCK_SIZE>(nyav2::to_index(block.size));

    // Distances to the frame edges in 1/8 luma samples (set_mi_row_col), which drive AVM's
    // vector clamp.
    int const luma_x = block.x << block.sub.x;
    int const luma_y = block.y << block.sub.y;
    p->xd.mb_to_left_edge = -luma_x * 8;
    p->xd.mb_to_right_edge = (frame_width - luma_x - (block.w << block.sub.x)) * 8;
    p->xd.mb_to_top_edge = -luma_y * 8;
    p->xd.mb_to_bottom_edge = (frame_height - luma_y - (block.h << block.sub.y)) * 8;

    MV const mv = {
        .row = static_cast<int16_t>(block.mv.row),
        .col = static_cast<int16_t>(block.mv.col)
    };
    av2_enc_calc_subpel_params(
        &mv,
        &p->params,
        &p->xd,
        0,
        0,
        ref_index,
        0,
        nullptr,
        &p->pre,
        &p->subpel,
        &p->pre_stride
    );
    return p;
}

// The first reference stored into `d16`.
void avm_store(AvmPrediction& p, Block const& block) {
    std::vector<uint16_t> unused(block.count());
    av2_make_inter_predictor(p.pre, p.pre_stride, unused.data(), block.w, &p.params, &p.subpel);
}

// The second reference averaged onto the stored first.
std::vector<uint16_t> avm_average(AvmPrediction& p, Block const& block, int weight) {
    p.params.conv_params.do_average = 1;
    p.params.conv_params.fwd_offset = weight;
    p.params.conv_params.bck_offset = (1 << DIST_PRECISION_BITS) - weight;
    std::vector<uint16_t> out(block.count());
    av2_make_inter_predictor(p.pre, p.pre_stride, out.data(), block.w, &p.params, &p.subpel);
    return out;
}

// The second reference predicted and blended with the stored first under `comp`.
std::vector<uint16_t> avm_masked(
    AvmPrediction& p,
    Block const& block,
    INTERINTER_COMPOUND_DATA const& comp
) {
    p.params.comp_mode = MASK_COMP;
    p.params.mask_comp = comp;
    std::vector<uint16_t> out(block.count());
    make_masked_inter_predictor(
        p.pre,
        p.pre_stride,
        out.data(),
        block.w,
        &p.params,
        &p.subpel,
        0,
        0
    );
    return out;
}

// ---------------------------------------------------------------------------------------
// Ours.

std::vector<InterPred> predict(Reference& ref, Block const& block, BitDepth depth) {
    std::vector<InterPred> pred(block.count());
    nyav2::InterPosition const position =
        nyav2::inter_position(block.x, block.y, block.mv, nyav2::MvUnit::EighthLuma, block.sub);
    nyav2::predict_inter_compound(ref.coded(), position, block.filter, view(pred, block), depth);
    return pred;
}

std::vector<Sample> average(
    std::vector<InterPred> const& pred0,
    std::vector<InterPred> const& pred1,
    Block const& block,
    int weight,
    BitDepth depth
) {
    std::vector<Sample> out(block.count());
    nyav2::compound_average(
        cview(pred0, block),
        cview(pred1, block),
        weight,
        view(out, block),
        depth
    );
    return out;
}

// ---------------------------------------------------------------------------------------
// Cases.

struct Coverage {
    int average = 0;
    int wedge = 0;
    int diff_weight = 0;
    int warp_affine = 0;
    int warp_extended = 0;
    std::array<int, 3> depths{};
    std::array<int, 3> planes{};
    std::array<int, 4> filters{};
    std::array<int, 2> wedge_signs{};
    std::array<int, 2> diff_inverted{};
    std::array<int, nyav2::block_size_count> sizes{};
    int crossing = 0;
    int negative_pred = 0;
    int unequal_weight = 0;
    int cases = 0;
};

size_t depth_index(BitDepth depth) {
    return depth == BitDepth::Eight ? 0 : (depth == BitDepth::Ten ? 1 : 2);
}

void note(
    Coverage& coverage,
    Block const& block,
    BitDepth depth,
    std::vector<InterPred> const& pred
) {
    coverage.depths[depth_index(depth)] += 1;
    coverage.filters[static_cast<size_t>(block.filter)] += 1;
    coverage.sizes[static_cast<size_t>(nyav2::to_index(block.size))] += 1;
    coverage.negative_pred += std::ranges::any_of(
                                  pred,
                                  [](InterPred v) {
                                      return v < 0;
                                  }
                              )
                                  ? 1
                                  : 0;
    // The block's source region reaches past an edge of the reference.
    int const left = block.x + (block.mv.col >> (3 + block.sub.x)) - 3;
    int const top = block.y + (block.mv.row >> (3 + block.sub.y)) - 3;
    int const plane_w = frame_width >> block.sub.x;
    int const plane_h = frame_height >> block.sub.y;
    coverage.crossing +=
        (left < 0 || top < 0 || left + block.w + 7 > plane_w || top + block.h + 7 > plane_h) ? 1
                                                                                             : 0;
    coverage.cases += 1;
}

void report_mismatch(char const* what, Block const& block, BitDepth depth) {
    std::println(
        stderr,
        "{}: bd {} ss {}{} size {} {}x{} at ({}, {}) mv ({}, {}) filter {}",
        what,
        nyav2::bit_count(depth),
        block.sub.x,
        block.sub.y,
        nyav2::to_index(block.size),
        block.w,
        block.h,
        block.x,
        block.y,
        block.mv.row,
        block.mv.col,
        static_cast<int>(block.filter)
    );
}

// Convolve twice, then average, wedge blend and (luma) difference weight blend.
void check_translational(
    Reference& ref0,
    Reference& ref1,
    Block const& first,
    Block const& second,
    BitDepth depth,
    std::mt19937& rng,
    Coverage& coverage
) {
    std::vector<InterPred> const pred0 = predict(ref0, first, depth);
    std::vector<InterPred> const pred1 = predict(ref1, second, depth);
    note(coverage, first, depth, pred0);

    // COMPOUND_AVERAGE.
    int const weight = cwp_weights[static_cast<size_t>(uniform(rng, 0, cwp_weights.size() - 1))];
    {
        std::vector<uint16_t> d16(first.count());
        avm_store(*avm_prepare(ref0, first, depth, 0, d16.data()), first);
        std::vector<uint16_t> const theirs =
            avm_average(*avm_prepare(ref1, second, depth, 1, d16.data()), second, weight);
        bool const equal = std::ranges::equal(average(pred0, pred1, first, weight, depth), theirs);
        CHECK(equal);
        if (!equal) {
            report_mismatch("average", first, depth);
        }
        coverage.average += 1;
        coverage.unequal_weight += weight != nyav2::cwp_equal ? 1 : 0;
    }

    // Wedge.
    {
        int const index = uniform(rng, 0, nyav2::wedge_count - 1);
        int const sign = uniform(rng, 0, 1);
        int const luma_w = nyav2::block_width(first.size);
        int const luma_h = nyav2::block_height(first.size);
        std::vector<nyav2::MaskWeight> mask(
            static_cast<size_t>(luma_w) * static_cast<size_t>(luma_h)
        );
        nyav2::wedge_mask(
            first.size,
            index,
            sign,
            nyav2::MaskView(mask.data(), luma_w, luma_w, luma_h)
        );
        std::vector<Sample> ours(first.count());
        nyav2::blend_compound(
            view(ours, first),
            cview(pred0, first),
            cview(pred1, first),
            nyav2::ConstMaskView(mask.data(), luma_w, luma_w, luma_h),
            first.sub,
            depth
        );

        std::vector<uint16_t> d16(first.count());
        avm_store(*avm_prepare(ref0, first, depth, 0, d16.data()), first);
        INTERINTER_COMPOUND_DATA comp{};
        comp.type = COMPOUND_WEDGE;
        comp.wedge_index = static_cast<int8_t>(index);
        comp.wedge_sign = static_cast<int8_t>(sign);
        comp.wedge_boundary_index = static_cast<int8_t>(
            get_wedge_boundary_type(static_cast<BLOCK_SIZE>(nyav2::to_index(first.size)))
        );
        std::vector<uint16_t> const theirs =
            avm_masked(*avm_prepare(ref1, second, depth, 1, d16.data()), second, comp);
        bool const equal = std::ranges::equal(ours, theirs);
        CHECK(equal);
        if (!equal) {
            report_mismatch("wedge", first, depth);
        }
        coverage.wedge += 1;
        coverage.wedge_signs[static_cast<size_t>(sign)] += 1;
    }

    // Difference weight mask: AVM builds it from the luma predictions only.
    if (first.plane() == 0) {
        bool const inverted = uniform(rng, 0, 1) != 0;
        std::vector<nyav2::MaskWeight> mask(first.count());
        nyav2::diff_weight_mask(
            cview(pred0, first),
            cview(pred1, first),
            depth,
            inverted,
            view(mask, first)
        );
        std::vector<Sample> ours(first.count());
        nyav2::blend_compound(
            view(ours, first),
            cview(pred0, first),
            cview(pred1, first),
            cview(mask, first),
            {},
            depth
        );

        std::vector<uint16_t> d16(first.count());
        avm_store(*avm_prepare(ref0, first, depth, 0, d16.data()), first);
        std::vector<uint8_t> seg_mask(first.count());
        INTERINTER_COMPOUND_DATA comp{};
        comp.type = COMPOUND_DIFFWTD;
        comp.mask_type = inverted ? DIFFWTD_38_INV : DIFFWTD_38;
        comp.seg_mask = seg_mask.data();
        std::vector<uint16_t> const theirs =
            avm_masked(*avm_prepare(ref1, second, depth, 1, d16.data()), second, comp);
        bool const equal = std::ranges::equal(ours, theirs) && std::ranges::equal(mask, seg_mask);
        CHECK(equal);
        if (!equal) {
            report_mismatch("difference weight", first, depth);
        }
        coverage.diff_weight += 1;
        coverage.diff_inverted[inverted ? 1 : 0] += 1;
    }
    coverage.planes[static_cast<size_t>(first.sub.x + first.sub.y)] += 1;
}

// A model near the identity; `wide` ones often fail the shear check (extended warp).
nyav2::WarpModel random_model(std::mt19937& rng, bool wide) {
    int const spread = wide ? 20000 : 4000;
    nyav2::WarpModel model;
    model.params[0] = uniform(rng, -(12 << 16), 12 << 16);
    model.params[1] = uniform(rng, -(12 << 16), 12 << 16);
    model.params[2] = nyav2::warpedmodel_one + uniform(rng, -spread, spread);
    model.params[3] = uniform(rng, -spread, spread);
    model.params[4] = uniform(rng, -spread, spread);
    model.params[5] = nyav2::warpedmodel_one + uniform(rng, -spread, spread);
    return model;
}

// Warp the first reference, convolve the second, then average.
void check_warp(
    Reference& ref0,
    Reference& ref1,
    Block const& first,
    Block const& second,
    nyav2::WarpModel const& model,
    BitDepth depth,
    std::mt19937& rng,
    Coverage& coverage
) {
    // Each 8x8 unit may read the whole reference plane.
    std::vector<nyav2::WarpBox> const boxes(
        nyav2::warp_box_count(first.w, first.h),
        nyav2::WarpBox{
            .first_x = 0,
            .first_y = 0,
            .last_x = ref0.width - 1,
            .last_y = ref0.height - 1
        }
    );
    std::vector<InterPred> pred0(first.count());
    nyav2::warp_predict(
        ref0.coded(),
        model,
        nyav2::WarpTarget{
            .pred = view(pred0, first),
            .x = first.x,
            .y = first.y,
            .sub = first.sub
        },
        {},
        boxes,
        nyav2::inter_rounding(depth, true)
    );
    std::vector<InterPred> const pred1 = predict(ref1, second, depth);
    int const weight = cwp_weights[static_cast<size_t>(uniform(rng, 0, cwp_weights.size() - 1))];
    std::vector<Sample> const ours = average(pred0, pred1, first, weight, depth);

    std::vector<uint16_t> d16(first.count());
    std::unique_ptr<AvmPrediction> const warp = avm_prepare(ref0, first, depth, 0, d16.data());
    WarpedMotionParams wm = default_warp_params;
    std::ranges::copy(model.params, wm.wmmat);
    wm.wmtype = AFFINE;
    av2_get_shear_params(&wm, &warp->sf);
    std::array<PadBlock, MAX_WARP_BD_SQ> avm_boxes{};
    std::ranges::fill(avm_boxes, PadBlock{0, ref0.width, 0, ref0.height});
    warp->params.mode = WARP_PRED;
    warp->params.warp_params = wm;
    warp->params.use_warp_bd_box = 1;
    warp->params.warp_bd_box = avm_boxes.data();
    avm_store(*warp, first);
    std::vector<uint16_t> const theirs =
        avm_average(*avm_prepare(ref1, second, depth, 1, d16.data()), second, weight);
    bool const equal = std::ranges::equal(ours, theirs);
    CHECK(equal);
    if (!equal) {
        report_mismatch("warp", first, depth);
    }
    bool const extended = nyav2::uses_extended_warp(model, first.w, first.h, {});
    (extended ? coverage.warp_extended : coverage.warp_affine) += 1;
    note(coverage, second, depth, pred0);
    coverage.planes[static_cast<size_t>(first.sub.x + first.sub.y)] += 1;
}

// A block of `size` in plane `sub`, at a random place of the frame, with a vector that keeps
// it inside the reference or takes it across an edge.
Block random_block(BlockSize size, PlaneSubsampling sub, std::mt19937& rng) {
    int const luma_w = nyav2::block_width(size);
    int const luma_h = nyav2::block_height(size);
    int const luma_x = uniform(rng, 0, (frame_width - luma_w) / 8) * 8;
    int const luma_y = uniform(rng, 0, (frame_height - luma_h) / 8) * 8;
    int const reach = (uniform(rng, 0, 1) == 0 ? 4 : std::max(luma_w, luma_h) + 16) * 8;
    return Block{
        .size = size,
        .sub = sub,
        .x = luma_x >> sub.x,
        .y = luma_y >> sub.y,
        .w = luma_w >> sub.x,
        .h = luma_h >> sub.y,
        .mv = {.row = uniform(rng, -reach, reach), .col = uniform(rng, -reach, reach)},
        .filter = filters[static_cast<size_t>(uniform(rng, 0, filters.size() - 1))],
    };
}

void check_coverage(Coverage const& c) {
    CHECK(c.average > 0 && c.wedge > 0 && c.diff_weight > 0);
    CHECK(c.warp_affine > 0 && c.warp_extended > 0);
    CHECK(std::ranges::all_of(c.depths, [](int n) {
        return n > 0;
    }));
    CHECK(std::ranges::all_of(c.planes, [](int n) {
        return n > 0;
    }));
    CHECK(std::ranges::all_of(c.filters, [](int n) {
        return n > 0;
    }));
    CHECK(std::ranges::all_of(c.wedge_signs, [](int n) {
        return n > 0;
    }));
    CHECK(std::ranges::all_of(c.diff_inverted, [](int n) {
        return n > 0;
    }));
    for (size_t i = 0; i < c.sizes.size(); ++i) {
        CHECK(c.sizes[i] > 0 || !nyav2::wedge_allowed(static_cast<BlockSize>(i)));
    }
    CHECK(c.crossing > 0 && c.negative_pred > 0 && c.unequal_weight > 0);
    std::println(
        "inter_chain_oracle: {} cases (average {}, wedge {}, difference weight {}, warp {} block + "
        "{} extended; {} across an edge, {} with negative predictions)",
        c.cases,
        c.average,
        c.wedge,
        c.diff_weight,
        c.warp_affine,
        c.warp_extended,
        c.crossing,
        c.negative_pred
    );
}

} // namespace

int main() {
    // AVM predicts through its rtcd pointers; pin them to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    av2_init_wedge_masks();
    // A fixed seed keeps a failure reproducible.
    std::mt19937 rng(49); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    Coverage coverage;
    for (BitDepth const depth : depths) {
        for (PlaneSubsampling const sub : planes) {
            Reference ref0(frame_width >> sub.x, frame_height >> sub.y, depth, rng);
            Reference ref1(frame_width >> sub.x, frame_height >> sub.y, depth, rng);
            for (size_t s = 0; s < nyav2::block_size_count; ++s) {
                auto const size = static_cast<BlockSize>(s);
                if (!nyav2::wedge_allowed(size)) {
                    continue;
                }
                for (int trial = 0; trial < 16; ++trial) {
                    Block const first = random_block(size, sub, rng);
                    Block second = first;
                    second.mv = random_block(size, sub, rng).mv;
                    check_translational(ref0, ref1, first, second, depth, rng, coverage);
                    check_warp(
                        ref0,
                        ref1,
                        first,
                        second,
                        random_model(rng, trial % 2 == 1),
                        depth,
                        rng,
                        coverage
                    );
                }
            }
        }
    }
    check_coverage(coverage);
    return check_result();
}
