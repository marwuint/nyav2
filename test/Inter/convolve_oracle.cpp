// Compares translational inter prediction with AVM:
// - subpel_kernel against av2_get_interp_filter_params_with_block_size for every filter, both
//   size classes and every phase, and the bilinear kernel against AVM's 2-tap intra block
//   copy filter; inter_rounding against get_conv_params_no_round; and, for every kernel pair,
//   the intermediate range against its 16-bit type and the compound range against
//   compound_pred_range. AVM's compound buffers hold the spec's value plus an offset; the
//   comparisons remove it on this side;
// - the kernels (convolve_horizontal, convolve_vertical, convolve_vertical_compound,
//   compound_average) against av2_highbd_convolve_2d_facade, which takes AVM's copy, x-only,
//   y-only and 2-D paths for single and compound prediction and averages with equal and CWP
//   weights: widths and heights 2 to 256 (and 12, 20), every filter, every phase pair for
//   small blocks and the four phase classes for all, 8, 10 and 12 bit, random, flat, binary
//   and worst-case samples;
// - inter_position, predict_inter, predict_inter_compound and compound_average end to end
//   against av2_enc_calc_subpel_params and av2_make_inter_predictor: luma, 4:2:0 and 4:2:2
//   chroma, every block side pair from 2 to 256, every filter and intra block copy, 1/8 and
//   1/16 vectors, 8, 10 and 12 bit, two frame sizes, and vectors that keep the block inside
//   the reference, take it across an edge, or move it far outside (beyond AVM's clamp). AVM
//   clamps the vector and reads a replicated border; ours clips coordinates as the spec does
//   and is given no border.
// AVM's rtcd is pinned to C with AVM_SIMD_CAPS=0.

#include "Common/sample.hpp"
#include "Inter/convolve.hpp"
#include "Inter/interp_filters.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/blockd.h"
#include "av2/common/convolve.h"
#include "av2/common/filter.h"
#include "av2/common/reconinter.h"
#include "av2/common/scale.h"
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
using nyav2::ConstInterIntermediateView;
using nyav2::ConstInterPredView;
using nyav2::ConstPlaneView;
using nyav2::InterIntermediate;
using nyav2::InterIntermediateView;
using nyav2::InterPosition;
using nyav2::InterPred;
using nyav2::InterPredView;
using nyav2::Mv;
using nyav2::MvUnit;
using nyav2::PlaneSubsampling;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::SubpelKernel;
using Filter = nyav2::InterpFilter;

static_assert(static_cast<int>(Filter::EightTap) == EIGHTTAP_REGULAR);
static_assert(static_cast<int>(Filter::EightTapSmooth) == EIGHTTAP_SMOOTH);
static_assert(static_cast<int>(Filter::EightTapSharp) == MULTITAP_SHARP);
static_assert(static_cast<int>(Filter::Bilinear) == BILINEAR);
static_assert(nyav2::subpel_taps == SUBPEL_TAPS);
static_assert(nyav2::subpel_bits == SUBPEL_BITS);
static_assert(nyav2::filter_bits == FILTER_BITS);
static_assert(nyav2::scale_subpel_bits == SCALE_SUBPEL_BITS);
static_assert(nyav2::max_inter_block_size == MAX_SB_SIZE);
static_assert(nyav2::cwp_weight_bits == DIST_PRECISION_BITS);

constexpr std::array depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array filters = {
    Filter::EightTap,
    Filter::EightTapSmooth,
    Filter::EightTapSharp,
    Filter::Bilinear,
};
// CwpIdx values (Cwp_Weighting_Factor) and the Tip_Weighting_Factor values that keep two
// predictions.
constexpr std::array cwp_weights = {8, 12, 4, 10, 6, 20, -4, 18};

::InterpFilter avm_filter(Filter filter) {
    return static_cast<::InterpFilter>(filter);
}

int max_value(BitDepth depth) {
    return nyav2::max_sample(depth);
}

// AVM keeps a compound prediction as a 16-bit unsigned number, the spec's Preds plus an offset
// (CONV_BUF_TYPE); ours is the spec's value. The offset of AVM's compound rounding:
// (1 << (offset_bits - round_1)) + (1 << (offset_bits - round_1 - 1)), where
// offset_bits = bd + 2 * FILTER_BITS - round_0.
int avm_compound_offset(BitDepth depth) {
    int const bd = nyav2::bit_count(depth);
    ConvolveParams const params = get_conv_params_no_round(0, 0, nullptr, 0, 1, bd);
    int const offset_bits = bd + (2 * FILTER_BITS) - params.round_0;
    return (1 << (offset_bits - params.round_1)) + (1 << (offset_bits - params.round_1 - 1));
}

// AVM's compound buffer as the spec's values.
std::vector<InterPred> from_avm_compound(std::vector<uint16_t> const& d16, BitDepth depth) {
    int const offset = avm_compound_offset(depth);
    std::vector<InterPred> preds(d16.size());
    std::ranges::transform(d16, preds.begin(), [&](uint16_t v) {
        return static_cast<InterPred>(v) - offset;
    });
    return preds;
}

// ---------------------------------------------------------------------------------------
// Tables, rounding and ranges.

void check_tables() {
    for (Filter const filter : filters) {
        for (int const size : {1, 2, 3, 4, 5, 8, 64, 256}) {
            InterpFilterParams const* params =
                av2_get_interp_filter_params_with_block_size(avm_filter(filter), size);
            CHECK(params->taps == SUBPEL_TAPS);
            for (int phase = 0; phase < nyav2::subpel_phases; ++phase) {
                SubpelKernel const ours = nyav2::subpel_kernel(filter, size, phase);
                int16_t const* avm = av2_get_interp_filter_subpel_kernel(params, phase);
                for (size_t t = 0; t < ours.size(); ++t) {
                    CHECK(ours[t] == avm[t]);
                }
            }
        }
    }
    // Intra block copy: AVM's 2-tap filter reads the samples at offsets 0 and 1, which are
    // taps 3 and 4 of the spec's BILINEAR kernel.
    for (int phase = 0; phase < nyav2::subpel_phases; ++phase) {
        SubpelKernel const ours = nyav2::subpel_kernel(Filter::Bilinear, 16, phase);
        int16_t const* avm = av2_get_interp_filter_subpel_kernel(&av2_intrabc_filter_params, phase);
        CHECK(ours[3] == avm[0] && ours[4] == avm[1]);
        CHECK(ours[0] == 0 && ours[1] == 0 && ours[2] == 0);
        CHECK(ours[5] == 0 && ours[6] == 0 && ours[7] == 0);
    }

    for (BitDepth const depth : depths) {
        int const bd = nyav2::bit_count(depth);
        for (int const compound : {0, 1}) {
            ConvolveParams const params = get_conv_params_no_round(0, 0, nullptr, 0, compound, bd);
            nyav2::InterRounding const ours = nyav2::inter_rounding(depth, compound != 0);
            CHECK(ours.round0 == params.round_0);
            CHECK(ours.round1 == params.round_1);
            CHECK(ours.post_round == (2 * FILTER_BITS) - params.round_0 - params.round_1);
        }
    }

    // The worst case of every kernel pair fits the intermediate type and the compound range.
    auto const round2 = [](int64_t v, int n) {
        return (v + (int64_t{1} << (n - 1))) >> n;
    };
    for (BitDepth const depth : depths) {
        nyav2::InterRounding const rounding = nyav2::inter_rounding(depth, true);
        int64_t const top = max_value(depth);
        for (Filter const filter : filters) {
            for (int const size : {4, 8}) {
                for (int px = 0; px < nyav2::subpel_phases; ++px) {
                    int64_t positive = 0;
                    int64_t negative = 0;
                    for (int16_t const tap : nyav2::subpel_kernel(filter, size, px)) {
                        (tap > 0 ? positive : negative) += tap;
                    }
                    int64_t const im_hi = round2(positive * top, rounding.round0);
                    int64_t const im_lo = round2(negative * top, rounding.round0);
                    CHECK(im_lo >= INT16_MIN && im_hi <= INT16_MAX);
                    for (int py = 0; py < nyav2::subpel_phases; ++py) {
                        int64_t vp = 0;
                        int64_t vn = 0;
                        for (int16_t const tap : nyav2::subpel_kernel(filter, size, py)) {
                            (tap > 0 ? vp : vn) += tap;
                        }
                        nyav2::InterPredRange const range = nyav2::compound_pred_range(depth);
                        int64_t const hi = round2((vp * im_hi) + (vn * im_lo), rounding.round1);
                        int64_t const lo = round2((vp * im_lo) + (vn * im_hi), rounding.round1);
                        CHECK(lo >= range.min && hi <= range.max);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Kernels against av2_highbd_convolve_2d_facade.

enum class Pattern : uint8_t {
    Random,
    Zero,
    Max,
    Binary,
    WorstHigh,
    WorstLow,
};
constexpr int pattern_count = 6;

// A (w + 7) x (h + 7) source: AVM reads it from 3 rows and columns in.
struct Source {
    int width = 0;
    int height = 0;
    std::vector<Sample> samples;

    Source(int w, int h)
        : width(w + 7)
        , height(h + 7)
        , samples(static_cast<size_t>(width) * static_cast<size_t>(height)) {}

    [[nodiscard]] ConstPlaneView view() const {
        return {samples.data(), width, width, height};
    }

    [[nodiscard]] uint16_t const* avm_origin() const {
        return samples.data() + (3 * width) + 3;
    }
};

void fill(
    Source& source,
    Pattern pattern,
    SubpelKernel kx,
    SubpelKernel ky,
    BitDepth depth,
    std::mt19937& rng
) {
    int const top = max_value(depth);
    std::uniform_int_distribution<int> any(0, top);
    for (int r = 0; r < source.height; ++r) {
        for (int c = 0; c < source.width; ++c) {
            int value = 0;
            switch (pattern) {
            case Pattern::Random:
                value = any(rng);
                break;
            case Pattern::Zero:
                value = 0;
                break;
            case Pattern::Max:
                value = top;
                break;
            case Pattern::Binary:
                value = (rng() & 1U) != 0 ? top : 0;
                break;
            // Output samples whose row and column are multiples of 8 see each tap's sign:
            // the largest (or smallest) intermediate where the vertical tap is positive and
            // the opposite where it is negative.
            case Pattern::WorstHigh:
            case Pattern::WorstLow: {
                bool const x_pos = kx[static_cast<size_t>(c % 8)] > 0;
                bool const y_pos = ky[static_cast<size_t>(r % 8)] > 0;
                bool const high = (x_pos == y_pos) == (pattern == Pattern::WorstHigh);
                value = high ? top : 0;
                break;
            }
            }
            source.samples[static_cast<size_t>((r * source.width) + c)] =
                static_cast<Sample>(value);
        }
    }
}

struct KernelCoverage {
    // [filter][size class (<= 4, > 4)][direction][phase]
    std::array<std::array<std::array<std::array<int, 16>, 2>, 2>, 4> phases{};
    std::array<int, 4> facade_paths{}; // copy, x only, y only, 2-D
    std::array<int, pattern_count> patterns{};
    int equal_weight = 0;
    int other_weight = 0;
    int cases = 0;
};

struct OursKernelResult {
    std::vector<Sample> single;
    std::vector<InterPred> compound;
};

OursKernelResult run_ours(
    Source const& source,
    Filter filter,
    int w,
    int h,
    int px,
    int py,
    BitDepth depth
) {
    SubpelKernel const kx = nyav2::subpel_kernel(filter, w, px);
    SubpelKernel const ky = nyav2::subpel_kernel(filter, h, py);
    std::vector<InterIntermediate> im(static_cast<size_t>(w) * static_cast<size_t>(h + 7));
    InterIntermediateView const im_view(im.data(), w, w, h + 7);
    nyav2::convolve_horizontal(source.view(), kx, im_view, depth);
    OursKernelResult result{
        .single = std::vector<Sample>(static_cast<size_t>(w) * static_cast<size_t>(h)),
        .compound = std::vector<InterPred>(static_cast<size_t>(w) * static_cast<size_t>(h)),
    };
    nyav2::convolve_vertical(im_view, ky, PlaneView(result.single.data(), w, w, h), depth);
    nyav2::convolve_vertical_compound(
        im_view,
        ky,
        InterPredView(result.compound.data(), w, w, h),
        depth
    );
    return result;
}

void avm_facade(
    Source const& source,
    Filter filter,
    int w,
    int h,
    int px,
    int py,
    BitDepth depth,
    ConvolveParams& params,
    std::vector<uint16_t>& dst
) {
    std::array<InterpFilterParams const*, 2> interp = {
        av2_get_interp_filter_params_with_block_size(avm_filter(filter), w),
        av2_get_interp_filter_params_with_block_size(avm_filter(filter), h),
    };
    av2_highbd_convolve_2d_facade(
        source.avm_origin(),
        source.width,
        dst.data(),
        w,
        w,
        h,
        interp.data(),
        px,
        SUBPEL_SHIFTS,
        py,
        SUBPEL_SHIFTS,
        0,
        &params,
        nyav2::bit_count(depth),
        0
    );
}

void check_kernel_case(
    Filter filter,
    int w,
    int h,
    std::array<int, 4> phases, // px0, py0, px1, py1
    BitDepth depth,
    Pattern pattern,
    int weight,
    std::mt19937& rng,
    KernelCoverage& coverage
) {
    int const bd = nyav2::bit_count(depth);
    int const px = phases[0];
    int const py = phases[1];
    Source source0(w, h);
    Source source1(w, h);
    fill(
        source0,
        pattern,
        nyav2::subpel_kernel(filter, w, px),
        nyav2::subpel_kernel(filter, h, py),
        depth,
        rng
    );
    fill(
        source1,
        Pattern::Random,
        nyav2::subpel_kernel(filter, w, phases[2]),
        nyav2::subpel_kernel(filter, h, phases[3]),
        depth,
        rng
    );

    OursKernelResult const ours0 = run_ours(source0, filter, w, h, px, py, depth);
    OursKernelResult const ours1 = run_ours(source1, filter, w, h, phases[2], phases[3], depth);
    size_t const n = static_cast<size_t>(w) * static_cast<size_t>(h);

    // Single prediction.
    std::vector<uint16_t> avm_single(n);
    ConvolveParams single_params = get_conv_params_no_round(0, 0, nullptr, 0, 0, bd);
    avm_facade(source0, filter, w, h, px, py, depth, single_params, avm_single);
    CHECK(std::ranges::equal(ours0.single, avm_single));

    // Compound: the first prediction into the d16 buffer, the second averaged onto it.
    std::vector<uint16_t> d16_0(n);
    std::vector<uint16_t> unused(n);
    ConvolveParams first = get_conv_params_no_round(0, 0, d16_0.data(), w, 1, bd);
    avm_facade(source0, filter, w, h, px, py, depth, first, unused);
    CHECK(ours0.compound == from_avm_compound(d16_0, depth));

    std::vector<uint16_t> d16_1(n);
    ConvolveParams second_store = get_conv_params_no_round(0, 0, d16_1.data(), w, 1, bd);
    avm_facade(source1, filter, w, h, phases[2], phases[3], depth, second_store, unused);
    CHECK(ours1.compound == from_avm_compound(d16_1, depth));

    std::vector<uint16_t> avm_average(n);
    ConvolveParams second = get_conv_params_no_round(1, 0, d16_0.data(), w, 1, bd);
    second.fwd_offset = weight;
    second.bck_offset = (1 << DIST_PRECISION_BITS) - weight;
    avm_facade(source1, filter, w, h, phases[2], phases[3], depth, second, avm_average);
    std::vector<Sample> ours_average(n);
    nyav2::compound_average(
        ConstInterPredView(ours0.compound.data(), w, w, h),
        ConstInterPredView(ours1.compound.data(), w, w, h),
        weight,
        PlaneView(ours_average.data(), w, w, h),
        depth
    );
    CHECK(std::ranges::equal(ours_average, avm_average));

    auto const fi = static_cast<size_t>(filter);
    coverage.phases[fi][w > 4 ? 1 : 0][0][static_cast<size_t>(px)] += 1;
    coverage.phases[fi][h > 4 ? 1 : 0][1][static_cast<size_t>(py)] += 1;
    coverage.facade_paths[static_cast<size_t>((px != 0 ? 1 : 0) + (py != 0 ? 2 : 0))] += 1;
    coverage.patterns[static_cast<size_t>(pattern)] += 1;
    (weight == nyav2::cwp_equal ? coverage.equal_weight : coverage.other_weight) += 1;
    coverage.cases += 1;
}

void check_kernels(std::mt19937& rng) {
    constexpr std::array sides = {2, 4, 8, 12, 16, 20, 32, 64, 128, 256};
    std::uniform_int_distribution<int> phase(0, nyav2::subpel_phases - 1);
    std::uniform_int_distribution<int> nonzero_phase(1, nyav2::subpel_phases - 1);
    std::uniform_int_distribution<size_t> pick_weight(0, cwp_weights.size() - 1);
    KernelCoverage coverage{};
    int case_index = 0;
    for (BitDepth const depth : depths) {
        for (Filter const filter : filters) {
            for (int const w : sides) {
                for (int const h : sides) {
                    // Every phase pair for blocks up to 64 samples; otherwise the four
                    // phase classes (copy, x only, y only, 2-D) and a few random pairs,
                    // about 16K samples per block size.
                    std::vector<std::array<int, 2>> pairs;
                    if (w * h <= 64) {
                        for (int py = 0; py < 16; ++py) {
                            for (int px = 0; px < 16; ++px) {
                                pairs.push_back({px, py});
                            }
                        }
                    } else {
                        pairs.push_back({0, 0});
                        pairs.push_back({nonzero_phase(rng), 0});
                        pairs.push_back({0, nonzero_phase(rng)});
                        pairs.push_back({nonzero_phase(rng), nonzero_phase(rng)});
                        int const extra = std::max(0, (16384 / (w * h)) - 4);
                        for (int i = 0; i < extra; ++i) {
                            pairs.push_back({phase(rng), phase(rng)});
                        }
                    }
                    for (auto const& [px, py] : pairs) {
                        auto const pattern = static_cast<Pattern>(case_index % pattern_count);
                        int const weight = cwp_weights[pick_weight(rng)];
                        check_kernel_case(
                            filter,
                            w,
                            h,
                            {px, py, phase(rng), phase(rng)},
                            depth,
                            pattern,
                            weight,
                            rng,
                            coverage
                        );
                        ++case_index;
                    }
                }
            }
        }
    }
    for (auto const& per_filter : coverage.phases) {
        for (auto const& per_class : per_filter) {
            for (auto const& per_direction : per_class) {
                for (int const hits : per_direction) {
                    CHECK(hits > 0);
                }
            }
        }
    }
    for (int const hits : coverage.facade_paths) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.patterns) {
        CHECK(hits > 0);
    }
    CHECK(coverage.equal_weight > 0 && coverage.other_weight > 0);
    std::println("kernels: {} cases", coverage.cases);
}

// ---------------------------------------------------------------------------------------
// Blocks against av2_enc_calc_subpel_params and av2_make_inter_predictor.

// AVM reads up to AVM_INTERP_EXTEND + block side + 3 samples beyond the frame after its
// vector clamp; the border covers that for a 256 block.
constexpr int avm_border = 288;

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
        std::uniform_int_distribution<int> any(0, max_value(depth));
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                at(c, r) = static_cast<Sample>(any(rng));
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

struct Chroma {
    int ss_x = 0;
    int ss_y = 0;
};

PlaneSubsampling plane_subsampling(Chroma chroma) {
    return {.x = chroma.ss_x, .y = chroma.ss_y};
}

struct BlockCoverage {
    int inside = 0;
    int crossing = 0;
    int outside = 0;
    int avm_clamped = 0;
    int tiled = 0;
    int intrabc = 0;
    int compound = 0;
    std::array<int, 4> filters{};
    std::array<int, 2> units{};
    std::array<int, 3> chroma{};
    std::array<int, 3> depths{};
    int cases = 0;
};

struct BlockCase {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    Mv mv;
    MvUnit unit = MvUnit::EighthLuma;
    Filter filter = Filter::EightTap;
    bool intrabc = false;
};

// AVM's prediction of one reference. `d16` non-null makes it a compound prediction: with
// `average` false the result goes to `d16`, else it is averaged with `d16` into `dst`.
void avm_block(
    Reference& ref,
    Chroma chroma,
    BlockCase const& block,
    BitDepth depth,
    int luma_width,
    int luma_height,
    uint16_t* d16,
    bool average,
    int weight,
    std::vector<uint16_t>& dst
) {
    scale_factors sf{};
    av2_setup_scale_factors_for_frame(&sf, luma_width, luma_height, luma_width, luma_height);
    buf_2d buf{};
    buf.buf = ref.origin();
    buf.buf0 = ref.origin();
    buf.width = ref.width;
    buf.height = ref.height;
    buf.crop_width = ref.width;
    buf.crop_height = ref.height;
    buf.stride = ref.stride;

    int const bd = nyav2::bit_count(depth);
    auto params = std::make_unique<InterPredParams>();
    av2_init_inter_params(
        params.get(),
        block.w,
        block.h,
        block.y,
        block.x,
        chroma.ss_x,
        chroma.ss_y,
        bd,
        block.intrabc ? 1 : 0,
        &sf,
        &buf,
        avm_filter(block.filter)
    );
    bool const compound = d16 != nullptr;
    params->conv_params =
        get_conv_params_no_round(average ? 1 : 0, 0, d16, block.w, compound ? 1 : 0, bd);
    if (average) {
        params->conv_params.fwd_offset = weight;
        params->conv_params.bck_offset = (1 << DIST_PRECISION_BITS) - weight;
    }

    // Distances to the frame edges in 1/8 luma samples (set_mi_row_col), which drive AVM's
    // vector clamp.
    auto xd = std::make_unique<MACROBLOCKD>();
    int const luma_x = block.x << chroma.ss_x;
    int const luma_y = block.y << chroma.ss_y;
    xd->mb_to_left_edge = -luma_x * 8;
    xd->mb_to_right_edge = (luma_width - luma_x - (block.w << chroma.ss_x)) * 8;
    xd->mb_to_top_edge = -luma_y * 8;
    xd->mb_to_bottom_edge = (luma_height - luma_y - (block.h << chroma.ss_y)) * 8;

    MV const mv = {.row = block.mv.row, .col = block.mv.col};
    SubpelParams subpel{};
    uint16_t* pre = nullptr;
    int pre_stride = 0;
    av2_enc_calc_subpel_params(
        &mv,
        params.get(),
        xd.get(),
        0,
        0,
        average ? 1 : 0,
        block.unit == MvUnit::SixteenthLuma ? 1 : 0,
        nullptr,
        &pre,
        &subpel,
        &pre_stride
    );
    av2_make_inter_predictor(pre, pre_stride, dst.data(), block.w, params.get(), &subpel);
}

// Where the block's source region lies: 0 inside the coded plane, 1 across an edge, 2
// wholly outside. Also whether AVM's clamp moved the vector.
struct Placement {
    int kind = 0;
    bool clamped = false;
};

Placement placement(InterPosition position, BlockCase const& block, Reference const& ref) {
    int const left = (position.x >> 10) - 3;
    int const top = (position.y >> 10) - 3;
    int const right = left + block.w + 7;
    int const bottom = top + block.h + 7;
    Placement result;
    if (left >= 0 && top >= 0 && right <= ref.width && bottom <= ref.height) {
        result.kind = 0;
    } else if (right <= 0 || bottom <= 0 || left >= ref.width || top >= ref.height) {
        result.kind = 2;
    } else {
        result.kind = 1;
    }
    // clamp_mv_to_umv_border_sb, in 1/16 of a plane sample.
    int const x16 = (position.x >> 6) - (block.x << 4);
    int const y16 = (position.y >> 6) - (block.y << 4);
    int const min_x = -(block.x << 4) - ((4 + block.w) << 4);
    int const max_x = ((ref.width - block.x - block.w) << 4) + ((4 + block.w) << 4) - 16;
    int const min_y = -(block.y << 4) - ((4 + block.h) << 4);
    int const max_y = ((ref.height - block.y - block.h) << 4) + ((4 + block.h) << 4) - 16;
    result.clamped = x16 < min_x || x16 > max_x || y16 < min_y || y16 > max_y;
    return result;
}

void check_block_case(
    Reference& ref0,
    Reference& ref1,
    Chroma chroma,
    BlockCase const& block,
    Mv mv1,
    int weight,
    BitDepth depth,
    int luma_width,
    int luma_height,
    BlockCoverage& coverage
) {
    size_t const n = static_cast<size_t>(block.w) * static_cast<size_t>(block.h);
    Filter const filter = block.intrabc ? Filter::Bilinear : block.filter;
    InterPosition const position =
        nyav2::inter_position(block.x, block.y, block.mv, block.unit, plane_subsampling(chroma));

    std::vector<Sample> ours(n);
    nyav2::predict_inter(
        ref0.coded(),
        position,
        filter,
        PlaneView(ours.data(), block.w, block.w, block.h),
        depth
    );
    std::vector<uint16_t> avm(n);
    avm_block(ref0, chroma, block, depth, luma_width, luma_height, nullptr, false, 0, avm);
    CHECK(ours == avm);
    if (ours != avm) {
        std::println(
            stderr,
            "single: bd {} ss {}{} {}x{} at ({}, {}) mv ({}, {}) unit {} filter {} intrabc {}",
            nyav2::bit_count(depth),
            chroma.ss_x,
            chroma.ss_y,
            block.w,
            block.h,
            block.x,
            block.y,
            block.mv.row,
            block.mv.col,
            static_cast<int>(block.unit),
            static_cast<int>(block.filter),
            block.intrabc
        );
    }

    Placement const where = placement(position, block, ref0);
    std::array<int*, 3> const kinds = {&coverage.inside, &coverage.crossing, &coverage.outside};
    *kinds[static_cast<size_t>(where.kind)] += 1;
    coverage.avm_clamped += where.clamped ? 1 : 0;
    coverage.tiled += (block.w > 64 || block.h > 64) ? 1 : 0;
    coverage.intrabc += block.intrabc ? 1 : 0;
    coverage.filters[static_cast<size_t>(filter)] += 1;
    coverage.units[static_cast<size_t>(block.unit)] += 1;
    coverage.cases += 1;

    if (block.intrabc) {
        return;
    }
    // Compound: the second reference with its own vector.
    BlockCase second = block;
    second.mv = mv1;
    InterPosition const position1 =
        nyav2::inter_position(second.x, second.y, mv1, second.unit, plane_subsampling(chroma));
    std::vector<InterPred> ours0(n);
    std::vector<InterPred> ours1(n);
    nyav2::predict_inter_compound(
        ref0.coded(),
        position,
        filter,
        InterPredView(ours0.data(), block.w, block.w, block.h),
        depth
    );
    nyav2::predict_inter_compound(
        ref1.coded(),
        position1,
        filter,
        InterPredView(ours1.data(), block.w, block.w, block.h),
        depth
    );
    std::vector<Sample> ours_average(n);
    nyav2::compound_average(
        ConstInterPredView(ours0.data(), block.w, block.w, block.h),
        ConstInterPredView(ours1.data(), block.w, block.w, block.h),
        weight,
        PlaneView(ours_average.data(), block.w, block.w, block.h),
        depth
    );

    std::vector<uint16_t> d16_0(n);
    std::vector<uint16_t> d16_1(n);
    std::vector<uint16_t> unused(n);
    std::vector<uint16_t> avm_average(n);
    avm_block(ref0, chroma, block, depth, luma_width, luma_height, d16_0.data(), false, 0, unused);
    avm_block(ref1, chroma, second, depth, luma_width, luma_height, d16_1.data(), false, 0, unused);
    CHECK(ours0 == from_avm_compound(d16_0, depth));
    CHECK(ours1 == from_avm_compound(d16_1, depth));
    avm_block(
        ref1,
        chroma,
        second,
        depth,
        luma_width,
        luma_height,
        d16_0.data(),
        true,
        weight,
        avm_average
    );
    CHECK(ours_average == avm_average);
    coverage.compound += 1;
}

void check_blocks(std::mt19937& rng) {
    constexpr std::array sides = {2, 4, 8, 16, 32, 64, 128, 256};
    constexpr std::array<Chroma, 3> chromas = {{{0, 0}, {1, 1}, {1, 0}}};
    // Coded luma sizes, multiples of 8: smaller than the largest blocks, and larger.
    constexpr std::array<std::array<int, 2>, 2> frame_sizes = {{{24, 16}, {200, 136}}};
    std::uniform_int_distribution<size_t> pick_filter(0, filters.size() - 1);
    std::uniform_int_distribution<size_t> pick_weight(0, cwp_weights.size() - 1);
    BlockCoverage coverage{};
    for (size_t di = 0; di < depths.size(); ++di) {
        BitDepth const depth = depths[di];
        for (size_t ci = 0; ci < chromas.size(); ++ci) {
            Chroma const chroma = chromas[ci];
            for (auto const& [luma_width, luma_height] : frame_sizes) {
                int const pw = luma_width >> chroma.ss_x;
                int const ph = luma_height >> chroma.ss_y;
                Reference ref0(pw, ph, depth, rng);
                Reference ref1(pw, ph, depth, rng);
                std::uniform_int_distribution<int> pick_x(0, pw - 1);
                std::uniform_int_distribution<int> pick_y(0, ph - 1);
                for (int const w : sides) {
                    for (int const h : sides) {
                        for (int variant = 0; variant < 4; ++variant) {
                            BlockCase block;
                            block.x = pick_x(rng);
                            block.y = pick_y(rng);
                            block.w = w;
                            block.h = h;
                            block.filter = filters[pick_filter(rng)];
                            block.intrabc = variant == 3;
                            block.unit = (!block.intrabc && (rng() & 1U) != 0)
                                             ? MvUnit::SixteenthLuma
                                             : MvUnit::EighthLuma;
                            // Vector reach in its own units: small, about a frame and a
                            // block (often across an edge), or far beyond AVM's clamp.
                            int const scale = (block.unit == MvUnit::SixteenthLuma ? 16 : 8);
                            std::array const reaches = {
                                2 * scale,
                                (std::max(luma_width, luma_height) + (2 * std::max(w, h))) * scale,
                                1 << 14,
                            };
                            int const reach = reaches[static_cast<size_t>(variant % 3)];
                            std::uniform_int_distribution<int> component(-reach, reach);
                            block.mv = {.row = component(rng), .col = component(rng)};
                            Mv const mv1 = {.row = component(rng), .col = component(rng)};
                            check_block_case(
                                ref0,
                                ref1,
                                chroma,
                                block,
                                mv1,
                                cwp_weights[pick_weight(rng)],
                                depth,
                                luma_width,
                                luma_height,
                                coverage
                            );
                            coverage.chroma[ci] += 1;
                            coverage.depths[di] += 1;
                        }
                    }
                }
            }
        }
    }
    CHECK(coverage.inside > 0);
    CHECK(coverage.crossing > 0);
    CHECK(coverage.outside > 0);
    CHECK(coverage.avm_clamped > 0);
    CHECK(coverage.tiled > 0);
    CHECK(coverage.intrabc > 0);
    CHECK(coverage.compound > 0);
    for (int const hits : coverage.filters) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.units) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.chroma) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.depths) {
        CHECK(hits > 0);
    }
    std::println(
        "blocks: {} cases ({} inside, {} across an edge, {} outside, {} clamped by AVM, {} "
        "compound)",
        coverage.cases,
        coverage.inside,
        coverage.crossing,
        coverage.outside,
        coverage.avm_clamped,
        coverage.compound
    );
}

} // namespace

int main() {
    // AVM's facade calls its kernels through the rtcd pointers; pin them to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();

    std::mt19937 rng(20261209);
    check_tables();
    check_kernels(rng);
    check_blocks(rng);
    return check_result();
}
