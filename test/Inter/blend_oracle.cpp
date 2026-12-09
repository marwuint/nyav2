// Masks and blending of inter prediction against AVM:
//  - the wedge mask of every block size, wedge index and sign, read from AVM's table after
//    `av2_init_wedge_masks`;
//  - the difference weight mask against `av2_build_compound_diffwtd_mask_d16_c`;
//  - the compound blend against `avm_highbd_blend_a64_d16_mask_c`, with AVM's offset
//    intermediates;
//  - the inter-intra blend, wedge and smooth, through `av2_combine_interintra`, which also
//    builds the smooth masks (they are static in AVM).
// Coverage counters at the end fail the test when a tracked branch was never reached.

#include "Common/block_size.hpp"
#include "Common/sample.hpp"
#include "Inter/blend.hpp"
#include "Inter/masks.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <print>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/convolve.h"
#include "av2/common/reconinter.h"
#include "avm_dsp/blend.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::BlockSize;
using nyav2::ConstInterPredView;
using nyav2::ConstMaskView;
using nyav2::InterIntraMode;
using nyav2::MaskView;
using nyav2::PlaneSubsampling;
using nyav2::PlaneView;
using nyav2::Sample;

// Values equal AVM's enums and constants.
static_assert(nyav2::wedge_count == MAX_WEDGE_TYPES);
static_assert(nyav2::wedge_angle_count == WEDGE_ANGLES);
static_assert(nyav2::wedge_master_size == MASK_MASTER_SIZE);
static_assert(nyav2::mask_weight_max == AVM_BLEND_A64_MAX_ALPHA);
static_assert(static_cast<int>(InterIntraMode::Dc) == II_DC_PRED);
static_assert(static_cast<int>(InterIntraMode::V) == II_V_PRED);
static_assert(static_cast<int>(InterIntraMode::H) == II_H_PRED);
static_assert(static_cast<int>(InterIntraMode::Smooth) == II_SMOOTH_PRED);
static_assert(nyav2::inter_intra_mode_count == INTERINTRA_MODES);
static_assert(nyav2::block_size_count == BLOCK_SIZES_ALL);
static_assert(static_cast<int>(BlockSize::Block16x16) == BLOCK_16X16);
static_assert(static_cast<int>(BlockSize::Block64x8) == BLOCK_64X8);
static_assert(INTERINTRA_WEDGE_SIGN == 0);

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// Plane subsampling of 4:4:4, 4:2:0 and 4:2:2.
constexpr std::array<PlaneSubsampling, 3> subsamplings = {{{0, 0}, {1, 1}, {1, 0}}};

// What the test reached. A counter that stays zero fails the test.
struct Coverage {
    std::array<int, nyav2::block_size_count> wedge_sizes{};
    std::array<int, nyav2::wedge_count> wedge_indices{};
    std::array<int, 2> wedge_signs{};
    std::array<int, 2> wedge_boundaries{};
    std::array<int, 2> diff_inverted{};
    std::array<int, 3> diff_depths{};
    int diff_base = 0; // weight 38, no difference
    int diff_zero = 0; // weight 0 (inverted, saturated)
    int diff_max = 0; // weight 64 (saturated)
    int diff_mid = 0; // a weight between 39 and 63
    std::array<int, 3> compound_depths{};
    std::array<int, 3> compound_subsamplings{};
    int compound_clip_low = 0;
    int compound_clip_high = 0;
    int compound_weight_zero = 0;
    int compound_weight_max = 0;
    int compound_negative_pred = 0;
    int compound_odd_average = 0; // a subsampled weight that needed its rounding
    std::array<int, 4> smooth_modes{};
    std::array<int, 3> smooth_subsamplings{};
    std::array<int, 3> smooth_depths{};
    std::array<int, 3> wedge_blend_subsamplings{};
    std::array<int, 3> wedge_blend_depths{};
    std::array<int, nyav2::block_size_count> smooth_sizes{};
};

Coverage cover;

struct Random {
    std::mt19937 gen{0x5A17};

    int uniform(int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(gen);
    }

    bool chance(int one_in) {
        return uniform(0, one_in - 1) == 0;
    }
};

Random rng;

// A rectangle with a guard border and a row stride wider than the width, so that a kernel
// that strays outside its view or assumes a stride is caught.
template<typename T>
struct Guarded {
    int width;
    int height;
    ptrdiff_t stride;
    T guard;
    std::vector<T> data;

    static constexpr int pad_x = 4;
    static constexpr int pad_y = 1;

    Guarded(int width_in, int height_in, T guard_in)
        : width(width_in)
        , height(height_in)
        , stride(width_in + (2 * pad_x) + 3)
        , guard(guard_in)
        , data(
              static_cast<size_t>(stride) * static_cast<size_t>(height_in + (2 * pad_y)),
              guard_in
          ) {}

    [[nodiscard]] T* origin() {
        return data.data() + (pad_y * stride) + pad_x;
    }

    [[nodiscard]] T const* origin() const {
        return data.data() + (pad_y * stride) + pad_x;
    }

    [[nodiscard]] T& at(int y, int x) {
        return origin()[(y * stride) + x];
    }

    [[nodiscard]] T at(int y, int x) const {
        return origin()[(y * stride) + x];
    }

    [[nodiscard]] bool guards_intact() const {
        for (int y = -pad_y; y < height + pad_y; ++y) {
            for (int x = -pad_x; x < static_cast<int>(stride) - pad_x; ++x) {
                bool const inside = y >= 0 && y < height && x >= 0 && x < width;
                if (!inside && origin()[(y * stride) + x] != guard) {
                    return false;
                }
            }
        }
        return true;
    }
};

using SampleBuffer = Guarded<Sample>;
using MaskBuffer = Guarded<uint8_t>;
using PredBuffer = Guarded<nyav2::InterPred>;

PlaneView plane_view(SampleBuffer& b) {
    return {b.origin(), b.stride, b.width, b.height};
}

MaskView mask_view(MaskBuffer& b) {
    return {b.origin(), b.stride, b.width, b.height};
}

ConstMaskView mask_view(MaskBuffer const& b) {
    return {b.origin(), b.stride, b.width, b.height};
}

ConstInterPredView pred_view(PredBuffer const& b) {
    return {b.origin(), b.stride, b.width, b.height};
}

// ----- AVM's compound intermediate precision -----

// The rounding AVM uses for a compound block (`get_conv_params_no_round`): 12-bit streams
// widen the first pass by two bits, which the spec's fixed InterRound0 of 3 does not have.
ConvolveParams compound_conv_params(BitDepth depth) {
    ConvolveParams params{};
    params.is_compound = 1;
    params.round_0 = depth == BitDepth::Twelve ? ROUND0_BITS + 2 : ROUND0_BITS;
    params.round_1 = COMPOUND_ROUND1_BITS;
    return params;
}

int post_round_of(ConvolveParams const& params) {
    return (2 * FILTER_BITS) - params.round_0 - params.round_1;
}

// The offset AVM adds to every intermediate so that it is unsigned.
int avm_offset_of(ConvolveParams const& params, BitDepth depth) {
    int const offset_bits = nyav2::bit_count(depth) + (2 * FILTER_BITS) - params.round_0;
    return (1 << (offset_bits - params.round_1)) + (1 << (offset_bits - params.round_1 - 1));
}

// A random intermediate prediction that fits AVM's 16-bit buffer once the offset is added. A
// quarter of the cases sit near the sample range (where most real predictions are), a quarter
// at the extremes of the legal range. A compound prediction is the sample scaled by
// 2^post_round, give or take the overshoot of the filter taps.
int random_pred(BitDepth depth, int post_round, int offset, int kind) {
    int const low = -offset;
    int const high = 65535 - offset;
    int const sample_top = nyav2::max_sample(depth) << post_round;
    switch (kind) {
    case 0:
        return rng.uniform(low, high);
    case 1:
        return std::clamp(rng.uniform(-64, sample_top + 64), low, high);
    case 2:
        return rng.chance(2) ? low : high;
    default:
        return rng.chance(2) ? 0 : sample_top;
    }
}

// Fills two predictions that differ by a random amount, so that difference masks reach every
// weight.
void fill_preds(PredBuffer& a, PredBuffer& b, BitDepth depth, int post_round, int offset) {
    int const kind = rng.uniform(0, 3);
    int const spread = 1 << rng.uniform(0, 14);
    int const low = -offset;
    int const high = 65535 - offset;
    for (int y = 0; y < a.height; ++y) {
        for (int x = 0; x < a.width; ++x) {
            int const first = random_pred(depth, post_round, offset, kind);
            a.at(y, x) = first;
            b.at(y, x) = rng.chance(8)
                             ? random_pred(depth, post_round, offset, kind)
                             : std::clamp(first + rng.uniform(-spread, spread), low, high);
        }
    }
}

// The same predictions in AVM's unsigned form.
std::vector<uint16_t> avm_form(PredBuffer const& p, int offset) {
    std::vector<uint16_t> out(static_cast<size_t>(p.width) * static_cast<size_t>(p.height));
    for (int y = 0; y < p.height; ++y) {
        for (int x = 0; x < p.width; ++x) {
            out[(static_cast<size_t>(y) * static_cast<size_t>(p.width)) + static_cast<size_t>(x)] =
                static_cast<uint16_t>(p.at(y, x) + offset);
        }
    }
    return out;
}

// ----- Wedge masks -----

void check_wedge_masks() {
    av2_init_wedge_masks();
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const size = static_cast<BlockSize>(b);
        auto const avm_size = static_cast<BLOCK_SIZE>(b);
        CHECK(nyav2::wedge_allowed(size) == (av2_is_wedge_used(avm_size) != 0));
        if (!nyav2::wedge_allowed(size)) {
            continue;
        }
        CHECK(get_wedge_types_lookup(avm_size) == nyav2::wedge_count);
        int const boundary = get_wedge_boundary_type(avm_size);
        CHECK(static_cast<int>(nyav2::wedge_boundary(size)) == boundary);
        ++cover.wedge_boundaries[static_cast<size_t>(boundary)];
        int const width = nyav2::block_width(size);
        int const height = nyav2::block_height(size);
        for (int index = 0; index < nyav2::wedge_count; ++index) {
            for (int sign = 0; sign < 2; ++sign) {
                uint8_t const* avm = av2_get_all_contiguous_soft_mask(
                    static_cast<int8_t>(index),
                    static_cast<int8_t>(sign),
                    avm_size,
                    boundary
                );
                MaskBuffer ours(width, height, 0xCC);
                nyav2::wedge_mask(size, index, sign, mask_view(ours));
                bool equal = ours.guards_intact();
                for (int y = 0; y < height && equal; ++y) {
                    for (int x = 0; x < width; ++x) {
                        equal = equal && ours.at(y, x) == avm[(y * width) + x];
                    }
                }
                CHECK(equal);

                // A smaller view takes the top left corner of the same mask.
                int const part_w = std::max(1, width >> rng.uniform(0, 2));
                int const part_h = std::max(1, height >> rng.uniform(0, 2));
                MaskBuffer part(part_w, part_h, 0xCC);
                nyav2::wedge_mask(size, index, sign, mask_view(part));
                bool part_equal = part.guards_intact();
                for (int y = 0; y < part_h && part_equal; ++y) {
                    for (int x = 0; x < part_w; ++x) {
                        part_equal = part_equal && part.at(y, x) == avm[(y * width) + x];
                    }
                }
                CHECK(part_equal);

                ++cover.wedge_sizes[b];
                ++cover.wedge_indices[static_cast<size_t>(index)];
                ++cover.wedge_signs[static_cast<size_t>(sign)];
            }
        }
    }
}

// ----- Difference weight mask -----

void check_diff_masks() {
    constexpr std::array<int, 6> sides = {4, 8, 16, 32, 64, 128};
    for (BitDepth const depth : depths) {
        ConvolveParams params = compound_conv_params(depth);
        int const offset = avm_offset_of(params, depth);
        int const post_round = post_round_of(params);
        // Our kernels take InterPostRound from the bit depth; it must be AVM's.
        CHECK(post_round == nyav2::inter_rounding(depth, true).post_round);
        for (int const width : sides) {
            for (int const height : sides) {
                for (int trial = 0; trial < 3; ++trial) {
                    PredBuffer a(width, height, 0x7ABCDEF);
                    PredBuffer b(width, height, 0x7ABCDEF);
                    fill_preds(a, b, depth, post_round_of(params), offset);
                    std::vector<uint16_t> const avm_a = avm_form(a, offset);
                    std::vector<uint16_t> const avm_b = avm_form(b, offset);
                    for (int inverted = 0; inverted < 2; ++inverted) {
                        std::vector<uint8_t> avm(
                            static_cast<size_t>(width) * static_cast<size_t>(height)
                        );
                        av2_build_compound_diffwtd_mask_d16_c(
                            avm.data(),
                            inverted != 0 ? DIFFWTD_38_INV : DIFFWTD_38,
                            avm_a.data(),
                            width,
                            avm_b.data(),
                            width,
                            height,
                            width,
                            &params,
                            nyav2::bit_count(depth)
                        );
                        MaskBuffer ours(width, height, 0xCC);
                        nyav2::diff_weight_mask(
                            pred_view(a),
                            pred_view(b),
                            depth,
                            inverted != 0,
                            mask_view(ours)
                        );
                        bool equal = ours.guards_intact() && a.guards_intact();
                        for (int y = 0; y < height && equal; ++y) {
                            for (int x = 0; x < width; ++x) {
                                uint8_t const expected =
                                    avm[(static_cast<size_t>(y) * static_cast<size_t>(width))
                                        + static_cast<size_t>(x)];
                                equal = equal && ours.at(y, x) == expected;
                                int const unflipped = inverted != 0 ? 64 - expected : expected;
                                cover.diff_base += unflipped == 38 ? 1 : 0;
                                cover.diff_zero += expected == 0 ? 1 : 0;
                                cover.diff_max += expected == 64 ? 1 : 0;
                                cover.diff_mid += (unflipped > 38 && unflipped < 64) ? 1 : 0;
                            }
                        }
                        CHECK(equal);
                        ++cover.diff_inverted[static_cast<size_t>(inverted)];
                        ++cover.diff_depths[static_cast<size_t>(
                            (nyav2::bit_count(depth) - 8) / 2
                        )];
                    }
                }
            }
        }
    }
}

// ----- Compound blend -----

// Blends two predictions with `mask` (luma sized for the given subsampling) in AVM and in our
// kernel and compares the planes.
void compare_compound(
    BitDepth depth,
    PlaneSubsampling subsampling,
    MaskBuffer const& mask,
    int width,
    int height
) {
    ConvolveParams params = compound_conv_params(depth);
    int const offset = avm_offset_of(params, depth);
    PredBuffer a(width, height, 0x7ABCDEF);
    PredBuffer b(width, height, 0x7ABCDEF);
    fill_preds(a, b, depth, post_round_of(params), offset);
    std::vector<uint16_t> const avm_a = avm_form(a, offset);
    std::vector<uint16_t> const avm_b = avm_form(b, offset);

    SampleBuffer avm_out(width, height, 0xBEEF);
    avm_highbd_blend_a64_d16_mask_c(
        avm_out.origin(),
        static_cast<uint32_t>(avm_out.stride),
        avm_a.data(),
        static_cast<uint32_t>(width),
        avm_b.data(),
        static_cast<uint32_t>(width),
        mask.origin(),
        static_cast<uint32_t>(mask.stride),
        width,
        height,
        subsampling.x,
        subsampling.y,
        &params,
        nyav2::bit_count(depth)
    );

    SampleBuffer ours(width, height, 0xBEEF);
    nyav2::blend_compound(
        plane_view(ours),
        pred_view(a),
        pred_view(b),
        mask_view(mask),
        subsampling,
        depth
    );
    bool equal = ours.guards_intact();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            equal = equal && ours.at(y, x) == avm_out.at(y, x);
            cover.compound_clip_low += ours.at(y, x) == 0 ? 1 : 0;
            cover.compound_clip_high += ours.at(y, x) == nyav2::max_sample(depth) ? 1 : 0;
            cover.compound_negative_pred += a.at(y, x) < 0 ? 1 : 0;
        }
    }
    CHECK(equal);
    ++cover.compound_depths[static_cast<size_t>((nyav2::bit_count(depth) - 8) / 2)];
    size_t const ss_index = static_cast<size_t>(subsampling.x + subsampling.y);
    ++cover.compound_subsamplings[ss_index];
    for (int y = 0; y < mask.height; ++y) {
        for (int x = 0; x < mask.width; ++x) {
            cover.compound_weight_zero += mask.at(y, x) == 0 ? 1 : 0;
            cover.compound_weight_max += mask.at(y, x) == 64 ? 1 : 0;
        }
    }
    if (subsampling.x == 1) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int sum =
                    mask.at(y << subsampling.y, 2 * x) + mask.at(y << subsampling.y, (2 * x) + 1);
                if (subsampling.y == 1) {
                    sum += mask.at((2 * y) + 1, 2 * x) + mask.at((2 * y) + 1, (2 * x) + 1);
                }
                int const group = subsampling.y == 1 ? 4 : 2;
                cover.compound_odd_average += sum % group != 0 ? 1 : 0;
            }
        }
    }
}

MaskBuffer random_mask(int width, int height) {
    MaskBuffer mask(width, height, 0xCC);
    int const kind = rng.uniform(0, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int weight = rng.uniform(0, 64);
            if (kind == 1) {
                weight = rng.chance(2) ? 0 : 64;
            } else if (kind == 2) {
                weight = rng.chance(8) ? rng.uniform(0, 64) : 64;
            } else if (kind == 3) {
                weight = rng.chance(8) ? rng.uniform(0, 64) : 0;
            }
            mask.at(y, x) = static_cast<uint8_t>(weight);
        }
    }
    return mask;
}

void check_compound_blend() {
    constexpr std::array<int, 6> sides = {4, 8, 16, 32, 64, 128};
    // Random masks, every plane size and subsampling.
    for (BitDepth const depth : depths) {
        for (PlaneSubsampling const subsampling : subsamplings) {
            for (int const width : sides) {
                for (int const height : sides) {
                    for (int trial = 0; trial < 2; ++trial) {
                        MaskBuffer const mask =
                            random_mask(width << subsampling.x, height << subsampling.y);
                        compare_compound(depth, subsampling, mask, width, height);
                    }
                }
            }
        }
    }
    // Every wedge mask of every block size, as a luma mask and for the chroma formats.
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const size = static_cast<BlockSize>(b);
        if (!nyav2::wedge_allowed(size)) {
            continue;
        }
        int const luma_w = nyav2::block_width(size);
        int const luma_h = nyav2::block_height(size);
        for (int index = 0; index < nyav2::wedge_count; ++index) {
            MaskBuffer mask(luma_w, luma_h, 0xCC);
            nyav2::wedge_mask(size, index, rng.uniform(0, 1), mask_view(mask));
            PlaneSubsampling const subsampling =
                subsamplings[static_cast<size_t>(rng.uniform(0, 2))];
            BitDepth const depth = depths[static_cast<size_t>(rng.uniform(0, 2))];
            compare_compound(
                depth,
                subsampling,
                mask,
                luma_w >> subsampling.x,
                luma_h >> subsampling.y
            );
        }
    }
    // A difference weight mask feeds the blend the same way.
    for (BitDepth const depth : depths) {
        ConvolveParams params = compound_conv_params(depth);
        int const offset = avm_offset_of(params, depth);
        for (PlaneSubsampling const subsampling : subsamplings) {
            int const width = 16;
            int const height = 16;
            PredBuffer a(width << subsampling.x, height << subsampling.y, 0x7ABCDEF);
            PredBuffer b(width << subsampling.x, height << subsampling.y, 0x7ABCDEF);
            fill_preds(a, b, depth, post_round_of(params), offset);
            MaskBuffer mask(a.width, a.height, 0xCC);
            nyav2::diff_weight_mask(
                pred_view(a),
                pred_view(b),
                depth,
                rng.chance(2),
                mask_view(mask)
            );
            compare_compound(depth, subsampling, mask, width, height);
        }
    }
}

// ----- Inter-intra blend, through av2_combine_interintra -----

// The block state `av2_combine_interintra` reads.
struct AvmBlock {
    MACROBLOCKD xd{};
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mbmi_ptr = &mbmi;

    AvmBlock() {
        xd.mi = &mbmi_ptr;
        xd.tree_type = SHARED_PART;
    }
};

void fill_samples(SampleBuffer& buffer, BitDepth depth) {
    int const max_value = nyav2::max_sample(depth);
    int const kind = rng.uniform(0, 2);
    for (int y = 0; y < buffer.height; ++y) {
        for (int x = 0; x < buffer.width; ++x) {
            int value = rng.uniform(0, max_value);
            if (kind == 1) {
                value = rng.chance(2) ? 0 : max_value;
            } else if (kind == 2 && rng.chance(4)) {
                value = rng.chance(2) ? 0 : max_value;
            }
            buffer.at(y, x) = static_cast<Sample>(value);
        }
    }
}

// Blends an inter prediction and an intra prediction in AVM and in ours and compares them. A
// smooth mask is at plane resolution, a wedge mask is taken from luma.
struct InterIntraCase {
    BlockSize size;
    int plane;
    PlaneSubsampling subsampling;
    BitDepth depth;
    bool wedge;
    InterIntraMode mode;
    int wedge_index;
};

void run_inter_intra(AvmBlock& avm, InterIntraCase const& c, bool probe) {
    BlockSize const plane_size =
        c.plane == 0 ? c.size : nyav2::subsampled_size(c.size, c.subsampling.x, c.subsampling.y);
    int const width = nyav2::block_width(plane_size);
    int const height = nyav2::block_height(plane_size);

    SampleBuffer inter(width, height, 0xBEEF);
    SampleBuffer intra(width, height, 0xBEEF);
    if (probe) {
        // With intra 64 and inter 0 the blend is the mask weight itself.
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                inter.at(y, x) = 0;
                intra.at(y, x) = 64;
            }
        }
    } else {
        fill_samples(inter, c.depth);
        fill_samples(intra, c.depth);
    }

    // AVM
    avm.xd.bd = nyav2::bit_count(c.depth);
    avm.xd.plane[c.plane].subsampling_x = c.subsampling.x;
    avm.xd.plane[c.plane].subsampling_y = c.subsampling.y;
    avm.mbmi.sb_type[PLANE_TYPE_Y] = static_cast<BLOCK_SIZE>(c.size);
    avm.mbmi.chroma_ref_info.bsize_base = static_cast<BLOCK_SIZE>(c.size);
    avm.mbmi.interintra_mode = static_cast<INTERINTRA_MODE>(c.mode);
    avm.mbmi.use_wedge_interintra = c.wedge ? 1 : 0;
    avm.mbmi.interintra_wedge_index = static_cast<int8_t>(c.wedge_index);
    avm.mbmi.wedge_boundary_index = get_wedge_boundary_type(static_cast<BLOCK_SIZE>(c.size));
    SampleBuffer avm_out(width, height, 0xBEEF);
    avm.xd.plane[c.plane].dst.buf = avm_out.origin();
    avm.xd.plane[c.plane].dst.stride = static_cast<int>(avm_out.stride);
    av2_combine_interintra(
        &avm.xd,
        static_cast<BLOCK_SIZE>(c.size),
        c.plane,
        inter.origin(),
        static_cast<int>(inter.stride),
        intra.origin(),
        static_cast<int>(intra.stride)
    );

    // Ours: the inter prediction is blended in place.
    SampleBuffer ours(width, height, 0xBEEF);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            ours.at(y, x) = inter.at(y, x);
        }
    }
    if (c.wedge) {
        MaskBuffer mask(nyav2::block_width(c.size), nyav2::block_height(c.size), 0xCC);
        nyav2::wedge_mask(c.size, c.wedge_index, INTERINTRA_WEDGE_SIGN, mask_view(mask));
        nyav2::blend_inter_intra(
            plane_view(ours),
            plane_view(intra),
            mask_view(mask),
            c.plane == 0 ? PlaneSubsampling{} : c.subsampling
        );
        CHECK(mask.guards_intact());
    } else {
        MaskBuffer mask(width, height, 0xCC);
        nyav2::smooth_inter_intra_mask(c.mode, mask_view(mask));
        nyav2::blend_inter_intra(plane_view(ours), plane_view(intra), mask_view(mask), {});
        CHECK(mask.guards_intact());
    }

    bool equal = ours.guards_intact() && avm_out.guards_intact() && inter.guards_intact();
    for (int y = 0; y < height && equal; ++y) {
        for (int x = 0; x < width; ++x) {
            equal = equal && ours.at(y, x) == avm_out.at(y, x);
        }
    }
    CHECK(equal);
}

void check_inter_intra() {
    auto avm = std::make_unique<AvmBlock>();

    // Smooth masks: luma, and a chroma plane of each format, for every block size AVM builds a
    // smooth mask for (up to 128 samples a side).
    struct PlaneCase {
        int plane;
        PlaneSubsampling subsampling;
    };

    constexpr std::array<PlaneCase, 4> plane_cases = {{
        {0, {0, 0}},
        {1, {0, 0}},
        {1, {1, 1}},
        {1, {1, 0}},
    }};
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const size = static_cast<BlockSize>(b);
        if (nyav2::block_width(size) > 128 || nyav2::block_height(size) > 128) {
            continue;
        }
        ++cover.smooth_sizes[b];
        for (PlaneCase const& plane_case : plane_cases) {
            PlaneSubsampling const ss = plane_case.subsampling;
            if (plane_case.plane != 0
                && nyav2::subsampled_size(size, ss.x, ss.y) == BlockSize::Invalid) {
                continue;
            }
            for (InterIntraMode const mode :
                 {InterIntraMode::Dc,
                  InterIntraMode::V,
                  InterIntraMode::H,
                  InterIntraMode::Smooth}) {
                for (int trial = 0; trial < 3; ++trial) {
                    BitDepth const depth = depths[static_cast<size_t>(rng.uniform(0, 2))];
                    InterIntraCase const c{size, plane_case.plane, ss, depth, false, mode, 0};
                    run_inter_intra(*avm, c, trial == 0);
                    ++cover.smooth_modes[static_cast<size_t>(mode)];
                    ++cover.smooth_depths[static_cast<size_t>((nyav2::bit_count(depth) - 8) / 2)];
                }
            }
            ++cover.smooth_subsamplings[static_cast<size_t>(ss.x + ss.y)];
        }
    }
    // Wedge inter-intra: every wedge size and index, luma and each chroma format.
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const size = static_cast<BlockSize>(b);
        if (!nyav2::wedge_allowed(size)) {
            continue;
        }
        for (int index = 0; index < nyav2::wedge_count; ++index) {
            for (size_t s = 0; s < subsamplings.size(); ++s) {
                PlaneSubsampling const subsampling = subsamplings[s];
                int const plane = s == 0 ? rng.uniform(0, 1) : 1;
                PlaneSubsampling const used = plane == 0 ? PlaneSubsampling{} : subsampling;
                if (plane != 0
                    && nyav2::subsampled_size(size, used.x, used.y) == BlockSize::Invalid) {
                    continue;
                }
                BitDepth const depth = depths[static_cast<size_t>(rng.uniform(0, 2))];
                InterIntraCase const c{size, plane, used, depth, true, InterIntraMode::Dc, index};
                run_inter_intra(*avm, c, index % 5 == 0);
                ++cover.wedge_blend_subsamplings[static_cast<size_t>(used.x + used.y)];
                ++cover
                      .wedge_blend_depths[static_cast<size_t>((nyav2::bit_count(depth) - 8) / 2)];
            }
        }
    }
}

// ----- Contract-free checks of the helper predicates -----

void check_predicates() {
    MaskBuffer mask(8, 8, 0);
    CHECK(nyav2::wedge_mask_args_valid(BlockSize::Block8x8, 0, 0, mask_view(mask)));
    CHECK(!nyav2::wedge_mask_args_valid(BlockSize::Block4x4, 0, 0, mask_view(mask)));
    CHECK(!nyav2::wedge_mask_args_valid(
        BlockSize::Block8x8,
        nyav2::wedge_count,
        0,
        mask_view(mask)
    ));
    CHECK(!nyav2::wedge_mask_args_valid(BlockSize::Block8x8, 0, 2, mask_view(mask)));
    CHECK(!nyav2::wedge_mask_args_valid(BlockSize::Block8x8, -1, 0, mask_view(mask)));
    MaskBuffer big(16, 8, 0);
    CHECK(!nyav2::wedge_mask_args_valid(BlockSize::Block8x8, 0, 0, mask_view(big)));
    CHECK(nyav2::smooth_inter_intra_mask_args_valid(InterIntraMode::V, mask_view(big)));
    MaskBuffer odd(12, 8, 0);
    CHECK(!nyav2::smooth_inter_intra_mask_args_valid(InterIntraMode::V, mask_view(odd)));
    MaskBuffer wide(256, 8, 0);
    CHECK(!nyav2::smooth_inter_intra_mask_args_valid(InterIntraMode::V, mask_view(wide)));
}

template<size_t N>
void require_all(char const* name, std::array<int, N> const& counts) {
    for (size_t i = 0; i < N; ++i) {
        if (counts[i] == 0) {
            std::println(stderr, "coverage: {}[{}] never reached", name, i);
            CHECK(counts[i] != 0);
        }
    }
}

void require(char const* name, int count) {
    if (count == 0) {
        std::println(stderr, "coverage: {} never reached", name);
        CHECK(count != 0);
    }
}

void check_coverage() {
    // Block sizes that carry a wedge are reached; the others have none.
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        bool const wedge = nyav2::wedge_allowed(static_cast<BlockSize>(b));
        CHECK((cover.wedge_sizes[b] != 0) == wedge);
    }
    require_all("wedge_indices", cover.wedge_indices);
    require_all("wedge_signs", cover.wedge_signs);
    require_all("wedge_boundaries", cover.wedge_boundaries);
    require_all("diff_inverted", cover.diff_inverted);
    require_all("diff_depths", cover.diff_depths);
    require("diff_base", cover.diff_base);
    require("diff_zero", cover.diff_zero);
    require("diff_max", cover.diff_max);
    require("diff_mid", cover.diff_mid);
    require_all("compound_depths", cover.compound_depths);
    require_all("compound_subsamplings", cover.compound_subsamplings);
    require("compound_clip_low", cover.compound_clip_low);
    require("compound_clip_high", cover.compound_clip_high);
    require("compound_weight_zero", cover.compound_weight_zero);
    require("compound_weight_max", cover.compound_weight_max);
    require("compound_negative_pred", cover.compound_negative_pred);
    require("compound_odd_average", cover.compound_odd_average);
    require_all("smooth_modes", cover.smooth_modes);
    require_all("smooth_subsamplings", cover.smooth_subsamplings);
    require_all("smooth_depths", cover.smooth_depths);
    require_all("wedge_blend_subsamplings", cover.wedge_blend_subsamplings);
    require_all("wedge_blend_depths", cover.wedge_blend_depths);
    // Smooth masks are checked for every block size that fits 128 samples.
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const size = static_cast<BlockSize>(b);
        bool const small = nyav2::block_width(size) <= 128 && nyav2::block_height(size) <= 128;
        CHECK((cover.smooth_sizes[b] != 0) == small);
    }
}

} // namespace

int main() {
    // `av2_combine_interintra` calls the blend through AVM's dispatch pointer. Point it at the
    // C version, the reference for this test.
    avm_dsp_rtcd();
    avm_highbd_blend_a64_mask = avm_highbd_blend_a64_mask_c;

    check_predicates();
    check_wedge_masks();
    check_diff_masks();
    check_compound_blend();
    check_inter_intra();
    check_coverage();
    return check_result();
}
