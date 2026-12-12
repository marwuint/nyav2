// Compares the decoder-side refinement tools with AVM:
// - opfl_distances against reduce_temporal_dist for every distance pair in [-40, 40];
// - opfl_difference and opfl_gradients against av2_copy_pred_array_highbd_c and
//   av2_compute_subpel_gradients_interp, every opfl block size, every reduced distance pair,
//   8, 10 and 12 bit, random, binary, stripe and flat samples; the bounds of `OpflValue`
//   (|tmp| <= 768, |gradient| <= 504) are reached and AVM's clamps (1023 and 511) never act;
// - opfl_solve against av2_opfl_mv_refinement and its clamp, n of 4 and 8, every distance
//   pair, gradients up to their bound, including determinants rounded to zero;
// - refinemv_sad against get_refinemv_sad for the four sizes the search scores;
// - whole compound blocks with optical flow, refine-MV or both through
//   av2_build_inter_predictors (encoder subpel function, so AVM reads a replicated border
//   where ours clips coordinates): luma, 4:2:0, 4:2:2 and 4:4:4 chroma, every block size the
//   tools allow, 8 and 10 bit, blocks at and over the picture edges, vectors pointing outside
//   the picture and near the search's overflow limit, both refinement switches, both search
//   kinds (centre kept or not), equal, unequal and zero distances. The samples and the stored
//   vectors (mv_refined, opfl_vxy_bufs, refinemv_subinfo) must match;
// - BAWP blocks through av2_build_inter_predictors: implicit and explicit luma (every list
//   index, both signs, near and far references), chroma with and without use_bawp_chroma,
//   every availability of the neighbours, every block size of at least 8, blocks at the
//   picture's right and bottom edges, flat and degenerate templates; and the morphological
//   prediction against av2_build_morph_pred.
// Coverage counters fail the test when a tracked case is never reached. AVM_SIMD_CAPS=0 leaves
// AVM's rtcd on C and the x86-64 baseline (SSE2) kernels.

#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/interp_filters.hpp"
#include "Inter/refinement.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <vector>

// AVM's inline helpers read frame buffers through pointers GCC cannot prove non-null.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/mvref_common.h"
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
bool av2_build_morph_pred(
    const AV2_COMMON* cm,
    MACROBLOCKD* xd,
    BLOCK_SIZE bsize,
    int mi_row,
    int mi_col
);
}
#pragma GCC diagnostic pop

namespace {

using nyav2::BitDepth;
using nyav2::ConstOpflView;
using nyav2::ConstPlaneView;
using nyav2::InterPred;
using nyav2::InterPredView;
using nyav2::Mv;
using nyav2::MvPair;
using nyav2::OpflDistances;
using nyav2::OpflValue;
using nyav2::OpflView;
using nyav2::PlaneSubsampling;
using nyav2::PlaneView;
using nyav2::Sample;

static_assert(nyav2::mv_refine_prec_bits == MV_REFINE_PREC_BITS);
static_assert(nyav2::opfl_grad_unit == OPFL_GRAD_UNIT);
static_assert(nyav2::max_ls_bits == MAX_LS_BITS);
static_assert(nyav2::opfl_mv_min == MV_1_16TH_PEL_MIN);
static_assert(nyav2::opfl_mv_max == MV_1_16TH_PEL_MAX);
static_assert(nyav2::refinemv_tile_side == REFINEMV_SUBBLOCK_WIDTH);
static_assert(nyav2::refinemv_search_range == DMVR_SEARCH_EXT_LINES);
static_assert(nyav2::mv_low == MV_LOW && nyav2::mv_upp == MV_UPP);

constexpr std::array depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

int max_value(BitDepth depth) {
    return nyav2::max_sample(depth);
}

int bits(BitDepth depth) {
    return nyav2::bit_count(depth);
}

// Every reduced distance pair (never both of magnitude 2).
constexpr std::array<OpflDistances, 12> distance_pairs = [] {
    std::array<OpflDistances, 12> pairs{};
    size_t k = 0;
    for (int const d0 : {-2, -1, 1, 2}) {
        for (int const d1 : {-2, -1, 1, 2}) {
            if (std::abs(d0) + std::abs(d1) <= 3) {
                pairs[k++] = {.d0 = d0, .d1 = d1};
            }
        }
    }
    return pairs;
}();

// Sample patterns of the kernel checks.
enum class Pattern : uint8_t {
    Random,
    Binary, // each sample 0 or the maximum
    Stripes, // columns or rows alternating 0 and the maximum
    Flat,
};
constexpr std::array patterns = {Pattern::Random, Pattern::Binary, Pattern::Stripes, Pattern::Flat};

std::vector<uint16_t> samples(int w, int h, BitDepth depth, Pattern pattern, std::mt19937& rng) {
    std::vector<uint16_t> out(static_cast<size_t>(w) * static_cast<size_t>(h));
    std::uniform_int_distribution<int> any(0, max_value(depth));
    std::bernoulli_distribution coin;
    bool const by_column = coin(rng);
    int const phase = any(rng) & 1;
    int const flat = any(rng);
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            int v = 0;
            switch (pattern) {
            case Pattern::Random:
                v = any(rng);
                break;
            case Pattern::Binary:
                v = coin(rng) ? max_value(depth) : 0;
                break;
            case Pattern::Stripes:
                v = (((by_column ? c : r) + phase) & 1) != 0 ? max_value(depth) : 0;
                break;
            case Pattern::Flat:
                v = flat;
                break;
            }
            out[static_cast<size_t>((r * w) + c)] = static_cast<uint16_t>(v);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------
// Distances.

void check_distances() {
    int cases = 0;
    int zero = 0;
    for (int a = -40; a <= 40; ++a) {
        for (int b = -40; b <= 40; ++b) {
            int d0 = a;
            int d1 = b;
            reduce_temporal_dist(&d0, &d1);
            std::optional<OpflDistances> const ours = nyav2::opfl_distances(a, b);
            if (a == 0 || b == 0) {
                CHECK(!ours.has_value());
                ++zero;
            } else {
                CHECK(ours.has_value() && ours->d0 == d0 && ours->d1 == d1);
            }
            ++cases;
        }
    }
    CHECK(zero > 0);
    std::println("distances: {} cases", cases);
}

// ---------------------------------------------------------------------------------------
// Difference and gradients.

struct GradientCoverage {
    int cases = 0;
    int max_grad = 0;
    int max_tmp = 0;
    std::array<int, 4> patterns{};
    std::array<int, 3> depths{};
};

void gradient_case(
    int w,
    int h,
    BitDepth depth,
    OpflDistances dist,
    Pattern pattern,
    std::mt19937& rng,
    GradientCoverage& coverage
) {
    std::vector<uint16_t> const p0 = samples(w, h, depth, pattern, rng);
    std::vector<uint16_t> p1 = samples(w, h, depth, pattern, rng);
    if (pattern == Pattern::Stripes && (rng() & 1) != 0) {
        // The worst gradient: both predictions alike, so a stripe of d0 * p0 - d1 * p1 spans
        // the whole range.
        p1 = p0;
    }
    auto const area = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<int16_t> avm_tmp(area);
    std::vector<int16_t> avm_pdiff(area);
    std::vector<int16_t> avm_gx(area);
    std::vector<int16_t> avm_gy(area);
    av2_copy_pred_array_highbd_c(
        p0.data(),
        p1.data(),
        w,
        avm_tmp.data(),
        avm_pdiff.data(),
        w,
        h,
        dist.d0,
        dist.d1,
        bits(depth),
        0
    );
    int grad_prec_bits = 0;
    av2_compute_subpel_gradients_interp(
        avm_tmp.data(),
        w,
        h,
        &grad_prec_bits,
        avm_gx.data(),
        avm_gy.data()
    );
    CHECK(grad_prec_bits == -1);

    std::vector<OpflValue> tmp(area);
    std::vector<OpflValue> pdiff(area);
    std::vector<OpflValue> gx(area);
    std::vector<OpflValue> gy(area);
    OpflView const t(tmp.data(), w, w, h);
    OpflView const d(pdiff.data(), w, w, h);
    nyav2::opfl_difference(
        ConstPlaneView(p0.data(), w, w, h),
        ConstPlaneView(p1.data(), w, w, h),
        dist,
        t,
        d,
        depth
    );
    nyav2::opfl_gradients(t, OpflView(gx.data(), w, w, h), OpflView(gy.data(), w, w, h));
    CHECK(tmp == std::vector<OpflValue>(avm_tmp.begin(), avm_tmp.end()));
    CHECK(pdiff == std::vector<OpflValue>(avm_pdiff.begin(), avm_pdiff.end()));
    CHECK(gx == std::vector<OpflValue>(avm_gx.begin(), avm_gx.end()));
    CHECK(gy == std::vector<OpflValue>(avm_gy.begin(), avm_gy.end()));
    for (size_t i = 0; i < area; ++i) {
        coverage.max_grad =
            std::max({coverage.max_grad, std::abs(int{gx[i]}), std::abs(int{gy[i]})});
        coverage.max_tmp = std::max(coverage.max_tmp, std::abs(int{tmp[i]}));
    }
    ++coverage.patterns[static_cast<size_t>(pattern)];
    ++coverage.depths[static_cast<size_t>((bits(depth) - 8) / 2)];
    ++coverage.cases;
}

void check_gradients(std::mt19937& rng) {
    GradientCoverage coverage;
    for (int const w : {8, 16, 32, 64, 128, 256}) {
        for (int const h : {8, 16, 32, 64, 128, 256}) {
            if (w * h > 64 * 128 && w != h) {
                continue;
            }
            for (BitDepth const depth : depths) {
                for (OpflDistances const dist : distance_pairs) {
                    for (Pattern const pattern : patterns) {
                        int const repeats = w * h <= 256 ? 6 : 1;
                        for (int k = 0; k < repeats; ++k) {
                            gradient_case(w, h, depth, dist, pattern, rng, coverage);
                        }
                    }
                }
            }
        }
    }
    // The bounds `OpflValue` states: reached, and inside AVM's clamps, which never act.
    CHECK(coverage.max_grad >= 500 && coverage.max_grad <= 504);
    CHECK(coverage.max_tmp >= 765 && coverage.max_tmp <= 768);
    CHECK(coverage.max_grad < OPFL_GRAD_CLAMP_VAL && coverage.max_tmp < OPFL_PRED_MAX);
    for (int const hits : coverage.patterns) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.depths) {
        CHECK(hits > 0);
    }
    std::println("gradients: {} cases, largest |gradient| {}", coverage.cases, coverage.max_grad);
}

// ---------------------------------------------------------------------------------------
// The least squares solve.

void check_solve(std::mt19937& rng) {
    int cases = 0;
    int singular = 0;
    int clipped = 0;
    int inner = 0;
    std::uniform_int_distribution<int> grad(-504, 504);
    std::uniform_int_distribution<int> diff(-256, 256);
    std::uniform_int_distribution<int> small(-3, 3);
    for (int const n : {4, 8}) {
        for (OpflDistances const dist : distance_pairs) {
            for (int kind = 0; kind < 5; ++kind) {
                for (int k = 0; k < 400; ++k) {
                    auto const area = static_cast<size_t>(n * n);
                    std::vector<int16_t> gx(area);
                    std::vector<int16_t> gy(area);
                    std::vector<int16_t> pd(area);
                    int const c = grad(rng);
                    for (size_t i = 0; i < area; ++i) {
                        switch (kind) {
                        case 0: // random
                            gx[i] = static_cast<int16_t>(grad(rng));
                            gy[i] = static_cast<int16_t>(grad(rng));
                            break;
                        case 1: // small gradients: offsets reach the limit
                            gx[i] = static_cast<int16_t>(small(rng));
                            gy[i] = static_cast<int16_t>(small(rng));
                            break;
                        case 2: // equal gradients: the determinant rounds to 0 or less
                            gx[i] = static_cast<int16_t>(c);
                            gy[i] = static_cast<int16_t>(c);
                            break;
                        case 3: // one direction only
                            gx[i] = static_cast<int16_t>(grad(rng));
                            gy[i] = 0;
                            break;
                        default: // extremes
                            gx[i] = static_cast<int16_t>((rng() & 1) != 0 ? 504 : -504);
                            gy[i] = static_cast<int16_t>((rng() & 1) != 0 ? 504 : -504);
                            break;
                        }
                        pd[i] = static_cast<int16_t>(
                            kind == 4 ? ((rng() & 1) != 0 ? 256 : -256) : diff(rng)
                        );
                    }
                    int vx0 = 0;
                    int vy0 = 0;
                    int vx1 = 0;
                    int vy1 = 0;
                    av2_opfl_mv_refinement(
                        pd.data(),
                        n,
                        gx.data(),
                        gy.data(),
                        n,
                        n,
                        n,
                        dist.d0,
                        dist.d1,
                        -1,
                        MV_REFINE_PREC_BITS,
                        &vx0,
                        &vy0,
                        &vx1,
                        &vy1
                    );
                    int const limit = nyav2::opfl_mv_delta_limit;
                    auto const clip = [&](int v) {
                        return std::clamp(v, -limit, limit);
                    };
                    std::optional<MvPair> const ours = nyav2::opfl_solve(
                        ConstOpflView(gx.data(), n, n, n),
                        ConstOpflView(gy.data(), n, n, n),
                        ConstOpflView(pd.data(), n, n, n),
                        dist
                    );
                    MvPair const delta = ours.value_or(MvPair{});
                    CHECK(delta[0].row == clip(vy0) && delta[0].col == clip(vx0));
                    CHECK(delta[1].row == clip(vy1) && delta[1].col == clip(vx1));
                    if (!ours) {
                        ++singular;
                        CHECK(vx0 == 0 && vy0 == 0 && vx1 == 0 && vy1 == 0);
                    } else if (
                        std::abs(vx0) > limit || std::abs(vy0) > limit || std::abs(vx1) > limit
                        || std::abs(vy1) > limit
                    ) {
                        ++clipped;
                    } else if (vx0 != 0 || vy0 != 0) {
                        ++inner;
                    }
                    ++cases;
                }
            }
        }
    }
    CHECK(singular > 0 && clipped > 0 && inner > 0);
    std::println("solve: {} cases, {} singular, {} clipped", cases, singular, clipped);
}

// ---------------------------------------------------------------------------------------
// The search's SAD.

void check_sad(std::mt19937& rng) {
    int cases = 0;
    for (BitDepth const depth : depths) {
        for (int const w : {12, 20}) {
            for (int const h : {12, 20}) {
                for (Pattern const pattern : patterns) {
                    for (int k = 0; k < 20; ++k) {
                        std::vector<uint16_t> a = samples(w, h, depth, pattern, rng);
                        std::vector<uint16_t> b = samples(w, h, depth, pattern, rng);
                        int const avm = get_refinemv_sad(a.data(), b.data(), w, w, h, bits(depth));
                        int const ours = nyav2::refinemv_sad(
                            ConstPlaneView(a.data(), w, w, h),
                            ConstPlaneView(b.data(), w, w, h),
                            depth
                        );
                        CHECK(avm == ours);
                        ++cases;
                    }
                }
            }
        }
    }
    std::println("sad: {} cases", cases);
}

// ---------------------------------------------------------------------------------------
// Whole blocks through AVM's block predictor.

// AVM reads up to AVM_INTERP_EXTEND + block side + 3 samples beyond the frame after its
// vector clamp, and refine-MV a few more; the border covers that for a 256 block.
constexpr int avm_border = 320;

// A plane with a border replicated from the coded edge, as AVM's frame buffers are.
struct Plane {
    int width = 0;
    int height = 0;
    int stride = 0;
    std::vector<uint16_t> data;

    Plane() = default;

    Plane(int w, int h)
        : width(w)
        , height(h)
        , stride((w + (2 * avm_border) + 15) & ~15) // AVM's SSE2 kernels store aligned rows
        , data(static_cast<size_t>(stride) * static_cast<size_t>(h + (2 * avm_border))) {}

    uint16_t& at(int x, int y) {
        return data[static_cast<size_t>(((y + avm_border) * stride) + x + avm_border)];
    }

    uint16_t* origin() {
        return &at(0, 0);
    }

    void extend() {
        for (int r = -avm_border; r < height + avm_border; ++r) {
            for (int c = -avm_border; c < width + avm_border; ++c) {
                if (r < 0 || r >= height || c < 0 || c >= width) {
                    at(c, r) = at(std::clamp(c, 0, width - 1), std::clamp(r, 0, height - 1));
                }
            }
        }
    }

    // A smooth picture with noise, so the refinements find gradients and minima to follow,
    // or noise alone.
    void fill(BitDepth depth, std::mt19937& rng, bool smooth) {
        std::uniform_int_distribution<int> any(0, max_value(depth));
        std::uniform_real_distribution<double> phase(0.0, 6.28);
        std::uniform_int_distribution<int> noise(-4, 4);
        double const fx = phase(rng) / 12.0;
        double const fy = phase(rng) / 15.0;
        double const p = phase(rng);
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                int v = any(rng);
                if (smooth) {
                    double const s = 0.5 + (0.45 * std::sin((fx * c) + (fy * r) + p));
                    v = std::clamp(
                        static_cast<int>(s * max_value(depth)) + (noise(rng) << (bits(depth) - 8)),
                        0,
                        max_value(depth)
                    );
                }
                at(c, r) = static_cast<uint16_t>(v);
            }
        }
        extend();
    }

    [[nodiscard]] ConstPlaneView coded() {
        return {origin(), stride, width, height};
    }

    [[nodiscard]] PlaneView coded_mut() {
        return {origin(), stride, width, height};
    }
};

struct Format {
    int ss_x = 0;
    int ss_y = 0;
};

constexpr std::array formats = {Format{1, 1}, Format{1, 0}, Format{0, 0}};

struct Picture {
    std::array<Plane, 3> planes;

    Picture(int w, int h, Format format) {
        planes[0] = Plane(w, h);
        planes[1] = Plane(w >> format.ss_x, h >> format.ss_y);
        planes[2] = Plane(w >> format.ss_x, h >> format.ss_y);
    }

    void fill(BitDepth depth, std::mt19937& rng, bool smooth) {
        for (Plane& p : planes) {
            p.fill(depth, rng, smooth);
        }
    }
};

BLOCK_SIZE block_size(int w, int h) {
    for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
        if (block_size_wide[b] == w && block_size_high[b] == h) {
            return static_cast<BLOCK_SIZE>(b);
        }
    }
    std::abort();
}

// Every block size with both sides at least 8.
std::vector<std::array<int, 2>> sizes_from_8() {
    std::vector<std::array<int, 2>> sizes;
    for (int b = 0; b < BLOCK_SIZES_ALL; ++b) {
        if (block_size_wide[b] >= 8 && block_size_high[b] >= 8) {
            sizes.push_back({block_size_wide[b], block_size_high[b]});
        }
    }
    return sizes;
}

template<typename T>
struct CFree {
    void operator()(T* p) const {
        std::free(p); // NOLINT(cppcoreguidelines-no-malloc)
    }
};

template<typename T>
std::unique_ptr<T, CFree<T>> zeroed() {
    return std::unique_ptr<T, CFree<T>>(static_cast<T*>(std::calloc(1, sizeof(T)))); // NOLINT
}

struct BlockSetup {
    Format format;
    BitDepth depth = BitDepth::Eight;
    int frame_w = 0; // luma, a multiple of 8
    int frame_h = 0;
    int mi_row = 0;
    int mi_col = 0;
    int bw = 0; // luma
    int bh = 0;
    PREDICTION_MODE mode = NEAR_NEARMV;
    bool compound = true;
    MvPair mvs{};
    int cur_hint = 32;
    std::array<int, 2> ref_hints{};
    bool refinemv_flag = false;
    int opfl_refine_type = REFINE_SWITCHABLE;
    int bawp_flag = 0; // 0 none, 1 implicit, 2 explicit negative, 3 explicit positive
    bool bawp_chroma = false;
    bool use_amvd = false;
    InterpFilter filter = MULTITAP_SHARP;
    bool above = true;
    bool left = true;
};

// AVM's decoder state for one block: a frame with two references, the block's mode info and
// the buffers the block predictor needs.
struct Avm {
    std::unique_ptr<AV2_COMMON, CFree<AV2_COMMON>> cm = zeroed<AV2_COMMON>();
    std::unique_ptr<MACROBLOCKD, CFree<MACROBLOCKD>> xd = zeroed<MACROBLOCKD>();
    std::unique_ptr<RefCntBuffer, CFree<RefCntBuffer>> cur = zeroed<RefCntBuffer>();
    std::array<std::unique_ptr<RefCntBuffer, CFree<RefCntBuffer>>, 2> refs{
        zeroed<RefCntBuffer>(),
        zeroed<RefCntBuffer>(),
    };
    MB_MODE_INFO mi{};
    MB_MODE_INFO* mi_ptr = &mi;
    std::vector<CONV_BUF_TYPE> conv = std::vector<CONV_BUF_TYPE>(MAX_SB_SQUARE);
    std::vector<int16_t> gxy = std::vector<int16_t>(4 * MAX_SB_SQUARE);
    std::vector<uint16_t> opfl_dst = std::vector<uint16_t>(2 * MAX_SB_SQUARE);
    std::vector<int> vxy = std::vector<int>(4 * N_OF_OFFSETS);

    Avm(BlockSetup const& s, Picture& current, std::array<Picture*, 2> const& references) {
        AV2_COMMON& c = *cm;
        c.seq_params.bit_depth = static_cast<avm_bit_depth_t>(bits(s.depth));
        c.seq_params.enable_opfl_refine = AVM_OPFL_REFINE_AUTO;
        c.seq_params.enable_refinemv = 1;
        c.seq_params.enable_tip_refinemv = 0;
        c.seq_params.order_hint_info.order_hint_bits_minus_1 = 6;
        c.features.opfl_refine_type = static_cast<OPTFLOW_REFINE_TYPE>(s.opfl_refine_type);
        c.features.enable_imp_msk_bld = 0;
        c.current_frame.frame_type = INTER_FRAME;
        c.width = s.frame_w;
        c.height = s.frame_h;
        c.mi_params.mi_cols = s.frame_w / 4;
        c.mi_params.mi_rows = s.frame_h / 4;
        c.cur_frame = cur.get();
        cur->display_order_hint = static_cast<unsigned>(s.cur_hint);
        for (int r = 0; r < 2; ++r) {
            refs[static_cast<size_t>(r)]->display_order_hint =
                static_cast<unsigned>(s.ref_hints[static_cast<size_t>(r)]);
            c.remapped_ref_idx[r] = r;
            c.ref_frame_map[r] = refs[static_cast<size_t>(r)].get();
            av2_setup_scale_factors_for_frame(
                &c.ref_scale_factors[r],
                s.frame_w,
                s.frame_h,
                s.frame_w,
                s.frame_h
            );
            c.ref_frame_relative_dist[r] =
                std::abs(s.cur_hint - s.ref_hints[static_cast<size_t>(r)]);
        }

        mi.mode = s.mode;
        mi.ref_frame[0] = 0;
        mi.ref_frame[1] = s.compound ? 1 : NONE_FRAME;
        mi.mv[0].as_mv =
            MV{.row = static_cast<MV_COMP_DATA_TYPE>(s.mvs[0].row),
               .col = static_cast<MV_COMP_DATA_TYPE>(s.mvs[0].col)};
        mi.mv[1].as_mv =
            MV{.row = static_cast<MV_COMP_DATA_TYPE>(s.mvs[1].row),
               .col = static_cast<MV_COMP_DATA_TYPE>(s.mvs[1].col)};
        mi.interp_fltr = s.filter;
        mi.motion_mode = SIMPLE_TRANSLATION;
        mi.interinter_comp.type = COMPOUND_AVERAGE;
        mi.cwp_idx = CWP_EQUAL;
        mi.refinemv_flag = s.refinemv_flag ? 1 : 0;
        mi.comp_group_idx = 0;
        BLOCK_SIZE const bsize = block_size(s.bw, s.bh);
        mi.sb_type[0] = bsize;
        mi.sb_type[1] = bsize;
        mi.chroma_ref_info.mi_row_chroma_base = s.mi_row;
        mi.chroma_ref_info.mi_col_chroma_base = s.mi_col;
        mi.chroma_ref_info.bsize_base = bsize;
        mi.chroma_ref_info.is_chroma_ref = 1;
        mi.pb_mv_precision = MV_PRECISION_ONE_EIGHTH_PEL;
        mi.max_mv_precision = MV_PRECISION_ONE_EIGHTH_PEL;
        mi.bawp_flag[0] = static_cast<int8_t>(s.bawp_flag);
        mi.bawp_flag[1] = static_cast<int8_t>(s.bawp_chroma ? 1 : 0);
        mi.use_amvd = s.use_amvd ? 1 : 0;

        MACROBLOCKD& x = *xd;
        x.mi = &mi_ptr;
        x.tree_type = SHARED_PART;
        x.bd = bits(s.depth);
        x.global_motion = c.global_motion;
        x.block_ref_scale_factors[0] = &c.ref_scale_factors[0];
        x.block_ref_scale_factors[1] = &c.ref_scale_factors[1];
        x.tmp_conv_dst = conv.data();
        x.opfl_gxy_bufs = gxy.data();
        x.opfl_dst_bufs = opfl_dst.data();
        x.opfl_vxy_bufs = vxy.data();
        int const mi_x = s.mi_col * MI_SIZE;
        int const mi_y = s.mi_row * MI_SIZE;
        x.mb_to_left_edge = -(mi_x * 8);
        x.mb_to_right_edge = (s.frame_w - mi_x - s.bw) * 8;
        x.mb_to_top_edge = -(mi_y * 8);
        x.mb_to_bottom_edge = (s.frame_h - mi_y - s.bh) * 8;
        x.up_available = s.above;
        x.left_available = s.left;
        x.width = static_cast<uint8_t>(std::min(s.bw / 4, 255));
        x.height = static_cast<uint8_t>(std::min(s.bh / 4, 255));
        x.is_chroma_ref = true;
        for (int p = 0; p < 3; ++p) {
            auto& pd = x.plane[p];
            int const ssx = p == 0 ? 0 : s.format.ss_x;
            int const ssy = p == 0 ? 0 : s.format.ss_y;
            pd.subsampling_x = ssx;
            pd.subsampling_y = ssy;
            pd.width = static_cast<uint16_t>(s.bw >> ssx);
            pd.height = static_cast<uint16_t>(s.bh >> ssy);
            auto setup = [&](buf_2d& buf, Plane& plane) {
                buf.buf0 = plane.origin();
                buf.buf = plane.origin() + ((mi_y >> ssy) * plane.stride) + (mi_x >> ssx);
                buf.stride = plane.stride;
                buf.width = plane.width;
                buf.height = plane.height;
                buf.crop_width = plane.width;
                buf.crop_height = plane.height;
            };
            setup(pd.dst, current.planes[static_cast<size_t>(p)]);
            for (int r = 0; r < 2; ++r) {
                setup(
                    pd.pre[r],
                    references[static_cast<size_t>(r)]->planes[static_cast<size_t>(p)]
                );
            }
        }
    }

    void predict(BlockSetup const& s, int plane) {
        int const ssx = plane == 0 ? 0 : s.format.ss_x;
        int const ssy = plane == 0 ? 0 : s.format.ss_y;
        av2_build_inter_predictors(
            cm.get(),
            xd.get(),
            plane,
            &mi,
            nullptr,
            0,
            0,
            s.bw >> ssx,
            s.bh >> ssy,
            s.mi_col * MI_SIZE,
            s.mi_row * MI_SIZE,
            nullptr,
            av2_enc_calc_subpel_params
        );
    }
};

// The block's samples of a plane.
std::vector<uint16_t> block_samples(Plane& plane, int x, int y, int w, int h) {
    std::vector<uint16_t> out;
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            out.push_back(plane.at(x + c, y + r));
        }
    }
    return out;
}

struct RefineCoverage {
    int cases = 0;
    std::array<int, 3> tools{}; // optical flow only, refine-MV only, both
    std::array<int, 2> centre{}; // search keeps the centre or not
    int moved = 0; // the search chose an offset
    int stayed = 0;
    int overflow = 0; // the search stopped at the overflow check
    int zero_distance = 0;
    int unequal = 0;
    int edge = 0; // the block reaches past the picture
    int outside = 0; // a vector points beyond the picture
    int opfl4 = 0;
    int opfl8 = 0;
    int refined = 0; // a non-zero optical flow offset
    // Block sizes reached by each tool: optical flow, refine-MV.
    std::array<std::vector<int>, 2> tool_sizes{
        std::vector<int>(BLOCK_SIZES_ALL),
        std::vector<int>(BLOCK_SIZES_ALL)
    };
    std::array<std::array<int, 3>, 2> tool_formats{};
    std::array<std::array<int, 2>, 2> tool_depths{};
    std::array<int, 2> tool_edges{};
};

// One compound block with refinement, every plane, ours against AVM.
void refine_case(BlockSetup const& s, std::mt19937& rng, RefineCoverage& coverage) {
    Picture current(s.frame_w, s.frame_h, s.format);
    Picture ref0(s.frame_w, s.frame_h, s.format);
    Picture ref1(s.frame_w, s.frame_h, s.format);
    current.fill(s.depth, rng, false);
    bool const smooth = (rng() % 4) != 0;
    ref0.fill(s.depth, rng, smooth);
    if (smooth && (rng() & 1) != 0) {
        ref1 = ref0;
    } else {
        ref1.fill(s.depth, rng, smooth);
    }
    Avm avm(s, current, {&ref0, &ref1});
    MB_MODE_INFO* const mi = &avm.mi;
    bool const optflow = is_optflow_refinement_enabled(avm.cm.get(), avm.xd.get(), mi, 0, 0) != 0;
    // The refine-MV flag as a bitstream gives it (read_refinemv): inferred for the default
    // modes, read only where the block may switch it, 0 otherwise.
    bool const is_default = default_refinemv_modes(mi) != 0;
    bool const is_switchable = switchable_refinemv_flag(avm.cm.get(), mi) != 0;
    if (is_default) {
        mi->refinemv_flag = static_cast<uint8_t>(get_default_refinemv_flag(avm.cm.get(), mi));
    } else if (!is_switchable) {
        mi->refinemv_flag = 0;
    }
    bool const refinemv =
        mi->refinemv_flag != 0
        && (!is_default
            || (mi->comp_group_idx == 0 && mi->interinter_comp.type == COMPOUND_AVERAGE));
    if (!optflow && !refinemv) {
        return;
    }
    bool const keep_centre = !is_switchable;

    auto ours_mvs = std::make_unique<nyav2::RefinedMvs>();
    nyav2::RefinemvMemo memo;
    auto const n_side = static_cast<size_t>(nyav2::max_inter_block_size);
    std::vector<InterPred> pred0(n_side * n_side);
    std::vector<InterPred> pred1(n_side * n_side);
    int const planes = 3;
    for (int plane = 0; plane < planes; ++plane) {
        int const ssx = plane == 0 ? 0 : s.format.ss_x;
        int const ssy = plane == 0 ? 0 : s.format.ss_y;
        int const x = (s.mi_col * MI_SIZE) >> ssx;
        int const y = (s.mi_row * MI_SIZE) >> ssy;
        int const w = s.bw >> ssx;
        int const h = s.bh >> ssy;
        avm.predict(s, plane);
        std::vector<uint16_t> const expected =
            block_samples(current.planes[static_cast<size_t>(plane)], x, y, w, h);

        nyav2::RefinedCompoundBlock block{
            .x = x,
            .y = y,
            .width = w,
            .height = h,
            .chroma = plane > 0,
            .sub = {.x = ssx, .y = ssy},
            .mvs = s.mvs,
            .references =
                {
                    ref0.planes[static_cast<size_t>(plane)].coded(),
                    ref1.planes[static_cast<size_t>(plane)].coded(),
                },
            .distances = {s.cur_hint - s.ref_hints[0], s.cur_hint - s.ref_hints[1]},
            .optflow = optflow,
            .refinemv = refinemv,
            .keep_centre = keep_centre,
            .depth = s.depth,
        };
        InterPredView const p0(pred0.data(), w, w, h);
        InterPredView const p1(pred1.data(), w, w, h);
        if (plane == 0 && refinemv) {
            block.memo = &memo;
            nyav2::predict_refined_compound(block, *ours_mvs, p0, p1);
            ours_mvs->refine.fill({});
        }
        nyav2::predict_refined_compound(block, *ours_mvs, p0, p1);
        std::vector<uint16_t> out(static_cast<size_t>(w * h));
        PlaneView const dst(out.data(), w, w, h);
        nyav2::compound_average(p0, p1, nyav2::cwp_equal, dst, s.depth);
        CHECK(out == expected);
        if (out != expected) {
            std::println(
                stderr,
                "  plane {} {}x{} at ({}, {}) fmt {}{} bd {} mode {} opfl {} refinemv {} centre {} "
                "mvs ({},{}) ({},{})",
                plane,
                s.bw,
                s.bh,
                s.mi_col * 4,
                s.mi_row * 4,
                s.format.ss_x,
                s.format.ss_y,
                bits(s.depth),
                static_cast<int>(s.mode),
                optflow,
                refinemv,
                keep_centre,
                s.mvs[0].row,
                s.mvs[0].col,
                s.mvs[1].row,
                s.mvs[1].col
            );
            return;
        }
    }

    // The stored vectors of luma.
    MACROBLOCKD const& xd = *avm.xd;
    if (refinemv) {
        bool any_moved = false;
        for (int r = 0; r < s.bh / 4; ++r) {
            for (int c = 0; c < s.bw / 4; ++c) {
                REFINEMV_SUBMB_INFO const& info = xd.refinemv_subinfo[(r * MAX_MIB_SIZE) + c];
                MvPair const& ours = ours_mvs->refine[nyav2::RefinedMvs::index(r, c)];
                for (size_t list = 0; list < 2; ++list) {
                    CHECK(ours[list].row == info.refinemv[list].as_mv.row);
                    CHECK(ours[list].col == info.refinemv[list].as_mv.col);
                }
                any_moved = any_moved || ours[0] != s.mvs[0];
            }
        }
        ++(any_moved ? coverage.moved : coverage.stayed);
    }
    if (optflow) {
        int const n = opfl_get_subblock_size(s.bw, s.bh, 0, 1);
        ++(n == 4 ? coverage.opfl4 : coverage.opfl8);
        int const per_row = s.bw / n;
        for (int r = 0; r < s.bh / n; ++r) {
            for (int c = 0; c < per_row; ++c) {
                int const idx = (r * per_row) + c;
                size_t const k = nyav2::RefinedMvs::index(r * n / 4, c * n / 4);
                MvPair const& opfl = ours_mvs->opfl[k];
                MvPair const& delta = ours_mvs->delta[k];
                for (size_t list = 0; list < 2; ++list) {
                    MV const avm_mv = xd.mv_refined[(2 * idx) + static_cast<int>(list)].as_mv;
                    CHECK(opfl[list].row == avm_mv.row && opfl[list].col == avm_mv.col);
                }
                CHECK(delta[0].col == avm.vxy[static_cast<size_t>(idx)]);
                CHECK(delta[1].col == avm.vxy[static_cast<size_t>(N_OF_OFFSETS + idx)]);
                CHECK(delta[0].row == avm.vxy[static_cast<size_t>((2 * N_OF_OFFSETS) + idx)]);
                CHECK(delta[1].row == avm.vxy[static_cast<size_t>((3 * N_OF_OFFSETS) + idx)]);
                if (delta[0] != Mv{}) {
                    ++coverage.refined;
                }
            }
        }
    }

    ++coverage.tools[optflow && refinemv ? 2 : (refinemv ? 1 : 0)];
    bool const at_edge = (s.mi_col * 4) + s.bw > s.frame_w || (s.mi_row * 4) + s.bh > s.frame_h;
    for (size_t tool = 0; tool < 2; ++tool) {
        if (tool == 0 ? optflow : refinemv) {
            ++coverage.tool_sizes[tool][static_cast<size_t>(block_size(s.bw, s.bh))];
            ++coverage.tool_formats
                  [tool][s.format.ss_x + s.format.ss_y == 2 ? 0 : (s.format.ss_x == 1 ? 1 : 2)];
            ++coverage.tool_depths[tool][s.depth == BitDepth::Eight ? 0 : 1];
            coverage.tool_edges[tool] += at_edge ? 1 : 0;
        }
    }
    if (refinemv) {
        ++coverage.centre[keep_centre ? 0 : 1];
    }
    int const d0 = s.cur_hint - s.ref_hints[0];
    int const d1 = s.cur_hint - s.ref_hints[1];
    if (d0 == 0 || d1 == 0) {
        ++coverage.zero_distance;
    } else if (std::abs(d0) != std::abs(d1)) {
        ++coverage.unequal;
    }
    coverage.edge += at_edge ? 1 : 0;
    ++coverage.cases;
}

int random_mv(std::mt19937& rng, int far_limit) {
    std::uniform_int_distribution<int> near(-64, 64);
    std::uniform_int_distribution<int> far(-far_limit, far_limit);
    return (rng() % 3) == 0 ? far(rng) : near(rng);
}

void check_refinement(std::mt19937& rng) {
    RefineCoverage coverage;
    std::vector<std::array<int, 2>> const sizes = sizes_from_8();

    // Modes: optical flow only (REFINE_SWITCHABLE *_OPTFLOW without refinemv, or REFINE_ALL),
    // refine-MV only (NEAR_NEARMV under REFINE_SWITCHABLE), both.
    struct ModeChoice {
        PREDICTION_MODE mode;
        int opfl_type;
        bool refinemv;
    };

    constexpr std::array choices = {
        ModeChoice{NEW_NEWMV_OPTFLOW, REFINE_SWITCHABLE, false},
        ModeChoice{NEAR_NEWMV_OPTFLOW, REFINE_SWITCHABLE, false},
        ModeChoice{NEW_NEWMV, REFINE_ALL, false},
        ModeChoice{NEAR_NEARMV, REFINE_SWITCHABLE, true},
        ModeChoice{NEAR_NEARMV_OPTFLOW, REFINE_SWITCHABLE, true},
        ModeChoice{JOINT_NEWMV_OPTFLOW, REFINE_SWITCHABLE, true},
        ModeChoice{NEW_NEWMV_OPTFLOW, REFINE_SWITCHABLE, true},
        ModeChoice{NEW_NEWMV, REFINE_ALL, true},
    };
    int iteration = 0;
    for (int round = 0; round < 3; ++round) {
        for (auto const& [bw, bh] : sizes) {
            for (ModeChoice const& choice : choices) {
                ++iteration;
                BlockSetup s;
                s.format = formats[static_cast<size_t>(iteration) % formats.size()];
                s.depth = (iteration / 3) % 2 == 0 ? BitDepth::Eight : BitDepth::Ten;
                // Frames a little larger than the block, so blocks sit at and over the edges.
                std::uniform_int_distribution<int> extra(0, 6);
                s.frame_w = std::max(
                    16,
                    bw + (8 * extra(rng)) - ((rng() % 3 == 0) ? std::min(bw / 2, 16) : 0)
                );
                s.frame_h = std::max(
                    16,
                    bh + (8 * extra(rng)) - ((rng() % 3 == 0) ? std::min(bh / 2, 16) : 0)
                );
                s.frame_w = (s.frame_w + 7) & ~7;
                s.frame_h = (s.frame_h + 7) & ~7;
                s.bw = bw;
                s.bh = bh;
                // Block positions in mi units, aligned to the block (AV2 partitions).
                auto const position = [&](int frame, int side) {
                    int const step = std::min(side, 64) / 4;
                    int const last = std::max(0, ((frame / 4) - 1) / step);
                    std::uniform_int_distribution<int> pick(0, last);
                    return pick(rng) * step;
                };
                s.mi_col = position(s.frame_w, bw);
                s.mi_row = position(s.frame_h, bh);
                s.mode = choice.mode;
                s.opfl_refine_type = choice.opfl_type;
                s.filter = MULTITAP_SHARP;
                // Distances: two-sided, equal for refine-MV; sometimes one of them zero
                // (optical flow then keeps the vectors) or unequal.
                std::uniform_int_distribution<int> dist(1, 6);
                int const a = dist(rng);
                int const b = choice.refinemv ? a : ((rng() % 4) == 0 ? a : dist(rng));
                s.cur_hint = 32;
                bool const swap = (rng() & 1) != 0;
                s.ref_hints = swap ? std::array{32 + a, 32 - b} : std::array{32 - a, 32 + b};
                if (!choice.refinemv && (rng() % 10) == 0) {
                    s.ref_hints[rng() & 1] = 32;
                }
                s.refinemv_flag = choice.refinemv;
                int const far = 8 * (std::max(s.frame_w, s.frame_h) + 40);
                for (Mv& mv : s.mvs) {
                    mv = Mv{.row = random_mv(rng, far), .col = random_mv(rng, far)};
                }
                if (choice.refinemv && (rng() % 8) == 0) {
                    // Near the search's overflow check.
                    s.mvs[rng() & 1].col = (rng() & 1) != 0
                                               ? MV_UPP - 17 + static_cast<int>(rng() % 3)
                                               : MV_LOW + 33 - static_cast<int>(rng() % 3);
                    ++coverage.overflow;
                }
                for (Mv const& mv : s.mvs) {
                    if (std::abs(mv.col) / 8 > s.frame_w || std::abs(mv.row) / 8 > s.frame_h) {
                        ++coverage.outside;
                        break;
                    }
                }
                refine_case(s, rng, coverage);
            }
        }
    }
    for (int const hits : coverage.tools) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.centre) {
        CHECK(hits > 0);
    }
    // Every size each tool allows (both sides at least 8; refine-MV also a side of 16), and
    // refine-MV never on a size it does not allow.
    for (auto const& [bw, bh] : sizes) {
        auto const b = static_cast<size_t>(block_size(bw, bh));
        CHECK(coverage.tool_sizes[0][b] > 0);
        CHECK((coverage.tool_sizes[1][b] > 0) == (bw >= 16 || bh >= 16));
    }
    for (size_t tool = 0; tool < 2; ++tool) {
        for (int const hits : coverage.tool_formats[tool]) {
            CHECK(hits > 0);
        }
        for (int const hits : coverage.tool_depths[tool]) {
            CHECK(hits > 0);
        }
        CHECK(coverage.tool_edges[tool] > 0);
    }
    CHECK(coverage.moved > 0 && coverage.stayed > 0 && coverage.overflow > 0);
    CHECK(coverage.zero_distance > 0 && coverage.unequal > 0);
    CHECK(coverage.edge > 0 && coverage.outside > 0);
    CHECK(coverage.opfl4 > 0 && coverage.opfl8 > 0 && coverage.refined > 0);
    std::println(
        "refined blocks: {} cases (opfl {}, refinemv {}, both {}; moved {}, stayed {}; edge {})",
        coverage.cases,
        coverage.tools[0],
        coverage.tools[1],
        coverage.tools[2],
        coverage.moved,
        coverage.stayed,
        coverage.edge
    );
}

// ---------------------------------------------------------------------------------------
// BAWP.

struct BawpCoverage {
    int cases = 0;
    std::array<int, 4> kinds{}; // implicit, explicit negative, explicit positive, morph
    std::array<int, 3> lists{};
    int far = 0;
    std::array<int, 4> neighbours{}; // none, above, left, both
    int chroma = 0;
    int chroma_without = 0; // use_bawp_chroma 0
    int edge = 0;
    int flat = 0; // nor or der of zero
    int twelve = 0; // a luma side of 12 inside the picture
    int chroma_odd_unit = 0; // a 4:2:0 chroma side of 2 or 6 inside the picture
    std::array<int, 3> formats{};
    std::array<int, 2> depths{};
    std::vector<int> sizes = std::vector<int>(BLOCK_SIZES_ALL);
};

void bawp_case(BlockSetup const& s, std::mt19937& rng, BawpCoverage& coverage) {
    Picture current(s.frame_w, s.frame_h, s.format);
    Picture ref0(s.frame_w, s.frame_h, s.format);
    Picture ref1(s.frame_w, s.frame_h, s.format);
    bool const flat = (rng() % 8) == 0;
    current.fill(s.depth, rng, true);
    ref0.fill(s.depth, rng, !flat);
    if (flat) {
        // A constant reference: der is 0.
        for (Plane& p : ref0.planes) {
            std::ranges::fill(p.data, static_cast<uint16_t>(max_value(s.depth) / 3));
        }
        ++coverage.flat;
    }
    Avm avm(s, current, {&ref0, &ref1});

    int luma_alpha = 1 << nyav2::bawp_shift;
    for (int plane = 0; plane < 3; ++plane) {
        int const ssx = plane == 0 ? 0 : s.format.ss_x;
        int const ssy = plane == 0 ? 0 : s.format.ss_y;
        PlaneSubsampling const sub{.x = ssx, .y = ssy};
        int const x = (s.mi_col * MI_SIZE) >> ssx;
        int const y = (s.mi_row * MI_SIZE) >> ssy;
        int const w = s.bw >> ssx;
        int const h = s.bh >> ssy;
        Plane& cur_plane = current.planes[static_cast<size_t>(plane)];
        Plane& ref_plane = ref0.planes[static_cast<size_t>(plane)];

        // Ours first: AVM writes its prediction into the current picture.
        std::vector<uint16_t> out(static_cast<size_t>(w * h));
        PlaneView const dst(out.data(), w, w, h);
        nyav2::predict_inter(
            ref_plane.coded(),
            nyav2::inter_position(x, y, s.mvs[0], nyav2::MvUnit::EighthLuma, sub),
            static_cast<nyav2::InterpFilter>(s.filter),
            dst,
            s.depth
        );
        bool const apply = plane == 0 || s.bawp_chroma;
        if (apply) {
            nyav2::BawpPosition const ref_pos =
                nyav2::bawp_reference_position(s.mi_row, s.mi_col, s.mvs[0], sub);
            nyav2::BawpBlock const block{
                .x = x,
                .y = y,
                .width = w,
                .height = h,
                .ref_x = ref_pos.x,
                .ref_y = ref_pos.y,
                .plane_width = cur_plane.width,
                .plane_height = cur_plane.height,
                .chroma = plane > 0,
                .above = s.above,
                .left = s.left,
            };
            nyav2::BawpAlpha mode = nyav2::BawpAlpha::Chroma;
            int alpha = luma_alpha;
            if (plane == 0 && s.bawp_flag == 1) {
                mode = nyav2::BawpAlpha::Derived;
            } else if (plane == 0) {
                mode = nyav2::BawpAlpha::Explicit;
                int const list_index =
                    s.mode == NEARMV ? 0 : (s.mode == NEWMV && s.use_amvd ? 1 : 2);
                int const dist = std::abs(s.cur_hint - s.ref_hints[0]);
                alpha = nyav2::bawp_explicit_alpha(list_index, dist, s.bawp_flag == 3);
                ++coverage.lists[static_cast<size_t>(list_index)];
                coverage.far += dist > 4 ? 1 : 0;
            }
            nyav2::BawpParams const params =
                nyav2::bawp_params(cur_plane.coded(), ref_plane.coded(), block, mode, alpha);
            if (plane == 0) {
                luma_alpha = params.alpha;
            }
            nyav2::apply_bawp(dst, params, s.depth);
        }

        avm.predict(s, plane);
        CHECK(out == block_samples(cur_plane, x, y, w, h));
        if (out != block_samples(cur_plane, x, y, w, h)) {
            std::println(
                stderr,
                "  bawp plane {} {}x{} at ({}, {}) flag {} chroma {} above {} left {} mv ({},{})",
                plane,
                s.bw,
                s.bh,
                s.mi_col * 4,
                s.mi_row * 4,
                s.bawp_flag,
                s.bawp_chroma,
                s.above,
                s.left,
                s.mvs[0].row,
                s.mvs[0].col
            );
            return;
        }
        if (plane > 0) {
            ++(s.bawp_chroma ? coverage.chroma : coverage.chroma_without);
        }
    }
    ++coverage.kinds[static_cast<size_t>(s.bawp_flag - 1)];
    ++coverage.neighbours[(s.above ? 1U : 0U) + (s.left ? 2U : 0U)];
    ++coverage.formats[s.format.ss_x + s.format.ss_y == 2 ? 0 : (s.format.ss_x == 1 ? 1 : 2)];
    ++coverage.depths[s.depth == BitDepth::Eight ? 0 : 1];
    ++coverage.sizes[static_cast<size_t>(block_size(s.bw, s.bh))];
    if ((s.mi_col * 4) + s.bw > s.frame_w || (s.mi_row * 4) + s.bh > s.frame_h) {
        ++coverage.edge;
    }
    int const left_w = s.frame_w - (s.mi_col * 4);
    int const left_h = s.frame_h - (s.mi_row * 4);
    if ((left_w == 12 && s.bw > 12) || (left_h == 12 && s.bh > 12)) {
        ++coverage.twelve;
    }
    if (s.format.ss_x == 1 && s.format.ss_y == 1 && s.bawp_chroma
        && ((left_w < s.bw && left_w % 8 == 4) || (left_h < s.bh && left_h % 8 == 4))) {
        ++coverage.chroma_odd_unit;
    }
    ++coverage.cases;
}

// The morphological prediction: BAWP of an intra block copy, with the current picture as
// the reference, against av2_build_morph_pred.
void morph_case(BlockSetup const& s, std::mt19937& rng, BawpCoverage& coverage) {
    Picture current(s.frame_w, s.frame_h, s.format);
    current.fill(s.depth, rng, (rng() & 1) != 0);
    Picture unused(16, 16, s.format);
    Avm avm(s, current, {&unused, &unused});
    Plane& luma = current.planes[0];
    int const x = s.mi_col * MI_SIZE;
    int const y = s.mi_row * MI_SIZE;
    // The intra block copy prediction: the samples the vector points at.
    int const dx = s.mvs[0].col / 8;
    int const dy = s.mvs[0].row / 8;
    for (int r = 0; r < s.bh; ++r) {
        for (int c = 0; c < s.bw; ++c) {
            luma.at(x + c, y + r) = luma.at(
                std::clamp(x + c + dx, 0, luma.width - 1),
                std::clamp(y + r + dy, 0, luma.height - 1)
            );
        }
    }
    std::vector<uint16_t> out = block_samples(luma, x, y, s.bw, s.bh);
    PlaneView const dst(out.data(), s.bw, s.bw, s.bh);
    nyav2::BawpPosition const ref_pos =
        nyav2::bawp_reference_position(s.mi_row, s.mi_col, s.mvs[0], {});
    nyav2::BawpBlock const block{
        .x = x,
        .y = y,
        .width = s.bw,
        .height = s.bh,
        .ref_x = ref_pos.x,
        .ref_y = ref_pos.y,
        .plane_width = luma.width,
        .plane_height = luma.height,
        .chroma = false,
        .above = s.above,
        .left = s.left,
    };
    nyav2::BawpParams const params =
        nyav2::bawp_params(luma.coded(), luma.coded(), block, nyav2::BawpAlpha::Derived, 0);
    nyav2::apply_bawp(dst, params, s.depth);
    avm.mi.morph_pred = 1;
    avm.mi.use_intrabc[0] = 1;
    CHECK(
        av2_build_morph_pred(avm.cm.get(), avm.xd.get(), block_size(s.bw, s.bh), s.mi_row, s.mi_col)
    );
    CHECK(out == block_samples(luma, x, y, s.bw, s.bh));
    ++coverage.kinds[3];
    ++coverage.cases;
}

void check_bawp(std::mt19937& rng) {
    BawpCoverage coverage;
    std::vector<std::array<int, 2>> const sizes = sizes_from_8();
    int iteration = 0;
    for (int round = 0; round < 4; ++round) {
        for (auto const& [bw, bh] : sizes) {
            for (int kind = 1; kind <= 4; ++kind) {
                ++iteration;
                BlockSetup s;
                s.format = formats[static_cast<size_t>(iteration) % formats.size()];
                s.depth = (iteration / 3) % 2 == 0 ? BitDepth::Eight : BitDepth::Ten;
                s.bw = bw;
                s.bh = bh;
                std::uniform_int_distribution<int> extra(1, 4);
                s.frame_w = bw + (8 * extra(rng)) + 8;
                s.frame_h = bh + (8 * extra(rng)) + 8;
                bool const edge = (rng() % 3) == 0;
                // In mi units; a block over the right or bottom edge when `edge`.
                int const step_x = std::min(bw, 64) / 4;
                int const step_y = std::min(bh, 64) / 4;
                s.mi_col = edge ? (((s.frame_w - 8) / 4) / step_x) * step_x : step_x;
                s.mi_row =
                    edge && (rng() & 1) != 0 ? (((s.frame_h - 8) / 4) / step_y) * step_y : step_y;
                if (s.mi_col == 0) {
                    s.mi_col = step_x;
                }
                if (s.mi_row == 0) {
                    s.mi_row = step_y;
                }
                // 12 samples left in the picture (a block of an uneven split sits at 4 mod 8):
                // the template of a 12-sample side reads 8 samples.
                // With 4 left, the 4:2:0 chroma side is 2 (no template); with 12, 6 (4 samples).
                if (edge && (rng() & 1) != 0) {
                    int const left_over = (rng() & 1) != 0 ? 12 : 4;
                    if (bw > left_over) {
                        s.mi_col = (s.frame_w - left_over) / 4;
                    }
                    if (bh > left_over) {
                        s.mi_row = (s.frame_h - left_over) / 4;
                    }
                }
                s.compound = false;
                std::array const single_modes = {NEARMV, NEWMV};
                s.mode = single_modes[rng() & 1];
                s.use_amvd = (rng() & 1) != 0;
                std::uniform_int_distribution<int> hint(1, 8);
                s.cur_hint = 32;
                s.ref_hints = {32 - hint(rng), 32 + 1};
                std::array const filters = {EIGHTTAP_REGULAR, EIGHTTAP_SMOOTH, MULTITAP_SHARP};
                s.filter = filters[rng() % 3];
                s.above = (rng() % 4) != 0;
                s.left = (rng() % 4) != 0;
                // A vector that keeps both templates in the picture.
                int const x = s.mi_col * 4;
                int const y = s.mi_row * 4;
                int const vis_w = std::min(s.frame_w - x, bw);
                int const vis_h = std::min(s.frame_h - y, bh);
                std::uniform_int_distribution<int> mv_x(
                    8 * (2 - x),
                    8 * (s.frame_w - vis_w - x - 2)
                );
                std::uniform_int_distribution<int> mv_y(
                    8 * (2 - y),
                    8 * (s.frame_h - vis_h - y - 2)
                );
                s.mvs[0] = Mv{.row = mv_y(rng), .col = mv_x(rng)};
                if (kind == 4) {
                    s.mvs[0] = Mv{.row = (s.mvs[0].row / 8) * 8, .col = (s.mvs[0].col / 8) * 8};
                    morph_case(s, rng, coverage);
                    continue;
                }
                s.bawp_flag = kind;
                s.bawp_chroma = (rng() % 3) != 0;
                bawp_case(s, rng, coverage);
            }
        }
    }
    for (int const hits : coverage.kinds) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.lists) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.neighbours) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.formats) {
        CHECK(hits > 0);
    }
    for (int const hits : coverage.depths) {
        CHECK(hits > 0);
    }
    for (auto const& [bw, bh] : sizes) {
        CHECK(coverage.sizes[static_cast<size_t>(block_size(bw, bh))] > 0);
    }
    CHECK(coverage.far > 0 && coverage.chroma > 0 && coverage.chroma_without > 0);
    CHECK(coverage.edge > 0 && coverage.flat > 0 && coverage.twelve > 0);
    CHECK(coverage.chroma_odd_unit > 0);
    std::println("bawp: {} cases ({} at an edge)", coverage.cases, coverage.edge);
}

// ---------------------------------------------------------------------------------------
// Contracts and helpers AVM cannot check.

void check_helpers() {
    using nyav2::MvUnit;
    // A 1/16 vector at the refined bound is a legal position; a 1/8 one twice as large is not.
    CHECK(
        nyav2::inter_position_args_valid(
            0,
            0,
            Mv{.row = nyav2::opfl_mv_min, .col = nyav2::opfl_mv_max},
            MvUnit::SixteenthLuma,
            {}
        )
    );
    CHECK(!nyav2::inter_position_args_valid(
        0,
        0,
        Mv{.row = 0, .col = nyav2::opfl_mv_max},
        MvUnit::EighthLuma,
        {}
    ));
    CHECK(
        nyav2::inter_position_args_valid(
            0,
            0,
            Mv{.row = MV_LOW, .col = MV_UPP},
            MvUnit::EighthLuma,
            {}
        )
    );
    // ...and the position of the bound vector is the 1/8 position of half of it.
    nyav2::InterPosition const sixteenth = nyav2::inter_position(
        64,
        64,
        Mv{.row = -(1 << 17), .col = (1 << 17) - 2},
        MvUnit::SixteenthLuma,
        {}
    );
    nyav2::InterPosition const eighth = nyav2::inter_position(
        64,
        64,
        Mv{.row = -(1 << 16), .col = (1 << 16) - 1},
        MvUnit::EighthLuma,
        {}
    );
    CHECK(sixteenth.x == eighth.x && sixteenth.y == eighth.y);

    CHECK(nyav2::to_fullmv(4) == 1 && nyav2::to_fullmv(3) == 0 && nyav2::to_fullmv(-4) == -1);
    CHECK(nyav2::to_fullmv(-5) == -1 && nyav2::to_fullmv(-3) == 0);
    for (int v = -100; v <= 100; ++v) {
        CHECK(nyav2::to_fullmv(v) == GET_MV_RAWPEL(v));
    }
    CHECK(nyav2::bawp_explicit_alpha(0, 1, true) == 272);
    CHECK(nyav2::bawp_explicit_alpha(2, 5, false) == 256 - 64);

    using nyav2::refined_subblock_size;
    using nyav2::SubblockSize;
    CHECK((refined_subblock_size(8, 8, {}, true, false) == SubblockSize{4, 4}));
    CHECK((refined_subblock_size(64, 32, {}, true, false) == SubblockSize{8, 8}));
    CHECK((refined_subblock_size(4, 4, {1, 1}, true, false) == SubblockSize{4, 4}));
    CHECK((refined_subblock_size(32, 64, {1, 0}, true, false) == SubblockSize{4, 8}));
    CHECK((refined_subblock_size(64, 64, {}, false, true) == SubblockSize{16, 16}));
    CHECK((refined_subblock_size(32, 8, {1, 1}, false, true) == SubblockSize{8, 8}));
    CHECK((refined_subblock_size(8, 16, {}, true, true) == SubblockSize{8, 8}));
}

} // namespace

int main() {
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();

    std::mt19937 rng(20261209);
    check_helpers();
    check_distances();
    check_gradients(rng);
    check_solve(rng);
    check_sad(rng);
    check_refinement(rng);
    check_bawp(rng);
    return check_result();
}
