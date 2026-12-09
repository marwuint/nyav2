// Compares directional intra prediction with AVM:
// - the tables (dr_intra_derivative, av2_dr_interp_filter, angle_to_mode_index,
//   is_ibp_enabled, init_ibp_info, div_lut) and av2_get_dx / av2_get_dy, entry by entry;
// - the six zone kernels for every intra block size, every angle of their zone, every
//   reference line and bit depth, on extreme and random edges;
// - the IBP blend kernels on AVM's weights and on random weights;
// - the static dispatchers, second IBP predictors, edge filter strength and corner filter
//   through av2_build_intra_predictors_high_default, which this test mirrors for
//   directional modes (`build_ours`) on top of our kernels: every block size, every angle,
//   8, 10 and 12 bit, luma (IDIF) and chroma (plain), with and without
//   IBP, edge filtering, smooth neighbours and partial edge availability.

#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_directional_tables.hpp"
#include "Intra/intra_edge.hpp"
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
#include "av2/common/reconintra.h"
#include "av2/common/warped_motion.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::ConstIntraEdge;
using nyav2::ConstPlaneView;
using nyav2::IntraEdge;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::TxSize;

struct Size {
    int w;
    int h;
};

constexpr std::array<Size, 25> sizes = {{
    {4, 4},   {8, 8},   {16, 16}, {32, 32}, {64, 64}, {4, 8},  {8, 4},  {8, 16}, {16, 8},
    {16, 32}, {32, 16}, {32, 64}, {64, 32}, {4, 16},  {16, 4}, {8, 32}, {32, 8}, {16, 64},
    {64, 16}, {4, 32},  {32, 4},  {8, 64},  {64, 8},  {4, 64}, {64, 4},
}};

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

constexpr uint16_t guard = 0xBEEF;

// Patterns 0..4 are fixed extremes, the rest random in range or random extremes.
constexpr int extreme_patterns = 5;

Sample draw(int pattern, bool is_above, int max, std::mt19937& rng) {
    switch (pattern) {
    case 0:
        return 0;
    case 1:
        return static_cast<Sample>(max);
    case 2:
        return static_cast<Sample>(is_above ? 0 : max);
    case 3:
        return static_cast<Sample>((rng() & 1U) != 0 ? max : 0);
    case 4:
        return static_cast<Sample>(is_above ? max : 0);
    default:
        return static_cast<Sample>(rng() % static_cast<uint32_t>(max + 1));
    }
}

// Edge storage for the kernel tests: index 0 of an edge is at `lead`.
constexpr int lead = 16;
constexpr size_t edge_len = 192;

struct Edges {
    std::array<Sample, edge_len> above{};
    std::array<Sample, edge_len> left{};

    void fill(int pattern, int max, std::mt19937& rng) {
        for (Sample& v : above) {
            v = draw(pattern, true, max, rng);
        }
        for (Sample& v : left) {
            v = draw(pattern, false, max, rng);
        }
    }

    uint16_t const* avm_above() const {
        return above.data() + lead;
    }

    uint16_t const* avm_left() const {
        return left.data() + lead;
    }

    ConstIntraEdge ours_above() const {
        return {std::span<Sample const>(above), lead};
    }

    ConstIntraEdge ours_left() const {
        return {std::span<Sample const>(left), lead};
    }
};

TxSize tx_size_of(Size s) {
    for (size_t i = 0; i < nyav2::tx_size_count; ++i) {
        auto const tx = static_cast<TxSize>(i);
        if (nyav2::tx_width(tx) == s.w && nyav2::tx_height(tx) == s.h) {
            return tx;
        }
    }
    return TxSize::Invalid;
}

using AvmWeights = IbpWeightsType[IBP_WEIGHT_SIZE][IBP_WEIGHT_SIZE][DIR_MODES_0_90];

// Heap holder for an AVM weight table (make_unique does not take arrays of known bound).
struct AvmWeightTable {
    AvmWeights table;
};

void check_tables(AvmWeights const& avm_weights) {
    CHECK(nyav2::ibp_weight_size == IBP_WEIGHT_SIZE);
    CHECK(nyav2::ibp_mode_count == DIR_MODES_0_90);
    CHECK(nyav2::ibp_weight_max == IBP_WEIGHT_MAX);
    CHECK(nyav2::ibp_weight_shift == IBP_WEIGHT_SHIFT);
    CHECK(nyav2::max_mrl_index == MRL_LINE_NUMBER - 1);
    for (size_t i = 0; i < nyav2::dr_intra_derivative.size(); ++i) {
        CHECK(nyav2::dr_intra_derivative[i] == ::dr_intra_derivative[i]);
        CHECK(nyav2::ibp_angle_to_mode_index[i] == ::angle_to_mode_index[i]);
    }
    for (size_t i = 0; i < nyav2::dr_interp_filter.size(); ++i) {
        for (size_t j = 0; j < 4; ++j) {
            CHECK(nyav2::dr_interp_filter[i][j] == ::av2_dr_interp_filter[i][j]);
        }
    }
    for (int i = 0; i < 16; ++i) {
        CHECK(nyav2::ibp_mode_is_enabled(i) == (::is_ibp_enabled[i] != 0));
    }
    for (int angle = 1; angle < 90; ++angle) {
        CHECK(nyav2::ibp_mode_index(angle) == ::angle_to_mode_index[angle]);
    }
    // intra_directional.cpp computes div_lut as 2^16 / (128 + i) rounded to nearest.
    for (uint32_t i = 0; i <= DIV_LUT_NUM; ++i) {
        CHECK(((65536U + ((128U + i) / 2)) / (128U + i)) == ::div_lut[i]);
    }
    for (int angle = 1; angle < 270; ++angle) {
        CHECK(nyav2::directional_dx(angle) == av2_get_dx(angle));
        CHECK(nyav2::directional_dy(angle) == av2_get_dy(angle));
    }
    auto const& ours = nyav2::ibp_weights();
    for (size_t r = 0; r < IBP_WEIGHT_SIZE; ++r) {
        for (size_t c = 0; c < IBP_WEIGHT_SIZE; ++c) {
            for (size_t m = 0; m < DIR_MODES_0_90; ++m) {
                CHECK(ours[r][c][m] == avm_weights[r][c][m]);
            }
        }
    }
}

using AvmZone =
    void (*)(uint16_t*, ptrdiff_t, int, int, uint16_t const*, uint16_t const*, int, int, int, int);

// AVM's SSE2 V and H predictors (always enabled on x86-64) store aligned, so rows start on
// 16 bytes; the extra 8 columns are guard samples.
struct Plane {
    ptrdiff_t stride;
    std::vector<uint16_t> data;

    Plane(Size s)
        : stride(s.w + 8)
        , data(static_cast<size_t>(stride * s.h), guard) {}

    PlaneView view(Size s) {
        return {data.data(), stride, s.w, s.h};
    }
};

// Runs AVM's plain and IDIF kernel of the angle's zone and ours on the same edges.
int check_zone_kernels(Size s, int angle, int mrl, BitDepth depth, Edges const& e) {
    int const bd = static_cast<int>(depth);
    int const dx = av2_get_dx(angle);
    int const dy = av2_get_dy(angle);
    AvmZone plain = nullptr;
    AvmZone idif = nullptr;
    if (angle < 90) {
        plain = av2_highbd_dr_prediction_z1_c;
        idif = av2_highbd_dr_prediction_z1_idif_c;
    } else if (angle < 180) {
        plain = av2_highbd_dr_prediction_z2_c;
        idif = av2_highbd_dr_prediction_z2_idif_c;
    } else {
        plain = av2_highbd_dr_prediction_z3_c;
        idif = av2_highbd_dr_prediction_z3_idif_c;
    }
    for (bool const use_idif : {false, true}) {
        Plane ref(s);
        Plane ours(s);
        (use_idif ? idif : plain)(
            ref.data.data(),
            ref.stride,
            s.w,
            s.h,
            e.avm_above(),
            e.avm_left(),
            dx,
            dy,
            bd,
            mrl
        );
        PlaneView const dst = ours.view(s);
        nyav2::DirectionalStep const step{.dx = dx, .dy = dy};
        if (angle < 90) {
            if (use_idif) {
                nyav2::predict_directional_z1_idif(dst, e.ours_above(), dx, mrl, depth);
            } else {
                nyav2::predict_directional_z1(dst, e.ours_above(), dx, mrl);
            }
        } else if (angle < 180) {
            if (use_idif) {
                nyav2::predict_directional_z2_idif(
                    dst,
                    e.ours_above(),
                    e.ours_left(),
                    step,
                    mrl,
                    depth
                );
            } else {
                nyav2::predict_directional_z2(dst, e.ours_above(), e.ours_left(), step, mrl);
            }
        } else if (use_idif) {
            nyav2::predict_directional_z3_idif(dst, e.ours_left(), dy, mrl, depth);
        } else {
            nyav2::predict_directional_z3(dst, e.ours_left(), dy, mrl);
        }
        CHECK(ours.data == ref.data);
    }
    return 2;
}

int check_kernels(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : sizes) {
        for (BitDepth const depth : depths) {
            int const max = static_cast<int>(nyav2::max_sample(depth));
            for (int mrl = 0; mrl <= nyav2::max_mrl_index; ++mrl) {
                int const patterns = mrl == 0 ? extreme_patterns + 3 : extreme_patterns + 1;
                for (int angle = 1; angle < 270; ++angle) {
                    if (angle == 90 || angle == 180) {
                        continue;
                    }
                    for (int pattern = 0; pattern < patterns; ++pattern) {
                        Edges e;
                        e.fill(pattern, max, rng);
                        cases += check_zone_kernels(s, angle, mrl, depth, e);
                    }
                }
            }
        }
    }
    return cases;
}

// The second IBP predictor on its plain path, which AVM never reaches (it predicts luma
// only, with IDIF), against the body of highbd_second_dr_predictor.
int check_ibp_second(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : sizes) {
        for (int angle = 1; angle < 270; ++angle) {
            if (angle >= 90 && angle <= 180) {
                continue;
            }
            Edges e;
            e.fill(extreme_patterns, 4095, rng);
            Plane ref(s);
            Plane ours(s);
            if (angle < 90) {
                av2_highbd_dr_prediction_z3_c(
                    ref.data.data(),
                    ref.stride,
                    s.w,
                    s.h,
                    e.avm_above(),
                    e.avm_left(),
                    1,
                    ::dr_intra_derivative[90 - angle],
                    12,
                    0
                );
            } else {
                av2_highbd_dr_prediction_z1_c(
                    ref.data.data(),
                    ref.stride,
                    s.w,
                    s.h,
                    e.avm_above(),
                    e.avm_left(),
                    ::dr_intra_derivative[angle - 180],
                    1,
                    12,
                    0
                );
            }
            nyav2::predict_ibp_second(ours.view(s), e.ours_above(), e.ours_left(), angle);
            CHECK(ours.data == ref.data);
            ++cases;
        }
    }
    return cases;
}

int check_ibp_blend(AvmWeights const& avm_weights, std::mt19937& rng) {
    // Random weights over the full stored range, besides AVM's own table.
    auto random_ours = std::make_unique<nyav2::IbpWeights>();
    auto random_avm = std::make_unique<AvmWeightTable>();
    for (size_t r = 0; r < IBP_WEIGHT_SIZE; ++r) {
        for (size_t c = 0; c < IBP_WEIGHT_SIZE; ++c) {
            for (size_t m = 0; m < DIR_MODES_0_90; ++m) {
                auto const w = static_cast<uint16_t>(rng());
                (*random_ours)[r][c][m] = w;
                random_avm->table[r][c][m] = w;
            }
        }
    }
    int cases = 0;
    for (bool const random : {false, true}) {
        AvmWeights const& avm = random ? random_avm->table : avm_weights;
        nyav2::IbpWeights const& ours_weights = random ? *random_ours : nyav2::ibp_weights();
        for (Size const s : sizes) {
            for (BitDepth const depth : depths) {
                int const max = static_cast<int>(nyav2::max_sample(depth));
                for (int mode = 0; mode < DIR_MODES_0_90; ++mode) {
                    for (int pattern = 0; pattern < extreme_patterns + 2; ++pattern) {
                        ptrdiff_t const second_stride = s.w + 1;
                        std::vector<uint16_t> second(static_cast<size_t>(second_stride * s.h));
                        for (uint16_t& v : second) {
                            v = draw(pattern, false, max, rng);
                        }
                        Plane ref(s);
                        for (int r = 0; r < s.h; ++r) {
                            for (int c = 0; c < s.w; ++c) {
                                ref.data[static_cast<size_t>((r * ref.stride) + c)] =
                                    draw(pattern, true, max, rng);
                            }
                        }
                        for (bool const z3 : {false, true}) {
                            Plane ours = ref;
                            Plane expected = ref;
                            (z3 ? av2_highbd_ibp_dr_prediction_z3_c
                                : av2_highbd_ibp_dr_prediction_z1_c)(
                                avm,
                                mode,
                                expected.data.data(),
                                expected.stride,
                                second.data(),
                                second_stride,
                                s.w,
                                s.h
                            );
                            ConstPlaneView const
                                second_view(second.data(), second_stride, s.w, s.h);
                            if (z3) {
                                nyav2::blend_ibp_z3(
                                    ours_weights,
                                    mode,
                                    ours.view(s),
                                    second_view
                                );
                            } else {
                                nyav2::blend_ibp_z1(
                                    ours_weights,
                                    mode,
                                    ours.view(s),
                                    second_view
                                );
                            }
                            CHECK(ours.data == expected.data);
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    return cases;
}

// Inputs of av2_build_intra_predictors_high_default for a directional mode.
struct BuildCase {
    Size size;
    int angle;
    int angle_delta;
    int plane;
    bool apply_ibp;
    bool disable_edge_filter;
    int n_top;
    int n_topright;
    int n_left;
    int n_bottomleft;
    bool smooth_above;
    bool smooth_left;
    BitDepth depth;
};

// The reconstructed frame around the block: index (r, c) of the block is at
// origin + r * stride + c.
struct Frame {
    static constexpr ptrdiff_t stride = 160;
    static constexpr ptrdiff_t origin = (2 * stride) + 2;
    std::vector<uint16_t> data = std::vector<uint16_t>(static_cast<size_t>(stride * 140), 0);

    uint16_t* block() {
        return data.data() + origin;
    }
};

// Our mirror of av2_build_intra_predictors_high_default for directional modes with
// mrl_index 0 and no DIP, in AVM's order.
void build_ours(BuildCase const& bc, uint16_t const* ref, ptrdiff_t ref_stride, PlaneView dst) {
    int const w = bc.size.w;
    int const h = bc.size.h;
    int const angle = bc.angle;
    uint16_t const* const above_ref = ref - ref_stride;
    uint16_t const* const left_ref = ref - 1;
    int const base = 128 << (nyav2::bit_count(bc.depth) - 8);

    bool need_above = true;
    bool need_left = true;
    bool need_above_left = true;
    if (angle < 90) {
        need_left = false;
    } else if (angle == 90) {
        need_left = false;
        need_above_left = false;
    } else if (angle == 180) {
        need_above = false;
        need_above_left = false;
    } else if (angle > 180) {
        need_above = false;
    }
    if (bc.apply_ibp) {
        need_above = need_left = need_above_left = true;
    }

    if ((!need_above && bc.n_left == 0) || (!need_left && bc.n_top == 0)) {
        int value = 0;
        if (need_left) {
            value = bc.n_top > 0 ? above_ref[0] : base + 1;
        } else {
            value = bc.n_left > 0 ? left_ref[0] : base - 1;
        }
        for (int r = 0; r < h; ++r) {
            std::ranges::fill(dst.row(r), static_cast<Sample>(value));
        }
        return;
    }

    constexpr int edge_lead = 32;
    std::array<Sample, 192> above_buf{};
    std::array<Sample, 192> left_buf{};
    IntraEdge const above(std::span<Sample>(above_buf), edge_lead);
    IntraEdge const left(std::span<Sample>(left_buf), edge_lead);
    auto const fill_edge = [](IntraEdge edge, int from, int to, int value) {
        for (int i = from; i < to; ++i) {
            edge[i] = static_cast<Sample>(value);
        }
    };

    if (need_left) {
        int const needed = h + (bc.n_bottomleft >= 0 ? w : 3);
        int i = 0;
        if (bc.n_left > 0) {
            int const available = bc.n_left + std::max(bc.n_bottomleft, 0);
            for (; i < available; ++i) {
                left[i] = left_ref[i * ref_stride];
            }
            fill_edge(left, i, needed, left[i - 1]);
        } else if (bc.n_top > 0) {
            fill_edge(left, 0, needed, above_ref[0]);
        } else {
            fill_edge(left, 0, needed, base + 1);
        }
    }

    if (need_above) {
        int const needed = w + (bc.n_topright >= 0 ? h : 0);
        int i = 0;
        if (bc.n_top > 0) {
            int const available = bc.n_top + std::max(bc.n_topright, 0);
            for (; i < available; ++i) {
                above[i] = above_ref[i];
            }
            fill_edge(above, i, needed, above[i - 1]);
        } else if (bc.n_left > 0) {
            fill_edge(above, 0, needed, left_ref[0]);
        } else {
            fill_edge(above, 0, needed, base - 1);
        }
    }

    if (need_above_left) {
        if (bc.n_top > 0 && bc.n_left > 0) {
            above[-1] = above_ref[-1];
            left[-1] = left_ref[-ref_stride];
        } else if (bc.n_top > 0) {
            above[-1] = left[-1] = above_ref[0];
        } else if (bc.n_left > 0) {
            above[-1] = left[-1] = left_ref[0];
        } else {
            above[-1] = left[-1] = static_cast<Sample>(base);
        }
    }

    if (!bc.disable_edge_filter) {
        using nyav2::IntraEdgeFilterType;
        auto const type_of = [](bool smooth) {
            return smooth ? IntraEdgeFilterType::Smooth : IntraEdgeFilterType::Normal;
        };
        bool need_right = angle < 90;
        bool need_bottom = angle > 180;
        IntraEdgeFilterType type_above = type_of(bc.smooth_above || bc.smooth_left);
        IntraEdgeFilterType type_left = type_above;
        int angle_above = angle - 90;
        int angle_left = angle - 180;
        if (bc.apply_ibp) {
            need_right = need_right || angle > 180;
            need_bottom = need_bottom || angle < 90;
            type_above = type_of(bc.smooth_above);
            type_left = type_of(bc.smooth_left);
            angle_above = angle > 180 ? angle - 180 - 90 : angle_above;
            angle_left = angle < 90 ? angle : angle_left;
        }
        if (angle != 90 && angle != 180) {
            int const ab_le = need_above_left ? 1 : 0;
            if (need_above && need_left && w + h >= 24) {
                Sample const corner =
                    nyav2::filter_intra_edge_corner(above[-1], above[0], left[0]);
                above[-1] = corner;
                left[-1] = corner;
            }
            if (need_above && bc.n_top > 0) {
                int const strength =
                    nyav2::intra_edge_filter_strength(w, h, angle_above, type_above);
                int const n_px = bc.n_top + ab_le + (need_right ? h : 0);
                nyav2::filter_intra_edge(
                    std::span(above_buf)
                        .subspan(static_cast<size_t>(edge_lead - ab_le), static_cast<size_t>(n_px)),
                    strength
                );
            }
            if (need_left && bc.n_left > 0) {
                int const strength =
                    nyav2::intra_edge_filter_strength(h, w, angle_left, type_left);
                int const n_px = bc.n_left + ab_le + (need_bottom ? w : 0);
                nyav2::filter_intra_edge(
                    std::span(left_buf)
                        .subspan(static_cast<size_t>(edge_lead - ab_le), static_cast<size_t>(n_px)),
                    strength
                );
            }
        }
    }

    if (bc.plane == 0) {
        nyav2::predict_directional_idif(dst, above, left, angle, 0, bc.depth);
    } else {
        nyav2::predict_directional(dst, above, left, angle, 0, bc.depth);
    }

    if (!bc.apply_ibp || bc.angle_delta % 2 != 0 || bc.plane != 0) {
        return;
    }
    bool const zone1 = angle > 0 && angle < 90;
    bool const zone3 = angle > 180 && angle < 270;
    if (!zone1 && !zone3) {
        return;
    }
    int const mode_index = nyav2::ibp_mode_index(zone1 ? angle : 270 - angle);
    if (!nyav2::ibp_mode_is_enabled(mode_index)) {
        return;
    }
    std::vector<Sample> second_data(static_cast<size_t>(w * h));
    PlaneView const second(second_data.data(), w, w, h);
    nyav2::predict_ibp_second_idif(second, above, left, angle, bc.depth);
    if (zone1) {
        nyav2::blend_ibp_z1(nyav2::ibp_weights(), mode_index, dst, second);
    } else {
        nyav2::blend_ibp_z3(nyav2::ibp_weights(), mode_index, dst, second);
    }
}

BuildCase random_case(Size s, int angle, BitDepth depth, std::mt19937& rng) {
    auto const chance = [&rng](uint32_t one_in) {
        return rng() % one_in == 0;
    };
    auto const upto = [&rng](int n) {
        return 1 + static_cast<int>(rng() % static_cast<uint32_t>(n));
    };
    BuildCase bc{};
    bc.size = s;
    bc.angle = angle;
    bc.depth = depth;
    bc.angle_delta = static_cast<int>(rng() % 7) - 3;
    bc.plane = chance(2) ? 1 : 0;
    bc.apply_ibp = !(s.w == 4 && s.h == 4) && chance(2);
    bc.disable_edge_filter = chance(5);
    bc.smooth_above = chance(2);
    bc.smooth_left = chance(2);
    bool const have_top = !chance(8);
    bool const have_left = !chance(8);
    bc.n_top = have_top ? (chance(4) ? upto(s.w) : s.w) : 0;
    bc.n_left = have_left ? (chance(4) ? upto(s.h) : s.h) : 0;
    bool const need_top_right = bc.apply_ibp ? (angle < 90 || angle > 180) : angle < 90;
    bool const need_bottom_left = bc.apply_ibp ? (angle < 90 || angle > 180) : angle > 180;
    bc.n_topright = -1;
    if (need_top_right) {
        bc.n_topright = bc.n_top == s.w && !chance(4) ? upto(s.w) : 0;
    }
    bc.n_bottomleft = -1;
    if (need_bottom_left) {
        bc.n_bottomleft = bc.n_left == s.h && !chance(4) ? upto(s.h) : 0;
    }
    return bc;
}

// AVM's block state for av2_build_intra_predictors_high_default: the current block and
// its above and left neighbours, which only matter through their (smooth) modes.
struct AvmBlockState {
    MACROBLOCKD xd{};
    MB_MODE_INFO current{};
    MB_MODE_INFO* current_ptr = &current;
    MB_MODE_INFO above{};
    MB_MODE_INFO left{};

    AvmBlockState() {
        xd.mi = &current_ptr;
        xd.tree_type = SHARED_PART;
        for (MB_MODE_INFO* m : {&current, &above, &left}) {
            m->ref_frame[0] = INTRA_FRAME;
            m->ref_frame[1] = NONE_FRAME;
            m->tree_type = SHARED_PART;
        }
        xd.above_mbmi = &above;
        xd.left_mbmi = &left;
        xd.chroma_above_mbmi = &above;
        xd.chroma_left_mbmi = &left;
    }

    void set(BuildCase const& bc) {
        xd.bd = static_cast<int>(bc.depth);
        above.mode = bc.smooth_above ? SMOOTH_PRED : DC_PRED;
        above.uv_mode = bc.smooth_above ? UV_SMOOTH_PRED : UV_DC_PRED;
        left.mode = bc.smooth_left ? SMOOTH_PRED : DC_PRED;
        left.uv_mode = bc.smooth_left ? UV_SMOOTH_PRED : UV_DC_PRED;
    }
};

int check_build(AvmWeights const& avm_weights, std::mt19937& rng) {
    auto state = std::make_unique<AvmBlockState>();
    auto frame = std::make_unique<Frame>();
    constexpr int configs = 3;
    int cases = 0;
    for (Size const s : sizes) {
        auto const tx = static_cast<TX_SIZE>(nyav2::to_index(tx_size_of(s)));
        for (BitDepth const depth : depths) {
            int const max = static_cast<int>(nyav2::max_sample(depth));
            for (int angle = 1; angle < 270; ++angle) {
                for (int config = 0; config < configs; ++config) {
                    BuildCase const bc = random_case(s, angle, depth, rng);
                    int const pattern =
                        config == 0 ? static_cast<int>(rng() % extreme_patterns) : extreme_patterns;
                    uint16_t* const block = frame->block();
                    for (int c = -1; c < 2 * s.w; ++c) {
                        block[c - Frame::stride] = draw(pattern, true, max, rng);
                    }
                    for (int r = 0; r < 2 * s.h; ++r) {
                        block[(r * Frame::stride) - 1] = draw(pattern, false, max, rng);
                    }
                    state->set(bc);
                    Plane ref(s);
                    Plane ours(s);
                    av2_build_intra_predictors_high_default(
                        &state->xd,
                        block,
                        Frame::stride,
                        ref.data.data(),
                        static_cast<int>(ref.stride),
                        V_PRED,
                        bc.angle,
                        bc.angle_delta,
                        tx,
                        bc.disable_edge_filter ? 1 : 0,
                        bc.n_top,
                        bc.n_topright,
                        bc.n_left,
                        bc.n_bottomleft,
                        bc.plane,
                        bc.apply_ibp ? 1 : 0,
                        avm_weights,
                        0
                    );
                    build_ours(bc, block, Frame::stride, ours.view(s));
                    CHECK(ours.data == ref.data);
                    if (ours.data != ref.data) {
                        std::println(
                            stderr,
                            "  build {}x{} angle {} plane {} ibp {} filter {} top {}+{} left "
                            "{}+{} depth {}",
                            s.w,
                            s.h,
                            bc.angle,
                            bc.plane,
                            bc.apply_ibp,
                            !bc.disable_edge_filter,
                            bc.n_top,
                            bc.n_topright,
                            bc.n_left,
                            bc.n_bottomleft,
                            static_cast<int>(depth)
                        );
                    }
                    ++cases;
                }
            }
        }
    }
    return cases;
}

} // namespace

int main() {
    // The build path calls AVM through its rtcd pointers; pin them to the C kernels.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    av2_init_intra_predictors();

    auto avm = std::make_unique<AvmWeightTable>();
    init_ibp_info(avm->table);

    std::mt19937 rng(20261209);
    check_tables(avm->table);
    int const kernels = check_kernels(rng);
    int const second = check_ibp_second(rng);
    int const blend = check_ibp_blend(avm->table, rng);
    int const build = check_build(avm->table, rng);
    std::println(
        "intra_directional_oracle: {} kernel, {} second, {} blend, {} build cases",
        kernels,
        second,
        blend,
        build
    );
    return check_result();
}
