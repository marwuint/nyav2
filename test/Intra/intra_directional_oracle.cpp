// Compares directional intra prediction with AVM:
// - the tables (dr_intra_derivative, av2_dr_interp_filter, angle_to_mode_index,
//   is_ibp_enabled, init_ibp_info, div_lut) and av2_get_dx / av2_get_dy, entry by entry;
// - the six zone kernels for every intra block size, every angle of their zone, every
//   reference line and bit depth, on extreme and random edges;
// - the IBP blend kernels on AVM's weights and on random weights.
// The production dispatcher is predict_intra_block, compared with AVM in intra_block_oracle.
// A copy of that dispatcher here would not notice a change to the function the encoder calls.

#include "Common/sample.hpp"
#include "Intra/intra_directional.hpp"
#include "Intra/intra_directional_tables.hpp"
#include "check.hpp"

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


} // namespace

int main() {
    // AVM's high-bit-depth kernels are function pointers; pin them to the C versions.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();

    auto avm = std::make_unique<AvmWeightTable>();
    init_ibp_info(avm->table);

    std::mt19937 rng(20261209);
    check_tables(avm->table);
    int const kernels = check_kernels(rng);
    int const second = check_ibp_second(rng);
    int const blend = check_ibp_blend(avm->table, rng);
    std::println(
        "intra_directional_oracle: {} kernel, {} second, {} blend cases",
        kernels,
        second,
        blend
    );
    return check_result();
}
