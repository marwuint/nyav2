// Compares intra block prediction with AVM:
// - PredictionMode and UvPredictionMode values and predicates, mode_to_angle and
//   to_prediction_mode;
// - intra_direction against wide_angle_mapping for every transform size, directional mode,
//   angle delta and reference line, and that every angle IBP blends at is one AVM's
//   is_ibp_enabled allows (the spec has no such table);
// - predict_intra_block against av2_build_intra_predictors_high_default (mrl_index 0) and
//   av2_build_intra_predictors_high (mrl_index 1 to 3): every transform size, intra mode,
//   angle delta and reference line, 8, 10 and 12 bit, luma and chroma, extreme and random
//   samples, random IBP, edge filter, second line and smooth neighbours, and every kind of
//   availability (edges missing, cut by a picture or tile edge, or complete; corners
//   missing, partial or complete; superblock top);
// - intra_neighbours (has_top_right, has_bottom_left and the edge counts) end to end
//   through av2_predict_intra_block: 64, 128 and 256 superblocks, every partition type of
//   every block size at random positions in the superblock, every transform block of every
//   part, luma and 4:2:0, 4:2:2 and 4:4:4 chroma, random is_mi_coded maps, tile edges and
//   HORZ5 / VERT5 transform partitions.
// AVM's rtcd is pinned to C with AVM_SIMD_CAPS=0.

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Intra/intra_block.hpp"
#include "Intra/intra_directional.hpp"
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
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/reconintra.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::BlockSize;
using nyav2::ConstPlaneView;
using nyav2::IntraBlockContext;
using nyav2::IntraNeighbours;
using nyav2::IntraPredictionParams;
using nyav2::PartitionType;
using nyav2::PlaneView;
using nyav2::PredictionMode;
using nyav2::Sample;
using nyav2::TxSize;
using nyav2::UvPredictionMode;

// Values equal AVM's enums.
static_assert(static_cast<int>(PredictionMode::Dc) == DC_PRED);
static_assert(static_cast<int>(PredictionMode::V) == V_PRED);
static_assert(static_cast<int>(PredictionMode::H) == H_PRED);
static_assert(static_cast<int>(PredictionMode::D45) == D45_PRED);
static_assert(static_cast<int>(PredictionMode::D135) == D135_PRED);
static_assert(static_cast<int>(PredictionMode::D113) == D113_PRED);
static_assert(static_cast<int>(PredictionMode::D157) == D157_PRED);
static_assert(static_cast<int>(PredictionMode::D203) == D203_PRED);
static_assert(static_cast<int>(PredictionMode::D67) == D67_PRED);
static_assert(static_cast<int>(PredictionMode::Smooth) == SMOOTH_PRED);
static_assert(static_cast<int>(PredictionMode::SmoothV) == SMOOTH_V_PRED);
static_assert(static_cast<int>(PredictionMode::SmoothH) == SMOOTH_H_PRED);
static_assert(static_cast<int>(PredictionMode::Paeth) == PAETH_PRED);
static_assert(static_cast<int>(PredictionMode::NearMv) == NEARMV);
static_assert(static_cast<int>(PredictionMode::GlobalMv) == GLOBALMV);
static_assert(static_cast<int>(PredictionMode::NewMv) == NEWMV);
static_assert(static_cast<int>(PredictionMode::WarpMv) == WARPMV);
static_assert(static_cast<int>(PredictionMode::WarpNewMv) == WARP_NEWMV);
static_assert(static_cast<int>(PredictionMode::NearNearMv) == NEAR_NEARMV);
static_assert(static_cast<int>(PredictionMode::NearNewMv) == NEAR_NEWMV);
static_assert(static_cast<int>(PredictionMode::NewNearMv) == NEW_NEARMV);
static_assert(static_cast<int>(PredictionMode::GlobalGlobalMv) == GLOBAL_GLOBALMV);
static_assert(static_cast<int>(PredictionMode::NewNewMv) == NEW_NEWMV);
static_assert(static_cast<int>(PredictionMode::JointNewMv) == JOINT_NEWMV);
static_assert(static_cast<int>(PredictionMode::NearNearMvOptflow) == NEAR_NEARMV_OPTFLOW);
static_assert(static_cast<int>(PredictionMode::NearNewMvOptflow) == NEAR_NEWMV_OPTFLOW);
static_assert(static_cast<int>(PredictionMode::NewNearMvOptflow) == NEW_NEARMV_OPTFLOW);
static_assert(static_cast<int>(PredictionMode::NewNewMvOptflow) == NEW_NEWMV_OPTFLOW);
static_assert(static_cast<int>(PredictionMode::JointNewMvOptflow) == JOINT_NEWMV_OPTFLOW);
static_assert(static_cast<int>(PredictionMode::Invalid) == MODE_INVALID);
static_assert(nyav2::intra_mode_count == INTRA_MODES);
static_assert(nyav2::prediction_mode_count == MB_MODE_COUNT);
static_assert(static_cast<int>(UvPredictionMode::Dc) == UV_DC_PRED);
static_assert(static_cast<int>(UvPredictionMode::Paeth) == UV_PAETH_PRED);
static_assert(static_cast<int>(UvPredictionMode::Cfl) == UV_CFL_PRED);
static_assert(static_cast<int>(UvPredictionMode::Invalid) == UV_MODE_INVALID);
static_assert(nyav2::uv_intra_mode_count == UV_INTRA_MODES);
static_assert(nyav2::intra_angle_step == ANGLE_STEP);
static_assert(nyav2::max_intra_angle_delta == MAX_ANGLE_DELTA);
static_assert(static_cast<int>(PartitionType::Horz4A) == PARTITION_HORZ_4A);
static_assert(static_cast<int>(PartitionType::Horz3) == PARTITION_HORZ_3);

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

constexpr uint16_t guard = 0xBEEF;

using AvmWeights = IbpWeightsType[IBP_WEIGHT_SIZE][IBP_WEIGHT_SIZE][DIR_MODES_0_90];

// Heap holder for an AVM weight table (make_unique does not take arrays of known bound).
struct AvmWeightTable {
    AvmWeights table;
};

PredictionMode mode_of(int index) {
    return static_cast<PredictionMode>(index);
}

TxSize tx_of(size_t index) {
    return static_cast<TxSize>(index);
}

TX_SIZE avm_tx(TxSize tx) {
    return static_cast<TX_SIZE>(nyav2::to_index(tx));
}

BLOCK_SIZE avm_block(BlockSize size) {
    return static_cast<BLOCK_SIZE>(nyav2::to_index(size));
}

void check_modes() {
    for (int i = 0; i < MB_MODE_COUNT; ++i) {
        auto const avm = static_cast<PREDICTION_MODE>(i);
        CHECK(nyav2::is_intra_mode(mode_of(i)) == (i < INTRA_MODES));
        CHECK(nyav2::is_directional_mode(mode_of(i)) == (av2_is_directional_mode(avm) != 0));
        CHECK(nyav2::is_inter_mode(mode_of(i)) == (::is_inter_mode(avm) != 0));
        CHECK(
            nyav2::is_single_ref_inter_mode(mode_of(i)) == (::is_inter_singleref_mode(avm) != 0)
        );
        CHECK(nyav2::is_compound_inter_mode(mode_of(i)) == (::is_inter_compound_mode(avm) != 0));
        if (i < INTRA_MODES) {
            CHECK(nyav2::mode_to_angle(mode_of(i)) == mode_to_angle_map[i]);
        }
    }
    for (int i = 0; i < UV_INTRA_MODES; ++i) {
        auto const uv = static_cast<UvPredictionMode>(i);
        CHECK(
            nyav2::to_index(nyav2::to_prediction_mode(uv))
            == get_uv_mode(static_cast<UV_PREDICTION_MODE>(i))
        );
    }
}

// intra_direction against AVM's wide_angle_mapping, and IBP's use of is_ibp_enabled.
int check_directions() {
    auto mbmi = std::make_unique<MB_MODE_INFO>();
    int cases = 0;
    for (size_t t = 0; t < nyav2::tx_size_count; ++t) {
        TxSize const tx = tx_of(t);
        int const w = nyav2::tx_width(tx);
        int const h = nyav2::tx_height(tx);
        for (int m = V_PRED; m <= D67_PRED; ++m) {
            for (int delta = -MAX_ANGLE_DELTA; delta <= MAX_ANGLE_DELTA; ++delta) {
                for (int mrl = 0; mrl <= nyav2::max_mrl_index; ++mrl) {
                    mbmi->mrl_index = static_cast<uint8_t>(mrl);
                    mbmi->txb_idx = 0;
                    int const angle = ::wide_angle_mapping(
                        mbmi.get(),
                        delta * ANGLE_STEP,
                        avm_tx(tx),
                        static_cast<PREDICTION_MODE>(m),
                        AVM_PLANE_Y
                    );
                    int const mapped =
                        mbmi->is_wide_angle[0][0] != 0 ? mbmi->mapped_intra_mode[0][0] : m;
                    auto const ours = nyav2::intra_direction(mode_of(m), delta, mrl, w, h);
                    CHECK(ours.angle == angle);
                    CHECK(static_cast<int>(ours.mode) == mapped);
                    bool const ibp_blends = !(w == 4 && h == 4) && mrl == 0 && delta % 2 == 0
                                            && (angle < 90 || angle > 180);
                    if (ibp_blends) {
                        int const index = nyav2::ibp_mode_index(angle < 90 ? angle : 270 - angle);
                        CHECK(nyav2::ibp_mode_is_enabled(index));
                    }
                    ++cases;
                }
            }
        }
    }
    return cases;
}

// A reconstructed plane with the transform block at (x, y).
struct Frame {
    int width;
    int height;
    ptrdiff_t stride;
    std::vector<uint16_t> data;

    Frame(int width_in, int height_in)
        : width(width_in)
        , height(height_in)
        , stride(width_in + 8)
        , data(static_cast<size_t>(stride * height_in), 0) {}

    ConstPlaneView view() const {
        return {data.data(), stride, width, height};
    }

    uint16_t const* at(int x, int y) const {
        return data.data() + (y * stride) + x;
    }
};

// Patterns 0..4 are fixed extremes, the rest random in range.
constexpr int extreme_patterns = 5;

Sample draw(int pattern, int index, int max, std::mt19937& rng) {
    switch (pattern) {
    case 0:
        return 0;
    case 1:
        return static_cast<Sample>(max);
    case 2:
        return static_cast<Sample>(index % 2 == 0 ? 0 : max);
    case 3:
        return static_cast<Sample>((rng() & 1U) != 0 ? max : 0);
    case 4:
        return static_cast<Sample>(index % 7 < 3 ? max : 0);
    default:
        return static_cast<Sample>(rng() % static_cast<uint32_t>(max + 1));
    }
}

void fill(Frame& frame, int pattern, int max, std::mt19937& rng) {
    int index = 0;
    for (uint16_t& v : frame.data) {
        v = draw(pattern, index++, max, rng);
    }
}

// Destination rows 16-byte aligned, as AVM's predictors may store aligned.
struct Dst {
    static constexpr ptrdiff_t stride = 72;
    std::vector<uint16_t> data = std::vector<uint16_t>(static_cast<size_t>(stride * 64), guard);

    PlaneView view(int w, int h) {
        return {data.data(), stride, w, h};
    }
};

// AVM's per block state for the edge builders: the current block and its above and left
// neighbours, which matter only through their smooth modes.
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

    void set_neighbours(bool above_smooth, bool left_smooth) {
        above.mode = above_smooth ? SMOOTH_PRED : DC_PRED;
        above.uv_mode = above_smooth ? UV_SMOOTH_V_PRED : UV_DC_PRED;
        left.mode = left_smooth ? SMOOTH_H_PRED : DC_PRED;
        left.uv_mode = left_smooth ? UV_SMOOTH_PRED : UV_DC_PRED;
    }

    void set_current(IntraPredictionParams const& p) {
        xd.bd = static_cast<int>(p.depth);
        current.mode = static_cast<PREDICTION_MODE>(nyav2::to_index(p.mode));
        current.uv_mode = static_cast<UV_PREDICTION_MODE>(
            p.cfl_dc ? int{UV_CFL_PRED} : nyav2::to_index(p.mode)
        );
        current.mrl_index = static_cast<uint8_t>(p.mrl_index);
        current.multi_line_mrl = p.mrl_second_line;
        current.use_intra_dip = p.dip != 0;
        current.intra_dip_mode =
            static_cast<uint8_t>(p.dip == 0 ? 0 : (p.dip - 1) % 6 + (p.dip > 6 ? 16 : 0));
    }
};

// One call of an AVM edge builder and of predict_intra_block.
struct BuildCase {
    TxSize tx = TxSize::Invalid;
    IntraPredictionParams params;
    IntraNeighbours neighbours;
};

// The corners AVM's av2_predict_intra_block asks the builders for.
struct CornerNeeds {
    bool above_right = false;
    bool below_left = false;
    int angle = 0;
};

CornerNeeds corner_needs(BuildCase const& bc, int w, int h) {
    IntraPredictionParams const& p = bc.params;
    bool const apply_ibp = p.enable_ibp && !(w == 4 && h == 4);
    CornerNeeds needs;
    if (p.dip != 0) {
        return {.above_right = true, .below_left = true};
    }
    if (nyav2::is_directional_mode(p.mode)) {
        needs.angle = nyav2::intra_direction(p.mode, p.angle_delta, p.mrl_index, w, h).angle;
        needs.above_right = apply_ibp ? (needs.angle < 90 || needs.angle > 180) : needs.angle < 90;
        needs.below_left = apply_ibp ? (needs.angle < 90 || needs.angle > 180) : needs.angle > 180;
    } else {
        needs.above_right = p.mode == PredictionMode::Smooth || p.mode == PredictionMode::SmoothH;
        needs.below_left = p.mode == PredictionMode::Smooth || p.mode == PredictionMode::SmoothV;
    }
    return needs;
}

void run_avm_builder(
    AvmBlockState& state,
    AvmWeights const& weights,
    BuildCase const& bc,
    Frame const& frame,
    int x,
    int y,
    Dst& dst
) {
    IntraPredictionParams const& p = bc.params;
    IntraNeighbours const& n = bc.neighbours;
    int const w = nyav2::tx_width(bc.tx);
    int const h = nyav2::tx_height(bc.tx);
    CornerNeeds const needs = corner_needs(bc, w, h);
    state.set_current(p);
    state.set_neighbours(n.above_smooth, n.left_smooth);
    auto const mode = static_cast<PREDICTION_MODE>(nyav2::to_index(p.mode));
    if (p.mrl_index == 0) {
        av2_build_intra_predictors_high_default(
            &state.xd,
            frame.at(x, y),
            static_cast<int>(frame.stride),
            dst.data.data(),
            static_cast<int>(Dst::stride),
            mode,
            needs.angle,
            p.angle_delta * ANGLE_STEP,
            avm_tx(bc.tx),
            p.enable_edge_filter ? 0 : 1,
            n.above,
            needs.above_right ? n.above_right : -1,
            n.left,
            needs.below_left ? n.below_left : -1,
            p.plane,
            p.enable_ibp && !(w == 4 && h == 4) ? 1 : 0,
            weights,
            0
        );
    } else {
        av2_build_intra_predictors_high(
            &state.xd,
            frame.at(x, y),
            static_cast<int>(frame.stride),
            dst.data.data(),
            static_cast<int>(Dst::stride),
            mode,
            needs.angle,
            p.angle_delta * ANGLE_STEP,
            avm_tx(bc.tx),
            p.enable_edge_filter ? 0 : 1,
            n.above,
            needs.above_right ? n.above_right : 0,
            n.left,
            needs.below_left ? n.below_left : 0,
            p.plane,
            n.superblock_top ? 1 : 0,
            p.enable_ibp ? 1 : 0,
            weights,
            static_cast<uint8_t>(p.mrl_index)
        );
    }
}

void report(BuildCase const& bc, char const* what) {
    IntraPredictionParams const& p = bc.params;
    IntraNeighbours const& n = bc.neighbours;
    std::println(
        stderr,
        "  {} {}x{} mode {} delta {} mrl {}{} plane {} ibp {} filter {} above {}+{} left {}+{} "
        "sb_top {} depth {}",
        what,
        nyav2::tx_width(bc.tx),
        nyav2::tx_height(bc.tx),
        static_cast<int>(p.mode),
        p.angle_delta,
        p.mrl_index,
        p.mrl_second_line ? "+line0" : "",
        p.plane,
        p.enable_ibp,
        p.enable_edge_filter,
        n.above,
        n.above_right,
        n.left,
        n.below_left,
        n.superblock_top,
        static_cast<int>(p.depth)
    );
}

class Random {
  public:
    explicit Random(std::mt19937& rng)
        : rng_(rng) {}

    bool chance(uint32_t one_in) {
        return rng_() % one_in == 0;
    }

    // 1 to n.
    int upto(int n) {
        return 1 + static_cast<int>(rng_() % static_cast<uint32_t>(n));
    }

    int below(int n) {
        return static_cast<int>(rng_() % static_cast<uint32_t>(n));
    }

  private:
    std::mt19937& rng_;
};

// Random availability: an edge is missing, cut short by a picture or tile edge, or
// complete; a corner of a complete edge is missing, partial or complete.
IntraNeighbours random_neighbours(int w, int h, Random& r) {
    IntraNeighbours n;
    auto const edge = [&r](int size) {
        if (r.chance(6)) {
            return 0;
        }
        return r.chance(4) ? r.upto(size) : size;
    };
    auto const corner = [&r](int edge_count, int size, int corner_size) {
        if (edge_count < size || r.chance(4)) {
            return 0;
        }
        return r.chance(2) ? corner_size : r.upto(corner_size);
    };
    n.above = edge(w);
    n.left = edge(h);
    n.above_right = corner(n.above, w, w);
    n.below_left = corner(n.left, h, h);
    n.above_smooth = r.chance(2);
    n.left_smooth = r.chance(2);
    n.superblock_top = r.chance(3);
    return n;
}

int check_builders(AvmWeights const& weights, std::mt19937& rng) {
    Random r(rng);
    auto state = std::make_unique<AvmBlockState>();
    auto frame = std::make_unique<Frame>(160, 160);
    constexpr int origin = 8;
    auto ref = std::make_unique<Dst>();
    auto ours = std::make_unique<Dst>();
    int cases = 0;
    int large_cfl_dc_cases = 0;
    for (size_t t = 0; t < nyav2::tx_size_count; ++t) {
        TxSize const tx = tx_of(t);
        int const w = nyav2::tx_width(tx);
        int const h = nyav2::tx_height(tx);
        for (BitDepth const depth : depths) {
            int const max = static_cast<int>(nyav2::max_sample(depth));
            for (int m = 0; m < INTRA_MODES; ++m) {
                bool const directional = nyav2::is_directional_mode(mode_of(m));
                int const deltas = directional ? MAX_ANGLE_DELTA : 0;
                int const mrls = directional ? nyav2::max_mrl_index : 0;
                for (int delta = -deltas; delta <= deltas; ++delta) {
                    for (int mrl = 0; mrl <= mrls; ++mrl) {
                        for (int config = 0; config < (m == DC_PRED ? 2 + nyav2::dip_choices : 2);
                             ++config) {
                            fill(
                                *frame,
                                config == 0 ? r.below(extreme_patterns) : extreme_patterns,
                                max,
                                rng
                            );
                            BuildCase bc;
                            bc.tx = tx;
                            bc.params = {
                                .mode = mode_of(m),
                                .angle_delta = delta,
                                .mrl_index = mrl,
                                .mrl_second_line = mrl > 0 && r.chance(2),
                                .dip = static_cast<uint8_t>(std::max(0, config - 1)),
                                .plane = mrl > 0 || config >= 2 ? 0 : r.below(3),
                                .enable_ibp = !r.chance(3),
                                .enable_edge_filter = !r.chance(4),
                                .depth = depth,
                            };
                            bc.params.cfl_dc = bc.params.plane > 0
                                               && bc.params.mode == PredictionMode::Dc
                                               && r.chance(2);
                            if (bc.params.cfl_dc && (w > 32 || h > 32)) {
                                ++large_cfl_dc_cases;
                            }
                            bc.neighbours = random_neighbours(w, h, r);
                            std::ranges::fill(ref->data, guard);
                            std::ranges::fill(ours->data, guard);
                            run_avm_builder(*state, weights, bc, *frame, origin, origin, *ref);
                            nyav2::predict_intra_block(
                                ours->view(w, h),
                                frame->view(),
                                origin,
                                origin,
                                bc.params,
                                bc.neighbours
                            );
                            CHECK(ours->data == ref->data);
                            if (ours->data != ref->data) {
                                report(bc, "build");
                            }
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    // The subsampled DC base runs only for chroma from luma wider or taller than 32.
    CHECK(large_cfl_dc_cases > 0);
    return cases;
}

// The parts a partition divides a block into: size and offset in 4x4 units. AVM:
// decode_partition.
struct Part {
    BlockSize size;
    int row;
    int col;
};

std::vector<Part> partition_parts(BlockSize block, PartitionType partition) {
    using enum PartitionType;
    BlockSize const sub = nyav2::subsize(partition, block);
    if (sub == BlockSize::Invalid) {
        return {};
    }
    int const hbs_w = nyav2::block_width_mi(block) / 2;
    int const hbs_h = nyav2::block_height_mi(block) / 2;
    int const ebs_w = nyav2::block_width_mi(block) / 8;
    int const ebs_h = nyav2::block_height_mi(block) / 8;
    switch (partition) {
    case None:
        return {{sub, 0, 0}};
    case Horz:
        return {{sub, 0, 0}, {sub, hbs_h, 0}};
    case Vert:
        return {{sub, 0, 0}, {sub, 0, hbs_w}};
    case Split:
        return {{sub, 0, 0}, {sub, 0, hbs_w}, {sub, hbs_h, 0}, {sub, hbs_h, hbs_w}};
    case Horz4A:
    case Horz4B: {
        BlockSize const big = nyav2::subsize(Horz, block);
        BlockSize const med = nyav2::subsize(Horz, big);
        if (partition == Horz4A) {
            return {{sub, 0, 0}, {med, ebs_h, 0}, {big, 3 * ebs_h, 0}, {sub, 7 * ebs_h, 0}};
        }
        return {{sub, 0, 0}, {big, ebs_h, 0}, {med, 5 * ebs_h, 0}, {sub, 7 * ebs_h, 0}};
    }
    case Vert4A:
    case Vert4B: {
        BlockSize const big = nyav2::subsize(Vert, block);
        BlockSize const med = nyav2::subsize(Vert, big);
        if (partition == Vert4A) {
            return {{sub, 0, 0}, {med, 0, ebs_w}, {big, 0, 3 * ebs_w}, {sub, 0, 7 * ebs_w}};
        }
        return {{sub, 0, 0}, {big, 0, ebs_w}, {med, 0, 5 * ebs_w}, {sub, 0, 7 * ebs_w}};
    }
    default: {
        std::vector<Part> parts;
        auto const avm_partition = static_cast<PARTITION_TYPE>(nyav2::to_index(partition));
        for (int i = 0; i < 4; ++i) {
            parts.push_back({
                static_cast<BlockSize>(get_h_partition_subsize(avm_block(block), i, avm_partition)),
                get_h_partition_offset_mi_row(avm_block(block), i, avm_partition),
                get_h_partition_offset_mi_col(avm_block(block), i, avm_partition),
            });
        }
        return parts;
    }
    }
}

BlockSize block_of(int w, int h) {
    for (size_t i = 0; i < nyav2::block_size_count; ++i) {
        auto const size = static_cast<BlockSize>(i);
        if (nyav2::block_width(size) == w && nyav2::block_height(size) == h) {
            return size;
        }
    }
    return BlockSize::Invalid;
}

// The picture-level and block-level AVM state av2_predict_intra_block reads.
struct AvmPictureState {
    AV2_COMMON cm{};
    AvmBlockState block;
};

// A superblock at (sb_mi, sb_mi) of a picture, with one plane's samples.
struct Superblock {
    BlockSize size;
    int sb_mi;
    int ss_x;
    int ss_y;
};

// One transform block to predict with both implementations.
struct EndToEndCase {
    IntraBlockContext context;
    TxSize tx;
    int row_off;
    int col_off;
    IntraPredictionParams params;
    int tx_partition;
    int txb_idx;
};

void set_avm_block(
    AvmPictureState& s,
    EndToEndCase const& e,
    BlockSize luma_block,
    int luma_row,
    int luma_col
) {
    IntraBlockContext const& c = e.context;
    MACROBLOCKD& xd = s.block.xd;
    MB_MODE_INFO& mbmi = s.block.current;
    int const plane = e.params.plane;
    xd.tile.mi_row_end = c.tile_mi_row_end;
    xd.tile.mi_col_end = c.tile_mi_col_end;
    xd.mb_to_top_edge = -(luma_row * MI_SIZE * 8);
    xd.mb_to_left_edge = -(luma_col * MI_SIZE * 8);
    xd.up_available = c.up_available;
    xd.left_available = c.left_available;
    xd.chroma_up_available = c.up_available;
    xd.chroma_left_available = c.left_available;
    xd.plane[plane].subsampling_x = c.ss_x;
    xd.plane[plane].subsampling_y = c.ss_y;
    xd.is_mi_coded_stride = c.coded_stride;
    mbmi.sb_type[0] = avm_block(luma_block);
    mbmi.sb_type[1] = avm_block(c.ss_x == 0 && c.ss_y == 0 ? c.block_size : luma_block);
    mbmi.chroma_ref_info.mi_row_chroma_base = c.mi_row;
    mbmi.chroma_ref_info.mi_col_chroma_base = c.mi_col;
    mbmi.chroma_ref_info.bsize_base = avm_block(c.block_size);
    mbmi.txb_idx = e.txb_idx;
    mbmi.tx_partition_type[0] = static_cast<TX_PARTITION_TYPE>(e.tx_partition);
    s.block.set_current(e.params);
    s.block.set_neighbours(c.above_smooth, c.left_smooth);
    s.cm.seq_params.enable_ibp = e.params.enable_ibp ? 1 : 0;
    s.cm.seq_params.enable_intra_edge_filter = e.params.enable_edge_filter ? 1 : 0;
}

struct EndToEndRun {
    AvmPictureState* state;
    Frame* frame;
    Dst* ref;
    Dst* ours;
    int failures = 0;
};

// Predicts one transform block with av2_predict_intra_block and with intra_neighbours and
// predict_intra_block.
void run_end_to_end(
    EndToEndRun& run,
    EndToEndCase const& e,
    BlockSize luma_block,
    int luma_row,
    int luma_col
) {
    IntraBlockContext const& c = e.context;
    int const w = nyav2::tx_width(e.tx);
    int const h = nyav2::tx_height(e.tx);
    int const x = ((c.mi_col * MI_SIZE) >> c.ss_x) + (e.col_off * MI_SIZE);
    int const y = ((c.mi_row * MI_SIZE) >> c.ss_y) + (e.row_off * MI_SIZE);
    int const plane_w = std::max(nyav2::block_width(c.block_size) >> c.ss_x, 4);
    int const plane_h = std::max(nyav2::block_height(c.block_size) >> c.ss_y, 4);
    set_avm_block(*run.state, e, luma_block, luma_row, luma_col);
    std::ranges::fill(run.ref->data, guard);
    std::ranges::fill(run.ours->data, guard);
    av2_predict_intra_block(
        &run.state->cm,
        &run.state->block.xd,
        plane_w,
        plane_h,
        avm_tx(e.tx),
        static_cast<PREDICTION_MODE>(nyav2::to_index(e.params.mode)),
        e.params.angle_delta * ANGLE_STEP,
        0,
        run.frame->at(x, y),
        static_cast<int>(run.frame->stride),
        run.ref->data.data(),
        static_cast<int>(Dst::stride),
        e.col_off,
        e.row_off,
        e.params.plane
    );
    IntraNeighbours const n =
        nyav2::intra_neighbours(c, e.tx, e.row_off, e.col_off, e.params.plane);
    nyav2::predict_intra_block(run.ours->view(w, h), run.frame->view(), x, y, e.params, n);
    CHECK(run.ours->data == run.ref->data);
    if (run.ours->data != run.ref->data && ++run.failures < 20) {
        report({e.tx, e.params, n}, "end to end");
        std::println(
            stderr,
            "    sb {} block {}x{} at mi ({}, {}) ss {}{} tx off ({}, {}) tile end ({}, {}) "
            "up {} left {} tx partition {} txb {}",
            nyav2::block_width(c.superblock_size),
            nyav2::block_width(c.block_size),
            nyav2::block_height(c.block_size),
            c.mi_row,
            c.mi_col,
            c.ss_x,
            c.ss_y,
            e.row_off,
            e.col_off,
            c.tile_mi_row_end,
            c.tile_mi_col_end,
            c.up_available,
            c.left_available,
            e.tx_partition,
            e.txb_idx
        );
    }
}

// A random prediction for the next transform block, cycling through the intra modes.
IntraPredictionParams random_params(int plane, BitDepth depth, int& next_mode, Random& r) {
    PredictionMode const mode = mode_of(next_mode);
    next_mode = (next_mode + 1) % INTRA_MODES;
    bool const directional = nyav2::is_directional_mode(mode);
    int const mrl = directional && plane == 0 && r.chance(3) ? r.upto(nyav2::max_mrl_index) : 0;
    return {
        .mode = mode,
        .angle_delta = directional ? r.below(7) - 3 : 0,
        .mrl_index = mrl,
        .mrl_second_line = mrl > 0 && r.chance(2),
        .plane = plane,
        .cfl_dc = plane > 0 && mode == PredictionMode::Dc && r.chance(2),
        .enable_ibp = !r.chance(3),
        .enable_edge_filter = !r.chance(4),
        .depth = depth,
    };
}

// The chroma reference block of a luma block: the block itself, or for a block too small
// to subsample the smallest enclosing block that is not.
Part chroma_block(Part luma, int ss_x, int ss_y) {
    int const w = std::max(nyav2::block_width(luma.size), MI_SIZE << ss_x);
    int const h = std::max(nyav2::block_height(luma.size), MI_SIZE << ss_y);
    int const row = luma.row - (luma.row % (h / MI_SIZE));
    int const col = luma.col - (luma.col % (w / MI_SIZE));
    return {block_of(w, h), row, col};
}

// The largest transform of a block, or a random smaller one that tiles it.
TxSize random_tx_size(BlockSize block, Random& r) {
    TxSize const largest = nyav2::max_rect_tx_size(block);
    if (r.chance(2)) {
        return largest;
    }
    std::vector<TxSize> smaller;
    for (size_t t = 0; t < nyav2::tx_size_count; ++t) {
        TxSize const tx = tx_of(t);
        if (nyav2::tx_width(tx) <= nyav2::tx_width(largest)
            && nyav2::tx_height(tx) <= nyav2::tx_height(largest)) {
            smaller.push_back(tx);
        }
    }
    return smaller[static_cast<size_t>(r.below(static_cast<int>(smaller.size())))];
}

// Predicts every transform block of one part of a partition.
void check_part(
    EndToEndRun& run,
    Superblock const& sb,
    Part const& part,
    IntraBlockContext base,
    BitDepth depth,
    int plane,
    Random& r,
    int& next_mode,
    int& cases
) {
    Part const block = plane == 0 ? part : chroma_block(part, sb.ss_x, sb.ss_y);
    if (block.size == BlockSize::Invalid) {
        return;
    }
    base.block_size = block.size;
    base.mi_row = sb.sb_mi + block.row;
    base.mi_col = sb.sb_mi + block.col;
    base.ss_x = plane == 0 ? 0 : sb.ss_x;
    base.ss_y = plane == 0 ? 0 : sb.ss_y;
    BlockSize const plane_size = nyav2::subsampled_size(block.size, base.ss_x, base.ss_y);
    if (plane_size == BlockSize::Invalid) {
        return;
    }
    TxSize const tx = random_tx_size(plane_size, r);
    int const plane_w4 = nyav2::block_width_mi(plane_size);
    int const plane_h4 = nyav2::block_height_mi(plane_size);
    for (int row_off = 0; row_off < plane_h4; row_off += nyav2::tx_height_unit(tx)) {
        for (int col_off = 0; col_off < plane_w4; col_off += nyav2::tx_width_unit(tx)) {
            bool const inside = base.mi_row + (row_off << base.ss_y) < base.tile_mi_row_end
                                && base.mi_col + (col_off << base.ss_x) < base.tile_mi_col_end;
            if (!inside) {
                continue;
            }
            int const tx_partition = r.chance(3)
                                         ? (r.chance(2) ? TX_PARTITION_HORZ5 : TX_PARTITION_VERT5)
                                         : TX_PARTITION_NONE;
            int const txb_idx = r.below(3);
            base.allow_corners = !(tx_partition != TX_PARTITION_NONE && txb_idx >= 1);
            EndToEndCase const e{
                .context = base,
                .tx = tx,
                .row_off = row_off,
                .col_off = col_off,
                .params = random_params(plane, depth, next_mode, r),
                .tx_partition = tx_partition,
                .txb_idx = txb_idx,
            };
            run_end_to_end(run, e, part.size, sb.sb_mi + part.row, sb.sb_mi + part.col);
            ++cases;
        }
    }
}

// A random is_mi_coded map: most 4x4s decoded, none of the current block and the parts
// after it, which are decoded later.
void fill_coded_map(MACROBLOCKD& xd, int sb_mi, std::span<Part const> later, Random& r) {
    std::ranges::fill(std::span(xd.is_mi_coded[0]), 0);
    for (int row = 0; row < sb_mi; ++row) {
        for (int col = 0; col < sb_mi; ++col) {
            xd.is_mi_coded[0][(row * xd.is_mi_coded_stride) + col] = r.chance(4) ? 0 : 1;
        }
    }
    for (Part const& p : later) {
        for (int row = 0; row < nyav2::block_height_mi(p.size); ++row) {
            for (int col = 0; col < nyav2::block_width_mi(p.size); ++col) {
                xd.is_mi_coded[0][((p.row + row) * xd.is_mi_coded_stride) + p.col + col] = 0;
            }
        }
    }
}

// One past the last row (column) of the tile: past the superblock, or anywhere from the
// part's first 4x4 to a little past its end.
int tile_end(Superblock const& sb, int part_start, BlockSize part, Random& r) {
    int const sb_mi = nyav2::block_width_mi(sb.size);
    if (r.chance(3)) {
        return 4 * sb_mi;
    }
    int const span = std::max(nyav2::block_width_mi(part), nyav2::block_height_mi(part)) + 4;
    return sb.sb_mi + part_start + r.upto(span);
}

// Every partition type of every block size that fits the superblock, at a random
// position, every part and transform block, in each plane.
int check_superblock(EndToEndRun& run, Superblock const& sb, BitDepth depth, Random& r) {
    int const sb_mi = nyav2::block_width_mi(sb.size);
    run.state->cm.sb_size = avm_block(sb.size);
    run.state->cm.mib_size = sb_mi;
    run.state->block.xd.is_mi_coded_stride = MAX_MIB_SIZE;
    int next_mode = 0;
    int cases = 0;
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        auto const block = static_cast<BlockSize>(b);
        if (nyav2::block_width(block) > nyav2::block_width(sb.size)
            || nyav2::block_height(block) > nyav2::block_height(sb.size)) {
            continue;
        }
        for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
            auto const partition = static_cast<PartitionType>(p);
            std::vector<Part> parts = partition_parts(block, partition);
            int const row =
                r.below(sb_mi / nyav2::block_height_mi(block)) * nyav2::block_height_mi(block);
            int const col =
                r.below(sb_mi / nyav2::block_width_mi(block)) * nyav2::block_width_mi(block);
            for (Part& part : parts) {
                part.row += row;
                part.col += col;
            }
            for (size_t i = 0; i < parts.size(); ++i) {
                fill_coded_map(run.state->block.xd, sb_mi, std::span(parts).subspan(i), r);
                IntraBlockContext context{
                    .superblock_size = sb.size,
                    .tile_mi_row_end = tile_end(sb, parts[i].row, parts[i].size, r),
                    .tile_mi_col_end = tile_end(sb, parts[i].col, parts[i].size, r),
                    .up_available = !r.chance(8),
                    .left_available = !r.chance(8),
                    .above_smooth = r.chance(3),
                    .left_smooth = r.chance(3),
                    .coded = std::span<uint8_t const>(run.state->block.xd.is_mi_coded[0]),
                    .coded_stride = MAX_MIB_SIZE,
                };
                for (int plane = 0; plane < 2; ++plane) {
                    check_part(run, sb, parts[i], context, depth, plane, r, next_mode, cases);
                }
            }
        }
    }
    return cases;
}

int check_end_to_end(AvmWeights const& weights, std::mt19937& rng) {
    Random r(rng);
    auto state = std::make_unique<AvmPictureState>();
    std::copy_n(
        &weights[0][0][0],
        sizeof(AvmWeights) / sizeof(IbpWeightsType),
        &state->cm.ibp_directional_weights[0][0][0]
    );
    auto ref = std::make_unique<Dst>();
    auto ours = std::make_unique<Dst>();
    constexpr std::array<BlockSize, 3> superblocks =
        {BlockSize::Block64x64, BlockSize::Block128x128, BlockSize::Block256x256};
    constexpr std::array<std::array<int, 2>, 3> subsamplings = {{{1, 1}, {1, 0}, {0, 0}}};
    int cases = 0;
    for (BlockSize const sb_size : superblocks) {
        int const sb_mi = nyav2::block_width_mi(sb_size);
        // Room for the superblock above-left, this one and the next one, and the corners.
        int const frame_size = (3 * sb_mi * MI_SIZE) + 64;
        auto frame = std::make_unique<Frame>(frame_size, frame_size);
        for (BitDepth const depth : depths) {
            fill(*frame, extreme_patterns, static_cast<int>(nyav2::max_sample(depth)), rng);
            for (auto const [ss_x, ss_y] : subsamplings) {
                EndToEndRun run{
                    .state = state.get(),
                    .frame = frame.get(),
                    .ref = ref.get(),
                    .ours = ours.get()
                };
                Superblock const sb{.size = sb_size, .sb_mi = sb_mi, .ss_x = ss_x, .ss_y = ss_y};
                cases += check_superblock(run, sb, depth, r);
            }
        }
    }
    return cases;
}

} // namespace

int main() {
    // AVM calls its predictors through the rtcd pointers; pin them to the C kernels.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    av2_init_intra_predictors();

    auto weights = std::make_unique<AvmWeightTable>();
    init_ibp_info(weights->table);

    std::mt19937 rng(20261209);
    check_modes();
    int const directions = check_directions();
    int const builds = check_builders(weights->table, rng);
    int const end_to_end = check_end_to_end(weights->table, rng);
    std::println(
        "intra_block_oracle: {} direction, {} build, {} end to end cases",
        directions,
        builds,
        end_to_end
    );
    return check_result();
}
