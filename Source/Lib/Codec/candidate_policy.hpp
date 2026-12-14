#pragma once

#include "Codec/block_geometry.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/speed_features.hpp"
#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/order_hint.hpp"
#include "Common/picture.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/reproducibility.hpp"
#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/tx_writer.hpp"
#include "Globals/contracts.hpp"
#include "Inter/motion_search.hpp"
#include "Intra/dip.hpp"
#include "Intra/sample_sums.hpp"
#include "Nn/nn_kernels.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <inplace_vector>
#include <optional>
#include <span>

// The search removes only candidates the syntax cannot carry, and falls back to the first
// legal candidate when a policy leaves none. A policy is called from several superblocks at
// once, so its methods are const and keep no state between calls.

namespace nyav2 {

struct FilterLevels {
    uint8_t gdf = 0;
    uint8_t restoration = 0;
    uint8_t ccso = 0;
};

[[nodiscard]] FilterLevels filter_levels(PictureFeatures const& features, bool reference);

struct DecisionMap;
class LearnedModels;
struct LearnedScratch;
class PartitionNets;
struct PartitionNetScratch;

// The `exact_count` that lets every candidate reach the exact stage.
inline constexpr uint8_t all_candidates = 255;

// The `exact_margin` or `refine_margin` that prunes nothing.
inline constexpr uint8_t no_margin = 255;

// Whether a candidate of stage cost `cost` survives a stage whose best cost is `best`, under
// `margin`: it may cost at most `margin` percent more than the best.
[[nodiscard]] constexpr bool within_margin(RdCost cost, RdCost best, uint8_t margin) {
    if (margin == no_margin) {
        return true;
    }
    if (cost <= best) {
        return true;
    }
    // cost <= best * (1 + margin / 100), without the product that overflows near
    // `infeasible_cost`: floor(best * margin / 100) split at the hundreds.
    int64_t const allowed = ((best / 100) * margin) + (((best % 100) * margin) / 100);
    return cost - best <= allowed;
}

// Which luma modes reach plain DCT after sorting by SATD plus signalling cost.
[[nodiscard]] constexpr bool keep_luma_rank(
    RdCost score,
    RdCost best,
    size_t rank,
    uint8_t margin
) {
    if (margin == no_margin || rank == 0) {
        return true;
    }
    // SVT-AV1 uses strict inequality on the integer percent deviation.
    auto const threshold = static_cast<RdCost>(margin / rank);
    // Round up the permitted difference before the strict comparison.
    // Splitting at the hundreds keeps large RD costs representable.
    auto const limit = ((best / 100) * threshold) + ((((best % 100) * threshold) + 99) / 100);
    return best > 0 && score - best < limit;
}

// What the search may skip once a candidate is known.
enum class EarlyExit : uint8_t {
    None,
    // Stop at the first candidate whose residual codes no coefficient.
    OnZeroResidual,
};

// Tried in order. A count of 0 counts as 1. Kinds other than luma and transform type ignore
// `refine_count`. The margins prune by cost on top of the counts (SVT-AV1's mode decision
// candidate and class thresholds), as a percent above the best. The best inter candidate's
// exact cost counts among the plain-transform costs when the search knows it. Luma divides
// `exact_margin` by the zero-based rank after SATD, then applies `refine_margin`. The inter
// reference decision reads `exact_margin`.
template<typename T, size_t Capacity>
struct Candidates {
    std::inplace_vector<T, Capacity> items;
    uint8_t exact_count = all_candidates;
    uint8_t refine_count = all_candidates;
    EarlyExit early_exit = EarlyExit::None;
    uint8_t exact_margin = no_margin;
    uint8_t refine_margin = no_margin;

    friend constexpr bool operator==(Candidates const&, Candidates const&) = default;
};

// A luma prediction mode with its angle delta (AV2 YMode and AngleDeltaY).
struct LumaMode {
    PredictionMode mode = PredictionMode::Dc;
    int8_t angle_delta = 0;
    // The reference line, mrl_index: directional modes only. The luma mode decision asks for
    // line 0; the mrl decision tries the others. The search leaves mrl_sec_index 0.
    uint8_t mrl_index = 0;
    uint8_t dip = 0; // As in predict_dip. DIP keeps DC_PRED for the joint mode.

    friend constexpr bool operator==(LumaMode, LumaMode) = default;
};

[[nodiscard]] constexpr bool is_valid(LumaMode luma) {
    return is_intra_mode(luma.mode) && luma.angle_delta >= -max_angle_delta
           && luma.angle_delta <= max_angle_delta
           && (is_directional_mode(luma.mode) || luma.angle_delta == 0)
           && (luma.dip == 0 || (luma.mode == PredictionMode::Dc && luma.dip <= dip_choices))
           && luma.mrl_index < mrl_line_count
           && (is_directional_mode(luma.mode) || luma.mrl_index == 0);
}

[[nodiscard]] constexpr LumaModeSyntax luma_mode_syntax(LumaMode luma, bool fsc) {
    static_assert(dip_matrices == dip_mode_count);
    return {
        .mode = luma.mode,
        .angle_delta = luma.angle_delta,
        .fsc_mode = fsc,
        .mrl_index = luma.mrl_index,
        .use_dip = luma.dip != 0,
        .dip_transpose = luma.dip > dip_matrices,
        .dip_mode = luma.dip == 0 ? 0 : (luma.dip - 1) % dip_matrices,
    };
}

// Spec intraDir: the mode the transform type syntax of a luma transform of `size` reads, the
// luma mode after wide angle mapping.
[[nodiscard]] PredictionMode intra_dir(LumaMode luma, TxSize size) NY_PRE(is_valid(luma)) NY_PRE(
    is_valid(size)
);

// The mode spec compute_tx_type reads for an intra chroma transform of `size`: the chroma mode
// `uv` of a block whose luma mode is `luma` (AngleDeltaUV is the luma delta where the two modes
// are one, else 0) after wide angle mapping; DC_PRED for UV_CFL_PRED.
[[nodiscard]] PredictionMode chroma_intra_dir(
    UvPredictionMode uv,
    LumaMode luma,
    TxSize size
) NY_PRE(is_valid(uv)) NY_PRE(is_valid(luma)) NY_PRE(is_valid(size));

// IntraJointMode of a luma mode, 0 to 60: the index decision maps and logs use. The reference
// line is not part of it; luma_mode_of_joint gives line 0.
[[nodiscard]] int joint_index(LumaMode luma) NY_PRE(is_valid(luma));
[[nodiscard]] LumaMode luma_mode_of_joint(int joint) NY_PRE(
    joint >= 0 && joint < luma_joint_mode_count
);

inline constexpr size_t partition_candidate_capacity = 10;
// Every uv mode, chroma from luma included.
inline constexpr size_t chroma_candidate_capacity = uv_intra_mode_count;

// Every chroma from luma prediction, numbered: the derived alpha 0, the multi-hypothesis
// directions 1 to 3, then each explicit pair of alphas (both zero included, which no choice
// has) as 4 + (alpha_u + 8) * 17 + alpha_v + 8.
inline constexpr int cfl_alpha_values = (2 * cfl_alphabet_size) + 1;
inline constexpr size_t cfl_choice_count =
    1 + mhccp_direction_count + (cfl_alpha_values * cfl_alpha_values);

[[nodiscard]] constexpr size_t cfl_choice_index(CflChoice choice) {
    switch (choice.type) {
    case CflType::DerivedAlpha:
        return 0;
    case CflType::MultiHypothesis:
        return 1 + size_t{choice.mh_dir};
    case CflType::Explicit:
        break;
    }
    int const pair = ((choice.alpha_u + cfl_alphabet_size) * cfl_alpha_values) + choice.alpha_v
                     + cfl_alphabet_size;
    return size_t{1 + mhccp_direction_count} + static_cast<size_t>(pair);
}

[[nodiscard]] constexpr CflChoice cfl_choice_of_index(size_t index) NY_PRE(
    index < cfl_choice_count
) {
    if (index == 0) {
        return {.type = CflType::DerivedAlpha};
    }
    if (index <= mhccp_direction_count) {
        return {.type = CflType::MultiHypothesis, .mh_dir = static_cast<uint8_t>(index - 1)};
    }
    int const pair = static_cast<int>(index) - 1 - mhccp_direction_count;
    return {
        .type = CflType::Explicit,
        .alpha_u = static_cast<int8_t>((pair / cfl_alpha_values) - cfl_alphabet_size),
        .alpha_v = static_cast<int8_t>((pair % cfl_alpha_values) - cfl_alphabet_size),
    };
}

// A partition answer has no prediction-cost stage, so its two counts carry the search's exits;
// `all_candidates` keeps the plain search:
//   exact_count   with `EarlyExit::OnZeroResidual`, the most a PARTITION_NONE without
//                 coefficients may cost and still end the search, in 32nds of a bit per sample
//                 at the search's lambda (`all_candidates`: any)
//   refine_count  a partition of several blocks is abandoned once its blocks before the last
//                 together cost at least `refine_count` / 128 of the best partition so far
using PartitionCandidates = Candidates<PartitionType, partition_candidate_capacity>;

// Compare the cumulative cost with a fraction of the parent cost. A costly
// first child need not be representative of its siblings. Round up without
// multiplying a near-infeasible cost by the numerator.
[[nodiscard]] constexpr RdCost child_exit_cost(RdCost best, uint8_t numerator) {
    if (numerator == all_candidates || best >= infeasible_cost) {
        return infeasible_cost;
    }
    RdCost const whole = (best / 128) * numerator;
    RdCost const remainder = (best % 128) * numerator;
    return whole + ((remainder + 127) / 128);
}

// Decision maps and logs name the twelve DIP choices after the ordinary joint modes.
inline constexpr size_t luma_candidate_count = luma_joint_mode_count + dip_choices;

[[nodiscard]] inline uint8_t luma_candidate_index(LumaMode luma) {
    return static_cast<uint8_t>(
        luma.dip == 0 ? joint_index(luma) : luma_joint_mode_count + luma.dip - 1
    );
}

using LumaModeCandidates = Candidates<LumaMode, luma_candidate_count>;
using ChromaModeCandidates = Candidates<UvPredictionMode, chroma_candidate_capacity>;
using CflCandidates = Candidates<CflChoice, cfl_choice_count>;
// Reference lines, mrl_index 1 to 3.
using MrlCandidates = Candidates<uint8_t, mrl_line_count>;
using TxPartitionCandidates = Candidates<TxPartition, tx_partition_count>;
// For transform types refine_margin limits the best rounding's excess over the
// remaining RD budget before the search tries another type or the trellis.
using TxTypeCandidates = Candidates<TxType, tx_type_count>;
// With an IST group limit, exact_count is the minimum EOB of the winning
// primary transform. Only that primary advances to the secondary search.
using IstCandidates = Candidates<IstChoice, ist_choice_count>;

[[nodiscard]] constexpr bool try_secondary_group(
    uint8_t min_eob,
    TxType primary,
    TxType best,
    int eob
) {
    return min_eob == all_candidates || (primary == best && eob >= int{min_eob});
}

// References, by their position in the frame's list (LAST_FRAME is 0).
using InterReferenceCandidates = Candidates<uint8_t, refs_per_frame>;

// The prior of a superblock.
struct SuperblockPrior {
    // The superblock's lambda, in sixteenths of the picture's.
    uint8_t lambda_scale_q4 = 16;

    friend constexpr bool operator==(SuperblockPrior, SuperblockPrior) = default;
};

// What a policy runs the decision models with (Codec/learned_models.hpp): the models, the
// inference kernels of the encoder's CPU level, and the scratch of the thread that asks.
struct LearnedRuntime {
    LearnedModels const* models = nullptr;
    NnKernels kernels = nn_kernels_scalar;
    LearnedScratch* scratch = nullptr;
    // The joint partition nets (Codec/partition_net.hpp) and the asking thread's buffers for
    // them.
    PartitionNets const* nets = nullptr;
    PartitionNetScratch* net_scratch = nullptr;
};

// How many inputs of the picture a joint partition net has beside the inputs of the integer
// model (Codec/partition_net.hpp).
inline constexpr size_t partition_net_picture_inputs = 18;

// What every decision of one picture shares.
struct DecisionPicture {
    PictureFeatures speed;
    // The picture's decision map, null when it has none.
    DecisionMap const* map = nullptr;
    // Null models where the caller has none: a rule that needs a model then answers as its
    // feature at level 0 does.
    LearnedRuntime learned{};
    bool inter_picture = false;
    bool screen_content = false;
    int qindex = 0;
    BitDepth bit_depth = BitDepth::Eight;
    ChromaFormat format = ChromaFormat::Yuv420;
    int mi_rows = 0;
    int mi_cols = 0;
    // The picture's inputs of a joint partition net, zero where none is asked.
    std::array<int32_t, partition_net_picture_inputs> net_picture{};
};

// The bin of the edge orientation a directional mode predicts along.
[[nodiscard]] size_t gradient_bin(LumaMode luma) NY_PRE(is_directional_mode(luma.mode));

// Statistics of the source samples of one block in one plane.
struct SourceStatistics {
    // Rounded mean sample value.
    uint32_t mean = 0;
    // Per-sample variance, rounded down.
    uint32_t variance = 0;
    // Sums of |horizontal| and |vertical| differences of neighbouring samples.
    uint64_t gradient_x = 0;
    uint64_t gradient_y = 0;
    // |dx| + |dy| of each sample, summed by the orientation of the edge through it.
    std::array<uint64_t, gradient_bins> gradient_histogram{};
};

// What every decision of one block shares.
struct BlockFeatures {
    DecisionPicture const* picture = nullptr;
    BlockRect rect;
    SourceStatistics luma;
    // IntraJointMode of the neighbours the luma mode syntax reads (spec get_joint_mode: bottom-
    // left of the left column, top-right of the above row; DC_PRED outside the tile) and the
    // sizes of the blocks left and above the top-left 4x4 unit (Invalid where none).
    int left_joint_mode = 0;
    int above_joint_mode = 0;
    BlockSize left_size = BlockSize::Invalid;
    BlockSize above_size = BlockSize::Invalid;
    bool separate_chroma = false;
    bool inter_skip = false;
    // The source samples of the block: luma, then U and V unless the picture is monochrome.
    std::array<ConstPlaneView, 3> source{};
};

struct SuperblockFeatures {
    DecisionPicture const* picture = nullptr;
    int sb_row = 0;
    int sb_col = 0;
    BlockRect rect;
    SourceStatistics luma;
};

// Motion estimation's result for the aligned squares of a 64x64 area: the area, then its four
// 32x32, sixteen 16x16 and sixty-four 8x8 squares, each size in raster order.
inline constexpr size_t motion_square_count = 85;
// The SAD of a square motion estimation has no exact match for (one partly outside the
// picture).
inline constexpr uint32_t no_motion_sad = UINT32_MAX;

// Motion estimation's best match for one aligned square over the references it searched.
struct SquareMotion {
    // SAD plus vector cost; `no_motion_sad` where there is no match.
    uint32_t sad = no_motion_sad;
    // The reference's position (LAST_FRAME 0) and the vector in full samples.
    uint8_t ref = 0;
    int16_t row = 0;
    int16_t col = 0;
};

// Sum of the two independently matched halves in each direction. Within a
// half the 8x8 SADs must all come from the same reference and vector.
struct SplitMotion {
    uint32_t horizontal = no_motion_sad;
    uint32_t vertical = no_motion_sad;
};

// The slot of the aligned square of `side` (8 to 64) at (x, y) samples from the area's top-left
// corner.
[[nodiscard]] constexpr size_t motion_square_slot(int side, int x, int y) NY_PRE(
    side == 8 || side == 16 || side == 32 || side == 64
) NY_PRE(x >= 0 && x < 64 && y >= 0 && y < 64) {
    // The larger squares come first: one 64, four 32s, sixteen 16s.
    size_t first = 0;
    for (int larger = 64; larger > side; larger /= 2) {
        first += static_cast<size_t>(64 / larger) * static_cast<size_t>(64 / larger);
    }
    int const per_row = 64 / side;
    return first + static_cast<size_t>(((y / side) * per_row) + (x / side));
}

// Source statistics of a block that the partition model reads besides `BlockFeatures::luma`.
struct PartitionSource {
    // Luma variance per sample of the block's quadrants in raster order; the block's own where
    // the statistics grid cannot resolve a quadrant.
    std::array<uint32_t, 4> quadrant_variance{};
    // Luma samples of the block inside the picture.
    int samples = 0;
    bool screen_content = false;
};

struct PartitionFeatures {
    BlockFeatures block;
    // The partitions the search can code here: allowed by the syntax, each leaf a block the
    // encoder codes. Never empty.
    PartitionSet legal;
    // Levels below the superblock root.
    int depth = 0;
    // HORZ or VERT levels since the nearest square block on the path from the root.
    int rect_depth = 0;
    // The rate multiplier of the superblock's search (`rd_cost`): the cost of one bit, where a
    // unit of squared error costs 2048.
    int64_t rdmult = 0;
    // In an inter picture, for a block of at most 64x64: motion estimation's best match for the
    // 64x64 area holding the block and for each aligned square in it (`motion_square_slot`).
    // Empty otherwise.
    std::span<SquareMotion const> motion;
    // For an aligned 32 or 64 square or either of its halves.
    SplitMotion splits{};
    // Short side at the same origin in the nearest coded reference, or 0 without one.
    int colocated_side = 0;
    int temporal_layer = 0;
    int64_t sad_lambda_q8 = 0;
    // Filled where the picture asks the partition model or records its training rows.
    PartitionSource source{};
};

// What the search of a block knows before it tries its next partition.
struct PartitionProgress {
    // PARTITION_NONE, when it was tried and can be coded (`none_cost` below `infeasible_cost`).
    RdCost none_cost = infeasible_cost;
    bool none_has_coefficients = false;
    bool none_skip = false;
    bool none_inter = false;
    int none_eob_sum = 0;
    // Luma reconstruction SSE of PARTITION_NONE in the block's four quadrants.
    std::array<int64_t, 4> none_sse{};
    // The partitions of several blocks tried so far, and the best partition so far with its
    // cost: `Invalid` and `infeasible_cost` before any can be coded.
    int splits_tried = 0;
    PartitionType best = PartitionType::Invalid;
    RdCost best_cost = infeasible_cost;
    // Of the best partition's blocks, how many are split again.
    int best_children_split = 0;
    // The partitions the search tries at the block unless the policy leaves them out.
    PartitionSet proposed{};
    // The partition model's inputs that stay the same for the block
    // (`partition_static_features`), where the search has computed them.
    std::span<int32_t const> static_inputs;
};

// PARTITION_NONE of a block as the search coded it.
struct PartitionNoneResult {
    // Its cost with the partition symbol (`rd_cost`).
    RdCost cost = 0;
    bool has_coefficients = false;
    // Sum of luma EOBs, an upper bound on the number of nonzero coefficients.
    int eob_sum = 0;
    // The chosen inter motion projects into blocks of at least this size.
    bool projected_whole = false;
    // Luma reconstruction SSE in each 8x8 quadrant, on request only.
    std::optional<std::function_ref<std::array<int64_t, 4>()>> quadrant_errors = std::nullopt;
};

struct LumaModeFeatures {
    BlockFeatures block;
    bool dip_allowed = false;
};

struct ChromaModeFeatures {
    BlockFeatures block;
    // The block's luma decision.
    LumaMode luma;
    // Whether the syntax can code UV_CFL_PRED for the block (spec cflAllowed or
    // is_mhccp_allowed).
    bool cfl_allowed = false;
};

// The search ranks the candidates by their prediction cost and codes the best `exact_count`.
struct CflFeatures {
    BlockFeatures block;
    LumaMode luma;
    // Of U and V: the explicit alpha (eighths) of the least-squares line from the block's
    // reconstructed luma AC values to its source chroma minus the DC prediction, rounded and
    // clipped to -8 to 8.
    std::array<int8_t, 2> fitted{};
    // Spec cflAllowed and is_mhccp_allowed: whether the syntax can code explicit and derived
    // alphas, and multi-hypothesis predictions.
    bool cfl_allowed = false;
    bool mhccp_allowed = false;
};

// The search codes the block's best luma mode again with each line it is given, transform
// search included, and keeps the cheapest.
struct MrlFeatures {
    BlockFeatures block;
    // The best luma mode, directional, with line 0.
    LumaMode luma;
};

struct TxPartitionFeatures {
    BlockFeatures block;
    // An inter block has no luma mode (`luma` is DC_PRED).
    bool is_inter = false;
    LumaMode luma;
    // Bit `to_index(p)` is set for each partition the syntax can code for the block.
    uint16_t legal = 0;
};

struct TxTypeFeatures {
    BlockFeatures block;
    // An inter block has no luma mode (`luma` is DC_PRED) and the inter transform sets.
    bool is_inter = false;
    LumaMode luma;
    TxPartition partition = TxPartition::None;
    // The transform block's place in coding order and its position in the block, in 4x4 units.
    int index = 0;
    TxSize tx_size = TxSize::Tx4x4;
    int row4 = 0;
    int col4 = 0;
    // Spec intraDir: the luma mode after wide angle mapping for this transform.
    PredictionMode intra_dir = PredictionMode::Dc;
    // Bit `to_index(t)` is set for each primary type the syntax can code when the block has more
    // than one coefficient.
    uint16_t legal = 0;
    // Source minus prediction of the transform block, and its sum of squares.
    ConstResidualView residual;
    int64_t residual_sse = 0;
};

// One reference of the picture as an inter block sees it.
struct InterReference {
    uint8_t ref = 0; // its position, LAST_FRAME 0
    int distance = 0; // FrameDistance: positive for a past reference
    // Motion estimation's vector for the block in this reference and its SAD; `searched` is
    // false where motion estimation did not search the reference.
    bool searched = false;
    Mv centre{};
    uint32_t sad = 0;
    bool stable = false;
};

// The `refine_count` of an inter answer: the vector predictors (DRL entries) of each reference
// that NEARMV takes and NEWMV searches from. `exact_count` counts the inter candidates (of
// every reference and mode) that the residual's transform search codes after the prediction
// cost ranked them; OnZeroResidual stops it at the first that codes no coefficient.
struct InterFeatures {
    BlockFeatures block;
    // Every reference of the picture, in the frame's order.
    std::inplace_vector<InterReference, refs_per_frame> references;
};

// A pair of references a compound block averages (RefFrame[ 0 ] and RefFrame[ 1 ]), by their
// position in the frame's list.
struct CompoundPair {
    uint8_t first = 0;
    uint8_t second = 1;

    friend constexpr bool operator==(CompoundPair, CompoundPair) = default;
};

// Every pair of two of the seven references.
inline constexpr size_t max_compound_pairs = 21;
using CompoundCandidates = Candidates<CompoundPair, max_compound_pairs>;

// The `refine_count` of a compound answer: the vector predictors (DRL entries) of each list
// that NEAR_NEARMV and NEAR_NEWMV combine and NEW_NEWMV and NEW_NEARMV start from, at most
// `max_compound_predictors`. The search drops a pair the syntax cannot code and keeps the
// references in the frame's order.
inline constexpr int max_compound_predictors = 2;

struct CompoundFeatures {
    BlockFeatures block;
    // The references the search tried alone, in the policy's order.
    std::inplace_vector<InterReference, refs_per_frame> references;
};

// Where NEWMV searches in one reference besides around its vector predictors: start vectors
// in 1/8 samples, best first. The search rounds them to whole samples and clamps them to
// where the reference can be read.
inline constexpr size_t max_motion_centres = 6;
using MotionCentres = std::inplace_vector<Mv, max_motion_centres>;

struct MotionFeatures {
    BlockFeatures block;
    // The reference, with motion estimation's vector for the block.
    InterReference reference;
    // Motion estimation's best vectors for the 64x64 area the block lies in, least SAD first;
    // empty where it did not search the reference.
    std::inplace_vector<Mv, 4> area;
};

// How NEWMV refines the whole-sample vector of its search (`subpel_search_level`).
struct SubpelRefinement {
    SubpelShape shape = SubpelShape::Pattern;
    int max_moves = 2;

    friend constexpr bool operator==(SubpelRefinement const&, SubpelRefinement const&) = default;
};

[[nodiscard]] SubpelRefinement subpel_refinement(PictureFeatures const& speed);

[[nodiscard]] bool allow_large_blocks(PictureFeatures const& speed);

// The tool of an inter candidate, for the budgets of the exact stage. A candidate that uses
// none of the tools below is `Plain`: one reference, or two averaged with equal weights.
enum class InterTool : uint8_t {
    Plain,
    Weighted, // a compound weight other than CWP_EQUAL (cwp_idx)
    Wedge, // COMPOUND_WEDGE
    Warp,
    Bawp,
    Refined, // use_refinemv coded 1 (optical flow refinement would count here too)
    InterIntra,
    Difference,
    Precision,
};

inline constexpr size_t inter_tool_count = 9;

// How the inter search of a picture treats the tools beyond the plain candidates
// (`inter_tool_plan`). The search ranks the candidates of every tool together by prediction
// cost; `exact_budget` then bounds how many of each tool reach the exact stage, so that the
// variants of one tool (the weights or the masks on one pair of vectors) cannot crowd out the
// rest. Plain candidates have no budget of their own.
struct InterToolPlan {
    std::array<uint8_t, inter_tool_count> exact_budget{
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
        all_candidates,
    };

    // Joint refinement of the vectors of a compound: the NEW_NEWMV candidates, cheapest first
    // and within `joint_margin` percent of the cheapest candidate, whose vectors are searched
    // again, each against the other's prediction (0: every pair keeps each reference's own
    // NEWMV vector); the times each vector is searched; and whether NEW_NEARMV and NEAR_NEWMV
    // count as well, the new vector searched against the near vector's prediction.
    // With joint_best_list only the better list of a competitive pair is searched,
    // and only if its vector is new.
    uint8_t joint_candidates = 0;
    uint8_t joint_margin = no_margin;
    uint8_t joint_rounds = 1;
    bool joint_near = false;
    bool joint_best_list = false;
    // Compound weights: the NEAR_NEARMV candidates, cheapest first and within `cwp_margin`
    // percent of the cheapest candidate, whose other weights are tried (0: none), and
    // whether all four are, or three in the fast order (`add_weighted_candidates`).
    uint8_t cwp_pairs = 0;
    uint8_t cwp_margin = no_margin;
    bool cwp_all_weights = false;
    // Wedges: the compound candidates, cheapest first and within `wedge_margin` percent of
    // the cheapest candidate, that try wedges (0: none), and the wedges of each, best first
    // by the estimate of `add_wedge_candidates`, that are predicted and scored.
    uint8_t wedge_pairs = 0;
    uint8_t wedge_margin = no_margin;
    uint8_t wedges_scored = 0;
    // Refine MV: the compound candidates with a new vector, cheapest first and within
    // `refine_margin` percent of the cheapest candidate, that are also tried with
    // use_refinemv (0: none; NEAR_NEARMV is refined wherever the syntax refines it).
    uint8_t refine_candidates = 0;
    uint8_t refine_margin = no_margin;
    uint8_t inter_intra = 0;
    uint8_t jmvd = 0;
    bool adaptive_mvd = false;
    uint8_t flex_mvres = 0;

    [[nodiscard]] constexpr size_t budget(InterTool tool) const {
        return tool == InterTool::Plain ? SIZE_MAX : exact_budget[static_cast<size_t>(tool)];
    }

    friend constexpr bool operator==(InterToolPlan const&, InterToolPlan const&) = default;
};

[[nodiscard]] InterToolPlan inter_tool_plan(PictureFeatures const& speed);

// Skip mode cannot code a residual, so a large prediction-cost gap behind it
// is weak evidence against the next candidate. Preserve an unlimited search.
[[nodiscard]] constexpr uint8_t inter_survivor_margin(
    PictureFeatures const& speed,
    uint8_t margin,
    bool skip_mode
) {
    if (speed.inter_rank_level == 0 || skip_mode || margin == no_margin) {
        return margin;
    }
    return std::min<uint8_t>(margin, 8);
}

// The candidates the exact stage takes from `sorted`, the candidates in ascending order of
// prediction cost (`score`) with each one's `tool`: the first `keep` that lie within `margin`
// of the least and inside their tool's budget. A candidate over its tool's budget is passed over
// and does not count. Calls `take(index)` for each kept candidate, in order.
template<typename Candidate, typename Take>
void take_ranked(
    std::span<Candidate const> sorted,
    size_t keep,
    uint8_t margin,
    InterToolPlan const& plan,
    Take take
) {
    if (sorted.empty()) {
        return;
    }
    RdCost const best = sorted.front().score;
    std::array<size_t, inter_tool_count> used{};
    size_t kept = 0;
    for (size_t i = 0; i < sorted.size() && kept < keep; ++i) {
        Candidate const& candidate = sorted[i];
        if (kept > 0 && !within_margin(candidate.score, best, margin)) {
            break;
        }
        size_t& count = used[static_cast<size_t>(candidate.tool)];
        if (count >= plan.budget(candidate.tool)) {
            continue;
        }
        ++count;
        ++kept;
        take(i);
    }
}

using CctxCandidates = std::inplace_vector<CctxType, cctx_type_count>;

class CandidatePolicy {
  public:
    CandidatePolicy() = default;
    CandidatePolicy(CandidatePolicy const&) = default;
    CandidatePolicy(CandidatePolicy&&) = default;
    CandidatePolicy& operator=(CandidatePolicy const&) = default;
    CandidatePolicy& operator=(CandidatePolicy&&) = default;
    virtual ~CandidatePolicy() = default;

    [[nodiscard]] virtual Reproducibility reproducibility() const = 0;
    [[nodiscard]] virtual SuperblockPrior superblock(SuperblockFeatures const& features) const = 0;
    [[nodiscard]] virtual PartitionCandidates partitions(
        PartitionFeatures const& features
    ) const = 0;
    // Asked once PARTITION_NONE of a block is coded, with the features `partitions` was asked
    // with: true ends the search of the block there, whatever candidates are left.
    [[nodiscard]] virtual bool stop_after_none(
        PartitionFeatures const& features,
        PartitionNoneResult const& none
    ) const = 0;

    // Asked before each partition of `partitions`' answer, with the same features: false leaves
    // `next` out. The search still tries it when nothing else can be coded.
    [[nodiscard]] virtual bool try_partition(
        PartitionFeatures const& /*features*/,
        PartitionProgress const& /*progress*/,
        PartitionType /*next*/
    ) const {
        return true;
    }

    [[nodiscard]] virtual LumaModeCandidates luma_modes(LumaModeFeatures const& features) const = 0;
    [[nodiscard]] virtual ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const = 0;
    [[nodiscard]] virtual CflCandidates cfl_choices(CflFeatures const& features) const = 0;
    [[nodiscard]] virtual MrlCandidates mrl_lines(MrlFeatures const& features) const = 0;
    [[nodiscard]] virtual TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const = 0;
    [[nodiscard]] virtual TxTypeCandidates tx_types(TxTypeFeatures const& features) const = 0;
    // The secondary transforms to try on the transform block's DCT_DCT and ADST_ADST types,
    // asked for an intra luma block where the sequence turns IST on.
    // Rotations to compare with coding the planes separately.
    [[nodiscard]] virtual CctxCandidates cctx_choices(
        PictureFeatures const& speed,
        std::span<Coeff const> u,
        std::span<Coeff const> v
    ) const;
    [[nodiscard]] virtual IstCandidates ist_choices(TxTypeFeatures const& features) const = 0;
    [[nodiscard]] virtual InterReferenceCandidates inter_references(
        InterFeatures const& features
    ) const = 0;
    [[nodiscard]] virtual MotionCentres motion_centres(MotionFeatures const& features) const = 0;
    [[nodiscard]] virtual CompoundCandidates compound_references(
        CompoundFeatures const& features
    ) const = 0;
};

// Everything legal, in a fixed order, all of it exact, no early exit: the reference search
// and the source of training labels.
class FullPolicy final : public CandidatePolicy {
  public:
    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override;
    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override;

    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& /*features*/,
        PartitionNoneResult const& /*none*/
    ) const override {
        return false;
    }

    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override;
    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override;
    [[nodiscard]] CflCandidates cfl_choices(CflFeatures const& features) const override;
    [[nodiscard]] MrlCandidates mrl_lines(MrlFeatures const& features) const override;
    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override;
    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override;
    [[nodiscard]] CctxCandidates cctx_choices(
        PictureFeatures const& speed,
        std::span<Coeff const> u,
        std::span<Coeff const> v
    ) const override;
    [[nodiscard]] IstCandidates ist_choices(TxTypeFeatures const& features) const override;
    [[nodiscard]] InterReferenceCandidates inter_references(
        InterFeatures const& features
    ) const override;
    [[nodiscard]] MotionCentres motion_centres(MotionFeatures const& features) const override;
    [[nodiscard]] CompoundCandidates compound_references(
        CompoundFeatures const& features
    ) const override;
};

// The preset's heuristics: every rule reads one field of `DecisionPicture::speed`. The rules
// that ask a decision model run integer inference, which gives one answer at every CPU level.
class PresetPolicy final : public CandidatePolicy {
  public:
    [[nodiscard]] Reproducibility reproducibility() const override {
        return Reproducibility::Reproducible;
    }

    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override;
    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override;
    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& features,
        PartitionNoneResult const& none
    ) const override;
    [[nodiscard]] bool try_partition(
        PartitionFeatures const& features,
        PartitionProgress const& progress,
        PartitionType next
    ) const override;
    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override;
    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override;
    [[nodiscard]] CflCandidates cfl_choices(CflFeatures const& features) const override;
    [[nodiscard]] MrlCandidates mrl_lines(MrlFeatures const& features) const override;
    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override;
    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override;
    [[nodiscard]] IstCandidates ist_choices(TxTypeFeatures const& features) const override;
    [[nodiscard]] InterReferenceCandidates inter_references(
        InterFeatures const& features
    ) const override;
    [[nodiscard]] MotionCentres motion_centres(MotionFeatures const& features) const override;
    [[nodiscard]] CompoundCandidates compound_references(
        CompoundFeatures const& features
    ) const override;
};

// Every luma mode in the order FullPolicy lists them: the non-directional modes, then each
// directional mode with deltas 0, -1, 1, -2, 2, -3, 3.
[[nodiscard]] LumaModeCandidates all_luma_modes();

// The statistics of `count` samples from their sums.
[[nodiscard]] SourceStatistics source_statistics(SampleSums const& sums, int count) NY_PRE(
    count > 0
);

} // namespace nyav2
