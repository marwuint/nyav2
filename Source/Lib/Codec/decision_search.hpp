#pragma once

#include "Codec/bawp_search.hpp"
#include "Codec/block_walk.hpp"
#include "Codec/candidate_policy.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/delta_q.hpp"
#include "Codec/inter_frame.hpp"
#include "Codec/intra_coder.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/loop_filter.hpp"
#include "Codec/mode_decision.hpp"
#include "Codec/motion_estimation.hpp"
#include "Codec/rate_model.hpp"
#include "Codec/rd_cost.hpp"
#include "Codec/rdoq.hpp"
#include "Codec/warp_delta.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/tx_writer.hpp"
#include "Inter/blend.hpp"
#include "Inter/convolve.hpp"
#include "Inter/inter_types.hpp"
#include "Inter/masks.hpp"
#include "Inter/motion_search.hpp"
#include "Inter/mv_prediction.hpp"
#include "Inter/refinement.hpp"
#include "Intra/cfl.hpp"
#include "Intra/intra_block.hpp"
#include "Quant/quantize.hpp"
#include "Transform/secondary_block.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <inplace_vector>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

// The superblock search of mode decision, shared by its files: decision_search.cpp (setup, the
// hand-over between superblocks, checkpoints, rates, syntax and coding a known block),
// decision_partition.cpp, decision_luma.cpp, decision_chroma.cpp, decision_inter.cpp and
// decision_transform.cpp. mode_decision.cpp holds the interface.
//
// How the search works.
//
// Partition. `search(block)` tries the policy's partitions of a block in order. PARTITION_NONE
// searches the block's modes (`search_leaf`); any other partition searches its children
// recursively. The best is kept, the state is put back as it was before the block and the best
// is coded again (`apply`), so the search leaves behind exactly what the best choice codes.
// Different partition paths reach the same rectangle; the first visit searches it and stores
// its best subtree in a cache, and a later visit codes the cached subtree again in its own
// context, so every cost the search compares is exact for the context it is compared in. A
// partition whose cost already exceeds the best stops early: that changes no choice.
//
// Block. Luma first: the policy's luma modes, ranked by SATD + sqrt(lambda) * rate of their
// prediction when the policy lets fewer than all reach the exact stage; then for each survivor
// the policy's transform partitions, and for each transform block the policy's transform types,
// each evaluated exactly: transform, quantize, the rate of the coefficients, reconstruct, SSE.
// Then chroma: the policy's chroma modes for the chosen luma mode, ranked and evaluated the same
// way (one transform type: DCT_DCT, or with the sequence's chroma types the one the decoder
// derives from the chroma mode, or for an inter block from its first luma transform).
//
// Rates. Every rate is the rate model's (`EstimatedRateModel`, or the real writers' bit count
// with `ExactRateModel`) with the entropy state the superblock starts from, frozen for the whole
// search; the estimator's coefficient tables are refreshed from that state, so they too depend
// only on the superblock's position, not on the threads. Once the superblock is decided,
// a final pass codes the chosen tree again with the real writers on the state of the superblock
// row, which adapts symbol by symbol as the tile writer's does, and that state is what the
// next superblock of the row starts from. A row starts from the state its row above had after
// its second superblock (the first superblock of a tile row from the default state), which the
// wavefront order has finished whatever the thread count.
//
// State. Coding a block changes the reconstruction, the partition and coefficient contexts at
// its edges, the mode of each 4x4 unit (read by the luma mode contexts and the edge filter)
// and which 4x4 units are decoded (read by the intra edge availability). All of it lives in a
// superblock-sized `BlockContext` plus the reconstruction. Coding inside a block changes
// only the context runs over the block's columns, rows and cells, so a checkpoint copies those
// runs (`for_each_context_run`) and the reconstruction of the block's area, and restoring it
// puts both back byte for byte.

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace decision {

// Inter pictures may use 256x256 superblocks. Prediction is at most 128x128.
inline constexpr int max_sb_mi = 64;
inline constexpr size_t max_block_samples = size_t{128} * 128;
// Mode grids carry a border row above and a border column left of the superblock.
inline constexpr int grid_stride = max_sb_mi + 1;
inline constexpr size_t grid_cells = size_t{grid_stride} * grid_stride;

// The 61 joint modes fit in six bits. Store UseDip in the same byte so it
// costs no extra space in the grid or its checkpoints. A DIP neighbour still
// contributes the DC joint mode to the ordinary luma mode contexts.
class JointModeCell {
  public:
    constexpr JointModeCell() = default;

    constexpr JointModeCell(int joint, bool dip)
        : value_(static_cast<uint8_t>(joint | (dip ? dip_bit : 0))) {}

    [[nodiscard]] constexpr uint8_t index() const {
        return value_ & (dip_bit - 1);
    }

    [[nodiscard]] constexpr bool uses_dip() const {
        return (value_ & dip_bit) != 0;
    }

  private:
    static constexpr int dip_bit = 1 << 6;
    static_assert(luma_joint_mode_count <= dip_bit);
    uint8_t value_ = 0;
};

static_assert(sizeof(JointModeCell) == 1);

// Bits of a mode grid cell's flags byte. Skips and SkipModes are set in inter pictures, whose
// syntax reads them from later blocks (their references live in the mode info grid).
enum class CellFlag : uint8_t {
    YSmooth = 1U << 0U, // YMode is smooth
    UvSmooth = 1U << 1U, // UVMode is smooth
    UvCfl = 1U << 2U, // UVCfls
    UsesMrl = 1U << 3U, // UsesMrls
    Skip = 1U << 4U, // Skips
    SkipMode = 1U << 5U, // SkipModes
    Fsc = 1U << 6U, // FscModes
    MaskedCompound = 1U << 7U, // CompGroupIdxs
};

[[nodiscard]] constexpr unsigned flag_if(bool on, CellFlag flag) {
    return on ? unsigned{std::to_underlying(flag)} : 0U;
}

inline constexpr size_t max_tx_samples = size_t{64} * 64;
// 4x4 units along the side of the largest transform.
inline constexpr size_t max_tx_units = 16;
// Coded coefficients of the largest transform: a 64 sample side codes 32.
inline constexpr size_t max_coded_coeffs = size_t{32} * 32;
// The transforms one luma transform block can try: every primary type, then each secondary
// transform on DCT_DCT and on ADST_ADST.
inline constexpr size_t tx_choice_capacity = tx_type_count + (2 * ist_choice_count);
// The dead zone of plain rounding, in 1/256 of a quantizer step (`RoundingOffsets`): a level is
// rounded up from 256 - offset 256ths of the way to it.
inline constexpr uint8_t plain_rounding_offset = 96;

inline FullPolicy const full_policy{};

[[nodiscard]] inline bool is_smooth(PredictionMode mode) {
    return mode == PredictionMode::Smooth || mode == PredictionMode::SmoothV
           || mode == PredictionMode::SmoothH;
}

[[nodiscard]] inline bool is_smooth(UvPredictionMode mode) {
    return mode == UvPredictionMode::Smooth || mode == UvPredictionMode::SmoothV
           || mode == UvPredictionMode::SmoothH;
}

// How many of `available` candidates a stage keeps when the policy asks for `count`: at least
// one, so a policy cannot leave a decision without a candidate.
[[nodiscard]] inline size_t stage_size(uint8_t count, size_t available) {
    return std::min<size_t>(std::max<size_t>(count, 1), available);
}

// Shortlist the indices 0..n-1 without stable_sort's temporary allocation.
// The original index breaks ties, even for the full CfL alphabet.
template<size_t N>
void shortlist(
    std::inplace_vector<size_t, N>& order,
    std::array<RdCost, N> const& scores,
    size_t count
) NY_PRE(count <= order.size()) {
    std::ranges::partial_sort(
        order,
        order.begin() + static_cast<ptrdiff_t>(count),
        {},
        [&](size_t i) {
            return std::pair{scores[i], i};
        }
    );
    order.resize(count);
}

// The second pass starts in an earlier stage's order. Move each cheapest
// choice to the front of the remainder without reordering ties.
template<class T, size_t N, class Score>
void refine_order(std::inplace_vector<T, N>& choices, size_t count, Score score) NY_PRE(
    count <= choices.size()
) {
    auto first = choices.begin();
    for (size_t i = 0; i < count; ++i, ++first) {
        auto const best = std::ranges::min_element(first, choices.end(), {}, score);
        std::rotate(first, best, best + 1);
    }
}

// The coefficients a transform block of `size` codes (at most 32x32).
[[nodiscard]] inline size_t coded_coefficients(TxSize size) {
    return static_cast<size_t>(coded_tx_width(size)) * static_cast<size_t>(coded_tx_height(size));
}
} // namespace decision

struct ModeDecisionScratch::Buffers {
    // How the luma transform blocks of a block were coded, in coding order.
    struct LumaTx {
        // The transform each block was quantized with.
        std::array<TxChoice, max_tx_partition_blocks> types{};
        // The blocks whose levels came from the trellis rather than from plain rounding, one
        // bit per block: coding the block again runs only that quantizer.
        uint8_t trellis = 0;
        // TxTypes at the block's top left, which the chroma transforms of an inter block take
        // (spec compute_tx_type): the first block's primary type, DCT_DCT when it codes no
        // coefficient. Set again each time the blocks are coded.
        TxType first_coded = TxType::DctDct;
        uint16_t eob_sum = 0;
    };

    // use_refinemv of a compound (5.20.7.17). `Declined` is a NEAR_NEARMV block that reads the
    // flag as 1 and then takes a wedge (DecidedAgainstRefinemv): its vectors are not refined,
    // but it keeps the filter of a refined block.
    enum class RefineMv : uint8_t {
        Off,
        On,
        Declined,
    };

    // The inter decisions of a block: what inter_block_mode_info codes and the vectors it
    // gives (BlockMvs).
    struct InterChoice {
        // RefFrame, numbered as InterModeSyntax numbers them; [1] is NONE for one reference.
        std::array<int8_t, 2> refs{0, no_ref_frame};
        PredictionMode mode = PredictionMode::GlobalMv;
        // RefMvIdx in [0], or RefMvIdx0 and RefMvIdx1 for a mode with two (has_second_drl).
        std::array<uint8_t, 2> drl{};
        std::array<Mv, 2> mv{};
        // skip_mode: NEAR_NEARMV from the references skip_mode_frames gives, no residual.
        bool skip_mode = false;
        // CwpIdx: the weight of the first list's prediction in the average, of 16. CWP_EQUAL
        // unless the sequence has compound weights and the block is NEAR_NEARMV, which codes
        // one (cwp_idx), or skip mode, which takes its vector predictor's.
        int8_t cwp = cwp_equal;
        // WedgeIndex of a compound blended along a wedge (comp_group_idx 1 with
        // COMPOUND_WEDGE), -1 for the average; and wedge_sign.
        int8_t wedge = -1;
        bool wedge_sign = false;
        MvPrecision precision = MvPrecision::EighthPel; // capped by FrameMvPrecision
        bool use_amvd = false;
        uint8_t jmvd_scale_mode = 0;
        std::optional<InterIntraMode> intra = std::nullopt;
        int8_t intra_wedge = -1;
        InterpFilter filter = InterpFilter::EightTap;
        MotionMode motion = MotionMode::Simple;
        WarpModel model{};
        WarpDelta delta{};
        BawpChoice bawp = BawpChoice::Off;
        // Whether the decoder refines the vectors (use_refinemv). NEAR_NEARMV takes it from
        // its references and size; a compound with a new vector codes it.
        RefineMv refinemv = RefineMv::Off;

        // 5.20.7.6 also requires the sharp filter after a wedge declines refinement.
        [[nodiscard]] constexpr InterpFilter prediction_filter() const {
            return refinemv == RefineMv::Off ? filter : InterpFilter::EightTapSharp;
        }

        friend constexpr bool operator==(InterChoice const&, InterChoice const&) = default;
    };

    // What the syntax of a block reads of motion vector prediction for one reference or a
    // pair: find_mv_stack's stack for them and NewMvContext, and for a pair each reference's
    // own stack vectors, which NEAR_NEARMV and NEAR_NEWMV take (RefStack0Mvs, RefStack1Mvs).
    struct ReferencePrediction {
        MvStack stack;
        int new_mv_context = 0;
        WarpContext warp{};
        std::array<std::array<Mv, max_ref_mv_stack_size>, 2> list_mvs{};
        std::array<int, 2> list_counts{};
    };

    // An inter candidate of the block being searched, the prediction it was made with (an
    // index into `inter_predictions`), its prediction cost and the tool whose exact-stage
    // budget it counts against.
    struct InterCandidate {
        InterChoice choice;
        size_t prediction = 0;
        RdCost score = 0;
        InterTool tool = InterTool::Plain;
        uint16_t order = 0; // tie break, refreshed before each ranking pass
    };

    // One luma list prediction of the block being searched: reference, vector and filter.
    struct ListKey {
        Mv mv{};
        int8_t ref = 0;
        InterpFilter filter = InterpFilter::EightTap;

        friend constexpr bool operator==(ListKey const&, ListKey const&) = default;
    };

    // The decisions of one coded block. An inter block codes no luma or chroma mode (`luma`
    // and `uv` stay DC_PRED); a skipped one no transform partition or coefficients.
    struct LeafDecision {
        LumaMode luma{};
        UvPredictionMode uv = UvPredictionMode::Dc;
        // With UV_CFL_PRED.
        CflChoice cfl{};
        TxPartition tx_partition = TxPartition::None;
        LumaTx luma_tx{};
        PaletteChoice palette{};
        bool fsc = false;
        // The chroma transform blocks, U's then V's, whose levels came from the trellis.
        uint8_t chroma_trellis = 0;
        bool is_inter = false;
        bool skip = false; // skip_flag
        InterChoice inter{};
    };

    // A rectangle's best subtree: its partition, and its decisions when that is PARTITION_NONE.
    // `Invalid` marks a rectangle the search cannot code.
    struct CacheNode {
        PartitionType partition = PartitionType::Invalid;
        LeafDecision leaf;
    };

    // What coding a block changes besides the reconstruction, inside one superblock.
    struct BlockContext {
        // AboveMiSizes and LeftMiSizes of the superblock's columns and rows.
        std::array<BlockSize, decision::max_sb_mi> above_sizes{};
        std::array<BlockSize, decision::max_sb_mi> left_sizes{};
        std::array<Palette, decision::max_sb_mi> above_palettes{};
        std::array<Palette, decision::max_sb_mi> left_palettes{};
        // Coefficient context bytes per plane, in 4x4 units of the plane.
        std::array<std::array<uint8_t, decision::max_sb_mi>, 3> above_coefficients{};
        std::array<std::array<uint8_t, decision::max_sb_mi>, 3> left_coefficients{};
        // Two bytes per 4x4 unit including the border. Checkpoints copy both.
        std::array<decision::JointModeCell, decision::grid_cells> joint{};
        std::array<uint8_t, decision::grid_cells> flags{};
        // AVM is_mi_coded of the superblock, `decision::max_sb_mi` per row.
        std::array<uint8_t, size_t{decision::max_sb_mi} * decision::max_sb_mi> coded{};

        [[nodiscard]] bool has(size_t cell, decision::CellFlag flag) const {
            return (flags[cell] & std::to_underlying(flag)) != 0;
        }
    };

    // The motion record of a block whose top-left cell lies in a checkpoint's rectangle.
    struct SavedMotion {
        size_t cell = 0;
        MvRefBlock block;
    };

    // A copy of the reconstruction of some planes of a rectangle and of the context, on the
    // scratch stack.
    struct Checkpoint {
        size_t samples = 0;
        // Where the block's runs of the context start in `StateStack::context`.
        size_t context = 0;
        // In inter pictures, where the rectangle's motion units and records start.
        size_t units = 0;
        size_t motion = 0;
        // Whether the checkpoint holds the banks of recent vectors (`StateStack::banks`): a
        // checkpoint of every plane, in a picture that uses them. A block changes the banks
        // once, when it is finished, so a checkpoint of some planes never sees them change.
        bool banks = false;
        int planes_begin = 0;
        int planes_end = 0;
        BlockRect rect;
    };

    // A last in, first out run of values that are written before they are read, so growing
    // initializes nothing: a checkpoint copies its state straight in.
    template<typename T>
    class CopyStack {
      public:
        [[nodiscard]] size_t size() const {
            return size_;
        }

        void reserve(size_t capacity) {
            if (capacity > capacity_) {
                // NOLINTNEXTLINE(modernize-avoid-c-arrays): an array of a size known at run time.
                auto grown = std::make_unique_for_overwrite<T[]>(capacity);
                std::copy_n(values_.get(), size_, grown.get());
                values_ = std::move(grown);
                capacity_ = capacity;
            }
        }

        // `count` more values on top, for the caller to write.
        [[nodiscard]] std::span<T> push(size_t count) {
            if (size_ + count > capacity_) {
                reserve(std::max(size_ + count, 2 * capacity_));
            }
            std::span<T> const out{values_.get() + size_, count};
            size_ += count;
            return out;
        }

        // The values from `begin` to the top.
        [[nodiscard]] std::span<T const> from(size_t begin) const NY_PRE(begin <= size()) {
            return {values_.get() + begin, size_ - begin};
        }

        void resize_down(size_t size) NY_PRE(size <= this->size()) {
            size_ = size;
        }

      private:
        std::unique_ptr<T[]> values_; // NOLINT(modernize-avoid-c-arrays)
        size_t size_ = 0;
        size_t capacity_ = 0;
    };

    // Saved reconstruction areas with the block context of the time, last in first out.
    struct StateStack {
        std::vector<Checkpoint> checkpoints;
        CopyStack<Sample> samples;
        CopyStack<std::byte> context;
        CopyStack<MvRefUnit> units;
        std::vector<SavedMotion> motion;
        std::vector<MvBanks> banks;

        void clear() {
            checkpoints.clear();
            samples.resize_down(0);
            context.resize_down(0);
            units.resize_down(0);
            motion.clear();
            banks.clear();
        }
    };

    // Rates of syntax that depends only on a key, for one superblock: open addressing over a
    // fixed table, cleared by moving to the next stamp.
    class RateMemo {
      public:
        RateMemo()
            : slots_(capacity) {}

        void clear() {
            ++stamp_;
            if (stamp_ == 0) {
                std::ranges::fill(slots_, Slot{});
                stamp_ = 1;
            }
        }

        [[nodiscard]] Rate const* find(uint64_t key) const {
            size_t i = home(key);
            for (int probe = 0; probe < max_probes; ++probe, i = (i + 1) & (capacity - 1)) {
                Slot const& slot = slots_[i];
                if (slot.stamp != stamp_) {
                    return nullptr;
                }
                if (slot.key == key) {
                    return &slot.rate;
                }
            }
            return nullptr;
        }

        void insert(uint64_t key, Rate rate) {
            size_t i = home(key);
            for (int probe = 0; probe < max_probes; ++probe, i = (i + 1) & (capacity - 1)) {
                Slot& slot = slots_[i];
                if (slot.stamp != stamp_ || slot.key == key) {
                    slot = {.key = key, .stamp = stamp_, .rate = rate};
                    return;
                }
            }
            // A full neighbourhood: the home slot gives way (it stays valid, so lookups that
            // probe past it still find what follows).
            slots_[home(key)] = {.key = key, .stamp = stamp_, .rate = rate};
        }

      private:
        static constexpr size_t capacity = 4096;
        static constexpr int max_probes = 8;

        struct Slot {
            uint64_t key = 0;
            uint32_t stamp = 0;
            Rate rate;
        };

        [[nodiscard]] static size_t home(uint64_t key) {
            return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> 52U) & (capacity - 1);
        }

        std::vector<Slot> slots_;
        uint32_t stamp_ = 1;
    };

    Buffers(size_t side, ChromaFormat format)
        : tables(std::make_unique<CoeffRateTables>())
        , estimated(*tables)
        , frozen(std::make_unique<FrameContext>())
        , cache_slot(side * decision::max_sb_mi * block_size_count)
        , cache_stamp(cache_slot.size())
        , sums(side * decision::max_sb_mi)
        , type_coeffs(tx_type_count * decision::max_coded_coeffs)
        , rdoq(std::make_unique<RdoqWorkspace>())
        , inter(std::make_unique_for_overwrite<InterWorkspace>())
        , area_motion(size_t{max_motion_areas} * motion_square_count) {
        // A 256x256 root is saved twice. Each split at least halves the
        // area. A leaf (up to 128x128) has its own mode checkpoints, so
        // allow more levels of full-sized copies for the smaller roots.
        size_t const units = side * side;
        size_t const capacity = (side == decision::max_sb_mi ? 4 : 6) * units;
        for (StateStack* stack : {&saved, &best}) {
            stack->checkpoints.reserve(24);
            stack->samples.reserve(capacity * 16 * 3);
            stack->context.reserve(16 * sizeof(BlockContext));
            stack->units.reserve(capacity);
            stack->motion.reserve(capacity);
            stack->banks.reserve(24);
        }
        // Enumerating the distinct (position, size) pairs reachable by
        // every partition gives at most 9.5 per 4x4 unit in 4:4:4, 3.9 in
        // 4:2:2 and 1.71 in 4:2:0. Chroma sharing is excluded in search.
        size_t const subsampled = format == ChromaFormat::Yuv422 ? 4 : 2;
        size_t const per_unit = format == ChromaFormat::Yuv444 ? 10 : subsampled;
        nodes.reserve(per_unit * units);
        for (std::vector<Sample>& plane : inter_prediction) {
            plane.resize(decision::max_block_samples);
        }
        for (std::vector<InterPred>& list : compound_prediction) {
            list.resize(decision::max_block_samples);
        }
        // Every reference, every pair, the skip mode pair and TIP.
        inter_predictions.resize(refs_per_frame + max_compound_pairs + 2);
        list_predictions.resize(list_slots * list_slot_samples);
        joint_target.resize(list_slot_samples);
        wedge_mask.resize(list_slot_samples);
        wedge_prefix.resize(size_t{64} * 65);
    }

    [[nodiscard]] RateModel& rates(RateModelKind kind) {
        return kind == RateModelKind::Exact ? static_cast<RateModel&>(exact) : estimated;
    }

    // What the estimator (and the trellis quantizers) cost coefficients with, refreshed from
    // `frozen` when a superblock starts.
    std::unique_ptr<CoeffRateTables> tables;
    EstimatedRateModel estimated;
    ExactRateModel exact;
    RateMemo memo;
    // The rates of motion vector differences, by difference and precision.
    RateMemo mv_memo;
    SymbolCounter counter;
    // The entropy state the superblock's search reads.
    std::unique_ptr<FrameContext> frozen;
    BlockContext context;
    // The state each search level starts from, and the state of each level's best candidate
    // so far.
    StateStack saved;
    StateStack best;
    // The cache: a slot per (row, column, size) of the superblock, valid when its stamp is the
    // superblock's.
    std::vector<uint32_t> cache_slot;
    std::vector<uint32_t> cache_stamp;
    uint32_t stamp = 0;
    std::vector<CacheNode> nodes;
    // Per 4x4 luma unit of the superblock.
    std::vector<SampleSums> sums;

    // The chroma from luma state of the block whose chroma is being coded, which every alpha
    // shares: what spec 7.13.5 derives from the luma and the neighbours, and each plane's DC
    // base (the whole chroma block is one transform block).
    struct CflBlock {
        BlockRect rect;
        // Spec cflAllowed and is_mhccp_allowed: what the rest holds is filled only where they
        // allow it.
        bool cfl_allowed = false;
        bool mhccp_allowed = false;
        // The U and V transform blocks, and where spec 7.13.5 reads around them.
        std::array<TxBlockPlace, 2> places{};
        CflPlace place;
        CflNeighbours neighbours;
        // L - lumaAvg, `place.width` per row.
        std::array<int16_t, decision::max_tx_samples> ac{};
        // U and V.
        std::array<std::array<Sample, decision::max_tx_samples>, 2> dc{};
        std::array<int, 2> derived_alpha{};
        // `CflFeatures::fitted`.
        std::array<int8_t, 2> fitted{};
        // MHCCP: CflRef[0], then of U and V CflRef[plane] and each direction's parameters.
        MhccpReference mhccp;
        std::array<MhccpSamples, 2> mhccp_chroma{};
        std::array<std::array<MhccpParameters, mhccp_directions>, 2> mhccp_parameters{};
    };

    CflBlock cfl;

    // Each candidate shares the two predictions and primary transforms. Its inverse
    // rotation needs both dequantized blocks before either plane can be reconstructed.
    struct ChromaPlane {
        std::array<Sample, decision::max_tx_samples> prediction;
        std::array<Coeff, decision::max_coded_coeffs> primary;
        std::array<Coeff, decision::max_coded_coeffs> rotated;
        std::array<Coeff, decision::max_coded_coeffs> dequant;
        std::array<Coeff, decision::max_coded_coeffs> levels;
        std::array<Sample, decision::max_tx_samples> reconstruction;
        std::array<Coeff, decision::max_coded_coeffs> best_levels;
        std::array<Sample, decision::max_tx_samples> best_reconstruction;
    };

    std::array<ChromaPlane, 2> chroma_pair{};
    // One transform block's work.
    std::array<Sample, decision::max_tx_samples> prediction{};
    ColorMap color_map;
    std::array<Sample, decision::max_tx_samples> reconstruction{};
    std::array<Sample, decision::max_tx_samples> best_reconstruction{};
    std::array<Residual, decision::max_tx_samples> residual{};
    // The residual transformed with each type, a slot of `max_coded_coeffs` per type.
    std::vector<Coeff> type_coeffs;
    // One secondary transform's coefficients. Zero but for the positions the transform being
    // quantized wrote, which are cleared again after, so a block never rewrites it whole.
    std::array<Coeff, decision::max_coded_coeffs> secondary_coeffs{};
    std::unique_ptr<RdoqWorkspace> rdoq;
    // The sub-pixel prediction's buffers; filled before every read, so left uninitialized.
    std::unique_ptr<InterWorkspace> inter;
    std::array<Coeff, decision::max_coded_coeffs> qcoeff{};
    std::array<Coeff, decision::max_coded_coeffs> dqcoeff{};
    std::array<Coeff, decision::max_coded_coeffs> best_qcoeff{};

    // The luma transform blocks the superblock's search quantized, each with the levels that
    // its type search kept, for a later stage that quantizes the same residual the same way:
    // the stage that refines a mode rounds again what the plain stage rounded, and the final
    // pass quantizes the chosen blocks again. The levels, their cost and the reconstruction
    // follow from the key and the residual alone.
    struct QuantizedTxKey {
        int x = 0;
        int y = 0;
        TxSize size = TxSize::Tx4x4;
        BlockSize block_size = BlockSize::Block4x4;
        TxChoice choice;
        bool trellis : 1 = false;
        bool is_inter : 1 = false;
        // A rectangular intra transform can code IDTX with either scan.
        bool fsc_mode : 1 = false;
        PredictionMode intra_mode = PredictionMode::Dc;
        // The coefficient context bytes above and left, zero past the block.
        std::array<uint8_t, decision::max_tx_units> above{};
        std::array<uint8_t, decision::max_tx_units> left{};

        friend bool operator==(QuantizedTxKey const&, QuantizedTxKey const&) = default;
    };

    struct QuantizedTx {
        QuantizedTxKey key;
        RdCost cost = 0;
        // The rate in `cost`: the coefficients and the transform type syntax.
        Rate rate;
        int eob = 0;
        uint8_t context = 0;
        // Where the residual and reconstruction start in `quantized_residual` and
        // `quantized_reconstruction`, and the levels in `quantized_levels`.
        uint32_t samples = 0;
        uint32_t levels = 0;
        // The entry kept before it in the same bucket of `quantized_heads`, or -1.
        int32_t next = -1;
    };

    // The superblock (`stamp`) whose blocks the entries are: the rate tables are its own.
    uint32_t quantized_stamp = 0;
    std::vector<QuantizedTx> quantized_tx;
    std::vector<Residual> quantized_residual;
    std::vector<Sample> quantized_reconstruction;
    std::vector<Coeff> quantized_levels;
    // The last entry of each bucket of positions, or -1.
    std::array<int32_t, 256> quantized_heads{};
    // At most this many samples are kept; a block that does not fit empties the store first.
    // A 64x64 superblock at preset 12 keeps at most 65 000. A 128x128 one at preset 8 fills
    // it several times: kept whole (up to 5 MB) the store missed L1 9% more often and saved
    // no cycles; at this size (1.5 MB at most) the final pass finds fewer of its blocks but
    // the copies stay in cache.
    static constexpr size_t quantized_tx_samples = size_t{1} << 18U;
    // The inter prediction of the block being coded, per plane, its width per row.
    std::array<std::vector<Sample>, 3> inter_prediction;
    // A compound's prediction of each list (Preds) of one plane, before the average.
    std::array<std::vector<InterPred>, 2> compound_prediction;
    // Motion estimation's vectors for the superblock.
    SuperblockMotion motion;
    // Per 64x64 area of the superblock in raster order, motion estimation's best match for each
    // aligned square in it (`motion_square_slot`).
    std::vector<SquareMotion> area_motion;
    // What the policy's decision models work in (`DecisionPicture::learned`).
    LearnedScratch learned;
    // The inter search of one block: what each reference and pair it tries reads of motion
    // vector prediction (`SuperblockSearch::prediction_slots` of them), and its candidates.
    std::vector<ReferencePrediction> inter_predictions;
    // Per pair at most 11 plain modes, four wedges per mode, four weights
    // per NEAR_NEAR and six refinements. Even counting all 21 pairs takes
    // 1617 entries. Singles, skip, TIP and the remaining tools take under 200.
    std::inplace_vector<InterCandidate, 2048> inter_candidates;
    void sort_inter_candidates();
    // The luma list predictions (Preds[ list ], before the two are combined) of the block being
    // searched, by reference, vector and filter: the compound candidates of a block share
    // them (NEW_NEWMV, NEW_NEARMV and NEAR_NEWMV of a pair, every pair with the reference, and
    // every weight and mask on a pair), and the exact stage reads what the ranking predicted.
    // `list_slots` blocks of at most 64x64 samples, 256 KB a worker; a search with more
    // predictions than slots predicts the rest again each time (`compound_prediction`).
    static constexpr size_t list_slots = 16;
    static constexpr size_t list_slot_samples = size_t{64} * 64;
    std::inplace_vector<ListKey, list_slots> list_keys;
    std::vector<InterPred> list_predictions;
    // The source a compound's vector is searched against in joint refinement
    // (`search_joint_mv`), a block of at most 64x64 samples.
    std::vector<Sample> joint_target;
    // The wedge mask of the block being predicted, a block of at most 64x64 weights, and the
    // prefix sums of the rows of a pair's difference of errors that rank its wedges
    // (`add_wedge_candidates`): 64 rows of 65 sums. 4 KB and 17 KB a worker.
    std::vector<MaskWeight> wedge_mask;
    std::vector<int32_t> wedge_prefix;
    // RefineMvs of the block being predicted with use_refinemv: luma writes them, chroma and
    // the final pass read them. Made on a worker's first refined block, 197 KB.
    std::unique_ptr<RefinedMvs> refined_mvs;
};

namespace decision {

using LumaTx = ModeDecisionScratch::Buffers::LumaTx;
using LeafDecision = ModeDecisionScratch::Buffers::LeafDecision;
using InterChoice = ModeDecisionScratch::Buffers::InterChoice;
using RefineMv = ModeDecisionScratch::Buffers::RefineMv;
using SavedMotion = ModeDecisionScratch::Buffers::SavedMotion;
using CacheNode = ModeDecisionScratch::Buffers::CacheNode;
using BlockContext = ModeDecisionScratch::Buffers::BlockContext;
using CflBlock = ModeDecisionScratch::Buffers::CflBlock;
using Checkpoint = ModeDecisionScratch::Buffers::Checkpoint;
using StateStack = ModeDecisionScratch::Buffers::StateStack;

// The motion record decode_block stores for both the spatial grid and the vector bank.
[[nodiscard]] MvRefBlock motion_record(PartitionBlock const& block, LeafDecision const& leaf);

// The legal set's bits, for the log.
[[nodiscard]] inline uint16_t partition_bits(PartitionSet set) {
    uint16_t bits = 0;
    for (size_t p = 0; p < partition_type_count; ++p) {
        if (set.contains(static_cast<PartitionType>(p))) {
            bits = static_cast<uint16_t>(bits | (1U << p));
        }
    }
    return bits;
}

[[nodiscard]] inline LoggedFeatures logged(BlockFeatures const& block) {
    return {
        .source = block.luma,
        .left_joint_mode = block.left_joint_mode,
        .above_joint_mode = block.above_joint_mode,
        .left_size = block.left_size,
        .above_size = block.above_size,
    };
}

// The candidates of one decision point as the search evaluates them, and their log record.
class DecisionNote {
  public:
    DecisionNote(std::vector<DecisionRecord>* log, DecisionKey key, bool full_search)
        : log_(log) {
        if (log_ != nullptr) {
            index_ = log_->size();
            log_->push_back({.key = key, .full_search = full_search, .candidates = {}});
        }
    }

    void features(LoggedFeatures const& features) {
        if (log_ != nullptr) {
            record().features = features;
        }
    }

    // The candidates as `values`, with the hints of the policy's `answer`.
    template<typename Values, typename Answer>
    void candidates(Values const& values, Answer const& answer) {
        if (log_ == nullptr) {
            return;
        }
        DecisionRecord& r = record();
        r.exact_count = answer.exact_count;
        r.refine_count = answer.refine_count;
        r.early_exit = answer.early_exit;
        for (auto const value : values) {
            r.candidates.push_back({.value = value});
        }
    }

    // Cost of candidate `value`, appending it if the policy did not propose it.
    void prediction_cost(uint16_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).prediction_cost = cost;
        }
    }

    void plain_cost(uint16_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).plain_cost = cost;
        }
    }

    void cost(uint16_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).cost = cost;
        }
    }

    void chosen(uint16_t value) {
        if (log_ == nullptr) {
            return;
        }
        std::vector<LoggedCandidate>& all = record().candidates;
        auto const it = std::ranges::find(all, value, &LoggedCandidate::value);
        record().chosen = it == all.end() ? -1 : static_cast<int>(it - all.begin());
    }

  private:
    [[nodiscard]] DecisionRecord& record() {
        return (*log_)[index_];
    }

    [[nodiscard]] LoggedCandidate& find(uint16_t value) {
        std::vector<LoggedCandidate>& all = record().candidates;
        auto const it = std::ranges::find(all, value, &LoggedCandidate::value);
        if (it != all.end()) {
            return *it;
        }
        return all.emplace_back(LoggedCandidate{.value = value});
    }

    std::vector<DecisionRecord>* log_;
    size_t index_ = 0;
};

class SuperblockSearch {
  public:
    SuperblockSearch(
        SequenceControl const& sequence,
        PictureControl& picture,
        ModeDecisionScratch::Buffers& buffers,
        int sb_row,
        int sb_col
    );

    void run();

  private:
    // ---- Setup and hand-over between superblocks.

    [[nodiscard]] static uint16_t mi16(int value);

    [[nodiscard]] size_t row_slot(int sb_row) const;
    [[nodiscard]] size_t entropy_slot(int sb_row, bool start) const;

    [[nodiscard]] FrameContext& running();

    void load_entropy();

    void store_entropy();

    [[nodiscard]] int sb_mi() const;

    [[nodiscard]] int ss_x(int plane) const;

    [[nodiscard]] int ss_y(int plane) const;

    [[nodiscard]] size_t grid(int mi_row, int mi_col) const;

    void load_grid_cell(int mi_row, int mi_col);

    void load_context();

    void store_context();

    // Per 4x4 luma unit of the superblock inside the picture.
    void compute_sums();

    // ---- Features.

    [[nodiscard]] SourceStatistics statistics(PartitionBlock const& block) const;

    [[nodiscard]] static BlockSize neighbour_size(BlockSize size);

    [[nodiscard]] BlockFeatures block_features(PartitionBlock const& block) const;

    // ---- Decisions the configuration collects.

    void record(DecisionKey const& key, DecisionAnswer const& answer);

    // A note for the log; inert in the final pass, without a log, or where nothing is decided.
    [[nodiscard]] DecisionNote note(DecisionKey const& key, bool decides = true);

    [[nodiscard]] static DecisionKey key(
        DecisionKind kind,
        PartitionBlock const& block,
        uint16_t sub = 0
    );

    // ---- Checkpoints.

    void push_state(
        StateStack& stack,
        PartitionBlock const& block,
        int planes_begin,
        int planes_end
    );

    void restore_state(StateStack const& stack);

    static void pop_state(StateStack& stack);

    // Calls `visit` with each run of `context_` that coding a block inside `rect` can change,
    // as writable bytes, always in the same order: the partition and coefficient contexts over
    // its columns and rows (chroma rounded out to whole units) and its cells of the mode grids.
    // The runs together are at most `sizeof(BlockContext)` bytes.
    template<typename Visit>
    void for_each_context_run(BlockRect const& rect, Visit const& visit);

    // The rows of `rect` in `plane` that lie in the coded picture, as `visit(row)` sees them
    // top to bottom in the reconstruction.
    template<typename Visit>
    void for_each_sample_row(BlockRect const& rect, int plane, Visit const& visit);

    void push_checkpoint(PartitionBlock const& block, int planes_begin, int planes_end);

    void restore_checkpoint();

    void pop_checkpoint();

    // Where the best state of a decision is: nowhere yet, in place (the pictures and the
    // context hold it, nothing is copied), or copied to the top of the best stack. A state is
    // copied only when another candidate is about to overwrite it, so a decision whose last
    // candidate wins copies nothing.
    struct BestState {
        enum class Where : uint8_t {
            None,
            InPlace,
            Copied,
        };
        Where where = Where::None;
        // What `keep_best` named: the area and planes of the state.
        PartitionBlock block{};
        int planes_begin = 0;
        int planes_end = 0;

        [[nodiscard]] bool kept() const {
            return where != Where::None;
        }
    };

    // Makes the current state of `block` the best of a decision, in place of the one it held.
    void keep_best(BestState& best, PartitionBlock const& block, int planes_begin, int planes_end);

    // `restore_checkpoint` before another candidate of the decision is tried: copies the best
    // state first when it is the one in place.
    void restore_checkpoint(BestState& best);

    // Leaves the decision's best state in place and drops its copy.
    void take_best(BestState& best) NY_PRE(best.kept());

    // The samples of `rect` in `plane` that lie in the coded picture.
    [[nodiscard]] PlaneRect plane_area(BlockRect const& rect, int plane) const;

    // ---- Cache.

    [[nodiscard]] size_t cache_cell(PartitionBlock const& block) const;

    [[nodiscard]] CacheNode const* cached(PartitionBlock const& block) const;

    void cache(PartitionBlock const& block, CacheNode const& node);

    // ---- Rates: queried with the frozen state while searching; in the final pass also
    // committed to the row's state.

    [[nodiscard]] Rate partition_rate(PartitionSyntax const& syntax);

    // A palette reads the neighbouring colours and bypasses the mode memo.
    [[nodiscard]] Rate mode_info_estimate(IntraBlockSyntax const& syntax);

    [[nodiscard]] Rate mode_info_rate(IntraBlockSyntax const& syntax);

    [[nodiscard]] Rate tx_size_rate(BlockTxSyntax const& syntax);

    // The final pass's account of one query: the search's rate, the rate the row's state
    // committed, and the exact model's rate when the rates are reported.
    template<class ExactQuery>
    void account(Rate estimate, Rate committed, ExactQuery const& exact) {
        estimated_ += estimate;
        committed_ += committed;
        if (report_exact_) {
            exact_ += sequence_.decisions.rate_model == RateModelKind::Exact ? estimate : exact();
        }
    }

    [[nodiscard]] RdCost cost(Rate rate, int64_t sse) const;

    // ---- Syntax.

    [[nodiscard]] PartitionSyntax partition_syntax(
        PartitionBlock const& block,
        PartitionType partition
    ) const;

    [[nodiscard]] IntraBlockSyntax mode_syntax(
        PartitionBlock const& block,
        LumaMode luma,
        UvPredictionMode uv,
        bool with_chroma,
        CflChoice cfl = {}
    ) const;

    // The transform size syntax of the block being coded (an inter one when `inter_block_`).
    [[nodiscard]] BlockTxSyntax tx_syntax(BlockSize size, TxPartition partition) const;

    [[nodiscard]] TxTypeContext tx_type_context(TxSize size, LumaMode luma) const;

    // ---- Transform blocks.

    [[nodiscard]] IntraBlockContext intra_context(
        PartitionBlock const& block,
        TxBlockPlace const& place
    ) const;

    // Predicts the transform block into the prediction buffer and the residual buffer.
    // Returns the residual's sum of squares. `cfl_dc`: the DC base of chroma from luma;
    // chroma passes its mode and delta with the luma-only fields zero.
    int64_t predict(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        LumaMode mode,
        bool cfl_dc = false
    );

    // Source minus `prediction` of the transform block into the residual buffer. Returns its
    // sum of squares.
    int64_t residual_sse(TxBlockPlace const& place, ConstPlaneView prediction);

    // SATD of the residual buffer, a `width` x `height` block: 8x8 Hadamard transforms where
    // the block holds them, else the sum of absolute differences.
    [[nodiscard]] int64_t satd(int width, int height);

    struct TxOutcome {
        RdCost cost = infeasible_cost;
        // The transform that was quantized. With no coefficient left the syntax codes DCT_DCT,
        // but coding the block again must use this one: DCT_DCT may keep coefficients.
        TxChoice choice;
        int eob = 0;
        // Whether the levels came from the trellis.
        bool trellis = false;
        // The rate in `cost` (the coefficients and the transform type syntax), which the
        // committed block accounts for without costing the levels again.
        Rate rate;
    };

    // How `finish_tx_block` finds the levels of a type.
    enum class TxQuantizer : uint8_t {
        // Plain rounding ranks the types, then the trellis quantizes the best that coded
        // something again (when the search runs one: `quantizer_level_`).
        Search,
        // One quantizer alone: coding a decided block again.
        Rounding,
        Trellis,
    };

    // What `finish_tx_block` tries for one transform block.
    struct TxTypeSearch {
        // Luma: the transforms to try, in order, each secondary one after its primary type.
        // Chroma codes DCT_DCT.
        std::span<TxChoice const> types;
        // Stop after a type that codes nothing.
        EarlyExit early_exit = EarlyExit::None;
        TxQuantizer quantizer = TxQuantizer::Search;
        // With `Search`: how many of the rounded types the trellis quantizes again.
        uint8_t trellis_count = all_candidates;
        uint8_t refine_margin = no_margin;
        uint8_t ist_min_eob = all_candidates;
        // V: whether U coded a coefficient, a context of V's coefficient syntax.
        bool eob_u_nonzero = false;
        // A cost from which the block is not worth coding.
        RdCost bound = infeasible_cost;
        // The tx type decision's note (primary types) and the ist decision's (secondary
        // transforms, `ist_log_value`).
        DecisionNote* note = nullptr;
        DecisionNote* ist_note = nullptr;
    };

    // The coefficient context bytes above and left of a transform block.
    struct CoefficientContexts {
        std::span<uint8_t> above;
        std::span<uint8_t> left;
    };

    [[nodiscard]] CoefficientContexts coefficient_contexts(TxBlockPlace const& place);

    // Transforms the residual buffer with `type` into the type's slot of `type_coeffs`.
    std::span<Coeff const> transform(TxBlockPlace const& place, TxType type);

    // The secondary transform of `choice` of an intra luma block whose intraDir is
    // `intra_dir`, from its primary type's slot of `type_coeffs` into `secondary_coeffs`, and
    // the clearing of those positions once the levels are quantized.
    [[nodiscard]] SecondaryTxBlock secondary_block(
        TxBlockPlace const& place,
        TxChoice choice,
        PredictionMode intra_dir
    ) const;
    std::span<Coeff const> secondary_transform(
        TxBlockPlace const& place,
        SecondaryTxBlock const& block
    );
    void clear_secondary(TxBlockPlace const& place, SecondaryTxBlock const& block);

    // The coefficient syntax of the transform block quantized with `type`; its levels are
    // `qcoeff`.
    [[nodiscard]] CoeffBlock coeff_block(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxType type,
        TxTypeSearch const& search,
        CoefficientContexts const& neighbours
    ) const;

    // Quantizes `coeffs`, the residual transformed with `syntax.tx_type`, into `qcoeff` and
    // `dqcoeff` (the decoder's values): plain rounding, or the trellis. `known.rounding` is the
    // cost plain rounding returned for the same block, for a trellis that follows it: the
    // trellis then returns only that cost and leaves the buffers unspecified when rounding is
    // the cheapest (`RdoqChoice::Rounding`, rdoq.hpp). `known.facts` says whether that rounding
    // was the quantizer's last call (`RdoqFacts::InWorkspace`).
    RdoqResult quantize(
        TxBlockPlace const& place,
        std::span<Coeff const> coeffs,
        CoeffBlock const& syntax,
        CoeffRateContext const& rate_context,
        bool trellis,
        RdoqKnown const& known = {}
    );

    // What one quantization of a transform block costs.
    struct TxCandidate {
        RdCost cost = infeasible_cost;
        // The rate in `cost`: the coefficients and the transform type syntax.
        Rate rate;
        int eob = 0;
        uint8_t context = 0;
        // The quantizer's own cost of the levels (`RdoqResult::cost`); none for levels taken
        // from `Buffers::quantized_tx`.
        std::optional<int64_t> rounding;
    };

    // The transform type syntax of a luma block coded with `coded`; none for chroma.
    [[nodiscard]] static std::optional<TxTypeSyntax> tx_type_syntax(
        TxBlockPlace const& place,
        TxTypeContext const& type_context,
        TxChoice coded
    );

    // Costs the levels `levels` left in `qcoeff` and `dqcoeff` as the block's coefficients of
    // `type` (`syntax` their syntax): the rate of the coefficient and transform type syntax and
    // the SSE of the reconstruction. Infeasible when the transform type syntax cannot carry
    // them.
    TxCandidate evaluate_levels(
        TxBlockPlace const& place,
        CoeffBlock syntax,
        TxTypeContext const& type_context,
        RdoqResult const& levels,
        TxChoice choice
    );

    // Adds `dqcoeff`, inverse transformed with `choice` (the secondary transform first, whose
    // kernel set reads `intra_dir`), to the prediction in the reconstruction buffer; returns
    // its SSE against the source.
    int64_t reconstruct(
        TxBlockPlace const& place,
        TxChoice choice,
        int eob,
        PredictionMode intra_dir = PredictionMode::Dc
    );

    // Keeps the levels and reconstruction of the transform block just coded as the best.
    void keep_best_tx(TxBlockPlace const& place);

    // The luma transform blocks the search quantized (`Buffers::quantized_tx`): the key of
    // `place` quantized with `choice` (`trellis` or by rounding); the entry that holds it with
    // the residual now in the residual buffer, null if none; its levels and reconstruction put back
    // in the buffers that quantizing writes, and its cost; and keeping the best levels,
    // reconstruction and cost just chosen for a block.
    using QuantizedTxKey = ModeDecisionScratch::Buffers::QuantizedTxKey;
    using QuantizedTx = ModeDecisionScratch::Buffers::QuantizedTx;
    [[nodiscard]] QuantizedTxKey quantized_key(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxChoice choice,
        bool trellis,
        TxTypeContext const& type_context,
        CoefficientContexts const& neighbours
    ) const;
    [[nodiscard]] QuantizedTx const* find_quantized(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxChoice choice,
        bool trellis,
        TxTypeContext const& type_context,
        CoefficientContexts const& neighbours
    );
    TxCandidate take_quantized(TxBlockPlace const& place, QuantizedTx const& known);
    void keep_quantized(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxOutcome const& best,
        uint8_t context,
        TxTypeContext const& type_context,
        CoefficientContexts const& neighbours
    );

    // In the final pass: commits the rate of the levels `best` chose to the row's state.
    void commit_tx_rate(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxOutcome const& best,
        TxTypeSearch const& search,
        TxTypeContext const& type_context,
        CoefficientContexts const& neighbours
    );

    // The coefficients of `choice` for the residual buffer: its primary transform, which
    // `type_coeffs` keeps per type (`transformed` has a bit for each type done), then its
    // secondary transform, in `secondary`, which the caller clears after quantizing.
    std::span<Coeff const> choice_coefficients(
        TxBlockPlace const& place,
        TxChoice choice,
        PredictionMode intra_mode,
        uint32_t& transformed,
        std::optional<SecondaryTxBlock>& secondary
    );

    // Writes the best reconstruction and context bytes of the transform block, and in the final
    // pass its levels and type.
    void write_tx_block(TxBlockPlace const& place, TxOutcome const& best, uint8_t context);

    // What `finish_tx_block` carries from one transform it tries to the next.
    struct TxBlockSearch;
    // A transform the first pass of `finish_tx_block` could code.
    struct RoundedTx;

    // What trying one transform found. It is returned in two registers.
    struct TxTried {
        RdCost cost = infeasible_cost;
        int32_t eob = 0;
        // False where there was nothing new to cost: the levels code nothing and the empty
        // block was tried already (it costs the same whatever the transform), or the trellis
        // run again kept the rounded levels.
        bool costed = false;
    };

    // Quantizes `choice` for `tx` (with the trellis or by rounding; `again` is its entry of
    // the first pass on the second), costs the levels and keeps them when cheapest. An
    // infeasible cost when the syntax cannot carry them.
    TxTried try_tx_levels(TxBlockSearch& tx, TxChoice choice, bool trellis, RoundedTx const* again);
    // Offers the levels `candidate` costed to `tx`: they are the best when cheapest, and the
    // first pass (`first`) lists them for the second.
    TxTried offer_tx_levels(
        TxBlockSearch& tx,
        TxCandidate const& candidate,
        TxChoice choice,
        bool trellis,
        bool first,
        bool known
    );
    // The first pass over `choice`: rounding, or the one quantizer asked for. True to stop
    // trying transforms.
    bool first_tx_pass(TxBlockSearch& tx, TxChoice choice);

    // Transforms, quantizes and reconstructs the predicted transform block with each type of
    // `search.types` (luma) or DCT_DCT (chroma), keeps the cheapest, and writes its
    // reconstruction and context bytes. In a search each type is quantized by plain rounding;
    // the trellis then quantizes the best `search.trellis_count` of those that coded something
    // again, and a type keeps the cheaper of its two results, so the trellis never costs more
    // than rounding. Stops after a type that codes nothing when `search.early_exit` says so,
    // and at a cost of `search.bound` or more (then the block is not written).
    TxOutcome finish_tx_block(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        LumaMode luma,
        TxTypeSearch const& search
    );

    // ---- Luma.

    struct LumaOutcome {
        RdCost cost = infeasible_cost;
        LumaTx tx{};
        bool has_coefficients = false;
    };

    // Codes one luma transform block with the policy's primary types for `type_features`, then
    // the policy's secondary transforms on those that carry one; see `finish_tx_block`.
    TxOutcome search_tx_types(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        TxTypeFeatures const& type_features,
        RdCost bound
    );

    // Codes the luma transform blocks of `partition`: with `fixed` types and quantizers, or
    // searching the policy's types for each. Returns the sum of their costs, infeasible from
    // `bound` on.
    LumaOutcome code_luma_blocks(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        TxPartition partition,
        LumaTx const* fixed,
        RdCost bound
    );

    // The legal transform partitions of the block being coded, as bits.
    [[nodiscard]] uint16_t legal_tx_partitions(BlockSize size) const;

    struct LumaChoice {
        RdCost cost = infeasible_cost;
        LumaMode luma;
        TxPartition partition = TxPartition::None;
        LumaTx tx{};
        bool has_coefficients = false;
        PaletteChoice palette{};
        bool fsc = false;
    };

    [[nodiscard]] PaletteTokensSyntax palette_tokens(
        PartitionBlock const& block,
        PaletteChoice const& choice
    ) const;
    [[nodiscard]] ConstPlaneView palette_source(PartitionBlock const& block) const;
    [[nodiscard]] Rate map_rate(PaletteTokensSyntax const& tokens);
    void search_palette(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost bound,
        LumaChoice& best,
        BestState& saved
    );

    // Searches the transform partitions and types of one luma mode, from the state before the
    // block's luma; leaves the luma area in an unspecified state. Every result below `bound`
    // is kept on the best stack (see `keep_best`).
    LumaChoice search_luma_mode(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        Rate mode_rate,
        RdCost bound,
        BestState& saved
    );

    // ---- Chroma.

    // The chroma prediction of `uv` for a block whose luma mode is `luma` (AngleDeltaUV).
    [[nodiscard]] static std::pair<PredictionMode, int> chroma_prediction(
        UvPredictionMode uv,
        LumaMode luma
    );

    // Fills `buffers_.cfl` for the block, whose luma is coded with `luma` and whose chroma
    // neighbours are reconstructed.
    void prepare_cfl(PartitionBlock const& block, LumaMode luma);

    // The explicit and derived alphas of `prepare_cfl`.
    void prepare_cfl_alphas(PartitionBlock const& block);

    // Chroma from luma: the prediction of plane 1 or 2 of the block `prepare_cfl` prepared,
    // into the prediction buffer and the residual buffer. Returns the residual's sum of
    // squares.
    int64_t predict_cfl(TxBlockPlace const& place, CflChoice choice);

    [[nodiscard]] bool chroma_from_luma_allowed(PartitionBlock const& block, LumaMode luma) const;

    struct ChromaOutcome {
        RdCost cost = 0;
        bool has_coefficients = false;
        // As `LeafDecision::chroma_trellis`.
        uint8_t trellis = 0;
    };

    // What the chroma of a block is coded from: an intra block's mode and its chroma from luma
    // choice, and for an inter block the type its transform types follow (`LumaTx::first_coded`).
    struct ChromaCoding {
        UvPredictionMode uv = UvPredictionMode::Dc;
        CflChoice cfl{};
        TxType luma_type = TxType::DctDct;
    };

    // Where cross-chroma transforms are allowed, search colocated U and V pairs.
    struct ChromaPair;

    ChromaOutcome code_chroma_pairs(
        PartitionBlock const& block,
        LumaMode luma,
        ChromaCoding const& prediction,
        CctxContext const& context,
        RdCost bound
    );

    // Codes the chroma of the block with `uv`. Without cross-chroma transforms the
    // quantizers can be fixed on replay. Returns the cost, infeasible from `bound` on.
    ChromaOutcome code_chroma_blocks(
        PartitionBlock const& block,
        LumaMode luma,
        ChromaCoding chroma,
        RdCost bound,
        std::optional<uint8_t> fixed = std::nullopt
    );

    // ---- Blocks.

    // Records the block in the contexts every later block reads.
    void finish_block(PartitionBlock const& block, LeafDecision const& leaf);

    // Codes a block with known decisions. Returns its cost.
    RdCost code_block(PartitionBlock const& block, LeafDecision const& decided);

    // Stores a final block's decisions in the mode info the writer and later blocks read.
    void place_block(PartitionBlock const& block, LeafDecision const& leaf);

    // Codes an intra block with known decisions. Returns its cost.
    RdCost code_intra_block(PartitionBlock const& block, LeafDecision const& leaf);

    // The candidates of a luma mode decision the search refines.
    struct LumaShortlist {
        std::inplace_vector<LumaMode, luma_candidate_count> modes;
        // The mode info rate of each mode, with DC chroma and no chroma syntax.
        std::array<Rate, luma_candidate_count> rates{};
        // Indices into `modes`, in the order the search tries them.
        std::inplace_vector<size_t, luma_candidate_count> order;
    };

    // The policy's luma modes the syntax can code and their rates, ranked by the
    // prediction-cost stage when the policy keeps fewer than all.
    LumaShortlist luma_shortlist(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaModeCandidates const& answer,
        DecisionNote& note,
        bool allow_dip
    );

    // The plain-transform stage: codes each mode of `list.order` with one DCT_DCT transform of
    // the largest size, from the block's checkpoint, and keeps the answer's `refine_count`
    // cheapest of those within its `refine_margin` of the best (`inter_cost` counting as one).
    // Leaves the checkpoint's state.
    void plain_stage(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaShortlist& list,
        LumaModeCandidates const& answer,
        RdCost inter_cost,
        DecisionNote& note
    );

    // Searches the luma modes of a block; leaves its luma coded with the best. The result is
    // infeasible, and the luma as it was, when no mode costs less than `bound`, or when the
    // policy's `refine_margin` leaves none against `inter_cost`, the best inter candidate's exact
    // cost (infeasible when unknown).
    LumaChoice search_luma(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost inter_cost,
        RdCost bound
    );

    // The mrl decision: codes the block's best luma mode, which is directional, again with the
    // reference lines the policy gives, from the luma checkpoint, and updates `best` (and the
    // saved best luma) where one costs less.
    void search_mrl(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost bound,
        LumaChoice& best,
        BestState& saved
    );

    // The chroma from luma candidates the search codes.
    struct CflShortlist {
        std::inplace_vector<CflChoice, cfl_choice_count> choices;
        // What each adds to the luma-only mode info rate.
        std::array<Rate, cfl_choice_count> rates{};
        // Indices into `choices`, in the order the search tries them.
        std::inplace_vector<size_t, cfl_choice_count> order;
        // The prediction cost of the best, which ranks UV_CFL_PRED among the chroma modes.
        RdCost best_score = 0;
    };

    // The candidates of a chroma mode decision the search codes.
    struct ChromaShortlist {
        std::inplace_vector<UvPredictionMode, chroma_candidate_capacity> modes;
        // What each mode adds to the luma-only mode info rate (UV_CFL_PRED: its best choice).
        std::array<Rate, chroma_candidate_capacity> rates{};
        // Indices into `modes`, in the order the search tries them.
        std::inplace_vector<size_t, chroma_candidate_capacity> order;
        // With UV_CFL_PRED among `modes`.
        CflShortlist cfl;
    };

    // The policy's chroma from luma candidates the syntax can code, their rates, and their
    // order by the prediction-cost stage. `rank`: whether UV_CFL_PRED needs its best score.
    void cfl_shortlist(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        bool rank,
        CflShortlist& out,
        DecisionNote& note
    );

    // The prediction-cost stage of `list`: orders its choices by SATD cost and keeps the
    // first `exact`.
    void rank_cfl_choices(CflShortlist& list, size_t exact, DecisionNote& note);

    // The policy's chroma modes the syntax can code next to `luma` and their rates, ranked by the
    // prediction-cost stage when the policy keeps fewer than all.
    ChromaShortlist chroma_shortlist(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        ChromaModeCandidates const& answer,
        DecisionNote& note,
        DecisionNote& cfl_note
    );

    struct ChromaChoice {
        RdCost cost = infeasible_cost;
        UvPredictionMode uv = UvPredictionMode::Dc;
        CflChoice cfl{};
        bool has_coefficients = false;
        uint8_t trellis = 0;
    };

    // Searches the chroma modes of a block next to `luma`; leaves its chroma coded with the
    // best. The result is infeasible, and the chroma as it was, when no mode costs less than
    // `bound`.
    ChromaChoice search_chroma(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        RdCost bound
    );

    // A block's decisions, and whether they code any coefficient.
    struct LeafOutcome {
        LeafDecision leaf;
        bool has_coefficients = true;
    };

    // AV2 spec 5.20.3.1. The committed luma layout seeds a chroma tree.
    RdCost apply_sdp(PartitionBlock block, bool extended);
    RdCost sdp_chroma(PartitionBlock block);
    RdCost chroma_tree(PartitionBlock const& block, bool replay);
    void finish_chroma(PartitionBlock const& block, ChromaChoice const& choice);
    [[nodiscard]] bool follows_luma(PartitionBlock const& block) const;
    [[nodiscard]] bool intra_subtree(PartitionBlock const& block) const;
    RdCost sdp_luma(PartitionBlock const& block, LeafDecision leaf);

    RdCost search_large(PartitionBlock const& block, RdCost bound, LeafOutcome& out);
    RdCost code_large(PartitionBlock const& block, LeafOutcome& out);

    [[nodiscard]] IntrabcSyntax copy_syntax(PartitionBlock const& block, Mv mv) const;
    [[nodiscard]] Mv find_copy(PartitionBlock const& block) const;
    RdCost code_copy(PartitionBlock const& block, LeafDecision const& leaf);
    RdCost search_copy(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost bound,
        LeafOutcome& out
    );

    // Searches the modes of a block; leaves it coded with the best. In an inter picture with
    // `intra_after_inter` the inter candidates come first.
    RdCost search_leaf(PartitionBlock const& block, RdCost bound, LeafOutcome& out);

    // Searches the intra modes of a block (luma, then chroma next to the chosen luma); leaves
    // it coded with the best, or infeasible from `bound` on. `inter_cost`: the best inter
    // candidate's exact cost when the inter search ran first, infeasible otherwise.
    RdCost search_intra(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost inter_cost,
        RdCost bound,
        LeafOutcome& out
    );

    // ---- Inter blocks (decision_inter.cpp).

    using ReferencePrediction = ModeDecisionScratch::Buffers::ReferencePrediction;
    using InterCandidate = ModeDecisionScratch::Buffers::InterCandidate;

    // Where the block's predictions lie in `inter_predictions`: each reference's at its
    // position, followed by every compound pair, the skip mode pair and TIP.
    static constexpr size_t pair_predictions = refs_per_frame;
    static constexpr size_t skip_mode_prediction = refs_per_frame + max_compound_pairs;
    static constexpr size_t tip_prediction = skip_mode_prediction + 1;
    static constexpr size_t prediction_slots = tip_prediction + 1;

    // The block as motion vector prediction reads it. A skip mode block's stack takes temporal
    // candidates even when its pair names one reference twice.
    [[nodiscard]] MvPredBlock prediction_block(
        PartitionBlock const& block,
        std::array<int8_t, 2> refs,
        bool skip_mode
    ) const;

    [[nodiscard]] ReferencePrediction reference_prediction(
        PartitionBlock const& block,
        int ref
    ) const;

    // The prediction of the pair `refs` (a skip mode pair may name one reference twice), from
    // the predictions of each reference alone.
    [[nodiscard]] ReferencePrediction pair_prediction(
        PartitionBlock const& block,
        std::array<int8_t, 2> refs,
        ReferencePrediction const& first,
        ReferencePrediction const& second,
        bool skip_mode
    ) const;

    // The prediction `choice` reads where the block lies now: of its reference or pair.
    [[nodiscard]] ReferencePrediction choice_prediction(
        PartitionBlock const& block,
        InterChoice const& choice
    ) const;

    // The references of a skip mode block here (skip_mode_frames).
    [[nodiscard]] std::array<int8_t, 2> skip_mode_pair(PartitionBlock const& block) const;

    // NPos and NPosBuf of the block at (mi_row, mi_col) of `size`, from the decoded neighbours.
    [[nodiscard]] std::array<InterNeighbours, 2> inter_neighbours(
        int mi_row,
        int mi_col,
        BlockSize size
    ) const;

    // The inter frame mode info syntax of the block `intra` describes, as an intra block.
    [[nodiscard]] InterBlockSyntax inter_frame_syntax(IntraBlockSyntax const& intra) const;

    // The mode info syntax of an inter block: `choice` predicted with `prediction`.
    [[nodiscard]] InterBlockSyntax inter_block_syntax(
        PartitionBlock const& block,
        InterChoice const& choice,
        bool skip,
        ReferencePrediction const& prediction
    ) const;

    // The choice the syntax codes for `choice` with `prediction`: a predictor index past a
    // stack takes its last entry, the NEAR and GLOBAL lists take their vector, a NEW vector
    // off the precision's lattice around its predictor moves onto it, and one the syntax
    // cannot code as a difference turns the block into NEARMV (NEAR_NEARMV for a pair; a
    // single NEWMV also without a difference).
    [[nodiscard]] InterChoice codable_vectors(
        InterChoice choice,
        ReferencePrediction const& prediction
    ) const;
    [[nodiscard]] InterChoice codable_choice(
        InterChoice choice,
        ReferencePrediction const& prediction,
        BlockSize size
    ) const;

    [[nodiscard]] Rate inter_mode_info_rate(InterBlockSyntax const& syntax);

    // The luma prediction of the block from reference `ref` at `mv` in the compound form
    // (Preds[ list ]), from the block's list cache; predicted into a free slot of the cache,
    // or into `compound_prediction[list]` when none is left.
    [[nodiscard]] ConstInterPredView luma_list_prediction(
        PartitionBlock const& block,
        int8_t ref,
        Mv mv,
        InterpFilter filter,
        size_t list
    );

    // Predicts the first `planes` planes of the whole block with `choice` into
    // `inter_prediction`, as the decoder predicts it: the ranking, the exact stage and the
    // final pass all predict here, so a tool that changes the prediction (a weight, a mask,
    // decoder-side refinement) is applied in this one place.
    void predict_inter_block(PartitionBlock const& block, InterChoice const& choice, int planes);

    // The same for a compound with use_refinemv: the decoder's search of the two vectors
    // (`predict_refined_compound`), a tile of 16x16 luma samples at a time, then the plain
    // average. Leaves the refined vectors in `refined_mvs`.
    void predict_refined_block(PartitionBlock const& block, InterChoice const& choice, int planes);

    // Skip mode uses EIGHTTAP_SHARP. For a switchable filter, ordinary candidates
    // start with EIGHTTAP until choose_block_filters compares the alternatives.
    [[nodiscard]] InterpFilter block_filter(bool skip_mode) const {
        return skip_mode ? InterpFilter::EightTapSharp
                         : inter_->tools.interpolation_filter.value_or(InterpFilter::EightTap);
    }

    // The part of the block's prediction of `plane` inside the picture.
    [[nodiscard]] ConstPlaneView inter_prediction(PartitionBlock const& block, int plane) const;

    // SATD of the luma prediction against the source, over the block's part of the picture.
    [[nodiscard]] int64_t inter_luma_satd(PartitionBlock const& block) const;

    // Codes the predicted block as skipped: writes the prediction as the reconstruction and
    // clears the coefficient contexts (reset_block_context). Returns the SSE of every plane.
    int64_t code_inter_skip(PartitionBlock const& block);

    // The cost of a coded inter block and whether it codes a coefficient.
    struct InterOutcome {
        RdCost cost = infeasible_cost;
        bool has_coefficients = false;
    };

    // Codes the residual of the predicted block: luma with the policy's transform partitions
    // and types (or, when `fixed`, `leaf`'s), then chroma. Returns the cost with `mode_rate`,
    // infeasible from `bound` on; fills the transform decisions of `leaf`.
    InterOutcome code_inter_residual(
        PartitionBlock const& block,
        BlockFeatures const& features,
        Rate mode_rate,
        RdCost bound,
        LeafDecision& leaf,
        bool fixed
    );

    // Codes the block, its prediction in `inter_prediction`, as the inter block `leaf`: its
    // mode info, then skipped or with its residual. Returns the cost, infeasible from `bound`
    // on; else the block is finished.
    InterOutcome code_inter(
        PartitionBlock const& block,
        BlockFeatures const& features,
        ReferencePrediction const& prediction,
        LeafDecision& leaf,
        RdCost bound,
        bool fixed
    );

    // Motion estimation of the superblock in the references it searches (an inter picture).
    void estimate_motion();

    // Motion estimation's match for the block in reference `ref`, if it searched `ref`.
    [[nodiscard]] std::optional<MotionEstimate> motion_estimate(
        PartitionBlock const& block,
        int ref
    ) const;

    // What the policy reads of every reference of the picture for the block.
    [[nodiscard]] InterFeatures reference_features(
        PartitionBlock const& block,
        BlockFeatures const& features
    ) const;

    // Refines a NEWMV vector for reference `ref` around predictor `pred` from `centres`:
    // full-sample pattern search, then sub-sample search to the frame's precision.
    // The estimated rate of a codable vector difference. The frozen state costs a difference
    // the same for the whole superblock, and the searches of its blocks ask for the same few
    // again and again, so the rates are kept (`Buffers::mv_memo`).
    [[nodiscard]] Rate mv_difference_estimate(Mv diff, MvPrecision precision);

    [[nodiscard]] Mv search_new_mv(
        PartitionBlock const& block,
        int ref,
        Mv pred,
        std::span<FullpelMv const> centres
    );

    // Where a vector search starts and how far it steps: the whole-sample starts of the
    // pattern search and its steps, a sub-sample start besides the pattern's result, and the
    // weight of the vector's rate against the SAD (2 where the SAD counts the error twice).
    struct VectorSearch {
        std::span<FullpelMv const> starts;
        std::span<int const> steps;
        Mv subpel_start{};
        int rate_scale = 1;
    };

    // The vector of reference `ref` that predicts `target` best, coded around `pred`: a
    // full-sample pattern search, then a sub-sample search to the frame's precision.
    [[nodiscard]] Mv search_vector(
        SearchBlock const& target,
        int ref,
        Mv pred,
        VectorSearch const& search
    );

    // The vector of reference `ref` near `start`, coded around `pred`, whose prediction
    // averaged with `other` (the other reference's luma list prediction) predicts the block
    // best.
    [[nodiscard]] Mv search_joint_mv(
        PartitionBlock const& block,
        int ref,
        Mv start,
        Mv pred,
        ConstInterPredView other
    );

    // The two vectors of a compound, each searched in turn against the other's prediction,
    // `rounds` times or until neither moves; `mvs` are the starts, `preds` the predictors.
    [[nodiscard]] std::array<Mv, 2> search_joint_pair(
        PartitionBlock const& block,
        std::array<int8_t, 2> refs,
        std::array<Mv, 2> mvs,
        std::array<Mv, 2> const& preds,
        int rounds
    );

    // Adds `choice`, made with the prediction in slot `prediction`, to the block's candidates
    // in the form the syntax codes, unless that is there already.
    void add_inter_candidate(BlockSize size, InterChoice const& choice, size_t prediction);

    // Adds the single-reference candidates of `motion.reference`: NEARMV from the first
    // `predictors` entries of its stack, GLOBALMV, and NEWMV refined around each of those
    // entries from the policy's motion centres. Returns the NEWMV vector refined around the
    // first entry.
    Mv add_reference_candidates(PartitionBlock const& block, MotionFeatures motion, int predictors);

    // Adds the candidates of the pair in prediction slot `slot`: GLOBAL_GLOBALMV, NEAR_NEARMV
    // from the first `predictors` entries of each reference's stack, and with each
    // reference's refined NEWMV vector in `new_mvs`, NEW_NEWMV, NEAR_NEWMV and NEW_NEARMV.
    void add_compound_candidates(
        BlockSize size,
        std::array<int8_t, 2> refs,
        size_t slot,
        int predictors,
        std::array<Mv, 2> const& new_mvs
    );

    // The pairs of the block's references the policy has the search try, in the frame's
    // order and as the syntax codes them, each in its prediction slot.
    void search_compounds(
        PartitionBlock const& block,
        InterFeatures const& features,
        std::span<int const> chosen,
        int predictors,
        std::span<Mv const> new_mvs
    );

    // Keeps the `keep` candidates of least prediction cost (luma SATD and the mode info rate
    // of the residual form) within `margin` of the least, in that order, and of each tool at
    // most `plan`'s budget; all of them, unranked, when there are no more and no margin.
    void rank_inter_candidates(
        PartitionBlock const& block,
        uint8_t exact_count,
        uint8_t margin,
        InterToolPlan const& plan
    );

    // The prediction cost of a candidate: luma SATD and the mode info rate of its residual
    // form.
    [[nodiscard]] RdCost inter_prediction_cost(
        PartitionBlock const& block,
        InterCandidate const& candidate
    );

    // Joint refinement: searches the new vectors of the compound candidates nearest the best
    // (`candidates` in ascending order of prediction cost) again for the pair, each against
    // the other list's prediction, and puts the result in the candidate's place where its
    // prediction cost is less. True when a candidate changed (the order is then stale).
    [[nodiscard]] bool refine_joint_candidates(
        PartitionBlock const& block,
        InterToolPlan const& plan
    );

    // Adds, for the NEAR_NEARMV candidates nearest the best (`candidates` in ascending order
    // of prediction cost), the candidates with the other compound weights, each with its
    // prediction cost. The two list predictions are the pair's: a weight costs one average
    // and one SATD.
    [[nodiscard]] bool derive_warp(
        PartitionBlock const& block,
        InterChoice& choice,
        ReferencePrediction const& prediction
    ) const;
    [[nodiscard]] BawpBlock illumination_block(PartitionBlock const& block, Mv mv, int plane) const;
    [[nodiscard]] bool can_weight(PartitionBlock const& block, InterChoice const& choice) const;
    void add_bawp_candidates(PartitionBlock const& block);
    void add_warp_candidates(PartitionBlock const& block);
    void add_weighted_candidates(PartitionBlock const& block, InterToolPlan const& plan);

    // Adds, for the compound candidates nearest the best (`candidates` in ascending order of
    // prediction cost, `count` of them), the candidates blended along their most promising
    // wedges, each with its prediction cost. A wedge is estimated without its mask: the sum of
    // absolute errors of each sample from the list that has most of it, read from prefix sums
    // of the rows (`wedge_runs`), which gives all 68 wedges and both signs of a pair for about
    // the cost of one prediction.
    void add_wedge_candidates(PartitionBlock const& block, size_t count, InterToolPlan const& plan);
    void add_difference_candidates(
        PartitionBlock const& block,
        size_t count,
        InterToolPlan const& plan
    );
    void settle_differences(InterChoice& choice, ReferencePrediction const& prediction) const;
    void add_intra_blends(PartitionBlock const& block, size_t count);
    void blend_intra_prediction(
        PartitionBlock const& block,
        InterChoice const& choice,
        int plane,
        PlaneView dst
    );
    void predict_tip_block(PartitionBlock const& block, InterChoice const& choice, int planes);
    void choose_block_filters(PartitionBlock const& block);
    void add_precision_candidates(
        PartitionBlock const& block,
        size_t count,
        InterToolPlan const& plan
    );

    // Adds, for the compound candidates with a new vector nearest the best (`candidates` in
    // ascending order of prediction cost, `count` of them), the same candidates with
    // use_refinemv, each scored on the prediction the decoder's refinement gives.
    void add_refined_candidates(
        PartitionBlock const& block,
        size_t count,
        InterToolPlan const& plan
    );

    // The inter candidates of a block before or after its intra decision: the policy's
    // references, their NEARMV and GLOBALMV vectors and refined NEWMV vectors, ranked by
    // prediction cost; the best of them coded skipped and with the residual. Each below
    // min(`bound`, `best`) replaces `best` and `out` and is kept on the best stack (see
    // `keep_best`). Expects the leaf's checkpoint on top of the saved stack.
    void search_inter(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost bound,
        RdCost& best,
        LeafOutcome& out,
        BestState& saved
    );

    // The inter choice of a cached decision derived again for the block's neighbours: a cached
    // subtree coded again next to other neighbours may see other stacks (and another skip mode
    // pair). Returns the stacks the settled choice codes against.
    [[nodiscard]] ReferencePrediction settle_inter(
        PartitionBlock const& block,
        InterChoice& choice
    ) const;

    // Codes an inter block with its settled choice (`settle_inter`). Returns its cost; `leaf`
    // takes what coding settles (the chroma trellis).
    RdCost code_inter_block(
        PartitionBlock const& block,
        LeafDecision& leaf,
        ReferencePrediction const& prediction
    );

    // ---- Partitions.

    [[nodiscard]] bool inside(PartitionBlock const& block) const;

    [[nodiscard]] static bool own_chroma(ChromaState state);

    [[nodiscard]] PartitionBlock child(
        PartitionBlock const& block,
        PartitionType partition,
        size_t index
    ) const;

    // The partitions whose blocks the search can code: PARTITION_NONE for a coded block, any
    // other partition whose parts inside the picture each carry their own chroma.
    [[nodiscard]] PartitionSet legal_partitions(PartitionBlock const& block) const;

    // The partition search recurses over the partition tree, from a 256x256
    // superblock to 4x4 blocks. An explicit stack would carry every level's checkpoint, candidates
    // and best by hand.

    // Codes the cached subtree of `block` again. Returns its cost.
    RdCost apply(PartitionBlock const& block);

    // What a partition of a block must cost less than: `bound` in all, and its blocks before
    // the last `per_sample` for each of their samples.
    struct PartitionBounds {
        RdCost bound = infeasible_cost;
        RdCost per_sample = infeasible_cost;
    };

    // One partition of a block, from the block's checkpoint. Returns its cost, infeasible from
    // its bounds on; `leaf` describes PARTITION_NONE.
    RdCost try_partition(
        PartitionBlock const& block,
        PartitionType partition,
        int depth,
        int rect_depth,
        PartitionBounds const& bounds,
        LeafOutcome& leaf
    );

    // Fills `buffers_.area_motion` from motion estimation's result for the superblock.
    void gather_area_motion();

    // The squares of the 64x64 area holding `block` (`PartitionFeatures::motion`).
    [[nodiscard]] std::span<SquareMotion const> area_motion(PartitionBlock const& block) const;

    // Searches the partition tree of `block`; leaves it coded with the best. Returns its cost.
    [[nodiscard]] bool stop_after_none(
        PartitionBlock const& block,
        PartitionFeatures const& features,
        LeafOutcome const& leaf,
        RdCost total
    ) const;
    RdCost search(PartitionBlock const& block, int depth, int rect_depth);

    SequenceControl const& sequence_;
    PictureControl& picture_;
    CodingState& coding_;
    ModeDecisionScratch::Buffers& buffers_;
    BlockContext& context_;
    SuperblockState& superblock_;
    int sb_row_;
    int sb_col_;
    int sb_index_;
    TileRect const& tile_rect_;
    TileMiBounds tile_;
    PartitionPicture partition_picture_;
    PartitionBlock root_;
    int planes_;
    bool full_search_;
    CandidatePolicy const& policy_;
    RateModel& rates_;
    DecisionPicture decision_picture_;
    IntraFrameTools tools_;
    // The inter values of an inter picture, null in an intra one, and the mode info grid as
    // motion vector prediction reads it.
    InterFrame const* inter_ = nullptr;
    MvRefGrid motion_grid_;
    // Both banks follow the decode order. When neither is in use, the stacks
    // read a shared empty state and there is nothing to checkpoint.
    MvBanks* banks_ = nullptr;

    [[nodiscard]] MvBanks const& motion_banks() const {
        static constexpr MvBanks empty{};
        return banks_ != nullptr ? *banks_ : empty;
    }

    // Whether the block being coded is an inter block: its prediction is `inter_prediction`
    // and its transforms use the inter sets and contexts.
    bool inter_block_ = false;
    Palette active_palette_{};
    bool fsc_ = false;
    // The superblock's quantizer (Codec/delta_q.hpp) and lambda.
    SuperblockQuantizer const& quantizer_;
    int64_t rdmult_ = 1;
    int64_t satd_multiplier_ = 1;
    // The motion search's sqrt(lambda), in 1/256 (`LambdaFactors::motion`).
    int64_t motion_multiplier_ = 1;
    // The trellis: 0 off, 1 the block search, 2 fast, 3 full
    // (`PictureFeatures::quantizer_level`), its options
    // without and with TCQ, and its multiplier (`rdoq_multiplier`) for luma and for chroma.
    uint8_t quantizer_level_ = 0;
    RdoqOptions rdoq_options_;
    RdoqOptions tcq_options_;
    std::array<int64_t, 2> trellis_rdmult_{1, 1};
    CoeffCodingFlags coeff_flags_;
    std::vector<DecisionRecord>* log_ = nullptr;
    std::vector<DecisionEntry>* answers_ = nullptr;
    // The final pass: code the chosen tree, record it and commit its symbols.
    bool final_ = false;
    // Whether `buffers_.area_motion` holds the superblock's motion estimation.
    bool has_area_motion_ = false;
    // Whether the final pass also measures the chosen tree with the exact model.
    bool report_exact_ = false;
    Rate estimated_;
    Rate committed_;
    Rate exact_;
};

} // namespace decision

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
