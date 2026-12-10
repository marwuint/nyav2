#include "Codec/mode_decision.hpp"

#include "Codec/block_walk.hpp"
#include "Codec/candidate_policy.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/intra_coder.hpp"
#include "Codec/loop_filter.hpp"
#include "Codec/rate_model.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/tx_writer.hpp"
#include "Intra/intra_block.hpp"
#include "Quant/quantize.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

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
// way (one transform type: the sequence codes chroma with DCT_DCT only).
//
// Rates. Every rate is the real writers' bit count with the entropy state the superblock
// starts from (`ExactRateModel`), frozen for the whole search. Once the superblock is decided,
// a final pass codes the chosen tree again with the real writers on the state of the superblock
// row, which adapts symbol by symbol as the tile writer's does, and that state is what the
// next superblock of the row starts from. A row starts from the state its row above had after
// its second superblock (the first superblock of a tile row from the default state), which the
// wavefront order has finished whatever the thread count.
//
// State. Coding a block changes the reconstruction, the partition and coefficient contexts at
// its edges, the mode of each 4x4 unit (read by the luma mode contexts and the edge filter)
// and which 4x4 units are decoded (read by the intra edge availability). All of it lives in a
// superblock-sized `BlockContext` plus the reconstruction; a checkpoint copies the context and
// the reconstruction of the block's area, and restoring it puts both back byte for byte.

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

// Intra pictures use superblocks of at most 128x128.
constexpr int max_sb_mi = 32;
// Mode grids carry a border row above and a border column left of the superblock.
constexpr int grid_stride = max_sb_mi + 1;
constexpr size_t grid_cells = size_t{grid_stride} * grid_stride;
constexpr size_t max_tx_samples = size_t{64} * 64;
// Coded coefficients of the largest transform: a 64 sample side codes 32.
constexpr size_t max_coded_coeffs = size_t{32} * 32;
constexpr size_t cache_cells = size_t{max_sb_mi} * max_sb_mi * block_size_count;

FullPolicy const full_policy{};

[[nodiscard]] bool is_smooth(PredictionMode mode) {
    return mode == PredictionMode::Smooth || mode == PredictionMode::SmoothV
           || mode == PredictionMode::SmoothH;
}

[[nodiscard]] bool is_smooth(UvPredictionMode mode) {
    return mode == UvPredictionMode::Smooth || mode == UvPredictionMode::SmoothV
           || mode == UvPredictionMode::SmoothH;
}

[[nodiscard]] uint64_t mix(uint64_t x) {
    // splitmix64's finalizer.
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// How many of `available` candidates a stage keeps when the policy asks for `count`: at least
// one, so a policy cannot leave a decision without a candidate.
[[nodiscard]] size_t stage_size(uint8_t count, size_t available) {
    return std::min<size_t>(std::max<size_t>(count, 1), available);
}

// The coefficients a transform block of `size` codes (at most 32x32).
[[nodiscard]] size_t coded_coefficients(TxSize size) {
    return static_cast<size_t>(coded_tx_width(size)) * static_cast<size_t>(coded_tx_height(size));
}

} // namespace

struct ModeDecisionScratch::Buffers {
    // The decisions of one coded block.
    struct LeafDecision {
        LumaMode luma;
        UvPredictionMode uv = UvPredictionMode::Dc;
        TxPartition tx_partition = TxPartition::None;
        // The type of each luma transform block in coding order; DCT_DCT where it has no
        // coefficients.
        std::array<TxType, max_tx_partition_blocks> tx_types{};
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
        std::array<BlockSize, max_sb_mi> above_sizes{};
        std::array<BlockSize, max_sb_mi> left_sizes{};
        // Coefficient context bytes per plane, in 4x4 units of the plane.
        std::array<std::array<uint8_t, max_sb_mi>, 3> above_coefficients{};
        std::array<std::array<uint8_t, max_sb_mi>, 3> left_coefficients{};
        // Per 4x4 unit, with the border: IntraJointMode, and whether YMode and UVMode are smooth.
        std::array<uint8_t, grid_cells> joint{};
        std::array<uint8_t, grid_cells> y_smooth{};
        std::array<uint8_t, grid_cells> uv_smooth{};
        // AVM is_mi_coded of the superblock, `max_sb_mi` per row.
        std::array<uint8_t, size_t{max_sb_mi} * max_sb_mi> coded{};
    };

    // A copy of the reconstruction of some planes of a rectangle and of the context, on the
    // scratch stack.
    struct Checkpoint {
        size_t samples = 0;
        int planes_begin = 0;
        int planes_end = 0;
        BlockRect rect;
    };

    // Saved reconstruction areas with the block context of the time, last in first out.
    struct StateStack {
        std::vector<Checkpoint> checkpoints;
        std::vector<Sample> samples;
        std::vector<BlockContext> contexts;

        void clear() {
            checkpoints.clear();
            samples.clear();
            contexts.clear();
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

        [[nodiscard]] ExactRate const* find(uint64_t key) const {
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

        void insert(uint64_t key, ExactRate rate) {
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
            ExactRate rate;
        };

        [[nodiscard]] static size_t home(uint64_t key) {
            return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> 52U) & (capacity - 1);
        }

        std::vector<Slot> slots_;
        uint32_t stamp_ = 1;
    };

    Buffers()
        : frozen(std::make_unique<FrameContext>())
        , cache_slot(cache_cells)
        , cache_stamp(cache_cells)
        , sums(size_t{max_sb_mi} * max_sb_mi) {
        // Enough for the deepest partition path without growing: every level saves at most
        // the superblock's area of each plane, and the stack holds a few levels per depth.
        for (StateStack* stack : {&saved, &best}) {
            stack->samples.reserve(size_t{16} * 128 * 128 * 3);
            stack->contexts.reserve(64);
        }
        nodes.reserve(4096);
    }

    ExactRateModel rates;
    RateMemo memo;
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
    // One transform block's work.
    std::array<Sample, max_tx_samples> prediction{};
    std::array<Sample, max_tx_samples> reconstruction{};
    std::array<Sample, max_tx_samples> best_reconstruction{};
    std::array<Residual, max_tx_samples> residual{};
    std::array<Coeff, max_coded_coeffs> coeffs{};
    std::array<Coeff, max_coded_coeffs> qcoeff{};
    std::array<Coeff, max_coded_coeffs> dqcoeff{};
    std::array<Coeff, max_coded_coeffs> best_qcoeff{};
};

ModeDecisionScratch::ModeDecisionScratch()
    : buffers_(std::make_unique<Buffers>()) {}

ModeDecisionScratch::ModeDecisionScratch(ModeDecisionScratch&&) noexcept = default;
ModeDecisionScratch& ModeDecisionScratch::operator=(ModeDecisionScratch&&) noexcept = default;
ModeDecisionScratch::~ModeDecisionScratch() = default;

namespace {

using LeafDecision = ModeDecisionScratch::Buffers::LeafDecision;
using CacheNode = ModeDecisionScratch::Buffers::CacheNode;
using BlockContext = ModeDecisionScratch::Buffers::BlockContext;
using Checkpoint = ModeDecisionScratch::Buffers::Checkpoint;
using StateStack = ModeDecisionScratch::Buffers::StateStack;

// The legal set's bits, for the log.
[[nodiscard]] uint16_t partition_bits(PartitionSet set) {
    uint16_t bits = 0;
    for (size_t p = 0; p < partition_type_count; ++p) {
        if (set.contains(static_cast<PartitionType>(p))) {
            bits = static_cast<uint16_t>(bits | (1U << p));
        }
    }
    return bits;
}

[[nodiscard]] LoggedFeatures logged(BlockFeatures const& block) {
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
    template<typename Answer>
    void candidates(std::span<uint8_t const> values, Answer const& answer) {
        if (log_ == nullptr) {
            return;
        }
        DecisionRecord& r = record();
        r.exact_count = answer.exact_count;
        r.refine_count = answer.refine_count;
        r.early_exit = answer.early_exit;
        for (uint8_t const value : values) {
            r.candidates.push_back({.value = value});
        }
    }

    // Cost of candidate `value`, appending it if the policy did not propose it.
    void prediction_cost(uint8_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).prediction_cost = cost;
        }
    }

    void plain_cost(uint8_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).plain_cost = cost;
        }
    }

    void cost(uint8_t value, RdCost cost) {
        if (log_ != nullptr) {
            find(value).cost = cost;
        }
    }

    void chosen(uint8_t value) {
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

    [[nodiscard]] LoggedCandidate& find(uint8_t value) {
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
    )
        : sequence_(sequence)
        , picture_(picture)
        , coding_(*picture.coding)
        , buffers_(buffers)
        , context_(buffers.context)
        , superblock_(
              coding_.superblocks[static_cast<size_t>(sequence.superblock_index(sb_row, sb_col))]
          )
        , sb_row_(sb_row)
        , sb_col_(sb_col)
        , sb_index_(sequence.superblock_index(sb_row, sb_col))
        , tile_rect_(tile_of(sequence, sb_row, sb_col))
        , tile_(tile_mi_bounds(sequence, tile_rect_))
        , partition_picture_(partition_picture(sequence))
        , root_(superblock_root(sequence, picture.is_intra(), sb_row, sb_col))
        , planes_(plane_count(sequence.format))
        , full_search_(full_search_sampled(sequence.decisions, picture.display_order, sb_index_))
        , policy_(full_search_ ? full_policy : *sequence.policy) {
        // The scratch buffers hold a superblock of at most `max_sb_mi`.
        NY_ASSERT(sequence.superblock_size_mi <= max_sb_mi);
        decision_picture_ = {
            .speed = picture.features,
            .map = picture.decision_map,
            .qindex = picture.qindex,
            .bit_depth = sequence.bit_depth,
            .format = sequence.format,
            .mi_rows = sequence.mi_rows,
            .mi_cols = sequence.mi_cols,
        };
        tools_ = {
            .sb_size = sequence.superblock_size,
            .bit_depth = sequence.bit_depth,
            .monochrome = sequence.format == ChromaFormat::Yuv400,
            .ss_x = subsampling_x(sequence.format),
            .ss_y = subsampling_y(sequence.format),
        };
        auto const index = static_cast<size_t>(sb_index_);
        if (!picture.decision_log.empty()) {
            log_ = &picture.decision_log[index];
        }
        if (!picture.recorded_answers.empty()) {
            answers_ = &picture.recorded_answers[index];
        }
    }

    void run() {
        load_entropy();
        load_context();
        compute_sums();
        ++buffers_.stamp;
        buffers_.nodes.clear();
        buffers_.saved.clear();
        buffers_.best.clear();

        SuperblockFeatures const sb_features{
            .picture = &decision_picture_,
            .sb_row = sb_row_,
            .sb_col = sb_col_,
            .rect = {.mi_row = root_.mi_row, .mi_col = root_.mi_col, .size = root_.size},
            .luma = statistics(root_),
        };
        SuperblockPrior const prior = policy_.superblock(sb_features);
        record(
            {
                .kind = DecisionKind::Superblock,
                .size = root_.size,
                .mi_row = mi16(root_.mi_row),
                .mi_col = mi16(root_.mi_col),
            },
            to_answer(prior)
        );
        rdmult_ = scaled_rd_multiplier(
            picture_.rdmult,
            prior.lambda_scale_q4 == 0 ? 16 : prior.lambda_scale_q4
        );
        satd_multiplier_ = satd_multiplier_q8(rdmult_);

        // The whole superblock, so the final pass starts from the state the search started
        // from.
        push_checkpoint(root_, 0, planes_);
        // Read only by the contract checks.
        [[maybe_unused]] RdCost const cost = search(root_, 0, 0);
        NY_ASSERT(cost < infeasible_cost);

        restore_checkpoint();
        pop_checkpoint();
        final_ = true;
        superblock_.partitions.clear();
        superblock_.coefficients.clear();
        superblock_.tx_types.clear();
        RdCost const applied = apply(root_);
        NY_ASSERT(applied == cost);
        superblock_.cost = applied;
        superblock_.estimated_rate = estimated_;
        superblock_.committed_rate = committed_;
        store_context();
        store_entropy();
    }

  private:
    // ---- Setup and hand-over between superblocks.

    [[nodiscard]] static uint16_t mi16(int value) {
        return static_cast<uint16_t>(value);
    }

    [[nodiscard]] size_t entropy_slot(int sb_row, bool start) const {
        size_t const columns = tile_column_count(sequence_);
        size_t const column = tile_column(sequence_, tile_rect_);
        return (2 * ((static_cast<size_t>(sb_row) * columns) + column)) + (start ? 1 : 0);
    }

    [[nodiscard]] FrameContext& running() {
        return coding_.decisions.entropy[entropy_slot(sb_row_, false)];
    }

    void load_entropy() {
        if (sb_col_ == tile_rect_.sb_col_begin) {
            if (sb_row_ == tile_rect_.sb_row_begin) {
                running() = *coding_.initial_cdfs;
            } else {
                running() = coding_.decisions.entropy[entropy_slot(sb_row_, true)];
            }
        }
        *buffers_.frozen = running();
        buffers_.rates.set_context(*buffers_.frozen);
        buffers_.memo.clear();
    }

    void store_entropy() {
        int const seed_col = std::min(tile_rect_.sb_col_begin + 1, tile_rect_.sb_col_end - 1);
        if (sb_col_ == seed_col && sb_row_ + 1 < tile_rect_.sb_row_end) {
            coding_.decisions.entropy[entropy_slot(sb_row_ + 1, true)] = running();
        }
    }

    [[nodiscard]] int sb_mi() const {
        return sequence_.superblock_size_mi;
    }

    [[nodiscard]] int ss_x(int plane) const {
        return plane == 0 ? 0 : subsampling_x(sequence_.format);
    }

    [[nodiscard]] int ss_y(int plane) const {
        return plane == 0 ? 0 : subsampling_y(sequence_.format);
    }

    [[nodiscard]] size_t grid(int mi_row, int mi_col) const {
        return (static_cast<size_t>(mi_row - root_.mi_row + 1) * grid_stride)
               + static_cast<size_t>(mi_col - root_.mi_col + 1);
    }

    void load_grid_cell(int mi_row, int mi_col) {
        size_t const cell = grid(mi_row, mi_col);
        context_.joint[cell] = static_cast<uint8_t>(luma_joint_mode(PredictionMode::Dc, 0));
        context_.y_smooth[cell] = 0;
        context_.uv_smooth[cell] = 0;
        if (!tile_.contains(mi_row, mi_col)) {
            return;
        }
        BlockModeInfo const* const info = coding_.mode_info.find(PlaneGroup::Luma, mi_row, mi_col);
        NY_ASSERT(info != nullptr);
        auto const mode = static_cast<PredictionMode>(info->mode);
        context_.joint[cell] = static_cast<uint8_t>(luma_joint_mode(mode, info->angle_delta));
        context_.y_smooth[cell] = is_smooth(mode) ? 1 : 0;
        context_.uv_smooth[cell] = is_smooth(static_cast<UvPredictionMode>(info->uv_mode)) ? 1 : 0;
    }

    void load_context() {
        DecisionContexts const& saved = coding_.decisions;
        bool const top = sb_row_ == tile_rect_.sb_row_begin;
        bool const left = sb_col_ == tile_rect_.sb_col_begin;
        auto const col0 = static_cast<size_t>(root_.mi_col);
        size_t const row0 = static_cast<size_t>(sb_row_) * static_cast<size_t>(sb_mi());
        for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
            context_.above_sizes[i] = top ? cleared_partition_context : saved.above_sizes[col0 + i];
            context_.left_sizes[i] = left ? cleared_partition_context : saved.left_sizes[row0 + i];
        }
        for (int plane = 0; plane < planes_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            size_t const x0 = col0 >> static_cast<unsigned>(ss_x(plane));
            for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
                context_.above_coefficients[p][i] =
                    top || x0 + i >= saved.above_coefficients[p].size()
                        ? uint8_t{0}
                        : saved.above_coefficients[p][x0 + i];
                context_.left_coefficients[p][i] =
                    left ? uint8_t{0} : saved.left_coefficients[p][row0 + i];
            }
        }
        std::ranges::fill(context_.joint, uint8_t{0});
        std::ranges::fill(context_.y_smooth, uint8_t{0});
        std::ranges::fill(context_.uv_smooth, uint8_t{0});
        std::ranges::fill(context_.coded, uint8_t{0});
        for (int c = -1; c < sb_mi(); ++c) {
            load_grid_cell(root_.mi_row - 1, root_.mi_col + c);
        }
        for (int r = 0; r < sb_mi(); ++r) {
            load_grid_cell(root_.mi_row + r, root_.mi_col - 1);
        }
    }

    void store_context() {
        DecisionContexts& saved = coding_.decisions;
        auto const col0 = static_cast<size_t>(root_.mi_col);
        size_t const row0 = static_cast<size_t>(sb_row_) * static_cast<size_t>(sb_mi());
        for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
            saved.above_sizes[col0 + i] = context_.above_sizes[i];
            saved.left_sizes[row0 + i] = context_.left_sizes[i];
        }
        for (int plane = 0; plane < planes_; ++plane) {
            auto const p = static_cast<size_t>(plane);
            size_t const x0 = col0 >> static_cast<unsigned>(ss_x(plane));
            size_t const count = static_cast<size_t>(sb_mi()) >> static_cast<unsigned>(ss_x(plane));
            for (size_t i = 0; i < count && x0 + i < saved.above_coefficients[p].size(); ++i) {
                saved.above_coefficients[p][x0 + i] = context_.above_coefficients[p][i];
            }
            for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
                saved.left_coefficients[p][row0 + i] = context_.left_coefficients[p][i];
            }
        }
    }

    // Per 4x4 luma unit of the superblock inside the picture.
    void compute_sums() {
        ConstPlaneView const luma = std::as_const(picture_.source).coded_plane(0);
        for (int r = 0; r < sb_mi(); ++r) {
            for (int c = 0; c < sb_mi(); ++c) {
                int const mi_row = root_.mi_row + r;
                int const mi_col = root_.mi_col + c;
                SampleSums& sums =
                    buffers_.sums[(static_cast<size_t>(r) * max_sb_mi) + static_cast<size_t>(c)];
                sums = mi_row < sequence_.mi_rows && mi_col < sequence_.mi_cols
                           ? sample_sums(luma, mi_col * 4, mi_row * 4, 4, 4)
                           : SampleSums{};
            }
        }
    }

    // ---- Features.

    [[nodiscard]] SourceStatistics statistics(PartitionBlock const& block) const {
        int const row_end = std::min(block.mi_row + block_height_mi(block.size), sequence_.mi_rows);
        int const col_end = std::min(block.mi_col + block_width_mi(block.size), sequence_.mi_cols);
        SampleSums sums;
        int count = 0;
        for (int r = block.mi_row; r < row_end; ++r) {
            for (int c = block.mi_col; c < col_end; ++c) {
                sums += buffers_.sums
                            [(static_cast<size_t>(r - root_.mi_row) * max_sb_mi)
                             + static_cast<size_t>(c - root_.mi_col)];
                count += 16;
            }
        }
        return source_statistics(sums, std::max(count, 1));
    }

    [[nodiscard]] static BlockSize neighbour_size(BlockSize size) {
        return size == cleared_partition_context ? BlockSize::Invalid : size;
    }

    [[nodiscard]] BlockFeatures block_features(PartitionBlock const& block) const {
        int const w = block_width_mi(block.size);
        int const h = block_height_mi(block.size);
        int const last_row = std::min(block.mi_row + h, root_.mi_row + sb_mi()) - 1;
        BlockFeatures features{
            .picture = &decision_picture_,
            .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
            .luma = statistics(block),
            .left_joint_mode = context_.joint[grid(last_row, block.mi_col - 1)],
            .above_joint_mode = context_.joint[grid(block.mi_row - 1, block.mi_col + w - 1)],
            .left_size = neighbour_size(
                context_.left_sizes[static_cast<size_t>(block.mi_row - root_.mi_row)]
            ),
            .above_size = neighbour_size(
                context_.above_sizes[static_cast<size_t>(block.mi_col - root_.mi_col)]
            ),
        };
        for (int plane = 0; plane < planes_; ++plane) {
            ConstPlaneView const source = std::as_const(picture_.source).coded_plane(plane);
            int const x = (block.mi_col * 4) >> ss_x(plane);
            int const y = (block.mi_row * 4) >> ss_y(plane);
            int const width = std::min(block_width(block.size) >> ss_x(plane), source.width - x);
            int const height = std::min(block_height(block.size) >> ss_y(plane), source.height - y);
            features.source[static_cast<size_t>(plane)] = source.subview(x, y, width, height);
        }
        return features;
    }

    // ---- Decisions the configuration collects.

    void record(DecisionKey const& key, DecisionAnswer const& answer) {
        if (answers_ != nullptr) {
            answers_->push_back({.key = key, .answer = answer});
        }
    }

    // A note for the log; inert in the final pass, without a log, or where nothing is decided.
    [[nodiscard]] DecisionNote note(DecisionKey const& key, bool decides = true) {
        return {final_ || !decides ? nullptr : log_, key, full_search_};
    }

    [[nodiscard]] static DecisionKey key(
        DecisionKind kind,
        PartitionBlock const& block,
        uint16_t sub = 0
    ) {
        return {
            .kind = kind,
            .size = block.size,
            .mi_row = mi16(block.mi_row),
            .mi_col = mi16(block.mi_col),
            .sub = sub,
        };
    }

    // ---- Checkpoints.

    void push_state(
        StateStack& stack,
        PartitionBlock const& block,
        int planes_begin,
        int planes_end
    ) {
        Checkpoint const checkpoint{
            .samples = stack.samples.size(),
            .planes_begin = planes_begin,
            .planes_end = planes_end,
            .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
        };
        for (int plane = planes_begin; plane < planes_end; ++plane) {
            PlaneRect const area = plane_area(checkpoint.rect, plane);
            ConstPlaneView const recon = std::as_const(*picture_.reconstruction).coded_plane(plane);
            for (int y = 0; y < area.height; ++y) {
                std::span<Sample const> const row =
                    recon.row(area.y + y)
                        .subspan(static_cast<size_t>(area.x), static_cast<size_t>(area.width));
                stack.samples.insert(stack.samples.end(), row.begin(), row.end());
            }
        }
        stack.checkpoints.push_back(checkpoint);
        stack.contexts.push_back(context_);
    }

    void restore_state(StateStack const& stack) {
        Checkpoint const& checkpoint = stack.checkpoints.back();
        size_t offset = checkpoint.samples;
        for (int plane = checkpoint.planes_begin; plane < checkpoint.planes_end; ++plane) {
            PlaneRect const area = plane_area(checkpoint.rect, plane);
            PlaneView const recon = picture_.reconstruction->coded_plane(plane);
            for (int y = 0; y < area.height; ++y) {
                auto const width = static_cast<size_t>(area.width);
                std::copy_n(
                    stack.samples.begin() + static_cast<ptrdiff_t>(offset),
                    width,
                    recon.row(area.y + y).begin() + area.x
                );
                offset += width;
            }
        }
        context_ = stack.contexts.back();
    }

    static void pop_state(StateStack& stack) {
        stack.samples.resize(stack.checkpoints.back().samples);
        stack.checkpoints.pop_back();
        stack.contexts.pop_back();
    }

    void push_checkpoint(PartitionBlock const& block, int planes_begin, int planes_end) {
        push_state(buffers_.saved, block, planes_begin, planes_end);
    }

    void restore_checkpoint() {
        restore_state(buffers_.saved);
    }

    void pop_checkpoint() {
        pop_state(buffers_.saved);
    }

    // Saves the current state as the best of a decision, replacing the one `saved` says the
    // decision holds on top of the best stack.
    void keep_best(bool& saved, PartitionBlock const& block, int planes_begin, int planes_end) {
        if (saved) {
            pop_state(buffers_.best);
        }
        push_state(buffers_.best, block, planes_begin, planes_end);
        saved = true;
    }

    // Leaves the decision's best state in place and drops its copy.
    void take_best() {
        restore_state(buffers_.best);
        pop_state(buffers_.best);
    }

    // The samples of `rect` in `plane` that lie in the coded picture.
    [[nodiscard]] PlaneRect plane_area(BlockRect const& rect, int plane) const {
        ConstPlaneView const recon = std::as_const(*picture_.reconstruction).coded_plane(plane);
        int const x = (rect.mi_col * 4) >> ss_x(plane);
        int const y = (rect.mi_row * 4) >> ss_y(plane);
        return {
            .x = x,
            .y = y,
            .width = std::max(0, std::min(block_width(rect.size) >> ss_x(plane), recon.width - x)),
            .height =
                std::max(0, std::min(block_height(rect.size) >> ss_y(plane), recon.height - y)),
        };
    }

    // ---- Cache.

    [[nodiscard]] size_t cache_cell(PartitionBlock const& block) const {
        auto const r = static_cast<size_t>(block.mi_row - root_.mi_row);
        auto const c = static_cast<size_t>(block.mi_col - root_.mi_col);
        return (((r * max_sb_mi) + c) * block_size_count) + to_index(block.size);
    }

    [[nodiscard]] CacheNode const* cached(PartitionBlock const& block) const {
        size_t const cell = cache_cell(block);
        if (buffers_.cache_stamp[cell] != buffers_.stamp) {
            return nullptr;
        }
        return &buffers_.nodes[buffers_.cache_slot[cell]];
    }

    void cache(PartitionBlock const& block, CacheNode const& node) {
        size_t const cell = cache_cell(block);
        buffers_.cache_stamp[cell] = buffers_.stamp;
        buffers_.cache_slot[cell] = static_cast<uint32_t>(buffers_.nodes.size());
        buffers_.nodes.push_back(node);
    }

    // ---- Rates: queried with the frozen state while searching; in the final pass also
    // committed to the row's state.

    [[nodiscard]] ExactRate partition_rate(PartitionSyntax const& syntax) {
        ExactRate const estimate = buffers_.rates.partition(syntax);
        if (final_) {
            estimated_ += estimate;
            committed_ += buffers_.counter.partition(running(), syntax);
        }
        return estimate;
    }

    // The tools the search codes with (`tools_`) leave out every per-block flag that depends on
    // the block's position (filters, delta q, segmentation, palette), so the mode info rate is
    // a function of the block size, the modes and the neighbours' modes.
    [[nodiscard]] ExactRate mode_info_estimate(IntraBlockSyntax const& syntax) {
        uint64_t const key =
            (uint64_t{1} << 40U) | (static_cast<uint64_t>(to_index(syntax.size)) << 32U)
            | (static_cast<uint64_t>(syntax.is_chroma_ref) << 31U)
            | (static_cast<uint64_t>(luma_joint_mode(syntax.luma.mode, syntax.luma.angle_delta))
               << 24U)
            | (static_cast<uint64_t>(to_index(syntax.chroma.mode)) << 16U)
            | (static_cast<uint64_t>(syntax.left_joint_mode) << 8U)
            | static_cast<uint64_t>(syntax.above_joint_mode);
        if (ExactRate const* const known = buffers_.memo.find(key)) {
            return *known;
        }
        ExactRate const rate = buffers_.rates.intra_mode_info(syntax);
        buffers_.memo.insert(key, rate);
        return rate;
    }

    [[nodiscard]] ExactRate mode_info_rate(IntraBlockSyntax const& syntax) {
        ExactRate const estimate = mode_info_estimate(syntax);
        if (final_) {
            estimated_ += estimate;
            committed_ += buffers_.counter.intra_mode_info(running(), syntax);
        }
        return estimate;
    }

    [[nodiscard]] ExactRate tx_size_rate(BlockTxSyntax const& syntax) {
        uint64_t const key = (uint64_t{2} << 40U)
                             | (static_cast<uint64_t>(to_index(syntax.block_size)) << 8U)
                             | static_cast<uint64_t>(to_index(syntax.partition));
        ExactRate const* const known = buffers_.memo.find(key);
        ExactRate const estimate = known != nullptr ? *known : buffers_.rates.tx_size(syntax);
        if (known == nullptr) {
            buffers_.memo.insert(key, estimate);
        }
        if (final_) {
            estimated_ += estimate;
            committed_ += buffers_.counter.tx_size(running(), syntax);
        }
        return estimate;
    }

    [[nodiscard]] ExactCoeffRate coefficient_rate(
        CoeffBlock const& block,
        std::optional<TxTypeSyntax> const& type
    ) {
        ExactCoeffRate const estimate = buffers_.rates.coefficients(block, type);
        if (final_) {
            estimated_ += estimate.rate;
            committed_ += buffers_.counter.coefficients(running(), block, type).rate;
        }
        return estimate;
    }

    [[nodiscard]] RdCost cost(ExactRate rate, int64_t sse) const {
        return rd_cost(rdmult_, rate, sse);
    }

    // ---- Syntax.

    [[nodiscard]] PartitionSyntax partition_syntax(
        PartitionBlock const& block,
        PartitionType partition
    ) const {
        auto const row = static_cast<size_t>(block.mi_row - root_.mi_row);
        auto const col = static_cast<size_t>(block.mi_col - root_.mi_col);
        return {
            .picture = partition_picture_,
            .block = block,
            .neighbours = partition_neighbours(
                std::span<BlockSize const>{context_.above_sizes}.subspan(col),
                std::span<BlockSize const>{context_.left_sizes}.subspan(row),
                block.size
            ),
            .partition = partition,
        };
    }

    [[nodiscard]] IntraBlockSyntax mode_syntax(
        PartitionBlock const& block,
        LumaMode luma,
        UvPredictionMode uv,
        bool with_chroma
    ) const {
        IntraBlockSyntax syntax;
        syntax.tools = tools_;
        syntax.size = block.size;
        syntax.mi_row = block.mi_row;
        syntax.mi_col = block.mi_col;
        syntax.is_chroma_ref = with_chroma;
        syntax.chroma_size = block.size;
        syntax.luma = {.mode = luma.mode, .angle_delta = luma.angle_delta};
        syntax.chroma.mode = uv;
        int const h = block_height_mi(block.size);
        int const w = block_width_mi(block.size);
        syntax.left_joint_mode = context_.joint[grid(block.mi_row + h - 1, block.mi_col - 1)];
        syntax.above_joint_mode = context_.joint[grid(block.mi_row - 1, block.mi_col + w - 1)];
        return syntax;
    }

    [[nodiscard]] static BlockTxSyntax tx_syntax(BlockSize size, TxPartition partition) {
        return {.block_size = size, .tx_mode_select = true, .partition = partition};
    }

    [[nodiscard]] static TxTypeContext tx_type_context(TxSize size, LumaMode luma) {
        return {.tx_size = size, .intra_mode = intra_dir(luma, size)};
    }

    // ---- Transform blocks.

    [[nodiscard]] IntraBlockContext intra_context(
        PartitionBlock const& block,
        TxBlockPlace const& place
    ) const {
        bool const up = tile_.contains(block.mi_row - 1, block.mi_col);
        bool const left = tile_.contains(block.mi_row, block.mi_col - 1);
        std::array<uint8_t, grid_cells> const& smooth =
            place.plane == 0 ? context_.y_smooth : context_.uv_smooth;
        return {
            .superblock_size = sequence_.superblock_size,
            .block_size = block.size,
            .mi_row = block.mi_row,
            .mi_col = block.mi_col,
            .ss_x = ss_x(place.plane),
            .ss_y = ss_y(place.plane),
            .tile_mi_row_end = tile_.row_end,
            .tile_mi_col_end = tile_.col_end,
            .up_available = up,
            .left_available = left,
            .above_smooth = up && smooth[grid(block.mi_row - 1, block.mi_col)] != 0,
            .left_smooth = left && smooth[grid(block.mi_row, block.mi_col - 1)] != 0,
            .allow_corners = place.allow_corners,
            .coded = context_.coded,
            .coded_stride = max_sb_mi,
        };
    }

    // Predicts the transform block into the prediction buffer and the residual buffer.
    // Returns the residual's sum of squares.
    int64_t predict(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        PredictionMode mode,
        int angle_delta
    ) {
        int const width = tx_width(place.size);
        int const height = tx_height(place.size);
        IntraNeighbours const neighbours = intra_neighbours(
            intra_context(block, place),
            place.size,
            place.row_off,
            place.col_off,
            place.plane
        );
        PlaneView const prediction(buffers_.prediction.data(), width, width, height);
        predict_intra_block(
            prediction,
            std::as_const(*picture_.reconstruction).coded_plane(place.plane),
            place.x,
            place.y,
            {
                .mode = mode,
                .angle_delta = angle_delta,
                .plane = place.plane,
                .enable_ibp = true,
                .enable_edge_filter = true,
                .depth = sequence_.bit_depth,
            },
            neighbours
        );
        ConstPlaneView const source = std::as_const(picture_.source)
                                          .coded_plane(place.plane)
                                          .subview(place.x, place.y, width, height);
        int64_t sse = 0;
        for (int y = 0; y < height; ++y) {
            std::span<Sample const> const from = source.row(y);
            std::span<Sample const> const predicted = std::as_const(prediction).row(y);
            for (int x = 0; x < width; ++x) {
                auto const i = static_cast<size_t>(x);
                int const diff = from[i] - predicted[i];
                buffers_.residual[(static_cast<size_t>(y) * static_cast<size_t>(width)) + i] =
                    static_cast<Residual>(diff);
                sse += int64_t{diff} * diff;
            }
        }
        return sse;
    }

    // SATD of the residual buffer, a `width` x `height` block: 8x8 Hadamard transforms where
    // the block holds them, else the sum of absolute differences.
    [[nodiscard]] int64_t satd(int width, int height) {
        ConstResidualView const residual(buffers_.residual.data(), width, width, height);
        if (width < 8 || height < 8) {
            int64_t sum = 0;
            for (int y = 0; y < height; ++y) {
                for (Residual const value : residual.row(y)) {
                    sum += std::abs(int{value});
                }
            }
            return sum;
        }
        std::array<Coeff, 64> transformed{};
        int64_t sum = 0;
        for (int y = 0; y < height; y += 8) {
            for (int x = 0; x < width; x += 8) {
                sequence_.kernels->hadamard_8x8(residual.subview(x, y, 8, 8), transformed);
                sum += sequence_.kernels->satd(transformed);
            }
        }
        return sum;
    }

    struct TxOutcome {
        RdCost cost = infeasible_cost;
        // The transform that was quantized. With no coefficient left the syntax codes DCT_DCT,
        // but coding the block again must use this one: DCT_DCT may keep coefficients.
        TxType type = TxType::DctDct;
        int eob = 0;
    };

    // What `finish_tx_block` tries for one transform block.
    struct TxTypeSearch {
        // Luma: the types to try, in order. Chroma codes DCT_DCT.
        std::span<TxType const> types;
        // Stop after a type that codes nothing.
        EarlyExit early_exit = EarlyExit::None;
        // V: whether U coded a coefficient, a context of V's coefficient syntax.
        bool eob_u_nonzero = false;
        // A cost from which the block is not worth coding.
        RdCost bound = infeasible_cost;
        DecisionNote* note = nullptr;
    };

    // The coefficient context bytes above and left of a transform block.
    struct CoefficientContexts {
        std::span<uint8_t> above;
        std::span<uint8_t> left;
    };

    [[nodiscard]] CoefficientContexts coefficient_contexts(TxBlockPlace const& place) {
        int const plane = place.plane;
        auto const p = static_cast<size_t>(plane);
        auto const x4 =
            static_cast<size_t>((place.x >> 2) - ((root_.mi_col * 4) >> (2 + ss_x(plane))));
        auto const y4 =
            static_cast<size_t>((place.y >> 2) - ((root_.mi_row * 4) >> (2 + ss_y(plane))));
        return {
            .above = std::span{context_.above_coefficients[p]}
                         .subspan(x4, static_cast<size_t>(tx_width_unit(place.size))),
            .left = std::span{context_.left_coefficients[p]}
                        .subspan(y4, static_cast<size_t>(tx_height_unit(place.size))),
        };
    }

    // Transforms the residual buffer with `type` and quantizes it into `qcoeff` and `dqcoeff`;
    // returns the end of block.
    int quantize(TxBlockPlace const& place, TxType type) {
        int const width = tx_width(place.size);
        int const height = tx_height(place.size);
        size_t const coded = coded_coefficients(place.size);
        std::span<Coeff> const coeffs = std::span{buffers_.coeffs}.first(coded);
        sequence_.kernels->forward_transform_2d(
            ConstResidualView(buffers_.residual.data(), width, width, height),
            coeffs,
            {
                .tx_size = place.size,
                .tx_type = type,
                .bit_depth = sequence_.bit_depth,
                .lossless = false,
                .use_ddt = false,
            }
        );
        return quantize_b(
            coeffs,
            {
                .quantizer = picture_.quantizer.planes[static_cast<size_t>(place.plane)],
                .log_scale = tx_scale(place.size),
                .matrices = {},
            },
            scan_order(place.size, type).scan,
            {
                .qcoeff = std::span{buffers_.qcoeff}.first(coded),
                .dqcoeff = std::span{buffers_.dqcoeff}.first(coded),
            }
        );
    }

    // Adds the dequantized `qcoeff` of `type` to the prediction in the reconstruction buffer;
    // returns its SSE against the source.
    int64_t reconstruct(TxBlockPlace const& place, TxType type, int eob) {
        int const width = tx_width(place.size);
        int const height = tx_height(place.size);
        size_t const coded = coded_coefficients(place.size);
        PlaneView const reconstruction(buffers_.reconstruction.data(), width, width, height);
        std::copy_n(
            buffers_.prediction.begin(),
            static_cast<size_t>(width) * static_cast<size_t>(height),
            buffers_.reconstruction.begin()
        );
        if (eob > 0) {
            BitDepth const depth = sequence_.bit_depth;
            std::span<Coeff> const dqcoeff = std::span{buffers_.dqcoeff}.first(coded);
            dequantize_block(
                std::span{buffers_.qcoeff}.first(coded),
                picture_.quantizer.planes[static_cast<size_t>(place.plane)].dequant,
                {},
                tx_scale(place.size),
                depth,
                dqcoeff
            );
            sequence_.kernels->inverse_transform_2d_add(
                dqcoeff,
                reconstruction,
                {
                    .tx_size = place.size,
                    .tx_type = type,
                    .bit_depth = depth,
                    .eob = eob,
                    .lossless = false,
                    .use_ddt = false,
                }
            );
        }
        ConstPlaneView const source = std::as_const(picture_.source)
                                          .coded_plane(place.plane)
                                          .subview(place.x, place.y, width, height);
        return sequence_.kernels->sse(std::as_const(reconstruction), source);
    }

    // Keeps the levels and reconstruction of the transform block just coded as the best.
    void keep_best_tx(TxBlockPlace const& place) {
        size_t const coded = coded_coefficients(place.size);
        std::copy_n(buffers_.qcoeff.begin(), coded, buffers_.best_qcoeff.begin());
        std::copy_n(
            buffers_.reconstruction.begin(),
            static_cast<size_t>(tx_width(place.size)) * static_cast<size_t>(tx_height(place.size)),
            buffers_.best_reconstruction.begin()
        );
    }

    // Writes the best reconstruction and context bytes of the transform block, and in the final
    // pass its levels and type.
    void write_tx_block(TxBlockPlace const& place, TxOutcome const& best, uint8_t context) {
        int const width = tx_width(place.size);
        PlaneView const recon = picture_.reconstruction->coded_plane(place.plane);
        for (int y = 0; y < tx_height(place.size); ++y) {
            std::copy_n(
                buffers_.best_reconstruction.begin() + (static_cast<ptrdiff_t>(y) * width),
                width,
                recon.row(place.y + y).begin() + place.x
            );
        }
        CoefficientContexts const neighbours = coefficient_contexts(place);
        std::ranges::fill(neighbours.above, context);
        std::ranges::fill(neighbours.left, context);
        if (final_) {
            size_t const coded = coded_coefficients(place.size);
            std::span<Coeff const> const levels = std::span{buffers_.best_qcoeff}.first(coded);
            superblock_.coefficients
                .insert(superblock_.coefficients.end(), levels.begin(), levels.end());
            if (place.plane == 0) {
                superblock_.tx_types.push_back(best.eob == 0 ? TxType::DctDct : best.type);
            }
            record_filter_tx(sequence_, coding_.filters.facts, place, best.eob);
        }
    }

    // Transforms, quantizes and reconstructs the predicted transform block with each type of
    // `search.types` (luma) or DCT_DCT (chroma), keeps the cheapest, and writes its
    // reconstruction and context bytes. Stops after a type that codes nothing when
    // `search.early_exit` says so, and at a cost of `search.bound` or more (then the block is
    // not written).
    TxOutcome finish_tx_block(
        PartitionBlock const& block,
        TxBlockPlace const& place,
        LumaMode luma,
        TxTypeSearch const& search
    ) {
        int const plane = place.plane;
        size_t const coded = coded_coefficients(place.size);
        TxTypeContext const type_context = tx_type_context(place.size, luma);
        CoefficientContexts const neighbours = coefficient_contexts(place);
        DecisionNote* const note = search.note;

        TxOutcome best;
        uint8_t best_context = 0;
        bool tried_empty = false;
        bool codable = false;
        bool tried_dct = false;
        // Codes `type`; true to stop trying types.
        auto const try_type = [&](TxType const type) {
            tried_dct = tried_dct || type == TxType::DctDct;
            int const eob = quantize(place, type);
            if (eob == 0 && tried_empty) {
                return false;
            }
            // The syntax cannot carry this type with this many coefficients (an intra block
            // with one coefficient is DCT_DCT).
            if (plane == 0 && eob > 0
                && (allowed_tx_types(type_context, eob) & (1U << to_index(type))) == 0) {
                if (note != nullptr) {
                    note->cost(static_cast<uint8_t>(type), infeasible_cost);
                }
                return false;
            }
            codable = true;
            TxType const coded_type = eob == 0 ? TxType::DctDct : type;
            tried_empty = tried_empty || eob == 0;
            CoeffBlock const coeff_block{
                .coeffs = std::span{buffers_.qcoeff}.first(coded),
                .tx_size = place.size,
                .tx_type = coded_type,
                .plane = plane,
                .plane_bsize = subsampled_size(block.size, ss_x(plane), ss_y(plane)),
                .neighbours = {.above = neighbours.above, .left = neighbours.left},
                .eob_u_nonzero = plane == 2 && search.eob_u_nonzero,
                .flags = {},
            };
            std::optional<TxTypeSyntax> type_syntax;
            if (plane == 0) {
                type_syntax = TxTypeSyntax{.context = type_context, .tx_type = coded_type};
            }
            // In the final pass only the chosen type is coded, once, and its rate committed.
            ExactCoeffRate const rate = final_
                                            ? coefficient_rate(coeff_block, type_syntax)
                                            : buffers_.rates.coefficients(coeff_block, type_syntax);
            RdCost const total = cost(rate.rate, reconstruct(place, coded_type, eob));
            if (note != nullptr && !final_) {
                note->cost(static_cast<uint8_t>(type), total);
            }
            if (final_ || total < best.cost) {
                best = {.cost = total, .type = type, .eob = eob};
                best_context = rate.context;
                keep_best_tx(place);
            }
            return final_ || (search.early_exit == EarlyExit::OnZeroResidual && eob == 0);
        };
        for (TxType const type : search.types) {
            if (try_type(type)) {
                break;
            }
        }
        // Every type left only the first coefficient, which the syntax reads as DCT_DCT. A
        // decision made next to other neighbours meets this when it is coded again.
        if (!codable && !tried_dct) {
            static_cast<void>(try_type(TxType::DctDct));
        }
        if (best.cost >= search.bound) {
            best.cost = infeasible_cost;
            return best;
        }
        if (note != nullptr) {
            note->chosen(static_cast<uint8_t>(best.type));
        }
        write_tx_block(place, best, best_context);
        return best;
    }

    // ---- Luma.

    struct LumaOutcome {
        RdCost cost = infeasible_cost;
        std::array<TxType, max_tx_partition_blocks> types{};
        bool has_coefficients = false;
    };

    // Codes the luma transform blocks of `partition`: with `fixed` types, or searching the
    // policy's types for each. Returns the sum of their costs, infeasible from `bound` on.
    LumaOutcome code_luma_blocks(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        TxPartition partition,
        std::array<TxType, max_tx_partition_blocks> const* fixed,
        RdCost bound
    ) {
        LumaOutcome out{.cost = 0};
        bool feasible = true;
        for_each_plane_tx_block(
            partition_picture_,
            block,
            0,
            partition,
            [&](TxBlockPlace const& place) {
                if (!feasible) {
                    return;
                }
                int64_t const residual_sse = predict(block, place, luma.mode, luma.angle_delta);
                auto const index = static_cast<size_t>(place.index);
                TxOutcome result;
                if (fixed != nullptr) {
                    std::array<TxType, 1> const type{(*fixed)[index]};
                    result = finish_tx_block(
                        block,
                        place,
                        luma,
                        {.types = type, .bound = bound - out.cost}
                    );
                } else {
                    TxTypeContext const type_context = tx_type_context(place.size, luma);
                    TxTypeFeatures const type_features{
                        .block = features,
                        .luma = luma,
                        .partition = partition,
                        .index = place.index,
                        .tx_size = place.size,
                        .row4 = place.row_off,
                        .col4 = place.col_off,
                        .intra_dir = type_context.intra_mode,
                        .legal = allowed_tx_types(type_context, 2),
                        .residual = ConstResidualView(
                            buffers_.residual.data(),
                            tx_width(place.size),
                            tx_width(place.size),
                            tx_height(place.size)
                        ),
                        .residual_sse = residual_sse,
                    };
                    DecisionKey const type_key =
                        key(DecisionKind::TxType, block, tx_type_sub(luma, partition, place.index));
                    bool const decides = std::popcount(type_features.legal) > 1;
                    TxTypeCandidates answer;
                    if (decides) {
                        answer = policy_.tx_types(type_features);
                        record(type_key, to_answer(answer));
                    }
                    std::inplace_vector<TxType, tx_type_count> types;
                    for (TxType const type : answer.items) {
                        if (is_valid(type) && (type_features.legal & (1U << to_index(type))) != 0
                            && std::ranges::find(types, type) == types.end()) {
                            types.push_back(type);
                        }
                    }
                    if (types.empty()) {
                        types.push_back(TxType::DctDct);
                    }
                    DecisionNote type_note = note(type_key, decides);
                    DecisionNote* const noted =
                        decides && log_ != nullptr && !final_ ? &type_note : nullptr;
                    if (noted != nullptr) {
                        LoggedFeatures logged_features = logged(features);
                        logged_features.legal = type_features.legal;
                        logged_features.luma = luma;
                        logged_features.tx_partition = partition;
                        logged_features.tx_index = static_cast<uint8_t>(place.index);
                        logged_features.tx_size = place.size;
                        logged_features.row4 = static_cast<uint8_t>(place.row_off);
                        logged_features.col4 = static_cast<uint8_t>(place.col_off);
                        logged_features.intra_dir = type_context.intra_mode;
                        logged_features.residual_sse = residual_sse;
                        noted->features(logged_features);
                        std::inplace_vector<uint8_t, luma_joint_mode_count> values;
                        for (TxType const type : types) {
                            values.push_back(static_cast<uint8_t>(type));
                        }
                        noted->candidates(values, answer);
                    }
                    result = finish_tx_block(
                        block,
                        place,
                        luma,
                        {
                            .types = types,
                            .early_exit = answer.early_exit,
                            .bound = bound - out.cost,
                            .note = noted,
                        }
                    );
                }
                if (result.cost >= infeasible_cost) {
                    feasible = false;
                    return;
                }
                out.cost += result.cost;
                out.types[index] = result.type;
                out.has_coefficients = out.has_coefficients || result.eob > 0;
            }
        );
        if (!feasible) {
            out.cost = infeasible_cost;
        }
        return out;
    }

    // The legal transform partitions of a block, as bits.
    [[nodiscard]] static uint16_t legal_tx_partitions(BlockSize size) {
        uint16_t bits = 0;
        for (size_t p = 0; p < tx_partition_count; ++p) {
            if (is_codable(tx_syntax(size, static_cast<TxPartition>(p)))) {
                bits = static_cast<uint16_t>(bits | (1U << p));
            }
        }
        return bits;
    }

    struct LumaChoice {
        RdCost cost = infeasible_cost;
        LumaMode luma;
        TxPartition partition = TxPartition::None;
        std::array<TxType, max_tx_partition_blocks> types{};
        bool has_coefficients = false;
    };

    // Searches the transform partitions and types of one luma mode, from the state before the
    // block's luma; leaves the luma area in an unspecified state. Every result below `bound`
    // is kept on the best stack (see `keep_best`).
    LumaChoice search_luma_mode(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        ExactRate mode_rate,
        RdCost bound,
        bool& saved
    ) {
        uint16_t const legal = legal_tx_partitions(block.size);
        TxPartitionCandidates answer;
        DecisionKey const partition_key =
            key(DecisionKind::TxPartition, block, tx_partition_sub(luma));
        bool const decides = std::popcount(legal) > 1;
        if (decides) {
            answer = policy_.tx_partitions({.block = features, .luma = luma, .legal = legal});
            record(partition_key, to_answer(answer));
        }
        std::inplace_vector<TxPartition, tx_partition_count> partitions;
        for (TxPartition const p : answer.items) {
            if (is_valid(p) && (legal & (1U << to_index(p))) != 0
                && std::ranges::find(partitions, p) == partitions.end()) {
                partitions.push_back(p);
            }
        }
        if (partitions.empty()) {
            partitions.push_back(static_cast<TxPartition>(std::countr_zero(legal)));
        }
        DecisionNote partition_note = note(partition_key, decides);
        bool const logging = decides && log_ != nullptr;
        if (logging) {
            LoggedFeatures logged_features = logged(features);
            logged_features.legal = legal;
            logged_features.luma = luma;
            partition_note.features(logged_features);
            std::inplace_vector<uint8_t, luma_joint_mode_count> values;
            for (TxPartition const p : partitions) {
                values.push_back(static_cast<uint8_t>(p));
            }
            partition_note.candidates(values, answer);
        }
        LumaChoice best{.cost = infeasible_cost, .luma = luma};
        bool first = true;
        for (TxPartition const partition : partitions) {
            if (!first) {
                restore_checkpoint();
            }
            first = false;
            ExactRate const rate = mode_rate + tx_size_rate(tx_syntax(block.size, partition));
            RdCost const header = cost(rate, 0);
            RdCost const limit = std::min(bound, best.cost);
            if (header >= limit) {
                continue;
            }
            LumaOutcome const outcome =
                code_luma_blocks(block, features, luma, partition, nullptr, limit - header);
            RdCost const total =
                outcome.cost >= infeasible_cost ? infeasible_cost : header + outcome.cost;
            if (logging) {
                partition_note.cost(static_cast<uint8_t>(partition), total);
            }
            if (total < best.cost) {
                best = {
                    .cost = total,
                    .luma = luma,
                    .partition = partition,
                    .types = outcome.types,
                    .has_coefficients = outcome.has_coefficients,
                };
                keep_best(saved, block, 0, 1);
            }
            if (answer.early_exit == EarlyExit::OnZeroResidual && total < infeasible_cost
                && !outcome.has_coefficients) {
                break;
            }
        }
        if (logging && best.cost < infeasible_cost) {
            partition_note.chosen(static_cast<uint8_t>(best.partition));
        }
        return best;
    }

    // ---- Chroma.

    // The chroma prediction of `uv` for a block whose luma mode is `luma` (AngleDeltaUV).
    [[nodiscard]] static std::pair<PredictionMode, int> chroma_prediction(
        UvPredictionMode uv,
        LumaMode luma
    ) {
        PredictionMode const mode = to_prediction_mode(uv);
        int const delta = to_index(uv) == to_index(luma.mode) ? luma.angle_delta : 0;
        return {mode, delta};
    }

    // Codes U then V of the block with `uv`. Returns their cost, infeasible from `bound` on.
    std::pair<RdCost, bool> code_chroma_blocks(
        PartitionBlock const& block,
        LumaMode luma,
        UvPredictionMode uv,
        RdCost bound
    ) {
        auto const [mode, delta] = chroma_prediction(uv, luma);
        RdCost total = 0;
        bool has_coefficients = false;
        int eob_u = 0;
        constexpr std::array<TxType, 1> dct{TxType::DctDct};
        for (int plane = 1; plane < planes_ && total < infeasible_cost; ++plane) {
            for_each_plane_tx_block(
                partition_picture_,
                block,
                plane,
                TxPartition::None,
                [&](TxBlockPlace const& place) {
                    if (total >= infeasible_cost) {
                        return;
                    }
                    static_cast<void>(predict(block, place, mode, delta));
                    TxOutcome const result = finish_tx_block(
                        block,
                        place,
                        luma,
                        {.types = dct, .eob_u_nonzero = eob_u != 0, .bound = bound - total}
                    );
                    if (result.cost >= infeasible_cost) {
                        total = infeasible_cost;
                        return;
                    }
                    total += result.cost;
                    has_coefficients = has_coefficients || result.eob > 0;
                    if (plane == 1) {
                        eob_u = result.eob;
                    }
                }
            );
        }
        return {total, has_coefficients};
    }

    // ---- Blocks.

    // Records the block in the contexts every later block reads.
    void finish_block(PartitionBlock const& block, LeafDecision const& leaf) {
        auto const row = static_cast<size_t>(block.mi_row - root_.mi_row);
        auto const col = static_cast<size_t>(block.mi_col - root_.mi_col);
        update_partition_context(
            std::span{context_.above_sizes}.subspan(col),
            std::span{context_.left_sizes}.subspan(row),
            block.size
        );
        auto const joint = static_cast<uint8_t>(joint_index(leaf.luma));
        uint8_t const y_smooth = is_smooth(leaf.luma.mode) ? 1 : 0;
        uint8_t const uv_smooth = is_smooth(leaf.uv) ? 1 : 0;
        for (int r = 0; r < block_height_mi(block.size); ++r) {
            for (int c = 0; c < block_width_mi(block.size); ++c) {
                size_t const cell = grid(block.mi_row + r, block.mi_col + c);
                context_.joint[cell] = joint;
                context_.y_smooth[cell] = y_smooth;
                context_.uv_smooth[cell] = uv_smooth;
                context_.coded
                    [((row + static_cast<size_t>(r)) * max_sb_mi) + col + static_cast<size_t>(c)] =
                    1;
            }
        }
    }

    // Codes a block with known decisions. Returns its cost.
    RdCost code_block(PartitionBlock const& block, LeafDecision const& leaf) {
        NY_ASSERT(is_coded_block(partition_picture_, block));
        if (final_) {
            BlockModeInfo& info = coding_.mode_info.place(
                PlaneGroup::Luma,
                {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
            );
            info.mode = static_cast<uint8_t>(leaf.luma.mode);
            info.angle_delta = leaf.luma.angle_delta;
            info.uv_mode = static_cast<uint8_t>(leaf.uv);
            info.tx_partition = static_cast<uint8_t>(leaf.tx_partition);
            record_filter_block(
                sequence_,
                coding_.filters.facts,
                block.mi_row,
                block.mi_col,
                block.size,
                picture_.qindex
            );
        }
        // The same split of the mode info rate as the search's, so the costs agree to the unit:
        // the luma part with the transform size, then what chroma adds.
        bool const chroma = planes_ > 1;
        ExactRate const mode_info = mode_info_rate(mode_syntax(block, leaf.luma, leaf.uv, chroma));
        ExactRate const luma_only =
            chroma ? mode_info_estimate(mode_syntax(block, leaf.luma, leaf.uv, false)) : mode_info;
        ExactRate const tx_size = tx_size_rate(tx_syntax(block.size, leaf.tx_partition));
        BlockFeatures const no_features{};
        LumaOutcome const luma = code_luma_blocks(
            block,
            no_features,
            leaf.luma,
            leaf.tx_partition,
            &leaf.tx_types,
            infeasible_cost
        );
        RdCost total = cost(luma_only + tx_size, 0) + luma.cost;
        if (chroma) {
            total += cost(mode_info - luma_only, 0)
                     + code_chroma_blocks(block, leaf.luma, leaf.uv, infeasible_cost).first;
        }
        finish_block(block, leaf);
        return total;
    }

    // The candidates of a luma mode decision the search refines.
    struct LumaShortlist {
        std::inplace_vector<LumaMode, luma_joint_mode_count> modes;
        // The mode info rate of each mode, with DC chroma and no chroma syntax.
        std::array<ExactRate, luma_joint_mode_count> rates{};
        // Indices into `modes`, in the order the search tries them.
        std::inplace_vector<size_t, luma_joint_mode_count> order;
    };

    // The policy's luma modes the syntax can code and their rates, ranked by the
    // prediction-cost stage when the policy keeps fewer than all.
    LumaShortlist luma_shortlist(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaModeCandidates const& answer,
        DecisionNote& note
    ) {
        LumaShortlist out;
        for (LumaMode const luma : answer.items) {
            if (is_valid(luma) && std::ranges::find(out.modes, luma) == out.modes.end()) {
                out.modes.push_back(luma);
            }
        }
        if (out.modes.empty()) {
            out.modes.push_back({});
        }
        if (log_ != nullptr) {
            note.features(logged(features));
            std::inplace_vector<uint8_t, luma_joint_mode_count> values;
            for (LumaMode const luma : out.modes) {
                values.push_back(static_cast<uint8_t>(joint_index(luma)));
            }
            note.candidates(values, answer);
        }
        for (size_t i = 0; i < out.modes.size(); ++i) {
            out.rates[i] =
                mode_info_rate(mode_syntax(block, out.modes[i], UvPredictionMode::Dc, false));
        }
        out.order.resize(out.modes.size());
        std::ranges::iota(out.order, size_t{0});
        size_t const exact = stage_size(answer.exact_count, out.modes.size());
        if (exact == out.modes.size()) {
            return out;
        }
        // The prediction-cost stage.
        TxBlockPlace const whole{
            .plane = 0,
            .size = max_rect_tx_size(block.size),
            .x = block.mi_col * 4,
            .y = block.mi_row * 4,
        };
        std::array<RdCost, luma_joint_mode_count> scores{};
        for (size_t i = 0; i < out.modes.size(); ++i) {
            LumaMode const luma = out.modes[i];
            static_cast<void>(predict(block, whole, luma.mode, luma.angle_delta));
            scores[i] = satd_cost(
                satd_multiplier_,
                out.rates[i],
                satd(tx_width(whole.size), tx_height(whole.size))
            );
            note.prediction_cost(static_cast<uint8_t>(joint_index(luma)), scores[i]);
        }
        std::ranges::stable_sort(out.order, [&](size_t a, size_t b) {
            return scores[a] < scores[b];
        });
        out.order.resize(exact);
        return out;
    }

    // The plain-transform stage: codes each mode of `list.order` with one DCT_DCT transform of
    // the largest size, from the block's checkpoint, and keeps the `refine` cheapest. Leaves the
    // checkpoint's state.
    void plain_stage(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaShortlist& list,
        size_t refine,
        DecisionNote& note
    ) {
        ExactRate const plain_size = tx_size_rate(tx_syntax(block.size, TxPartition::None));
        std::array<TxType, max_tx_partition_blocks> plain{};
        plain.fill(TxType::DctDct);
        std::array<RdCost, luma_joint_mode_count> costs{};
        for (size_t const i : list.order) {
            LumaOutcome const outcome = code_luma_blocks(
                block,
                features,
                list.modes[i],
                TxPartition::None,
                &plain,
                infeasible_cost
            );
            costs[i] = cost(list.rates[i] + plain_size, 0) + outcome.cost;
            note.plain_cost(static_cast<uint8_t>(joint_index(list.modes[i])), costs[i]);
            restore_checkpoint();
        }
        std::ranges::stable_sort(list.order, [&](size_t a, size_t b) {
            return costs[a] < costs[b];
        });
        list.order.resize(refine);
    }

    // Searches the luma modes of a block; leaves its luma coded with the best. The result is
    // infeasible, and the luma as it was, when no mode costs less than `bound`.
    LumaChoice search_luma(
        PartitionBlock const& block,
        BlockFeatures const& features,
        RdCost bound
    ) {
        DecisionKey const luma_key = key(DecisionKind::LumaMode, block);
        LumaModeCandidates const answer = policy_.luma_modes({.block = features});
        record(luma_key, to_answer(answer));
        DecisionNote luma_note = note(luma_key);
        LumaShortlist list = luma_shortlist(block, features, answer, luma_note);
        push_checkpoint(block, 0, 1);
        size_t const refine = stage_size(answer.refine_count, list.order.size());
        if (refine < list.order.size() && (legal_tx_partitions(block.size) & 1U) != 0) {
            plain_stage(block, features, list, refine, luma_note);
        }
        LumaChoice best;
        bool first = true;
        bool saved = false;
        for (size_t const i : list.order) {
            if (!first) {
                restore_checkpoint();
            }
            first = false;
            LumaChoice const choice = search_luma_mode(
                block,
                features,
                list.modes[i],
                list.rates[i],
                std::min(bound, best.cost),
                saved
            );
            if (log_ != nullptr) {
                luma_note.cost(static_cast<uint8_t>(joint_index(list.modes[i])), choice.cost);
            }
            if (choice.cost < best.cost) {
                best = choice;
            }
        }
        if (best.cost >= infeasible_cost) {
            restore_checkpoint();
            pop_checkpoint();
            return best;
        }
        take_best();
        pop_checkpoint();
        luma_note.chosen(static_cast<uint8_t>(joint_index(best.luma)));
        return best;
    }

    // The candidates of a chroma mode decision the search codes.
    struct ChromaShortlist {
        std::inplace_vector<UvPredictionMode, chroma_candidate_capacity> modes;
        // What each mode adds to the luma-only mode info rate.
        std::array<ExactRate, chroma_candidate_capacity> rates{};
        // Indices into `modes`, in the order the search tries them.
        std::inplace_vector<size_t, chroma_candidate_capacity> order;
    };

    // The policy's chroma modes the syntax can code next to `luma` and their rates, ranked by the
    // prediction-cost stage when the policy keeps fewer than all.
    ChromaShortlist chroma_shortlist(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        ChromaModeCandidates const& answer,
        DecisionNote& note
    ) {
        ChromaShortlist out;
        for (UvPredictionMode const uv : answer.items) {
            if (to_index(uv) < intra_mode_count
                && std::ranges::find(out.modes, uv) == out.modes.end()) {
                out.modes.push_back(uv);
            }
        }
        if (out.modes.empty()) {
            out.modes.push_back(UvPredictionMode::Dc);
        }
        if (log_ != nullptr) {
            LoggedFeatures logged_features = logged(features);
            logged_features.luma = luma;
            note.features(logged_features);
            std::inplace_vector<uint8_t, luma_joint_mode_count> values;
            for (UvPredictionMode const uv : out.modes) {
                values.push_back(static_cast<uint8_t>(uv));
            }
            note.candidates(values, answer);
        }
        ExactRate const luma_only =
            mode_info_rate(mode_syntax(block, luma, UvPredictionMode::Dc, false));
        for (size_t i = 0; i < out.modes.size(); ++i) {
            out.rates[i] = mode_info_rate(mode_syntax(block, luma, out.modes[i], true)) - luma_only;
        }
        out.order.resize(out.modes.size());
        std::ranges::iota(out.order, size_t{0});
        size_t const exact = stage_size(answer.exact_count, out.modes.size());
        if (exact == out.modes.size()) {
            return out;
        }
        std::array<RdCost, chroma_candidate_capacity> scores{};
        for (size_t i = 0; i < out.modes.size(); ++i) {
            auto const [mode, delta] = chroma_prediction(out.modes[i], luma);
            int64_t sum = 0;
            for (int plane = 1; plane < planes_; ++plane) {
                bool done = false;
                for_each_plane_tx_block(
                    partition_picture_,
                    block,
                    plane,
                    TxPartition::None,
                    [&](TxBlockPlace const& place) {
                        if (done) {
                            return;
                        }
                        done = true;
                        static_cast<void>(predict(block, place, mode, delta));
                        sum += satd(tx_width(place.size), tx_height(place.size));
                    }
                );
            }
            scores[i] = satd_cost(satd_multiplier_, out.rates[i], sum);
            note.prediction_cost(static_cast<uint8_t>(out.modes[i]), scores[i]);
        }
        std::ranges::stable_sort(out.order, [&](size_t a, size_t b) {
            return scores[a] < scores[b];
        });
        out.order.resize(exact);
        return out;
    }

    struct ChromaChoice {
        RdCost cost = infeasible_cost;
        UvPredictionMode uv = UvPredictionMode::Dc;
        bool has_coefficients = false;
    };

    // Searches the chroma modes of a block next to `luma`; leaves its chroma coded with the
    // best. The result is infeasible, and the chroma as it was, when no mode costs less than
    // `bound`.
    ChromaChoice search_chroma(
        PartitionBlock const& block,
        BlockFeatures const& features,
        LumaMode luma,
        RdCost bound
    ) {
        DecisionKey const chroma_key = key(DecisionKind::ChromaMode, block);
        ChromaModeCandidates const answer = policy_.chroma_modes({.block = features, .luma = luma});
        record(chroma_key, to_answer(answer));
        DecisionNote chroma_note = note(chroma_key);
        ChromaShortlist const list = chroma_shortlist(block, features, luma, answer, chroma_note);
        push_checkpoint(block, 1, planes_);
        ChromaChoice best;
        bool first = true;
        bool saved = false;
        for (size_t const i : list.order) {
            if (!first) {
                restore_checkpoint();
            }
            first = false;
            RdCost const header = cost(list.rates[i], 0);
            RdCost const limit = std::min(bound, best.cost);
            if (header >= limit) {
                continue;
            }
            auto const [blocks, coded] =
                code_chroma_blocks(block, luma, list.modes[i], limit - header);
            RdCost const total = blocks >= infeasible_cost ? infeasible_cost : header + blocks;
            if (log_ != nullptr) {
                chroma_note.cost(static_cast<uint8_t>(list.modes[i]), total);
            }
            if (total < best.cost) {
                best = {.cost = total, .uv = list.modes[i], .has_coefficients = coded};
                keep_best(saved, block, 1, planes_);
            }
        }
        if (best.cost >= infeasible_cost) {
            restore_checkpoint();
            pop_checkpoint();
            return best;
        }
        take_best();
        pop_checkpoint();
        chroma_note.chosen(static_cast<uint8_t>(best.uv));
        return best;
    }

    // A block's decisions, and whether they code any coefficient.
    struct LeafOutcome {
        LeafDecision leaf;
        bool has_coefficients = true;
    };

    // Searches the modes of a block; leaves it coded with the best.
    RdCost search_leaf(PartitionBlock const& block, RdCost bound, LeafOutcome& out) {
        NY_ASSERT(is_coded_block(partition_picture_, block));
        BlockFeatures const features = block_features(block);
        LumaChoice const luma = search_luma(block, features, bound);
        if (luma.cost >= infeasible_cost) {
            return infeasible_cost;
        }
        out = {
            .leaf =
                {
                    .luma = luma.luma,
                    .uv = UvPredictionMode::Dc,
                    .tx_partition = luma.partition,
                    .tx_types = luma.types,
                },
            .has_coefficients = luma.has_coefficients,
        };
        RdCost chroma_cost = 0;
        if (planes_ > 1) {
            RdCost const chroma_bound =
                bound >= infeasible_cost ? infeasible_cost : std::max<RdCost>(0, bound - luma.cost);
            ChromaChoice const chroma = search_chroma(block, features, luma.luma, chroma_bound);
            if (chroma.cost >= infeasible_cost) {
                return infeasible_cost;
            }
            out.leaf.uv = chroma.uv;
            out.has_coefficients = out.has_coefficients || chroma.has_coefficients;
            chroma_cost = chroma.cost;
        }
        finish_block(block, out.leaf);
        return luma.cost + chroma_cost;
    }

    // ---- Partitions.

    [[nodiscard]] bool inside(PartitionBlock const& block) const {
        return block.mi_row < sequence_.mi_rows && block.mi_col < sequence_.mi_cols;
    }

    [[nodiscard]] static bool own_chroma(ChromaState state) {
        return state.has_chroma && !state.chroma_offset;
    }

    [[nodiscard]] PartitionBlock child(
        PartitionBlock const& block,
        PartitionType partition,
        size_t index
    ) const {
        PartitionChildren const children = partition_children(partition, block.size);
        PartitionBlock out = block;
        out.size = children[index].size;
        out.mi_row = block.mi_row + children[index].row_offset_mi;
        out.mi_col = block.mi_col + children[index].col_offset_mi;
        out.chroma = child_chroma_state(
            block.chroma,
            partition,
            block.size,
            static_cast<int>(index),
            partition_picture_.ss_x,
            partition_picture_.ss_y
        );
        return out;
    }

    // The partitions whose blocks the search can code: PARTITION_NONE for a coded block, any
    // other partition whose parts inside the picture each carry their own chroma.
    [[nodiscard]] PartitionSet legal_partitions(PartitionBlock const& block) const {
        PartitionSet allowed = partition_allowed(partition_picture_, block);
        PartitionType const inferred = inferred_partition(partition_picture_, block);
        if (inferred != PartitionType::Invalid) {
            allowed = {};
            allowed.insert(inferred);
        }
        PartitionSet legal;
        for (size_t p = 0; p < partition_type_count; ++p) {
            auto const partition = static_cast<PartitionType>(p);
            if (!allowed.contains(partition)) {
                continue;
            }
            if (partition == PartitionType::None) {
                if (is_coded_block(partition_picture_, block)) {
                    legal.insert(partition);
                }
                continue;
            }
            size_t const parts = partition_children(partition, block.size).size();
            bool ok = parts > 0;
            for (size_t i = 0; i < parts && ok; ++i) {
                PartitionBlock const part = child(block, partition, i);
                ok = !inside(part) || own_chroma(part.chroma);
            }
            if (ok) {
                legal.insert(partition);
            }
        }
        return legal;
    }

    // The partition search recurses over the partition tree, at most six levels from a 128x128
    // superblock to 4x4 blocks. An explicit stack would carry every level's checkpoint, candidates
    // and best by hand.
    // NOLINTBEGIN(misc-no-recursion)

    // Codes the cached subtree of `block` again. Returns its cost.
    RdCost apply(PartitionBlock const& block) {
        if (!inside(block)) {
            return 0;
        }
        CacheNode const* const node = cached(block);
        NY_ASSERT(node != nullptr && node->partition != PartitionType::Invalid);
        PartitionType const partition = node->partition;
        LeafDecision const leaf = node->leaf;
        if (final_) {
            superblock_.partitions.push_back(partition);
        }
        RdCost total = cost(partition_rate(partition_syntax(block, partition)), 0);
        if (partition == PartitionType::None) {
            return total + code_block(block, leaf);
        }
        size_t const parts = partition_children(partition, block.size).size();
        for (size_t i = 0; i < parts; ++i) {
            total += apply(child(block, partition, i));
        }
        return total;
    }

    // One partition of a block, from the block's checkpoint. Returns its cost, infeasible from
    // `bound` on; `leaf` describes PARTITION_NONE.
    RdCost try_partition(
        PartitionBlock const& block,
        PartitionType partition,
        int depth,
        int rect_depth,
        RdCost bound,
        LeafOutcome& leaf
    ) {
        RdCost total = cost(partition_rate(partition_syntax(block, partition)), 0);
        if (total >= bound) {
            return infeasible_cost;
        }
        if (partition == PartitionType::None) {
            RdCost const block_cost = search_leaf(block, bound - total, leaf);
            return block_cost >= infeasible_cost || total + block_cost >= bound
                       ? infeasible_cost
                       : total + block_cost;
        }
        // How many HORZ or VERT splits of non-square blocks lead to the children.
        int child_rect_depth = 0;
        if (partition == PartitionType::Horz || partition == PartitionType::Vert) {
            bool const square = block_width(block.size) == block_height(block.size);
            child_rect_depth = square ? 1 : rect_depth + 1;
        }
        size_t const parts = partition_children(partition, block.size).size();
        for (size_t i = 0; i < parts; ++i) {
            RdCost const part = search(child(block, partition, i), depth + 1, child_rect_depth);
            if (part >= infeasible_cost) {
                return infeasible_cost;
            }
            total += part;
            if (total >= bound) {
                return infeasible_cost;
            }
        }
        return total;
    }

    // Searches the partition tree of `block`; leaves it coded with the best. Returns its cost.
    RdCost search(PartitionBlock const& block, int depth, int rect_depth) {
        if (!inside(block)) {
            return 0;
        }
        if (!own_chroma(block.chroma)) {
            return infeasible_cost;
        }
        if (CacheNode const* const node = cached(block)) {
            return node->partition == PartitionType::Invalid ? infeasible_cost : apply(block);
        }
        PartitionSet const legal = legal_partitions(block);
        std::inplace_vector<PartitionType, partition_candidate_capacity> candidates;
        PartitionCandidates answer;
        DecisionKey const partition_key = key(DecisionKind::Partition, block);
        bool const decides = legal.size() > 1;
        BlockFeatures features;
        if (decides) {
            features = block_features(block);
            answer = policy_.partitions(
                {.block = features, .legal = legal, .depth = depth, .rect_depth = rect_depth}
            );
            record(partition_key, to_answer(answer));
            for (PartitionType const p : answer.items) {
                if (legal.contains(p) && std::ranges::find(candidates, p) == candidates.end()) {
                    candidates.push_back(p);
                }
            }
        }
        if (candidates.empty()) {
            for (size_t p = 0; p < partition_type_count; ++p) {
                if (legal.contains(static_cast<PartitionType>(p))) {
                    candidates.push_back(static_cast<PartitionType>(p));
                    break;
                }
            }
        }
        DecisionNote partition_note = note(partition_key, decides);
        bool const logging = decides && log_ != nullptr;
        if (logging) {
            LoggedFeatures logged_features = logged(features);
            logged_features.legal = partition_bits(legal);
            logged_features.depth = static_cast<uint8_t>(depth);
            logged_features.rect_depth = static_cast<uint8_t>(rect_depth);
            partition_note.features(logged_features);
            std::inplace_vector<uint8_t, luma_joint_mode_count> values;
            for (PartitionType const p : candidates) {
                values.push_back(static_cast<uint8_t>(p));
            }
            partition_note.candidates(values, answer);
        }

        push_checkpoint(block, 0, planes_);
        CacheNode best;
        RdCost best_cost = infeasible_cost;
        bool first = true;
        bool saved = false;
        auto const evaluate = [&](PartitionType partition) {
            if (!first) {
                restore_checkpoint();
            }
            first = false;
            LeafOutcome leaf;
            RdCost const total =
                try_partition(block, partition, depth, rect_depth, best_cost, leaf);
            if (logging) {
                partition_note.cost(static_cast<uint8_t>(partition), total);
            }
            if (total < best_cost) {
                best_cost = total;
                best = {.partition = partition, .leaf = leaf.leaf};
                keep_best(saved, block, 0, planes_);
            }
            return partition == PartitionType::None && total < infeasible_cost
                   && !leaf.has_coefficients;
        };
        for (PartitionType const partition : candidates) {
            bool const empty = evaluate(partition);
            if (empty && answer.early_exit == EarlyExit::OnZeroResidual) {
                break;
            }
        }
        if (best_cost >= infeasible_cost) {
            // Nothing the policy proposed can be coded here: the fixed rule always can.
            PartitionType const fallback = choose_intra_partition(partition_picture_, block);
            if (legal.contains(fallback)
                && std::ranges::find(candidates, fallback) == candidates.end()) {
                static_cast<void>(evaluate(fallback));
            }
        }
        if (logging && best_cost < infeasible_cost) {
            partition_note.chosen(static_cast<uint8_t>(best.partition));
        }
        if (saved) {
            take_best();
        } else {
            restore_checkpoint();
        }
        pop_checkpoint();
        cache(block, best);
        return best_cost;
    }

    // NOLINTEND(misc-no-recursion)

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
    DecisionPicture decision_picture_;
    IntraFrameTools tools_;
    int64_t rdmult_ = 1;
    int64_t satd_multiplier_ = 1;
    std::vector<DecisionRecord>* log_ = nullptr;
    std::vector<DecisionEntry>* answers_ = nullptr;
    // The final pass: code the chosen tree, record it and commit its symbols.
    bool final_ = false;
    ExactRate estimated_;
    ExactRate committed_;
};

} // namespace

void prepare_mode_decision(SequenceControl const& sequence, PictureControl& picture) {
    prepare_intra_picture(sequence, picture);
    picture.rdmult = rd_multiplier(picture.qindex, sequence.bit_depth);
    DecisionConfig const& config = sequence.decisions;
    picture.decision_map = config.maps != nullptr && config.policy == PolicyKind::Map
                               ? config.maps->map(picture.display_order)
                               : nullptr;
    auto const superblocks = static_cast<size_t>(sequence.superblock_count());
    bool const collect = config.sink != nullptr;
    picture.decision_log.resize(collect && config.log ? superblocks : 0);
    picture.recorded_answers.resize(collect && config.record ? superblocks : 0);
}

void decide_superblock(
    SequenceControl const& sequence,
    PictureControl& picture,
    ModeDecisionScratch& scratch,
    int sb_row,
    int sb_col
) {
    SuperblockSearch(sequence, picture, scratch.buffers(), sb_row, sb_col).run();
}

bool full_search_sampled(DecisionConfig const& config, int64_t display_order, int sb_index) {
    if (config.full_search_per_mille <= 0) {
        return false;
    }
    uint64_t const hash =
        mix(config.full_search_seed ^ mix(static_cast<uint64_t>(display_order))
            ^ mix(uint64_t{0x5B1D} + static_cast<uint64_t>(sb_index)));
    return hash % 1000U < static_cast<uint64_t>(config.full_search_per_mille);
}

void keep_superblock_rates(SequenceControl const& sequence, PictureControl& picture) {
    picture.superblock_rates.clear();
    if (sequence.decisions.sink == nullptr) {
        return;
    }
    for (SuperblockState const& superblock : picture.coding->superblocks) {
        picture.superblock_rates.push_back({
            .cost = superblock.cost,
            .estimated = superblock.estimated_rate,
            .committed = superblock.committed_rate,
            .written = superblock.written_rate,
        });
    }
}

PictureDecisions collect_decisions(SequenceControl const& sequence, PictureControl& picture) {
    PictureDecisions out{
        .display_order = picture.display_order,
        .reproducibility = sequence.reproducibility(),
        .log = {},
        .map = std::nullopt,
        .superblocks = std::move(picture.superblock_rates),
    };
    picture.superblock_rates.clear();
    for (std::vector<DecisionRecord>& records : picture.decision_log) {
        std::ranges::move(records, std::back_inserter(out.log));
        records.clear();
    }
    if (!picture.recorded_answers.empty()) {
        DecisionMap map;
        map.mi_rows = sequence.mi_rows;
        map.mi_cols = sequence.mi_cols;
        map.superblock_mi = sequence.superblock_size_mi;
        for (std::vector<DecisionEntry>& entries : picture.recorded_answers) {
            map.entries.insert(map.entries.end(), entries.begin(), entries.end());
            entries.clear();
        }
        std::ranges::stable_sort(map.entries, {}, &DecisionEntry::key);
        // Each decision point is asked once per picture; keep the first answer if not.
        auto const duplicates = std::ranges::unique(map.entries, {}, &DecisionEntry::key);
        map.entries.erase(duplicates.begin(), duplicates.end());
        out.map = std::move(map);
    }
    return out;
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
