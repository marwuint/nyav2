#pragma once

#include "Codec/candidate_policy.hpp"
#include "Codec/decision_map.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/rd_cost.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// The decision log: at each decision point, what the policy saw, what it proposed, what each
// proposal cost and what the search chose. It is the training data of a learned policy and the
// record of why the search chose what it did. Collected only when the configuration asks for
// it, and handed to a `DecisionSink` once per picture, in decode order.

namespace nyav2 {

// The plain-data part of a decision point's features (the views and pointers of the feature
// structs are left out). One layout for every kind; the fields a kind does not have are zero.
struct LoggedFeatures {
    // Statistics of the block's luma source.
    SourceStatistics source{};
    int left_joint_mode = 0;
    int above_joint_mode = 0;
    BlockSize left_size = BlockSize::Invalid;
    BlockSize above_size = BlockSize::Invalid;
    // The legal set as bits of the coded values: partitions, transform partitions or
    // transform types.
    uint16_t legal = 0;
    // Partition: levels below the root and the rectangular levels above.
    uint8_t depth = 0;
    uint8_t rect_depth = 0;
    // Chroma mode, transform partition and transform type: the block's luma mode.
    LumaMode luma{};
    // Transform type: the transform block.
    TxPartition tx_partition = TxPartition::None;
    uint8_t tx_index = 0;
    TxSize tx_size = TxSize::Tx4x4;
    uint8_t row4 = 0;
    uint8_t col4 = 0;
    PredictionMode intra_dir = PredictionMode::Dc;
    int64_t residual_sse = 0;
};

// A cost the search did not compute.
inline constexpr RdCost not_evaluated = -1;

// The ist decision's values: a secondary transform on DCT_DCT as its `ist_choice_index`, on
// ADST_ADST that plus `ist_choice_count`, and none of them as `no_ist_log_value`.
inline constexpr uint16_t no_ist_log_value = 2 * ist_choice_count;

[[nodiscard]] constexpr uint16_t ist_log_value(TxChoice choice) NY_PRE(choice.sec_tx_type != 0) {
    size_t const index =
        ist_choice_index({.sec_tx_type = choice.sec_tx_type, .stx_set = choice.stx_set});
    return static_cast<uint16_t>(index + (choice.type == TxType::AdstAdst ? ist_choice_count : 0));
}

struct LoggedCandidate {
    // The coded value, as in `DecisionAnswer`; for a chroma from luma choice its
    // `cfl_choice_index`.
    uint16_t value = 0;
    // The prediction-cost stage, in its own scale (`satd_cost`).
    RdCost prediction_cost = not_evaluated;
    // A luma mode's exact cost with the plain transform, which ranks the modes for the
    // transform search.
    RdCost plain_cost = not_evaluated;
    // D + lambda * R of everything the decision covers (`rd_cost`): the block's subtree for a
    // partition, the luma or chroma part of the block for a mode, the transform block for a
    // transform type. `infeasible_cost` when the syntax cannot code the result.
    RdCost cost = not_evaluated;
};

struct DecisionRecord {
    DecisionKey key;
    // The superblock was sampled for a full search: the `full` policy answered.
    bool full_search = false;
    LoggedFeatures features{};
    // In the policy's order, after the search dropped what the syntax cannot carry.
    std::vector<LoggedCandidate> candidates;
    uint8_t exact_count = all_candidates;
    uint8_t refine_count = all_candidates;
    EarlyExit early_exit = EarlyExit::None;
    // Index of the chosen candidate, -1 when the kind chooses nothing. A candidate the
    // search fell back to without the policy proposing it is appended.
    int chosen = -1;
};

// What mode decision measured of one superblock, and what the tile writer wrote of it.
struct SuperblockRates {
    // D + lambda * R of the chosen tree.
    RdCost cost = 0;
    // Its rate with the entropy state the superblock started from, as the search's rate model
    // estimated it.
    Rate estimated;
    // The same with the exact rate model (equal to `estimated` when the search used it).
    Rate exact;
    // Its rate with the entropy state adapting symbol by symbol, filter syntax left out.
    Rate committed;
    // What the tile writer wrote, filter syntax included.
    Rate written;
};

// What one picture's search leaves for the sink.
struct PictureDecisions {
    int64_t display_order = 0;
    // The class of the policy the picture was searched with.
    Reproducibility reproducibility = Reproducibility::Reproducible;
    // Empty unless the log was asked for.
    std::vector<DecisionRecord> log;
    // The policy's answers as a decision map, when recording was asked for.
    std::optional<DecisionMap> map;
    // Per superblock, in raster order.
    std::vector<SuperblockRates> superblocks;
    // The coded blocks of the luma tree, in raster order of their top-left positions: their
    // modes, and in an inter picture their references, vectors and skip flags.
    std::vector<BlockModeInfo> blocks;
};

// Receives each picture's decisions in decode order, from one thread at a time.
class DecisionSink {
  public:
    DecisionSink() = default;
    DecisionSink(DecisionSink const&) = delete;
    DecisionSink(DecisionSink&&) = delete;
    DecisionSink& operator=(DecisionSink const&) = delete;
    DecisionSink& operator=(DecisionSink&&) = delete;
    virtual ~DecisionSink() = default;

    virtual void picture(PictureDecisions&& decisions) = 0;
};

// One record as a line of tab-separated fields (see the definition for the columns), without
// the newline. The first line of a log file is `decision_log_columns()`.
[[nodiscard]] std::string format_decision_record(
    int64_t display_order,
    DecisionRecord const& record
);
[[nodiscard]] std::string decision_log_columns();

} // namespace nyav2
