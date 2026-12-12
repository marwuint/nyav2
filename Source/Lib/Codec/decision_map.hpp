#pragma once

#include "Codec/candidate_policy.hpp"
#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <climits>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <inplace_vector>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// Decision maps: per-picture priors that a producer outside the search fills before the picture
// is coded, and that the `map` policy reads (see "Learned and external decision priors" in
// Docs/architecture.md).
//
// A map has two layers:
//   - a coarse grid, plain arrays on a fixed grid of 8x8 luma cells and of superblocks, that a
//     model can fill without knowing the search: a preferred block size, the top luma modes
//     and transform types of each cell, a lambda scale and a quantizer offset per superblock,
//     and a motion field, a vector per cell and reference that NEWMV searches around;
//   - exact answers keyed by decision point, which `record` writes: replaying them gives the
//     search the answers the recorded policy gave, so it codes the same stream.
//
// The map policy validates every answer against what the syntax allows, so a missing, stale
// or wrong map changes the search's choices but never makes the stream illegal.
//
// Ticket 54 defines tensors and their file I/O for neural models; the grid layer here is plain
// arrays with the same shape a tensor would have (cells x channels), so the two can be unified
// by giving `cells` and `superblocks` a tensor view once that module exists.

namespace nyav2 {

// The decision points of the search, in the order `CandidatePolicy` lists them.
enum class DecisionKind : uint8_t {
    Superblock,
    Partition,
    LumaMode,
    ChromaMode,
    TxPartition,
    TxType,
    InterReference,
    MotionCentre,
    CompoundReference,
    Cfl,
    Mrl,
    Ist,
};

inline constexpr size_t decision_kind_count = 12;

[[nodiscard]] constexpr size_t to_index(DecisionKind kind) {
    return static_cast<size_t>(kind);
}

// One decision point of one picture. `sub` tells apart the decision points of one block:
//   tx partition: the IntraJointMode of the luma mode it is asked for, with its mrl_index << 6
//   (`inter_joint_sub` for an inter block);
//   tx type and ist: that joint mode | tx partition << 8 | transform block index << 12;
//   chroma mode and CfL: 1 for the separate chroma tree, 0 for the shared search;
//   motion centre: the reference's position.
struct DecisionKey {
    DecisionKind kind = DecisionKind::Superblock;
    BlockSize size = BlockSize::Invalid;
    uint16_t mi_row = 0;
    uint16_t mi_col = 0;
    uint16_t sub = 0;

    friend constexpr auto operator<=>(DecisionKey const&, DecisionKey const&) = default;
};

// The joint mode part of the key of an inter block's transform decisions: no IntraJointMode
// has it. The candidates of one inter block share it.
inline constexpr unsigned inter_joint_sub = 63;

[[nodiscard]] inline uint16_t tx_partition_sub(LumaMode luma, bool is_inter = false) {
    if (!is_inter && luma.dip != 0) {
        // The five non-directional modes never use lines 1..3. Their unused keys
        // hold the twelve DIP choices without changing any existing key.
        unsigned const index = luma.dip - 1U;
        return static_cast<uint16_t>(((1U + (index / 5U)) << 6U) | (index % 5U));
    }
    return static_cast<uint16_t>(
        is_inter ? inter_joint_sub
                 : static_cast<unsigned>(luma_joint_mode(luma.mode, luma.angle_delta))
                       | (unsigned{luma.mrl_index} << 6U)
    );
}

[[nodiscard]] inline uint16_t tx_type_sub(
    LumaMode luma,
    TxPartition partition,
    int index,
    bool is_inter = false
) {
    return static_cast<uint16_t>(
        tx_partition_sub(luma, is_inter) | (static_cast<unsigned>(partition) << 8U)
        | (static_cast<unsigned>(index) << 12U)
    );
}

// A policy's answer in a form every decision point shares: the candidates as the numbers
// the syntax codes (PartitionType, luma_candidate_index, UVMode, TxPartition or TxType; the lambda
// scale for a superblock; for motion centres four bytes per vector, its row and column in
// whole samples as little-endian 16-bit integers; for chroma from luma a bit per
// `cfl_choice_index`, least significant first, which keeps the candidates in index order).
struct DecisionAnswer {
    std::inplace_vector<uint8_t, luma_candidate_count> candidates;
    uint8_t exact_count = all_candidates;
    uint8_t refine_count = all_candidates;
    EarlyExit early_exit = EarlyExit::None;
    uint8_t exact_margin = no_margin;
    uint8_t refine_margin = no_margin;

    friend bool operator==(DecisionAnswer const&, DecisionAnswer const&) = default;
};

struct DecisionEntry {
    DecisionKey key;
    DecisionAnswer answer;

    friend bool operator==(DecisionEntry const&, DecisionEntry const&) = default;
};

// No entry in a grid cell.
inline constexpr uint8_t no_entry = 255;
// No vector in a cell of the motion field.
inline constexpr Mv no_motion{.row = INT32_MIN, .col = INT32_MIN};

// The coarse layer for one 8x8 luma cell.
struct DecisionCell {
    // Log2 of the side of the block the cell should be coded in, 2 (4x4) to 6 (64x64);
    // `no_entry` for none.
    uint8_t block_log2 = no_entry;
    // Luma candidate indices to try, best first; `no_entry` ends the list.
    std::array<uint8_t, 4> luma_modes{no_entry, no_entry, no_entry, no_entry};
    // Luma transform types to try, best first; `no_entry` ends the list.
    std::array<uint8_t, 2> tx_types{no_entry, no_entry};

    friend bool operator==(DecisionCell const&, DecisionCell const&) = default;
};

// The coarse layer for one superblock.
struct SuperblockCell {
    // The superblock's lambda in sixteenths of the picture's, 1 to 255; `no_entry` for none.
    uint8_t lambda_scale_q4 = no_entry;
    // A quantizer index offset from the picture's, which delta q codes (Codec/delta_q.hpp).
    int8_t qindex_offset = 0;

    friend bool operator==(SuperblockCell const&, SuperblockCell const&) = default;
};

inline constexpr int decision_cell_mi = 2;

struct DecisionMap {
    // The picture the map was made for: its size in 4x4 units and its superblock size. A map
    // whose sizes differ from the picture's is ignored as a whole.
    int mi_rows = 0;
    int mi_cols = 0;
    int superblock_mi = 0;
    // Row by row: `cell_rows() * cell_cols()` cells and `sb_rows() * sb_cols()` superblocks, or
    // empty for no coarse layer.
    std::vector<DecisionCell> cells;
    std::vector<SuperblockCell> superblocks;
    // Empty, or a vector (1/8 samples) per cell and reference position: `refs_per_frame`
    // per cell, cells row by row. `no_motion` where there is none.
    std::vector<Mv> motion;
    // Sorted by key, one entry per key.
    std::vector<DecisionEntry> entries;

    [[nodiscard]] int cell_rows() const {
        return (mi_rows + decision_cell_mi - 1) / decision_cell_mi;
    }

    [[nodiscard]] int cell_cols() const {
        return (mi_cols + decision_cell_mi - 1) / decision_cell_mi;
    }

    [[nodiscard]] int sb_rows() const {
        return superblock_mi > 0 ? (mi_rows + superblock_mi - 1) / superblock_mi : 0;
    }

    [[nodiscard]] int sb_cols() const {
        return superblock_mi > 0 ? (mi_cols + superblock_mi - 1) / superblock_mi : 0;
    }

    // The exact answer for `key`, null when there is none.
    [[nodiscard]] DecisionAnswer const* find(DecisionKey const& key) const;
    // The cell holding (mi_row, mi_col), null without a coarse layer or outside it.
    [[nodiscard]] DecisionCell const* cell(int mi_row, int mi_col) const;
    [[nodiscard]] SuperblockCell const* superblock(int sb_row, int sb_col) const;
    // The motion field's vector at (mi_row, mi_col) in reference `ref`; none without a motion
    // field, outside it, where it holds `no_motion` or a vector outside the coded range.
    [[nodiscard]] std::optional<Mv> motion_at(int mi_row, int mi_col, int ref) const;

    friend bool operator==(DecisionMap const&, DecisionMap const&) = default;
};

// One picture's map, as a file of maps holds it: "SVTDMAP2", then per picture its display
// order and its map, every integer little-endian (see decision_map.cpp for the layout).
struct PictureMap {
    int64_t display_order = 0;
    DecisionMap map;

    friend bool operator==(PictureMap const&, PictureMap const&) = default;
};

// The maps of a stream by display order, one per picture. Reading it is thread safe.
class DecisionMapSource {
  public:
    DecisionMapSource() = default;
    DecisionMapSource(DecisionMapSource const&) = delete;
    DecisionMapSource(DecisionMapSource&&) = delete;
    DecisionMapSource& operator=(DecisionMapSource const&) = delete;
    DecisionMapSource& operator=(DecisionMapSource&&) = delete;
    virtual ~DecisionMapSource() = default;

    // The map of the picture, null when it has none. Lives as long as the source.
    [[nodiscard]] virtual DecisionMap const* map(int64_t display_order) const = 0;
};

// Maps held in memory, one per picture: what a file of maps reads into.
class StoredDecisionMaps final : public DecisionMapSource {
  public:
    explicit StoredDecisionMaps(std::vector<PictureMap> pictures);

    [[nodiscard]] DecisionMap const* map(int64_t display_order) const override;

  private:
    std::vector<PictureMap> pictures_;
};

// The `map` policy: exact answers first, then the coarse layer, then `fallback`.
class MapPolicy final : public CandidatePolicy {
  public:
    // `reproducibility` is the class of whatever filled the maps; the run is reproducible only
    // if the maps and the fallback are.
    MapPolicy(std::shared_ptr<CandidatePolicy const> fallback, Reproducibility maps)
        : fallback_(std::move(fallback))
        , maps_(maps) {}

    [[nodiscard]] Reproducibility reproducibility() const override;
    [[nodiscard]] SuperblockPrior superblock(SuperblockFeatures const& features) const override;
    [[nodiscard]] PartitionCandidates partitions(PartitionFeatures const& features) const override;
    [[nodiscard]] bool stop_after_none(
        PartitionFeatures const& features,
        PartitionNoneResult const& none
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

  private:
    std::shared_ptr<CandidatePolicy const> fallback_;
    Reproducibility maps_;
};

// The answers of each kind as a `DecisionAnswer`, and back. Values the syntax has no meaning
// for are dropped on the way back.
[[nodiscard]] DecisionAnswer to_answer(SuperblockPrior prior);
[[nodiscard]] DecisionAnswer to_answer(PartitionCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(LumaModeCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(ChromaModeCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(CflCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(MrlCandidates const& candidates);
[[nodiscard]] CflCandidates cfl_choices_of(DecisionAnswer const& answer);
[[nodiscard]] DecisionAnswer to_answer(TxPartitionCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(TxTypeCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(IstCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(InterReferenceCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(MotionCentres const& centres);
[[nodiscard]] MotionCentres motion_centres_of(DecisionAnswer const& answer);
// A pair as one byte: first * refs_per_frame + second.
[[nodiscard]] DecisionAnswer to_answer(CompoundCandidates const& candidates);
[[nodiscard]] CompoundCandidates compound_references_of(DecisionAnswer const& answer);

void append_picture_map(std::vector<uint8_t>& out, PictureMap const& picture);
[[nodiscard]] std::vector<uint8_t> decision_map_file_header();
// Parses a whole file. The error is a message for the user.
[[nodiscard]] std::expected<std::vector<PictureMap>, std::string> parse_decision_maps(
    std::span<uint8_t const> bytes
);

} // namespace nyav2
