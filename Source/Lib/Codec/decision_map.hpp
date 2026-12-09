#pragma once

#include "Codec/candidate_policy.hpp"
#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <inplace_vector>
#include <memory>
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
//     and an empty slot for a motion field;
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
};

inline constexpr size_t decision_kind_count = 6;

[[nodiscard]] constexpr size_t to_index(DecisionKind kind) {
    return static_cast<size_t>(kind);
}

// One decision point of one picture. `sub` tells apart the decision points of one block:
//   tx partition: the IntraJointMode of the luma mode it is asked for;
//   tx type: that joint mode | tx partition << 8 | transform block index << 12.
struct DecisionKey {
    DecisionKind kind = DecisionKind::Superblock;
    BlockSize size = BlockSize::Invalid;
    uint16_t mi_row = 0;
    uint16_t mi_col = 0;
    uint16_t sub = 0;

    friend constexpr auto operator<=>(DecisionKey const&, DecisionKey const&) = default;
};

[[nodiscard]] inline uint16_t tx_partition_sub(LumaMode luma) {
    return static_cast<uint16_t>(luma_joint_mode(luma.mode, luma.angle_delta));
}

[[nodiscard]] inline uint16_t tx_type_sub(LumaMode luma, TxPartition partition, int index) {
    return static_cast<uint16_t>(
        static_cast<unsigned>(luma_joint_mode(luma.mode, luma.angle_delta))
        | (static_cast<unsigned>(partition) << 8U) | (static_cast<unsigned>(index) << 12U)
    );
}

// A policy's answer in a form every decision point shares: the candidates as the numbers
// the syntax codes (PartitionType, IntraJointMode, UVMode, TxPartition or TxType; the lambda
// scale for a superblock).
struct DecisionAnswer {
    std::inplace_vector<uint8_t, luma_joint_mode_count> candidates;
    uint8_t exact_count = all_candidates;
    uint8_t refine_count = all_candidates;
    EarlyExit early_exit = EarlyExit::None;

    friend bool operator==(DecisionAnswer const&, DecisionAnswer const&) = default;
};

struct DecisionEntry {
    DecisionKey key;
    DecisionAnswer answer;

    friend bool operator==(DecisionEntry const&, DecisionEntry const&) = default;
};

// No entry in a grid cell.
inline constexpr uint8_t no_entry = 255;

// The coarse layer for one 8x8 luma cell.
struct DecisionCell {
    // Log2 of the side of the block the cell should be coded in, 2 (4x4) to 6 (64x64);
    // `no_entry` for none.
    uint8_t block_log2 = no_entry;
    // IntraJointModes to try, best first; `no_entry` ends the list.
    std::array<uint8_t, 4> luma_modes{no_entry, no_entry, no_entry, no_entry};
    // Luma transform types to try, best first; `no_entry` ends the list.
    std::array<uint8_t, 2> tx_types{no_entry, no_entry};

    friend bool operator==(DecisionCell const&, DecisionCell const&) = default;
};

// The coarse layer for one superblock.
struct SuperblockCell {
    // The superblock's lambda in sixteenths of the picture's, 1 to 255; `no_entry` for none.
    uint8_t lambda_scale_q4 = no_entry;
    // A quantizer index offset. Carried, not applied: it needs delta_q syntax the encoder does
    // not write yet.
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
    // A motion vector per 8x8 cell for inter pictures; empty (the encoder codes none yet).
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

    friend bool operator==(DecisionMap const&, DecisionMap const&) = default;
};

// One picture's map, as a file of maps holds it: "SVTDMAP1", then per picture its display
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
    [[nodiscard]] LumaModeCandidates luma_modes(LumaModeFeatures const& features) const override;
    [[nodiscard]] ChromaModeCandidates chroma_modes(
        ChromaModeFeatures const& features
    ) const override;
    [[nodiscard]] TxPartitionCandidates tx_partitions(
        TxPartitionFeatures const& features
    ) const override;
    [[nodiscard]] TxTypeCandidates tx_types(TxTypeFeatures const& features) const override;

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
[[nodiscard]] DecisionAnswer to_answer(TxPartitionCandidates const& candidates);
[[nodiscard]] DecisionAnswer to_answer(TxTypeCandidates const& candidates);

void append_picture_map(std::vector<uint8_t>& out, PictureMap const& picture);
[[nodiscard]] std::vector<uint8_t> decision_map_file_header();
// Parses a whole file. The error is a message for the user.
[[nodiscard]] std::expected<std::vector<PictureMap>, std::string> parse_decision_maps(
    std::span<uint8_t const> bytes
);

} // namespace nyav2
