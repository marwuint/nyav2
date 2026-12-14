#include "Codec/mode_decision.hpp"

#include "Codec/bawp_search.hpp"
#include "Codec/decision_search.hpp"
#include "Codec/global_motion.hpp"
#include "Codec/inter_frame.hpp"
#include "Codec/tip_prediction.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

namespace nyav2 {

namespace {

[[nodiscard]] uint64_t mix(uint64_t x) {
    // splitmix64's finalizer.
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

} // namespace

ModeDecisionScratch::ModeDecisionScratch(SequenceControl const& sequence)
    : buffers_(
          std::make_unique<Buffers>(
              static_cast<size_t>(sequence.for_frame(false).superblock_size_mi),
              sequence.format
          )
      ) {}

ModeDecisionScratch::ModeDecisionScratch(ModeDecisionScratch&&) noexcept = default;
ModeDecisionScratch& ModeDecisionScratch::operator=(ModeDecisionScratch&&) noexcept = default;
ModeDecisionScratch::~ModeDecisionScratch() = default;

void prepare_mode_decision(
    SequenceControl const& sequence,
    PictureControl& picture,
    MotionFieldScratch& scratch
) {
    prepare_intra_picture(sequence, picture);
    picture.lambda = lambda_factors(sequence.lambda, picture.type, picture.temporal_layer);
    picture.rdmult =
        apply_lambda_factor(rd_multiplier(picture.qindex, sequence.bit_depth), picture.lambda.mode);
    picture.inter.reset();
    if (picture.screen_content) {
        picture.coding->palettes.resize(area(sequence.mi_cols, sequence.mi_rows));
    }
    if (picture.frame.allow_intrabc) {
        picture.coding->copies.build(picture.source.coded_plane(0));
        reset_motion_field(picture.coding->motion_field, sequence.mi_rows, sequence.mi_cols);
    }
    if (!picture.is_intra()) {
        if (sequence.inter_tools.bawp) {
            ConstPlaneView const current = std::as_const(picture.source).coded_plane(0);
            picture.frame.inter.allow_bawp =
                std::ranges::any_of(picture.references, [&](auto const& ref) {
                    return brightness_change(
                        current,
                        ref->reconstruction().coded_plane(0),
                        sequence.bit_depth
                    );
                });
        }
        if (sequence.inter_tools.global_motion) {
            choose_global_motion(picture);
        }
        picture.inter = make_inter_frame(sequence, picture, scratch, picture.coding->motion_field);
        if (sequence.inter_tools.tip) {
            choose_tip_reference(sequence, picture, scratch);
        }
    }
    DecisionConfig const& config = sequence.decisions;
    picture.decision_map = config.maps != nullptr && config.policy == PolicyKind::Map
                               ? config.maps->map(picture.display_order)
                               : nullptr;
    auto const superblocks = static_cast<size_t>(sequence.superblock_count());
    bool const collect = config.sink != nullptr;
    picture.decision_log.resize(collect && config.log ? superblocks : 0);
    picture.recorded_answers.resize(collect && config.record ? superblocks : 0);
    bool const labels = config.label_per_mille > 0 || config.label_intra_per_mille > 0;
    picture.search_labels.resize(collect && labels ? superblocks : 0);
}

void decide_superblock(
    SequenceControl const& sequence,
    PictureControl& picture,
    ModeDecisionScratch& scratch,
    int sb_row,
    int sb_col
) {
    decision::SuperblockSearch(sequence, picture, scratch.buffers(), sb_row, sb_col).run();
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

bool label_sampled(
    DecisionConfig const& config,
    bool intra_picture,
    int64_t display_order,
    int sb_index
) {
    int const per_mille = intra_picture && config.label_intra_per_mille >= 0
                              ? config.label_intra_per_mille
                              : config.label_per_mille;
    if (config.sink == nullptr || per_mille <= 0) {
        return false;
    }
    uint64_t const hash =
        mix(config.label_seed ^ mix(static_cast<uint64_t>(display_order))
            ^ mix(uint64_t{0x1ABE1} + static_cast<uint64_t>(sb_index)));
    return hash % 1000U < static_cast<uint64_t>(per_mille);
}

void keep_superblock_rates(SequenceControl const& sequence, PictureControl& picture) {
    picture.superblock_rates.clear();
    if (sequence.decisions.sink == nullptr) {
        return;
    }
    for (SuperblockState const& superblock : std::span{picture.coding->superblocks}.first(
             static_cast<size_t>(sequence.superblock_count())
         )) {
        picture.superblock_rates.push_back({
            .cost = superblock.cost,
            .estimated = superblock.estimated_rate,
            .exact = superblock.exact_rate,
            .committed = superblock.committed_rate,
            .written = superblock.written_rate,
        });
    }
    picture.decided_blocks = picture.coding->mode_info.blocks(PlaneGroup::Luma);
}

PictureDecisions collect_decisions(SequenceControl const& sequence, PictureControl& picture) {
    PictureDecisions out{
        .display_order = picture.display_order,
        .reproducibility = sequence.reproducibility(),
        .log = {},
        .map = std::nullopt,
        .labels = {},
        .superblocks = std::move(picture.superblock_rates),
        .blocks = std::move(picture.decided_blocks),
    };
    picture.superblock_rates.clear();
    picture.decided_blocks.clear();
    for (std::vector<DecisionRecord>& records : picture.decision_log) {
        std::ranges::move(records, std::back_inserter(out.log));
        records.clear();
    }
    for (LabelRows& rows : picture.search_labels) {
        for (size_t kind = 0; kind < label_kind_count; ++kind) {
            out.labels.rows[kind].append_range(rows.rows[kind]);
        }
        rows.clear();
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
