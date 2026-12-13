#include "Codec/picture_control.hpp"

#include "Codec/block_walk.hpp"
#include "Codec/motion_estimation.hpp"
#include "Codec/tpl.hpp"

#include <algorithm>
#include <bit>
#include <memory>
#include <utility>

namespace nyav2 {

namespace {

// Tiles whose final CDFs the frame's saved CDFs come from (AV2 spec 8.2.4): 1 << numLog2 when
// they are averaged, else the one context_update_tile_id names.
[[nodiscard]] size_t saved_cdf_tiles(SequenceControl const& sequence) {
    if (sequence.cdf_averaging != CdfAveraging::Tiles) {
        return 1;
    }
    int const tiles_log2 = std::min(3, std::bit_width(sequence.tiles.size()) - 1);
    return size_t{1} << static_cast<unsigned>(tiles_log2);
}

} // namespace

namespace {

[[nodiscard]] MotionPyramid luma_pyramid(SequenceControl const& sequence) {
    int const width = sequence.mi_cols * 4;
    int const height = sequence.mi_rows * 4;
    return MotionPyramid::create(
        width,
        height,
        motion_pyramid_levels(width, height),
        sequence.border
    );
}

} // namespace

ReferenceEntry::ReferenceEntry(SequenceControl const& sequence)
    : pyramid_(luma_pyramid(sequence))
    , cdfs_(std::make_unique<FrameContext>()) {
    if (sequence.lookahead_tools.aq_segments != AqSegments::Off) {
        segments.resize(
            static_cast<size_t>(sequence.mi_rows) * static_cast<size_t>(sequence.mi_cols)
        );
    }
    motion_field_.width8 = sequence.mi_cols / 2;
    motion_field_.height8 = sequence.mi_rows / 2;
    motion_field_.mvs.resize(
        static_cast<size_t>(motion_field_.width8) * static_cast<size_t>(motion_field_.height8)
    );
}

DecisionContexts::DecisionContexts(SequenceControl const& sequence)
    : above_sizes(
          static_cast<size_t>(sequence.for_frame(false).sb_cols)
          * static_cast<size_t>(sequence.for_frame(false).superblock_size_mi)
      )
    , left_sizes(
          static_cast<size_t>(sequence.for_frame(false).sb_rows)
          * static_cast<size_t>(sequence.for_frame(false).superblock_size_mi)
      )
    , entropy(2 * static_cast<size_t>(sequence.sb_rows) * tile_column_count(sequence)) {
    auto const& tools = sequence.inter_tools;
    if (sequence.derived_tools.ref_mv_bank || tools.warp_mv || tools.warp_delta || tools.local_warp
        || tools.warp_extend) {
        // Only inter pictures use these banks. Their rows can be twice as
        // tall as those of the intra grid used to size the entropy pool.
        auto const& grid = sequence.for_frame(false);
        banks.resize(static_cast<size_t>(grid.sb_rows) * tile_column_count(grid));
    }
    for (int plane = 0; plane < plane_count(sequence.format); ++plane) {
        above_coefficients[static_cast<size_t>(plane)].resize(above_sizes.size());
        left_coefficients[static_cast<size_t>(plane)].resize(left_sizes.size());
    }
}

CodingState::CodingState(SequenceControl const& sequence, Picture cdef_frame)
    : mode_info(sequence.mi_rows, sequence.mi_cols)
    , superblocks(static_cast<size_t>(sequence.superblock_count()))
    , tiles(sequence.tiles.size())
    , tile_trial_bytes(sequence.tiles.size())
    , initial_cdfs(std::make_unique<FrameContext>())
    , tile_cdfs(saved_cdf_tiles(sequence))
    , filters(sequence, std::move(cdef_frame))
    , decisions(sequence) {
    if (sequence.intrabc) {
        copies.reserve(sequence.mi_rows, sequence.mi_cols);
    }
    // A superblock codes at most one coefficient per sample, and its tree has fewer nodes
    // than twice its 4x4 units.
    auto const large_count = static_cast<size_t>(sequence.for_frame(false).superblock_count());
    for (size_t i = 0; i < superblocks.size(); ++i) {
        SuperblockState& superblock = superblocks[i];
        auto const side =
            static_cast<size_t>(sequence.for_frame(i >= large_count).superblock_size_mi);
        auto const units = side * side;
        size_t samples = units * 16;
        // A transform block is 4x4 samples of its plane or more.
        size_t tx_blocks = units;
        if (sequence.format != ChromaFormat::Yuv400) {
            int const shift = subsampling_x(sequence.format) + subsampling_y(sequence.format);
            samples += 2 * ((units * 16) >> static_cast<unsigned>(shift));
            size_t const chroma_units = units >> static_cast<unsigned>(shift);
            tx_blocks += 2 * chroma_units;
            if (sequence.sdp != 0) {
                // Both trees start from a layout with at least one 4x4
                // chroma unit per leaf. Either tree has fewer than twice
                // that many nodes, including the branches at frame edges.
                superblock.sdp_nodes.reserve(4 * chroma_units);
            }
        }
        superblock.partitions.reserve(2 * units);
        superblock.eobs.reserve(tx_blocks);
        superblock.coefficients.reserve(samples);
        superblock.tx_types.reserve(units);
        if (sequence.enable_cctx) {
            superblock.cctx_types.reserve((tx_blocks - units) / 2);
        }
        // Inter leaves cannot be 4x4. Own chroma also excludes 4x8
        // and 8x4 in 4:2:0.
        superblock.inter_modes.reserve(units / (sequence.format == ChromaFormat::Yuv420 ? 4 : 2));
        if (sequence.intrabc) {
            superblock.copy_modes.reserve(units / 4);
        }
    }
}

PaletteChoice const& CodingState::palette_at(int row, int col) const {
    auto const* info = mode_info.find(PlaneGroup::Luma, row, col);
    NY_ASSERT(info != nullptr);
    return palettes[mode_info.cell(info->mi_row, info->mi_col)];
}

void CodingState::recycle() {
    mode_info.reset();
    for (SuperblockState& superblock : superblocks) {
        superblock.partitions.clear();
        superblock.sdp_nodes.clear();
        superblock.eobs.clear();
        superblock.coefficients.clear();
        superblock.tx_types.clear();
        superblock.cctx_types.clear();
        superblock.inter_modes.clear();
        superblock.copy_modes.clear();
        superblock.cost = 0;
        superblock.estimated_rate = {};
        superblock.committed_rate = {};
        superblock.exact_rate = {};
        superblock.written_rate = {};
        superblock.digest = 0;
    }
    for (std::vector<uint8_t>& tile : tiles) {
        tile.clear();
    }
    filters.recycle();
}

PictureControl::PictureControl(SequenceControl const& sequence, Picture source_in, int slot_in)
    : slot(slot_in)
    , source(std::move(source_in))
    , cfl_filter(sequence.cfl_filter.value_or(CflFilter::Default))
    , intra_edges(sequence.intra_edges.value_or(IntraEdges{}))
    , sb_activity(static_cast<size_t>(sequence.superblock_count()))
    , source_pyramid(luma_pyramid(sequence))
    , tpl(tpl_layout(sequence))
    , first_pass(first_pass_layout(sequence.mi_cols * 4, sequence.mi_rows * 4)) {
    rate_horizon.reserve(rate_horizon_capacity(sequence));
    // Allocated once with the picture, so that coding it allocates neither.
    auto const superblocks = static_cast<size_t>(sequence.superblock_count());
    superblock_quantizers.reserve(superblocks);
    if (sequence.lookahead_tools.delta_q
        && (sequence.picture_features({}).temporal_aq != 0
            || sequence.picture_features({.is_intra = false}).temporal_aq != 0)) {
        sb_change.resize(superblocks);
    }
    if (sequence.lookahead_tools.aq || !sb_change.empty()
        || (tpl_enabled(sequence)
            && (sequence.lookahead_tools.tpl_superblocks
                || sequence.lookahead_tools.tpl_bounded))) {
        superblock_priors.reserve(superblocks);
    }
}

void PictureControl::recycle() {
    display_order = -1;
    std::ranges::fill(sb_activity, 0);
    std::ranges::fill(sb_change, 0);
    force_key = false;
    lookahead_sources.clear();
    tpl.references.clear();
    tpl.analysed = false;
    tpl.inherited.clear();
    tpl.damped.clear();
    std::ranges::fill(tpl.filter_error, uint8_t{255});
    filter_neighbours.clear();
    following = {};
    noise_q8 = -1;
    filter_buffer.reset();
    first_pass.clear();
    scene_cut = false;
    rate_horizon.clear();
    base_qp.reset();
    decode_order = -1;
    plan = {};
    type = FrameType::Key;
    temporal_layer = 0;
    features = {};
    qindex = 0;
    frame = {};
    references.clear();
    reference.reset();
    coding.reset();
    reconstruction.reset();
    quantizer = {};
    lambda = {};
    rdmult = 0;
    decision_map = nullptr;
    delta_q_res.reset();
    segmentation.reset();
    segment_primary = primary_ref_none;
    superblock_quantizers.clear();
    superblock_priors.clear();
    inter.reset();
    for (std::vector<DecisionRecord>& records : decision_log) {
        records.clear();
    }
    for (std::vector<DecisionEntry>& entries : recorded_answers) {
        entries.clear();
    }
    for (LabelRows& rows : search_labels) {
        rows.clear();
    }
    superblock_rates.clear();
    decided_blocks.clear();
    temporal_unit.clear();
    digest = 0;
}

} // namespace nyav2
