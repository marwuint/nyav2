#include "Codec/segmentation.hpp"

#include "Codec/picture_control.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

constexpr std::array aq_offsets{0, -4, 4, -8, 8};
constexpr int last_aq_id = static_cast<int>(aq_offsets.size()) - 1;

[[nodiscard]] size_t segment_position(int row, int col, int stride) {
    return (static_cast<size_t>(row) * static_cast<size_t>(stride)) + static_cast<size_t>(col);
}

// AV2 spec 5.20.5.8 and 8.3.2. No neighbour crosses a tile boundary.
[[nodiscard]] InterSegmentSyntax segment_neighbours_for_block(
    std::span<SegmentCell const> map,
    int stride,
    TileMiBounds bounds,
    IntraBlockSyntax& block
) {
    int const row = block.mi_row;
    int const col = block.mi_col;
    block.tools.segmentation_enabled = true;
    block.tools.last_active_segid = last_aq_id;
    InterSegmentSyntax temporal;
    if (row > bounds.row_begin) {
        auto const above = map[segment_position(row - 1, col, stride)];
        block.segment_neighbours.above = above.id;
        temporal.pred_context += above.predicted ? 1 : 0;
    }
    if (col > bounds.col_begin) {
        auto const left = map[segment_position(row, col - 1, stride)];
        block.segment_neighbours.left = left.id;
        temporal.pred_context += left.predicted ? 1 : 0;
        if (row > bounds.row_begin) {
            block.segment_neighbours.above_left =
                map[segment_position(row - 1, col - 1, stride)].id;
        }
    }
    return temporal;
}

// AV2 spec 5.20.7.2 and 5.20.7.4. Store the actual id, including the spatial
// predictor a skipped block inherits, over the on-screen part of the block.
void map_segment_block(
    SequenceControl const& sequence,
    PictureControl& picture,
    IntraBlockSyntax& block,
    InterSegmentSyntax& temporal
) {
    auto& map = picture.reference->segments;
    auto const ref = picture.frame.derived.derived_primary_ref_frame;
    int const end_row = std::min(sequence.mi_rows, block.mi_row + block_height_mi(block.size));
    int const end_col = std::min(sequence.mi_cols, block.mi_col + block_width_mi(block.size));
    if (block.skip) {
        block.segment_id = predict_segment_id(block.segment_neighbours).pred;
    } else if (ref != primary_ref_none) {
        auto const& previous = picture.references[ref]->segments;
        temporal.predicted = last_aq_id;
        for (int row = block.mi_row; row < end_row; ++row) {
            for (int col = block.mi_col; col < end_col; ++col) {
                temporal.predicted = std::min<int>(
                    temporal.predicted,
                    previous[segment_position(row, col, sequence.mi_cols)].id
                );
            }
        }
        temporal.seg_id_predicted = block.segment_id == temporal.predicted;
    }
    SegmentCell const cell{
        .id = static_cast<uint8_t>(block.segment_id),
        .predicted = temporal.seg_id_predicted,
    };
    for (int row = block.mi_row; row < end_row; ++row) {
        std::fill_n(
            map.begin()
                + static_cast<ptrdiff_t>(segment_position(row, block.mi_col, sequence.mi_cols)),
            end_col - block.mi_col,
            cell
        );
    }
}

struct SegmentCosts {
    int64_t delta = 0;
    int64_t spatial = 0;
    int64_t temporal = 0;
};

// One traversal in final coding order. The three alternatives have independent
// CDFs. The tile's saved context is scratch until entropy coding starts.
void measure_segment_tile(
    SequenceControl const& sequence,
    PictureControl& picture,
    TileRect const& tile,
    SegmentCosts& costs
) {
    auto& coding = *picture.coding;
    FrameContext& fc = coding.tile_cdfs.front();
    fc.seg = coding.initial_cdfs->seg;
    fc.delta_q_cdf = coding.initial_cdfs->delta_q_cdf;
    auto spatial = fc.seg;
    TileMiBounds const bounds = tile_mi_bounds(sequence, tile);
    int current = picture.qindex;
    for (int row = tile.sb_row_begin; row < tile.sb_row_end; ++row) {
        for (int col = tile.sb_col_begin; col < tile.sb_col_end; ++col) {
            auto const sb = static_cast<size_t>(sequence.superblock_index(row, col));
            auto const& superblock = coding.superblocks[sb];
            auto const& q = picture.superblock_quantizers[sb];
            auto const* const id = std::ranges::find(aq_offsets, q.qindex - picture.qindex);
            NY_ASSERT(id != aq_offsets.end());
            size_t next = 0;
            auto choose = [&](PartitionBlock const&) {
                return superblock.partitions[next++];
            };
            auto leaf = [&](PartitionBlock const& place) {
                auto const* info =
                    coding.mode_info.find(PlaneGroup::Luma, place.mi_row, place.mi_col);
                NY_ASSERT(info != nullptr);
                IntraBlockSyntax block;
                block.tree = place.tree_type;
                block.mi_row = place.mi_row;
                block.mi_col = place.mi_col;
                block.size = place.size;
                block.skip = info->skip;
                block.tools.sb_size = sequence.superblock_size;
                block.tools.delta_q_present = true;
                if (delta_qindex_coded(block)) {
                    CostCounter counter(Adaptation::Committed);
                    block.filters.delta_qindex =
                        (q.qindex - current) / static_cast<int>(1U << *picture.delta_q_res);
                    write_block_filters(counter, fc, block);
                    costs.delta += counter.rate().value;
                    current = q.qindex;
                }
                block.segment_id = static_cast<int>(id - aq_offsets.begin());
                auto temporal = segment_neighbours_for_block(
                    picture.reference->segments,
                    sequence.mi_cols,
                    bounds,
                    block
                );
                map_segment_block(sequence, picture, block, temporal);
                if (block.skip) {
                    return;
                }
                CostCounter plain(Adaptation::Committed);
                std::swap(spatial, fc.seg);
                write_segment_id(plain, fc, block, false);
                std::swap(spatial, fc.seg);
                costs.spatial += plain.rate().value;
                CostCounter predicted(Adaptation::Committed);
                predicted.encode_flag(
                    temporal.seg_id_predicted,
                    fc.seg.pred_cdf[static_cast<size_t>(temporal.pred_context)]
                );
                if (!temporal.seg_id_predicted) {
                    write_segment_id(predicted, fc, block, false);
                }
                costs.temporal += predicted.rate().value;
            };
            // Separate trees carry segment ids only on the luma walk.
            if (!superblock.sdp_nodes.empty()) {
                for (SdpNode const& node : superblock.sdp_nodes) {
                    if (node.partition == PartitionType::None
                        && node.block.tree_type != TreeType::Chroma) {
                        leaf(node.block);
                    }
                }
                continue;
            }
            walk_partition(
                partition_picture(sequence),
                superblock_root(sequence, picture.is_intra(), row, col),
                choose,
                leaf
            );
        }
    }
}

} // namespace

SegmentationInfo aq_segment_table() {
    SegmentationInfo table;
    table.allow_seg_info_change = false;
    for (size_t i = 1; i < aq_offsets.size(); ++i) {
        table.segments[i].alt_q = static_cast<int16_t>(aq_offsets[i]);
    }
    return table;
}

void choose_aq_segments(SequenceControl const& sequence, PictureControl& picture) {
    auto const mode = sequence.lookahead_tools.aq_segments;
    if (mode == AqSegments::Off) {
        return;
    }
    auto& map = picture.reference->segments;
    // Keep every segment lossy. A caller's decision map always uses its own lattice.
    if (!picture.delta_q_res || picture.qindex <= 8
        || superblock_layer(sequence, picture).data() != picture.superblock_priors.data()) {
        std::ranges::fill(map, SegmentCell{});
        return;
    }
    bool const inter = picture.frame.derived.derived_primary_ref_frame != primary_ref_none;
    SegmentCosts costs;
    // Two delta_q_res bits against update_map and temporal_update when signalled.
    costs.delta = Rate::bits(2).value;
    // With matrices, segmentation also signals pic_qm_num_minus_1.
    int const flags = (inter ? 2 : 0) + (sequence.decisions.qm ? 2 : 0);
    costs.spatial = costs.temporal = Rate::bits(flags).value;
    for (auto const& tile : sequence.tiles) {
        measure_segment_tile(sequence, picture, tile, costs);
    }
    bool const forced = mode == AqSegments::On;
    bool const temporal = inter && (forced || costs.temporal < costs.spatial);
    if (!forced && costs.delta <= (temporal ? costs.temporal : costs.spatial)) {
        std::ranges::fill(map, SegmentCell{});
        return;
    }
    picture.delta_q_res.reset();
    picture.segmentation = {.segments = aq_segment_table().segments, .temporal_update = temporal};
    picture.segment_primary = picture.frame.derived.derived_primary_ref_frame;
    // AV2 spec 7.17.6. A skipped leaf has no residual but deblocks at its inferred segment's
    // qindex.
    auto& coding = *picture.coding;
    for (int row = 0; row < sequence.mi_rows; ++row) {
        for (int col = 0; col < sequence.mi_cols; ++col) {
            auto const* info = coding.mode_info.find(PlaneGroup::Luma, row, col);
            if (info != nullptr && info->skip && std::cmp_equal(info->mi_row, row)
                && std::cmp_equal(info->mi_col, col)) {
                int const q = picture.qindex
                              + aq_offsets[map[segment_position(row, col, sequence.mi_cols)].id];
                record_filter_block(
                    sequence,
                    coding.filters.facts,
                    {.mi_row = row, .mi_col = col, .size = info->size},
                    q,
                    true
                );
            }
        }
    }
}

InterSegmentSyntax segment_syntax(
    SequenceControl const& sequence,
    PictureControl const& picture,
    TileMiBounds bounds,
    IntraBlockSyntax& block
) {
    auto const& map = picture.reference->segments;
    auto temporal = segment_neighbours_for_block(map, sequence.mi_cols, bounds, block);
    auto const cell = map[segment_position(block.mi_row, block.mi_col, sequence.mi_cols)];
    block.segment_id = cell.id;
    // A tile recoded from another primary reference must send the ids explicitly.
    // No neighbour then has a predicted id, so every prediction flag uses context 0.
    if (picture.segment_primary != picture.frame.derived.derived_primary_ref_frame) {
        return {};
    }
    temporal.seg_id_predicted =
        picture.segmentation && picture.segmentation->temporal_update && cell.predicted;
    if (temporal.seg_id_predicted) {
        temporal.predicted = cell.id;
    }
    return temporal;
}

} // namespace nyav2
