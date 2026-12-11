#include "Codec/decision_search.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

RdCost SuperblockSearch::search_leaf(PartitionBlock const& block, RdCost bound, LeafOutcome& out) {
    NY_ASSERT(is_coded_block(partition_picture_, block));
    BlockFeatures const features = block_features(block);
    if (inter_ == nullptr) {
        return search_intra(block, features, infeasible_cost, bound, out);
    }
    push_checkpoint(block, 0, planes_);
    bool saved = false;
    RdCost best = infeasible_cost;
    if (picture_.features.intra_after_inter != 0) {
        // Inter first: the intra search is bounded by the best inter cost, which also competes
        // with the luma modes in its plain-transform stage.
        search_inter(block, features, bound, best, out, saved);
        restore_checkpoint();
        LeafOutcome intra;
        RdCost const limit = std::min(bound, best);
        RdCost const cost = search_intra(block, features, best, limit, intra);
        if (cost < limit) {
            best = cost;
            out = intra;
            keep_best(saved, block, 0, planes_);
        }
    } else {
        best = search_intra(block, features, infeasible_cost, bound, out);
        if (best < infeasible_cost) {
            keep_best(saved, block, 0, planes_);
        }
        search_inter(block, features, bound, best, out, saved);
    }
    if (saved) {
        take_best();
    } else {
        restore_checkpoint();
    }
    pop_checkpoint();
    return saved ? best : infeasible_cost;
}

RdCost SuperblockSearch::search_intra(
    PartitionBlock const& block,
    BlockFeatures const& features,
    RdCost inter_cost,
    RdCost bound,
    LeafOutcome& out
) {
    LumaChoice const luma = search_luma(block, features, inter_cost, bound);
    if (luma.cost >= infeasible_cost) {
        return infeasible_cost;
    }
    out = {
        .leaf =
            {
                .luma = luma.luma,
                .uv = UvPredictionMode::Dc,
                .tx_partition = luma.partition,
                .luma_tx = luma.tx,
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
        out.leaf.cfl = chroma.cfl;
        out.leaf.chroma_trellis = chroma.trellis;
        out.has_coefficients = out.has_coefficients || chroma.has_coefficients;
        chroma_cost = chroma.cost;
    }
    finish_block(block, out.leaf);
    return luma.cost + chroma_cost;
}

bool SuperblockSearch::inside(PartitionBlock const& block) const {
    return block.mi_row < sequence_.mi_rows && block.mi_col < sequence_.mi_cols;
}

bool SuperblockSearch::own_chroma(ChromaState state) {
    return state.has_chroma && !state.chroma_offset;
}

PartitionBlock SuperblockSearch::child(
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

PartitionSet SuperblockSearch::legal_partitions(PartitionBlock const& block) const {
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

RdCost SuperblockSearch::apply(PartitionBlock const& block) {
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

RdCost SuperblockSearch::try_partition(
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
        return block_cost >= infeasible_cost || total + block_cost >= bound ? infeasible_cost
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

RdCost SuperblockSearch::search(PartitionBlock const& block, int depth, int rect_depth) {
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
        RdCost const total = try_partition(block, partition, depth, rect_depth, best_cost, leaf);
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

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
