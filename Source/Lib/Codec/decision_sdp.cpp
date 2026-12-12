#include "Codec/decision_search.hpp"

namespace nyav2::decision {

namespace {

// AV2 spec 5.20.3.1. A split that produces any side of four disables
// extended SDP for all descendants, including the larger siblings.
bool allows_extended_children(PartitionChildren const& children) {
    return std::ranges::all_of(children, [](PartitionChild const& part) {
        return block_width(part.size) > 4 && block_height(part.size) > 4;
    });
}

LumaMode luma_at(ModeInfoGrid const& grid, int row, int col) {
    BlockModeInfo const* const info = grid.find(PlaneGroup::Luma, row, col);
    NY_ASSERT(info != nullptr && !info->is_inter);
    return {.mode = static_cast<PredictionMode>(info->mode), .angle_delta = info->angle_delta};
}

} // namespace

// ChromaPartitionKnown: inherit NONE, or the first split if all the
// children split in the perpendicular direction.
bool SuperblockSearch::follows_luma(PartitionBlock const& block) const {
    PartitionType const top = cached(block)->partition;
    std::inplace_vector<PartitionType, 4> children;
    if (top != PartitionType::None) {
        size_t const count = partition_children(top, block.size).size();
        for (size_t i = 0; i < count; ++i) {
            PartitionBlock const part = child(block, top, i);
            if (inside(part)) {
                children.push_back(cached(part)->partition);
            }
        }
    }
    return chroma_follows_luma(top, children);
}

// The same bounded partition recursion as search and apply.
// NOLINTBEGIN(misc-no-recursion)
bool SuperblockSearch::intra_subtree(PartitionBlock const& block) const {
    CacheNode const& node = *cached(block);
    if (node.partition == PartitionType::None) {
        return !node.leaf.is_inter;
    }
    size_t const count = partition_children(node.partition, block.size).size();
    for (size_t i = 0; i < count; ++i) {
        PartitionBlock const part = child(block, node.partition, i);
        if (inside(part) && !intra_subtree(part)) {
            return false;
        }
    }
    return true;
}

// Use the shared search's layout and luma modes. Only the forced test level
// can turn an inter leaf into an intra leaf.
RdCost SuperblockSearch::sdp_luma(PartitionBlock const& block, LeafDecision leaf) {
    if (leaf.is_inter) {
        leaf = {};
    }
    leaf.uv = UvPredictionMode::Dc;
    place_block(block, leaf);
    Rate const mode = mode_info_rate(mode_syntax(block, leaf.luma, leaf.uv, false));
    Rate const tx = tx_size_rate(tx_syntax(block.size, leaf.tx_partition));
    LumaOutcome const luma =
        code_luma_blocks(block, {}, leaf.luma, leaf.tx_partition, &leaf.luma_tx, infeasible_cost);
    finish_block(block, leaf);
    return cost(mode + tx, 0) + luma.cost;
}

// AV2 spec 5.20.3.1. Only a 64x64 intra root starts two trees. In an
// inter picture an eligible partition may instead end with one chroma leaf.
RdCost SuperblockSearch::apply_sdp(PartitionBlock block, bool extended) {
    if (!inside(block)) {
        return 0;
    }
    bool const dual = inter_ == nullptr && block.tree_type == TreeType::Shared
                      && block.size == BlockSize::Block64x64;
    if (dual) {
        block.tree_type = TreeType::Luma;
    }
    CacheNode const& node = *cached(block);
    PartitionType const p = node.partition;
    PartitionSyntax const syntax = partition_syntax(block, p);
    bool const signal =
        extended && block.size != root_.size && extended_sdp_size_allowed(block.size, p);
    bool const region =
        signal && is_coded_block(partition_picture_, block)
        && is_valid(subsampled_size(block.size, partition_picture_.ss_x, partition_picture_.ss_y))
        && (sequence_.sdp == 3 || intra_subtree(block));
    NY_ASSERT(superblock_.sdp_nodes.size() < superblock_.sdp_nodes.capacity());
    superblock_.sdp_nodes.push_back({
        .block = block,
        .neighbours = syntax.neighbours,
        .partition = p,
        .signal_region = signal,
        .intra_region = region,
    });
    RdCost total = cost(partition_rate(syntax), 0);
    if (signal) {
        CostCounter estimate(Adaptation::Frozen);
        write_region_type(estimate, *buffers_.frozen, block.size, region);
        Rate const committed = buffers_.counter.region(running(), block.size, region);
        auto const exact = [&] {
            return buffers_.exact.region(block.size, region);
        };
        Rate const rate =
            sequence_.decisions.rate_model == RateModelKind::Exact ? exact() : estimate.rate();
        account(rate, committed, exact);
        total += cost(rate, 0);
    }
    if (p == PartitionType::None) {
        if (block.tree_type == TreeType::Luma) {
            total += sdp_luma(block, node.leaf);
            return dual ? total + sdp_chroma(block) : total;
        }
        if (large_block(block.size)) {
            LeafOutcome out{.leaf = node.leaf};
            return total + code_large(block, out);
        }
        return total + code_block(block, node.leaf);
    }
    if (region) {
        block.tree_type = TreeType::Luma;
        block.mixed_region = false;
    }
    PartitionChildren const parts = partition_children(p, block.size);
    bool const recurse = extended && !region && allows_extended_children(parts);
    for (size_t i = 0; i < parts.size(); ++i) {
        total += apply_sdp(child(block, p, i), recurse);
    }
    if (dual || region) {
        total += sdp_chroma(block);
    }
    return total;
}

// Search the luma split and a merge. The only possible chroma roots are
// NONE or the luma root itself, so CflAllowedInSdp is always true (5.20.3.1).
// After luma is committed its cache slots can hold the chroma decisions.
RdCost SuperblockSearch::chroma_tree(PartitionBlock const& block, bool replay) {
    if (!inside(block)) {
        return 0;
    }
    NY_ASSERT(cached(block) != nullptr);
    CacheNode& node = buffers_.nodes[buffers_.cache_slot[cache_cell(block)]];
    PartitionType const split = node.partition;
    bool const direct = inter_ != nullptr;
    NY_ASSERT(!replay || superblock_.sdp_nodes.size() < superblock_.sdp_nodes.capacity());
    auto const partition_cost = [&](PartitionType partition) {
        PartitionSyntax const syntax = partition_syntax(block, partition);
        if (replay) {
            superblock_.sdp_nodes.push_back(
                {.block = block, .neighbours = syntax.neighbours, .partition = partition}
            );
        }
        return direct ? RdCost{0} : cost(partition_rate(syntax), 0);
    };
    if (replay && split == PartitionType::None) {
        RdCost total = partition_cost(split);
        LeafDecision const& leaf = node.leaf;
        total += cost(mode_info_rate(mode_syntax(block, leaf.luma, leaf.uv, true, leaf.cfl)), 0);
        if (leaf.uv == UvPredictionMode::Cfl) {
            prepare_cfl(block, leaf.luma);
        }
        ChromaOutcome const chroma = code_chroma_blocks(
            block,
            leaf.luma,
            leaf.uv,
            infeasible_cost,
            leaf.chroma_trellis,
            leaf.cfl
        );
        total += chroma.cost;
        finish_chroma(block, {.uv = leaf.uv, .cfl = leaf.cfl});
        return total;
    }
    bool const merge = !replay
                       && (direct
                           || (is_coded_block(partition_picture_, block)
                               && is_codable(partition_syntax(block, PartitionType::None))));
    bool const divide =
        !direct && split != PartitionType::None && is_codable(partition_syntax(block, split));
    NY_ASSERT(merge || divide);
    RdCost best = infeasible_cost;
    BestState saved;
    if (merge && divide) {
        push_checkpoint(block, 1, planes_);
    }
    if (merge) {
        LumaMode const luma = luma_at(coding_.mode_info, block.mi_row, block.mi_col);
        best = partition_cost(PartitionType::None);
        ChromaChoice const chroma =
            search_chroma(block, block_features(block), luma, infeasible_cost);
        best += chroma.cost;
        finish_chroma(block, chroma);
        node.partition = PartitionType::None;
        node.leaf.luma = luma;
        node.leaf.uv = chroma.uv;
        node.leaf.cfl = chroma.cfl;
        node.leaf.chroma_trellis = chroma.trellis;
        if (divide) {
            keep_best(saved, block, 1, planes_);
            restore_checkpoint(saved);
        }
    }
    if (divide) {
        RdCost total = partition_cost(split);
        size_t const parts = partition_children(split, block.size).size();
        for (size_t i = 0; i < parts && total < best; ++i) {
            total += chroma_tree(child(block, split, i), replay);
        }
        if (total < best) {
            node.partition = split;
            best = total;
            if (merge) {
                keep_best(saved, block, 1, planes_);
            }
        }
    }
    if (merge && divide) {
        take_best(saved);
        pop_checkpoint();
    }
    return best;
}

// NOLINTEND(misc-no-recursion)

void SuperblockSearch::finish_chroma(PartitionBlock const& block, ChromaChoice const& choice) {
    auto const y = static_cast<size_t>(block.mi_row - root_.mi_row);
    auto const x = static_cast<size_t>(block.mi_col - root_.mi_col);
    update_partition_context(
        std::span{context_.above_sizes}.subspan(x),
        std::span{context_.left_sizes}.subspan(y),
        block.size
    );
    if (final_) {
        BlockModeInfo& uv = coding_.mode_info.place(
            PlaneGroup::Chroma,
            {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
        );
        uv.uv_mode = static_cast<uint8_t>(choice.uv);
        uv.cfl = choice.cfl;
    }
    unsigned const flags = flag_if(is_smooth(choice.uv), CellFlag::UvSmooth)
                           | flag_if(choice.uv == UvPredictionMode::Cfl, CellFlag::UvCfl);
    for (int r = 0; r < block_height_mi(block.size); ++r) {
        int const row = block.mi_row + r;
        for (int c = 0; c < block_width_mi(block.size); ++c) {
            int const col = block.mi_col + c;
            auto& cell = context_.flags[grid(row, col)];
            cell = static_cast<uint8_t>(cell | flags);
            context_
                .coded[((y + static_cast<size_t>(r)) * max_sb_mi) + x + static_cast<size_t>(c)] = 1;
            if (final_) {
                auto& unit =
                    coding_.filters.facts.deblock_units
                        [(static_cast<size_t>(row) * static_cast<size_t>(sequence_.mi_cols))
                         + static_cast<size_t>(col)];
                unit.intra_region = inter_ != nullptr;
                unit.trees[1] = {
                    .size = block.size,
                    .mi_row = mi16(block.mi_row),
                    .mi_col = mi16(block.mi_col),
                    .sub_pu_row = mi16(block.mi_row),
                    .sub_pu_col = mi16(block.mi_col),
                    .sub_pu_size = max_rect_tx_size(block.size),
                    .qindex = static_cast<uint16_t>(quantizer_.qindex),
                };
            }
        }
    }
}

RdCost SuperblockSearch::sdp_chroma(PartitionBlock block) {
    block.tree_type = TreeType::Chroma;
    if (inter_ == nullptr && follows_luma(block)) {
        block.followed_luma_partition = cached(block)->partition;
    }
    // Read the UV edges from the completed neighbours. A shared neighbour
    // has just the luma record. Preserve the luma edges for the next region.
    auto const above = context_.above_sizes;
    auto const left = context_.left_sizes;
    auto const size_at = [&](int row, int col) {
        if (!tile_.contains(row, col)) {
            return cleared_partition_context;
        }
        auto const& grid = coding_.mode_info;
        auto const* uv = grid.find(PlaneGroup::Chroma, row, col);
        return (uv != nullptr ? uv : grid.find(PlaneGroup::Luma, row, col))->size;
    };
    auto const y = static_cast<size_t>(block.mi_row - root_.mi_row);
    auto const x = static_cast<size_t>(block.mi_col - root_.mi_col);
    for (int c = 0; c < block_width_mi(block.size); ++c) {
        context_.above_sizes[x + static_cast<size_t>(c)] =
            size_at(block.mi_row - 1, block.mi_col + c);
    }
    for (int r = 0; r < block_height_mi(block.size); ++r) {
        context_.left_sizes[y + static_cast<size_t>(r)] =
            size_at(block.mi_row + r, block.mi_col - 1);
        // Chroma corners must not see the luma tree's decoded mask.
        std::fill_n(
            context_.coded.begin() + ((y + static_cast<size_t>(r)) * max_sb_mi) + x,
            block_width_mi(block.size),
            uint8_t{0}
        );
    }
    push_checkpoint(block, 1, planes_);
    final_ = false;
    static_cast<void>(chroma_tree(block, false));
    final_ = true;
    restore_checkpoint();
    pop_checkpoint();
    RdCost const total = chroma_tree(block, true);
    context_.above_sizes = above;
    context_.left_sizes = left;
    return total;
}

} // namespace nyav2::decision
