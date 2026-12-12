#include "Codec/decision_search.hpp"

namespace nyav2::decision {

namespace {

// AV2 spec 5.20.10. A single cdef_idx applies to all units covered by a block.
void share_cdef_index(LoopFilterParams& params, int mi_cols, PartitionBlock const& block) {
    if (!params.cdef) {
        return;
    }
    auto const stride = static_cast<size_t>(cdef_unit_cols(mi_cols));
    size_t const first = (static_cast<size_t>(block.mi_row / cdef_unit_mi) * stride)
                         + static_cast<size_t>(block.mi_col / cdef_unit_mi);
    for (int r = 0; r < block_height_mi(block.size) / cdef_unit_mi; ++r) {
        for (int c = 0; c < block_width_mi(block.size) / cdef_unit_mi; ++c) {
            params.cdef_idx[first + (static_cast<size_t>(r) * stride) + static_cast<size_t>(c)] =
                params.cdef_idx[first];
        }
    }
}

} // namespace

// The large leaf uses DC or a motion predictor, DCT_DCT and plain rounding.
// Settle the predictor again on every replay, including the final pass.
RdCost SuperblockSearch::code_large(PartitionBlock const& block, LeafOutcome& out) {
    LeafDecision& leaf = out.leaf;
    if (final_) {
        share_cdef_index(coding_.filters.params, sequence_.mi_cols, block);
    }
    Rate mode;
    if (leaf.is_inter) {
        ReferencePrediction const prediction = settle_inter(block, leaf.inter);
        place_block(block, leaf);
        buffers_.list_keys.clear();
        predict_inter_block(block, leaf.inter, planes_);
        InterBlockSyntax const syntax =
            inter_block_syntax(block, leaf.inter, leaf.skip, prediction);
        mode = inter_mode_info_rate(syntax);
        if (final_) {
            superblock_.inter_modes.push_back(syntax.inter);
        }
    } else {
        place_block(block, leaf);
        mode = mode_info_rate(mode_syntax(block, {}, UvPredictionMode::Dc, planes_ > 1));
    }
    out.has_coefficients = false;
    RdCost total = cost(mode, 0);
    inter_block_ = leaf.is_inter;
    if (leaf.skip) {
        total = cost(mode, code_inter_skip(block));
    } else {
        constexpr std::array<TxChoice, 1> dct{TxChoice{}};
        CctxContext const context{
            .enable_cctx = sequence_.enable_cctx,
            .is_inter = leaf.is_inter,
            .ss_x = partition_picture_.ss_x,
            .ss_y = partition_picture_.ss_y,
            .chroma_block_size = block.size,
        };
        bool const paired = context.enable_cctx && is_cctx_allowed(context);
        bool u_nonzero = false;
        for_each_large_tx_block(partition_picture_, block, [&](TxBlockPlace const& place) {
            // Only 4:2:0 allows CCTX at these sizes. Both chroma planes fit
            // in one transform pair, coded with the first 64x64 chunk.
            if (paired && place.plane != 0) {
                if (place.plane == 1) {
                    ChromaOutcome const pair =
                        code_chroma_pairs(block, {}, {}, context, infeasible_cost);
                    total += pair.cost;
                    out.has_coefficients |= pair.has_coefficients;
                }
                return;
            }
            static_cast<void>(predict(block, place, PredictionMode::Dc, 0));
            TxOutcome const tx = finish_tx_block(
                block,
                place,
                {},
                {
                    .types = dct,
                    .quantizer = TxQuantizer::Rounding,
                    .eob_u_nonzero = place.plane == 2 && u_nonzero,
                }
            );
            total += tx.cost;
            out.has_coefficients |= tx.eob != 0;
            if (place.plane == 1) {
                u_nonzero = tx.eob != 0;
            }
        });
    }
    inter_block_ = false;
    finish_block(block, leaf);
    return total;
}

RdCost SuperblockSearch::search_large(PartitionBlock const& block, RdCost bound, LeafOutcome& out) {
    if (inter_ == nullptr) {
        return code_large(block, out);
    }
    // Motion estimation measures squares up to 64. Use the decoder's predictors
    // directly here, without treating one quadrant's SAD as the whole block's.
    push_checkpoint(block, 0, planes_);
    BestState saved;
    RdCost best = bound;
    auto const offer = [&](InterChoice choice, bool skip) {
        restore_checkpoint(saved);
        LeafOutcome candidate{.leaf = {.is_inter = true, .skip = skip, .inter = choice}};
        RdCost const total = code_large(block, candidate);
        if (total < best) {
            out = candidate;
            best = total;
            keep_best(saved, block, 0, planes_);
        }
    };
    int64_t const samples = int64_t{block_width(block.size)} * block_height(block.size);
    auto const good = [&] {
        return saved.kept() && best <= samples * rdmult_ / 32;
    };
    offer({.mode = PredictionMode::NearMv}, true);
    if (!good() && inter_->tools.skip_mode_present) {
        offer({.mode = PredictionMode::NearNearMv, .skip_mode = true}, true);
    }
    if (!good()) {
        offer({.mode = PredictionMode::GlobalMv}, true);
    }
    if (!good()) {
        // Skip mode cannot carry a residual.
        offer(
            out.leaf.inter.skip_mode ? InterChoice{.mode = PredictionMode::NearMv} : out.leaf.inter,
            false
        );
    }
    if (saved.kept()) {
        take_best(saved);
    } else {
        restore_checkpoint();
    }
    pop_checkpoint();
    return best < bound ? best : infeasible_cost;
}

} // namespace nyav2::decision
