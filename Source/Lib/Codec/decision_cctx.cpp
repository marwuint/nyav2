#include "Codec/cctx.hpp"
#include "Codec/decision_search.hpp"

namespace nyav2::decision {

// AV2 5.20.7.24, 5.20.7.27 and 7.14.6. Both quantizers see the rotated coefficients.
// The distortion comparison is in the pixel domain after undoing the rotation.
struct SuperblockSearch::ChromaPair {
    SuperblockSearch& search;
    PartitionBlock const& block;
    CctxContext const& context;
    TxType primary = TxType::DctDct;
    std::array<TxBlockPlace, 2> places;
    size_t count = coded_coefficients(places[0].size);
    size_t samples = static_cast<size_t>(tx_width(places[0].size) * tx_height(places[0].size));
    ModeDecisionScratch::Buffers& buffers = search.buffers_;
    std::array<ModeDecisionScratch::Buffers::ChromaPlane, 2>& planes = buffers.chroma_pair;

    struct Pair {
        CctxType type = CctxType::None;
        std::array<TxBlockRate, 2> rates{};
        std::array<int, 2> eobs{};
        RdCost cost = 0;
    };

    Pair best{};

    [[nodiscard]] CoeffBlock syntax_for(size_t p, int eob_u) const {
        return search.coeff_block(
            block,
            places[p],
            primary,
            {.types = {}, .eob_u_nonzero = eob_u != 0},
            search.coefficient_contexts(places[p])
        );
    }

    [[nodiscard]] int64_t reconstruct_plane(size_t p, int eob) const {
        auto& plane = planes[p];
        int const width = tx_width(places[p].size);
        search.tx_prediction_ =
            ConstPlaneView(plane.prediction.data(), width, width, tx_height(places[p].size));
        return search.reconstruct(places[p], {.type = primary}, eob, PredictionMode::Dc);
    }

    RdCost quantize_plane(size_t p, Pair& trial) const {
        CctxType const angle = trial.type;
        CctxSyntax const cctx{.context = context, .type = angle};
        bool const joint = angle != CctxType::None;
        auto& plane = planes[p];
        CoeffBlock const syntax = syntax_for(p, trial.eobs[0]);
        CoeffRateContext const rates = coeff_rate_context(*buffers.tables, syntax);
        auto const input = std::span{joint ? plane.rotated : plane.primary}.first(count);
        // Without a rotation compare rounding and trellis independently for U and V.
        // For a rotation the trellis includes the rounding in its own comparison.
        RdCost least = infeasible_cost;
        RdoqKnown known;
        bool const trellis = search.quantizer_level_ > 0;
        for (int pass = joint && trellis ? 1 : 0; pass <= int{trellis}; ++pass) {
            RdoqResult const levels =
                search.quantize(places[p], input, syntax, rates, pass != 0, known);
            if (known.rounding && levels.choice == RdoqChoice::Rounding) {
                break;
            }
            known = {.rounding = levels.cost, .facts = RdoqFacts::InWorkspace, .levels = {}};
            int const eob = levels.eob;
            if (p == 0 && joint && !cctx_type_coded(context, eob)) {
                return infeasible_cost;
            }
            TxBlockRate rate;
            if (search.sequence_.decisions.rate_model == RateModelKind::Exact) {
                rate = buffers.exact.coefficients(syntax, std::nullopt, p == 0 ? &cctx : nullptr);
            } else {
                rate = buffers.estimated.coefficients(syntax, std::nullopt, levels.rate, eob);
                if (p == 0) {
                    rate.rate += cctx_type_rate(*buffers.frozen, context, angle, eob);
                }
            }
            RdCost const score = search.cost(rate.rate, joint ? 0 : reconstruct_plane(p, eob));
            if (score < least) {
                least = score;
                trial.eobs[p] = eob;
                trial.rates[p] = rate;
                std::copy_n(buffers.trial_tx().levels.begin(), count, plane.levels.begin());
                if (joint) {
                    std::copy_n(buffers.dqcoeff.begin(), count, plane.dequant.begin());
                } else {
                    std::copy_n(
                        buffers.trial_tx().reconstruction.begin(),
                        samples,
                        plane.reconstruction.begin()
                    );
                }
            }
        }
        return least;
    }

    void evaluate(CctxType angle) {
        Pair trial{.type = angle};
        bool const joint = angle != CctxType::None;
        if (joint) {
            for (auto& plane : planes) {
                std::copy_n(plane.primary.begin(), count, plane.rotated.begin());
            }
            rotate_chroma(
                std::span{planes[0].rotated}.first(count),
                std::span{planes[1].rotated}.first(count),
                angle,
                search.sequence_.bit_depth,
                CctxDirection::Forward
            );
        }
        for (size_t p = 0; p < planes.size(); ++p) {
            trial.cost += quantize_plane(p, trial);
            if (trial.cost >= best.cost) {
                return;
            }
        }
        if (joint) {
            rotate_chroma(
                std::span{planes[0].dequant}.first(count),
                std::span{planes[1].dequant}.first(count),
                angle,
                search.sequence_.bit_depth,
                CctxDirection::Inverse
            );
            // Either dequantized block can contribute up to the later end of block.
            int const end = std::max(trial.eobs[0], trial.eobs[1]);
            for (size_t p = 0; p < planes.size(); ++p) {
                auto& plane = planes[p];
                std::copy_n(plane.dequant.begin(), count, buffers.dqcoeff.begin());
                trial.cost += search.cost({}, reconstruct_plane(p, end));
                if (trial.cost >= best.cost) {
                    return;
                }
                std::copy_n(
                    buffers.trial_tx().reconstruction.begin(),
                    samples,
                    plane.reconstruction.begin()
                );
            }
        }
        best = trial;
        for (auto& plane : planes) {
            std::copy_n(plane.levels.begin(), count, plane.best_levels.begin());
            std::copy_n(plane.reconstruction.begin(), samples, plane.best_reconstruction.begin());
        }
    }

    ChromaOutcome code(LumaMode luma, ChromaCoding const& prediction, RdCost bound) {
        best.cost = bound;
        places[1].plane = 2;
        auto const uv = prediction.uv;
        auto const [mode, delta] = chroma_prediction(uv, luma);
        for (size_t p = 0; p < planes.size(); ++p) {
            if (uv == UvPredictionMode::Cfl) {
                static_cast<void>(search.predict_cfl(places[p], prediction.cfl));
            } else {
                static_cast<void>(search.predict(
                    block,
                    places[p],
                    {.mode = mode, .angle_delta = static_cast<int8_t>(delta)}
                ));
            }
            search.copy_prediction(planes[p].prediction);
            std::ranges::copy(search.transform(places[p], primary), planes[p].primary.begin());
        }

        evaluate(CctxType::None);
        for (CctxType const angle : search.policy_.cctx_choices(
                 search.picture_.features,
                 std::span{planes[0].primary}.first(count),
                 std::span{planes[1].primary}.first(count)
             )) {
            if (is_valid(angle) && angle != CctxType::None) {
                evaluate(angle);
            }
        }
        if (best.cost >= bound) {
            return {.cost = infeasible_cost};
        }
        if (search.final_) {
            search.superblock_.cctx_types.push_back(best.type);
        }
        CctxSyntax const cctx{.context = context, .type = best.type};
        for (size_t p = 0; p < planes.size(); ++p) {
            auto const& plane = planes[p];
            if (search.final_) {
                CoeffBlock syntax = syntax_for(p, best.eobs[0]);
                syntax.coeffs = std::span{plane.best_levels}.first(count);
                auto const* const symbol = p == 0 ? &cctx : nullptr;
                Rate const committed =
                    buffers.counter
                        .coefficients(search.running(), syntax, std::nullopt, best.eobs[p], symbol)
                        .rate;
                search.account(best.rates[p].rate, committed, [&] {
                    return buffers.exact.coefficients(syntax, std::nullopt, symbol).rate;
                });
            }
            search.write_tx_block(
                places[p],
                {.choice = {.type = primary}, .eob = best.eobs[p], .rate = best.rates[p].rate},
                best.rates[p].context,
                ConstPlaneView(
                    plane.best_reconstruction.data(),
                    tx_width(places[p].size),
                    tx_width(places[p].size),
                    tx_height(places[p].size)
                ),
                std::span{plane.best_levels}.first(count)
            );
        }
        return {.cost = best.cost, .has_coefficients = best.eobs[0] != 0 || best.eobs[1] != 0};
    }
};

SuperblockSearch::ChromaOutcome SuperblockSearch::code_chroma_pairs(
    PartitionBlock const& block,
    LumaMode luma,
    ChromaCoding const& prediction,
    CctxContext const& context,
    RdCost bound
) {
    ChromaOutcome out;
    RdCost& total = out.cost;
    if (bound <= 0) {
        return {.cost = infeasible_cost};
    }
    // AV2 5.20.7.24. Repeat the joint decision on replay with the actual neighbours.
    for_each_plane_tx_block(
        partition_picture_,
        block,
        1,
        TxPartition::None,
        [&](TxBlockPlace const& u) {
            if (total < bound) {
                ChromaPair search{
                    .search = *this,
                    .block = block,
                    .context = context,
                    .primary = chroma_tx_type(
                        u.size,
                        inter_block_,
                        !sequence_.derived_tools.chroma_tx_types,
                        prediction.luma_type,
                        chroma_intra_dir(prediction.uv, luma, u.size)
                    ),
                    .places = {u, u},
                };
                ChromaOutcome const pair = search.code(luma, prediction, bound - total);
                total = pair.cost >= infeasible_cost ? infeasible_cost : total + pair.cost;
                out.has_coefficients |= pair.has_coefficients;
            }
        }
    );
    return out;
}

} // namespace nyav2::decision
