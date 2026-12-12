#include "Codec/decision_search.hpp"
#include "Common/search_census.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

std::pair<PredictionMode, int> SuperblockSearch::chroma_prediction(
    UvPredictionMode uv,
    LumaMode luma
) {
    PredictionMode const mode = to_prediction_mode(uv);
    int const delta = to_index(uv) == to_index(luma.mode) ? luma.angle_delta : 0;
    return {mode, delta};
}

bool SuperblockSearch::chroma_from_luma_allowed(PartitionBlock const& block, LumaMode luma) const {
    IntraBlockSyntax const syntax = mode_syntax(block, luma, UvPredictionMode::Dc, true);
    return nyav2::cfl_allowed(syntax) || nyav2::mhccp_allowed(syntax);
}

void SuperblockSearch::prepare_cfl(PartitionBlock const& block, LumaMode luma) {
    CflBlock& cfl = buffers_.cfl;
    IntraBlockSyntax const syntax = mode_syntax(block, luma, UvPredictionMode::Cfl, true);
    cfl.cfl_allowed = nyav2::cfl_allowed(syntax);
    cfl.mhccp_allowed = nyav2::mhccp_allowed(syntax);
    for (int plane = 1; plane < planes_; ++plane) {
        int count = 0;
        // Not stored into `cfl.places` in the visitor: -Warray-bounds on the walk's luma branch.
        TxBlockPlace chroma_place;
        for_each_plane_tx_block(
            partition_picture_,
            block,
            plane,
            TxPartition::None,
            [&](TxBlockPlace const& place) {
                chroma_place = place;
                ++count;
            }
        );
        // cflAllowed holds for chroma blocks of at most 64x64, which are one transform block.
        NY_ASSERT(count == 1);
        cfl.places[static_cast<size_t>(plane - 1)] = chroma_place;
    }
    TxBlockPlace const& u = cfl.places[0];
    IntraBlockContext const context = intra_context(block, u);
    cfl.rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size};
    cfl.place = {
        .x = u.x,
        .y = u.y,
        .width = tx_width(u.size),
        .height = tx_height(u.size),
        .format = sequence_.format,
        .filter = picture_.cfl_filter,
        .depth = sequence_.bit_depth,
        .have_above = context.up_available,
        .have_left = context.left_available,
        .superblock_top = (block.mi_row / sb_mi()) * sb_mi() * 4,
        .coded_width = partition_picture_.mi_cols * 4,
        .coded_height = partition_picture_.mi_rows * 4,
    };
    cfl.fitted = {};
    if (cfl.cfl_allowed) {
        prepare_cfl_alphas(block);
    }
    if (!cfl.mhccp_allowed) {
        return;
    }
    // The corners are those predict_intra has for the chroma transform block (spec 7.13.2.1).
    MhccpPlace const place{
        .block = cfl.place,
        .above_right = available_above_right(context, u.size, 0, 0, 1),
        .below_left = available_below_left(context, u.size, 0, 0, 1),
        .tile_right = context.tile_mi_col_end * 4,
        .tile_bottom = context.tile_mi_row_end * 4,
    };
    Picture const& recon = *picture_.reconstruction;
    mhccp_luma_reference(recon.coded_plane(0), place, cfl.mhccp);
    for (size_t p = 0; std::cmp_less(p, planes_ - 1); ++p) {
        mhccp_chroma_reference(
            recon.coded_plane(static_cast<int>(p) + 1),
            place,
            cfl.mhccp,
            cfl.mhccp_chroma[p]
        );
        for (int direction = 0; direction < mhccp_directions; ++direction) {
            cfl.mhccp_parameters[p][static_cast<size_t>(direction)] =
                mhccp_parameters(cfl.mhccp, cfl.mhccp_chroma[p], direction, sequence_.bit_depth);
        }
    }
}

void SuperblockSearch::prepare_cfl_alphas(PartitionBlock const& block) {
    CflBlock& cfl = buffers_.cfl;
    TxBlockPlace const& u = cfl.places[0];
    Picture const& recon = *picture_.reconstruction;
    cfl.neighbours = cfl_neighbour_luma(recon.coded_plane(0), cfl.place);
    int const w = cfl.place.width;
    int const h = cfl.place.height;
    // The block's luma on the chroma grid, then L - lumaAvg (spec 7.13.5).
    PlaneView const luma_q3(buffers_.reconstruction.data(), w, w, h);
    sequence_.kernels->subsample_luma(
        recon.coded_plane(0).subview(u.x << ss_x(1), u.y << ss_y(1), w << ss_x(1), h << ss_y(1)),
        luma_q3,
        sequence_.format,
        cfl.place.filter
    );
    CflAcView const ac(cfl.ac.data(), w, w, h);
    sequence_.kernels->subtract_luma_average(luma_q3, ac, cfl.neighbours.luma_average_q3);
    for (size_t p = 0; std::cmp_less(p, planes_ - 1); ++p) {
        static_cast<void>(predict(block, cfl.places[p], {}, true));
        std::copy_n(buffers_.prediction.begin(), w * h, cfl.dc[p].begin());
        cfl.derived_alpha[p] = cfl_derived_alpha(
            recon.coded_plane(static_cast<int>(p) + 1),
            cfl.place,
            cfl.neighbours
        );
        // The least-squares alpha, in eighths, of the source minus the DC base against the AC
        // values: the prediction adds alpha * ac / 64.
        ConstPlaneView const source =
            picture_.source.coded_plane(static_cast<int>(p) + 1).subview(u.x, u.y, w, h);
        int64_t cross = 0;
        int64_t energy = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int const at = (y * w) + x;
                auto const i = static_cast<size_t>(at);
                int64_t const a = cfl.ac[i];
                cross += (source.row(y)[static_cast<size_t>(x)] - int64_t{cfl.dc[p][i]}) * a;
                energy += a * a;
            }
        }
        int64_t fitted = 0;
        if (energy > 0) {
            int64_t const scaled = cross * 64;
            fitted = scaled >= 0 ? (scaled + (energy / 2)) / energy
                                 : -((-scaled + (energy / 2)) / energy);
        }
        cfl.fitted[p] =
            static_cast<int8_t>(std::clamp<int64_t>(fitted, -cfl_alphabet_size, cfl_alphabet_size));
    }
}

int64_t SuperblockSearch::predict_cfl(TxBlockPlace const& place, CflChoice choice) {
    CflBlock const& cfl = buffers_.cfl;
    auto const p = static_cast<size_t>(place.plane - 1);
    int const w = cfl.place.width;
    int const h = cfl.place.height;
    NY_ASSERT(place.x == cfl.places[p].x && place.y == cfl.places[p].y);
    PlaneView const prediction(buffers_.prediction.data(), w, w, h);
    if (choice.type == CflType::MultiHypothesis) {
        NY_ASSERT(cfl.mhccp_allowed);
        sequence_.kernels->predict_mhccp(
            cfl.mhccp,
            cfl.mhccp_parameters[p][choice.mh_dir],
            choice.mh_dir,
            prediction,
            sequence_.bit_depth
        );
        return residual_sse(place, prediction);
    }
    NY_ASSERT(cfl.cfl_allowed);
    std::copy_n(cfl.dc[p].begin(), w * h, buffers_.prediction.begin());
    int const alpha = choice.type == CflType::DerivedAlpha
                          ? cfl.derived_alpha[p]
                          : (p == 0 ? choice.alpha_u : choice.alpha_v) * (1 << cfl_add_bits_alpha);
    sequence_.kernels->predict_cfl(
        ConstCflAcView(cfl.ac.data(), w, w, h),
        prediction,
        alpha,
        sequence_.bit_depth
    );
    return residual_sse(place, prediction);
}

SuperblockSearch::ChromaOutcome SuperblockSearch::code_chroma_blocks(
    PartitionBlock const& block,
    LumaMode luma,
    ChromaCoding chroma,
    RdCost bound,
    std::optional<uint8_t> fixed
) {
    UvPredictionMode const uv = chroma.uv;
    auto const [mode, delta] = chroma_prediction(uv, luma);
    bool const from_luma = uv == UvPredictionMode::Cfl;
    NY_ASSERT(
        !from_luma
        || (buffers_.cfl.rect
            == BlockRect{.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size})
    );
    ChromaOutcome out;
    RdCost& total = out.cost;
    CctxContext const context{
        .enable_cctx = sequence_.enable_cctx,
        .is_inter = inter_block_,
        .ss_x = ss_x(1),
        .ss_y = ss_y(1),
        .chroma_block_size = block.size,
    };
    if (context.enable_cctx && is_cctx_allowed(context)) {
        return code_chroma_pairs(block, luma, chroma, context, bound);
    }
    int eob_u = 0;
    int index = 0;
    bool const dct_only = !sequence_.derived_tools.chroma_tx_types;
    for (int plane = 1; plane < planes_ && total < infeasible_cost; ++plane) {
        for_each_plane_tx_block(
            partition_picture_,
            block,
            plane,
            TxPartition::None,
            [&](TxBlockPlace const& place) {
                if (total >= infeasible_cost) {
                    return;
                }
                if (from_luma) {
                    static_cast<void>(predict_cfl(place, chroma.cfl));
                } else {
                    static_cast<void>(predict(
                        block,
                        place,
                        {.mode = mode, .angle_delta = static_cast<int8_t>(delta)}
                    ));
                }
                NY_ASSERT(index < 8);
                auto const bit = static_cast<uint8_t>(1U << index);
                ++index;
                TxQuantizer quantizer = TxQuantizer::Search;
                if (fixed) {
                    quantizer = (*fixed & bit) != 0 ? TxQuantizer::Trellis : TxQuantizer::Rounding;
                }
                // The type the decoder derives; the stream codes none for chroma.
                TxChoice const type{
                    .type = chroma_tx_type(
                        place.size,
                        inter_block_,
                        dct_only,
                        chroma.luma_type,
                        chroma_intra_dir(uv, luma, place.size)
                    ),
                };
                TxOutcome const result = finish_tx_block(
                    block,
                    place,
                    luma,
                    {
                        .types = {&type, 1},
                        .quantizer = quantizer,
                        .eob_u_nonzero = eob_u != 0,
                        .bound = bound - total,
                    }
                );
                if (result.cost >= infeasible_cost) {
                    total = infeasible_cost;
                    return;
                }
                total += result.cost;
                out.has_coefficients = out.has_coefficients || result.eob > 0;
                if (result.trellis) {
                    out.trellis = static_cast<uint8_t>(out.trellis | bit);
                }
                if (plane == 1) {
                    eob_u = result.eob;
                }
            }
        );
    }
    return out;
}

SuperblockSearch::ChromaShortlist SuperblockSearch::chroma_shortlist(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    ChromaModeCandidates const& answer,
    DecisionNote& note,
    DecisionNote& cfl_note
) {
    ChromaShortlist out;
    bool const cfl_ok = chroma_from_luma_allowed(block, luma);
    for (UvPredictionMode const uv : answer.items) {
        bool const legal =
            to_index(uv) < intra_mode_count || (uv == UvPredictionMode::Cfl && cfl_ok);
        if (legal && std::ranges::find(out.modes, uv) == out.modes.end()) {
            out.modes.push_back(uv);
        }
    }
    if (out.modes.empty()) {
        out.modes.push_back(UvPredictionMode::Dc);
    }
    if (log_ != nullptr) {
        LoggedFeatures logged_features = logged(features);
        logged_features.luma = luma;
        note.features(logged_features);
        std::inplace_vector<uint8_t, luma_joint_mode_count> values;
        for (UvPredictionMode const uv : out.modes) {
            values.push_back(static_cast<uint8_t>(uv));
        }
        note.candidates(values, answer);
    }
    IntraBlockSyntax syntax = mode_syntax(block, luma, UvPredictionMode::Dc, false);
    Rate const luma_only = mode_info_rate(syntax);
    syntax.is_chroma_ref = true;
    size_t const exact = stage_size(answer.exact_count, out.modes.size());
    auto const cfl_at = std::ranges::find(out.modes, UvPredictionMode::Cfl);
    if (cfl_at != out.modes.end()) {
        prepare_cfl(block, luma);
        cfl_shortlist(block, features, luma, exact < out.modes.size(), out.cfl, cfl_note);
    }
    for (size_t i = 0; i < out.modes.size(); ++i) {
        if (out.modes[i] == UvPredictionMode::Cfl) {
            out.rates[i] = out.cfl.rates[out.cfl.order.front()];
        } else {
            syntax.chroma = chroma_mode_syntax(out.modes[i], {});
            out.rates[i] = mode_info_rate(syntax) - luma_only;
        }
    }
    out.order.resize(out.modes.size());
    std::ranges::iota(out.order, size_t{0});
    if (exact == out.modes.size()) {
        return out;
    }
    TxSize const size = max_rect_tx_size(subsampled_size(block.size, ss_x(1), ss_y(1)));
    int64_t const multiplier =
        satd_multiplier_ * intra_rank_rate_scale(picture_.features, size);
    std::array<RdCost, chroma_candidate_capacity> scores{};
    for (size_t i = 0; i < out.modes.size(); ++i) {
        if (out.modes[i] == UvPredictionMode::Cfl) {
            scores[i] = out.cfl.best_score;
            note.prediction_cost(static_cast<uint8_t>(out.modes[i]), scores[i]);
            continue;
        }
        auto const [mode, delta] = chroma_prediction(out.modes[i], luma);
        int64_t sum = 0;
        for (int plane = 1; plane < planes_; ++plane) {
            bool done = false;
            for_each_plane_tx_block(
                partition_picture_,
                block,
                plane,
                TxPartition::None,
                [&](TxBlockPlace const& place) {
                    if (done) {
                        return;
                    }
                    done = true;
                    static_cast<void>(predict(
                        block,
                        place,
                        {.mode = mode, .angle_delta = static_cast<int8_t>(delta)}
                    ));
                    sum += satd(tx_width(place.size), tx_height(place.size));
                }
            );
        }
        scores[i] = satd_cost(multiplier, out.rates[i], sum);
        note.prediction_cost(static_cast<uint8_t>(out.modes[i]), scores[i]);
    }
    shortlist(out.order, scores, exact);
    return out;
}

void SuperblockSearch::cfl_shortlist(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    bool rank,
    CflShortlist& out,
    DecisionNote& note
) {
    IntraBlockSyntax syntax = mode_syntax(block, luma, UvPredictionMode::Dc, false);
    Rate const luma_only = mode_info_rate(syntax);
    syntax.is_chroma_ref = true;
    CflBlock const& cfl = buffers_.cfl;
    CflCandidates const answer = policy_.cfl_choices({
        .block = features,
        .luma = luma,
        .fitted = cfl.fitted,
        .cfl_allowed = cfl.cfl_allowed,
        .mhccp_allowed = cfl.mhccp_allowed,
    });
    record(key(DecisionKind::Cfl, block), to_answer(answer));
    out.choices.clear();
    out.order.clear();
    std::array<bool, cfl_choice_count> seen{};
    for (CflChoice const choice : answer.items) {
        bool const legal =
            is_valid(choice)
            && (choice.type == CflType::MultiHypothesis ? cfl.mhccp_allowed : cfl.cfl_allowed);
        if (legal && !seen[cfl_choice_index(choice)]) {
            seen[cfl_choice_index(choice)] = true;
            out.choices.push_back(choice);
        }
    }
    if (out.choices.empty()) {
        out.choices.push_back(
            cfl.cfl_allowed ? CflChoice{.type = CflType::DerivedAlpha}
                            : CflChoice{.type = CflType::MultiHypothesis, .mh_dir = 0}
        );
    }
    if (log_ != nullptr) {
        LoggedFeatures logged_features = logged(features);
        logged_features.luma = luma;
        note.features(logged_features);
        std::inplace_vector<uint16_t, cfl_choice_count> values;
        for (CflChoice const choice : out.choices) {
            values.push_back(static_cast<uint16_t>(cfl_choice_index(choice)));
        }
        note.candidates(values, answer);
    }
    for (size_t i = 0; i < out.choices.size(); ++i) {
        syntax.chroma = chroma_mode_syntax(UvPredictionMode::Cfl, out.choices[i]);
        out.rates[i] = mode_info_rate(syntax) - luma_only;
    }
    out.order.resize(out.choices.size());
    std::ranges::iota(out.order, size_t{0});
    out.best_score = 0;
    size_t const exact = stage_size(answer.exact_count, out.choices.size());
    if (rank || exact < out.choices.size()) {
        rank_cfl_choices(out, exact, note);
    }
}

namespace {

// A plane's chroma from luma prediction depends on the choice's type and on that plane's alpha
// or direction only: a memo slot for each explicit alpha, the derived alpha and each direction.
constexpr size_t cfl_plane_slots = cfl_alpha_values + 1 + mhccp_direction_count;

[[nodiscard]] size_t cfl_plane_slot(CflChoice choice, size_t plane) {
    ChromaModeSyntax const syntax = chroma_mode_syntax(UvPredictionMode::Cfl, choice);
    int slot = 0;
    switch (choice.type) {
    case CflType::Explicit:
        slot = (plane == 0 ? syntax.alpha_u : syntax.alpha_v) + cfl_alphabet_size;
        break;
    case CflType::DerivedAlpha:
        slot = cfl_alpha_values;
        break;
    case CflType::MultiHypothesis:
        slot = cfl_alpha_values + 1 + syntax.mh_dir;
        break;
    }
    return static_cast<size_t>(slot);
}

} // namespace

void SuperblockSearch::rank_cfl_choices(CflShortlist& list, size_t exact, DecisionNote& note) {
    CflBlock const& cfl = buffers_.cfl;
    std::array<std::array<int64_t, cfl_plane_slots>, 2> satds{};
    std::array<std::array<bool, cfl_plane_slots>, 2> known{};
    int64_t const multiplier =
        satd_multiplier_
        * intra_rank_rate_scale(picture_.features, cfl.places[0].size);
    std::array<RdCost, cfl_choice_count> scores{};
    for (size_t i = 0; i < list.choices.size(); ++i) {
        CflChoice const choice = list.choices[i];
        int64_t sum = 0;
        for (size_t p = 0; std::cmp_less(p, planes_ - 1); ++p) {
            size_t const slot = cfl_plane_slot(choice, p);
            if (!known[p][slot]) {
                static_cast<void>(predict_cfl(cfl.places[p], choice));
                satds[p][slot] = satd(cfl.place.width, cfl.place.height);
                known[p][slot] = true;
            }
            sum += satds[p][slot];
        }
        scores[i] = satd_cost(multiplier, list.rates[i], sum);
        note.prediction_cost(static_cast<uint16_t>(cfl_choice_index(choice)), scores[i]);
    }
    shortlist(list.order, scores, exact);
    list.best_score = scores[list.order.front()];
}

SuperblockSearch::ChromaChoice SuperblockSearch::search_chroma(
    PartitionBlock const& block,
    BlockFeatures const& features,
    LumaMode luma,
    RdCost bound
) {
    DecisionKey const chroma_key = key(DecisionKind::ChromaMode, block);
    bool const cfl_ok = chroma_from_luma_allowed(block, luma);
    ChromaModeCandidates const answer = policy_.chroma_modes({
        .block = features,
        .luma = luma,
        .cfl_allowed = cfl_ok,
    });
    record(chroma_key, to_answer(answer));
    DecisionNote chroma_note = note(chroma_key);
    bool const cfl_asked = cfl_ok && std::ranges::contains(answer.items, UvPredictionMode::Cfl);
    DecisionNote cfl_note = note(key(DecisionKind::Cfl, block), cfl_asked);
    ChromaShortlist const list =
        chroma_shortlist(block, features, luma, answer, chroma_note, cfl_note);
    census<"uv_modes">(0, list.modes.size());
    census<"uv_exact">(0, list.order.size());
    push_checkpoint(block, 1, planes_);
    ChromaChoice best;
    bool first = true;
    BestState saved;
    // Codes one candidate from the checkpoint.
    auto const attempt = [&](UvPredictionMode uv, Rate rate, CflChoice cfl) {
        if (!first) {
            restore_checkpoint(saved);
        }
        first = false;
        RdCost const header = cost(rate, 0);
        RdCost const limit = std::min(bound, best.cost);
        if (header >= limit) {
            return infeasible_cost;
        }
        ChromaOutcome const coded =
            code_chroma_blocks(block, luma, {.uv = uv, .cfl = cfl}, limit - header);
        RdCost const total = coded.cost >= infeasible_cost ? infeasible_cost : header + coded.cost;
        if (total < best.cost) {
            best = {
                .cost = total,
                .uv = uv,
                .cfl = cfl,
                .has_coefficients = coded.has_coefficients,
                .trellis = coded.trellis,
            };
            keep_best(saved, block, 1, planes_);
        }
        return total;
    };
    for (size_t const i : list.order) {
        UvPredictionMode const uv = list.modes[i];
        RdCost total = infeasible_cost;
        if (uv == UvPredictionMode::Cfl) {
            for (size_t const j : list.cfl.order) {
                CflChoice const choice = list.cfl.choices[j];
                RdCost const coded = attempt(uv, list.cfl.rates[j], choice);
                cfl_note.cost(static_cast<uint16_t>(cfl_choice_index(choice)), coded);
                total = std::min(total, coded);
            }
        } else {
            total = attempt(uv, list.rates[i], {});
        }
        if (log_ != nullptr) {
            chroma_note.cost(static_cast<uint8_t>(uv), total);
        }
    }
    if (best.cost >= infeasible_cost) {
        restore_checkpoint();
        pop_checkpoint();
        return best;
    }
    take_best(saved);
    pop_checkpoint();
    census<"uv_win">();
    census<"uv_first">(0, best.uv == list.modes[list.order.front()]);
    chroma_note.chosen(static_cast<uint8_t>(best.uv));
    if (best.uv == UvPredictionMode::Cfl) {
        cfl_note.chosen(static_cast<uint16_t>(cfl_choice_index(best.cfl)));
    }
    return best;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
