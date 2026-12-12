#include "Codec/mvd_search.hpp"

#include "Codec/decision_search.hpp"
#include "Codec/mv_precision_search.hpp"
#include "Common/order_hint.hpp"

#include <algorithm>
#include <cstdlib>

namespace nyav2::decision {

JointProjection joint_projection(InterFrameTools const& tools, std::array<int8_t, 2> const refs) {
    auto const first = tools.ref_order_hints[static_cast<uint8_t>(refs[0])];
    auto const second = tools.ref_order_hints[static_cast<uint8_t>(refs[1])];
    int const d0 = std::abs(relative_dist(first, tools.order_hint));
    int const d1 = std::abs(relative_dist(second, tools.order_hint));
    bool const swap =
        d0 < d1 || (first != restricted_order_hint && second == restricted_order_hint);
    int const sign = same_side(tools, {refs[0], refs[1]}) ? 1 : -1;
    return {
        .base = swap ? 1U : 0U,
        .numerator = sign * (swap ? d0 : d1),
        .denominator = swap ? d1 : d0,
    };
}

Mv projected_difference(
    JointProjection const projection,
    Mv const diff,
    int const scale,
    bool const adaptive
) {
    Mv result = get_mv_projection(diff, projection.numerator, projection.denominator);
    if (scale == 0) {
        return result;
    }
    if (adaptive) {
        return scale == 1 ? Mv{.row = result.row * 2, .col = result.col * 2}
                          : Mv{.row = result.row / 2, .col = result.col / 2};
    }
    auto& component = scale % 2 == 1 ? result.row : result.col;
    component = scale <= 2 ? component * 2 : component / 2;
    return result;
}

// AV2 spec 5.20.7.21, nearest representable magnitude (including zero).
Mv adaptive_difference(Mv const diff) {
    auto const nearest = [](int v) {
        int const a = std::abs(v);
        int prev = 0;
        for (int const step : amvd_index_to_mvd) {
            if (a - prev <= step - a) {
                break;
            }
            prev = step;
        }
        return v < 0 ? -prev : prev;
    };
    return {.row = nearest(diff.row), .col = nearest(diff.col)};
}

void settle_sign(MvdSyntax& syntax) {
    auto const sign = derived_sign(syntax);
    if (!sign) {
        return;
    }
    auto& component = syntax.diffs[static_cast<size_t>(sign->list)];
    if (!component) {
        return;
    }
    Mv& diff = *component;
    int& v = sign->component == 0 ? diff.row : diff.col;
    if ((v < 0) != sign->negative) {
        int const step =
            static_cast<int>(1U << static_cast<unsigned>(precision_shift(syntax.precision)));
        int const adjustment = std::abs(v) == step ? step : -step;
        v += v < 0 ? -adjustment : adjustment;
    }
}

// Rebuild both lists after a change of stack, including in the final coding pass.
// Joint and adaptive candidates are searched at the frame precision.
void SuperblockSearch::settle_differences(
    InterChoice& choice,
    ReferencePrediction const& prediction
) const {
    auto const& tools = inter_->tools;
    bool const joint = choice.mode == PredictionMode::JointNewMv;
    bool const compound = choice.refs[1] != no_ref_frame;
    if (!joint && !choice.use_amvd) {
        choice = codable_vectors(choice, prediction);
        if (!mvd_sign_derivation_allowed({
                .enable_mvd_sign_derive = tools.enable_mvd_sign_derive,
                .allow_screen_content_tools = tools_.allow_screen_content_tools,
                .frame_precision = tools.frame_precision,
                .precision = choice.precision,
                .mode = choice.mode,
                .compound = compound,
                .ref_mv_idx = choice.drl[0],
            })) {
            return;
        }
    }
    // A single shared DRL for JOINT_NEWMV, NEW_NEWMV and NEWMV.
    int const last = std::max(0, std::min(prediction.stack.count - 1, tools.max_drl_bits));
    choice.drl = {static_cast<uint8_t>(std::min<int>(choice.drl[0], last)), 0};
    auto const& pred = prediction.stack.candidates[choice.drl[0]].mv;
    JointProjection const projection =
        joint ? joint_projection(tools, choice.refs) : JointProjection{};
    MvdSyntax syntax{
        .precision = choice.precision,
        .adaptive = choice.use_amvd,
        .sign_derivation_allowed = !joint && !choice.use_amvd,
        .new_new = choice.mode == PredictionMode::NewNewMv,
    };
    for (size_t list = 0; list < (compound ? 2U : 1U); ++list) {
        if (joint && list != projection.base) {
            continue;
        }
        Mv const diff =
            mv_difference(choice.mv[list], pred[list], choice.precision, choice.use_amvd);
        syntax.diffs[list] = choice.use_amvd ? adaptive_difference(diff) : diff;
    }
    settle_sign(syntax);
    if (mvd_syntax_codable(syntax)) {
        auto result = choice.mv;
        bool valid = true;
        for (size_t list = 0; list < (compound ? 2U : 1U); ++list) {
            bool const projected = joint && list != projection.base;
            Mv const base = projected || choice.use_amvd
                                ? pred[list]
                                : new_mv_predictor(pred[list], choice.precision);
            Mv const diff = projected ? projected_difference(
                                            projection,
                                            syntax.diffs[projection.base].value_or(Mv{}),
                                            choice.jmvd_scale_mode,
                                            choice.use_amvd
                                        )
                                      : syntax.diffs[list].value_or(Mv{});
            Mv const mv{.row = base.row + diff.row, .col = base.col + diff.col};
            result[list] = {.row = mv_clamp_to_integer(mv.row), .col = mv_clamp_to_integer(mv.col)};
            valid = valid && (projected || result[list] == mv);
        }
        if (valid) {
            choice.mv = result;
            return;
        }
    }
    choice.use_amvd = false;
    choice.jmvd_scale_mode = 0;
    choice.precision = tools.frame_precision;
    choice.mode = compound ? PredictionMode::NewNewMv : PredictionMode::NewMv;
    choice = codable_vectors(choice, prediction);
}

void SuperblockSearch::add_difference_candidates(
    PartitionBlock const& block,
    size_t const count,
    InterToolPlan const& plan
) {
    auto& candidates = buffers_.inter_candidates;
    size_t pairs = 0;
    bool single = false;
    for (size_t i = 0; i < count; ++i) {
        InterCandidate const original = candidates[i];
        if (!within_margin(original.score, candidates.front().score, 25)) {
            break;
        }
        bool const compound = original.choice.mode == PredictionMode::NewNewMv;
        if (compound) {
            if (pairs >= std::max<size_t>(plan.jmvd, plan.adaptive_mvd ? 1U : 0U)) {
                continue;
            }
            ++pairs;
        } else {
            if (single || !plan.adaptive_mvd || original.choice.mode != PredictionMode::NewMv) {
                continue;
            }
            single = true;
        }
        auto const& prediction = buffers_.inter_predictions[original.prediction];
        auto const offer = [&](bool joint, bool adaptive, int scale) {
            InterCandidate next = original;
            next.tool = InterTool::Difference;
            next.choice.use_amvd = adaptive;
            if (joint) {
                next.choice.mode = PredictionMode::JointNewMv;
                next.choice.jmvd_scale_mode = static_cast<uint8_t>(scale);
            }
            next.choice = codable_choice(next.choice, prediction, block.size);
            next.score = inter_prediction_cost(block, next);
            candidates.push_back(next);
        };
        if (plan.adaptive_mvd) {
            offer(false, true, 0);
        }
        if (compound && plan.jmvd > 0) {
            for (int scale = 0; scale < jmvd_scale_mode_count; ++scale) {
                offer(true, false, scale);
            }
            if (plan.adaptive_mvd) {
                for (int scale = 0; scale < jmvd_amvd_scale_mode_count; ++scale) {
                    offer(true, true, scale);
                }
            }
        }
    }
}

} // namespace nyav2::decision
