#include "Codec/decision_search.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

IntraBlockContext SuperblockSearch::intra_context(
    PartitionBlock const& block,
    TxBlockPlace const& place
) const {
    bool const up = tile_.contains(block.mi_row - 1, block.mi_col);
    bool const left = tile_.contains(block.mi_row, block.mi_col - 1);
    CellFlag const smooth = place.plane == 0 ? CellFlag::YSmooth : CellFlag::UvSmooth;
    return {
        .superblock_size = sequence_.superblock_size,
        .block_size = block.size,
        .mi_row = block.mi_row,
        .mi_col = block.mi_col,
        .ss_x = ss_x(place.plane),
        .ss_y = ss_y(place.plane),
        .tile_mi_row_end = tile_.row_end,
        .tile_mi_col_end = tile_.col_end,
        .up_available = up,
        .left_available = left,
        .above_smooth = up && context_.has(grid(block.mi_row - 1, block.mi_col), smooth),
        .left_smooth = left && context_.has(grid(block.mi_row, block.mi_col - 1), smooth),
        .allow_corners = place.allow_corners,
        .coded = context_.coded,
        .coded_stride = max_sb_mi,
    };
}

int64_t SuperblockSearch::predict(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    PredictionMode mode,
    int angle_delta,
    bool cfl_dc,
    int mrl_index
) {
    NY_ASSERT(mrl_index == 0 || place.plane == 0);
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    PlaneView const prediction(buffers_.prediction.data(), width, width, height);
    if (inter_block_) {
        // The transform block's part of the block's inter prediction.
        auto const p = static_cast<size_t>(place.plane);
        int const stride = block_width(block.size) >> ss_x(place.plane);
        int const x = place.x - ((block.mi_col >> ss_x(place.plane)) * 4);
        int const y = place.y - ((block.mi_row >> ss_y(place.plane)) * 4);
        ConstPlaneView const whole(
            buffers_.inter_prediction[p].data(),
            stride,
            stride,
            block_height(block.size) >> ss_y(place.plane)
        );
        for (int row = 0; row < height; ++row) {
            std::ranges::copy(
                whole.row(y + row).subspan(static_cast<size_t>(x), static_cast<size_t>(width)),
                prediction.row(row).begin()
            );
        }
        return residual_sse(place, prediction);
    }
    IntraNeighbours const neighbours = intra_neighbours(
        intra_context(block, place),
        place.size,
        place.row_off,
        place.col_off,
        place.plane
    );
    predict_intra_block(
        prediction,
        std::as_const(*picture_.reconstruction).coded_plane(place.plane),
        place.x,
        place.y,
        {
            .mode = mode,
            .angle_delta = angle_delta,
            .mrl_index = mrl_index,
            .plane = place.plane,
            .cfl_dc = cfl_dc,
            .enable_ibp = true,
            .enable_edge_filter = true,
            .depth = sequence_.bit_depth,
        },
        neighbours
    );
    return residual_sse(place, prediction);
}

int64_t SuperblockSearch::residual_sse(TxBlockPlace const& place, ConstPlaneView prediction) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    ConstPlaneView const source = std::as_const(picture_.source)
                                      .coded_plane(place.plane)
                                      .subview(place.x, place.y, width, height);
    int64_t sse = 0;
    for (int y = 0; y < height; ++y) {
        std::span<Sample const> const from = source.row(y);
        std::span<Sample const> const predicted = std::as_const(prediction).row(y);
        for (int x = 0; x < width; ++x) {
            auto const i = static_cast<size_t>(x);
            int const diff = from[i] - predicted[i];
            buffers_.residual[(static_cast<size_t>(y) * static_cast<size_t>(width)) + i] =
                static_cast<Residual>(diff);
            sse += int64_t{diff} * diff;
        }
    }
    return sse;
}

int64_t SuperblockSearch::satd(int width, int height) {
    ConstResidualView const residual(buffers_.residual.data(), width, width, height);
    if (width < 8 || height < 8) {
        int64_t sum = 0;
        for (int y = 0; y < height; ++y) {
            for (Residual const value : residual.row(y)) {
                sum += std::abs(int{value});
            }
        }
        return sum;
    }
    std::array<Coeff, 64> transformed{};
    int64_t sum = 0;
    for (int y = 0; y < height; y += 8) {
        for (int x = 0; x < width; x += 8) {
            sequence_.kernels->hadamard_8x8(residual.subview(x, y, 8, 8), transformed);
            sum += sequence_.kernels->satd(transformed);
        }
    }
    return sum;
}

SuperblockSearch::CoefficientContexts SuperblockSearch::coefficient_contexts(
    TxBlockPlace const& place
) {
    int const plane = place.plane;
    auto const p = static_cast<size_t>(plane);
    auto const x4 = static_cast<size_t>((place.x >> 2) - ((root_.mi_col * 4) >> (2 + ss_x(plane))));
    auto const y4 = static_cast<size_t>((place.y >> 2) - ((root_.mi_row * 4) >> (2 + ss_y(plane))));
    return {
        .above = std::span{context_.above_coefficients[p]}
                     .subspan(x4, static_cast<size_t>(tx_width_unit(place.size))),
        .left = std::span{context_.left_coefficients[p]}
                    .subspan(y4, static_cast<size_t>(tx_height_unit(place.size))),
    };
}

std::span<Coeff const> SuperblockSearch::transform(TxBlockPlace const& place, TxType type) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    size_t const coded = coded_coefficients(place.size);
    std::span<Coeff> const coeffs =
        std::span{buffers_.type_coeffs}.subspan(to_index(type) * max_coded_coeffs, coded);
    sequence_.kernels->forward_transform_2d(
        ConstResidualView(buffers_.residual.data(), width, width, height),
        coeffs,
        {
            .tx_size = place.size,
            .tx_type = type,
            .bit_depth = sequence_.bit_depth,
            .lossless = false,
            .use_ddt = false,
        }
    );
    return coeffs;
}

CoeffBlock SuperblockSearch::coeff_block(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    TxType type,
    TxTypeSearch const& search,
    CoefficientContexts const& neighbours
) const {
    int const plane = place.plane;
    return {
        .coeffs = std::span{buffers_.qcoeff}.first(coded_coefficients(place.size)),
        .tx_size = place.size,
        .tx_type = type,
        .plane = plane,
        .plane_bsize = subsampled_size(block.size, ss_x(plane), ss_y(plane)),
        .neighbours = {.above = neighbours.above, .left = neighbours.left},
        .eob_u_nonzero = plane == 2 && search.eob_u_nonzero,
        .flags = {
            .is_inter = inter_block_,
            .allow_tcq = coeff_flags_.allow_tcq,
            .allow_parity_hiding = coeff_flags_.allow_parity_hiding,
        },
    };
}

RdoqResult SuperblockSearch::quantize(
    TxBlockPlace const& place,
    std::span<Coeff const> coeffs,
    CoeffBlock const& syntax,
    CoeffRateContext const& rate_context,
    bool trellis
) {
    size_t const coded = coeffs.size();
    RdoqBlock const block{
        .coeff = coeffs,
        .quant =
            {
                .quantizer = picture_.quantizer.planes[static_cast<size_t>(place.plane)],
                .log_scale = tx_scale(place.size),
                .matrices = {},
            },
        .depth = sequence_.bit_depth,
        .syntax = syntax,
        .rate = &rate_context,
        .rdmult = trellis_rdmult_,
        .rounding = {.per_position = {}, .uniform = plain_rounding_offset},
    };
    QuantOutput const out{
        .qcoeff = std::span{buffers_.qcoeff}.first(coded),
        .dqcoeff = std::span{buffers_.dqcoeff}.first(coded),
    };
    if (!trellis) {
        return round_levels(block, out);
    }
    if (rate_context.use_tcq) {
        return tcq_quantize(block, tcq_options_, *buffers_.rdoq, out);
    }
    return rdoq_quantize(block, rdoq_options_, *buffers_.rdoq, out);
}

SuperblockSearch::TxCandidate SuperblockSearch::evaluate_levels(
    TxBlockPlace const& place,
    CoeffBlock syntax,
    TxTypeContext const& type_context,
    RdoqResult const& levels,
    TxType type
) {
    int const eob = levels.eob;
    // The syntax cannot carry this type with this many coefficients (an intra block with one
    // coefficient is DCT_DCT).
    if (place.plane == 0 && eob > 0
        && (allowed_tx_types(type_context, eob) & (1U << to_index(type))) == 0) {
        return {};
    }
    TxType const coded_type = eob == 0 ? TxType::DctDct : type;
    syntax.tx_type = coded_type;
    std::optional<TxTypeSyntax> type_syntax;
    if (place.plane == 0) {
        type_syntax = TxTypeSyntax{.context = type_context, .tx_type = coded_type};
    }
    // The quantizer costed the levels with the estimator's tables already.
    TxBlockRate const rate =
        sequence_.decisions.rate_model == RateModelKind::Estimated
            ? buffers_.estimated.coefficients(syntax, type_syntax, levels.rate, eob)
            : rates_.coefficients(syntax, type_syntax);
    return {
        .cost = cost(rate.rate, reconstruct(place, coded_type, eob)),
        .eob = eob,
        .context = rate.context,
    };
}

int64_t SuperblockSearch::reconstruct(TxBlockPlace const& place, TxType type, int eob) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    size_t const coded = coded_coefficients(place.size);
    PlaneView const reconstruction(buffers_.reconstruction.data(), width, width, height);
    std::copy_n(
        buffers_.prediction.begin(),
        static_cast<size_t>(width) * static_cast<size_t>(height),
        buffers_.reconstruction.begin()
    );
    if (eob > 0) {
        BitDepth const depth = sequence_.bit_depth;
        sequence_.kernels->inverse_transform_2d_add(
            std::span{buffers_.dqcoeff}.first(coded),
            reconstruction,
            {
                .tx_size = place.size,
                .tx_type = type,
                .bit_depth = depth,
                .eob = eob,
                .lossless = false,
                .use_ddt = false,
            }
        );
    }
    ConstPlaneView const source = std::as_const(picture_.source)
                                      .coded_plane(place.plane)
                                      .subview(place.x, place.y, width, height);
    return sequence_.kernels->sse(std::as_const(reconstruction), source);
}

void SuperblockSearch::keep_best_tx(TxBlockPlace const& place) {
    size_t const coded = coded_coefficients(place.size);
    std::copy_n(buffers_.qcoeff.begin(), coded, buffers_.best_qcoeff.begin());
    std::copy_n(
        buffers_.reconstruction.begin(),
        static_cast<size_t>(tx_width(place.size)) * static_cast<size_t>(tx_height(place.size)),
        buffers_.best_reconstruction.begin()
    );
}

void SuperblockSearch::write_tx_block(
    TxBlockPlace const& place,
    TxOutcome const& best,
    uint8_t context
) {
    int const width = tx_width(place.size);
    PlaneView const recon = picture_.reconstruction->coded_plane(place.plane);
    for (int y = 0; y < tx_height(place.size); ++y) {
        std::copy_n(
            buffers_.best_reconstruction.begin() + (static_cast<ptrdiff_t>(y) * width),
            width,
            recon.row(place.y + y).begin() + place.x
        );
    }
    CoefficientContexts const neighbours = coefficient_contexts(place);
    std::ranges::fill(neighbours.above, context);
    std::ranges::fill(neighbours.left, context);
    if (final_) {
        size_t const coded = coded_coefficients(place.size);
        std::span<Coeff const> const levels = std::span{buffers_.best_qcoeff}.first(coded);
        superblock_.coefficients
            .insert(superblock_.coefficients.end(), levels.begin(), levels.end());
        if (place.plane == 0) {
            superblock_.tx_types.push_back(best.eob == 0 ? TxType::DctDct : best.type);
        }
        record_filter_tx(sequence_, coding_.filters.facts, place, best.eob);
    }
}

SuperblockSearch::TxOutcome SuperblockSearch::finish_tx_block(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    LumaMode luma,
    TxTypeSearch const& search
) {
    TxTypeContext const type_context = tx_type_context(place.size, luma);
    CoefficientContexts const neighbours = coefficient_contexts(place);
    DecisionNote* const note = search.note;

    TxOutcome best;
    uint8_t best_context = 0;
    bool tried_empty = false;
    bool tried_dct = false;
    // The cost of each type the first pass could code, in the order tried.
    std::inplace_vector<std::pair<RdCost, TxType>, tx_type_count> rounded;
    // Quantizes `type` (with the trellis or by rounding; `again` from its transform of the
    // first pass), costs the levels and keeps them when cheapest. Empty when there is nothing
    // new to cost: the levels code nothing and the empty block was tried already (it costs the
    // same whatever the type), or the trellis run again kept the rounded levels. An infeasible
    // cost when the syntax cannot carry them.
    auto const try_levels =
        [&](TxType const type, bool const trellis, bool const again) -> std::optional<TxCandidate> {
        std::span<Coeff const> const coeffs =
            again ? std::span<Coeff const>{buffers_.type_coeffs}.subspan(
                        to_index(type) * max_coded_coeffs,
                        coded_coefficients(place.size)
                    )
                  : transform(place, type);
        CoeffBlock const syntax = coeff_block(block, place, type, search, neighbours);
        CoeffRateContext const rate_context = coeff_rate_context(*buffers_.tables, syntax);
        RdoqResult const levels = quantize(place, coeffs, syntax, rate_context, trellis);
        if ((again && levels.choice == RdoqChoice::Rounding) || (levels.eob == 0 && tried_empty)) {
            return std::nullopt;
        }
        TxCandidate const candidate = evaluate_levels(place, syntax, type_context, levels, type);
        if (candidate.cost >= infeasible_cost) {
            return candidate;
        }
        tried_empty = tried_empty || levels.eob == 0;
        if (candidate.cost < best.cost) {
            best = {.cost = candidate.cost, .type = type, .eob = candidate.eob, .trellis = trellis};
            best_context = candidate.context;
            keep_best_tx(place);
        }
        return candidate;
    };
    // The first pass over `type`: rounding, or the one quantizer asked for. True to stop
    // trying types.
    bool const first_trellis = search.quantizer == TxQuantizer::Trellis;
    auto const first_pass = [&](TxType const type) {
        tried_dct = tried_dct || type == TxType::DctDct;
        std::optional<TxCandidate> const candidate = try_levels(type, first_trellis, false);
        if (!candidate) {
            return false;
        }
        if (note != nullptr) {
            note->cost(static_cast<uint8_t>(type), candidate->cost);
        }
        if (candidate->cost >= infeasible_cost) {
            return false;
        }
        rounded.push_back({candidate->cost, type});
        return search.early_exit == EarlyExit::OnZeroResidual && candidate->eob == 0;
    };
    for (TxType const type : search.types) {
        if (first_pass(type)) {
            break;
        }
    }
    // Every type left only the first coefficient, which the syntax reads as DCT_DCT. A
    // decision made next to other neighbours meets this when it is coded again.
    if (rounded.empty() && !tried_dct) {
        static_cast<void>(first_pass(TxType::DctDct));
    }
    // The trellis runs on empty roundings too: skipping them (as svt-av1 does) saves 2% of the
    // time at preset 8 and costs 0.5% BD-rate, 1.8% on one clip (ticket 63).
    if (search.quantizer == TxQuantizer::Search && quantizer_level_ > 0) {
        std::ranges::stable_sort(rounded, {}, &std::pair<RdCost, TxType>::first);
        size_t const survivors = stage_size(search.trellis_count, rounded.size());
        for (size_t i = 0; i < survivors; ++i) {
            auto const [rounded_cost, type] = rounded[i];
            std::optional<TxCandidate> const candidate = try_levels(type, true, true);
            if (note != nullptr && candidate && candidate->cost < rounded_cost) {
                note->cost(static_cast<uint8_t>(type), candidate->cost);
            }
        }
    }
    if (best.cost >= search.bound) {
        best.cost = infeasible_cost;
        return best;
    }
    if (note != nullptr) {
        note->chosen(static_cast<uint8_t>(best.type));
    }
    if (final_) {
        // Commit the chosen levels' rate to the row's state.
        CoeffBlock syntax = coeff_block(block, place, best.type, search, neighbours);
        syntax.coeffs = std::span{buffers_.best_qcoeff}.first(coded_coefficients(place.size));
        syntax.tx_type = best.eob == 0 ? TxType::DctDct : best.type;
        std::optional<TxTypeSyntax> type_syntax;
        if (place.plane == 0) {
            type_syntax = TxTypeSyntax{.context = type_context, .tx_type = syntax.tx_type};
        }
        static_cast<void>(coefficient_rate(syntax, type_syntax));
    }
    write_tx_block(place, best, best_context);
    return best;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
