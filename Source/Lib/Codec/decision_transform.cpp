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
    std::array<uint8_t, grid_cells> const& smooth =
        place.plane == 0 ? context_.y_smooth : context_.uv_smooth;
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
        .above_smooth = up && smooth[grid(block.mi_row - 1, block.mi_col)] != 0,
        .left_smooth = left && smooth[grid(block.mi_row, block.mi_col - 1)] != 0,
        .allow_corners = place.allow_corners,
        .coded = context_.coded,
        .coded_stride = max_sb_mi,
    };
}

int64_t SuperblockSearch::predict(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    PredictionMode mode,
    int angle_delta
) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    IntraNeighbours const neighbours = intra_neighbours(
        intra_context(block, place),
        place.size,
        place.row_off,
        place.col_off,
        place.plane
    );
    PlaneView const prediction(buffers_.prediction.data(), width, width, height);
    predict_intra_block(
        prediction,
        std::as_const(*picture_.reconstruction).coded_plane(place.plane),
        place.x,
        place.y,
        {
            .mode = mode,
            .angle_delta = angle_delta,
            .plane = place.plane,
            .enable_ibp = true,
            .enable_edge_filter = true,
            .depth = sequence_.bit_depth,
        },
        neighbours
    );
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

int SuperblockSearch::quantize(TxBlockPlace const& place, TxType type) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    size_t const coded = coded_coefficients(place.size);
    std::span<Coeff> const coeffs = std::span{buffers_.coeffs}.first(coded);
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
    return quantize_b(
        coeffs,
        {
            .quantizer = picture_.quantizer.planes[static_cast<size_t>(place.plane)],
            .log_scale = tx_scale(place.size),
            .matrices = {},
        },
        scan_order(place.size, type).scan,
        {
            .qcoeff = std::span{buffers_.qcoeff}.first(coded),
            .dqcoeff = std::span{buffers_.dqcoeff}.first(coded),
        }
    );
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
        std::span<Coeff> const dqcoeff = std::span{buffers_.dqcoeff}.first(coded);
        dequantize_block(
            std::span{buffers_.qcoeff}.first(coded),
            picture_.quantizer.planes[static_cast<size_t>(place.plane)].dequant,
            {},
            tx_scale(place.size),
            depth,
            dqcoeff
        );
        sequence_.kernels->inverse_transform_2d_add(
            dqcoeff,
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
    int const plane = place.plane;
    size_t const coded = coded_coefficients(place.size);
    TxTypeContext const type_context = tx_type_context(place.size, luma);
    CoefficientContexts const neighbours = coefficient_contexts(place);
    DecisionNote* const note = search.note;

    TxOutcome best;
    uint8_t best_context = 0;
    bool tried_empty = false;
    bool codable = false;
    bool tried_dct = false;
    // Codes `type`; true to stop trying types.
    auto const try_type = [&](TxType const type) {
        tried_dct = tried_dct || type == TxType::DctDct;
        int const eob = quantize(place, type);
        if (eob == 0 && tried_empty) {
            return false;
        }
        // The syntax cannot carry this type with this many coefficients (an intra block
        // with one coefficient is DCT_DCT).
        if (plane == 0 && eob > 0
            && (allowed_tx_types(type_context, eob) & (1U << to_index(type))) == 0) {
            if (note != nullptr) {
                note->cost(static_cast<uint8_t>(type), infeasible_cost);
            }
            return false;
        }
        codable = true;
        TxType const coded_type = eob == 0 ? TxType::DctDct : type;
        tried_empty = tried_empty || eob == 0;
        CoeffBlock const coeff_block{
            .coeffs = std::span{buffers_.qcoeff}.first(coded),
            .tx_size = place.size,
            .tx_type = coded_type,
            .plane = plane,
            .plane_bsize = subsampled_size(block.size, ss_x(plane), ss_y(plane)),
            .neighbours = {.above = neighbours.above, .left = neighbours.left},
            .eob_u_nonzero = plane == 2 && search.eob_u_nonzero,
            .flags = {},
        };
        std::optional<TxTypeSyntax> type_syntax;
        if (plane == 0) {
            type_syntax = TxTypeSyntax{.context = type_context, .tx_type = coded_type};
        }
        // In the final pass only the chosen type is coded, once, and its rate committed.
        ExactCoeffRate const rate = final_ ? coefficient_rate(coeff_block, type_syntax)
                                           : buffers_.rates.coefficients(coeff_block, type_syntax);
        RdCost const total = cost(rate.rate, reconstruct(place, coded_type, eob));
        if (note != nullptr && !final_) {
            note->cost(static_cast<uint8_t>(type), total);
        }
        if (final_ || total < best.cost) {
            best = {.cost = total, .type = type, .eob = eob};
            best_context = rate.context;
            keep_best_tx(place);
        }
        return final_ || (search.early_exit == EarlyExit::OnZeroResidual && eob == 0);
    };
    for (TxType const type : search.types) {
        if (try_type(type)) {
            break;
        }
    }
    // Every type left only the first coefficient, which the syntax reads as DCT_DCT. A
    // decision made next to other neighbours meets this when it is coded again.
    if (!codable && !tried_dct) {
        static_cast<void>(try_type(TxType::DctDct));
    }
    if (best.cost >= search.bound) {
        best.cost = infeasible_cost;
        return best;
    }
    if (note != nullptr) {
        note->chosen(static_cast<uint8_t>(best.type));
    }
    write_tx_block(place, best, best_context);
    return best;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
