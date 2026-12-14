#include "Codec/decision_search.hpp"
#include "Codec/frame_quantization.hpp"
#include "Common/search_census.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

namespace {

// Notes the cost of `choice` with the tx type decision (a primary type) or the ist decision.
void note_tx_cost(DecisionNote* type_note, DecisionNote* ist_note, TxChoice choice, RdCost cost) {
    if (choice.sec_tx_type == 0 && type_note != nullptr) {
        type_note->cost(static_cast<uint8_t>(choice.type), cost);
    } else if (choice.sec_tx_type != 0 && ist_note != nullptr) {
        ist_note->cost(ist_log_value(choice), cost);
    }
}

// Notes `chosen` with both decisions: its primary type, and its secondary transform or none.
void note_tx_chosen(DecisionNote* type_note, DecisionNote* ist_note, TxChoice chosen) {
    if (type_note != nullptr) {
        type_note->chosen(static_cast<uint8_t>(chosen.type));
    }
    if (ist_note != nullptr) {
        ist_note->chosen(chosen.sec_tx_type == 0 ? no_ist_log_value : ist_log_value(chosen));
    }
}

} // namespace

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
    LumaMode mode,
    bool cfl_dc
) {
    NY_ASSERT((mode.mrl_index == 0 && mode.dip == 0) || place.plane == 0);
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    PlaneView const prediction(buffers_.prediction.data(), width, width, height);
    if (active_palette_.size != 0 && place.plane == 0) {
        predict_palette(
            prediction,
            active_palette_,
            buffers_.color_map,
            place.x - (block.mi_col * 4),
            place.y - (block.mi_row * 4)
        );
        return residual_sse(place, prediction);
    }
    if (inter_block_) {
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
        return residual_sse(place, whole.subview(x, y, width, height));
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
            .mode = mode.mode,
            .angle_delta = mode.angle_delta,
            .mrl_index = mode.mrl_index,
            .dip = mode.dip,
            .plane = place.plane,
            .cfl_dc = cfl_dc,
            .enable_ibp = picture_.intra_edges.ibp,
            .enable_edge_filter = picture_.intra_edges.filter,
            .depth = sequence_.bit_depth,
        },
        neighbours,
        intra_kernels(*sequence_.kernels)
    );
    return residual_sse(place, prediction);
}

int64_t SuperblockSearch::residual_sse(TxBlockPlace const& place, ConstPlaneView prediction) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    ConstPlaneView const source = std::as_const(picture_.source)
                                      .coded_plane(place.plane)
                                      .subview(place.x, place.y, width, height);
    tx_prediction_ = prediction;
    prediction_sse_ = sequence_.kernels->compute_residual_sse(
        source,
        prediction,
        ResidualView(buffers_.residual.data(), width, width, height)
    );
    return prediction_sse_;
}

void SuperblockSearch::copy_prediction(std::span<Sample> out) const {
    ConstPlaneView const prediction = tx_prediction_;
    if (prediction.stride == prediction.width) {
        std::copy_n(prediction.data, area(prediction.width, prediction.height), out.begin());
        return;
    }
    for (int y = 0; y < prediction.height; ++y) {
        std::ranges::copy(
            prediction.row(y),
            out.begin() + (static_cast<ptrdiff_t>(y) * prediction.width)
        );
    }
}

int64_t SuperblockSearch::satd(int width, int height) {
    ConstResidualView const residual(buffers_.residual.data(), width, width, height);
    if (width < 8 || height < 8) {
        return sequence_.kernels->residual_abs_sum(residual);
    }
    return sequence_.kernels->hadamard_satd(residual);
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
    // AV2 7.15.4, get_transform_1d_type. Like the inverse, this replaces ADST
    // and FLIPADST on 8- and 16-point axes only. There are no intraBC blocks here.
    sequence_.kernels->forward_transform_2d(
        ConstResidualView(buffers_.residual.data(), width, width, height),
        coeffs,
        {
            .tx_size = place.size,
            .tx_type = type,
            .bit_depth = sequence_.bit_depth,
            .lossless = false,
            .use_ddt = inter_block_ && sequence_.enable_inter_ddt,
        }
    );
    return coeffs;
}

SecondaryTxBlock SuperblockSearch::secondary_block(
    TxBlockPlace const& place,
    TxChoice const choice,
    PredictionMode const intra_dir
) const {
    return {
        .tx_size = place.size,
        .tx_type = choice.type,
        .sec_tx_type = choice.sec_tx_type,
        .kernel_set =
            stx_kernel_set(place.size, choice.type, inter_block_, intra_dir, choice.stx_set),
        .is_inter = inter_block_,
        .intra_mode = intra_dir,
        .bit_depth = sequence_.bit_depth,
    };
}

std::span<Coeff const> SuperblockSearch::secondary_transform(
    TxBlockPlace const& place,
    SecondaryTxBlock const& block
) {
    size_t const coded = coded_coefficients(place.size);
    std::span<Coeff const> const primary = std::span<Coeff const>{buffers_.type_coeffs}.subspan(
        to_index(block.tx_type) * max_coded_coeffs,
        coded
    );
    std::span<Coeff> const out = std::span{buffers_.secondary_coeffs}.first(coded);
    static_cast<void>(forward_secondary_block(
        primary,
        out,
        block,
        scan_order(place.size, block.tx_type).scan,
        secondary_kernels(*sequence_.kernels)
    ));
    return out;
}

void SuperblockSearch::clear_secondary(TxBlockPlace const& place, SecondaryTxBlock const& block) {
    std::span<int16_t const> const scan = scan_order(place.size, block.tx_type).scan;
    for (int16_t const position :
         scan.first(static_cast<size_t>(stx_coded_count(place.size, block.tx_type)))) {
        buffers_.secondary_coeffs[static_cast<size_t>(position)] = 0;
    }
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
        .coeffs = std::span{buffers_.trial_tx().levels}.first(coded_coefficients(place.size)),
        .tx_size = place.size,
        .tx_type = type,
        .plane = plane,
        .plane_bsize = subsampled_size(block.size, ss_x(plane), ss_y(plane)),
        .neighbours = {.above = neighbours.above, .left = neighbours.left},
        .eob_u_nonzero = plane == 2 && search.eob_u_nonzero,
        .flags = {
            .is_inter = inter_block_,
            .fsc_mode = fsc_,
            .enable_fsc = tools_.enable_idtx_intra,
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
    bool trellis,
    RdoqKnown const& known
) {
    size_t const coded = coeffs.size();
    QuantMatrices matrices;
    if (sequence_.decisions.qm) {
        matrices = block_matrices(
            frame_qm_levels(sequence_, picture_.qindex),
            place.plane,
            place.size,
            syntax.tx_type
        );
    }
    RdoqBlock const block{
        .coeff = coeffs,
        .quant =
            {
                .quantizer = quantizer_.tables->planes[static_cast<size_t>(place.plane)],
                .log_scale = tx_scale(place.size),
                .matrices = matrices,
            },
        .depth = sequence_.bit_depth,
        .syntax = syntax,
        .rate = &rate_context,
        .rdmult = trellis_rdmult_[place.plane == 0 ? 0 : 1],
        .rounding = {.per_position = {}, .uniform = plain_rounding_offset},
        .kernels = sequence_.kernels,
    };
    QuantOutput const out{
        .qcoeff = std::span{buffers_.trial_tx().levels}.first(coded),
        .dqcoeff = std::span{buffers_.dqcoeff}.first(coded),
    };
    // AV2 spec 5.20.7.27 and 7.14.4. Forward-scan IDTX never uses TCQ
    // or hidden parity. The reverse-scan trellis cannot price these levels.
    if (rate_context.use_fsc) {
        static_cast<void>(quantize_b(coeffs, block.quant, rate_context.scan.scan, out));
        sequence_.kernels->dequantize_block(
            out.qcoeff,
            block.quant.quantizer.dequant,
            {},
            block.quant.log_scale,
            sequence_.bit_depth,
            out.dqcoeff
        );
        RdoqResult result;
        result.eob = coded_eob(syntax);
        result.rate = coeff_rate(rate_context, syntax);
        return result;
    }
    RdoqWorkspace& work = *buffers_.rdoq;
    if (!trellis) {
        return round_levels(block, work, out);
    }
    if (rate_context.use_tcq) {
        if (quantizer_level_ == 1) {
            TcqStart const start = picture_.features.tcq_start_pruning != 0 ? TcqStart::HalfStep
                                                                            : TcqStart::QuarterStep;
            return tcq_block_quantize(block, work, out, nullptr, known, start);
        }
        return tcq_quantize(block, tcq_options_, work, out, nullptr, known);
    }
    return rdoq_quantize(block, rdoq_options_, work, out, nullptr, known);
}

std::optional<TxTypeSyntax> SuperblockSearch::tx_type_syntax(
    TxBlockPlace const& place,
    TxTypeContext const& type_context,
    TxChoice const coded
) {
    if (place.plane != 0) {
        return std::nullopt;
    }
    return TxTypeSyntax{
        .context = type_context,
        .tx_type = coded.type,
        .sec_tx_type = coded.sec_tx_type,
        .most_probable_stx_set = coded.stx_set,
    };
}

SuperblockSearch::TxCandidate SuperblockSearch::evaluate_levels(
    TxBlockPlace const& place,
    CoeffBlock syntax,
    TxTypeContext const& type_context,
    RdoqResult const& levels,
    TxChoice const choice
) {
    int const eob = levels.eob;
    // The syntax cannot carry this type with this many coefficients (an intra block with one
    // coefficient is DCT_DCT), nor a secondary transform where it codes no sec_tx_type.
    if (place.plane == 0 && eob > 0
        && ((allowed_tx_types(type_context, eob) & (1U << to_index(choice.type))) == 0
            || (choice.sec_tx_type != 0 && !secondary_tx_coded(type_context, choice.type, eob)))) {
        return {};
    }
    TxChoice const coded = eob == 0 ? TxChoice{} : choice;
    syntax.tx_type = coded.type;
    std::optional<TxTypeSyntax> const type_syntax = tx_type_syntax(place, type_context, coded);
    // The quantizer costed the levels with the estimator's tables already.
    TxBlockRate const rate =
        sequence_.decisions.rate_model == RateModelKind::Estimated
            ? buffers_.estimated.coefficients(syntax, type_syntax, levels.rate, eob)
            : rates_.coefficients(syntax, type_syntax);
    // FSC codes distance from the first nonzero to the end of the scan.
    int const end = uses_fsc(syntax) ? static_cast<int>(syntax.coeffs.size()) : eob;
    int64_t const distortion =
        eob == 0 ? prediction_sse_ : reconstruct(place, coded, end, type_context.intra_mode);
    return {
        .cost = cost(rate.rate, distortion),
        .rate = rate.rate,
        .eob = eob,
        .context = rate.context,
        .rounding = levels.cost,
        .zero_distortion = levels.zero_distortion,
    };
}

int64_t SuperblockSearch::reconstruct(
    TxBlockPlace const& place,
    TxChoice const choice,
    int eob,
    PredictionMode const intra_dir
) {
    int const width = tx_width(place.size);
    int const height = tx_height(place.size);
    size_t const coded = coded_coefficients(place.size);
    PlaneView const reconstruction(buffers_.trial_tx().reconstruction.data(), width, width, height);
    copy_prediction(buffers_.trial_tx().reconstruction);
    if (eob > 0) {
        std::span<Coeff> const dqcoeff = std::span{buffers_.dqcoeff}.first(coded);
        if (choice.sec_tx_type != 0) {
            // The primary inverse then reads the whole low-frequency corner the secondary one
            // fills, which `eob` does not bound.
            inverse_secondary_block(
                dqcoeff,
                secondary_block(place, choice, intra_dir),
                scan_order(place.size, choice.type).scan,
                secondary_kernels(*sequence_.kernels)
            );
            eob = static_cast<int>(coded);
        }
        BitDepth const depth = sequence_.bit_depth;
        sequence_.kernels->inverse_transform_2d_add(
            dqcoeff,
            reconstruction,
            {
                .tx_size = place.size,
                .tx_type = choice.type,
                .bit_depth = depth,
                .eob = eob,
                .lossless = false,
                .use_ddt = inter_block_ && sequence_.enable_inter_ddt,
            }
        );
    }
    ConstPlaneView const source = std::as_const(picture_.source)
                                      .coded_plane(place.plane)
                                      .subview(place.x, place.y, width, height);
    return sequence_.kernels->sse(std::as_const(reconstruction), source);
}

namespace {

[[nodiscard]] size_t tx_samples(TxSize const size) {
    return static_cast<size_t>(tx_width(size)) * static_cast<size_t>(tx_height(size));
}

void clear_quantized(ModeDecisionScratch::Buffers& buffers) {
    buffers.quantized_tx.clear();
    buffers.quantized_residual.clear();
    buffers.quantized_reconstruction.clear();
    buffers.quantized_levels.clear();
    std::ranges::fill(buffers.quantized_heads, -1);
}

// The bucket of `Buffers::quantized_heads` that holds the blocks at `key`'s place.
[[nodiscard]] size_t quantized_bucket(ModeDecisionScratch::Buffers::QuantizedTxKey const& key) {
    auto const hash = ((static_cast<unsigned>(key.x) >> 2U) * 37U)
                      + ((static_cast<unsigned>(key.y) >> 2U) * 11U)
                      + static_cast<unsigned>(std::to_underlying(key.size)) + (key.plane * 101U)
                      + (key.choice.sec_tx_type * 17U) + (key.trellis ? 137U : 0U);
    return hash % std::tuple_size_v<decltype(ModeDecisionScratch::Buffers::quantized_heads)>;
}

} // namespace

SuperblockSearch::QuantizedTx const* SuperblockSearch::find_quantized(
    QuantizedTxKey const& key
) const {
    size_t const samples = tx_samples(key.size);
    std::span<Residual const> const residual = std::span{buffers_.residual}.first(samples);
    for (int32_t i = buffers_.quantized_heads[quantized_bucket(key)]; i >= 0;) {
        QuantizedTx const& entry = buffers_.quantized_tx[static_cast<size_t>(i)];
        if (entry.key == key
            && std::ranges::equal(
                residual,
                std::span{buffers_.quantized_residual}.subspan(entry.samples, samples)
            )) {
            return &entry;
        }
        i = entry.next;
    }
    return nullptr;
}

SuperblockSearch::TxCandidate SuperblockSearch::take_quantized(
    TxBlockPlace const& place,
    QuantizedTx const& known
) {
    if (known.eob == 0) {
        std::fill_n(buffers_.trial_tx().levels.begin(), coded_coefficients(place.size), 0);
    } else {
        std::copy_n(
            buffers_.quantized_levels.begin() + known.levels,
            coded_coefficients(place.size),
            buffers_.trial_tx().levels.begin()
        );
        std::copy_n(
            buffers_.quantized_reconstruction.begin() + known.reconstruction,
            tx_samples(place.size),
            buffers_.trial_tx().reconstruction.begin()
        );
    }
    return {
        .cost = known.cost,
        .rate = known.rate,
        .eob = known.eob,
        .context = known.context,
        .rounding = known.rounding,
        .zero_distortion = known.zero_distortion,
    };
}

void SuperblockSearch::keep_quantized(
    QuantizedTxKey const& key,
    TxOutcome const& best,
    uint8_t const context,
    int64_t rounding,
    int64_t zero_distortion
) {
    size_t const samples = tx_samples(key.size);
    size_t const coded = coded_coefficients(key.size);
    std::vector<QuantizedTx>& entries = buffers_.quantized_tx;
    std::vector<Residual>& residual = buffers_.quantized_residual;
    std::vector<Sample>& reconstruction = buffers_.quantized_reconstruction;
    std::vector<Coeff>& levels = buffers_.quantized_levels;
    NY_ASSERT(buffers_.quantized_stamp == buffers_.stamp);
    if (residual.size() + samples > ModeDecisionScratch::Buffers::quantized_tx_samples) {
        // Full: start again, so the blocks the next stages ask for are those of the last.
        clear_quantized(buffers_);
    }
    int32_t& head = buffers_.quantized_heads[quantized_bucket(key)];
    entries.push_back({
        .key = key,
        .cost = best.cost,
        .rounding = rounding,
        .zero_distortion = zero_distortion,
        .rate = best.rate,
        .eob = best.eob,
        .context = context,
        .samples = static_cast<uint32_t>(residual.size()),
        .reconstruction = static_cast<uint32_t>(reconstruction.size()),
        .levels = static_cast<uint32_t>(levels.size()),
        .next = head,
    });
    head = static_cast<int32_t>(entries.size() - 1);
    residual.insert(
        residual.end(),
        buffers_.residual.begin(),
        buffers_.residual.begin() + static_cast<ptrdiff_t>(samples)
    );
    if (best.eob == 0) {
        return;
    }
    reconstruction.insert(
        reconstruction.end(),
        buffers_.best_tx().reconstruction.begin(),
        buffers_.best_tx().reconstruction.begin() + static_cast<ptrdiff_t>(samples)
    );
    levels.insert(
        levels.end(),
        buffers_.best_tx().levels.begin(),
        buffers_.best_tx().levels.begin() + static_cast<ptrdiff_t>(coded)
    );
}

void SuperblockSearch::write_tx_block(
    TxBlockPlace const& place,
    TxOutcome const& best,
    uint8_t context,
    ConstPlaneView reconstruction,
    std::span<Coeff const> levels
) {
    PlaneView const recon = picture_.reconstruction->coded_plane(place.plane);
    for (int y = 0; y < reconstruction.height; ++y) {
        std::ranges::copy(reconstruction.row(y), recon.row(place.y + y).begin() + place.x);
    }
    CoefficientContexts const neighbours = coefficient_contexts(place);
    std::ranges::fill(neighbours.above, context);
    std::ranges::fill(neighbours.left, context);
    if (final_) {
        superblock_.eobs.push_back(static_cast<uint16_t>(best.eob));
        if (best.eob > 0) {
            NY_ASSERT(levels.size() == coded_coefficients(place.size));
            superblock_.coefficients
                .insert(superblock_.coefficients.end(), levels.begin(), levels.end());
        }
        if (place.plane == 0) {
            superblock_.tx_types.push_back(best.eob == 0 ? TxChoice{} : best.choice);
        }
        record_filter_tx(sequence_, coding_.filters.facts, place, best.eob);
    }
}

void SuperblockSearch::commit_tx_rate(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    TxOutcome const& best,
    TxTypeSearch const& search,
    TxTypeContext const& type_context,
    CoefficientContexts const& neighbours
) {
    TxChoice const coded = best.eob == 0 ? TxChoice{} : best.choice;
    CoeffBlock syntax = coeff_block(block, place, best.choice.type, search, neighbours);
    syntax.coeffs = std::span{buffers_.best_tx().levels}.first(coded_coefficients(place.size));
    syntax.tx_type = coded.type;
    std::optional<TxTypeSyntax> const type = tx_type_syntax(place, type_context, coded);
    // The estimate of these levels is the rate the search costed them at: the same tables and
    // contexts, so the block is not costed again. The exact model follows the running context.
    bool const known = sequence_.decisions.rate_model == RateModelKind::Estimated;
    NY_ASSERT(!known || best.rate.value == rates_.coefficients(syntax, type).rate.value);
    Rate const estimate = known ? best.rate : rates_.coefficients(syntax, type).rate;
    Rate const committed = buffers_.counter.coefficients(running(), syntax, type, best.eob).rate;
    account(estimate, committed, [&] {
        return buffers_.exact.coefficients(syntax, type).rate;
    });
}

std::span<Coeff const> SuperblockSearch::choice_coefficients(
    TxBlockPlace const& place,
    TxChoice const choice,
    PredictionMode const intra_mode,
    uint32_t& transformed,
    std::optional<SecondaryTxBlock>& secondary
) {
    TxType const type = choice.type;
    uint32_t const bit = 1U << to_index(type);
    std::span<Coeff const> coeffs = std::span<Coeff const>{buffers_.type_coeffs}.subspan(
        to_index(type) * max_coded_coeffs,
        coded_coefficients(place.size)
    );
    if ((transformed & bit) == 0) {
        coeffs = transform(place, type);
        transformed |= bit;
    }
    if (choice.sec_tx_type != 0) {
        secondary = secondary_block(place, choice, intra_mode);
        coeffs = secondary_transform(place, *secondary);
    }
    return coeffs;
}

// Its cost, and the quantizer's own cost of the levels when the first pass rounded them
// there, which the trellis compares against instead of rounding the block again.
struct SuperblockSearch::RoundedTx {
    RdCost cost = infeasible_cost;
    TxChoice choice;
    int64_t rounding = 0;
};

// The fields every transform reads and writes come first, on one cache line: the frame of
// `finish_tx_block` is cold again after each transform and quantization.
struct SuperblockSearch::TxBlockSearch {
    PartitionBlock const& block;
    TxBlockPlace const& place;
    TxTypeSearch const& search;
    TxOutcome best{};
    uint8_t best_context = 0;
    // Whether `best` came from `Buffers::quantized_tx`, so is kept there already.
    bool best_known = false;
    bool tried_empty = false;
    bool tried_dct = false;
    bool trellis_only = false;
    // The primary types whose slot of `type_coeffs` holds this block's transform, one bit each.
    uint32_t transformed = 0;
    int64_t best_rounding = 0;
    int64_t best_zero_distortion = 0;
    QuantizedTxKey key;
    TxTypeContext type_context;
    CoefficientContexts neighbours;
    // The transform whose rounding was the last call on the quantizer's workspace, which
    // then holds what a trellis of the same transform starts from (`RdoqFacts`).
    std::optional<TxChoice> rounded_last;
    // The transforms the first pass could code, in the order tried.
    std::inplace_vector<RoundedTx, tx_choice_capacity> rounded;
};

void SuperblockSearch::init_quantized(TxBlockSearch& tx) {
    TxBlockPlace const& place = tx.place;
    tx.key = {
        .residual_sse = prediction_sse_,
        .x = place.x,
        .y = place.y,
        .size = place.size,
        .block_size = tx.block.size,
        .choice = {},
        .plane = static_cast<uint8_t>(place.plane),
        .eob_u_nonzero = place.plane == 2 && tx.search.eob_u_nonzero,
        .is_inter = inter_block_,
    };
    if (buffers_.quantized_stamp != buffers_.stamp) {
        buffers_.quantized_stamp = buffers_.stamp;
        clear_quantized(buffers_);
    }
    tx.key.fsc_mode = tx.type_context.fsc_mode;
    tx.key.intra_mode = tx.type_context.intra_mode;
    std::ranges::copy(tx.neighbours.above, tx.key.above.begin());
    std::ranges::copy(tx.neighbours.left, tx.key.left.begin());
}

SuperblockSearch::TxTried SuperblockSearch::offer_tx_levels(
    TxBlockSearch& tx,
    TxCandidate const& candidate,
    TxChoice const choice,
    bool const trellis,
    bool const first,
    bool const known
) {
    TxTried const tried{.cost = candidate.cost, .eob = candidate.eob, .costed = true};
    if (tried.cost >= infeasible_cost) {
        return tried;
    }
    tx.tried_empty = tx.tried_empty || tried.eob == 0;
    if (tried.cost < tx.best.cost) {
        // Field by field: a whole `TxOutcome` built here and copied is read back wider than
        // it was stored, which the store buffer cannot forward.
        tx.best.cost = tried.cost;
        tx.best.choice = choice;
        tx.best.eob = tried.eob;
        tx.best.trellis = trellis;
        tx.best.rate = candidate.rate;
        tx.best_context = candidate.context;
        tx.best_known = known;
        tx.best_rounding = candidate.rounding;
        tx.best_zero_distortion = candidate.zero_distortion;
        buffers_.trial_slot = 1 - buffers_.trial_slot;
    }
    if (first) {
        tx.rounded.emplace_back(tried.cost, choice, candidate.rounding);
    }
    return tried;
}

SuperblockSearch::TxTried SuperblockSearch::try_tx_levels(
    TxBlockSearch& tx,
    TxChoice const choice,
    bool const trellis,
    RoundedTx const* const again
) {
    TxBlockPlace const& place = tx.place;
    bool const first = again == nullptr;
    // A winning empty rounding bounds every coefficient below five eighths
    // of a step. Level 2 gives up starts between half a step and that bound.
    if (!first && tx.best.eob == 0 && tx.best.choice == choice
        && picture_.features.tcq_start_pruning >= 2 && quantizer_level_ == 1
        && uses_tcq(coeff_block(tx.block, place, choice.type, tx.search, tx.neighbours))) {
        return {};
    }
    // Luma can reuse either pass independently. Chroma has a single derived type,
    // so probe it only when replaying the chosen quantizer.
    if (place.plane == 0 || tx.search.quantizer != TxQuantizer::Search) {
        tx.key.choice = choice;
        tx.key.trellis = trellis;
        QuantizedTx const* const known = find_quantized(tx.key);
        if (known != nullptr) {
            if (known->eob == 0 && tx.tried_empty) {
                return {};
            }
            TxCandidate const candidate = take_quantized(place, *known);
            // IDTX has two scan directions. The cached EOB must match the current syntax.
            NY_ASSERT(
                !tools_.enable_idtx_intra || choice.type != TxType::Idtx
                || candidate.eob
                       == coded_eob(
                           coeff_block(tx.block, place, choice.type, tx.search, tx.neighbours)
                       )
            );
            return offer_tx_levels(tx, candidate, choice, trellis, first, true);
        }
    }
    std::optional<SecondaryTxBlock> secondary;
    std::span<Coeff const> const coeffs =
        choice_coefficients(place, choice, tx.type_context.intra_mode, tx.transformed, secondary);
    CoeffBlock const syntax = coeff_block(tx.block, place, choice.type, tx.search, tx.neighbours);
    CoeffRateContext const rate_context = coeff_rate_context(*buffers_.tables, syntax);
    RdoqKnown const from_rounding{
        .rounding = first ? std::nullopt : std::optional{again->rounding},
        .facts = trellis && tx.rounded_last == choice ? RdoqFacts::InWorkspace : RdoqFacts::Compute,
        .levels = !first && tx.best.choice == choice
                      ? std::span{buffers_.best_tx().levels}.first(coeffs.size())
                      : std::span<Coeff const>{},
        .zero_distortion = tx.best_zero_distortion,
    };
    RdoqResult const levels = quantize(place, coeffs, syntax, rate_context, trellis, from_rounding);
    tx.rounded_last = trellis ? std::nullopt : std::optional{choice};
    if (secondary) {
        clear_secondary(place, *secondary);
    }
    if ((!first && levels.choice == RdoqChoice::Rounding) || (levels.eob == 0 && tx.tried_empty)) {
        return {};
    }
    return offer_tx_levels(
        tx,
        evaluate_levels(place, syntax, tx.type_context, levels, choice),
        choice,
        trellis,
        first,
        false
    );
}

bool SuperblockSearch::first_tx_pass(TxBlockSearch& tx, TxChoice const choice) {
    TxTypeSearch const& search = tx.search;
    tx.tried_dct = tx.tried_dct || choice == TxChoice{};
    TxTried const tried = try_tx_levels(tx, choice, tx.trellis_only, nullptr);
    if (!tried.costed) {
        return false;
    }
    note_tx_cost(search.note, search.ist_note, choice, tried.cost);
    return tried.cost < infeasible_cost && search.early_exit == EarlyExit::OnZeroResidual
           && tried.eob == 0;
}

SuperblockSearch::TxOutcome SuperblockSearch::finish_tx_block(
    PartitionBlock const& block,
    TxBlockPlace const& place,
    LumaMode luma,
    TxTypeSearch const& search
) {
    TxBlockSearch tx{
        .block = block,
        .place = place,
        .search = search,
        .key = {},
        .type_context = tx_type_context(place.size, luma),
        .neighbours = coefficient_contexts(place),
        .rounded_last = std::nullopt,
        .rounded = {},
    };
    // With no other type to rank, the quantizer can compare its alternatives in
    // the transform domain. Keep rounding for the margin test and forward scan.
    tx.trellis_only =
        search.quantizer == TxQuantizer::Trellis
        || (picture_.features.single_tx_trellis != 0 && search.quantizer == TxQuantizer::Search
            && search.types.size() == 1 && search.refine_margin == no_margin && quantizer_level_ > 0
            && search.trellis_count != 0 && search.types.front().type != TxType::Idtx);
    init_quantized(tx);
    if (search.quantizer == TxQuantizer::Search && place.plane == 0) {
        census<"tx_size">(to_index(place.size));
    }
    for (TxChoice const choice : search.types) {
        // All primary types come first. The secondary types follow, grouped
        // by primary. Preserve the full fallback for an uncodable primary.
        if (choice.sec_tx_type != 0 && tx.best.cost < infeasible_cost
            && !try_secondary_group(
                search.ist_min_eob,
                choice.type,
                tx.best.choice.type,
                tx.best.eob
            )) {
            continue;
        }
        if (search.quantizer == TxQuantizer::Search && place.plane == 0) {
            census<"tx_type">(to_index(choice.type));
            if (choice.sec_tx_type != 0) {
                census<"ist_try">(choice.stx_set);
                census<"ist_behind">(
                    0,
                    tx.best.cost < infeasible_cost
                        && (tx.best.choice.type != choice.type || tx.best.eob <= 1)
                );
            }
        }
        bool const stop = first_tx_pass(tx, choice);
        // An uncodable first transform has no cost to compare.
        if (search.refine_margin != no_margin && tx.best.cost < infeasible_cost
            && !within_margin(tx.best.cost, search.bound, search.refine_margin)) {
            return {};
        }
        if (stop) {
            break;
        }
    }
    // Every transform left only the first coefficient, which the syntax reads as DCT_DCT. A
    // decision made next to other neighbours meets this when it is coded again.
    if (tx.rounded.empty() && !tx.tried_dct) {
        static_cast<void>(first_tx_pass(tx, TxChoice{}));
    }
    if (search.quantizer == TxQuantizer::Search && quantizer_level_ > 0 && !tx.trellis_only) {
        size_t const survivors = stage_size(search.trellis_count, tx.rounded.size());
        refine_order(tx.rounded, survivors, &RoundedTx::cost);
        for (size_t i = 0; i < survivors; ++i) {
            RoundedTx const& first = tx.rounded[i];
            if (first.choice.type == TxType::Idtx
                && uses_fsc(coeff_block(block, place, first.choice.type, search, tx.neighbours))) {
                continue;
            }
            TxTried const tried = try_tx_levels(tx, first.choice, true, &first);
            if (tried.costed && tried.cost < first.cost) {
                note_tx_cost(search.note, search.ist_note, first.choice, tried.cost);
            }
        }
    }
    TxOutcome& best = tx.best;
    if (search.quantizer == TxQuantizer::Search && place.plane == 0
        && best.cost < infeasible_cost) {
        census<"tx_win">();
        census<"tx_first">(0, best.choice == search.types.front());
        census<"tx_trellis_win">(0, best.trellis);
        if (best.choice.sec_tx_type != 0) {
            census<"ist_win">(best.choice.stx_set);
        }
    }
    if (best.cost >= search.bound) {
        best.cost = infeasible_cost;
        return best;
    }
    if (!final_ && !tx.best_known
        && (place.plane == 0 || search.quantizer == TxQuantizer::Search)) {
        tx.key.choice = best.choice;
        tx.key.trellis = best.trellis;
        keep_quantized(tx.key, best, tx.best_context, tx.best_rounding, tx.best_zero_distortion);
    }
    note_tx_chosen(search.note, search.ist_note, best.choice);
    if (final_) {
        commit_tx_rate(block, place, best, search, tx.type_context, tx.neighbours);
    }
    int const width = tx_width(place.size);
    ConstPlaneView const reconstruction = best.eob == 0
                                              ? tx_prediction_
                                              : ConstPlaneView(
                                                    buffers_.best_tx().reconstruction.data(),
                                                    width,
                                                    width,
                                                    tx_height(place.size)
                                                );
    write_tx_block(
        place,
        best,
        tx.best_context,
        reconstruction,
        std::span{buffers_.best_tx().levels}.first(coded_coefficients(place.size))
    );
    return best;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
