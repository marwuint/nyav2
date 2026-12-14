#include "Codec/decision_search.hpp"

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

namespace {

// The chroma from luma part of a mode info rate's memo key: the choice's number, 0 without
// UV_CFL_PRED (where the uv mode in the key tells the two apart).
[[nodiscard]] uint64_t cfl_key(ChromaModeSyntax const& chroma) {
    if (chroma.mode != UvPredictionMode::Cfl) {
        return 0;
    }
    return cfl_choice_index({
        .type = chroma.cfl_type,
        .alpha_u = static_cast<int8_t>(chroma.alpha_u),
        .alpha_v = static_cast<int8_t>(chroma.alpha_v),
        .mh_dir = static_cast<uint8_t>(chroma.mh_dir),
    });
}

[[nodiscard]] uint8_t quantizer_level(QuantizerChoice choice, PictureFeatures const& features) {
    switch (choice) {
    case QuantizerChoice::SpeedFeature:
        return features.quantizer_level;
    case QuantizerChoice::Rounding:
        return 0;
    case QuantizerChoice::BlockSearch:
        return 1;
    case QuantizerChoice::FastTrellis:
        return 2;
    case QuantizerChoice::Trellis:
        break;
    }
    return 3;
}

// The trellis options of a quantizer level from 1, without and with TCQ. Level 1 searches a
// TCQ block with `tcq_block_quantize`, which takes none. A TCQ position left out takes TCQ
// rounding, which costs far more, so every position is searched and the best state's contexts
// are shared by all states.
[[nodiscard]] RdoqOptions trellis_options(uint8_t level, bool tcq) {
    if (level >= 3) {
        return {};
    }
    if (tcq) {
        return {.candidates = 2, .search_positions = 0, .exact_tcq_contexts = false};
    }
    return {
        .candidates = 2,
        .search_positions = 16,
        .exact_tcq_contexts = false,
        .parity_candidates = 1,
        .refine_positions = 0,
    };
}

} // namespace

SuperblockSearch::SuperblockSearch(
    SequenceControl const& sequence,
    PictureControl& picture,
    ModeDecisionScratch::Buffers& buffers,
    int sb_row,
    int sb_col
)
    : sequence_(sequence)
    , picture_(picture)
    , coding_(*picture.coding)
    , buffers_(buffers)
    , context_(buffers.context)
    , superblock_(
          coding_.superblocks[static_cast<size_t>(sequence.superblock_index(sb_row, sb_col))]
      )
    , sb_row_(sb_row)
    , sb_col_(sb_col)
    , sb_index_(sequence.superblock_index(sb_row, sb_col))
    , tile_rect_(tile_of(sequence, sb_row, sb_col))
    , tile_(tile_mi_bounds(sequence, tile_rect_))
    , partition_picture_(partition_picture(sequence))
    , root_(superblock_root(sequence, picture.is_intra(), sb_row, sb_col))
    , planes_(plane_count(sequence.format))
    , full_search_(full_search_sampled(sequence.decisions, picture.display_order, sb_index_))
    , policy_(full_search_ ? full_policy : *sequence.policy)
    , rates_(buffers.rates(sequence.decisions.rate_model))
    , quantizer_(picture.superblock_quantizers[static_cast<size_t>(sb_index_)])
    , quantizer_level_(quantizer_level(sequence.decisions.quantizer, picture.features))
    , rdoq_options_(trellis_options(quantizer_level_, false))
    , tcq_options_(trellis_options(quantizer_level_, true))
    , coeff_flags_(intra_coefficient_flags(sequence.decisions.coefficient_tool))
    , report_exact_(sequence.decisions.sink != nullptr) {
    // The scratch buffers hold a superblock of at most `max_sb_mi`.
    NY_ASSERT(sequence.superblock_size_mi <= max_sb_mi);
    buffers.learned.fit(sequence.learned_models->scratch_size());
    decision_picture_ = {
        .speed = picture.features,
        .map = picture.decision_map,
        .learned =
            {
                .models = sequence.learned_models.get(),
                .kernels = nn_kernels(*sequence.kernels),
                .scratch = &buffers.learned,
                .nets = sequence.partition_nets.get(),
                .net_scratch = &buffers.partition_net,
            },
        .inter_picture = !picture.is_intra(),
        .screen_content = picture.screen_content,
        .qindex = quantizer_.qindex,
        .bit_depth = sequence.bit_depth,
        .format = sequence.format,
        .mi_rows = sequence.mi_rows,
        .mi_cols = sequence.mi_cols,
    };
    if (picture.features.partition_net != 0) {
        decision_picture_.net_picture = partition_net_picture_inputs_of({
            .intra = picture.is_intra(),
            .temporal_layer = picture.temporal_layer,
            .qindex = picture.qindex,
            .rdmult = picture.rdmult,
            .screen_content = picture.screen_content,
        });
    }
    tools_ = intra_frame_tools(sequence, picture.is_intra());
    tools_.allow_screen_content_tools = picture.screen_content;
    tools_.enable_idtx_intra = sequence.fsc && picture.frame.screen_sequence;
    tools_.allow_intrabc = picture.frame.allow_intrabc;
    if (tools_.allow_intrabc) {
        motion_grid_ = coding_.mode_info.mv_ref_grid();
    }
    if (picture.inter) {
        inter_ = &*picture.inter;
        motion_grid_ = coding_.mode_info.mv_ref_grid();
        motion_grid_.scan = &mv_scan_;
        if (!coding_.decisions.banks.empty()) {
            banks_ = &coding_.decisions.banks[row_slot(sb_row_)];
        }
    }
    auto const index = static_cast<size_t>(sb_index_);
    if (!picture.decision_log.empty()) {
        log_ = &picture.decision_log[index];
    }
    if (!picture.recorded_answers.empty()) {
        answers_ = &picture.recorded_answers[index];
    }
    if (!picture.search_labels.empty()
        && label_sampled(
            sequence.decisions,
            picture.is_intra(),
            picture.display_order,
            sb_index_
        )) {
        labels_ = &picture.search_labels[index];
    }
}

void SuperblockSearch::run() {
    // The committed rate is only reported.
    buffers_.counter.set_exact(report_exact_);
    load_entropy();
    load_context();
    compute_sums();
    ++buffers_.stamp;
    if (buffers_.refinement_memo) {
        for (auto& tile : buffers_.refinement_memo->tiles) {
            tile.key.references = {};
        }
    }
    buffers_.nodes.clear();
    buffers_.partition_net.forget_answers();
    buffers_.skip_samples.resize_down(0);
    buffers_.saved.clear();
    buffers_.best.clear();

    SuperblockFeatures const sb_features{
        .picture = &decision_picture_,
        .sb_row = sb_row_,
        .sb_col = sb_col_,
        .rect = {.mi_row = root_.mi_row, .mi_col = root_.mi_col, .size = root_.size},
        .luma = statistics(root_),
    };
    if (inter_ != nullptr) {
        estimate_motion();
        gather_area_motion();
    }
    if (banks_ != nullptr) {
        // AV2 spec 5.20.2.1 decode_tile: clear_left_context empties the banks at the start of a
        // superblock row, and reset_refmv_bank seeds them at each superblock from the row above,
        // which the wavefront has finished.
        bool const top = sb_row_ == tile_rect_.sb_row_begin;
        if (sb_col_ == tile_rect_.sb_col_begin) {
            clear_mv_banks(*banks_);
        }
        reset_refmv_bank(
            *banks_,
            motion_grid_,
            inter_->prediction,
            root_.mi_row,
            root_.mi_col,
            top
        );
    }
    SuperblockPrior const prior = policy_.superblock(sb_features);
    record(
        {
            .kind = DecisionKind::Superblock,
            .size = root_.size,
            .mi_row = mi16(root_.mi_row),
            .mi_col = mi16(root_.mi_col),
        },
        to_answer(prior)
    );
    rdmult_ = scaled_rd_multiplier(
        quantizer_.rdmult,
        prior.lambda_scale_q4 == 0 ? 16 : prior.lambda_scale_q4
    );
    satd_multiplier_ = satd_multiplier_q8(rdmult_);
    LambdaFactors const& lambda = picture_.lambda;
    motion_multiplier_ = satd_multiplier_q8(apply_lambda_factor(rdmult_, lambda.motion));
    trellis_rdmult_ = {
        rdoq_multiplier(rdmult_, lambda.trellis_luma),
        rdoq_multiplier(rdmult_, lambda.trellis_chroma),
    };

    [[maybe_unused]] RdCost const cost = search(root_, 0, 0);
    NY_ASSERT(cost < infeasible_cost);

    final_ = true;
    superblock_.partitions.clear();
    superblock_.eobs.clear();
    superblock_.coefficients.clear();
    superblock_.tx_types.clear();
    superblock_.cctx_types.clear();
    superblock_.inter_modes.clear();
    superblock_.copy_modes.clear();
    bool const sdp = sequence_.sdp != 0 && (inter_ == nullptr || sequence_.sdp >= 2);
    RdCost const applied = sdp ? apply_sdp(root_, inter_ != nullptr) : apply(root_);
    NY_ASSERT(sdp || applied == cost);
    superblock_.cost = applied;
    superblock_.estimated_rate = estimated_;
    superblock_.committed_rate = committed_;
    superblock_.exact_rate = exact_;
    store_context();
    store_entropy();
}

uint16_t SuperblockSearch::mi16(int value) {
    return static_cast<uint16_t>(value);
}

size_t SuperblockSearch::row_slot(int sb_row) const {
    size_t const columns = tile_column_count(sequence_);
    size_t const column = tile_column(sequence_, tile_rect_);
    return (static_cast<size_t>(sb_row) * columns) + column;
}

size_t SuperblockSearch::entropy_slot(int sb_row, bool start) const {
    return (2 * row_slot(sb_row)) + (start ? 1 : 0);
}

FrameContext& SuperblockSearch::running() {
    return coding_.decisions.entropy[entropy_slot(sb_row_, false)];
}

void SuperblockSearch::load_entropy() {
    if (sb_col_ == tile_rect_.sb_col_begin) {
        if (sb_row_ == tile_rect_.sb_row_begin) {
            running() = *coding_.initial_cdfs;
        } else {
            running() = coding_.decisions.entropy[entropy_slot(sb_row_, true)];
        }
    }
    *buffers_.frozen = running();
    buffers_.tables->refresh(*buffers_.frozen);
    rates_.set_context(*buffers_.frozen);
    if (inter_ != nullptr && !tools_.segmentation_enabled
        && sequence_.decisions.rate_model == RateModelKind::Estimated
        && InterModeRates::supported(inter_->tools)) {
        inter_rates_.emplace(*buffers_.frozen, inter_->tools.max_drl_bits);
    }
    if (report_exact_ && sequence_.decisions.rate_model != RateModelKind::Exact) {
        buffers_.exact.set_context(*buffers_.frozen);
    }
    buffers_.memo.clear();
    if (inter_ != nullptr) {
        mv_rates_.emplace(buffers_.frozen->nmvc, inter_->tools.frame_precision);
    }
}

void SuperblockSearch::store_entropy() {
    int const seed_col = std::min(tile_rect_.sb_col_begin + 1, tile_rect_.sb_col_end - 1);
    if (sb_col_ == seed_col && sb_row_ + 1 < tile_rect_.sb_row_end) {
        coding_.decisions.entropy[entropy_slot(sb_row_ + 1, true)] = running();
    }
}

int SuperblockSearch::sb_mi() const {
    return sequence_.superblock_size_mi;
}

int SuperblockSearch::ss_x(int plane) const {
    return plane == 0 ? 0 : subsampling_x(sequence_.format);
}

int SuperblockSearch::ss_y(int plane) const {
    return plane == 0 ? 0 : subsampling_y(sequence_.format);
}

size_t SuperblockSearch::grid(int mi_row, int mi_col) const {
    return (static_cast<size_t>(mi_row - root_.mi_row + 1) * grid_stride)
           + static_cast<size_t>(mi_col - root_.mi_col + 1);
}

void SuperblockSearch::load_grid_cell(int mi_row, int mi_col) {
    size_t const cell = grid(mi_row, mi_col);
    context_.joint[cell] = {luma_joint_mode(PredictionMode::Dc, 0), false};
    context_.flags[cell] = 0;
    if (!tile_.contains(mi_row, mi_col)) {
        return;
    }
    BlockModeInfo const* const info = coding_.mode_info.find(PlaneGroup::Luma, mi_row, mi_col);
    NY_ASSERT(info != nullptr);
    unsigned flags = flag_if(info->fsc_mode, CellFlag::Fsc) | flag_if(info->skip, CellFlag::Skip)
                     | flag_if(info->skip_mode, CellFlag::SkipMode)
                     | flag_if(has_wedge(*info), CellFlag::MaskedCompound);
    if (!info->is_inter || (tools_.allow_intrabc && sequence_.sdp != 0)) {
        // An inter block reads as DC_PRED to the intra mode contexts (AVM: it stores DC_PRED
        // as its intra mode).
        auto const mode = static_cast<PredictionMode>(info->mode);
        auto const* chroma = sequence_.sdp == 0
                                 ? nullptr
                                 : coding_.mode_info.find(PlaneGroup::Chroma, mi_row, mi_col);
        auto const uv = static_cast<UvPredictionMode>((chroma != nullptr ? chroma : info)->uv_mode);
        context_.joint[cell] = {luma_joint_mode(mode, info->angle_delta), info->dip != 0};
        flags |= flag_if(is_smooth(mode), CellFlag::YSmooth)
                 | flag_if(is_smooth(uv), CellFlag::UvSmooth)
                 | flag_if(uv == UvPredictionMode::Cfl, CellFlag::UvCfl)
                 | flag_if(info->mrl_index > 0, CellFlag::UsesMrl);
    }
    context_.flags[cell] = static_cast<uint8_t>(flags);
}

void SuperblockSearch::load_context() {
    DecisionContexts const& saved = coding_.decisions;
    bool const top = sb_row_ == tile_rect_.sb_row_begin;
    bool const left = sb_col_ == tile_rect_.sb_col_begin;
    auto const col0 = static_cast<size_t>(root_.mi_col);
    size_t const row0 = static_cast<size_t>(sb_row_) * static_cast<size_t>(sb_mi());
    for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
        if (tools_.allow_screen_content_tools) {
            // The palette cache drops the above palette at every 64-row boundary.
            context_.above_palettes[i] = {};
            int const r = root_.mi_row + static_cast<int>(i);
            context_.left_palettes[i] = left || r >= sequence_.mi_rows
                                            ? Palette{}
                                            : coding_.palette_at(r, root_.mi_col - 1).palette;
        }
        context_.above_sizes[i] = top ? cleared_partition_context : saved.above_sizes[col0 + i];
        context_.left_sizes[i] = left ? cleared_partition_context : saved.left_sizes[row0 + i];
    }
    for (int plane = 0; plane < planes_; ++plane) {
        auto const p = static_cast<size_t>(plane);
        size_t const x0 = col0 >> static_cast<unsigned>(ss_x(plane));
        for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
            context_.above_coefficients[p][i] = top || x0 + i >= saved.above_coefficients[p].size()
                                                    ? uint8_t{0}
                                                    : saved.above_coefficients[p][x0 + i];
            context_.left_coefficients[p][i] =
                left ? uint8_t{0} : saved.left_coefficients[p][row0 + i];
        }
    }
    std::ranges::fill(context_.joint, JointModeCell{});
    std::ranges::fill(context_.flags, uint8_t{0});
    std::ranges::fill(context_.coded, uint8_t{0});
    for (int c = -1; c < sb_mi(); ++c) {
        load_grid_cell(root_.mi_row - 1, root_.mi_col + c);
    }
    for (int r = 0; r < sb_mi(); ++r) {
        load_grid_cell(root_.mi_row + r, root_.mi_col - 1);
    }
}

void SuperblockSearch::store_context() {
    DecisionContexts& saved = coding_.decisions;
    auto const col0 = static_cast<size_t>(root_.mi_col);
    size_t const row0 = static_cast<size_t>(sb_row_) * static_cast<size_t>(sb_mi());
    for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
        saved.above_sizes[col0 + i] = context_.above_sizes[i];
        saved.left_sizes[row0 + i] = context_.left_sizes[i];
    }
    for (int plane = 0; plane < planes_; ++plane) {
        auto const p = static_cast<size_t>(plane);
        size_t const x0 = col0 >> static_cast<unsigned>(ss_x(plane));
        size_t const count = static_cast<size_t>(sb_mi()) >> static_cast<unsigned>(ss_x(plane));
        for (size_t i = 0; i < count && x0 + i < saved.above_coefficients[p].size(); ++i) {
            saved.above_coefficients[p][x0 + i] = context_.above_coefficients[p][i];
        }
        for (size_t i = 0; std::cmp_less(i, sb_mi()); ++i) {
            saved.left_coefficients[p][row0 + i] = context_.left_coefficients[p][i];
        }
    }
}

void SuperblockSearch::compute_sums() {
    // Search excludes shared chroma, so every boundary lies on a 4x4 chroma
    // unit. Accumulate the corresponding luma samples in one kernel call.
    int const dx = 1 << partition_picture_.ss_x;
    int const dy = 1 << partition_picture_.ss_y;
    int const rows = std::min(sb_mi(), sequence_.mi_rows - root_.mi_row);
    int const cols = std::min(sb_mi(), sequence_.mi_cols - root_.mi_col);
    ConstPlaneView const luma = std::as_const(picture_.source).coded_plane(0);
    for (int r = 0; r < rows; r += dy) {
        SampleSums row;
        size_t cell = (static_cast<size_t>((r / dy) + 1) * grid_stride) + 1;
        for (int c = 0; c < cols; c += dx, ++cell) {
            row += sequence_.kernels->sample_sums(
                luma,
                (root_.mi_col + c) * 4,
                (root_.mi_row + r) * 4,
                std::min(dx, cols - c) * 4,
                std::min(dy, rows - r) * 4
            );
            buffers_.sums[cell] = buffers_.sums[cell - grid_stride];
            buffers_.sums[cell] += row;
        }
    }
}

SourceStatistics SuperblockSearch::statistics(PartitionBlock const& block) const {
    int const row_end = std::min(block.mi_row + block_height_mi(block.size), sequence_.mi_rows);
    int const col_end = std::min(block.mi_col + block_width_mi(block.size), sequence_.mi_cols);
    int const sx = partition_picture_.ss_x;
    int const sy = partition_picture_.ss_y;
    int const mi_rows = sequence_.mi_rows;
    int const mi_cols = sequence_.mi_cols;
    auto const corner = [this, sx, sy, mi_rows, mi_cols](int row, int col) -> SampleSums const& {
        NY_ASSERT(row == mi_rows || (row & sy) == 0);
        NY_ASSERT(col == mi_cols || (col & sx) == 0);
        auto const r = static_cast<size_t>((row - root_.mi_row + sy) >> sy);
        auto const c = static_cast<size_t>((col - root_.mi_col + sx) >> sx);
        return buffers_.sums[(r * grid_stride) + c];
    };
    SampleSums sums = corner(row_end, col_end);
    sums += corner(block.mi_row, block.mi_col);
    for (SampleSums const* edge :
         {&corner(row_end, block.mi_col), &corner(block.mi_row, col_end)}) {
        sums.sum -= edge->sum;
        sums.sum_squares -= edge->sum_squares;
        sums.gradient_x -= edge->gradient_x;
        sums.gradient_y -= edge->gradient_y;
        for (size_t i = 0; i < gradient_bins; ++i) {
            sums.gradient_histogram[i] -= edge->gradient_histogram[i];
        }
    }
    return source_statistics(sums, (row_end - block.mi_row) * (col_end - block.mi_col) * 16);
}

BlockSize SuperblockSearch::neighbour_size(BlockSize size) {
    return size == cleared_partition_context ? BlockSize::Invalid : size;
}

BlockFeatures SuperblockSearch::block_features(PartitionBlock const& block) const {
    int const w = block_width_mi(block.size);
    int const h = block_height_mi(block.size);
    int const last_row = std::min(block.mi_row + h, root_.mi_row + sb_mi()) - 1;
    BlockFeatures features{
        .picture = &decision_picture_,
        .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
        .luma = statistics(block),
        .left_joint_mode = context_.joint[grid(last_row, block.mi_col - 1)].index(),
        .above_joint_mode = context_.joint[grid(block.mi_row - 1, block.mi_col + w - 1)].index(),
        .left_size =
            neighbour_size(context_.left_sizes[static_cast<size_t>(block.mi_row - root_.mi_row)]),
        .above_size =
            neighbour_size(context_.above_sizes[static_cast<size_t>(block.mi_col - root_.mi_col)]),
        .separate_chroma = block.tree_type == TreeType::Chroma,
    };
    for (int plane = 0; plane < planes_; ++plane) {
        ConstPlaneView const source = std::as_const(picture_.source).coded_plane(plane);
        int const x = (block.mi_col * 4) >> ss_x(plane);
        int const y = (block.mi_row * 4) >> ss_y(plane);
        int const width = std::min(block_width(block.size) >> ss_x(plane), source.width - x);
        int const height = std::min(block_height(block.size) >> ss_y(plane), source.height - y);
        features.source[static_cast<size_t>(plane)] = source.subview(x, y, width, height);
    }
    return features;
}

void SuperblockSearch::record(DecisionKey const& key, DecisionAnswer const& answer) {
    if (answers_ != nullptr) {
        answers_->push_back({.key = key, .answer = answer});
    }
}

DecisionNote SuperblockSearch::note(DecisionKey const& key, bool decides) {
    return {final_ || !decides ? nullptr : log_, key, full_search_};
}

DecisionKey SuperblockSearch::key(DecisionKind kind, PartitionBlock const& block, uint16_t sub) {
    return {
        .kind = kind,
        .size = block.size,
        .mi_row = mi16(block.mi_row),
        .mi_col = mi16(block.mi_col),
        .sub = block.tree_type == TreeType::Chroma ? uint16_t{1} : sub,
    };
}

template<typename Visit>
void SuperblockSearch::for_each_context_run(Checkpoint const& checkpoint, Visit const& visit) {
    BlockRect const& rect = checkpoint.rect;
    auto const row = static_cast<size_t>(rect.mi_row - root_.mi_row);
    auto const col = static_cast<size_t>(rect.mi_col - root_.mi_col);
    auto const rows = static_cast<size_t>(block_height_mi(rect.size));
    auto const cols = static_cast<size_t>(block_width_mi(rect.size));
    // A plane's units of the block: those it starts in up to those it ends in.
    auto const units = [](size_t first, size_t count, int shift) {
        auto const s = static_cast<unsigned>(shift);
        size_t const begin = first >> s;
        size_t const end = (first + count + (size_t{1} << s) - 1) >> s;
        return std::pair{begin, end - begin};
    };
    for (int plane = checkpoint.planes_begin; plane < checkpoint.planes_end; ++plane) {
        auto const p = static_cast<size_t>(plane);
        auto const [x, width] = units(col, cols, ss_x(plane));
        auto const [y, height] = units(row, rows, ss_y(plane));
        visit(std::as_writable_bytes(std::span{context_.above_coefficients[p]}.subspan(x, width)));
        visit(std::as_writable_bytes(std::span{context_.left_coefficients[p]}.subspan(y, height)));
    }
    if (!checkpoint.partition) {
        return;
    }
    visit(std::as_writable_bytes(std::span{context_.above_sizes}.subspan(col, cols)));
    visit(std::as_writable_bytes(std::span{context_.left_sizes}.subspan(row, rows)));
    if (tools_.allow_screen_content_tools) {
        visit(std::as_writable_bytes(std::span{context_.above_palettes}.subspan(col, cols)));
        visit(std::as_writable_bytes(std::span{context_.left_palettes}.subspan(row, rows)));
    }
    if (!checkpoint.copy_grid) {
        return;
    }
    for (size_t r = row; r < row + rows; ++r) {
        size_t const cell = ((r + 1) * grid_stride) + col + 1;
        visit(std::as_writable_bytes(std::span{context_.joint}.subspan(cell, cols)));
        visit(std::as_writable_bytes(std::span{context_.flags}.subspan(cell, cols)));
        visit(
            std::as_writable_bytes(std::span{context_.coded}.subspan((r * max_sb_mi) + col, cols))
        );
    }
}

template<typename Visit>
void SuperblockSearch::for_each_sample_row(BlockRect const& rect, int plane, Visit const& visit) {
    PlaneRect const area = plane_area(rect, plane);
    PlaneView const recon = picture_.reconstruction->coded_plane(plane);
    for (int y = 0; y < area.height; ++y) {
        visit(recon.row(area.y + y)
                  .subspan(static_cast<size_t>(area.x), static_cast<size_t>(area.width)));
    }
}

namespace {

// Most context runs fit in two overlapping moves. Palette rows and the largest
// superblock edges can be longer.
void copy_context_run(std::span<std::byte const> const from, std::span<std::byte> const to) {
    size_t const n = from.size();
    auto const ends = [&](size_t piece) {
        std::copy_n(from.begin(), piece, to.begin());
        std::copy_n(
            from.end() - static_cast<ptrdiff_t>(piece),
            piece,
            to.end() - static_cast<ptrdiff_t>(piece)
        );
    };
    if (n > 32) {
        std::ranges::copy(from, to.begin());
    } else if (n >= 16) {
        ends(16);
    } else if (n >= 8) {
        ends(8);
    } else if (n >= 4) {
        ends(4);
    } else if (n >= 2) {
        ends(2);
    } else if (n == 1) {
        to[0] = from[0];
    }
}

} // namespace

template<bool winner>
void SuperblockSearch::push_state(PartitionBlock const& block, int planes_begin, int planes_end) {
    StateStack& stack = winner ? buffers_.best : buffers_.saved;
    bool const whole_block = planes_begin == 0 && planes_end == planes_;
    Checkpoint const checkpoint{
        .samples = stack.samples.size(),
        .context = stack.context.size(),
        .units = stack.units.size(),
        .motion = stack.motion.size(),
        .partition = whole_block || block.tree_type == TreeType::Chroma,
        .copy_grid = winner || block.tree_type == TreeType::Chroma,
        .motion_grid = whole_block && (inter_ != nullptr || tools_.allow_intrabc),
        .banks = whole_block && banks_ != nullptr,
        .planes_begin = planes_begin,
        .planes_end = planes_end,
        .rect = {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
    };
    if (checkpoint.banks) {
        stack.banks.push_back(*banks_);
    }
    if (winner && checkpoint.motion_grid) {
        // The motion of the rectangle: its units, and the records of the blocks whose top-left
        // lies in it (a block coded inside the rectangle lies inside it).
        ModeInfoGrid& grid = coding_.mode_info;
        int const row_end = std::min(block.mi_row + block_height_mi(block.size), sequence_.mi_rows);
        int const col_end = std::min(block.mi_col + block_width_mi(block.size), sequence_.mi_cols);
        auto const cols = static_cast<size_t>(std::max(0, col_end - block.mi_col));
        for (int r = block.mi_row; r < row_end; ++r) {
            size_t const first = grid.cell(r, block.mi_col);
            std::span<MvRefUnit const> const row = grid.motion_units(first, cols);
            std::ranges::copy(row, stack.units.push(cols).begin());
            for (size_t c = 0; c < cols; ++c) {
                if (std::cmp_equal(row[c].block, first + c)) {
                    stack.motion.push_back(
                        {.cell = first + c, .block = grid.motion_block(first + c)}
                    );
                }
            }
        }
    }
    if constexpr (winner) {
        for (int plane = planes_begin; plane < planes_end; ++plane) {
            for_each_sample_row(checkpoint.rect, plane, [&](std::span<Sample> row) {
                std::ranges::copy(row, stack.samples.push(row.size()).begin());
            });
        }
    }
    // Every run is written at its place in the most a block's context takes; what is not
    // used is given back.
    std::span<std::byte> const saved = stack.context.push(sizeof(BlockContext));
    size_t used = 0;
    for_each_context_run(checkpoint, [&](std::span<std::byte const> run) {
        copy_context_run(run, saved.subspan(used, run.size()));
        used += run.size();
    });
    stack.context.resize_down(checkpoint.context + used);
    stack.checkpoints.push_back(checkpoint);
}

template<bool winner>
void SuperblockSearch::restore_state() {
    StateStack const& stack = winner ? buffers_.best : buffers_.saved;
    Checkpoint const& checkpoint = stack.checkpoints.back();
    if constexpr (winner) {
        std::span<Sample const> samples = stack.samples.from(checkpoint.samples);
        for (int plane = checkpoint.planes_begin; plane < checkpoint.planes_end; ++plane) {
            for_each_sample_row(checkpoint.rect, plane, [&](std::span<Sample> row) {
                std::ranges::copy(samples.first(row.size()), row.begin());
                samples = samples.subspan(row.size());
            });
        }
    } else if (checkpoint.partition && !checkpoint.copy_grid) {
        // A new partition must see no decoded corners or motion candidates.
        // Its samples and mode flags are overwritten before they can be read.
        BlockRect const& rect = checkpoint.rect;
        auto const row = static_cast<size_t>(rect.mi_row - root_.mi_row);
        auto const col = static_cast<size_t>(rect.mi_col - root_.mi_col);
        for (size_t r = row; r < row + static_cast<size_t>(rect.height_mi()); ++r) {
            std::fill_n(
                context_.coded.begin() + (r * max_sb_mi) + col,
                rect.width_mi(),
                uint8_t{0}
            );
        }
        if (checkpoint.motion_grid) {
            coding_.mode_info.forget_motion(rect);
        }
    }
    std::span<std::byte const> context = stack.context.from(checkpoint.context);
    for_each_context_run(checkpoint, [&](std::span<std::byte> run) {
        copy_context_run(context.first(run.size()), run);
        context = context.subspan(run.size());
    });
    if (winner && checkpoint.motion_grid) {
        ModeInfoGrid& grid = coding_.mode_info;
        BlockRect const& rect = checkpoint.rect;
        int const row_end = std::min(rect.mi_row + block_height_mi(rect.size), sequence_.mi_rows);
        int const col_end = std::min(rect.mi_col + block_width_mi(rect.size), sequence_.mi_cols);
        auto const cols = static_cast<size_t>(std::max(0, col_end - rect.mi_col));
        std::span<MvRefUnit const> units = stack.units.from(checkpoint.units);
        for (int r = rect.mi_row; r < row_end; ++r) {
            std::ranges::copy(
                units.first(cols),
                grid.motion_units(grid.cell(r, rect.mi_col), cols).begin()
            );
            units = units.subspan(cols);
        }
        for (size_t i = checkpoint.motion; i < stack.motion.size(); ++i) {
            grid.motion_block(stack.motion[i].cell) = stack.motion[i].block;
        }
    }
    if (checkpoint.banks) {
        *banks_ = stack.banks.back();
    }
}

void SuperblockSearch::pop_state(StateStack& stack) {
    Checkpoint const& checkpoint = stack.checkpoints.back();
    stack.samples.resize_down(checkpoint.samples);
    stack.context.resize_down(checkpoint.context);
    stack.units.resize_down(checkpoint.units);
    stack.motion.resize(checkpoint.motion);
    if (checkpoint.banks) {
        stack.banks.pop_back();
    }
    stack.checkpoints.pop_back();
}

void SuperblockSearch::push_checkpoint(
    PartitionBlock const& block,
    int planes_begin,
    int planes_end
) {
    push_state<false>(block, planes_begin, planes_end);
}

void SuperblockSearch::restore_checkpoint() {
    restore_state<false>();
}

void SuperblockSearch::pop_checkpoint() {
    pop_state(buffers_.saved);
}

void SuperblockSearch::keep_best(
    BestState& best,
    PartitionBlock const& block,
    int planes_begin,
    int planes_end
) {
    if (best.where == BestState::Where::Copied) {
        pop_state(buffers_.best);
    }
    best = {
        .where = BestState::Where::InPlace,
        .block = block,
        .planes_begin = planes_begin,
        .planes_end = planes_end,
    };
}

void SuperblockSearch::restore_checkpoint(BestState& best) {
    if (best.where == BestState::Where::InPlace) {
        push_state<true>(best.block, best.planes_begin, best.planes_end);
        best.where = BestState::Where::Copied;
    }
    restore_checkpoint();
}

void SuperblockSearch::take_best(BestState& best) {
    if (best.where == BestState::Where::Copied) {
        restore_state<true>();
        pop_state(buffers_.best);
    }
    best.where = BestState::Where::None;
}

PlaneRect SuperblockSearch::plane_area(BlockRect const& rect, int plane) const {
    ConstPlaneView const recon = std::as_const(*picture_.reconstruction).coded_plane(plane);
    int const x = (rect.mi_col * 4) >> ss_x(plane);
    int const y = (rect.mi_row * 4) >> ss_y(plane);
    return {
        .x = x,
        .y = y,
        .width = std::max(0, std::min(block_width(rect.size) >> ss_x(plane), recon.width - x)),
        .height = std::max(0, std::min(block_height(rect.size) >> ss_y(plane), recon.height - y)),
    };
}

size_t SuperblockSearch::cache_cell(PartitionBlock const& block) const {
    auto const r = static_cast<size_t>(block.mi_row - root_.mi_row);
    auto const c = static_cast<size_t>(block.mi_col - root_.mi_col);
    return (((r * max_sb_mi) + c) * block_size_count) + to_index(block.size);
}

CacheNode const* SuperblockSearch::cached(PartitionBlock const& block) const {
    size_t const cell = cache_cell(block);
    if (buffers_.cache_stamp[cell] != buffers_.stamp) {
        return nullptr;
    }
    return &buffers_.nodes[buffers_.cache_slot[cell]];
}

void SuperblockSearch::cache(PartitionBlock const& block, CacheNode const& node) {
    size_t const cell = cache_cell(block);
    buffers_.cache_stamp[cell] = buffers_.stamp;
    buffers_.cache_slot[cell] = static_cast<uint32_t>(buffers_.nodes.size());
    buffers_.nodes.push_back(node);
    // Only children leave their winning reconstruction in the picture. Exclude
    // predictions that read current neighbours or produce a refined motion field.
    LeafDecision& leaf = buffers_.nodes.back().leaf;
    if (node.partition != PartitionType::None || !leaf.skip || inter_ == nullptr
        || tools_.allow_intrabc || block.size == root_.size || large_block(block.size)
        || leaf.inter.intra || leaf.inter.bawp != BawpChoice::Off
        || leaf.inter.refinemv == RefineMv::On || leaf.inter.refs[0] == tip_frame) {
        return;
    }
    auto& samples = buffers_.skip_samples;
    // Bound per-worker scratch even when many overlapping rectangles win with skip.
    constexpr size_t capacity = size_t{1} << 18U;
    if (samples.size() + (3 * area(block_width(block.size), block_height(block.size))) > capacity) {
        return;
    }
    leaf.skip_offset = static_cast<int32_t>(samples.size());
    BlockRect const rect{.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size};
    for (int plane = 0; plane < planes_; ++plane) {
        for_each_sample_row(rect, plane, [&](std::span<Sample> row) {
            std::ranges::copy(row, samples.push(row.size()).begin());
        });
    }
}

Rate SuperblockSearch::partition_rate(PartitionSyntax const& syntax) {
    // Every leaf trial or replay starts with its partition. Even a cached leaf
    // can see different neighbours when reached through another partition.
    inter_context_.reset();
    mv_scan_.reset();
    Rate const estimate = rates_.partition(syntax);
    if (final_) {
        account(estimate, buffers_.counter.partition(running(), syntax), [&] {
            return buffers_.exact.partition(syntax);
        });
    }
    return estimate;
}

Rate SuperblockSearch::mode_info_estimate(IntraBlockSyntax const& syntax) {
    if (syntax.tree != TreeType::Shared || syntax.palette.size != 0 || syntax.tools.allow_intrabc
        || syntax.tools.enable_idtx_intra) {
        return inter_ == nullptr ? rates_.intra_mode_info(syntax)
                                 : rates_.inter_frame_mode_info(inter_frame_syntax(syntax));
    }
    // A luma candidate fits in seven bits. The two high bits of the above joint
    // mode byte hold the use_dip context, including when DC declines DIP.
    int const candidate = syntax.luma.use_dip
                              ? luma_joint_mode_count + syntax.luma.dip_mode
                                    + (syntax.luma.dip_transpose ? dip_mode_count : 0)
                              : luma_joint_mode(syntax.luma.mode, syntax.luma.angle_delta);
    int const dip_ctx = tools_.enable_intra_dip ? dip_context(syntax.neighbours) : 0;
    uint64_t const key =
        (uint64_t{1} << 40U) | (static_cast<uint64_t>(to_index(syntax.size)) << 32U)
        | (static_cast<uint64_t>(syntax.is_chroma_ref) << 31U)
        | (static_cast<uint64_t>(candidate) << 24U) | (static_cast<uint64_t>(dip_ctx) << 6U)
        | (static_cast<uint64_t>(to_index(syntax.chroma.mode)) << 16U)
        | (static_cast<uint64_t>(syntax.left_joint_mode) << 8U)
        | static_cast<uint64_t>(syntax.above_joint_mode)
        | (static_cast<uint64_t>(is_cfl_context(syntax.chroma_above_cfl, syntax.chroma_left_cfl))
           << 41U)
        | (static_cast<uint64_t>(syntax.luma.mrl_index) << 43U)
        | (static_cast<uint64_t>(mrl_index_context(syntax.neighbours)) << 45U)
        | (cfl_key(syntax.chroma) << 54U);
    if (inter_ == nullptr) {
        if (Rate const* const known = buffers_.memo.find(key)) {
            return *known;
        }
        Rate const rate = rates_.intra_mode_info(syntax);
        buffers_.memo.insert(key, rate);
        return rate;
    }
    // In an inter frame the syntax also reads the neighbours' skip modes and whether they
    // are inter blocks.
    uint64_t const inter_key =
        key | inter_context(syntax.mi_row, syntax.mi_col, syntax.size).memo_key;
    if (Rate const* const known = buffers_.memo.find(inter_key)) {
        return *known;
    }
    Rate const rate = rates_.inter_frame_mode_info(inter_frame_syntax(syntax));
    buffers_.memo.insert(inter_key, rate);
    return rate;
}

Rate SuperblockSearch::mode_info_rate(IntraBlockSyntax const& syntax) {
    Rate const estimate = mode_info_estimate(syntax);
    if (final_) {
        if (inter_ != nullptr) {
            InterBlockSyntax const inter = inter_frame_syntax(syntax);
            account(estimate, buffers_.counter.inter_frame_mode_info(running(), inter), [&] {
                return buffers_.exact.inter_frame_mode_info(inter);
            });
        } else {
            account(estimate, buffers_.counter.intra_mode_info(running(), syntax), [&] {
                return buffers_.exact.intra_mode_info(syntax);
            });
        }
    }
    return estimate;
}

Rate SuperblockSearch::tx_size_rate(BlockTxSyntax const& syntax) {
    uint64_t const key = (uint64_t{2} << 40U) | (static_cast<uint64_t>(syntax.fsc_mode) << 17U)
                         | (static_cast<uint64_t>(syntax.is_inter) << 16U)
                         | (static_cast<uint64_t>(to_index(syntax.block_size)) << 8U)
                         | static_cast<uint64_t>(to_index(syntax.partition));
    Rate const* const known = buffers_.memo.find(key);
    Rate const estimate = known != nullptr ? *known : rates_.tx_size(syntax);
    if (known == nullptr) {
        buffers_.memo.insert(key, estimate);
    }
    if (final_) {
        account(estimate, buffers_.counter.tx_size(running(), syntax), [&] {
            return buffers_.exact.tx_size(syntax);
        });
    }
    return estimate;
}

RdCost SuperblockSearch::cost(Rate rate, int64_t sse) const {
    return rd_cost(rdmult_, rate, pixel_distortion(sse));
}

PartitionSyntax SuperblockSearch::partition_syntax(
    PartitionBlock const& block,
    PartitionType partition
) const {
    auto const row = static_cast<size_t>(block.mi_row - root_.mi_row);
    auto const col = static_cast<size_t>(block.mi_col - root_.mi_col);
    return {
        .picture = partition_picture_,
        .block = block,
        .neighbours = partition_neighbours(
            std::span<BlockSize const>{context_.above_sizes}.subspan(col),
            std::span<BlockSize const>{context_.left_sizes}.subspan(row),
            block.size
        ),
        .partition = partition,
    };
}

IntraBlockSyntax SuperblockSearch::mode_syntax(
    PartitionBlock const& block,
    LumaMode luma,
    UvPredictionMode uv,
    bool with_chroma,
    CflChoice cfl
) const {
    IntraBlockSyntax syntax;
    syntax.tools = tools_;
    syntax.tree = block.tree_type;
    syntax.intra_region = inter_ != nullptr && block.tree_type != TreeType::Shared;
    syntax.size = block.size;
    syntax.mi_row = block.mi_row;
    syntax.mi_col = block.mi_col;
    syntax.is_chroma_ref = with_chroma;
    if (tools_.allow_screen_content_tools) {
        syntax.palette = active_palette_;
        syntax.above_palette =
            context_.above_palettes[static_cast<size_t>(block.mi_col - root_.mi_col)];
        syntax.left_palette =
            context_.left_palettes[static_cast<size_t>(block.mi_row - root_.mi_row)];
    }
    syntax.chroma_size = block.size;
    syntax.luma = luma_mode_syntax(luma, fsc_);
    syntax.chroma = chroma_mode_syntax(uv, cfl);
    syntax.neighbours = intra_mode_neighbours(
        block.mi_row,
        block.mi_col,
        block.size,
        sequence_.superblock_size,
        tile_,
        [&](int row, int col) {
            return IntraNeighbour{
                .fsc_mode = context_.has(grid(row, col), CellFlag::Fsc),
                .uses_mrl = context_.has(grid(row, col), CellFlag::UsesMrl) ? 1 : 0,
                .use_dip = context_.joint[grid(row, col)].uses_dip(),
                .intrabc = tools_.allow_intrabc && context_.has(grid(row, col), CellFlag::Skip),
            };
        }
    );
    int const h = block_height_mi(block.size);
    int const w = block_width_mi(block.size);
    if (tools_.allow_intrabc) {
        auto const neighbours = nyav2::inter_neighbours(
            block.mi_row,
            block.mi_col,
            block.size,
            sequence_.superblock_size,
            tile_,
            [&](int row, int col) {
                return InterNeighbour{.skip = context_.has(grid(row, col), CellFlag::Skip)};
            }
        );
        syntax.neighbour_skips = {neighbours[1].entries[0].skip, neighbours[1].entries[1].skip};
    }
    syntax.left_joint_mode = context_.joint[grid(block.mi_row + h - 1, block.mi_col - 1)].index();
    syntax.above_joint_mode = context_.joint[grid(block.mi_row - 1, block.mi_col + w - 1)].index();
    // The block carries its own chroma, so ChromaMiRow and ChromaMiCol are its own.
    syntax.chroma_above_cfl =
        tile_.contains(block.mi_row - 1, block.mi_col)
        && context_.has(grid(block.mi_row - 1, block.mi_col), CellFlag::UvCfl);
    syntax.chroma_left_cfl = tile_.contains(block.mi_row, block.mi_col - 1)
                             && context_.has(grid(block.mi_row, block.mi_col - 1), CellFlag::UvCfl);
    return syntax;
}

BlockTxSyntax SuperblockSearch::tx_syntax(BlockSize size, TxPartition partition) const {
    return {
        .block_size = size,
        .is_inter = inter_block_,
        .fsc_mode = fsc_,
        .tx_mode_select = true,
        .partition = partition,
    };
}

TxTypeContext SuperblockSearch::tx_type_context(TxSize size, LumaMode luma) const {
    if (inter_block_) {
        return {.tx_size = size, .is_inter = true, .enable_inter_ist = sequence_.enable_inter_ist};
    }
    return {
        .tx_size = size,
        .fsc_mode = fsc_,
        .enable_intra_ist = sequence_.intra_tools.ist && !fsc_,
        .intra_mode = intra_dir(luma, size),
    };
}

void SuperblockSearch::finish_block(PartitionBlock const& block, LeafDecision const& leaf) {
    auto const row = static_cast<size_t>(block.mi_row - root_.mi_row);
    auto const col = static_cast<size_t>(block.mi_col - root_.mi_col);
    update_partition_context(
        std::span{context_.above_sizes}.subspan(col),
        std::span{context_.left_sizes}.subspan(row),
        block.size
    );
    if (tools_.allow_screen_content_tools) {
        std::fill_n(
            context_.above_palettes.begin() + static_cast<ptrdiff_t>(col),
            block_width_mi(block.size),
            leaf.palette.palette
        );
        std::fill_n(
            context_.left_palettes.begin() + static_cast<ptrdiff_t>(row),
            block_height_mi(block.size),
            leaf.palette.palette
        );
    }
    bool const intra = !leaf.is_inter;
    JointModeCell const joint(joint_index(leaf.luma), intra && leaf.luma.dip != 0);
    auto const flags = static_cast<uint8_t>(
        flag_if(is_smooth(leaf.luma.mode), CellFlag::YSmooth)
        | flag_if(is_smooth(leaf.uv), CellFlag::UvSmooth)
        | flag_if(intra && leaf.uv == UvPredictionMode::Cfl, CellFlag::UvCfl)
        | flag_if(intra && leaf.luma.mrl_index > 0, CellFlag::UsesMrl)
        | flag_if(leaf.fsc, CellFlag::Fsc) | flag_if(leaf.skip, CellFlag::Skip)
        | flag_if(leaf.is_inter && leaf.inter.skip_mode, CellFlag::SkipMode)
        | flag_if(leaf.is_inter && leaf.inter.wedge >= 0, CellFlag::MaskedCompound)
    );
    for (int r = 0; r < block_height_mi(block.size); ++r) {
        for (int c = 0; c < block_width_mi(block.size); ++c) {
            size_t const cell = grid(block.mi_row + r, block.mi_col + c);
            context_.joint[cell] = joint;
            context_.flags[cell] = flags;
            context_.coded
                [((row + static_cast<size_t>(r)) * max_sb_mi) + col + static_cast<size_t>(c)] = 1;
        }
    }
    if (inter_ != nullptr || tools_.allow_intrabc) {
        auto const motion = motion_record(block, leaf);
        coding_.mode_info.record_motion(motion);
        // decode_block (5.20.4.1) updates the warp parameters before the vectors.
        if (banks_ != nullptr && motion.is_warp) {
            update_warp_param_bank(*banks_, motion.ref_frame, {motion.warp, {}}, false);
        }
        if (banks_ != nullptr && sequence_.derived_tools.ref_mv_bank) {
            record_block_in_banks(*banks_, sequence_.superblock_size, motion);
        }
    }
}

RdCost SuperblockSearch::code_block(PartitionBlock const& block, LeafDecision const& decided) {
    NY_ASSERT(is_coded_block(partition_picture_, block));
    if (!decided.is_inter) {
        place_block(block, decided);
        return code_intra_block(block, decided);
    }
    if (tools_.allow_intrabc) {
        place_block(block, decided);
        return code_copy(block, decided);
    }
    // The mode info, the motion record, the prediction and the syntax all take the settled
    // choice: neighbours read the first two, so a stale copy desynchronises the decoder.
    LeafDecision leaf = decided;
    ReferencePrediction const prediction = settle_inter(block, leaf.inter);
    if (leaf.skip_offset >= 0 && leaf.inter != decided.inter) {
        leaf.skip_offset = -1;
    }
    place_block(block, leaf);
    return code_inter_block(block, leaf, prediction);
}

void SuperblockSearch::place_block(PartitionBlock const& block, LeafDecision const& leaf) {
    if (final_) {
        BlockModeInfo& info = coding_.mode_info.place(
            PlaneGroup::Luma,
            {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
        );
        if (tools_.allow_screen_content_tools) {
            coding_.palettes[coding_.mode_info.cell(block.mi_row, block.mi_col)] = leaf.palette;
        }
        info.fsc_mode = leaf.fsc;
        info.mode = static_cast<uint8_t>(leaf.luma.mode);
        info.angle_delta = leaf.luma.angle_delta;
        info.mrl_index = leaf.is_inter ? 0 : leaf.luma.mrl_index;
        info.dip = leaf.is_inter ? 0 : leaf.luma.dip;
        info.uv_mode = static_cast<uint8_t>(leaf.uv);
        info.cfl = leaf.uv == UvPredictionMode::Cfl ? leaf.cfl : CflChoice{};
        info.tx_partition = static_cast<uint8_t>(leaf.tx_partition);
        // An inter block keeps DC_PRED in `mode`, which the intra mode contexts read; its
        // motion record holds the inter mode.
        info.skip = leaf.skip;
        info.skip_mode = leaf.is_inter && leaf.inter.skip_mode;
        info.is_inter = leaf.is_inter;
        info.ref_frame = {static_cast<int8_t>(intra_frame), static_cast<int8_t>(no_ref_frame)};
        if (leaf.is_inter) {
            info.ref_frame = leaf.inter.refs;
            if (leaf.inter.intra) {
                info.ref_frame[1] = intra_frame;
            }
            info.mv = leaf.inter.mv;
            info.inter_mode = leaf.inter.mode;
            info.cwp = leaf.inter.cwp;
            uint8_t const plain = leaf.inter.refinemv == RefineMv::On ? refined_no_wedge : no_wedge;
            info.wedge = leaf.inter.wedge < 0
                             ? plain
                             : static_cast<uint8_t>(
                                   static_cast<unsigned>(leaf.inter.wedge)
                                   | (leaf.inter.wedge_sign ? unsigned{wedge_sign_bit} : 0U)
                               );
        }
        record_filter_block(
            sequence_,
            coding_.filters.facts,
            {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size},
            quantizer_.qindex,
            leaf.skip
        );
        if (inter_ != nullptr || tools_.allow_intrabc) {
            // The block's motion is recorded once it is coded (finish_block).
            coding_.mode_info.forget_motion(
                {.mi_row = block.mi_row, .mi_col = block.mi_col, .size = block.size}
            );
        }
    }
}

RdCost SuperblockSearch::code_intra_block(PartitionBlock const& block, LeafDecision const& leaf) {
    // The same split of the mode info rate as the search's, so the costs agree to the unit:
    // the luma part with the transform size, then what chroma adds.
    bool const chroma = planes_ > 1 && block.tree_type != TreeType::Luma;
    fsc_ = leaf.fsc;
    active_palette_ = leaf.palette.palette;
    Rate const mode_info = mode_info_rate(mode_syntax(block, leaf.luma, leaf.uv, chroma, leaf.cfl));
    Rate map{};
    if (active_palette_.size != 0) {
        static_cast<void>(
            palette_map(palette_source(block), block.size, active_palette_, buffers_.color_map)
        );
        map = map_rate(palette_tokens(block, leaf.palette));
    }
    Rate const luma_only =
        chroma ? mode_info_estimate(mode_syntax(block, leaf.luma, leaf.uv, false)) : mode_info;
    Rate const tx_size = tx_size_rate(tx_syntax(block.size, leaf.tx_partition));
    BlockFeatures const no_features{};
    LumaOutcome const luma = code_luma_blocks(
        block,
        no_features,
        leaf.luma,
        leaf.tx_partition,
        &leaf.luma_tx,
        infeasible_cost
    );
    active_palette_ = {};
    RdCost total = cost(luma_only + map + tx_size, 0) + luma.cost;
    if (chroma) {
        if (leaf.uv == UvPredictionMode::Cfl) {
            prepare_cfl(block, leaf.luma);
        }
        total += cost(mode_info - luma_only, 0)
                 + code_chroma_blocks(
                       block,
                       leaf.luma,
                       {.uv = leaf.uv, .cfl = leaf.cfl},
                       infeasible_cost,
                       leaf.chroma_trellis
                 )
                       .cost;
    }
    fsc_ = false;
    finish_block(block, leaf);
    return total;
}

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
