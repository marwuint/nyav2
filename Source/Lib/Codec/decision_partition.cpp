#include "Codec/decision_search.hpp"
#include "Codec/temporal_search.hpp"
#include "Common/search_census.hpp"

#include <chrono>
#include <cstdlib>

// Shifts here work on non-negative block coordinates, subsampling and costs, where the signed
// operation is well defined.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2::decision {

namespace {

[[nodiscard]] ReferenceEntry const* nearest_reference(PictureControl const& picture) {
    ReferenceEntry const* closest = nullptr;
    for (auto const& ref : picture.references) {
        if (ref
            && (closest == nullptr
                || std::abs(ref->display_order - picture.display_order)
                       < std::abs(closest->display_order - picture.display_order))) {
            closest = &*ref;
        }
    }
    return closest;
}

#ifdef NYAV2_SEARCH_CENSUS
// tools/partition_depth.py reads these records from a single worker.
[[nodiscard]] bool trace_depth() {
    static bool const enabled = std::getenv("NYAV2_DEPTH_TRACE") != nullptr;
    return enabled;
}

void trace_areas(
    PictureControl const& picture,
    PartitionBlock const& root,
    int sb_mi,
    int qindex,
    int64_t rdmult,
    std::span<SquareMotion const> motion
) {
    auto const* nearest = nearest_reference(picture);
    int64_t const closest = nearest != nullptr ? nearest->display_order : -1;
    constexpr int step = motion_area_side / 4;
    int const stride = sb_mi / step;
    for (int i = 0; i < stride * stride; ++i) {
        int const x = root.mi_col + (i % stride) * step;
        int const y = root.mi_row + (i / stride) * step;
        auto const squares =
            motion.subspan(static_cast<size_t>(i) * motion_square_count, motion_square_count);
        std::fprintf(
            stderr,
            "area %ld %d %d %d %ld %d %ld",
            picture.display_order,
            x * 4,
            y * 4,
            qindex,
            rdmult,
            picture.temporal_layer,
            closest
        );
        for (auto const& m : squares) {
            std::fprintf(stderr, " %u %d %d %d", m.sad, m.ref, m.col, m.row);
        }
        std::fprintf(stderr, "\n");
    }
}

struct DepthTrial {
    RdCost whole = infeasible_cost;
    int eob = -1;
    int tries = 0;

    void add(PartitionType partition, RdCost total, int sum) {
        ++tries;
        if (partition == PartitionType::None) {
            whole = total;
            eob = sum;
        }
    }

    void write(
        int64_t frame,
        PartitionBlock const& block,
        PartitionFeatures const& features,
        RdCost best_cost,
        PartitionType winner
    ) const {
        if (trace_depth() && !features.motion.empty()
            && block_width(block.size) == block_height(block.size) && block_width(block.size) >= 16
            && block_width(block.size) <= 64) {
            auto const side = [](BlockSize size) {
                return is_valid(size) ? std::min(block_width(size), block_height(size)) : 0;
            };
            std::fprintf(
                stderr,
                "node %ld %d %d %d %d %ld %ld %d %d %u %d %d %zu\n",
                frame,
                block.mi_col * 4,
                block.mi_row * 4,
                block_width(block.size),
                block_height(block.size),
                whole,
                best_cost,
                eob,
                tries,
                features.block.luma.variance,
                side(features.block.left_size),
                side(features.block.above_size),
                to_index(winner)
            );
        }
    }
};
#endif

void log_partitions(
    DecisionNote& partition_note,
    PartitionFeatures const& features,
    std::span<PartitionType const> candidates,
    PartitionCandidates const& answer
) {
    LoggedFeatures logged_features = logged(features.block);
    logged_features.legal = partition_bits(features.legal);
    logged_features.depth = static_cast<uint8_t>(features.depth);
    logged_features.rect_depth = static_cast<uint8_t>(features.rect_depth);
    partition_note.features(logged_features);
    std::inplace_vector<uint8_t, luma_joint_mode_count> values;
    for (PartitionType const p : candidates) {
        values.push_back(static_cast<uint8_t>(p));
    }
    partition_note.candidates(values, answer);
}

// The most a PARTITION_NONE of `size` without coefficients may cost and still end the search
// (`PartitionCandidates::exact_count`, 32nds of a bit per sample); -1 without that exit.
[[nodiscard]] RdCost zero_residual_exit_cost(
    PartitionCandidates const& answer,
    BlockSize size,
    int64_t rdmult
) {
    if (answer.early_exit != EarlyExit::OnZeroResidual) {
        return -1;
    }
    if (answer.exact_count == all_candidates) {
        return infeasible_cost;
    }
    int64_t const samples = int64_t{block_width(size)} * block_height(size);
    return (samples * rdmult * answer.exact_count) >> 5;
}

// The partitions the search tries: the legal ones of the policy's answer, each once, or the
// first legal partition when the answer leaves none.
[[nodiscard]] std::inplace_vector<PartitionType, partition_candidate_capacity> searched_partitions(
    PartitionCandidates const& answer,
    PartitionSet legal
) {
    std::inplace_vector<PartitionType, partition_candidate_capacity> out;
    for (PartitionType const p : answer.items) {
        if (legal.contains(p) && std::ranges::find(out, p) == out.end()) {
            out.push_back(p);
        }
    }
    for (size_t p = 0; out.empty() && p < partition_type_count; ++p) {
        if (legal.contains(static_cast<PartitionType>(p))) {
            out.push_back(static_cast<PartitionType>(p));
        }
    }
    return out;
}

// The answer of a search that the policy stopped after PARTITION_NONE: it ends there, so that
// a replay of the recorded answer stops there too.
[[nodiscard]] PartitionCandidates ended_at_none(PartitionCandidates answer) {
    auto const none = std::ranges::find(answer.items, PartitionType::None);
    answer.items.erase(none == answer.items.end() ? none : none + 1, answer.items.end());
    return answer;
}

// The training row of one block (Codec/search_labels.hpp).
struct PartitionLabel {
    struct Node {
        int64_t display_order = 0;
        bool inter_picture = false;
        bool decides = false;
        int qindex = 0;
        int depth = 0;
    };

    std::array<int64_t, partition_model_types.size()> costs{-1, -1, -1, -1};
    // What each partition's search took after the ones before it, whose blocks it finds
    // searched, and how much of that a search bounded by the best of those would have spent.
    std::array<int64_t, partition_model_types.size()> nanoseconds{};
    std::array<int64_t, partition_model_types.size()> bounded_nanoseconds{};
    std::array<int32_t, partition_progress_inputs> last_inputs{};
    int last_slot = -1;
    bool preset_stops = false;

    void add(
        PartitionType partition,
        RdCost total,
        std::chrono::nanoseconds taken,
        std::chrono::nanoseconds bounded
    ) {
        int const slot = partition_model_slot(partition);
        if (slot < 0) {
            return;
        }
        auto const at = static_cast<size_t>(slot);
        costs[at] = total < infeasible_cost ? total : -2;
        nanoseconds[at] = taken.count();
        bounded_nanoseconds[at] =
            partition == PartitionType::None ? taken.count() : bounded.count();
    }

    void before_last(
        BlockSize size,
        int64_t rdmult,
        PartitionProgress const& progress,
        PartitionType last
    ) {
        last_slot = partition_model_slot(last);
        if (last_slot >= 0) {
            partition_progress_features(size, rdmult, progress, last, last_inputs);
        }
    }

    void write(
        std::vector<int64_t>& rows,
        Node const& node,
        PartitionFeatures const& features,
        PartitionProgress const& progress
    ) const {
        BlockRect const& rect = features.block.rect;
        rows.append_range(
            std::array<int64_t, partition_label_meta>{
                node.display_order,
                int64_t{rect.mi_col} * 4,
                int64_t{rect.mi_row} * 4,
                block_width(rect.size),
                block_height(rect.size),
                (node.inter_picture ? 1 : 0) + (node.decides ? 2 : 0) + (preset_stops ? 4 : 0),
                features.temporal_layer,
                node.qindex,
                features.rdmult,
                node.depth,
                features.rect_depth,
            }
        );
        std::array<int32_t, partition_static_inputs> inputs{};
        partition_static_features(features, inputs);
        rows.append_range(inputs);
        bool const has_none = progress.none_cost < infeasible_cost;
        rows.append_range(
            std::array<int64_t, partition_label_none>{
                has_none && progress.none_has_coefficients ? 1 : 0,
                has_none ? progress.none_eob_sum : 0,
                has_none && progress.none_skip ? 1 : 0,
                has_none && progress.none_inter ? 1 : 0,
                progress.none_sse[0],
                progress.none_sse[1],
                progress.none_sse[2],
                progress.none_sse[3],
            }
        );
        rows.append_range(costs);
        rows.append_range(nanoseconds);
        rows.append_range(bounded_nanoseconds);
        rows.append_range(last_inputs);
        rows.push_back(last_slot);
    }
};

// What the search of one block tells the partition model, and its training row.
struct PartitionWatch {
    bool asks;
    bool labelling;
    PartitionProgress progress{};
    std::array<int32_t, partition_static_inputs> static_inputs{};
    PartitionLabel label{};
    std::chrono::steady_clock::time_point started;
    std::chrono::nanoseconds bounded{};

    PartitionWatch(bool asks_model, bool writes_row)
        : asks(asks_model)
        , labelling(writes_row) {}

    // What stays the same while the block's partitions are tried, for a model that is asked.
    void prepare(PartitionFeatures const& features, auto const& candidates) {
        if (!asks) {
            return;
        }
        partition_static_features(features, static_inputs);
        progress.static_inputs = static_inputs;
        for (PartitionType const partition : candidates) {
            progress.proposed.insert(partition);
        }
    }

    void start() {
        bounded = {};
        if (labelling) {
            started = std::chrono::steady_clock::now();
        }
    }

    // After `partition` cost `total`: `errors` gives the quadrant errors of a coded
    // PARTITION_NONE, and `split_again` how many blocks of a new best are split again.
    void tried(
        PartitionType partition,
        RdCost total,
        auto const& leaf,
        bool improved,
        auto const& errors,
        auto const& split_again
    ) {
        if (labelling) {
            label.add(partition, total, std::chrono::steady_clock::now() - started, bounded);
        }
        if (!asks && !labelling) {
            return;
        }
        if (partition != PartitionType::None) {
            ++progress.splits_tried;
        } else if (total < infeasible_cost) {
            progress.none_cost = total;
            progress.none_has_coefficients = leaf.has_coefficients;
            progress.none_skip = leaf.leaf.skip;
            progress.none_inter = leaf.leaf.is_inter;
            progress.none_eob_sum = leaf.leaf.luma_tx.eob_sum;
            progress.none_sse = errors();
        }
        if (improved) {
            progress.best = partition;
            progress.best_cost = total;
            progress.best_children_split = partition == PartitionType::None ? 0 : split_again();
        }
    }
};

// `answer` with the partitions the search tried, in its order.
PartitionCandidates only_tried(PartitionCandidates answer, std::span<PartitionType const> tried) {
    answer.items.assign(tried.begin(), tried.end());
    return answer;
}

} // namespace

RdCost SuperblockSearch::search_leaf(PartitionBlock const& block, RdCost bound, LeafOutcome& out) {
    NY_ASSERT(is_coded_block(partition_picture_, block));
    if (large_block(block.size)) {
        return search_large(block, bound, out);
    }
    BlockFeatures features = block_features(block);
    if (tools_.allow_intrabc) {
        return search_copy(block, features, bound, out);
    }
    if (inter_ == nullptr) {
        return search_intra(block, features, infeasible_cost, bound, out);
    }
    BestState saved;
    RdCost best = infeasible_cost;
    if (picture_.features.intra_after_inter != 0) {
        // Inter first: the intra search is bounded by the best inter cost, which also competes
        // with the luma modes in its plain-transform stage.
        search_inter(block, features, bound, best, out, saved);
        restore_checkpoint(saved);
        LeafOutcome intra;
        RdCost const limit = std::min(bound, best);
        features.inter_skip = out.leaf.skip;
        census<"inter_skipped">(0, out.leaf.skip);
        RdCost const cost = search_intra(block, features, best, limit, intra);
        census<"intra_beats_skip">(0, out.leaf.skip && cost < limit);
        if (cost < limit) {
            census<"intra_beats_inter">();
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
    bool const kept = saved.kept();
    if (kept) {
        take_best(saved);
    } else {
        restore_checkpoint();
    }
    return kept ? best : infeasible_cost;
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
                .palette = luma.palette,
                .fsc = luma.fsc,
            },
        .has_coefficients = luma.has_coefficients,
    };
    RdCost chroma_cost = 0;
    if (planes_ > 1) {
        RdCost const chroma_bound =
            bound >= infeasible_cost ? infeasible_cost : std::max<RdCost>(0, bound - luma.cost);
        fsc_ = luma.fsc;
        active_palette_ = luma.palette.palette;
        ChromaChoice const chroma = search_chroma(block, features, luma.luma, chroma_bound);
        active_palette_ = {};
        fsc_ = false;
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

PartitionSet SuperblockSearch::legal_partitions(PartitionBlock const& block) {
    // All blocks searched here carry their own chroma and share the root's
    // tree and region. Away from the picture edge only the size matters.
    auto& interior = interior_partitions_[to_index(block.size)];
    bool const coded = is_coded_block(partition_picture_, block);
    if (coded && interior.size() != 0) {
        return interior;
    }

    PartitionSet allowed = partition_allowed(partition_picture_, block);
    PartitionType const inferred = inferred_partition(partition_picture_, block);
    if (inferred != PartitionType::Invalid) {
        allowed = {};
        allowed.insert(inferred);
    } else if (
        sequence_.sdp != 0 && inter_ == nullptr && partition_picture_.ss_y == 0
        && block_width(block.size) <= 64 && block_height(block.size) <= 64 && !coded
    ) {
        // At a partial 4:2:2 or 4:4:4 edge a chroma merge may cross the
        // frame, and the chroma tree cannot follow luma down to four.
        // Halve the longer side until the remainder fits in both trees.
        allowed = {};
        allowed.insert(choose_intra_partition(partition_picture_, block));
    }
    PartitionSet legal;
    for (size_t p = 0; p < partition_type_count; ++p) {
        auto const partition = static_cast<PartitionType>(p);
        if (!allowed.contains(partition)) {
            continue;
        }
        if (partition == PartitionType::None) {
            if (coded && (!large_block(block.size) || allow_large_blocks(picture_.features))) {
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
    if (coded) {
        interior = legal;
    }
    return legal;
}

namespace {

[[nodiscard]] SplitMotion measure_splits(
    SuperblockMotion const& motion,
    int refs,
    int x,
    int y,
    int side
) {
    auto const halves = [&](int width, int height) {
        uint32_t total = 0;
        for (int i = 0; i < 2; ++i) {
            uint32_t best = no_motion_sad;
            for (int ref = 0; ref < refs; ++ref) {
                auto const match = motion.find_rectangle(
                    ref,
                    x + (i * (side - width)),
                    y + (i * (side - height)),
                    width,
                    height
                );
                if (match && match->cost < best) {
                    best = static_cast<uint32_t>(match->cost);
                }
            }
            if (best == no_motion_sad) {
                return no_motion_sad;
            }
            total += best;
        }
        return total;
    };
    return {.horizontal = halves(side, side / 2), .vertical = halves(side / 2, side)};
}

} // namespace

void SuperblockSearch::gather_area_motion() {
    has_area_motion_ = picture_.features.motion_search_level != 0;
    if (!has_area_motion_) {
        return;
    }
    if (picture_.features.partition_refinement != 0 || tracks_partitions()) {
        if (auto const* nearest = nearest_reference(picture_)) {
            reference_sides_ = nearest->partition_sides;
        }
    }
    int const areas_per_row = std::max(1, (sb_mi() * 4) / motion_area_side);
    // A square has an exact match where it lies inside the part of the picture motion
    // estimation searched: whole 8x8 cells.
    int const width = (sequence_.mi_cols * 4) & ~7;
    int const height = (sequence_.mi_rows * 4) & ~7;
    for (int area = 0; area < areas_per_row * areas_per_row; ++area) {
        int const x0 = (root_.mi_col * 4) + ((area % areas_per_row) * motion_area_side);
        int const y0 = (root_.mi_row * 4) + ((area / areas_per_row) * motion_area_side);
        std::span<SquareMotion> const squares = std::span{buffers_.area_motion}.subspan(
            static_cast<size_t>(area) * motion_square_count,
            motion_square_count
        );
        for (int side = 8; side <= motion_area_side; side *= 2) {
            for (int y = 0; y < motion_area_side; y += side) {
                for (int x = 0; x < motion_area_side; x += side) {
                    SquareMotion best;
                    bool const inside = x0 + x + side <= width && y0 + y + side <= height;
                    for (int ref = 0; inside && ref < inter_->tools.num_total_refs; ++ref) {
                        std::optional<MotionEstimate> const estimate =
                            buffers_.motion.find(ref, x0 + x, y0 + y, side, side);
                        if (estimate && estimate->match.cost < best.sad) {
                            best = {
                                .sad = static_cast<uint32_t>(estimate->match.cost),
                                .ref = static_cast<uint8_t>(ref),
                                .row = static_cast<int16_t>(estimate->match.mv.row),
                                .col = static_cast<int16_t>(estimate->match.mv.col),
                            };
                        }
                    }
                    size_t const slot = motion_square_slot(side, x, y);
                    squares[slot] = best;
                    if (side >= 32 && buffers_.motion.has_rectangles()) {
                        buffers_.split_motion[static_cast<size_t>(area)][slot] =
                            best.sad == no_motion_sad ? SplitMotion{}
                                                      : measure_splits(
                                                            buffers_.motion,
                                                            inter_->tools.num_total_refs,
                                                            x0 + x,
                                                            y0 + y,
                                                            side
                                                        );
                    }
                }
            }
        }
    }
}

PartitionFeatures SuperblockSearch::partition_features(
    PartitionBlock const& block,
    PartitionSet legal,
    int depth,
    int rect_depth
) const {
    std::span<SquareMotion const> motion;
    SplitMotion splits;
    int const w = block_width(block.size);
    int const h = block_height(block.size);
    int const side = std::max(w, h);
    if (has_area_motion_ && side <= motion_area_side) {
        constexpr int area_mi = motion_area_side / 4;
        int const areas_per_row = std::max(1, sb_mi() / area_mi);
        int const index = (((block.mi_row - root_.mi_row) / area_mi) * areas_per_row)
                          + ((block.mi_col - root_.mi_col) / area_mi);
        auto const area = static_cast<size_t>(index);
        motion = std::span{buffers_.area_motion}.subspan(
            area * motion_square_count,
            motion_square_count
        );
        if (buffers_.motion.has_rectangles() && (side == 64 || side == 32)
            && (w == h || std::min(w, h) == side / 2)) {
            int const x = (block.mi_col * 4) % motion_area_side;
            int const y = (block.mi_row * 4) % motion_area_side;
            if (x % w == 0 && y % h == 0) {
                splits = buffers_.split_motion[area][motion_square_slot(side, x, y)];
            }
        }
    }
    int colocated = 0;
    if (!reference_sides_.empty()) {
        auto const stride = static_cast<size_t>((sequence_.mi_cols + 3) / 4);
        auto const row = static_cast<size_t>(block.mi_row / 4);
        auto const col = static_cast<size_t>(block.mi_col / 4);
        colocated = reference_sides_[(row * stride) + col];
    }
    return {
        .block = block_features(block),
        .legal = legal,
        .depth = depth,
        .rect_depth = rect_depth,
        .rdmult = rdmult_,
        .motion = motion,
        .splits = splits,
        .colocated_side = colocated,
        .temporal_layer = picture_.temporal_layer,
        .sad_lambda_q8 = satd_multiplier_,
        .source = tracks_partitions() ? partition_source(block) : PartitionSource{},
    };
}

bool SuperblockSearch::tracks_partitions() const {
    return labels_ != nullptr || picture_.features.partition_model != 0;
}

PartitionSource SuperblockSearch::partition_source(PartitionBlock const& block) const {
    int const rows = std::min(block_height_mi(block.size), sequence_.mi_rows - block.mi_row);
    int const cols = std::min(block_width_mi(block.size), sequence_.mi_cols - block.mi_col);
    PartitionSource out{
        .samples = rows * cols * 16,
        .screen_content = picture_.screen_content,
    };
    uint32_t const whole = statistics(block).variance;
    out.quadrant_variance.fill(whole);
    // The sums resolve whole chroma units.
    int const half_rows = block_height_mi(block.size) / 2;
    int const half_cols = block_width_mi(block.size) / 2;
    if (half_rows < 1 || half_cols < 1 || (half_rows & partition_picture_.ss_y) != 0
        || (half_cols & partition_picture_.ss_x) != 0) {
        return out;
    }
    BlockSize const half = subsize(PartitionType::Horz, block.size);
    BlockSize const quarter =
        is_valid(half) ? subsize(PartitionType::Vert, half) : BlockSize::Invalid;
    if (!is_valid(quarter)) {
        return out;
    }
    for (size_t i = 0; i < 4; ++i) {
        PartitionBlock part = block;
        part.size = quarter;
        part.mi_row = block.mi_row + (static_cast<int>(i / 2) * half_rows);
        part.mi_col = block.mi_col + (static_cast<int>(i % 2) * half_cols);
        if (inside(part)) {
            out.quadrant_variance[i] = statistics(part).variance;
        }
    }
    return out;
}

std::array<int64_t, 4> SuperblockSearch::quadrant_errors(PartitionBlock const& block) const {
    std::array<int64_t, 4> out{};
    auto const src = std::as_const(picture_.source).coded_plane(0);
    auto const recon = std::as_const(*picture_.reconstruction).coded_plane(0);
    int const half_w = block_width(block.size) / 2;
    int const half_h = block_height(block.size) / 2;
    for (size_t i = 0; i < out.size(); ++i) {
        int const x = (block.mi_col * 4) + (static_cast<int>(i % 2) * half_w);
        int const y = (block.mi_row * 4) + (static_cast<int>(i / 2) * half_h);
        int const w = std::min(half_w, src.width - x);
        int const h = std::min(half_h, src.height - y);
        if (w > 0 && h > 0) {
            out[i] = sequence_.kernels->sse(src.subview(x, y, w, h), recon.subview(x, y, w, h));
        }
    }
    return out;
}

int SuperblockSearch::split_children(PartitionBlock const& block, PartitionType partition) const {
    int split = 0;
    size_t const parts = partition_children(partition, block.size).size();
    for (size_t i = 0; i < parts; ++i) {
        PartitionBlock const part = child(block, partition, i);
        if (!inside(part)) {
            continue;
        }
        CacheNode const* const node = cached(part);
        split += node != nullptr && node->partition != PartitionType::None ? 1 : 0;
    }
    return split;
}

bool SuperblockSearch::stop_after_none(
    PartitionBlock const& block,
    PartitionFeatures const& features,
    LeafOutcome const& leaf,
    RdCost total
) const {
    auto const errors = [&] {
        std::array<int64_t, 4> quadrants{};
        auto const src = std::as_const(picture_.source).coded_plane(0);
        auto const recon = std::as_const(*picture_.reconstruction).coded_plane(0);
        for (size_t i = 0; i < quadrants.size(); ++i) {
            int const x = (block.mi_col * 4) + (static_cast<int>(i % 2) * 8);
            int const y = (block.mi_row * 4) + (static_cast<int>(i / 2) * 8);
            quadrants[i] =
                sequence_.kernels->sse(src.subview(x, y, 8, 8), recon.subview(x, y, 8, 8));
        }
        return quadrants;
    };
    PartitionNoneResult none{
        .cost = total,
        .has_coefficients = leaf.has_coefficients,
        .eob_sum = leaf.leaf.luma_tx.eob_sum,
    };
    auto const& choice = leaf.leaf.inter;
    int const side = block_width(block.size);
    if (picture_.features.partition_refinement >= 4 && leaf.leaf.is_inter && !picture_.scene_cut
        && !picture_.screen_content && !features.motion.empty()
        && (block.size == BlockSize::Block16x16 || block.size == BlockSize::Block32x32)
        && choice.motion == MotionMode::Simple && !choice.intra) {
        SearchRect const
            rect{.x = block.mi_col * 4, .y = block.mi_row * 4, .width = side, .height = side};
        auto const supports = [&](size_t list) {
            auto const ref = choice.refs[list];
            if (ref < 0 || std::cmp_greater_equal(ref, picture_.references.size())) {
                return false;
            }
            auto const& entry = picture_.references[static_cast<size_t>(ref)];
            return entry
                   && projected_partition_support(
                       entry->partition_sides,
                       sequence_.width,
                       sequence_.height,
                       rect,
                       choice.mv[list]
                   );
        };
        none.projected_whole = supports(0) && (choice.refs[1] == no_ref_frame || supports(1));
    }
    if (block.size == BlockSize::Block16x16 && block.mi_row + 4 <= sequence_.mi_rows
        && block.mi_col + 4 <= sequence_.mi_cols) {
        none.quadrant_errors.emplace(errors);
    }
    return policy_.stop_after_none(features, none);
}

// NOLINTBEGIN(misc-no-recursion)

RdCost SuperblockSearch::apply(PartitionBlock const& block) {
    if (!inside(block)) {
        return 0;
    }
    CacheNode const* const node = cached(block);
    NY_ASSERT(node != nullptr && node->partition != PartitionType::Invalid);
    PartitionType const partition = node->partition;
    if (final_) {
        superblock_.partitions.push_back(partition);
#ifdef NYAV2_SEARCH_CENSUS
        if (trace_depth() && partition == PartitionType::None) {
            std::fprintf(
                stderr,
                "leaf %ld %d %d %d %d\n",
                picture_.display_order,
                block.mi_col * 4,
                block.mi_row * 4,
                block_width(block.size),
                block_height(block.size)
            );
        }
#endif
    }
    RdCost total = cost(partition_rate(partition_syntax(block, partition)), 0);
    if (partition == PartitionType::None) {
        if (large_block(block.size)) {
            LeafOutcome out{.leaf = node->leaf};
            return total + code_large(block, out);
        }
        return total + code_block(block, node->leaf);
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
    PartitionBounds const& bounds,
    LeafOutcome& leaf
) {
    RdCost const bound = bounds.bound;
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
        PartitionBlock const part_block = child(block, partition, i);
        bool const timed = bounds.timed != nullptr && total < bounds.timed_bound;
        auto const started =
            timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        RdCost const part = search(part_block, depth + 1, child_rect_depth);
        if (timed) {
            *bounds.timed += std::chrono::steady_clock::now() - started;
        }
        if (part >= infeasible_cost) {
            return infeasible_cost;
        }
        total += part;
        if (total >= bound) {
            return infeasible_cost;
        }
        if (i + 1 < parts && total >= bounds.child_exit) {
            census<"child_exit">(i);
            return infeasible_cost;
        }
    }
    return total;
}

// The search of one block's partitions: what it was asked and what it has found.
struct SuperblockSearch::PartitionTrial {
    PartitionBlock const& block;
    int depth;
    int rect_depth;
    PartitionFeatures const& features;
    PartitionCandidates const& answer;
    bool decides;
    // Null where the decision is not logged.
    DecisionNote* note;
    RdCost exit_cost;
    CacheNode best{};
    RdCost best_cost = infeasible_cost;
    bool first = true;
    BestState saved{};
    bool stopped = false;
    std::inplace_vector<PartitionType, partition_candidate_capacity> tried;
#ifdef NYAV2_SEARCH_CENSUS
    DepthTrial census{};
#endif
};

template<typename Watch>
bool SuperblockSearch::try_candidate(PartitionTrial& trial, Watch& watch, PartitionType partition) {
    PartitionBlock const& block = trial.block;
    if (!trial.first) {
        restore_checkpoint(trial.saved);
    }
    trial.first = false;
    LeafOutcome leaf;
    census<"part_try">(to_index(block.size));
    census<"part_type">(to_index(partition));
    trial.tried.push_back(partition);
    // A training row needs what each partition costs, not only whether it wins.
    watch.start();
    RdCost const best_cost = trial.best_cost;
    PartitionBounds const bounds{
        .bound = watch.labelling ? infeasible_cost : best_cost,
        .child_exit = watch.labelling ? infeasible_cost
                                      : child_exit_cost(best_cost, trial.answer.refine_count),
        .timed_bound = best_cost,
        .timed = watch.labelling ? &watch.bounded : nullptr,
    };
    RdCost const total =
        try_partition(block, partition, trial.depth, trial.rect_depth, bounds, leaf);
#ifdef NYAV2_SEARCH_CENSUS
    trial.census.add(partition, total, leaf.leaf.luma_tx.eob_sum);
#endif
    if (trial.note != nullptr) {
        trial.note->cost(static_cast<uint8_t>(partition), total);
    }
    bool const improved = total < best_cost;
    if (improved) {
        trial.best_cost = total;
        trial.best = {.partition = partition, .leaf = leaf.leaf};
        if (trial.depth != 0) {
            keep_best(trial.saved, block, 0, planes_);
        }
    }
    watch.tried(
        partition,
        total,
        leaf,
        improved,
        [&] {
            return quadrant_errors(block);
        },
        [&] {
            return split_children(block, partition);
        }
    );
    if (partition != PartitionType::None || total >= infeasible_cost) {
        return false;
    }
    bool const exits = !leaf.has_coefficients && total <= trial.exit_cost;
    bool const stops =
        !exits && trial.decides && stop_after_none(block, trial.features, leaf, total);
    if (watch.labelling) {
        watch.label.preset_stops = exits || stops;
        return false;
    }
    trial.stopped = stops;
    return exits || stops;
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
#ifdef NYAV2_SEARCH_CENSUS
    if (depth == 0 && has_area_motion_ && trace_depth()) {
        trace_areas(picture_, root_, sb_mi(), quantizer_.qindex, rdmult_, buffers_.area_motion);
    }
#endif
    PartitionSet const legal = legal_partitions(block);
    PartitionCandidates answer;
    DecisionKey const partition_key = key(DecisionKind::Partition, block);
    bool const decides = legal.size() > 1;
    bool const labelling = labels_ != nullptr;
    size_t answer_slot = 0;
    PartitionFeatures features;
    if (decides || labelling) {
        features = partition_features(block, legal, depth, rect_depth);
    }
    if (decides) {
        answer = policy_.partitions(features);
        answer_slot = answers_ != nullptr ? answers_->size() : 0;
        record(partition_key, to_answer(answer));
    }
    auto const candidates = searched_partitions(answer, legal);
    DecisionNote partition_note = note(partition_key, decides);
    bool const logging = decides && log_ != nullptr;
    if (logging) {
        log_partitions(partition_note, features, candidates, answer);
    }
    PartitionTrial trial{
        .block = block,
        .depth = depth,
        .rect_depth = rect_depth,
        .features = features,
        .answer = answer,
        .decides = decides,
        .note = logging ? &partition_note : nullptr,
        .exit_cost = zero_residual_exit_cost(answer, block.size, rdmult_),
        .tried = {},
    };
    // The policy is asked before each partition and told what the earlier ones cost.
    PartitionWatch watch{
        decides && !labelling && picture_.features.partition_model != 0 && candidates.size() > 1,
        labelling,
    };
    watch.prepare(features, candidates);
    push_checkpoint(block, 0, planes_);
    std::inplace_vector<PartitionType, partition_candidate_capacity> passed;
    for (PartitionType const partition : candidates) {
        if (labelling && partition == candidates.back()) {
            watch.label.before_last(block.size, rdmult_, watch.progress, partition);
        }
        if (watch.asks && !policy_.try_partition(features, watch.progress, partition)) {
            passed.push_back(partition);
            continue;
        }
        if (try_candidate(trial, watch, partition)) {
            break;
        }
    }
    for (size_t i = 0; i < passed.size() && trial.best_cost >= infeasible_cost; ++i) {
        static_cast<void>(try_candidate(trial, watch, passed[i]));
    }
    if (trial.best_cost >= infeasible_cost) {
        // Nothing the policy proposed can be coded here: the fixed rule always can.
        PartitionType const fallback = choose_intra_partition(partition_picture_, block);
        if (legal.contains(fallback)
            && std::ranges::find(candidates, fallback) == candidates.end()) {
            static_cast<void>(try_candidate(trial, watch, fallback));
        }
    }
    if (answers_ != nullptr && decides && (!passed.empty() || trial.stopped)) {
        (*answers_)[answer_slot].answer =
            to_answer(passed.empty() ? ended_at_none(answer) : only_tried(answer, trial.tried));
    }
    if (labelling) {
        watch.label.write(
            labels_->of(LabelKind::Partition),
            {
                .display_order = picture_.display_order,
                .inter_picture = inter_ != nullptr,
                .decides = decides,
                .qindex = quantizer_.qindex,
                .depth = depth,
            },
            features,
            watch.progress
        );
    }
    RdCost const best_cost = trial.best_cost;
    if (logging && best_cost < infeasible_cost) {
        partition_note.chosen(static_cast<uint8_t>(trial.best.partition));
    }
    if (trial.saved.kept()) {
        take_best(trial.saved);
    } else {
        restore_checkpoint();
    }
    pop_checkpoint();
    if (best_cost < infeasible_cost) {
        census<"part_keep">(to_index(block.size));
        census<"part_winner">(to_index(trial.best.partition));
        census<"part_first">(to_index(block.size), trial.best.partition == candidates.front());
    }
#ifdef NYAV2_SEARCH_CENSUS
    trial.census.write(picture_.display_order, block, features, best_cost, trial.best.partition);
#endif
    cache(block, trial.best);
    return best_cost;
}

// NOLINTEND(misc-no-recursion)

} // namespace nyav2::decision

// NOLINTEND(bugprone-signed-bitwise)
