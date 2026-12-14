#include "Codec/candidate_policy.hpp"

#include "Codec/block_walk.hpp"
#include "Codec/cctx.hpp"
#include "Codec/learned_models.hpp"
#include "Codec/learned_partition.hpp"
#include "Codec/partition_net.hpp"
#include "Intra/intra_block.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <utility>

namespace nyav2 {

FilterLevels filter_levels(PictureFeatures const& features, bool reference) {
    // At the fastest search level the top layer spends no bits on filters.
    auto const level = [reference](uint8_t value) -> uint8_t {
        return !reference && value == 1 ? 0 : std::min<uint8_t>(value, 3);
    };
    FilterLevels levels;
    levels.gdf = level(features.gdf_level);
    levels.restoration = level(features.restoration_level);
    levels.ccso = level(features.ccso_level);
    return levels;
}

namespace {

constexpr std::array non_directional{
    PredictionMode::Dc,
    PredictionMode::Smooth,
    PredictionMode::Paeth,
    PredictionMode::SmoothV,
    PredictionMode::SmoothH,
};

constexpr std::array directional{
    PredictionMode::V,
    PredictionMode::H,
    PredictionMode::D45,
    PredictionMode::D135,
    PredictionMode::D113,
    PredictionMode::D157,
    PredictionMode::D203,
    PredictionMode::D67,
};

// Angle deltas in the order they are tried.
constexpr std::array<int8_t, 7> delta_order{0, -1, 1, -2, 2, -3, 3};

// The order partitions are tried in.
constexpr std::array partition_order{
    PartitionType::None,
    PartitionType::Split,
    PartitionType::Horz,
    PartitionType::Vert,
    PartitionType::Horz3,
    PartitionType::Vert3,
    PartitionType::Horz4A,
    PartitionType::Horz4B,
    PartitionType::Vert4A,
    PartitionType::Vert4B,
};

constexpr std::array chroma_order{
    UvPredictionMode::Dc,
    UvPredictionMode::V,
    UvPredictionMode::H,
    UvPredictionMode::Smooth,
    UvPredictionMode::Paeth,
    UvPredictionMode::SmoothV,
    UvPredictionMode::SmoothH,
    UvPredictionMode::D45,
    UvPredictionMode::D135,
    UvPredictionMode::D113,
    UvPredictionMode::D157,
    UvPredictionMode::D203,
    UvPredictionMode::D67,
};

// AV1's intra_mode_to_tx_type (av1/common/blockd.h): the type whose 1-D kernels suit the
// residual each mode leaves, the first type the preset tries after DCT_DCT.
[[nodiscard]] TxType mode_tx_type(PredictionMode mode) {
    switch (mode) {
    case PredictionMode::V:
    case PredictionMode::D113:
    case PredictionMode::D67:
    case PredictionMode::SmoothV:
        return TxType::AdstDct;
    case PredictionMode::H:
    case PredictionMode::D157:
    case PredictionMode::D203:
    case PredictionMode::SmoothH:
        return TxType::DctAdst;
    case PredictionMode::D135:
    case PredictionMode::Smooth:
    case PredictionMode::Paeth:
        return TxType::AdstAdst;
    default:
        break;
    }
    return TxType::DctDct;
}

[[nodiscard]] bool has_bit(uint16_t mask, size_t bit) {
    return ((unsigned{mask} >> bit) & 1U) != 0;
}

// At most 21 entries, with ties in policy order. Insertion sort needs no
// temporary allocation on the block search path.
template<typename List, typename Less>
void rank_small_list(List& items, Less less) {
    for (size_t i = 1; i < items.size(); ++i) {
        auto const item = items[i];
        size_t j = i;
        while (j > 0 && less(item, items[j - 1])) {
            items[j] = items[j - 1];
            --j;
        }
        items[j] = item;
    }
}

// avm-enc intra_sf.intra_pruning_with_hog: directional modes ordered by how much of the
// block's gradient energy lies along their direction, strongest first, with the score of each
// (the bin and half of each neighbour bin).
struct DirectionScores {
    std::array<PredictionMode, directional.size()> modes{};
    std::array<uint64_t, directional.size()> scores{};
    uint64_t total = 0;
};

[[nodiscard]] DirectionScores direction_scores(SourceStatistics const& stats) {
    DirectionScores out;
    std::array<uint64_t, gradient_bins> const& bins = stats.gradient_histogram;
    out.total = std::accumulate(bins.begin(), bins.end(), uint64_t{0});
    std::array<std::pair<uint64_t, size_t>, directional.size()> ranked{};
    for (size_t i = 0; i < directional.size(); ++i) {
        size_t const bin = gradient_bin({.mode = directional[i], .angle_delta = 0});
        uint64_t const score = (2 * bins[bin]) + bins[(bin + 1) % gradient_bins]
                               + bins[(bin + gradient_bins - 1) % gradient_bins];
        ranked[i] = {score, i};
    }
    // Stable on ties: the fixed order of `directional`.
    rank_small_list(ranked, [](auto const& a, auto const& b) {
        return a.first > b.first;
    });
    for (size_t i = 0; i < ranked.size(); ++i) {
        out.modes[i] = directional[ranked[i].second];
        out.scores[i] = ranked[i].first;
    }
    return out;
}

// The block sides motion estimation predicts over a block: the finest and the coarsest.
struct PredictedSides {
    int finest = 64;
    int coarsest = 0;
};

// An aligned square of a 64x64 motion area, in samples from the area's top-left corner.
struct AreaSquare {
    int side = 64;
    int x = 0;
    int y = 0;
};

// Whether the square is predicted whole: its squared SAD per sample is at most
// `flat_sixteenths` / 16 of the squared error a bit is worth at the search's lambda
// (rdmult / 2048), so that little of its residual would be worth coding and splitting it buys
// little.
[[nodiscard]] bool flat_square(int64_t sad, int side, int64_t flat_sixteenths, int64_t rdmult) {
    int64_t const area = int64_t{side} * side;
    return sad * sad * 2048 * 16 <= area * area * rdmult * flat_sixteenths;
}

// Whether `square` and each of its quadrants are flat (`flat_square`): an average over the
// square alone hides a small part that moves differently or appears.
[[nodiscard]] bool flat_throughout(
    std::span<SquareMotion const> squares,
    AreaSquare const& square,
    int64_t flat_sixteenths,
    int64_t rdmult
) {
    auto const flat = [&](int side, int x, int y) {
        uint32_t const sad = squares[motion_square_slot(side, x, y)].sad;
        return sad != no_motion_sad && flat_square(sad, side, flat_sixteenths, rdmult);
    };
    if (!flat(square.side, square.x, square.y)) {
        return false;
    }
    int const half = square.side / 2;
    for (int q = 0; q < 4; ++q) {
        if (!flat(half, square.x + ((q % 2) * half), square.y + ((q / 2) * half))) {
            return false;
        }
    }
    return true;
}

// The sides predicted over `block`'s part of its 64x64 area: from the area down, a square is
// predicted whole where it is flat throughout (`flat_throughout`) or 8x8, and splits into its
// quadrants otherwise; a square without a match leaves every side from 8 to its own possible.
[[nodiscard]] PredictedSides predicted_sides(
    std::span<SquareMotion const> squares,
    int64_t flat_sixteenths,
    int64_t rdmult,
    BlockRect const& block
) {
    int const x0 = (block.mi_col * 4) % 64;
    int const y0 = (block.mi_row * 4) % 64;
    int const x1 = x0 + block_width(block.size);
    int const y1 = y0 + block_height(block.size);
    PredictedSides out;
    auto const settle = [&](int predicted) {
        out.finest = std::min(out.finest, predicted);
        out.coarsest = std::max(out.coarsest, predicted);
    };
    // Depth first: at most four squares at each of three levels wait at once.
    std::inplace_vector<AreaSquare, 16> pending{AreaSquare{}};
    while (!pending.empty()) {
        AreaSquare const square = pending.back();
        pending.pop_back();
        if (square.x >= x1 || square.x + square.side <= x0 || square.y >= y1
            || square.y + square.side <= y0) {
            continue;
        }
        uint32_t const sad = squares[motion_square_slot(square.side, square.x, square.y)].sad;
        if (square.side == 8 || sad == no_motion_sad) {
            settle(8);
            settle(square.side);
            continue;
        }
        if (flat_throughout(squares, square, flat_sixteenths, rdmult)) {
            settle(square.side);
            continue;
        }
        int const half = square.side / 2;
        for (int q = 0; q < 4; ++q) {
            pending.push_back({
                .side = half,
                .x = square.x + ((q % 2) * half),
                .y = square.y + ((q / 2) * half),
            });
        }
    }
    return out;
}

// The square block of `side` samples (8 to 64).
[[nodiscard]] BlockSize square_size(int side) {
    switch (side) {
    case 64:
        return BlockSize::Block64x64;
    case 32:
        return BlockSize::Block32x32;
    case 16:
        return BlockSize::Block16x16;
    default:
        return BlockSize::Block8x8;
    }
}

// Whether the aligned squares of `tile` samples that tile `rect` (a block of at most 64x64)
// match with one reference and vectors at most `tolerance` full samples apart; false without a
// match for each.
[[nodiscard]] bool moves_alike(
    std::span<SquareMotion const> squares,
    BlockRect const& rect,
    int tile,
    int tolerance
) {
    int const width = block_width(rect.size);
    int const height = block_height(rect.size);
    if (tile < 8 || std::max(width, height) > 64) {
        return false;
    }
    int const x0 = (rect.mi_col * 4) % 64;
    int const y0 = (rect.mi_row * 4) % 64;
    SquareMotion const& first = squares[motion_square_slot(tile, x0, y0)];
    if (first.sad == no_motion_sad) {
        return false;
    }
    for (int y = y0; y < y0 + height; y += tile) {
        for (int x = x0; x < x0 + width; x += tile) {
            SquareMotion const& part = squares[motion_square_slot(tile, x, y)];
            if (part.sad == no_motion_sad || part.ref != first.ref
                || std::abs(part.row - first.row) > tolerance
                || std::abs(part.col - first.col) > tolerance) {
                return false;
            }
        }
    }
    return true;
}

// Whether a rectangle is worth coding whole by the motion: the squares that tile it move alike,
// and the quadrants of the square it lies in do not (or that square would do).
[[nodiscard]] bool promising_rectangle(
    std::span<SquareMotion const> squares,
    BlockRect const& rect,
    int tolerance
) {
    int const width = block_width(rect.size);
    int const height = block_height(rect.size);
    int const side = std::max(width, height);
    if (side > 64 || !moves_alike(squares, rect, std::min(width, height), tolerance)) {
        return false;
    }
    int const side_mi = side / 4;
    BlockRect const square{
        .mi_row = rect.mi_row - (rect.mi_row % side_mi),
        .mi_col = rect.mi_col - (rect.mi_col % side_mi),
        .size = square_size(side),
    };
    return !moves_alike(squares, square, side / 2, tolerance);
}

// AVM prune_tx_2D: the types the networks score highest for the residual, after DCT_DCT.
// The best `count` of the legal ones, a tie to the lower type. False where there is no model
// for the transform size.
[[nodiscard]] bool net_tx_types(TxTypeFeatures const& features, int count, TxTypeCandidates& out) {
    LearnedRuntime const& learned = features.block.picture->learned;
    if (learned.models == nullptr || features.residual.data == nullptr) {
        return false;
    }
    std::array<int32_t, tx_type_count> scores{};
    if (!tx_type_scores(
            *learned.models,
            learned.kernels,
            features.tx_size,
            features.residual,
            *learned.scratch,
            scores
        )) {
        return false;
    }
    uint16_t left = features.legal;
    auto const take = [&](size_t type) {
        out.items.push_back(static_cast<TxType>(type));
        left = static_cast<uint16_t>(left & ~(1U << type));
    };
    if (has_bit(left, to_index(TxType::DctDct))) {
        take(to_index(TxType::DctDct));
    }
    for (int n = 0; n < count && left != 0; ++n) {
        size_t best = tx_type_count;
        for (size_t t = 0; t < tx_type_count; ++t) {
            if (has_bit(left, t) && (best == tx_type_count || scores[t] > scores[best])) {
                best = t;
            }
        }
        take(best);
    }
    return true;
}

// PARTITION_NONE dropped from a square of 32x32 or more whose neighbours are much smaller
// (`partition_none_skip`).
void skip_none_next_to_small_blocks(PartitionFeatures const& features, PartitionCandidates& out) {
    int const level = features.block.picture->speed.partition_none_skip;
    int const width = block_width(features.block.rect.size);
    if (level == 0 || width != block_height(features.block.rect.size) || width < 32
        || out.items.size() < 2) {
        return;
    }
    // A neighbour outside the tile or picture (Invalid) is no evidence.
    int const limit = width / (level >= 2 ? 2 : 4);
    auto const small = [&](BlockSize size) {
        return size != BlockSize::Invalid
               && std::max(block_width(size), block_height(size)) <= limit;
    };
    bool const left = small(features.block.left_size);
    bool const above = small(features.block.above_size);
    if (level >= 3 ? left || above : left && above) {
        std::erase(out.items, PartitionType::None);
    }
}

// Whether some block of `p` is a rectangle the motion points at.
[[nodiscard]] bool leads_to_rectangle(
    std::span<SquareMotion const> motion,
    BlockRect const& rect,
    PartitionType p,
    int tolerance
) {
    return std::ranges::any_of(partition_children(p, rect.size), [&](PartitionChild const& child) {
        BlockRect const part{
            .mi_row = rect.mi_row + child.row_offset_mi,
            .mi_col = rect.mi_col + child.col_offset_mi,
            .size = child.size,
        };
        return block_width(child.size) != block_height(child.size)
               && promising_rectangle(motion, part, tolerance);
    });
}

// Compare one vector, two vectors and four independently chosen vectors on
// exactly the same samples. Require the better pair to recover at least half
// the four-way gain and lead its alternative by a quarter of its own gain.
[[nodiscard]] PartitionType measured_direction(PartitionFeatures const& features) {
    auto const [horizontal, vertical] = features.splits;
    if (horizontal == no_motion_sad || vertical == no_motion_sad || horizontal == vertical) {
        return PartitionType::Invalid;
    }
    BlockRect const& rect = features.block.rect;
    int const side = std::max(block_width(rect.size), block_height(rect.size));
    if ((side != 32 && side != 64) || features.sad_lambda_q8 <= 0) {
        return PartitionType::Invalid;
    }
    int const x = ((rect.mi_col * 4) % 64) / side * side;
    int const y = ((rect.mi_row * 4) % 64) / side * side;
    int64_t const whole = features.motion[motion_square_slot(side, x, y)].sad;
    int64_t const best = std::min(horizontal, vertical);
    int64_t const gain = whole - best;
    int64_t const margin = std::max(horizontal, vertical) - best;
    // Use the same SAD scale as the square-depth decision below.
    if (whole == int64_t{no_motion_sad} || gain * 256 < features.sad_lambda_q8 * side * 2
        || margin * 4 < gain) {
        return PartitionType::Invalid;
    }
    int64_t children = 0;
    int const half = side / 2;
    for (int i = 0; i < 4; ++i) {
        auto const slot = motion_square_slot(half, x + ((i % 2) * half), y + ((i / 2) * half));
        children += features.motion[slot].sad;
    }
    if (children > best || 2 * gain < whole - children) {
        return PartitionType::Invalid;
    }
    return horizontal < vertical ? PartitionType::Horz : PartitionType::Vert;
}

// The joint partition net asked on this picture (`partition_net`), or null: the partition model
// is off, the integer model answers, or it is an inter picture the net cannot judge. That is
// one of screen content, which the nets were not fitted on, and one that estimates no motion
// before the search (`motion_search_level` 0), whose matches are most of the net's inputs.
[[nodiscard]] Model const* joint_net_asked(DecisionPicture const& picture) {
    bool const judged = !picture.inter_picture
                        || (!picture.screen_content && picture.speed.motion_search_level != 0);
    bool const asked = picture.speed.partition_model != 0 && picture.speed.partition_net != 0
                       && picture.learned.nets != nullptr && judged;
    return asked ? &picture.learned.nets->net(picture.inter_picture) : nullptr;
}

// Whether the net takes the place of the preset's stop after a PARTITION_NONE without
// coefficients and of its choice of rectangles by motion.
[[nodiscard]] bool net_replaces_rules(DecisionPicture const& picture) {
    return picture.speed.partition_net >= 2 && joint_net_asked(picture) != nullptr;
}

// Whether it also takes the place of the preset's choice of shapes by the luma gradient
// (`partition_shape_pruning`) and of its depth bounds (`partition_refinement` up to 3).
[[nodiscard]] bool net_replaces_shapes(DecisionPicture const& picture) {
    return picture.speed.partition_net >= 3 && joint_net_asked(picture) != nullptr;
}

// Rectangles only where the motion points at them (`partition_rect_motion`): a rectangle coded
// whole where it is promising, a split into rectangles where one of them is, and a square keeps
// one way to its quadrants (HORZ, or VERT where HORZ is not a candidate).
void keep_rectangles_the_motion_points_at(
    PartitionFeatures const& features,
    PartitionCandidates& out
) {
    using enum PartitionType;
    DecisionPicture const& picture = *features.block.picture;
    int const level = net_replaces_rules(picture) ? 0 : picture.speed.partition_rect_motion;
    int const evidence = features.block.picture->speed.partition_evidence;
    if ((level == 0 && evidence < 2) || features.motion.size() != motion_square_count) {
        return;
    }
    PartitionType const direction = evidence != 0 ? measured_direction(features) : Invalid;
    int const tolerance = 3 - std::min(level, 3);
    BlockRect const& rect = features.block.rect;
    int const width = block_width(rect.size);
    int const height = block_height(rect.size);
    bool const square = width == height;
    auto const leads = [&](PartitionType p) {
        return level == 0 || leads_to_rectangle(features.motion, rect, p, tolerance);
    };
    bool const has_horz = std::ranges::find(out.items, Horz) != out.items.end();
    bool const has_vert = std::ranges::find(out.items, Vert) != out.items.end();
    bool const choose = evidence >= 2 && direction != Invalid && has_horz && has_vert;
    bool const usual_vert = has_vert && (!has_horz || leads(Vert));
    bool const vert_kept = direction == Vert || (!choose && usual_vert);
    bool const horz_kept = direction == Horz || (!choose && (leads(Horz) || !usual_vert));
    // The split of a rectangle's long side, which leads back towards squares.
    bool const wide = width > height;
    PartitionCandidates gated = out;
    gated.items.clear();
    for (PartitionType const p : out.items) {
        bool keep = true;
        if (p == None) {
            keep = square || level == 0 || direction == (wide ? Horz : Vert)
                   || promising_rectangle(features.motion, rect, tolerance);
        } else if (square && (p == Horz || p == Vert)) {
            keep = p == Horz ? horz_kept : vert_kept;
        } else if (!square && (p == (wide ? Horz : Vert))) {
            keep = leads(p);
        }
        if (keep) {
            gated.items.push_back(p);
        }
    }
    if (!gated.items.empty()) {
        out = gated;
    }
}

// Gradient test as in VVenC xTrySplit, applied to AV2 shapes. A large
// horizontal difference suggests a vertical edge and a vertical split.
// A rectangle always keeps the binary split back towards squares.
void prune_partition_shapes(PartitionFeatures const& features, PartitionCandidates& out) {
    using enum PartitionType;
    DecisionPicture const& picture = *features.block.picture;
    int const level = net_replaces_shapes(picture) ? 0 : picture.speed.partition_shape_pruning;
    if (level == 0 || out.items.size() < 2) {
        return;
    }
    BlockSize const size = features.block.rect.size;
    int const width = block_width(size);
    int const height = block_height(size);
    bool const square = width == height;
    auto const& stats = features.block.luma;
    bool const vertical = stats.gradient_x > stats.gradient_y;
    bool const strong = std::max(stats.gradient_x, stats.gradient_y)
                        > 2 * std::min(stats.gradient_x, stats.gradient_y);
    bool const prune_rectangles = level == 2;
    bool const single_direction = prune_rectangles || (level == 3 && width < 128);
    PartitionType const preferred = vertical ? Vert : Horz;
    PartitionType const towards_square = width > height ? Vert : Horz;
    bool const has_path = std::ranges::contains(out.items, square ? preferred : towards_square);
    if (!has_path) {
        return;
    }
    std::erase_if(out.items, [&](PartitionType p) {
        if (p == Split || (!square && p == towards_square)) {
            return false;
        }
        if (p == None) {
            return !square && prune_rectangles && (!strong || (width < height) != vertical);
        }
        if (square && (p == Vert || p == Horz)) {
            return (single_direction || strong) && p != preferred;
        }
        // Extended shapes and splits that make a rectangle thinner.
        bool const splits_vertically = p == Vert || p == Vert3 || p == Vert4A || p == Vert4B;
        return prune_rectangles || !strong || splits_vertically != vertical;
    });
}

// SVT-AV1 eval_sub_depth_skip_cond1 and set_skip_sub_depth_ctrls.
// The luma EOB sum bounds the coefficient count. Compare the standard
// deviation with 250 in 8-bit units without a square root or floating point.
[[nodiscard]] bool flat_reconstruction(
    DecisionPicture const& picture,
    PartitionNoneResult const& none
) {
    int const level = picture.speed.partition_flat_exit;
    if (level == 0 || !none.quadrant_errors || none.eob_sum * 100 >= 256 * (level == 1 ? 15 : 25)) {
        return false;
    }
    auto errors = (*none.quadrant_errors)();
    int64_t const scale = 1U << static_cast<unsigned>(2 * (bit_count(picture.bit_depth) - 8));
    int64_t total = 0;
    for (auto& error : errors) {
        error /= scale;
        total += error;
    }
    int64_t sum = 0;
    for (auto const error : errors) {
        int64_t const difference = (4 * error) - total;
        sum += difference * difference;
    }
    return sum < int64_t{64} * 250 * 250;
}

// At a square, decide whether to test the coarser depth and how far to
// descend. A costly NONE at the fine end reopens both binary splits, which
// are how a block below 128x128 reaches its four quadrants.
struct DepthBounds {
    bool skip_none = false;
    RdCost stop_below = 0;
};

[[nodiscard]] DepthBounds depth_bounds(
    PartitionFeatures const& features,
    PartitionNoneResult const* none = nullptr
) {
    auto const& block = features.block;
    int const side = block_width(block.rect.size);
    int const level = net_replaces_shapes(*block.picture)
                          ? 0
                          : std::min<int>(block.picture->speed.partition_refinement, 3);
    if (level == 0 || features.motion.size() != motion_square_count || side < 16 || side > 64
        || side != block_height(block.rect.size) || features.sad_lambda_q8 <= 0) {
        return {};
    }
    int const x = (block.rect.mi_col * 4) % 64;
    int const y = (block.rect.mi_row * 4) % 64;
    if (x % side != 0 || y % side != 0) {
        return {};
    }
    auto const& parent = features.motion[motion_square_slot(side, x, y)];
    if (parent.sad == no_motion_sad) {
        return {};
    }
    int64_t gain = parent.sad;
    int const half = side / 2;
    int different = 0;
    uint32_t smallest = no_motion_sad;
    uint32_t largest = 0;
    for (int i = 0; i < 4; ++i) {
        auto const& child =
            features.motion[motion_square_slot(half, x + ((i % 2) * half), y + ((i / 2) * half))];
        if (child.sad == no_motion_sad) {
            return {};
        }
        gain -= child.sad;
        smallest = std::min(smallest, child.sad);
        largest = std::max(largest, child.sad);
        if (child.ref != parent.ref || std::abs(child.row - parent.row) > 1
            || std::abs(child.col - parent.col) > 1) {
            ++different;
        }
    }
    auto const smaller = [side](BlockSize size) {
        return is_valid(size) && std::min(block_width(size), block_height(size)) < side ? 1 : 0;
    };
    int const neighbours =
        smaller(block.left_size) + smaller(block.above_size)
        + (features.colocated_side > 0 && features.colocated_side < side ? 1 : 0);
    bool const upper_layer = features.temporal_layer >= 3;
    // Compare the drop in SAD both to the parent's error and to the
    // cost of a bit in SAD units. The thresholds are swept in tools/partition_depth.py.
    int64_t const scale = features.sad_lambda_q8 * side;
    int const votes = neighbours + (gain * 8 >= parent.sad ? 1 : 0) + (different >= 2 ? 1 : 0)
                      + (upper_layer ? 1 : 0);
    if (side >= 32 && votes >= (side == 32 ? 7 : 6) - level
        && gain * 256 >= scale * ((side == 64 ? 6 : 8) - level)) {
        return {.skip_none = true};
    }
    // In busy texture, independent motion often just fits noise. Require
    // consistent quadrant errors and little gain over one vector. Smooth
    // regions and directional edges keep the ordinary depth test.
    int const samples = side * side;
    if (block.picture->speed.partition_refinement >= 4 && none != nullptr && none->projected_whole
        && none->eob_sum <= samples / 8 && gain >= 0 && gain * 5 <= parent.sad
        && int64_t{largest - smallest} * 6 <= parent.sad) {
        auto const gx = block.luma.gradient_x;
        auto const gy = block.luma.gradient_y;
        if (std::max(gx, gy) <= 3 * std::min(gx, gy)
            && (gx + gy) * 256 >= static_cast<uint64_t>(scale * side)) {
            return {.stop_below = features.rdmult * samples * 2};
        }
    }
    constexpr std::array<int, 4> gain_limit{0, 1, 2, 4};
    if (side == 64 || neighbours >= (level == 3 ? 2 : 1)
        || gain * 256 > scale * gain_limit[static_cast<size_t>(level)]
        || (different >= 2 && gain * 100 > int64_t{parent.sad} * level * 6)) {
        return {};
    }
    int const bits = side == 16 ? 48 + ((level - 1) * 32) : 72 + ((level - 1) * 64);
    return {.stop_below = features.rdmult * (upper_layer ? bits : bits * 5 / 4)};
}

// Whether partition `p` of a block keeps to the window [thinnest, widest] of block sides.
[[nodiscard]] bool within_window(BlockSize size, PartitionType p, int thinnest, int widest) {
    if (p == PartitionType::None) {
        return std::max(block_width(size), block_height(size)) <= widest;
    }
    return std::ranges::all_of(partition_children(p, size), [&](PartitionChild const& child) {
        return std::min(block_width(child.size), block_height(child.size)) >= thinnest;
    });
}

// The depth window around the sides motion estimation predicts (`partition_depth_prediction`,
// `partition_depth_window`).
void keep_the_predicted_depths(PartitionFeatures const& features, PartitionCandidates& out) {
    PictureFeatures const& speed = features.block.picture->speed;
    if (speed.partition_depth_prediction == 0 || speed.partition_depth_window == 0
        || features.motion.size() != motion_square_count) {
        return;
    }
    // Squared SAD per sample against sixteenths of the squared error a bit is worth.
    constexpr std::array<int64_t, 4> flat_sixteenths{0, 16, 32, 64};
    // The factors the window reaches below the finest and above the coarsest predicted side.
    constexpr std::array<std::pair<int, int>, 5> windows{
        {{64, 64}, {4, 4}, {2, 4}, {2, 2}, {2, 1}},
    };
    PredictedSides const sides = predicted_sides(
        features.motion,
        flat_sixteenths[std::min<size_t>(speed.partition_depth_prediction, 3)],
        features.rdmult,
        features.block.rect
    );
    auto const [below, above] = windows[std::min<size_t>(speed.partition_depth_window, 4)];
    PartitionCandidates windowed = out;
    windowed.items.clear();
    for (PartitionType const p : out.items) {
        if (within_window(
                features.block.rect.size,
                p,
                sides.finest / below,
                sides.coarsest * above
            )) {
            windowed.items.push_back(p);
        }
    }
    if (!windowed.items.empty()) {
        out = windowed;
    }
}

} // namespace

PredictionMode intra_dir(LumaMode luma, TxSize size) {
    if (!is_directional_mode(luma.mode)) {
        return luma.mode;
    }
    return intra_direction(
               luma.mode,
               luma.angle_delta,
               luma.mrl_index,
               tx_width(size),
               tx_height(size)
    )
        .mode;
}

PredictionMode chroma_intra_dir(UvPredictionMode uv, LumaMode luma, TxSize size) {
    PredictionMode const mode = to_prediction_mode(uv);
    if (!is_directional_mode(mode)) {
        return mode;
    }
    int const delta = mode == luma.mode ? luma.angle_delta : 0;
    return intra_direction(mode, delta, 0, tx_width(size), tx_height(size)).mode;
}

int joint_index(LumaMode luma) {
    return luma_joint_mode(luma.mode, luma.angle_delta);
}

LumaMode luma_mode_of_joint(int joint) {
    // The inverse of luma_joint_mode, by search: 61 entries.
    for (PredictionMode const mode : non_directional) {
        if (luma_joint_mode(mode, 0) == joint) {
            return {.mode = mode, .angle_delta = 0};
        }
    }
    for (PredictionMode const mode : directional) {
        for (int8_t const delta : delta_order) {
            if (luma_joint_mode(mode, delta) == joint) {
                return {.mode = mode, .angle_delta = delta};
            }
        }
    }
    std::unreachable();
}

size_t gradient_bin(LumaMode luma) {
    switch (luma.mode) {
    case PredictionMode::H:
        return 0;
    case PredictionMode::D203:
        return 1;
    case PredictionMode::D45:
        return 2;
    case PredictionMode::D67:
        return 3;
    case PredictionMode::V:
        return 4;
    case PredictionMode::D113:
        return 5;
    case PredictionMode::D135:
        return 6;
    case PredictionMode::D157:
        return 7;
    default:
        break;
    }
    std::unreachable();
}

SourceStatistics source_statistics(SampleSums const& sums, int count) {
    auto const n = static_cast<uint64_t>(count);
    // n * sum_squares - sum^2 fits: sums of at most 2^14 samples below 2^16.
    uint64_t const spread = (sums.sum_squares * n) - (sums.sum * sums.sum);
    return {
        .mean = static_cast<uint32_t>((sums.sum + (n / 2)) / n),
        .variance = static_cast<uint32_t>(spread / (n * n)),
        .gradient_x = sums.gradient_x,
        .gradient_y = sums.gradient_y,
        .gradient_histogram = sums.gradient_histogram,
    };
}

LumaModeCandidates all_luma_modes() {
    LumaModeCandidates out;
    for (PredictionMode const mode : non_directional) {
        out.items.push_back({.mode = mode, .angle_delta = 0});
    }
    for (PredictionMode const mode : directional) {
        for (int8_t const delta : delta_order) {
            out.items.push_back({.mode = mode, .angle_delta = delta});
        }
    }
    return out;
}

SuperblockPrior FullPolicy::superblock(SuperblockFeatures const& /*features*/) const {
    return {};
}

PartitionCandidates FullPolicy::partitions(PartitionFeatures const& features) const {
    PartitionCandidates out;
    for (PartitionType const p : partition_order) {
        if (features.legal.contains(p)) {
            out.items.push_back(p);
        }
    }
    return out;
}

namespace {

void add_dip_modes(LumaModeCandidates& out) {
    for (uint8_t dip = 1; dip <= dip_choices; ++dip) {
        out.items.push_back({.dip = dip});
    }
}

} // namespace

LumaModeCandidates FullPolicy::luma_modes(LumaModeFeatures const& features) const {
    LumaModeCandidates out = all_luma_modes();
    if (features.dip_allowed) {
        add_dip_modes(out);
    }
    return out;
}

ChromaModeCandidates FullPolicy::chroma_modes(ChromaModeFeatures const& features) const {
    ChromaModeCandidates out;
    for (UvPredictionMode const mode : chroma_order) {
        out.items.push_back(mode);
    }
    if (features.cfl_allowed) {
        out.items.push_back(UvPredictionMode::Cfl);
    }
    return out;
}

MrlCandidates FullPolicy::mrl_lines(MrlFeatures const& /*features*/) const {
    MrlCandidates out;
    for (int line = 1; line < mrl_line_count; ++line) {
        out.items.push_back(static_cast<uint8_t>(line));
    }
    return out;
}

CflCandidates FullPolicy::cfl_choices(CflFeatures const& features) const {
    CflCandidates out;
    for (size_t i = 0; i < cfl_choice_count; ++i) {
        CflChoice const choice = cfl_choice_of_index(i);
        bool const allowed =
            choice.type == CflType::MultiHypothesis ? features.mhccp_allowed : features.cfl_allowed;
        if (allowed && is_valid(choice)) {
            out.items.push_back(choice);
        }
    }
    return out;
}

TxPartitionCandidates FullPolicy::tx_partitions(TxPartitionFeatures const& features) const {
    TxPartitionCandidates out;
    for (size_t p = 0; p < tx_partition_count; ++p) {
        if (has_bit(features.legal, p)) {
            out.items.push_back(static_cast<TxPartition>(p));
        }
    }
    return out;
}

TxTypeCandidates FullPolicy::tx_types(TxTypeFeatures const& features) const {
    TxTypeCandidates out;
    for (size_t t = 0; t < tx_type_count; ++t) {
        if (has_bit(features.legal, t)) {
            out.items.push_back(static_cast<TxType>(t));
        }
    }
    return out;
}

CctxCandidates FullPolicy::cctx_choices(
    PictureFeatures const& /*speed*/,
    std::span<Coeff const> /*u*/,
    std::span<Coeff const> /*v*/
) const {
    return {
        CctxType::Rotate45,
        CctxType::Rotate30,
        CctxType::Rotate60,
        CctxType::RotateMinus45,
        CctxType::RotateMinus30,
        CctxType::RotateMinus60,
    };
}

CctxCandidates CandidatePolicy::cctx_choices(
    PictureFeatures const& speed,
    std::span<Coeff const> u,
    std::span<Coeff const> v
) const {
    if (speed.cctx_level >= 2) {
        return FullPolicy{}.cctx_choices(speed, u, v);
    }
    if (speed.cctx_level == 1) {
        CctxType const type = strongest_rotation(u, v);
        if (type != CctxType::None) {
            return {type};
        }
    }
    return {};
}

IstCandidates FullPolicy::ist_choices(TxTypeFeatures const& features) const {
    IstCandidates out;
    size_t const count = features.is_inter ? ist_kernel_count : ist_choice_count;
    for (size_t index = 0; index < count; ++index) {
        out.items.push_back(ist_choice_of_index(index));
    }
    return out;
}

InterReferenceCandidates FullPolicy::inter_references(InterFeatures const& features) const {
    InterReferenceCandidates out;
    for (InterReference const& reference : features.references) {
        out.items.push_back(reference.ref);
    }
    return out;
}

MotionCentres FullPolicy::motion_centres(MotionFeatures const& features) const {
    MotionCentres out;
    auto const add = [&](Mv const mv) {
        if (std::ranges::find(out, mv) == out.end() && out.size() < max_motion_centres) {
            out.push_back(mv);
        }
    };
    if (features.reference.searched) {
        add(features.reference.centre);
    }
    for (Mv const mv : features.area) {
        add(mv);
    }
    add(Mv{});
    return out;
}

CompoundCandidates FullPolicy::compound_references(CompoundFeatures const& features) const {
    CompoundCandidates out;
    for (size_t i = 0; i < features.references.size(); ++i) {
        for (size_t j = i + 1; j < features.references.size(); ++j) {
            out.items.push_back({
                .first = features.references[i].ref,
                .second = features.references[j].ref,
            });
        }
    }
    return out;
}

SuperblockPrior PresetPolicy::superblock(SuperblockFeatures const& /*features*/) const {
    return {};
}

bool allow_large_blocks(PictureFeatures const& speed) {
    return speed.large_blocks != 0;
}

PartitionCandidates PresetPolicy::partitions(PartitionFeatures const& features) const {
    using enum PartitionType;
    PictureFeatures const& speed = features.block.picture->speed;
    PartitionCandidates out;
    int const width = block_width(features.block.rect.size);
    int const height = block_height(features.block.rect.size);
    bool const square = width == height;
    if (speed.large_blocks >= 2 && large_block(features.block.rect.size)
        && features.legal.contains(None)) {
        out.items.push_back(None);
        return out;
    }
    // The split of a rectangle's long side, which leads back towards squares.
    auto const squarer = [&](PartitionType p) {
        return (p == Vert && width > height) || (p == Horz && height > width);
    };
    int const level = speed.rect_partition_level;
    for (PartitionType const p : partition_order) {
        if (!features.legal.contains(p)) {
            continue;
        }
        bool const rect = p == Horz || p == Vert;
        bool const three_way = p == Horz3 || p == Vert3;
        bool const four_way = p == Horz4A || p == Horz4B || p == Vert4A || p == Vert4B;
        if ((three_way && speed.ext_partition_level < 1)
            || (four_way && speed.ext_partition_level < 2)) {
            continue;
        }
        if (level == 0) {
            // A quadtree: a square is coded whole or split by HORZ, and a rectangle only splits
            // into squares. VERT would reach the same squares in another order.
            if (square ? p == Vert : (p == None || (rect && !squarer(p)))) {
                continue;
            }
        } else if (rect && !square && !squarer(p) && level < 4 && features.rect_depth > level - 1) {
            continue;
        }
        out.items.push_back(p);
    }
    if (speed.partition_early_exit != 0 && !net_replaces_rules(*features.block.picture)) {
        out.early_exit = EarlyExit::OnZeroResidual;
        constexpr std::array<uint8_t, 4> exit_costs{all_candidates, 254, 128, 64};
        // The large leaf tests predicted motion only. A less accurate skip
        // must compete with smaller blocks that can search for their motion.
        out.exact_count = speed.large_blocks != 0 && large_block(features.block.rect.size)
                              ? 1
                              : exit_costs[std::min<size_t>(speed.partition_exit_cost, 3)];
    }
    constexpr std::array<uint8_t, 4> child_exits{all_candidates, 112, 96, 80};
    out.refine_count = child_exits[std::min<size_t>(speed.partition_child_exit, 3)];
    skip_none_next_to_small_blocks(features, out);
    keep_rectangles_the_motion_points_at(features, out);
    keep_the_predicted_depths(features, out);
    prune_partition_shapes(features, out);
    if (speed.partition_refinement != 0 && out.items.size() > 1 && width == height && width >= 32
        && width <= 64 && depth_bounds(features).skip_none) {
        std::erase(out.items, PartitionType::None);
    }
    return out;
}

bool PresetPolicy::stop_after_none(
    PartitionFeatures const& features,
    PartitionNoneResult const& none
) const {
    DecisionPicture const& picture = *features.block.picture;
    int const level = picture.speed.partition_none_stop;
    BlockSize const size = features.block.rect.size;
    // An intra picture has no motion prior. Only stop for sparse residuals
    // whose total cost is small both per sample and for the entire block.
    if (!picture.inter_picture && picture.speed.partition_refinement >= 4 && features.rdmult > 0) {
        int const width = block_width(size);
        int const height = block_height(size);
        int const samples = width * height;
        if (std::min(width, height) >= 8 && std::max(width, height) <= 64
            && none.eob_sum <= samples / 16
            && none.cost <= features.rdmult * std::min(96, samples / 4)) {
            return true;
        }
    }
    if (size == BlockSize::Block16x16 && flat_reconstruction(picture, none)) {
        return true;
    }
    if (picture.speed.partition_refinement != 0
        && (size == BlockSize::Block16x16 || size == BlockSize::Block32x32)) {
        auto const bounds = depth_bounds(features, &none);
        if (bounds.stop_below > 0 && none.cost <= bounds.stop_below) {
            return true;
        }
    }
    // avm-enc prune_rect_partitions: the model is asked for blocks at least 32 samples wide
    // and high.
    if (level == 0 || picture.learned.models == nullptr || block_width(size) < 32
        || block_height(size) < 32) {
        return false;
    }
    std::array<int32_t, partition_mlp_inputs> inputs{};
    partition_mlp_features(
        features.block,
        {.inter_picture = picture.inter_picture, .none_cost = none.cost},
        inputs
    );
    // NONE, HORZ, VERT and SPLIT.
    std::array<int32_t, 4> scores{};
    picture.learned.models->run(
        picture.inter_picture ? AvmModel::PartitionMlpInter : AvmModel::PartitionMlpKey,
        picture.learned.kernels,
        inputs,
        *picture.learned.scratch,
        scores
    );
    int64_t const lead = int64_t{scores[0]} - std::max({scores[1], scores[2], scores[3]});
    return lead > 0 && lead * 8 > int64_t{level - 1} * learned_score_one;
}

namespace {

// The joint net's answer for `next`. `inputs` holds the block's static inputs; the progress
// inputs are written here, because the net knows two states of a block only: nothing
// searched, where it is asked as for PARTITION_NONE, and PARTITION_NONE coded, where it is
// asked as for PARTITION_SPLIT, the partition that follows.
bool joint_net_tries(
    Model const& net,
    PartitionFeatures const& features,
    PartitionProgress const& progress,
    PartitionType next,
    std::span<int32_t, partition_model_inputs> inputs
) {
    DecisionPicture const& picture = *features.block.picture;
    bool const coded = progress.none_cost < infeasible_cost;
    PartitionProgress stage;
    if (coded) {
        stage.none_cost = progress.none_cost;
        stage.none_has_coefficients = progress.none_has_coefficients;
        stage.none_skip = progress.none_skip;
        stage.none_inter = progress.none_inter;
        stage.none_eob_sum = progress.none_eob_sum;
        stage.none_sse = progress.none_sse;
    }
    partition_progress_features(
        features.block.rect.size,
        features.rdmult,
        stage,
        coded ? PartitionType::Split : PartitionType::None,
        inputs.last<partition_progress_inputs>()
    );
    std::array const logits = partition_net_logits(
        net,
        picture.learned.kernels,
        inputs,
        {.picture = picture.net_picture, .scratch = *picture.learned.net_scratch},
        features.depth
    );
    // PARTITION_NONE coded stays in the set as "stop here"; one that was left out or cannot
    // be coded is no longer a choice.
    std::array<bool, partition_net_outputs> proposed{};
    for (size_t slot = 0; slot < proposed.size(); ++slot) {
        PartitionType const type = partition_model_types[slot];
        proposed[slot] = progress.proposed.contains(type)
                         && (type != PartitionType::None || coded || next == type);
    }
    size_t const level = picture.speed.partition_model;
    float const mass = coded ? partition_net_mass(level) : partition_net_first_mass(level);
    return partition_net_tries(
        logits,
        proposed,
        mass,
        static_cast<size_t>(partition_model_slot(next))
    );
}

} // namespace

bool PresetPolicy::try_partition(
    PartitionFeatures const& features,
    PartitionProgress const& progress,
    PartitionType next
) const {
    DecisionPicture const& picture = *features.block.picture;
    size_t const level = picture.speed.partition_model;
    if (level == 0 || picture.learned.models == nullptr || partition_model_slot(next) < 0) {
        return true;
    }
    std::array<int32_t, partition_model_inputs> inputs{};
    std::span const all{inputs};
    if (progress.static_inputs.size() == partition_static_inputs) {
        std::ranges::copy(progress.static_inputs, inputs.begin());
    } else {
        partition_static_features(features, all.first<partition_static_inputs>());
    }
    if (picture.speed.partition_net != 0) {
        Model const* const net = joint_net_asked(picture);
        return net == nullptr || joint_net_tries(*net, features, progress, next, all);
    }
    partition_progress_features(
        features.block.rect.size,
        features.rdmult,
        progress,
        next,
        all.last<partition_progress_inputs>()
    );
    std::array<int32_t, 1> score{};
    picture.learned.models->run(
        picture.inter_picture ? SearchModel::PartitionInter : SearchModel::PartitionIntra,
        picture.learned.kernels,
        inputs,
        *picture.learned.scratch,
        score
    );
    return score[0] >= partition_model_threshold(level);
}

LumaModeCandidates PresetPolicy::luma_modes(LumaModeFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    LumaModeCandidates out;
    out.exact_count = speed.intra_luma_exact_count;
    out.refine_count = speed.intra_luma_refine_count;
    out.refine_margin = speed.intra_refine_margin;
    // SVT-AV1 post_mds0_nic_pruning and post_mds2_nic_pruning. The SATD
    // allowance falls with rank (base 300 or 100 divided by 3 * rank).
    // Compare the plain-transform RD costs with inter too, where available.
    if (speed.intra_rank_pruning != 0) {
        bool const mild = speed.intra_rank_pruning == 1;
        out.exact_margin = mild ? 100 : 33;
        out.refine_margin = std::min<uint8_t>(out.refine_margin, mild ? 30 : 15);
    }
    // The luma shortlist ranks the matrices and conventional predictors together by
    // SATD plus signalling cost. Keep the same budget for the plain-transform stage.
    BlockSize const size = features.block.rect.size;
    if (features.dip_allowed
        && (speed.intra_dip_level >= 2
            || (speed.intra_dip_level == 1 && !features.block.picture->inter_picture
                && std::max(block_width(size), block_height(size)) <= 32))) {
        add_dip_modes(out);
    }
    int const reduction = speed.intra_mode_reduction;
    if (reduction >= 1) {
        // SVT-AV1's intra levels 6 (DC, V, H and SMOOTH, no angle deltas) and 9 (DC only).
        out.items.push_back({.mode = PredictionMode::Dc});
        if (reduction == 1) {
            out.items.push_back({.mode = PredictionMode::Smooth});
            out.items.push_back({.mode = PredictionMode::V});
            out.items.push_back({.mode = PredictionMode::H});
        }
        return out;
    }
    SourceStatistics const& stats = features.block.luma;
    DirectionScores const scores = direction_scores(stats);
    // A directional mode is kept when its score reaches total / divisor.
    constexpr std::array<uint64_t, 4> divisors{0, 24, 12, 6};
    uint64_t const divisor = divisors[std::min<size_t>(speed.intra_gradient_pruning, 3)];
    for (PredictionMode const mode : non_directional) {
        out.items.push_back({.mode = mode, .angle_delta = 0});
    }
    int kept = 0;
    for (size_t i = 0; i < scores.modes.size(); ++i) {
        PredictionMode const mode = scores.modes[i];
        bool const plain = mode == PredictionMode::V || mode == PredictionMode::H;
        bool const strong = divisor == 0 || scores.scores[i] * divisor >= scores.total;
        if (!strong && !plain) {
            continue;
        }
        ++kept;
        int max_delta = 0;
        if (speed.intra_angle_delta_level >= 2) {
            max_delta = max_angle_delta;
        } else if (speed.intra_angle_delta_level == 1 && kept <= 2 && strong) {
            max_delta = 1;
        }
        for (int8_t const delta : delta_order) {
            if (std::abs(delta) <= max_delta) {
                out.items.push_back({.mode = mode, .angle_delta = delta});
            }
        }
    }
    return out;
}

ChromaModeCandidates PresetPolicy::chroma_modes(ChromaModeFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    ChromaModeCandidates out;
    // The chroma mode that predicts like the luma mode (AV2's UVMode == YMode).
    auto const same = static_cast<UvPredictionMode>(to_index(features.luma.mode));
    for (UvPredictionMode const mode : chroma_order) {
        bool keep = speed.intra_chroma_level >= 2 || mode == UvPredictionMode::Dc || mode == same;
        if (speed.intra_chroma_level == 1) {
            keep = keep || mode == UvPredictionMode::V || mode == UvPredictionMode::H
                   || mode == UvPredictionMode::Smooth || mode == UvPredictionMode::Paeth;
        }
        if (keep) {
            out.items.push_back(mode);
        }
    }
    if (features.cfl_allowed && (speed.intra_cfl_level > 0 || speed.intra_mhccp_level > 0)) {
        out.items.push_back(UvPredictionMode::Cfl);
    }
    out.exact_count = speed.intra_chroma_exact_count;
    return out;
}

MrlCandidates PresetPolicy::mrl_lines(MrlFeatures const& features) const {
    int const level = features.block.picture->speed.intra_mrl_level;
    if (level == 0) {
        return {};
    }
    MrlCandidates out;
    if (level == 1) {
        // Limit the extra predictions to medium blocks and angles likely to be signalled
        // cheaply: the base directions and the modes predicted by the two neighbours.
        BlockSize const size = features.block.rect.size;
        int const joint = joint_index(features.luma);
        if (std::min(block_width(size), block_height(size)) < 8
            || std::max(block_width(size), block_height(size)) > 32
            || (features.luma.angle_delta != 0 && joint != features.block.left_joint_mode
                && joint != features.block.above_joint_mode)) {
            return {};
        }
        out.exact_count = 1;
    }
    for (int line = 1; line < mrl_line_count; ++line) {
        out.items.push_back(static_cast<uint8_t>(line));
    }
    return out;
}

CflCandidates PresetPolicy::cfl_choices(CflFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    // Explicit alphas within `reach` of the fitted ones, every alpha from level 3 on.
    int const reach = speed.intra_cfl_level >= 3 ? 2 * cfl_alphabet_size : speed.intra_cfl_level;
    CflCandidates out;
    if (features.cfl_allowed) {
        out.items.push_back({.type = CflType::DerivedAlpha});
    }
    if (features.mhccp_allowed) {
        int const directions =
            speed.intra_mhccp_level >= 2 ? mhccp_direction_count : speed.intra_mhccp_level;
        for (int i = 0; i < directions; ++i) {
            out.items.push_back(
                {.type = CflType::MultiHypothesis, .mh_dir = static_cast<uint8_t>(i)}
            );
        }
    }
    if (features.cfl_allowed) {
        // Decision maps replay candidates in cfl_choice_index order.
        int const min_u = std::max(-cfl_alphabet_size, features.fitted[0] - reach);
        int const max_u = std::min(cfl_alphabet_size, features.fitted[0] + reach);
        int const min_v = std::max(-cfl_alphabet_size, features.fitted[1] - reach);
        int const max_v = std::min(cfl_alphabet_size, features.fitted[1] + reach);
        for (int u = min_u; u <= max_u; ++u) {
            for (int v = min_v; v <= max_v; ++v) {
                if (u != 0 || v != 0) {
                    out.items.push_back(
                        {.alpha_u = static_cast<int8_t>(u), .alpha_v = static_cast<int8_t>(v)}
                    );
                }
            }
        }
    }
    out.exact_count = speed.intra_cfl_exact_count;
    return out;
}

TxPartitionCandidates PresetPolicy::tx_partitions(TxPartitionFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    TxPartitionCandidates out;
    uint8_t const level = features.is_inter
                              ? std::max(speed.tx_partition_level, speed.inter_tx_partition_level)
                              : speed.tx_partition_level;
    for (size_t p = 0; p < tx_partition_count; ++p) {
        auto const partition = static_cast<TxPartition>(p);
        if (!has_bit(features.legal, p)) {
            continue;
        }
        bool const keep =
            level >= 3 || partition == TxPartition::None
            || (level >= 1 && partition == TxPartition::Split)
            || (level >= 2 && (partition == TxPartition::Horz || partition == TxPartition::Vert));
        if (keep) {
            out.items.push_back(partition);
        }
    }
    return out;
}

IstCandidates PresetPolicy::ist_choices(TxTypeFeatures const& features) const {
    // AV2 7.15.3 fixes the kernel set of an inter block to zero.
    if (features.is_inter) {
        return features.block.picture->speed.inter_ist_level != 0
                   ? FullPolicy{}.ist_choices(features)
                   : IstCandidates{};
    }
    // The kernels of the most probable set from level 1, of the three most probable from
    // level 2, of every set at level 3.
    constexpr std::array<size_t, 4> sets{0, 1, 3, size_t{ist_set_count}};
    size_t const level = std::min<size_t>(features.block.picture->speed.intra_ist_level, 3);
    IstCandidates out;
    // AVM search_tx_type skips secondary transforms after a DC-only DCT.
    // Group them by primary type, advancing only the best primary to IST.
    // At level 2 also require four coefficients in the scan up to EOB
    // and limit the search to the most probable set.
    int const prune = features.block.picture->speed.ist_group_pruning;
    if (prune != 0) {
        out.exact_count = prune == 1 ? 2 : 4;
    }
    size_t const count = prune >= 2 ? std::min<size_t>(1, sets[level]) : sets[level];
    for (size_t index = 0; index < count * ist_kernel_count; ++index) {
        out.items.push_back(ist_choice_of_index(index));
    }
    return out;
}

TxTypeCandidates PresetPolicy::tx_types(TxTypeFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    TxTypeCandidates out;
    auto const add = [&](TxType type) {
        if (has_bit(features.legal, to_index(type))
            && std::ranges::find(out.items, type) == out.items.end()) {
            out.items.push_back(type);
        }
    };
    // SVT-AV1 tx_sf. Two or four types; the rest of the set at level 3.
    constexpr std::array<int, 4> limits{1, 2, 4, int{tx_type_count}};
    int const limit = limits[std::min<size_t>(speed.tx_type_level, 3)];
    int const net_count = std::min<int>(
        features.is_inter ? speed.tx_type_net_inter : speed.tx_type_net_intra,
        limit - 1
    );
    if (net_count == 0 || !net_tx_types(features, net_count, out)) {
        add(TxType::DctDct);
        if (speed.tx_type_level >= 1) {
            // An inter residual has no direction to follow; flat or static content leaves one
            // that the identity transform codes best.
            add(features.is_inter ? TxType::Idtx : mode_tx_type(features.intra_dir));
        }
        if (speed.tx_type_level >= 2) {
            add(TxType::AdstAdst);
            add(TxType::Idtx);
            add(TxType::AdstDct);
            add(TxType::DctAdst);
        }
        if (speed.tx_type_level >= 3) {
            for (size_t t = 0; t < tx_type_count; ++t) {
                add(static_cast<TxType>(t));
            }
        }
        while (std::cmp_greater(out.items.size(), limit)) {
            out.items.pop_back();
        }
    }
    if (speed.tx_type_early_exit != 0) {
        out.early_exit = EarlyExit::OnZeroResidual;
    }
    // AVM search_tx_type, tx_type_prune_level columns 1 and 5. Compare
    // the best rounded RD with the remaining budget before the trellis.
    // The corresponding allowances are 2x and 8/7 (rounded to 114%).
    if (speed.tx_bound_pruning != 0) {
        out.refine_margin = speed.tx_bound_pruning == 1 ? 100 : 14;
    }
    out.refine_count = speed.tx_type_trellis_count;
    if (out.items.empty()) {
        // DCT_DCT is in every set, so this happens only for a context the syntax rejects.
        out.items.push_back(TxType::DctDct);
    }
    return out;
}

InterReferenceCandidates PresetPolicy::inter_references(InterFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    // Nearest first; motion estimation's match ranks the references it searched ahead of the
    // others.
    std::inplace_vector<InterReference, refs_per_frame> ranked = features.references;
    rank_small_list(ranked, [](InterReference const& a, InterReference const& b) {
        if (a.searched != b.searched) {
            return a.searched;
        }
        if (a.searched && a.sad != b.sad) {
            return a.sad < b.sad;
        }
        return std::abs(a.distance) < std::abs(b.distance);
    });
    InterReferenceCandidates out;
    for (InterReference const& reference : ranked) {
        if (out.items.size() >= speed.inter_reference_count) {
            break;
        }
        // SVT-AV1 perform_md_reference_pruning, PRED_ME_GROUP thresholds
        // from svt_aom_set_dist_based_ref_pruning_controls. AV2 has one
        // ranked list here. An unsearched reference has no comparable SAD.
        if (speed.ref_sad_pruning != 0 && reference.searched) {
            uint64_t const best = std::max(1U, ranked.front().sad);
            uint64_t const sad = std::max(1U, reference.sad);
            unsigned const threshold = speed.ref_sad_pruning == 1 ? 60U : 10U;
            if ((sad - best) * 100 >= best * threshold) {
                continue;
            }
        }
        out.items.push_back(reference.ref);
    }
    out.exact_count = speed.inter_exact_count;
    out.refine_count = speed.inter_predictor_count;
    out.exact_margin = speed.inter_exact_margin;
    // The projected history applies to just this match. The regular inter
    // search still scores its predictors, skip mode and the residual.
    if (speed.temporal_reuse != 0 && !out.items.empty() && ranked.front().stable) {
        out.items.resize(1);
        out.exact_count = std::min<uint8_t>(out.exact_count, 2);
    }
    return out;
}

SubpelRefinement subpel_refinement(PictureFeatures const& speed) {
    switch (speed.subpel_search_level) {
    case 0:
        return {.shape = SubpelShape::Pattern, .max_moves = 2};
    case 1:
        return {.shape = SubpelShape::Pattern, .max_moves = 1};
    case 2:
        return {.shape = SubpelShape::Tree, .max_moves = 2};
    default:
        return {.shape = SubpelShape::Tree, .max_moves = 1};
    }
}

InterToolPlan inter_tool_plan(PictureFeatures const& speed) {
    InterToolPlan plan;
    plan.inter_intra = speed.inter_intra ? 1 : 0;
    plan.exact_budget[static_cast<size_t>(InterTool::InterIntra)] = 1;
    plan.jmvd = speed.jmvd ? 2 : 0;
    plan.adaptive_mvd = speed.adaptive_mvd;
    plan.exact_budget[static_cast<size_t>(InterTool::Difference)] = 1;
    plan.flex_mvres = speed.flex_mvres ? 2 : 0;
    plan.exact_budget[static_cast<size_t>(InterTool::Precision)] = 1;
    plan.exact_budget[static_cast<size_t>(InterTool::Warp)] = 2;
    plan.exact_budget[static_cast<size_t>(InterTool::Bawp)] = 2;
    switch (speed.inter_joint_search) {
    case 0:
        break;
    case 1:
        plan.joint_candidates = 1;
        plan.joint_margin = 10;
        plan.joint_best_list = true;
        break;
    case 2:
        plan.joint_candidates = 2;
        plan.joint_margin = 25;
        plan.joint_best_list = true;
        plan.joint_near = true;
        break;
    default:
        plan.joint_candidates = all_candidates;
        plan.joint_rounds = 2;
        plan.joint_near = true;
        break;
    }
    auto& weighted = plan.exact_budget[static_cast<size_t>(InterTool::Weighted)];
    switch (speed.inter_cwp_level) {
    case 0:
        weighted = 0;
        break;
    case 1:
        plan.cwp_pairs = 1;
        plan.cwp_margin = 5;
        weighted = 1;
        break;
    case 2:
        plan.cwp_pairs = 2;
        plan.cwp_margin = 10;
        weighted = 1;
        break;
    default:
        plan.cwp_pairs = all_candidates;
        plan.cwp_all_weights = true;
        weighted = 2;
        break;
    }
    auto& wedges = plan.exact_budget[static_cast<size_t>(InterTool::Wedge)];
    switch (speed.inter_wedge_level) {
    case 0:
        wedges = 0;
        break;
    case 1:
        plan.wedge_pairs = 1;
        plan.wedge_margin = 10;
        plan.wedges_scored = 1;
        wedges = 1;
        break;
    case 2:
        plan.wedge_pairs = 2;
        plan.wedge_margin = 20;
        plan.wedges_scored = 2;
        wedges = 1;
        break;
    default:
        plan.wedge_pairs = all_candidates;
        plan.wedges_scored = 4;
        wedges = 2;
        break;
    }
    auto& refined = plan.exact_budget[static_cast<size_t>(InterTool::Refined)];
    switch (speed.inter_refinemv_level) {
    case 0:
    case 1:
        refined = 0;
        break;
    case 2:
        plan.refine_candidates = 1;
        plan.refine_margin = 10;
        refined = 1;
        break;
    default:
        plan.refine_candidates = all_candidates;
        refined = 2;
        break;
    }
    return plan;
}

MotionCentres PresetPolicy::motion_centres(MotionFeatures const& features) const {
    // Motion estimation's vector for the block, the best of its area, and no motion.
    MotionCentres out;
    auto const add = [&](Mv const mv) {
        if (std::ranges::find(out, mv) == out.end()) {
            out.push_back(mv);
        }
    };
    if (features.reference.searched) {
        add(features.reference.centre);
    }
    if (!features.area.empty()) {
        add(features.area.front());
    }
    add(Mv{});
    return out;
}

CompoundCandidates PresetPolicy::compound_references(CompoundFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;

    // Pairs of the best ranked references first (by the sum of their ranks), a past and a
    // future reference ahead of two on one side.
    struct Ranked {
        CompoundPair pair;
        size_t rank = 0;
        bool same_side = false;
    };

    std::inplace_vector<Ranked, max_compound_pairs> ranked;
    std::span<InterReference const> const refs = features.references;
    for (size_t i = 0; i < refs.size(); ++i) {
        for (size_t j = i + 1; j < refs.size(); ++j) {
            ranked.push_back({
                .pair = {.first = refs[i].ref, .second = refs[j].ref},
                .rank = i + j,
                .same_side = (refs[i].distance > 0) == (refs[j].distance > 0),
            });
        }
    }
    rank_small_list(ranked, [](Ranked const& a, Ranked const& b) {
        if (a.same_side != b.same_side) {
            return !a.same_side;
        }
        return a.rank < b.rank;
    });
    CompoundCandidates out;
    for (Ranked const& r : ranked) {
        if (out.items.size() < speed.inter_compound_count) {
            out.items.push_back(r.pair);
        }
    }
    out.refine_count = speed.inter_predictor_count;
    return out;
}

} // namespace nyav2
