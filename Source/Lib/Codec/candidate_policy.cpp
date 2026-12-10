#include "Codec/candidate_policy.hpp"

#include "Intra/intra_block.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <utility>

// The `preset` rules take their ideas from SVT-AV1 (staged intra search: a cheap ranking by
// prediction cost, then exact evaluation of the best few; presets as data) and from avm-enc
// (intra_sf.intra_pruning_with_hog: directional luma modes pruned by a histogram of source
// gradient directions; the transform partition and type limits of tx_sf). None of their code is
// copied.

namespace nyav2 {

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

// The order partitions are tried in by both policies.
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

// Directional modes ordered by how much of the block's gradient energy lies along their
// direction, strongest first, with the score of each (the bin and half of each neighbour bin).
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
    std::ranges::stable_sort(ranked, [](auto const& a, auto const& b) {
        return a.first > b.first;
    });
    for (size_t i = 0; i < ranked.size(); ++i) {
        out.modes[i] = directional[ranked[i].second];
        out.scores[i] = ranked[i].first;
    }
    return out;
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

SampleSums& SampleSums::operator+=(SampleSums const& other) {
    sum += other.sum;
    sum_squares += other.sum_squares;
    gradient_x += other.gradient_x;
    gradient_y += other.gradient_y;
    for (size_t i = 0; i < gradient_bins; ++i) {
        gradient_histogram[i] += other.gradient_histogram[i];
    }
    return *this;
}

namespace {

// The bin of the orientation of the edge through a sample with gradient (gx, gy), gy pointing
// down. The gradient is perpendicular to the edge. Bins are 22.5 degrees wide and centred on
// multiples of 22.5, in the intra mode convention (counter-clockwise from the x axis, y up).
[[nodiscard]] size_t edge_bin(int gx, int gy_down) {
    // The gradient's orientation in [0, 180) with y up.
    int x = gx;
    int y = -gy_down;
    if (y < 0 || (y == 0 && x < 0)) {
        x = -x;
        y = -y;
    }
    // tan(11.25), tan(33.75), tan(56.25) and tan(78.75) in 1/1024.
    constexpr std::array<int64_t, 4> tangents{204, 684, 1533, 5148};
    int64_t const ax = std::abs(x);
    size_t bin = 4;
    for (size_t i = 0; i < tangents.size(); ++i) {
        if (int64_t{y} * 1024 < tangents[i] * ax) {
            bin = i;
            break;
        }
    }
    if (x < 0) {
        bin = (gradient_bins - bin) % gradient_bins;
    }
    // The edge is 90 degrees from the gradient.
    return (bin + (gradient_bins / 2)) % gradient_bins;
}

} // namespace

SampleSums sample_sums(ConstPlaneView plane, int x, int y, int width, int height) {
    SampleSums sums;
    for (int row = y; row < y + height; ++row) {
        std::span<Sample const> const line = plane.row(row);
        std::span<Sample const> const below = plane.row(std::min(row + 1, plane.height - 1));
        for (int col = x; col < x + width; ++col) {
            auto const c = static_cast<size_t>(col);
            int const value = line[c];
            int const right = line[static_cast<size_t>(std::min(col + 1, plane.width - 1))];
            int const gx = right - value;
            int const gy = below[c] - value;
            sums.sum += static_cast<uint64_t>(value);
            sums.sum_squares += static_cast<uint64_t>(value) * static_cast<uint64_t>(value);
            auto const ax = static_cast<uint64_t>(std::abs(gx));
            auto const ay = static_cast<uint64_t>(std::abs(gy));
            sums.gradient_x += ax;
            sums.gradient_y += ay;
            if (ax + ay != 0) {
                sums.gradient_histogram[edge_bin(gx, gy)] += ax + ay;
            }
        }
    }
    return sums;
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

// FullPolicy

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

LumaModeCandidates FullPolicy::luma_modes(LumaModeFeatures const& /*features*/) const {
    return all_luma_modes();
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

IstCandidates FullPolicy::ist_choices(TxTypeFeatures const& /*features*/) const {
    IstCandidates out;
    for (size_t index = 0; index < ist_choice_count; ++index) {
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

// PresetPolicy

SuperblockPrior PresetPolicy::superblock(SuperblockFeatures const& /*features*/) const {
    return {};
}

PartitionCandidates PresetPolicy::partitions(PartitionFeatures const& features) const {
    using enum PartitionType;
    PictureFeatures const& speed = features.block.picture->speed;
    PartitionCandidates out;
    int const width = block_width(features.block.rect.size);
    int const height = block_height(features.block.rect.size);
    bool const square = width == height;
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
    if (speed.partition_early_exit != 0) {
        out.early_exit = EarlyExit::OnZeroResidual;
    }
    return out;
}

LumaModeCandidates PresetPolicy::luma_modes(LumaModeFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    SourceStatistics const& stats = features.block.luma;
    DirectionScores const scores = direction_scores(stats);
    // A directional mode is kept when its score reaches total / divisor.
    constexpr std::array<uint64_t, 4> divisors{0, 24, 12, 6};
    uint64_t const divisor = divisors[std::min<size_t>(speed.intra_gradient_pruning, 3)];
    LumaModeCandidates out;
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
    out.exact_count = speed.intra_luma_exact_count;
    out.refine_count = speed.intra_luma_refine_count;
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
    // Line 1 from level 1, lines 2 and 3 from level 2.
    int const level = features.block.picture->speed.intra_mrl_level;
    int const lines = level >= 2 ? mrl_line_count : level + 1;
    MrlCandidates out;
    for (int line = 1; line < lines; ++line) {
        out.items.push_back(static_cast<uint8_t>(line));
    }
    return out;
}

CflCandidates PresetPolicy::cfl_choices(CflFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    // Explicit alphas within `reach` of the fitted ones, every alpha from level 3 on.
    int const reach = speed.intra_cfl_level >= 3 ? 2 * cfl_alphabet_size : speed.intra_cfl_level;
    CflCandidates out;
    for (size_t i = 0; i < cfl_choice_count; ++i) {
        CflChoice const choice = cfl_choice_of_index(i);
        bool keep = false;
        switch (choice.type) {
        case CflType::DerivedAlpha:
            keep = features.cfl_allowed;
            break;
        case CflType::MultiHypothesis: {
            int const directions =
                speed.intra_mhccp_level >= 2 ? mhccp_direction_count : speed.intra_mhccp_level;
            keep = features.mhccp_allowed && int{choice.mh_dir} < directions;
            break;
        }
        case CflType::Explicit:
            keep = features.cfl_allowed && is_valid(choice)
                   && std::abs(choice.alpha_u - features.fitted[0]) <= reach
                   && std::abs(choice.alpha_v - features.fitted[1]) <= reach;
            break;
        }
        if (keep) {
            out.items.push_back(choice);
        }
    }
    out.exact_count = speed.intra_cfl_exact_count;
    return out;
}

TxPartitionCandidates PresetPolicy::tx_partitions(TxPartitionFeatures const& features) const {
    PictureFeatures const& speed = features.block.picture->speed;
    TxPartitionCandidates out;
    for (size_t p = 0; p < tx_partition_count; ++p) {
        auto const partition = static_cast<TxPartition>(p);
        if (!has_bit(features.legal, p)) {
            continue;
        }
        bool const keep =
            speed.tx_partition_level >= 3 || partition == TxPartition::None
            || (speed.tx_partition_level >= 1 && partition == TxPartition::Split)
            || (speed.tx_partition_level >= 2
                && (partition == TxPartition::Horz || partition == TxPartition::Vert));
        if (keep) {
            out.items.push_back(partition);
        }
    }
    return out;
}

IstCandidates PresetPolicy::ist_choices(TxTypeFeatures const& features) const {
    // The kernels of the most probable set from level 1, of the three most probable from
    // level 2, of every set at level 3.
    constexpr std::array<size_t, 4> sets{0, 1, 3, size_t{ist_set_count}};
    size_t const level = std::min<size_t>(features.block.picture->speed.intra_ist_level, 3);
    IstCandidates out;
    for (size_t index = 0; index < sets[level] * ist_kernel_count; ++index) {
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
    add(TxType::DctDct);
    if (speed.tx_type_level >= 1) {
        // An inter residual has no direction to follow; flat or static content leaves one that
        // the identity transform codes best.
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
    // Two or four types; the rest of the set at level 3.
    constexpr std::array<size_t, 4> limits{1, 2, 4, tx_type_count};
    while (out.items.size() > limits[std::min<size_t>(speed.tx_type_level, 3)]) {
        out.items.pop_back();
    }
    if (speed.tx_type_early_exit != 0) {
        out.early_exit = EarlyExit::OnZeroResidual;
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
    std::ranges::stable_sort(ranked, [](InterReference const& a, InterReference const& b) {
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
        if (out.items.size() < speed.inter_reference_count) {
            out.items.push_back(reference.ref);
        }
    }
    out.exact_count = speed.inter_exact_count;
    out.refine_count = speed.inter_predictor_count;
    return out;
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
    std::ranges::stable_sort(ranked, [](Ranked const& a, Ranked const& b) {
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
