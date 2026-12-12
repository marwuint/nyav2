#include "Codec/filter_search.hpp"

#include "Codec/rd_cost.hpp"
#include "Common/qindex.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <limits>

namespace nyav2 {

namespace {

// --- Deblocking ---------------------------------------------------------------------------------

// The bits of df_delta_q_present and df_delta_q for one offset whose value without the syntax
// element would be `inferred` (deblocking_filter_params, 5.18.5.2).
[[nodiscard]] int offset_bits(int offset, int inferred, int par_bits) {
    return 1 + (offset != inferred ? par_bits : 0);
}

struct Scored {
    RdCost cost = infeasible_cost;
    size_t index = 0;
    int distance = std::numeric_limits<int>::max();
};

// Keeps the cheaper of two, and of equal costs the one nearer the start.
void keep_better(Scored& best, Scored const& candidate) {
    if (candidate.cost < best.cost
        || (candidate.cost == best.cost && candidate.distance < best.distance)) {
        best = candidate;
    }
}

// --- CDEF ---------------------------------------------------------------------------------------

constexpr std::array<uint8_t, 4> secondary_strengths{0, 1, 2, 4};

// Every pair of a primary strength of `primaries` and a secondary one of `secondaries`,
// {0, 0} first.
void add_pairs(
    std::inplace_vector<CdefStrengthPair, max_cdef_candidates>& out,
    std::initializer_list<uint8_t> primaries,
    std::initializer_list<uint8_t> secondaries
) {
    for (uint8_t const primary : primaries) {
        for (uint8_t const secondary : secondaries) {
            out.push_back({.primary = primary, .secondary = secondary});
        }
    }
}

// A sum no sum of errors reaches, and small enough that adding errors to it cannot wrap.
constexpr uint64_t unreached_error = uint64_t{1} << 62U;

// Rate of a unit's cdef_idx in a list of `count` strengths, in `Rate` units: cdef_index0 is
// taken as one bit and cdef_index_minus_1 as a uniform choice among the others.
[[nodiscard]] int32_t index_rate(int count, int index) {
    // 512 * log2( n ) for n of 1 to 7.
    constexpr std::array<int32_t, 8> log2_q9{0, 0, 512, 811, 1024, 1189, 1323, 1437};
    if (count == 1) {
        return 0;
    }
    if (count == 2 || index == 0) {
        return rate_per_bit;
    }
    return rate_per_bit + log2_q9[static_cast<size_t>(count - 1)];
}

// More than the indexes and strengths of a frame can cost.
constexpr int64_t max_rate = std::numeric_limits<int32_t>::max() / 2;

// The bits of one strength in cdef_params (5.18.7.10).
[[nodiscard]] int strength_bits(CdefStrengthPair const& strength) {
    return 1 + (strength.primary != 0 ? 4 : 0) + 2;
}

struct StrengthList {
    int count = 0;
    std::array<uint8_t, cdef_max_strengths> luma{};
    std::array<uint8_t, cdef_max_strengths> chroma{};
};

// The per-group tables of one setting of cdef_on_skip_txfm_frame_enable, and the search of
// lists over them.
class ListSearch {
  public:
    ListSearch(CdefDecisionInput const& input, CdefDecisionScratch& scratch, bool on_skip)
        : input_(input)
        , scratch_(scratch)
        , luma_count_(input.luma.size())
        , chroma_count_(std::max<size_t>(input.chroma.size(), 1))
        , on_skip_(on_skip) {
        build();
    }

    [[nodiscard]] size_t group_count() const {
        return group_count_;
    }

    // The error of the units that code no index: they stay unfiltered.
    [[nodiscard]] uint64_t fixed_error() const {
        return fixed_error_;
    }

    // The error of every unit left unfiltered.
    [[nodiscard]] uint64_t unfiltered_error() const {
        uint64_t total = fixed_error_;
        for (size_t g = 0; g < group_count_; ++g) {
            total += luma(g, 0) + chroma(g, 0);
        }
        return total;
    }

    // SVT-AV1's joint_strength_search_dual: a list of `count` pairs, one added at a time,
    // then each replaced in turn four times over. Returns the error of the groups.
    uint64_t search(StrengthList& list, int count) {
        list.count = count;
        uint64_t total = 0;
        for (int i = 0; i < count; ++i) {
            total = add_one(list, i);
        }
        if (count == 1) {
            return total;
        }
        for (int i = 0; i < 4 * count; ++i) {
            std::shift_left(list.luma.begin(), list.luma.begin() + count, 1);
            std::shift_left(list.chroma.begin(), list.chroma.begin() + count, 1);
            total = add_one(list, count - 1);
        }
        return total;
    }

    // The entry of `list` that leaves group `g` the least error; the first of equals.
    [[nodiscard]] int best_entry(StrengthList const& list, size_t g) const {
        int best = 0;
        uint64_t least = unreached_error;
        for (int i = 0; i < list.count; ++i) {
            auto const at = static_cast<size_t>(i);
            uint64_t const error = luma(g, list.luma[at]) + chroma(g, list.chroma[at]);
            if (error < least) {
                least = error;
                best = i;
            }
        }
        return best;
    }

    // The rate of the groups' indexes under `list`.
    [[nodiscard]] int64_t index_rates(StrengthList const& list) const {
        int64_t rate = 0;
        for (size_t g = 0; g < group_count_; ++g) {
            rate += index_rate(list.count, best_entry(list, g));
        }
        return rate;
    }

    // cdef_idx of every unit under `list`: -1 for the units that code none.
    void assign(StrengthList const& list, std::span<int8_t> unit_idx) const {
        for (size_t unit = 0; unit < unit_idx.size(); ++unit) {
            uint32_t const group = scratch_.groups[input_.layout.anchor[unit]];
            unit_idx[unit] =
                group == no_group ? int8_t{-1} : static_cast<int8_t>(best_entry(list, group));
        }
    }

  private:
    static constexpr uint32_t no_group = std::numeric_limits<uint32_t>::max();

    [[nodiscard]] uint64_t luma(size_t group, size_t candidate) const {
        return scratch_.luma[(group * luma_count_) + candidate];
    }

    [[nodiscard]] uint64_t chroma(size_t group, size_t candidate) const {
        return scratch_.chroma[(group * chroma_count_) + candidate];
    }

    // Groups the units by the unit whose index they share, keeps the groups that code an
    // index, and adds each unit's errors to its group: the blocks of class 1 count as
    // filtered only with CDEF on skipped blocks.
    void build() {
        size_t const units = input_.layout.anchor.size();
        size_t const coded_count = input_.chroma.size();
        size_t const class_size = luma_count_ + coded_count;
        scratch_.groups.assign(units, no_group);
        if (!on_skip_) {
            // A group codes an index when any of its units has a block that is not skipped.
            for (size_t unit = 0; unit < units; ++unit) {
                if (input_.layout.has_coded_block[unit] != 0) {
                    scratch_.groups[input_.layout.anchor[unit]] = 0;
                }
            }
        }
        group_count_ = 0;
        for (size_t unit = 0; unit < units; ++unit) {
            if (input_.layout.anchor[unit] != unit) {
                continue;
            }
            if (on_skip_ || scratch_.groups[unit] == 0) {
                scratch_.groups[unit] = static_cast<uint32_t>(group_count_++);
            }
        }
        scratch_.luma.assign(group_count_ * luma_count_, 0);
        scratch_.chroma.assign(group_count_ * chroma_count_, 0);
        fixed_error_ = 0;
        for (size_t unit = 0; unit < units; ++unit) {
            std::span<uint64_t const> const stats =
                input_.stats.subspan(unit * cdef_block_classes * class_size);
            std::span<uint64_t const> const always = stats.first(class_size);
            std::span<uint64_t const> const skipped = stats.subspan(class_size, class_size);
            uint32_t const group = scratch_.groups[input_.layout.anchor[unit]];
            if (group == no_group) {
                fixed_error_ += always[0] + skipped[0];
                if (coded_count != 0) {
                    fixed_error_ += always[luma_count_] + skipped[luma_count_];
                }
                continue;
            }
            for (size_t j = 0; j < luma_count_; ++j) {
                scratch_.luma[(group * luma_count_) + j] += always[j] + skipped[on_skip_ ? j : 0];
            }
            for (size_t k = 0; k < coded_count; ++k) {
                scratch_.chroma[(group * chroma_count_) + k] +=
                    always[luma_count_ + k] + skipped[luma_count_ + (on_skip_ ? k : 0)];
            }
        }
        scratch_.best.resize(group_count_);
        scratch_.totals.resize(luma_count_ * chroma_count_);
    }

    // svt_search_one_dual: the pair that, added to the first `fixed` entries of `list`,
    // leaves the least error, into entry `fixed`. Returns that error.
    uint64_t add_one(StrengthList& list, int fixed) {
        for (size_t g = 0; g < group_count_; ++g) {
            uint64_t least = unreached_error;
            for (int i = 0; i < fixed; ++i) {
                auto const at = static_cast<size_t>(i);
                least = std::min(least, luma(g, list.luma[at]) + chroma(g, list.chroma[at]));
            }
            scratch_.best[g] = least;
        }
        std::ranges::fill(scratch_.totals, uint64_t{0});
        input_.kernels.pair_totals(
            scratch_.luma,
            scratch_.chroma,
            scratch_.best,
            luma_count_,
            chroma_count_,
            scratch_.totals
        );
        auto const least = std::ranges::min_element(scratch_.totals);
        auto const at = static_cast<size_t>(least - scratch_.totals.begin());
        list.luma[static_cast<size_t>(fixed)] = static_cast<uint8_t>(at / chroma_count_);
        list.chroma[static_cast<size_t>(fixed)] = static_cast<uint8_t>(at % chroma_count_);
        return *least;
    }

    CdefDecisionInput const& input_;
    CdefDecisionScratch& scratch_;
    size_t luma_count_;
    size_t chroma_count_;
    bool on_skip_;
    size_t group_count_ = 0;
    uint64_t fixed_error_ = 0;
};

} // namespace

DeblockSearchPlan preset_deblock_plan(FilterSearchFeatures const& features) {
    switch (features.deblock_level) {
    case 0:
        return {};
    case 1:
        // The pictures the others are predicted from are searched; the rest take over.
        if (features.is_intra || features.temporal_layer <= 1) {
            return {.search = true, .from_reference = true, .radius = 1, .row_step = 4};
        }
        return {.search = false, .from_reference = true};
    case 2:
        return {.search = true, .from_reference = true, .radius = 1, .row_step = 4};
    case 3:
        return {
            .search = true,
            .from_reference = true,
            .radius = 1,
            .row_step = 2,
            .split_luma = true,
        };
    default:
        return {
            .search = true,
            .from_reference = true,
            .radius = 2,
            .row_step = 1,
            .split_luma = true,
        };
    }
}

DeblockCandidates deblock_candidates(
    DeblockSearchPlan const& plan,
    std::array<int8_t, 4> const& start,
    int const par_bits
) {
    DeblockCandidates candidates;
    int const radius = plan.radius;
    auto const add_luma = [&](int vertical, int horizontal) {
        if (!deblock_offset_codable(vertical, par_bits)
            || !deblock_offset_codable(horizontal, par_bits)) {
            return;
        }
        std::array<int8_t, 2> const pair{
            static_cast<int8_t>(vertical),
            static_cast<int8_t>(horizontal),
        };
        if (std::ranges::find(candidates.luma, pair) == candidates.luma.end()) {
            candidates.luma.push_back(pair);
        }
    };
    add_luma(start[0], start[1]);
    for (int step = -radius; step <= radius; ++step) {
        add_luma(start[0] + step, start[1] + step);
        if (plan.split_luma) {
            add_luma(start[0] + step, start[1]);
            add_luma(start[0], start[1] + step);
        }
    }
    std::ranges::sort(candidates.luma);
    for (size_t plane = 0; plane < 2; ++plane) {
        for (int step = -radius; step <= radius; ++step) {
            int const offset = start[2 + plane] + step;
            if (deblock_offset_codable(offset, par_bits)) {
                candidates.chroma[plane].push_back(static_cast<int8_t>(offset));
            }
        }
    }
    return candidates;
}

DeblockingParams choose_deblocking(
    DeblockCandidates const& candidates,
    std::span<int64_t const> const stats,
    std::array<int8_t, 4> const& start,
    int64_t const rdmult,
    int const par_bits,
    int const plane_count
) {
    std::span<int64_t const> const luma_stats = stats.subspan(3, candidates.luma.size());
    Scored luma;
    for (size_t i = 0; i < candidates.luma.size(); ++i) {
        int8_t const vertical = candidates.luma[i][0];
        int8_t const horizontal = candidates.luma[i][1];
        int const bits =
            offset_bits(vertical, 0, par_bits) + offset_bits(horizontal, vertical, par_bits);
        keep_better(
            luma,
            {
                .cost = rd_cost(rdmult, Rate::bits(bits), luma_stats[i]),
                .index = i,
                .distance = std::abs(vertical - start[0]) + std::abs(horizontal - start[1]),
            }
        );
    }
    RdCost const luma_off = rd_cost(rdmult, Rate::bits(0), stats[0]);

    // Each chroma plane by itself: its best offset, or unfiltered.
    std::array<Scored, 2> chroma;
    std::array<RdCost, 2> chroma_off{};
    std::array<bool, 2> chroma_on{};
    size_t offset = 3 + candidates.luma.size();
    for (size_t plane = 0; plane < 2; ++plane) {
        std::inplace_vector<int8_t, max_deblock_chroma_candidates> const& list =
            candidates.chroma[plane];
        chroma_off[plane] = rd_cost(rdmult, Rate::bits(0), stats[1 + plane]);
        for (size_t i = 0; i < list.size(); ++i) {
            keep_better(
                chroma[plane],
                {
                    .cost = rd_cost(
                        rdmult,
                        Rate::bits(offset_bits(list[i], 0, par_bits)),
                        stats[offset + i]
                    ),
                    .index = i,
                    .distance = std::abs(list[i] - start[2 + plane]),
                }
            );
        }
        offset += list.size();
        chroma_on[plane] =
            plane_count > 1 && !list.empty() && chroma[plane].cost <= chroma_off[plane];
    }

    // Chroma can be filtered only with luma: luma goes off if that is cheaper in all.
    RdCost with_luma = luma.cost;
    RdCost without_luma = luma_off;
    if (plane_count > 1) {
        // AV2 5.18.5.2 codes both chroma apply flags whenever either
        // luma direction is on, even if neither chroma plane is filtered.
        with_luma += rd_cost(rdmult, Rate::bits(2), 0);
        for (size_t plane = 0; plane < 2; ++plane) {
            with_luma += chroma_on[plane] ? chroma[plane].cost : chroma_off[plane];
            without_luma += chroma_off[plane];
        }
    }
    DeblockingParams params;
    if (without_luma < with_luma) {
        return params;
    }
    params.apply = {true, true, chroma_on[0], chroma_on[1]};
    params.delta_q[0] = candidates.luma[luma.index][0];
    params.delta_q[1] = candidates.luma[luma.index][1];
    for (size_t plane = 0; plane < 2; ++plane) {
        if (chroma_on[plane]) {
            params.delta_q[2 + plane] = candidates.chroma[plane][chroma[plane].index];
        }
    }
    return params;
}

CdefSearchPlan preset_cdef_plan(FilterSearchFeatures const& features) {
    CdefSearchPlan plan;
    switch (features.cdef_level) {
    case 0:
        return plan;
    case 1:
        plan.search = true;
        add_pairs(plan.luma, {0, 2, 5}, {0, 1});
        plan.chroma = {
            {.primary = 0, .secondary = 0},
            {.primary = 2, .secondary = 0},
            {.primary = 4, .secondary = 1},
        };
        plan.block_step = 2;
        plan.max_strengths = 4;
        return plan;
    case 2:
    case 3:
        plan.search = true;
        add_pairs(plan.luma, {0, 1, 3, 6, 10}, {0, 1, 2});
        add_pairs(plan.chroma, {0, 2, 4, 8}, {0, 1});
        plan.block_step = features.cdef_level == 2 ? 2 : 1;
        plan.max_strengths = 4;
        return plan;
    case 4:
        plan.search = true;
        add_pairs(plan.luma, {0, 1, 2, 3, 4, 6, 8, 11, 15}, {0, 1, 2, 4});
        add_pairs(plan.chroma, {0, 1, 2, 4, 6, 9, 13}, {0, 1, 2, 4});
        return plan;
    default:
        plan.search = true;
        for (uint8_t primary = 0; primary < 16; ++primary) {
            for (uint8_t const secondary : secondary_strengths) {
                plan.luma.push_back({.primary = primary, .secondary = secondary});
                plan.chroma.push_back({.primary = primary, .secondary = secondary});
            }
        }
        return plan;
    }
}

int cdef_damping_of(int const qindex, BitDepth const depth) {
    // The index a stream of 8 bits would have: each two bits of depth add 2 * 24 to it.
    int const eight_bit = std::clamp(qindex - (max_qindex(depth) - max_qindex_8bit), 0, 255);
    return std::min(3 + (eight_bit / 64), 6);
}

std::optional<CdefParams> choose_cdef(
    CdefDecisionInput const& input,
    CdefDecisionScratch& scratch,
    std::span<int8_t> const unit_idx
) {
    bool const chroma = !input.chroma.empty();

    struct Best {
        RdCost cost = infeasible_cost;
        bool on_skip = true;
        StrengthList list;
    };

    Best best;
    RdCost off_cost = infeasible_cost;
    for (bool const on_skip : {true, false}) {
        if (!on_skip && !input.on_skip_adaptive) {
            break;
        }
        ListSearch search(input, scratch, on_skip);
        if (on_skip) {
            // cdef_frame_enable 0 costs its one bit.
            off_cost = rd_cost(
                input.rdmult,
                Rate::bits(1),
                pixel_distortion(static_cast<int64_t>(search.unfiltered_error()))
            );
        }
        if (search.group_count() == 0) {
            continue;
        }
        for (int count = 1; count <= input.max_strengths; ++count) {
            StrengthList list;
            uint64_t const error = search.search(list, count) + search.fixed_error();
            // cdef_frame_enable, cdef_damping_minus_3, cdef_strengths_minus_1 and the
            // strengths.
            int bits = 1 + 2 + 3 + (input.on_skip_adaptive ? 1 : 0);
            for (int i = 0; i < count; ++i) {
                auto const at = static_cast<size_t>(i);
                bits += strength_bits(input.luma[list.luma[at]]);
                if (chroma) {
                    bits += strength_bits(input.chroma[list.chroma[at]]);
                }
            }
            int64_t const rate = (int64_t{bits} * rate_per_bit) + search.index_rates(list);
            RdCost const cost = rd_cost(
                input.rdmult,
                Rate{.value = static_cast<int32_t>(std::min<int64_t>(rate, max_rate))},
                pixel_distortion(static_cast<int64_t>(error))
            );
            if (cost < best.cost) {
                best = {.cost = cost, .on_skip = on_skip, .list = list};
            }
        }
    }
    if (off_cost <= best.cost) {
        std::ranges::fill(unit_idx, int8_t{-1});
        return std::nullopt;
    }
    ListSearch const search(input, scratch, best.on_skip);
    search.assign(best.list, unit_idx);
    CdefParams params;
    params.damping = static_cast<uint8_t>(input.damping);
    params.strength_count = static_cast<uint8_t>(best.list.count);
    params.on_skip_txfm = best.on_skip;
    for (int i = 0; i < best.list.count; ++i) {
        auto const at = static_cast<size_t>(i);
        CdefStrengthPair const& luma = input.luma[best.list.luma[at]];
        params.luma[at] = {.primary = luma.primary, .secondary = luma.secondary};
        if (chroma) {
            CdefStrengthPair const& pair = input.chroma[best.list.chroma[at]];
            params.chroma[at] = {.primary = pair.primary, .secondary = pair.secondary};
        }
    }
    return params;
}

} // namespace nyav2
