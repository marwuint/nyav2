#include "Codec/ccso_search.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/bit_math.hpp"
#include "Common/order_hint.hpp"
#include "Filter/ccso_frame.hpp"

#include <algorithm>
#include <bit>
#include <span>

namespace nyav2 {

namespace {

// AV2 spec 5.18.7.12 and 7.19.1. Store the finest band and all three edge scores.
// Adjacent bands and the upper two edge scores can be merged without visiting samples again.
[[nodiscard]] int score(int diff, int threshold) {
    return static_cast<int>(diff >= -threshold) + static_cast<int>(diff > threshold);
}

struct CcsoBounds {
    int begin;
    int end;
};

[[nodiscard]] CcsoBounds limits(std::span<int const> edges, int start, bool independent) {
    if (!independent) {
        return {.begin = 0, .end = edges.back() - 1};
    }
    auto const next = std::ranges::upper_bound(edges, start);
    return {.begin = *(next - 1), .end = *next - 1};
}

struct CcsoBlock {
    ConstPlaneView luma;
    ConstPlaneView input;
    ConstPlaneView source;
    int sx{};
    int sy{};
    int depth{};
    CcsoBounds x{};
    CcsoBounds y{};
    CcsoBounds cols{};
    CcsoBounds rows{};
};

void gather(CcsoSearch::Plane& plane, size_t unit, CcsoBlock const& block) {
    auto const& [luma, input, source, sx, sy, depth, x, y, cols, rows] = block;
    auto tables = std::span(plane.histograms)
                      .subspan(unit * plane.classifiers.size(), plane.classifiers.size());
    std::ranges::fill(tables, CcsoHistogram{});
    for (int j = y.begin; j < y.end; j += pow2(sy)) {
        auto const src = source.row(asr(j, sy));
        auto const dst = input.row(asr(j, sy));
        auto const line = luma.row(j);
        for (int i = x.begin; i < x.end; i += pow2(sx)) {
            auto const col = static_cast<size_t>(asr(i, sx));
            int const diff = src[col] - dst[col];
            int const c = line[static_cast<size_t>(i)];
            auto const add = [&](size_t table, int bin) {
                CcsoBin& b = tables[table][static_cast<size_t>(bin)];
                ++b.count;
                b.difference += diff;
            };
            add(0, asr(c, depth - 6));
            auto const neighbour = [&](int dx, int dy) {
                return luma.row(
                           std::clamp(j + dy, rows.begin, rows.end)
                       )[static_cast<size_t>(std::clamp(i + dx, cols.begin, cols.end))]
                       - c;
            };
            for (size_t t = 1; t < tables.size(); ++t) {
                auto const& p = plane.classifiers[t];
                auto const [dy, dx] = ccso_pos[p.ext_filter];
                int const q = ccso_quant_sz[p.scale_idx][p.quant_idx];
                int const edge = (3 * score(neighbour(dx, dy), q)) + score(neighbour(-dx, -dy), q);
                add(t, (edge * 8) + asr(c, depth - 3));
            }
        }
    }
}

struct CcsoSum {
    int64_t count = 0;
    int64_t difference = 0;

    // Change in SSE before clipping to the sample range.
    [[nodiscard]] int64_t delta(int offset) const {
        return ((count * offset) - (2 * difference)) * offset;
    }
};

[[nodiscard]] int offset_at(CcsoPlaneParams const& p, size_t i) {
    return ccso_offset_table[p.offset_idx[i]] * (1 + p.scale_idx);
}

[[nodiscard]] int64_t fit(CcsoPlaneParams& p, std::span<CcsoSum const> sums, int64_t lambda) {
    int64_t rate = 0;
    for (size_t i = 0; i < sums.size(); ++i) {
        int64_t best = lambda;
        p.offset_idx[i] = 0;
        for (uint8_t k = 1; k < ccso_offset_idx_count; ++k) {
            int const offset = ccso_offset_table[k] * (1 + p.scale_idx);
            int64_t const cost = sums[i].delta(offset) + (lambda * std::min(7, k + 1));
            if (cost < best) {
                best = cost;
                p.offset_idx[i] = k;
            }
        }
        rate += std::min(7, p.offset_idx[i] + 1);
    }
    return rate;
}

[[nodiscard]] size_t fold(
    CcsoSearch& search,
    CcsoSearch::Plane const& plane,
    size_t index,
    CcsoPlaneParams const& p
) {
    int const bands = pow2(p.max_band_log2);
    int const intervals = p.bo_only ? 1 : 3 - static_cast<int>(p.edge_clf);
    int const full = p.bo_only ? 64 : 8;
    for (size_t u = 0; u < search.folded.size(); ++u) {
        auto const& from = plane.histograms[(u * plane.classifiers.size()) + index];
        auto& to = search.folded[u];
        to.fill({});
        for (int edge = 0; edge < (p.bo_only ? 1 : 9); ++edge) {
            int const group =
                (std::min(edge / 3, intervals - 1) * intervals) + std::min(edge % 3, intervals - 1);
            for (int b = 0; b < full; ++b) {
                auto& dest = to[area(group, bands) + static_cast<size_t>(b * bands / full)];
                auto const& src = from[area(edge, full) + static_cast<size_t>(b)];
                dest.count += src.count;
                dest.difference += src.difference;
            }
        }
    }
    return area(intervals, intervals * bands);
}

struct CcsoChoice {
    int64_t cost = 0;
    std::optional<CcsoPlaneParams> params;
    CcsoReuse reuse;
};

// Alternate a table fitted on the enabled units and the unit switches. Charge a bit
// per coded switch. A reused table has only the reference index and new switches.
struct CcsoPlaneDecision {
    CcsoSearch& search;
    CcsoSearch::Plane const& plane;
    int64_t lambda;
    int refs;
    CcsoChoice& best;
    std::vector<uint8_t>& flags;

    void evaluate(size_t index, CcsoPlaneParams p, CcsoReuse reuse = {}) const;
};

void CcsoPlaneDecision::evaluate(size_t index, CcsoPlaneParams p, CcsoReuse reuse) const {
    size_t const count = fold(search, plane, index, p);
    std::ranges::fill(search.enabled, uint8_t{1});
    for (int iteration = 0; iteration < 3; ++iteration) {
        int64_t bits = static_cast<int64_t>(flags.size()) + (refs > 0 ? 2 : 0);
        if (reuse.params) {
            bits += std::bit_width(static_cast<unsigned>(refs - 1));
        } else {
            std::array<CcsoSum, ccso_max_offsets> sums{};
            for (size_t u = 0; u < flags.size(); ++u) {
                if (search.enabled[u] == 0) {
                    continue;
                }
                for (size_t i = 0; i < count; ++i) {
                    sums[i].count += search.folded[u][i].count;
                    sums[i].difference += search.folded[u][i].difference;
                }
            }
            bits += (p.bo_only ? 6 : 11) + fit(p, std::span(sums).first(count), lambda);
        }
        int64_t cost = lambda * bits;
        bool changed = false;
        for (size_t u = 0; u < flags.size(); ++u) {
            int64_t delta = 0;
            for (size_t i = 0; i < count; ++i) {
                auto const& bin = search.folded[u][i];
                delta += CcsoSum{.count = bin.count, .difference = bin.difference}.delta(
                    offset_at(p, i)
                );
            }
            uint8_t const on = delta < 0 ? 1 : 0;
            changed |= search.enabled[u] != on;
            search.enabled[u] = on;
            cost += std::min<int64_t>(0, delta);
        }
        if (cost < best.cost) {
            best = {.cost = cost, .params = p, .reuse = reuse};
            flags = search.enabled;
        }
        if (!changed || reuse.params) {
            break;
        }
    }
}

[[nodiscard]] CcsoChoice choose_plane(
    CcsoSearch& search,
    PictureControl const& picture,
    size_t plane,
    std::vector<uint8_t>& flags,
    int64_t lambda
) {
    auto const& data = search.planes[plane];
    auto const& classifiers = data.classifiers;
    int const refs = picture.frame.derived.num_total_refs;
    CcsoChoice best;
    CcsoPlaneDecision const decision{
        .search = search,
        .plane = data,
        .lambda = lambda,
        .refs = refs,
        .best = best,
        .flags = flags,
    };
    if (data.reference) {
        uint8_t const ref = *data.reference;
        auto const& saved = data.saved;
        decision.evaluate(
            saved.bo_only ? 0 : classifiers.size() - 1,
            saved,
            {.params = true, .ref = ref}
        );
    }
    // Start with coarse bands and unbanded edges. Split the bands only while the
    // preceding stage reduced the best cost.
    for (uint8_t stage = 0; stage <= 4; ++stage) {
        int64_t const before = best.cost;
        for (uint8_t scale = 0; scale < 4; ++scale) {
            CcsoPlaneParams const band{
                .bo_only = true,
                .scale_idx = scale,
                .max_band_log2 = static_cast<uint8_t>(stage + 2),
            };
            decision.evaluate(0, band);
        }
        if (stage <= 3) {
            for (size_t i = 1; i < classifiers.size(); ++i) {
                CcsoPlaneParams p = classifiers[i];
                p.max_band_log2 = stage;
                decision.evaluate(i, p);
                if (ccso_quant_sz[p.scale_idx][p.quant_idx] != 0) {
                    p.edge_clf = true;
                    decision.evaluate(i, p);
                }
            }
        }
        if (best.cost == before) {
            break;
        }
    }
    return best;
}

} // namespace

void prepare_ccso_search(SequenceControl const& sequence, PictureControl& picture, uint8_t level) {
    auto& state = picture.coding->filters;
    auto& search = state.ccso_search;
    search.level = level;
    if (level == 0) {
        return;
    }
    auto const& derived = picture.frame.derived;
    for (size_t i = 0; i < derived.num_total_refs; ++i) {
        auto& slots = picture.frame.context.slots;
        auto const& ref = slots[derived.ref_frame_idx[i]];
        if (!ref) {
            std::unreachable();
        }
        auto const counter = ref->counter;
        for (auto& slot : slots) {
            if (slot && slot->counter == counter) {
                slot->ccso = picture.references[i]->saved_ccso;
            }
        }
    }
    for (size_t p = 0; p < search.planes.size(); ++p) {
        auto& plane = search.planes[p];
        plane.classifiers.clear();
        plane.reference.reset();
        auto const units = state.params.ccso_blk[p].size();
        if (units == 0) {
            continue;
        }
        plane.classifiers.push_back({.bo_only = true});
        constexpr std::array<uint8_t, 4> supports{0, 2, 4, 7};
        for (uint8_t d = 0; d < supports[level]; ++d) {
            bool const high = sequence.bit_depth == BitDepth::Ten;
            plane.classifiers.push_back(
                {.scale_idx = 0, .quant_idx = static_cast<uint8_t>(high ? 0 : 1), .ext_filter = d}
            );
            if (level >= 2) {
                plane.classifiers.push_back({.scale_idx = 1, .quant_idx = 1, .ext_filter = d});
            }
            if (level >= 3) {
                plane.classifiers.push_back({.scale_idx = 2, .quant_idx = 1, .ext_filter = d});
            }
        }
        // Prefer the closest preceding picture in display order, then any available reference.
        for (uint8_t i = 0; i < derived.num_total_refs; ++i) {
            auto const& prior = picture.references[i]->saved_ccso[p];
            if (derived.order_hints[i] == restricted_order_hint || !prior) {
                continue;
            }
            if (!plane.reference || int{i} == int{derived.closest_past}) {
                plane.reference = i;
                plane.saved = *prior;
            }
        }
        if (plane.reference) {
            auto const& saved = plane.saved;
            if (!saved.bo_only) {
                plane.classifiers.push_back({
                    .scale_idx = saved.scale_idx,
                    .quant_idx = saved.quant_idx,
                    .ext_filter = saved.ext_filter,
                });
            }
        }
        plane.histograms.resize(units * plane.classifiers.size());
        search.folded.resize(units);
        search.enabled.resize(units);
    }
}

void CcsoSearch::measure(SequenceControl const& sequence, PictureControl const& picture, int row) {
    auto const& state = picture.coding->filters;
    int const size = pow2(state.params.ccso_unit_log2);
    ConstPlaneView const luma = picture.reconstruction->coded_plane(0);
    int const across = (luma.width + size - 1) / size;
    int const top = row * size;
    if (top >= luma.height) {
        return;
    }
    bool const independent = sequence.filters.independent_tiles;
    for (int col = 0; col < across; ++col) {
        int const left = col * size;
        for (int p = 0; p < picture.source.plane_count(); ++p) {
            auto& plane = planes[static_cast<size_t>(p)];
            if (!plane.classifiers.empty()) {
                gather(
                    plane,
                    area(row, across) + static_cast<size_t>(col),
                    {
                        .luma = luma,
                        .input = state.cdef_frame.coded_plane(p),
                        .source = picture.source.coded_plane(p),
                        .sx = p == 0 ? 0 : subsampling_x(sequence.format),
                        .sy = p == 0 ? 0 : subsampling_y(sequence.format),
                        .depth = bit_count(sequence.bit_depth),
                        .x = {.begin = left, .end = std::min(luma.width, left + size)},
                        .y = {.begin = top, .end = std::min(luma.height, top + size)},
                        .cols = limits(state.tiles.luma_col_edges, left, independent),
                        .rows = limits(state.tiles.luma_row_edges, top, independent),
                    }
                );
            }
        }
    }
}

void CcsoSearch::decide(SequenceControl const& sequence, PictureControl& picture) {
    auto& params = picture.coding->filters.params;
    if (level != 0) {
        CcsoParams selected;
        int64_t const lambda =
            std::max<int64_t>(1, picture.rdmult / (int64_t{16} * pow2(rd_dist_shift)));
        int64_t cost = lambda * plane_count(sequence.format);
        for (size_t p = 0; p < planes.size(); ++p) {
            if (!planes[p].classifiers.empty()) {
                auto const choice = choose_plane(*this, picture, p, params.ccso_blk[p], lambda);
                selected.planes[p] = choice.params;
                selected.reuse[p] = choice.reuse;
                cost += choice.cost;
            }
        }
        params.ccso = cost < 0 ? std::optional(selected) : std::nullopt;
    }
    if (picture.reference) {
        picture.reference->saved_ccso = params.ccso ? params.ccso->planes : CcsoParams{}.planes;
    }
}

} // namespace nyav2
