#include "Quant/tcq_search.hpp"

#include "Entropy/coeff_writer.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/txb_context.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

// Shifts and masks below work on non-negative values: positions, levels, rates and bit counts.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

// The all-zero view (views 0 to 7 are per state).
constexpr uint8_t zero_view = tcq_search_states;

[[nodiscard]] size_t slot(int const i) {
    return static_cast<size_t>(i);
}

[[nodiscard]] size_t padded_at(int const pos, int const bwl) {
    return static_cast<size_t>(padded_idx(pos, bwl));
}

[[nodiscard]] int diagonal_of(int const pos, int const bwl) {
    int const row = pos >> bwl;
    return row + (pos - (row << bwl));
}

// Scan index range of each anti-diagonal of a 2D scan.
struct Diagonals {
    std::array<int16_t, 64> start{};
    int count = 0;
};

[[nodiscard]] Diagonals diagonals(CoeffRateContext const& ctx) {
    Diagonals d;
    std::span<int16_t const> const scan = ctx.scan.scan;
    int previous = -1;
    for (int c = 0; c < ctx.seg_eob; ++c) {
        int const diag = diagonal_of(scan[slot(c)], ctx.bwl);
        if (diag != previous) {
            // The 2D scan walks the anti-diagonals in order (scan.cpp `Diagonal`).
            NY_ASSERT(diag == previous + 1);
            d.start[slot(diag)] = static_cast<int16_t>(c);
            previous = diag;
        }
    }
    d.count = previous + 1;
    d.start[slot(d.count)] = static_cast<int16_t>(ctx.seg_eob);
    return d;
}

// One survivor of the trellis.
struct Node {
    int64_t cost = tcq_search_no_cost;
    int32_t rate = 0;
    int32_t hr_level_avg = 0;
    uint8_t view = zero_view;
};

using Nodes = std::array<Node, tcq_search_states>;

// The candidates of one quantizer under one view's contexts: the rate of each without its
// escape and, where there is no escape, the cost it adds.
struct ViewRates {
    std::array<int32_t, tcq_search_candidates> rate;
    std::array<int64_t, tcq_search_candidates> cost;
};

// Written in place: a returned copy would be read back with wider loads than the stores that
// built it, which the store buffer cannot forward.
void fill_view_rates(
    ViewRates& vr,
    LevelRates const& lr,
    TcqCoefficient const& k,
    int const q,
    int64_t const rdmult
) {
    for (int i = 0; std::cmp_less(i, k.count[slot(q)]); ++i) {
        int32_t rate = lr.coded_rate(k.coded[slot(i)][slot(q)], q).value;
        if (k.level[slot(i)][slot(q)] != 0) {
            rate += k.sign;
        }
        vr.rate[slot(i)] = rate;
        vr.cost[slot(i)] = k.delta[slot(i)][slot(q)] + rate_cost(rdmult, rate);
    }
}

class Search {
  public:
    Search(TcqSearchArgs const& args, TcqTrellis& trellis, TcqScratch& scratch)
        : args_(args)
        , ctx_(*args.rate)
        , trellis_(trellis)
        , scratch_(scratch)
        , extent_(levels_extent(ctx_))
        , diagonals_(diagonals(ctx_)) {}

    Search(Search const&) = delete;
    Search& operator=(Search const&) = delete;

    // The views are zero between searches (TcqScratch): clear the bytes below `written_`,
    // past which this search wrote only zeros (the copies of the diagonal above the first
    // rebuilt one copy zeros). A block with few coded positions clears few.
    ~Search() {
        for (auto& generation : scratch_.views) {
            for (auto& view : generation) {
                std::fill_n(view.begin(), written_, uint8_t{0});
            }
        }
    }

    TcqSearchResult run() {
        std::span<int16_t const> const scan = ctx_.scan.scan;
        int const end = static_cast<int>(args_.coeffs.size());
        int diagonal = end > 0 ? diagonal_of(scan[slot(end - 1)], ctx_.bwl) : 0;
        // Two generations of nodes, swapped instead of copied.
        std::array<Nodes, 2> nodes{};
        size_t now = 0;
        for (int c = end - 1; c >= 0; --c) {
            TcqCoefficient const& k = args_.coeffs[slot(c)];
            int const diag = diagonal_of(k.pos, ctx_.bwl);
            if (diag != diagonal) {
                rebuild_views(nodes[now], diagonal, end);
                diagonal = diag;
            }
            Nodes& next = nodes[1 - now];
            next.fill(Node{});
            step(nodes[now], next, c, k);
            now = 1 - now;
        }
        Nodes const& cur = nodes[now];
        TcqSearchResult result;
        for (int s = 0; s < tcq_search_states; ++s) {
            result.cost[slot(s)] = cur[slot(s)].cost;
            if (cur[slot(s)].cost != tcq_search_no_cost
                && (result.best_state < 0
                    || cur[slot(s)].cost < cur[slot(result.best_state)].cost)) {
                result.best_state = s;
            }
        }
        if (result.best_state >= 0) {
            result.rate = cur[slot(result.best_state)].rate;
        }
        return result;
    }

  private:
    [[nodiscard]] std::span<uint8_t const> view(uint8_t const v) const {
        if (v == zero_view) {
            return std::span{scratch_.zero_view}.first(extent_);
        }
        return std::span{scratch_.views[slot(generation_)][slot(v)]}.first(extent_);
    }

    void relax(
        Node& node,
        Node const& candidate,
        int const c,
        int const to,
        int32_t const level,
        int const from
    ) {
        if (candidate.cost < node.cost) {
            node = candidate;
            trellis_.level[slot(c)][slot(to)] = level;
            trellis_.from[slot(c)][slot(to)] =
                from < 0 ? tcq_path_start : static_cast<uint8_t>(from);
        }
    }

    void step(Nodes const& cur, Nodes& next, int const c, TcqCoefficient const& k) {
        int64_t const rdmult = args_.rdmult;
        // The rows of a view, and the rates of a view and quantizer, which depend on the state
        // only through the escape predictor: computed once for the states that share them.
        // Filled before use (`have_rows`, `have_rates`); zeroing them, as the hardened build
        // does with locals, would cost more than the step.
        // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<LevelRates, tcq_search_states + 1> rows;
        [[gnu::uninitialized]] std::
            array<ViewRates, static_cast<size_t>(2 * (tcq_search_states + 1))> rates;
        // NOLINTEND(cppcoreguidelines-pro-type-member-init)
        uint32_t have_rows = 0;
        uint32_t have_rates = 0;
        for (int s = 0; s < tcq_search_states; ++s) {
            Node const& node = cur[slot(s)];
            if (node.cost == tcq_search_no_cost) {
                continue;
            }
            int const q = (s >> 1) & 1;
            unsigned const key = (2U * node.view) + static_cast<unsigned>(q);
            ViewRates& vr = rates[key];
            if ((have_rates & (1U << key)) == 0) {
                LevelRates& lr = rows[node.view];
                if ((have_rows & (1U << node.view)) == 0) {
                    lr = level_rates(
                        ctx_,
                        view(node.view),
                        {.scan_idx = c, .is_last = false},
                        k.pos
                    );
                    have_rows |= 1U << node.view;
                }
                fill_view_rates(vr, lr, k, q, rdmult);
                have_rates |= 1U << key;
            }
            for (int i = 0; std::cmp_less(i, k.count[slot(q)]); ++i) {
                int32_t const level = k.level[slot(i)][slot(q)];
                int32_t rate = vr.rate[slot(i)];
                int64_t added = vr.cost[slot(i)];
                int hr = node.hr_level_avg;
                if (int const escape = k.escape[slot(i)][slot(q)]; escape >= 0) {
                    rate += escape_rate(escape, hr).value;
                    hr = (escape + hr) >> 1;
                    added = k.delta[slot(i)][slot(q)] + rate_cost(rdmult, rate);
                }
                Node const candidate{
                    .cost = node.cost + added,
                    .rate = node.rate + rate,
                    .hr_level_avg = hr,
                    .view = node.view,
                };
                int const to = next_tcq_state(s, level);
                relax(next[slot(to)], candidate, c, to, level, s);
            }
        }
        if (k.start_count == 0) {
            return;
        }
        // A path whose last coefficient is this one starts in state 0 (quantizer 0).
        if (c > 1) {
            int64_t worst = std::numeric_limits<int64_t>::min();
            for (Node const& node : next) {
                worst = std::max(worst, node.cost);
            }
            if (k.start_bound >= worst) {
                return;
            }
        }
        for (int i = 0; std::cmp_less(i, k.start_count); ++i) {
            int32_t const level = k.start_level[slot(i)];
            Node const candidate{
                .cost = k.start_cost[slot(i)],
                .rate = k.start_rate[slot(i)],
                .hr_level_avg = k.start_hr[slot(i)],
                .view = zero_view,
            };
            int const to = next_tcq_state(0, level);
            relax(next[slot(to)], candidate, c, to, level, -1);
        }
    }

    // After anti-diagonal `d` (scan indices from `start` up, those below `end` searched): each
    // surviving state gets a buffer with its path's levels on `d` and `d + 1`, which is what
    // the contexts of anti-diagonal `d - 1` read.
    void rebuild_views(Nodes& cur, int const d, int const end) {
        std::span<int16_t const> const scan = ctx_.scan.scan;
        int const start = diagonals_.start[slot(d)];
        int const stop = std::min<int>(diagonals_.start[slot(d + 1)], end);
        int const above_start = diagonals_.start[slot(std::min(d + 1, diagonals_.count))];
        int const above_stop = diagonals_.start[slot(std::min(d + 2, diagonals_.count))];
        int const fresh = 1 - generation_;
        int best = -1;
        if (!args_.exact_contexts) {
            for (int s = 0; s < tcq_search_states; ++s) {
                if (cur[slot(s)].cost != tcq_search_no_cost
                    && (best < 0 || cur[slot(s)].cost < cur[slot(best)].cost)) {
                    best = s;
                }
            }
        }
        for (int s = 0; s < tcq_search_states; ++s) {
            Node const& node = cur[slot(s)];
            if (node.cost == tcq_search_no_cost || (best >= 0 && s != best)) {
                continue;
            }
            std::span<uint8_t> const target =
                std::span{scratch_.views[slot(fresh)][slot(s)]}.first(extent_);
            std::span<uint8_t const> const origin = view(node.view);
            for (int k = above_start; k < above_stop; ++k) {
                size_t const i = padded_at(scan[slot(k)], ctx_.bwl);
                target[i] = origin[i];
            }
            int state = s;
            int k = start;
            for (; k < stop; ++k) {
                int const pos = scan[slot(k)];
                size_t const i = padded_at(pos, ctx_.bwl);
                target[i] = coded_level(trellis_.level[slot(k)][slot(state)], pos, ctx_);
                written_ = std::max(written_, i + 1);
                uint8_t const from = trellis_.from[slot(k)][slot(state)];
                if (from == tcq_path_start) {
                    ++k;
                    break;
                }
                state = from;
            }
            for (; k < diagonals_.start[slot(d + 1)]; ++k) {
                target[padded_at(scan[slot(k)], ctx_.bwl)] = 0;
            }
        }
        for (int s = 0; s < tcq_search_states; ++s) {
            if (cur[slot(s)].cost != tcq_search_no_cost) {
                cur[slot(s)].view = static_cast<uint8_t>(best >= 0 ? best : s);
            }
        }
        generation_ = fresh;
    }

    TcqSearchArgs const& args_;
    CoeffRateContext const& ctx_;
    TcqTrellis& trellis_;
    TcqScratch& scratch_;
    size_t extent_;
    Diagonals diagonals_;
    int generation_ = 0;
    size_t written_ = 0; // bytes at the start of a view where a level may have been written
};

} // namespace

TcqSearchResult tcq_search(TcqSearchArgs const& args, TcqTrellis& trellis, TcqScratch& scratch) {
    Search search(args, trellis, scratch);
    return search.run();
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
