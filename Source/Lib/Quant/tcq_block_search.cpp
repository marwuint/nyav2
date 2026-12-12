#include "Quant/tcq_block_search.hpp"

#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Quant/quantize.hpp"
#include "Quant/tcq_block_common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

// Shifts and masks below work on non-negative values: coordinates, levels, rates and costs.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

using namespace tcq_block;

// Cost units. One unit is `step_ac^2 * 2^(shift - 17)` of `rd_cost`, which is 2^-shift of a
// squared 1/256 of a half step of the AC quantizer. `shift` is the smallest from `min_shift`
// at which one bit costs at most 256 units, which keeps every table rate below 2^15 units
// and, while bits are not cheaper than 1/32 of a squared half step, a bit above 128 units.
constexpr int min_shift = 4;
constexpr int max_shift = 22;

// The units of a block: `TcqBlockSetup::lambda`, `multiplier` and `down`.
void set_units(int64_t const rdmult, int32_t const step_ac, TcqBlockSetup& setup) {
    uint64_t const step = static_cast<uint64_t>(std::max(step_ac, 1));
    uint64_t const w2 = step * step;
    auto const mult = static_cast<uint64_t>(rdmult);
    int shift = min_shift;
    // rd_cost: a rate costs rate * rdmult / 512, a squared error 128. In units a bit costs
    // rdmult * 2^(17 - shift) / step^2, and a squared error 2^(24 - shift) / step^2.
    while (shift < max_shift && (mult << 17U) > ((256U * w2) << static_cast<unsigned>(shift))) {
        ++shift;
    }
    uint64_t const lambda = ((mult << static_cast<unsigned>(23 - shift)) + (w2 >> 1U)) / w2;
    // 2^scale / step^2 with as many bits as 32 hold (at least 22 for the largest steps).
    int const scale = std::min(30 + std::bit_width(w2), 63);
    setup.lambda = static_cast<int32_t>(std::min<uint64_t>(lambda, 32767));
    setup.multiplier = static_cast<uint32_t>((uint64_t{1} << static_cast<unsigned>(scale)) / w2);
    setup.down = scale - 24 + shift;
}

// A table rate (at most 15 bits: rate_estimator.hpp) in units, rounded: what `pmulhrsw`
// computes.
[[nodiscard]] constexpr uint32_t scaled_rate(int32_t const lambda, uint16_t const rate) {
    return static_cast<uint32_t>(((int32_t{rate} * lambda) + (1 << 14)) >> 15);
}

// Any rate in units, rounded.
[[nodiscard]] constexpr int64_t scaled_rate_wide(int32_t const lambda, int32_t const rate) {
    return ((int64_t{rate} * lambda) + (1 << 14)) >> 15;
}

// The raster place of a scan index.
struct Place {
    int pos = 0;
    int row = 0;
    int diagonal = 0;
};

[[nodiscard]] Place place_of(CoeffRateContext const& ctx, int const c) {
    int const pos = ctx.scan.scan[idx(c)];
    int const row = pos >> ctx.bwl;
    return {.pos = pos, .row = row, .diagonal = row + (pos - (row << ctx.bwl))};
}

// The four candidate levels of a scaled value, in the candidate order: the nearest even and
// the nearest odd level of each quantizer.
[[nodiscard]] constexpr std::array<int32_t, 4> candidate_levels(uint32_t const u) {
    return {
        std::min(static_cast<int32_t>(((u + 512U) >> 10U) << 1U), largest_level[0]),
        std::min(static_cast<int32_t>(((u + 768U) >> 10U) << 1U), largest_level[1]),
        std::min(static_cast<int32_t>(((u >> 10U) << 1U) + 1U), largest_level[2]),
        std::min(static_cast<int32_t>((((u + 256U) >> 10U) << 1U) + 1U), largest_level[3]),
    };
}

[[nodiscard]] uint32_t scaled_at(TcqBlockArgs const& args, int const pos) {
    return static_cast<uint32_t>(std::min<int64_t>(args.scaled[idx(pos)], max_scaled));
}

// What does not depend on the block's coefficients.
void set_up(TcqBlockArgs const& args, TcqBlockSetup& setup) {
    CoeffRateContext const& ctx = *args.rate;
    set_units(args.rdmult, args.dequant[1], setup);
    setup.dc_sign = args.end > 0 ? sign_rate(ctx, 0, args.coeff[0] < 0, false).value : 0;
    // A coefficient at scan index end - 1 lies on anti-diagonal d, and no searched coefficient
    // on a later one: rows up to d. A view has the two more a context reads below them.
    int const last_diagonal = args.end > 0 ? place_of(ctx, args.end - 1).diagonal : 0;
    int const rows = std::min(ctx.height, last_diagonal + 1);
    setup.extent = args.end > 0 ? ((rows << ctx.bwl) + 15) & ~15 : 0;
    setup.rows = (rows + 2 + 3) & ~3;
}

// The reconstruction errors of a coefficient as `rd_cost` squares them: of its four candidates
// and, last, of zero.
[[nodiscard]] std::array<uint32_t, 5> errors_of(
    TcqBlockArgs const& args,
    int const pos,
    std::array<int32_t, 4> const& candidates
) {
    int32_t const value = args.coeff[idx(pos)];
    bool const negative = value < 0;
    uint32_t const magnitude =
        negative ? 0U - static_cast<uint32_t>(value) : static_cast<uint32_t>(value);
    auto const step = static_cast<uint32_t>(
        args.step.empty() ? args.dequant[pos == 0 ? 0 : 1] : args.step[idx(pos)]
    );
    // The decoder's reconstruction (`dequantize_coefficient`, AV2 spec 7.14.4).
    auto const down = static_cast<unsigned>(quant_table_bits + args.log_scale + 1);
    uint32_t const limit = 1U << static_cast<unsigned>(7 + bit_count(args.depth));
    uint32_t const top = negative ? limit : limit - 1;
    auto const scale = static_cast<unsigned>(args.log_scale);
    std::array<uint32_t, 5> error{};
    for (size_t i = 0; i < 4; ++i) {
        // Odd slots of the candidate order are quantizer 1, which sits a half step lower.
        uint32_t const index =
            (2U * static_cast<uint32_t>(candidates[i])) - static_cast<uint32_t>(i & 1U);
        uint32_t const masked = (index * step) & product_mask;
        uint32_t const reconstruction =
            std::min((masked + (1U << (quant_table_bits - 1))) >> down, top);
        error[i] = (std::max(magnitude, reconstruction) - std::min(magnitude, reconstruction))
                   << scale;
    }
    error[4] = magnitude << scale;
    return error;
}

// The cost in units of each of `errors_of` against the cheapest choice among them.
[[nodiscard]] std::array<uint32_t, 5> distortions_of(
    TcqBlockSetup const& setup,
    std::array<uint32_t, 5> const& error,
    std::array<int32_t, 4> const& candidates
) {
    uint32_t const widest = std::ranges::max(error);
    auto const narrow =
        static_cast<unsigned>(std::bit_width(widest >> static_cast<unsigned>(error_bits)));
    uint64_t const half = uint64_t{1} << static_cast<unsigned>(setup.down - 1);
    // Below 2^63: a square below 2^32 times a multiplier of at most 2^31.
    std::array<uint64_t, 5> units{};
    for (size_t i = 0; i < 5; ++i) {
        uint64_t const e = error[i] >> narrow;
        units[i] = ((e * e * setup.multiplier) + half) >> static_cast<unsigned>(setup.down);
    }
    // A level 0 is not a candidate; zero itself is the last of the choices.
    uint64_t reference = units[4];
    for (size_t i = 0; i < 4; ++i) {
        if (candidates[i] != 0) {
            reference = std::min(reference, units[i]);
        }
    }
    unsigned const lift = std::min(2 * narrow, static_cast<unsigned>(max_lift));
    std::array<uint32_t, 5> distortion{};
    for (size_t i = 0; i < 5; ++i) {
        auto const over = static_cast<uint32_t>(
            std::min<uint64_t>(std::max(units[i], reference) - reference, max_distortion)
        );
        distortion[i] = std::min(over << lift, max_distortion);
    }
    return distortion;
}

// The tables of a region: `coeff_base` rows by [context][quantizer][symbol] from the region's
// first context, `coeff_br` rows by [context][symbol].
struct RegionTables {
    uint16_t const* base = nullptr;
    uint16_t const* range = nullptr;
    size_t base_stride = 0; // entries of a context of `base`
    size_t symbols = 0; // entries of a quantizer of `base`
};

[[nodiscard]] RegionTables tables_of(
    CoeffRateTables const& t,
    size_t const txs,
    ContextRegion const& region
) {
    if (region.lf) {
        return {
            .base = t.base_lf[txs][idx(region.base_first)][0].data(),
            .range = t.br_lf[idx(region.range_first)].data(),
            .base_stride = sizeof(t.base_lf[0][0]) / sizeof(uint16_t),
            .symbols = sizeof(t.base_lf[0][0][0]) / sizeof(uint16_t),
        };
    }
    return {
        .base = t.base[txs][idx(region.base_first)][0].data(),
        .range = t.br[idx(region.range_first)].data(),
        .base_stride = sizeof(t.base[0][0]) / sizeof(uint16_t),
        .symbols = sizeof(t.base[0][0][0]) / sizeof(uint16_t),
    };
}

// Consecutive possible ends with the same EOB rate, base row and range row.
// Every coded dimension is at least four, so all four low-frequency diagonals
// fit. The range row differs at DC only. The base row depends on area alone.
struct StartRun {
    int16_t end = 0;
    uint8_t base = 0;
    bool lf = false;
};

constexpr auto start_runs = [] {
    // At most two runs per EOB token, split further at two base boundaries
    // and at the end of the low-frequency region.
    constexpr int lf_count = (lf_diagonals * (lf_diagonals + 1)) / 2;
    constexpr size_t sizes = std::bit_width(static_cast<unsigned>(tcq_block_max_coeffs / 16));
    std::array<std::array<StartRun, (2 * eob_group_start.size()) + 3>, sizes> runs{};
    for (size_t size = 0; size < runs.size(); ++size) {
        int const area = 16 << size;
        size_t n = 0;
        for (int c = 0; c < area;) {
            bool const lf = c < lf_count;
            int const base = base_ctx_eob(2, area / 4, c);
            int const last = eob_rate_run_end(c + 1);
            int end = c + 1;
            while (end < last && (end < lf_count) == lf && base_ctx_eob(2, area / 4, end) == base) {
                ++end;
            }
            runs[size][n++] =
                {.end = static_cast<int16_t>(end), .base = static_cast<uint8_t>(base), .lf = lf};
            c = end;
        }
    }
    return runs;
}();

// The cost of a path whose last coefficient is each scan index, with the even and with the odd
// level of quantizer 0: TcqBlockScratch::start.
void set_starts(TcqBlockArgs const& args, TcqBlockScratch& scratch) {
    CoeffRateContext const& ctx = *args.rate;
    CoeffRateTables const& t = *ctx.tables;
    auto const txs = idx(ctx.txs_ctx);
    int const lambda = scratch.setup.lambda;
    int c = 0;
    if (!args.dc_only && args.end > 0) {
        scratch.start[0] = {dead_cost, dead_cost};
        ++c;
    }
    auto const& runs = start_runs[idx(ctx.eob_multisize)];
    size_t i = idx(c); // DC is a run on its own.
    while (c < args.end) {
        StartRun const run = runs[i++];
        int const end = std::min<int>(args.end, run.end);
        int const cap = (run.lf ? lf_num_base_levels : num_base_levels) + 1;
        auto const e = idx(run.base);
        uint16_t const* const base =
            run.lf ? t.base_lf_eob[txs][e].data() : t.base_eob[txs][e].data();
        uint16_t const* const range =
            run.lf ? t.br_lf[idx(br_ctx_lf_eob(ctx.scan.scan[idx(c)], TxClass::Class2d))].data()
                   : t.br[0].data();
        int const eob = eob_rate(ctx, c + 1).value;
        auto const surcharge = [&](int level) {
            int32_t rate = eob + base[std::min(level, cap) - 1];
            if (level >= cap) {
                rate += range[level - cap];
            }
            return static_cast<int32_t>(scaled_rate_wide(lambda, rate));
        };
        // At quantizer 0 the two smallest pairs are (0, 1) and (2, 1).
        // Both levels are below either cap. Round after adding the EOB rate.
        // The odd candidate is always present, even when the even one is zero.
        int const one = static_cast<int32_t>(scaled_rate_wide(lambda, eob + base[0]));
        int const two = static_cast<int32_t>(scaled_rate_wide(lambda, eob + base[1]));
        for (; c < end; ++c) {
            auto const pos = idx(ctx.scan.scan[idx(c)]);
            auto const& coded = scratch.coded[pos];
            auto const& fixed = scratch.fixed[pos];
            int const even = coded[0];
            int const odd = coded[2];
            scratch.start[idx(c)] = {
                even == 0 ? dead_cost : fixed[0] + (even == 2 ? two : surcharge(even)),
                fixed[2] + (odd == 1 ? one : surcharge(odd)),
            };
        }
    }
}

// The lanes of the walk: each path's cost, the column of the views it descends from
// (`no_view`: it started inside the anti-diagonal), which of the two views is the nearer
// one, and the zero cost of the scan indices walked.
struct Lanes {
    std::array<int32_t, 8> cost{};
    std::array<uint8_t, 8> view{};
    int near = 0;
    int32_t taken = 0;
};

// What the walk needs of a block besides its scratch, and of the anti-diagonal it is on.
struct Walk {
    CoeffRateContext const* ctx = nullptr;
    int32_t lambda = 0;
    size_t rows = 0;
    ContextRegion region;
    RegionTables tables;
};

// Each lane's path with the cheaper of zero and its even level (zero on a tie), and with its
// odd level.
struct Extended {
    std::array<int32_t, 8> even{};
    std::array<int32_t, 8> odd{};
    std::array<uint8_t, 8> even_level{};
};

[[nodiscard]] Extended extend(
    Walk const& walk,
    TcqBlockScratch const& scratch,
    Place const& at,
    Lanes const& lanes
) {
    auto const& above = scratch.views[idx(lanes.near)];
    auto const& beyond = scratch.views[idx(1 - lanes.near)];
    auto const r = idx(at.row);
    auto const& coded = scratch.coded[idx(at.pos)];
    auto const& fixed = scratch.fixed[idx(at.pos)];
    ContextRegion const& region = walk.region;
    auto const rate = [&](uint16_t const table_rate) {
        return scaled_rate(walk.lambda, table_rate);
    };
    Extended out{.even = lanes.cost, .odd = lanes.cost};
    for (int lane = 0; lane < tcq_block_lanes; ++lane) {
        if (lanes.cost[idx(lane)] >= dead_cost) {
            continue;
        }
        int const q = lane >> 2;
        auto const v = idx(lanes.view[idx(lane)]);
        int const cap = region.near_cap;
        int const sum = std::min<int>(above[r][v], cap) + std::min<int>(above[r + 1][v], cap)
                        + std::min<int>(beyond[r][v], cap) + std::min<int>(beyond[r + 1][v], cap)
                        + std::min<int>(beyond[r + 2][v], cap);
        int const range_sum = std::min<int>(above[r][v], max_val_br_ctx)
                              + std::min<int>(above[r + 1][v], max_val_br_ctx)
                              + std::min<int>(beyond[r + 1][v], max_val_br_ctx);
        uint16_t const* const base =
            walk.tables.base
            + (idx(std::min((sum + 1) >> 1, region.base_max)) * walk.tables.base_stride)
            + (idx(q) * walk.tables.symbols);
        uint16_t const* const range =
            walk.tables.range + (idx(std::min((range_sum + 1) >> 1, range_ctx_max)) * br_cdf_size);
        auto const candidate = [&](int const parity) {
            auto const i = idx((2 * parity) + q);
            int const level = coded[i];
            uint32_t t = fixed[i] + rate(base[std::min(level, region.base_cap)]);
            if (level >= region.base_cap) {
                t += rate(range[level - region.base_cap]);
            }
            return std::min<uint32_t>(t, no_candidate);
        };
        uint32_t const zero =
            std::min<uint32_t>(scratch.zero[idx(at.pos)] + rate(base[0]), no_candidate);
        uint32_t const with_even = candidate(0);
        bool const takes_even = with_even < zero;
        out.even[idx(lane)] += static_cast<int32_t>(takes_even ? with_even : zero);
        out.odd[idx(lane)] += static_cast<int32_t>(candidate(1));
        out.even_level[idx(lane)] = takes_even ? static_cast<uint8_t>(coded[idx(q)]) : uint8_t{0};
    }
    return out;
}

// One step of the search: every lane extended by the coefficient at scan index `c`.
void step(Walk const& walk, TcqBlockScratch& scratch, int const c, Lanes& lanes) {
    Place const at = place_of(*walk.ctx, c);
    Extended const extended = extend(walk, scratch, at, lanes);
    auto const& coded = scratch.coded[idx(at.pos)];
    Lanes next{.near = lanes.near, .taken = lanes.taken};
    auto& from = scratch.from[idx(c)];
    auto& level = scratch.level[idx(c)];
    for (int lane = 0; lane < tcq_block_lanes; ++lane) {
        int const se = even_source[idx(lane)];
        int const so = odd_source[idx(lane)];
        bool const takes_odd = extended.odd[idx(so)] < extended.even[idx(se)];
        int const source = takes_odd ? so : se;
        next.cost[idx(lane)] = takes_odd ? extended.odd[idx(so)] : extended.even[idx(se)];
        from[idx(lane)] = static_cast<uint8_t>(source);
        // Both sources are lanes of the quantizer `lane & 1`.
        level[idx(lane)] = takes_odd ? static_cast<uint8_t>(coded[idx(2 + (lane & 1))])
                                     : extended.even_level[idx(se)];
        next.view[idx(lane)] = lanes.view[idx(source)];
    }
    // A path that starts here, with its even level into lane 0 and with its odd one into
    // lane 2.
    for (int parity = 0; parity < 2; ++parity) {
        auto const lane = idx(2 * parity);
        int32_t const start = scratch.start[idx(c)][idx(parity)] + lanes.taken;
        if (start < next.cost[lane]) {
            next.cost[lane] = start;
            from[lane] = start_mark;
            level[lane] = static_cast<uint8_t>(coded[idx(2 * parity)]);
            next.view[lane] = no_view;
        }
    }
    next.taken += scratch.zero[idx(at.pos)];
    lanes = next;
}

// After the anti-diagonal whose scan indices are `low` to `high`: each lane's levels on it
// become the nearer view, and the nearer view, read through the column each lane descends
// from, the farther one.
void rebuild(
    Walk const& walk,
    TcqBlockScratch& scratch,
    int const low,
    int const high,
    Lanes& lanes
) {
    auto& carried = scratch.views[idx(lanes.near)];
    auto& fresh = scratch.views[idx(1 - lanes.near)];
    for (size_t r = 0; r < walk.rows; ++r) {
        std::array<uint8_t, 16> const old = carried[r];
        for (size_t lane = 0; lane < 8; ++lane) {
            carried[r][lane] = old[lanes.view[lane]];
        }
        fresh[r] = {};
    }
    for (int lane = 0; lane < tcq_block_lanes; ++lane) {
        if (lanes.cost[idx(lane)] >= dead_cost) {
            continue;
        }
        int at = lane;
        for (int c = low; c <= high && at != int{start_mark}; ++c) {
            fresh[idx(place_of(*walk.ctx, c).row)][idx(lane)] = scratch.level[idx(c)][idx(at)];
            at = scratch.from[idx(c)][idx(at)];
        }
    }
    for (size_t lane = 0; lane < 8; ++lane) {
        lanes.view[lane] = static_cast<uint8_t>(lane);
    }
    lanes.near = 1 - lanes.near;
}

// The cheapest path of the walk, read back.
[[nodiscard]] int trace(
    TcqBlockArgs const& args,
    TcqBlockScratch const& scratch,
    TcqBlockPath const& path
) {
    // The cheapest lane, the first of them on a tie.
    int lane = 0;
    for (int other = 1; other < tcq_block_lanes; ++other) {
        if (scratch.cost[idx(other)] < scratch.cost[idx(lane)]) {
            lane = other;
        }
    }
    if (args.end == 0 || scratch.cost[idx(lane)] >= dead_cost) {
        return 0;
    }
    std::span<int16_t const> const scan = args.rate->scan.scan;
    for (int c = 0;; ++c) {
        uint8_t const from = scratch.from[idx(c)][idx(lane)];
        // A path starts in state 0, which is lane 0.
        int const before = from == start_mark ? 0 : from;
        int const coded = scratch.level[idx(c)][idx(lane)];
        // Below both escape thresholds the coded part is the whole level.
        int32_t level = coded;
        if (coded >= std::min(escape_start, escape_start_lf)) {
            // The coded part keeps the parity of the level.
            uint32_t const u = scaled_at(args, scan[idx(c)]);
            level = candidate_levels(u)[idx((2 * (coded & 1)) + (before >> 2))];
        }
        path.level[idx(c)] = level;
        path.state[idx(c)] = lane_state[idx(before)];
        if (from == start_mark) {
            return c + 1;
        }
        lane = from;
    }
}

} // namespace

void tcq_block_candidates(TcqBlockArgs const& args, TcqBlockScratch& scratch) {
    CoeffRateContext const& ctx = *args.rate;
    TcqBlockSetup const& setup = scratch.setup;
    for (int pos = 0; pos < setup.extent; ++pos) {
        int const row = pos >> ctx.bwl;
        bool const lf = row + (pos - (row << ctx.bwl)) < lf_diagonals;
        std::array<int32_t, 4> const levels = candidate_levels(scaled_at(args, pos));
        std::array<uint32_t, 5> const distortion =
            distortions_of(setup, errors_of(args, pos, levels), levels);
        scratch.zero[idx(pos)] = static_cast<uint16_t>(distortion[4]);
        int32_t const sign = pos == 0 ? setup.dc_sign : Rate::bits(1).value;
        for (size_t i = 0; i < 4; ++i) {
            SplitLevel const split =
                split_level(levels[i], (lf ? escape_start_lf : escape_start) + 1, true);
            int32_t const escape = split.escape >= 0 ? escape_rate(split.escape, 0).value : 0;
            int64_t const cost = distortion[i] + scaled_rate_wide(setup.lambda, sign + escape);
            scratch.coded[idx(pos)][i] = static_cast<uint16_t>(split.coded);
            scratch.fixed[idx(pos)][i] =
                levels[i] == 0 ? no_candidate
                               : static_cast<uint16_t>(std::min<int64_t>(cost, no_candidate));
        }
    }
}

void tcq_block_walk(TcqBlockArgs const& args, TcqBlockScratch& scratch) {
    CoeffRateContext const& ctx = *args.rate;
    Walk walk{
        .ctx = &ctx,
        .lambda = scratch.setup.lambda,
        .rows = static_cast<size_t>(scratch.setup.rows),
        .region = {},
        .tables = {},
    };
    Lanes lanes;
    lanes.cost.fill(dead_cost);
    lanes.view.fill(no_view);
    scratch.cost = lanes.cost;
    if (args.end == 0) {
        return;
    }
    for (auto& view : scratch.views) {
        std::fill_n(view.begin(), walk.rows, std::array<uint8_t, 16>{});
    }
    int c = args.end - 1;
    while (true) {
        // One anti-diagonal.
        int const high = c;
        int const diagonal = place_of(ctx, c).diagonal;
        walk.region = region_of(diagonal);
        walk.tables = tables_of(*ctx.tables, static_cast<size_t>(ctx.txs_ctx), walk.region);
        while (c >= 0 && place_of(ctx, c).diagonal == diagonal) {
            step(walk, scratch, c, lanes);
            --c;
        }
        if (c < 0) {
            break;
        }
        rebuild(walk, scratch, c + 1, high, lanes);
    }
    scratch.cost = lanes.cost;
}

int tcq_block_search(
    TcqBlockArgs const& args,
    TcqBlockKernels const& kernels,
    TcqBlockScratch& scratch,
    TcqBlockPath const& path
) {
    set_up(args, scratch.setup);
    kernels.candidates(args, scratch);
    set_starts(args, scratch);
    kernels.walk(args, scratch);
    return trace(args, scratch, path);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
