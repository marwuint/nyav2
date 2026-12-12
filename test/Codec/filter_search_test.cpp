#include "Codec/filter_search.hpp"
#include "Common/qindex.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

// The decisions of the filter searches, on statistics the test plants: the parameters a search
// signals are the ones with the least error where the bits do not matter, and the ones that
// cost fewer bits where the errors are equal.

namespace {

// NOLINTBEGIN(bugprone-signed-bitwise)

using nyav2::CdefDecisionInput;
using nyav2::CdefDecisionScratch;
using nyav2::CdefParams;
using nyav2::CdefStrengthPair;
using nyav2::DeblockCandidates;
using nyav2::DeblockingParams;
using nyav2::DeblockSearchPlan;

constexpr int par_bits = 5;

// --- Deblocking --------------------------------------------------------------------------------

void candidates_surround_the_start() {
    for (int level = 1; level < nyav2::deblock_search_levels; ++level) {
        DeblockSearchPlan const plan = nyav2::preset_deblock_plan(
            {.deblock_level = static_cast<uint8_t>(level), .cdef_level = 0, .is_intra = true}
        );
        CHECK(plan.search);
        for (std::array<int8_t, 4> const start :
             {std::array<int8_t, 4>{0, 0, 0, 0}, {3, -2, 5, -7}, {15, 15, -16, -16}}) {
            DeblockCandidates const candidates = nyav2::deblock_candidates(plan, start, par_bits);
            std::array<int8_t, 2> const luma_start{start[0], start[1]};
            CHECK(std::ranges::find(candidates.luma, luma_start) != candidates.luma.end());
            CHECK(std::ranges::is_sorted(candidates.luma));
            CHECK(std::ranges::adjacent_find(candidates.luma) == candidates.luma.end());
            for (std::array<int8_t, 2> const& pair : candidates.luma) {
                CHECK(nyav2::deblock_offset_codable(pair[0], par_bits));
                CHECK(nyav2::deblock_offset_codable(pair[1], par_bits));
                CHECK(std::abs(pair[0] - start[0]) <= plan.radius);
                CHECK(std::abs(pair[1] - start[1]) <= plan.radius);
                bool const diagonal = pair[0] - start[0] == pair[1] - start[1];
                CHECK(plan.split_luma || diagonal);
            }
            for (size_t plane = 0; plane < 2; ++plane) {
                CHECK(std::ranges::contains(candidates.chroma[plane], start[2 + plane]));
                for (int8_t const offset : candidates.chroma[plane]) {
                    CHECK(nyav2::deblock_offset_codable(offset, par_bits));
                }
            }
        }
    }
    // A wider plan tries everything a narrower one does.
    std::array<int8_t, 4> const start{1, 1, 0, 0};
    DeblockCandidates narrow;
    for (int level = 2; level < nyav2::deblock_search_levels; ++level) {
        DeblockCandidates const wide = nyav2::deblock_candidates(
            nyav2::preset_deblock_plan(
                {.deblock_level = static_cast<uint8_t>(level), .cdef_level = 0, .is_intra = true}
            ),
            start,
            par_bits
        );
        for (std::array<int8_t, 2> const& pair : narrow.luma) {
            CHECK(std::ranges::contains(wide.luma, pair));
        }
        narrow = wide;
    }
}

struct DeblockStats {
    DeblockCandidates candidates;
    std::vector<int64_t> values;

    explicit DeblockStats(std::array<int8_t, 4> const& start)
        : candidates(
              nyav2::deblock_candidates(
                  {.search = true, .radius = 2, .row_step = 1, .split_luma = true},
                  start,
                  par_bits
              )
          )
        , values(nyav2::deblock_stats_size(candidates), 1'000'000) {}

    [[nodiscard]] int64_t& luma(std::array<int8_t, 2> const& pair) {
        auto const at = std::ranges::find(candidates.luma, pair);
        return values[3 + static_cast<size_t>(at - candidates.luma.begin())];
    }

    [[nodiscard]] int64_t& chroma(size_t plane, int8_t offset) {
        auto const at = std::ranges::find(candidates.chroma[plane], offset);
        size_t const before =
            3 + candidates.luma.size() + (plane == 1 ? candidates.chroma[0].size() : 0);
        return values[before + static_cast<size_t>(at - candidates.chroma[plane].begin())];
    }
};

void deblocking_takes_the_least_error() {
    std::array<int8_t, 4> const start{2, 2, -1, 0};
    DeblockStats stats(start);
    stats.luma({3, 2}) = 900'000;
    stats.chroma(0, -3) = 900'000;
    stats.chroma(1, 2) = 900'000;
    DeblockingParams const chosen =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    std::array<bool, 4> const all{true, true, true, true};
    std::array<int8_t, 4> const want{3, 2, -3, 2};
    CHECK(chosen.apply == all);
    CHECK(chosen.delta_q == want);

    // Monochrome: the chroma planes are not there to filter.
    DeblockingParams const mono =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 1);
    std::array<bool, 4> const luma_only{true, true, false, false};
    std::array<int8_t, 4> const want_mono{3, 2, 0, 0};
    CHECK(mono.apply == luma_only);
    CHECK(mono.delta_q == want_mono);
}

void deblocking_keeps_the_start_on_a_tie() {
    std::array<int8_t, 4> const start{2, 2, -1, 0};
    DeblockStats const stats(start);
    DeblockingParams const chosen =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    CHECK(chosen.delta_q == start);
}

void deblocking_weighs_the_bits() {
    // Offsets 0 code no df_delta_q: with a lambda they win against an error barely lower.
    std::array<int8_t, 4> const start{1, 1, 1, 1};
    DeblockStats stats(start);
    stats.luma({1, 1}) = 999'999;
    stats.chroma(0, 1) = 999'999;
    stats.chroma(1, 1) = 999'999;
    int64_t const rdmult = 1 << 20;
    DeblockingParams const chosen =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, rdmult, par_bits, 3);
    std::array<int8_t, 4> const zero{};
    CHECK(chosen.delta_q == zero);
    DeblockingParams const free =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    CHECK(free.delta_q == start);
}

// AV2 5.18.5.2. At rdmult 128 a bit costs one distortion unit. Sweep
// the break-even point with and without each conditional header field.
void deblocking_pays_for_every_signalled_flag() {
    for (int bits = 2; bits <= 5; ++bits) {
        for (int const planes : {1, 3}) {
            for (int8_t const vertical : std::array<int8_t, 2>{0, 1}) {
                for (int8_t const horizontal : std::array<int8_t, 2>{0, 1}) {
                    DeblockCandidates candidates;
                    candidates.luma.push_back({vertical, horizontal});
                    int const flags = planes == 1 ? 2 : 4;
                    int const offsets =
                        static_cast<int>(vertical != 0) + static_cast<int>(horizontal != vertical);
                    int const price = flags + (offsets * bits);
                    for (int gain = price - 1; gain <= price + 1; ++gain) {
                        std::array<int64_t, 4> const stats{gain, 0, 0, 0};
                        auto const choice =
                            nyav2::choose_deblocking(candidates, stats, {}, 128, bits, planes);
                        CHECK(choice.apply[0] == (gain >= price));
                        CHECK(choice.apply[1] == (gain >= price));
                    }
                }
            }
        }
    }
}

void deblocking_goes_off_where_it_hurts() {
    std::array<int8_t, 4> const start{};
    // U is better unfiltered.
    DeblockStats stats(start);
    stats.values[1] = 500'000;
    DeblockingParams const no_u =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    std::array<bool, 4> const want_no_u{true, true, false, true};
    CHECK(no_u.apply == want_no_u);
    CHECK(no_u.delta_q[2] == 0);

    // Luma is better unfiltered by more than chroma gains from its filter: all off, since
    // chroma cannot be filtered without luma.
    stats = DeblockStats(start);
    stats.values[0] = 500'000;
    stats.chroma(0, 0) = 900'000;
    DeblockingParams const off =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    std::array<bool, 4> const none{};
    CHECK(off.apply == none);
    CHECK(off.delta_q == start);

    // Chroma gains more than luma loses: everything stays on.
    stats = DeblockStats(start);
    stats.values[0] = 990'000;
    stats.chroma(0, 0) = 500'000;
    DeblockingParams const on =
        nyav2::choose_deblocking(stats.candidates, stats.values, start, 0, par_bits, 3);
    CHECK(on.apply[0] && on.apply[1] && on.apply[2]);
}

// --- CDEF --------------------------------------------------------------------------------------

struct CdefCase {
    int unit_rows = 0;
    int unit_cols = 0;
    std::vector<CdefStrengthPair> luma;
    std::vector<CdefStrengthPair> chroma;
    std::vector<uint32_t> anchor;
    std::vector<uint8_t> coded;
    std::vector<uint64_t> stats;

    CdefCase(int rows, int cols, size_t luma_count, size_t chroma_count)
        : unit_rows(rows)
        , unit_cols(cols)
        , luma(luma_count)
        , chroma(chroma_count)
        , anchor(units())
        , coded(units(), 1)
        , stats(units() * nyav2::cdef_unit_stats_size(luma_count, chroma_count)) {
        for (size_t i = 1; i < luma_count; ++i) {
            luma[i] = {.primary = static_cast<uint8_t>(i), .secondary = 1};
        }
        for (size_t i = 1; i < chroma_count; ++i) {
            chroma[i] = {.primary = static_cast<uint8_t>(i), .secondary = 2};
        }
        for (size_t unit = 0; unit < units(); ++unit) {
            anchor[unit] = static_cast<uint32_t>(unit);
        }
    }

    [[nodiscard]] size_t units() const {
        return static_cast<size_t>(unit_rows) * static_cast<size_t>(unit_cols);
    }

    [[nodiscard]] size_t class_size() const {
        return luma.size() + chroma.size();
    }

    // The error of `unit`'s blocks of class `skipped` under a luma or a chroma candidate.
    [[nodiscard]] uint64_t& luma_error(size_t unit, bool skipped, size_t candidate) {
        return stats[(((unit * 2) + (skipped ? 1 : 0)) * class_size()) + candidate];
    }

    [[nodiscard]] uint64_t& chroma_error(size_t unit, bool skipped, size_t candidate) {
        return stats[(((unit * 2) + (skipped ? 1 : 0)) * class_size()) + luma.size() + candidate];
    }

    [[nodiscard]] CdefDecisionInput input(int max_strengths, bool adaptive, int64_t rdmult) const {
        return {
            .layout =
                {
                    .unit_rows = unit_rows,
                    .unit_cols = unit_cols,
                    .anchor = anchor,
                    .has_coded_block = coded,
                },
            .luma = luma,
            .chroma = chroma,
            .stats = stats,
            .max_strengths = max_strengths,
            .damping = 4,
            .on_skip_adaptive = adaptive,
            .rdmult = rdmult,
        };
    }
};

struct CdefChoice {
    std::optional<CdefParams> params;
    std::vector<int8_t> idx;
};

[[nodiscard]] CdefChoice choose(
    CdefCase const& c,
    int max_strengths,
    bool adaptive,
    int64_t rdmult
) {
    CdefDecisionScratch scratch;
    CdefChoice choice;
    choice.idx.assign(c.units(), 99);
    choice.params =
        nyav2::choose_cdef(c.input(max_strengths, adaptive, rdmult), scratch, choice.idx);
    return choice;
}

// The error a choice leaves, from the statistics.
// A cdef_idx that names a strength, as an index.
[[nodiscard]] size_t entry(int8_t idx) {
    return static_cast<size_t>(static_cast<uint8_t>(idx));
}

[[nodiscard]] uint64_t error_of(CdefCase& c, CdefChoice const& choice) {
    uint64_t total = 0;
    for (size_t unit = 0; unit < c.units(); ++unit) {
        size_t luma = 0;
        size_t chroma = 0;
        bool on_skip = false;
        if (choice.params && choice.idx[unit] >= 0) {
            size_t const at = entry(choice.idx[unit]);
            luma = static_cast<size_t>(
                std::ranges::find(
                    c.luma,
                    CdefStrengthPair{
                        .primary = choice.params->luma[at].primary,
                        .secondary = choice.params->luma[at].secondary,
                    }
                )
                - c.luma.begin()
            );
            chroma = static_cast<size_t>(
                std::ranges::find(
                    c.chroma,
                    CdefStrengthPair{
                        .primary = choice.params->chroma[at].primary,
                        .secondary = choice.params->chroma[at].secondary,
                    }
                )
                - c.chroma.begin()
            );
            on_skip = choice.params->on_skip_txfm;
        }
        total += c.luma_error(unit, false, luma) + c.chroma_error(unit, false, chroma);
        total += c.luma_error(unit, true, on_skip ? luma : 0)
                 + c.chroma_error(unit, true, on_skip ? chroma : 0);
    }
    return total;
}

void fill(CdefCase& c, uint64_t value) {
    std::ranges::fill(c.stats, value);
}

void cdef_finds_planted_strengths() {
    // Even units are best with luma 2 and chroma 1, odd units with luma 3 and chroma 2.
    CdefCase c(2, 4, 5, 3);
    fill(c, 1000);
    for (size_t unit = 0; unit < c.units(); ++unit) {
        c.luma_error(unit, false, unit % 2 == 0 ? 2 : 3) = 100;
        c.chroma_error(unit, false, unit % 2 == 0 ? 1 : 2) = 100;
    }
    CdefChoice const two = choose(c, 8, false, 0);
    CHECK(two.params.has_value());
    if (!two.params) {
        return;
    }
    CHECK(two.params->strength_count == 2);
    CHECK(two.params->damping == 4);
    CHECK(two.params->on_skip_txfm);
    for (size_t unit = 0; unit < c.units(); ++unit) {
        size_t const at = entry(two.idx[unit]);
        CHECK(at < 2);
        if (at >= 2) {
            continue;
        }
        CHECK(two.params->luma[at].primary == (unit % 2 == 0 ? 2 : 3));
        CHECK(two.params->chroma[at].primary == (unit % 2 == 0 ? 1 : 2));
        CHECK(two.params->luma[at].secondary == 1);
        CHECK(two.params->chroma[at].secondary == 2);
    }
    CHECK(error_of(c, two) == c.units() * (100 + 100 + 1000 + 1000));

    // One strength for the frame: either population's.
    CdefChoice const one = choose(c, 1, false, 0);
    CHECK(one.params.has_value());
    if (!one.params) {
        return;
    }
    CHECK(one.params->strength_count == 1);
    CHECK(std::ranges::all_of(one.idx, [](int8_t idx) {
        return idx == 0;
    }));
}

void cdef_goes_off_where_it_hurts() {
    CdefCase c(2, 3, 4, 4);
    fill(c, 1000);
    for (size_t unit = 0; unit < c.units(); ++unit) {
        for (bool const skipped : {false, true}) {
            c.luma_error(unit, skipped, 0) = 900;
            c.chroma_error(unit, skipped, 0) = 900;
        }
    }
    CdefChoice const choice = choose(c, 8, true, 1 << 10);
    CHECK(!choice.params.has_value());
    CHECK(std::ranges::all_of(choice.idx, [](int8_t idx) {
        return idx == -1;
    }));
}

void cdef_leaves_skipped_blocks_alone_where_that_is_better() {
    // Filtering helps the coded blocks and hurts the skipped ones. Unit 1 has only skipped
    // blocks and unit 4 shares the index of unit 3.
    CdefCase c(2, 3, 3, 3);
    fill(c, 1000);
    for (size_t unit = 0; unit < c.units(); ++unit) {
        c.luma_error(unit, false, 1) = 100;
        c.chroma_error(unit, false, 1) = 100;
        c.luma_error(unit, true, 0) = 300;
        c.chroma_error(unit, true, 0) = 300;
    }
    c.coded[1] = 0;
    for (size_t candidate = 0; candidate < 3; ++candidate) {
        c.luma_error(1, false, candidate) = 0;
        c.chroma_error(1, false, candidate) = 0;
    }
    c.anchor[4] = 3;
    CdefChoice const adaptive = choose(c, 8, true, 0);
    CHECK(adaptive.params.has_value());
    if (!adaptive.params) {
        return;
    }
    CHECK(!adaptive.params->on_skip_txfm);
    for (size_t unit = 0; unit < c.units(); ++unit) {
        CHECK((adaptive.idx[unit] == -1) == (unit == 1));
    }
    CHECK(adaptive.idx[4] == adaptive.idx[3]);
    CHECK(error_of(c, adaptive) == (5 * (100 + 100 + 300 + 300)) + 300 + 300);

    // A sequence that cannot signal it filters the skipped blocks too, and every unit has an
    // index.
    CdefChoice const fixed = choose(c, 8, false, 0);
    CHECK(fixed.params.has_value() && fixed.params->on_skip_txfm);
    CHECK(std::ranges::none_of(fixed.idx, [](int8_t idx) {
        return idx < 0;
    }));
    CHECK(error_of(c, fixed) >= error_of(c, adaptive));
}

void cdef_units_of_a_block_share_an_index() {
    // Units 0 and 1 are one block and want different strengths: they get the one that is
    // better for the two together.
    CdefCase c(1, 3, 4, 2);
    fill(c, 1000);
    c.anchor[1] = 0;
    c.luma_error(0, false, 1) = 100;
    c.luma_error(1, false, 2) = 500;
    c.luma_error(2, false, 3) = 100;
    CdefChoice const choice = choose(c, 8, false, 0);
    CHECK(choice.params.has_value());
    if (!choice.params) {
        return;
    }
    CHECK(choice.idx[0] == choice.idx[1]);
    CHECK(choice.params->luma[entry(choice.idx[0])].primary == 1);
    CHECK(choice.params->luma[entry(choice.idx[2])].primary == 3);
}

void cdef_longer_lists_leave_no_more_error() {
    std::mt19937 rng(97); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    for (int round = 0; round < 20; ++round) {
        CdefCase c(3, 5, 2 + (rng() % 10), 1 + (rng() % 8));
        for (uint64_t& value : c.stats) {
            value = rng() % 5000;
        }
        for (size_t unit = 0; unit < c.units(); ++unit) {
            c.coded[unit] = rng() % 4 != 0 ? 1 : 0;
            if (c.coded[unit] == 0) {
                // A unit of skipped blocks only has no blocks of the other class.
                for (size_t i = 0; i < c.luma.size(); ++i) {
                    c.luma_error(unit, false, i) = 0;
                }
                for (size_t i = 0; i < c.chroma.size(); ++i) {
                    c.chroma_error(unit, false, i) = 0;
                }
            }
        }
        bool const adaptive = rng() % 2 == 0;
        uint64_t previous = ~uint64_t{0};
        for (int const max_strengths : {1, 2, 4, 8}) {
            CdefChoice const choice = choose(c, max_strengths, adaptive, 0);
            uint64_t const error = error_of(c, choice);
            CHECK(error <= previous);
            previous = error;
            if (choice.params) {
                int const count = choice.params->strength_count;
                CHECK(count <= max_strengths);
                for (size_t unit = 0; unit < c.units(); ++unit) {
                    int8_t const idx = choice.idx[unit];
                    CHECK(idx < count);
                    // Only without CDEF on skipped blocks does a unit go without an index.
                    if (choice.params->on_skip_txfm) {
                        CHECK(idx >= 0);
                    }
                }
            }
        }
        // With the price of the bits no choice costs more than turning CDEF off.
        int64_t const rdmult = 1 << 14;
        CdefChoice const priced = choose(c, 8, adaptive, rdmult);
        CdefChoice const off{.params = std::nullopt, .idx = std::vector<int8_t>(c.units(), -1)};
        CHECK(error_of(c, priced) <= error_of(c, off));
    }
}

void pair_totals_match_the_definition() {
    std::mt19937 rng(98); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    for (int round = 0; round < 50; ++round) {
        size_t const units = 1 + (rng() % 40);
        size_t const luma_count = 1 + (rng() % 64);
        size_t const chroma_count = 1 + (rng() % 64);
        std::vector<uint64_t> luma(units * luma_count);
        std::vector<uint64_t> chroma(units * chroma_count);
        std::vector<uint64_t> best(units);
        for (std::vector<uint64_t>* const values : {&luma, &chroma, &best}) {
            for (uint64_t& value : *values) {
                value =
                    (uint64_t{rng()} << (rng() % 20)) + (rng() % 3 == 0 ? uint64_t{1} << 61U : 0);
            }
        }
        std::vector<uint64_t> totals(luma_count * chroma_count, 7);
        nyav2::cdef_pair_totals(luma, chroma, best, luma_count, chroma_count, totals);
        for (size_t j = 0; j < luma_count; ++j) {
            for (size_t k = 0; k < chroma_count; ++k) {
                uint64_t want = 7;
                for (size_t unit = 0; unit < units; ++unit) {
                    want += std::min(
                        best[unit],
                        luma[(unit * luma_count) + j] + chroma[(unit * chroma_count) + k]
                    );
                }
                CHECK(totals[(j * chroma_count) + k] == want);
            }
        }
    }
}

void plans_grow_with_the_level() {
    size_t luma = 0;
    size_t chroma = 0;
    int step = 2;
    for (int level = 1; level < nyav2::cdef_search_levels; ++level) {
        nyav2::CdefSearchPlan const plan = nyav2::preset_cdef_plan(
            {.deblock_level = 0, .cdef_level = static_cast<uint8_t>(level), .is_intra = true}
        );
        CHECK(plan.search);
        CHECK(plan.luma.front() == CdefStrengthPair{});
        CHECK(plan.chroma.front() == CdefStrengthPair{});
        // Each level measures more strengths than the one before, or more blocks.
        CHECK(plan.luma.size() >= luma);
        CHECK(plan.chroma.size() >= chroma);
        bool const more_strengths = plan.luma.size() > luma;
        int const block_step = plan.block_step;
        bool const more_blocks = block_step < step;
        CHECK(more_strengths || more_blocks);
        step = block_step;
        luma = plan.luma.size();
        chroma = plan.chroma.size();
        for (auto const* const list : {&plan.luma, &plan.chroma}) {
            for (CdefStrengthPair const& pair : *list) {
                CHECK(pair.primary <= 15);
                CHECK(std::ranges::contains(std::array{0, 1, 2, 4}, int{pair.secondary}));
                CHECK(std::ranges::count(*list, pair) == 1);
            }
        }
    }
    CHECK(luma == nyav2::max_cdef_candidates);
    CHECK(!nyav2::preset_cdef_plan({}).search);
    CHECK(!nyav2::preset_deblock_plan({}).search);
}

void damping_follows_the_quantizer() {
    using nyav2::BitDepth;
    CHECK(nyav2::cdef_damping_of(0, BitDepth::Eight) == 3);
    CHECK(nyav2::cdef_damping_of(255, BitDepth::Eight) == 6);
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve}) {
        int previous = 3;
        for (int qindex = 0; qindex <= nyav2::max_qindex(depth); ++qindex) {
            int const damping = nyav2::cdef_damping_of(qindex, depth);
            CHECK(damping >= previous);
            CHECK(damping <= 6);
            previous = damping;
        }
        CHECK(previous == 6);
    }
}

// NOLINTEND(bugprone-signed-bitwise)

} // namespace

int main() {
    candidates_surround_the_start();
    deblocking_takes_the_least_error();
    deblocking_keeps_the_start_on_a_tie();
    deblocking_weighs_the_bits();
    deblocking_pays_for_every_signalled_flag();
    deblocking_goes_off_where_it_hurts();
    cdef_finds_planted_strengths();
    cdef_goes_off_where_it_hurts();
    cdef_leaves_skipped_blocks_alone_where_that_is_better();
    cdef_units_of_a_block_share_an_index();
    cdef_longer_lists_leave_no_more_error();
    pair_totals_match_the_definition();
    plans_grow_with_the_level();
    damping_follows_the_quantizer();
    return check_result();
}
