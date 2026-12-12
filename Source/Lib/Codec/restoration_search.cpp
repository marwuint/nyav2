#include "Codec/restoration_search.hpp"

#include "Codec/picture_control.hpp"
#include "Codec/rd_cost.hpp"
#include "Common/bit_math.hpp"
#include "Common/order_hint.hpp"
#include "Kernel/kernel_table.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <span>

namespace nyav2 {

namespace {

constexpr int fit_precision = pow2(wienerns_prec_bits);
constexpr size_t fit_taps = WienerStats::taps;
using Vector = std::array<double, fit_taps>;
using Features = std::array<int, fit_taps>;
using PlaneStats = LoopRestorationSearch::Plane;
using ClassMap = std::array<uint8_t, wiener_ns_classes>;
using Groups = std::array<WienerStats, wiener_ns_classes>;

[[nodiscard]] constexpr size_t triangle(size_t i) {
    return i * (i + 1) / 2;
}

// Spec 7.20.3. Adjacent taps on the filtered plane form a symmetric
// pair. Each tap on the luma input to a chroma filter has its own weight.
using TapOffsets = std::array<ptrdiff_t, fit_taps>;

[[nodiscard]] TapOffsets tap_offsets(LrRegion const& region) {
    auto const config = wienerns_filter_config(region.plane != 0);
    TapOffsets offsets{};
    for (size_t i = 0; i < config.taps.size(); i += 2) {
        auto const& tap = config.taps[i];
        offsets[static_cast<size_t>(tap.pos)] = (tap.row * region.source.stride) + tap.col;
    }
    for (auto const& tap : config.taps2) {
        offsets[static_cast<size_t>(tap.pos)] = (tap.row * region.luma.stride) + tap.col;
    }
    return offsets;
}

template<size_t Pairs>
void paired_features(Features& features, Sample const* center, TapOffsets const& offsets) {
    for (size_t i = 0; i < Pairs; ++i) {
        features[i] = center[offsets[i]] + center[-offsets[i]] - (2 * *center);
    }
}

// A tap pair differs from the center by at most 2 * 4095. The dot
// product of 32 such differences fits in a signed 32-bit accumulator.
struct Observations { // NOLINT(cppcoreguidelines-pro-type-member-init)
    using Column = std::array<int16_t, 32>;
    std::array<Column, fit_taps> taps;
    Column target;
    size_t size = 0;

    static int dot(Column const& a, Column const& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0);
    }

    void flush(WienerStats& stats, size_t count) {
        if (size == 0) {
            return;
        }
        stats.samples += static_cast<int64_t>(size);
        if (size < target.size()) {
            std::fill(target.data() + size, target.data() + target.size(), 0);
            for (size_t i = 0; i < count; ++i) {
                std::fill(taps[i].data() + size, taps[i].data() + target.size(), 0);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            stats.b[i] += dot(taps[i], target);
            auto* const row = stats.e.data() + triangle(i);
            for (size_t j = 0; j <= i; ++j) {
                row[j] += dot(taps[i], taps[j]);
            }
        }
        size = 0;
    }

    void add(WienerStats& stats, Features const& f, size_t count, int diff) {
        target[size] = static_cast<int16_t>(diff);
        for (size_t i = 0; i < count; ++i) {
            taps[i][size] = static_cast<int16_t>(f[i]);
        }
        ++size;
        if (size == target.size()) {
            flush(stats, count);
        }
    }
};

// PC-Wiener's first twelve tap pairs are identical to the luma features. Evaluate
// its fixed correction here, including the center term, before discarding them.
[[nodiscard]] int pc_error(
    std::span<int16_t const> coeff,
    Features const& f,
    int center,
    int diff,
    int maximum
) {
    int sum = center * coeff[12];
    for (size_t i = 0; i < 12; ++i) {
        sum += (f[i] + (2 * center)) * coeff[i];
    }
    int const delta = std::clamp(round_shift(sum, pc_wiener_prec_bits), -center, maximum - center);
    return delta * (delta - (2 * diff));
}

[[nodiscard]] constexpr int sample_step(uint8_t level) {
    return level == 1 ? 4 : 1;
}

void measure_region(
    PlaneStats& plane,
    LrRegion const& region,
    ConstPlaneView source,
    LrFrameParams const& params,
    int step
) {
    bool const chroma = region.plane != 0;
    auto const offsets = tap_offsets(region);
    auto const type = params.planes[static_cast<size_t>(region.plane)].frame_type;
    auto const count = static_cast<size_t>(wiener_ns_coeff_count(chroma));
    int const set = pc_wiener_filter_set_index(params.base_q_idx);
    auto const mapping = pc_wiener_sub_classifier(static_cast<int>(plane.classes), set);
    auto const selector = pc_wiener_filter_selector(set);
    auto const bank = pc_wiener_filter_set(set);
    auto const input = region.source;
    [[gnu::uninitialized]] std::array<Observations, wiener_ns_classes> observations;
    auto* const stats = plane.stats.data() + (region.unit * plane.classes);
    int64_t pc = 0;
    for (int y = 0; y < input.height; y += step) {
        auto const src = source.row(region.y + y);
        auto const rec = input.row(y);
        // Change the column on each sampled row to cover all horizontal phases.
        for (int x = (y / step) % step; x < input.width; x += step) {
            int const center = rec[static_cast<size_t>(x)];
            int const diff = src[static_cast<size_t>(region.x) + static_cast<size_t>(x)] - center;
            [[gnu::uninitialized]] Features f;
            size_t group = 0;
            if (chroma) {
                constexpr size_t pairs = wienerns_taps_uv_count / 2;
                paired_features<pairs>(f, rec.data() + x, offsets);
                auto const* const luma = region.luma.data + (y * region.luma.stride) + x;
                for (size_t i = pairs; i < fit_taps; ++i) {
                    f[i] = luma[offsets[i]] - *luma;
                }
            } else {
                paired_features<wiener_ns_luma_coeffs>(f, rec.data() + x, offsets);
                auto const cls = region.classes.row(y / 4)[static_cast<size_t>(x / 4)];
                group = mapping[cls];
                if (type != RestorationType::WienerNonsep) {
                    pc += pc_error(
                        bank.subspan(size_t{selector[cls]} * 13, 13),
                        f,
                        center,
                        diff,
                        max_sample(params.depth)
                    );
                }
                if (type == RestorationType::PcWiener) {
                    continue;
                }
            }
            observations[group].add(stats[group], f, count, diff);
        }
    }
    for (size_t group = 0; group < plane.classes; ++group) {
        observations[group].flush(stats[group], count);
    }
    plane.pc_delta[region.unit] += pc;
}

} // namespace

void WienerStats::add(WienerStats const& other) {
    samples += other.samples;
    for (size_t i = 0; i < e.size(); ++i) {
        e[i] += other.e[i];
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] += other.b[i];
    }
}

// c'Ec - 2b'c with c expressed in 1/128. As in the solve this models the
// unrounded linear filter, without clipping.
double WienerStats::delta(WienerNsCoeffs const& filter, size_t count) const {
    double sum = 0;
    for (size_t i = 0; i < count; ++i) {
        double product = -fit_precision * static_cast<double>(b[i]);
        for (size_t j = 0; j < i; ++j) {
            product += static_cast<double>(e[triangle(i) + j]) * filter[j];
        }
        sum += ((2 * product) + (static_cast<double>(e[triangle(i) + i]) * filter[i])) * filter[i];
    }
    return sum / (fit_precision * fit_precision);
}

namespace {

// Solve (E + I*n)c = b by Cholesky. A one-sample-level ridge keeps flat and
// rank-deficient groups finite. Round to the syntax grid and refine on E itself.
[[nodiscard]] WienerNsCoeffs solve(WienerStats const& stats, bool chroma, size_t count) {
    WienerNsCoeffs coeff{};
    if (stats.samples == 0) {
        return coeff;
    }
    std::array<Vector, fit_taps> lower{};
    Vector x{};
    for (size_t i = 0; i < count; ++i) {
        double rhs = fit_precision * static_cast<double>(stats.b[i]);
        for (size_t j = 0; j <= i; ++j) {
            auto v = static_cast<double>(stats.e[triangle(i) + j]);
            for (size_t k = 0; k < j; ++k) {
                v -= lower[i][k] * lower[j][k];
            }
            if (i == j) {
                lower[i][i] = std::sqrt(std::max(1.0, v + static_cast<double>(stats.samples)));
            } else {
                lower[i][j] = v / lower[j][j];
                rhs -= lower[i][j] * x[j];
            }
        }
        x[i] = rhs / lower[i][i];
    }
    for (size_t i = count; i-- > 0;) {
        for (size_t j = i + 1; j < count; ++j) {
            x[i] -= lower[j][i] * x[j];
        }
        x[i] /= lower[i][i];
        int const low = wiener_ns_min(chroma, static_cast<int>(i));
        int const high = low + pow2(wiener_ns_k(chroma, static_cast<int>(i))) - 1;
        coeff[i] = static_cast<int16_t>(
            std::clamp(std::round(x[i]), static_cast<double>(low), static_cast<double>(high))
        );
    }
    double best = stats.delta(coeff, count);
    for (size_t i = 0; i < count; ++i) {
        for (int const step : {-1, 1}) {
            auto next = coeff;
            next[i] = static_cast<int16_t>(next[i] + step);
            if (wiener_ns_coeffs_valid(chroma, next)) {
                double const error = stats.delta(next, count);
                if (error < best) {
                    coeff = next;
                    best = error;
                }
            }
        }
    }
    return best < 0 ? coeff : WienerNsCoeffs{};
}

// A rate estimate for the coefficient subset and its signed subexponential codes
// predicted from zero. A match with a previous class needs only its index and flag.
[[nodiscard]] int coefficient_bits(WienerNsCoeffs const& coeff, bool chroma) {
    if (coeff == WienerNsCoeffs{}) {
        return 0;
    }
    int const subset = wiener_ns_subset(chroma, coeff);
    auto const& present = wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
    int bits = std::min(subset + 1, wiener_ns_subset_count(chroma) - 1);
    bool const symmetric = chroma && subset != 0 && wiener_ns_symmetric(coeff);
    if (chroma && subset != 0) {
        ++bits;
    }
    for (int j = 0; j < wiener_ns_coeff_count(chroma); ++j) {
        auto const index = static_cast<size_t>(j);
        if (present[index] == 0) {
            continue;
        }
        int const k = wiener_ns_k(chroma, j);
        int const v = std::abs(coeff[index]) * 2;
        bits += k - 2 + static_cast<int>(v >= pow2(k - 3)) + static_cast<int>(v >= pow2(k - 2));
        if (symmetric && j >= wiener_ns_short_coeffs) {
            ++j;
        }
    }
    return bits;
}

struct WienerFit {
    WienerNsCoeffs filter{};
    double cost = 0;
};

struct Solver {
    bool chroma;
    double lambda;

    [[nodiscard]] WienerFit fit(WienerStats const& stats) const {
        WienerFit best;
        auto const full = static_cast<size_t>(wiener_ns_coeff_count(chroma));
        for (size_t const count : {size_t{wiener_ns_short_coeffs}, full}) {
            auto const filter = solve(stats, chroma, count);
            double const cost =
                stats.delta(filter, count) + (lambda * coefficient_bits(filter, chroma));
            if (cost < best.cost) {
                best = {.filter = filter, .cost = cost};
            }
        }
        return best;
    }
};

// AV2 subclass lookup: classes share one filter, and a later class codes a match.
// Only pairs that touch a changed group need another solve. A new switch mask clears the cache.
[[nodiscard]] WienerNsFrameFilters merge_classes(Groups& groups, uint8_t count, Solver solver) {
    std::array<WienerFit, wiener_ns_classes> models{};
    ClassMap owner{};
    std::ranges::iota(owner, uint8_t{0});
    for (size_t i = 0; i < count; ++i) {
        models[i] = solver.fit(groups[i]);
    }
    std::array<std::array<std::optional<WienerFit>, wiener_ns_classes>, wiener_ns_classes> cache{};
    for (;;) {
        double best = 0;
        WienerFit merged;
        size_t a = 0;
        size_t b = 0;
        for (size_t i = 0; i < count; ++i) {
            if (owner[i] != i || groups[i].samples == 0) {
                continue;
            }
            for (size_t j = i + 1; j < count; ++j) {
                if (owner[j] != j || groups[j].samples == 0) {
                    continue;
                }
                auto& pair = cache[i][j];
                if (!pair) {
                    auto combined = groups[i];
                    combined.add(groups[j]);
                    pair = solver.fit(combined);
                }
                double const change = pair->cost - models[i].cost - models[j].cost;
                if (change < best) {
                    a = i;
                    b = j;
                    best = change;
                    merged = *pair;
                }
            }
        }
        if (a == b) {
            break;
        }
        groups[a].add(groups[b]);
        models[a] = merged;
        for (size_t i = 0; i < count; ++i) {
            if (owner[i] == b) {
                owner[i] = static_cast<uint8_t>(a);
            }
            cache[std::min(i, a)][std::max(i, a)].reset();
        }
    }
    WienerNsFrameFilters result{.num_classes = count};
    for (size_t i = 0; i < count; ++i) {
        auto& cls = result.classes[i];
        cls.coeffs = models[owner[i]].filter;
        if (owner[i] != i) {
            cls.match_index = static_cast<uint8_t>(owner[i] + 1);
        }
    }
    return result;
}

// Each of the eight lookup tables coarsens the next one in every filter set.
[[nodiscard]] ClassMap class_map(size_t finest, int count, int set) {
    auto const from = pc_wiener_sub_classifier(static_cast<int>(finest), set);
    auto const to = pc_wiener_sub_classifier(count, set);
    ClassMap map{};
    for (size_t i = 0; i < from.size(); ++i) {
        map[from[i]] = to[i];
    }
    for (size_t i = 0; i < from.size(); ++i) {
        NY_ASSERT(map[from[i]] == to[i]);
    }
    return map;
}

struct WienerPlaneDecision {
    PlaneStats& data;
    LrPlaneParams& output;
    Solver solver{};
    int set{};
    double best = 0;
    std::optional<WienerNsFrameFilters> filters;
    std::optional<uint8_t> reference;
    RestorationType type = RestorationType::None;

    bool evaluate(
        WienerNsFrameFilters const* trial,
        ClassMap const& map,
        std::optional<uint8_t> reuse,
        int bits
    );
    void refit(uint8_t count);
};

// Unit choices use the linear filter error and the measured PC correction. Charge
// the second switch only for a plane that actually needs both restoration tools.
bool WienerPlaneDecision::evaluate(
    WienerNsFrameFilters const* trial,
    ClassMap const& map,
    std::optional<uint8_t> reuse,
    int bits
) {
    bool changed = false;
    bool wiener = false;
    bool pc = false;
    double error = 0;
    size_t active = 0;
    auto const taps_used = static_cast<size_t>(wiener_ns_coeff_count(solver.chroma));
    for (size_t u = 0; u < data.switches.size(); ++u) {
        double delta = 0;
        if (trial != nullptr) {
            for (size_t c = 0; c < data.classes; ++c) {
                auto const& stats = data.stats[(u * data.classes) + c];
                delta += stats.delta(trial->classes[map[c]].coeffs, taps_used);
            }
        }
        RestorationType mode = delta < 0 ? RestorationType::WienerNonsep : RestorationType::None;
        delta = std::min(0.0, delta);
        auto const fixed = static_cast<double>(data.pc_delta[u]);
        if (output.frame_type != RestorationType::WienerNonsep && fixed < delta) {
            delta = fixed;
            mode = RestorationType::PcWiener;
        }
        error += delta;
        wiener |= mode == RestorationType::WienerNonsep;
        pc |= mode == RestorationType::PcWiener;
        active += mode == RestorationType::None ? 0U : 1U;
        changed |= data.switches[u] != mode;
        data.switches[u] = mode;
    }
    double const rate = static_cast<double>(data.switches.size() + (wiener && pc ? active : 0))
                        + (wiener ? bits : 0) + 3;
    double const cost = error + (solver.lambda * rate);
    if (cost < best) {
        best = cost;
        type = pc ? RestorationType::Switchable : RestorationType::WienerNonsep;
        if (!wiener) {
            type = RestorationType::PcWiener;
        }
        reference = wiener ? reuse : std::nullopt;
        filters = wiener && trial != nullptr ? std::optional(*trial) : std::nullopt;
        for (size_t u = 0; u < data.switches.size(); ++u) {
            output.units[u] = {.type = data.switches[u]};
        }
    }
    return changed && wiener;
}

void WienerPlaneDecision::refit(uint8_t count) {
    ClassMap const map = class_map(data.classes, count, set);
    std::ranges::fill(data.switches, RestorationType::WienerNonsep);
    for (int iteration = 0; iteration < 5; ++iteration) {
        Groups groups{};
        for (size_t u = 0; u < data.switches.size(); ++u) {
            if (data.switches[u] != RestorationType::WienerNonsep) {
                continue;
            }
            for (size_t c = 0; c < data.classes; ++c) {
                groups[map[c]].add(data.stats[(u * data.classes) + c]);
            }
        }
        auto const trial = merge_classes(groups, count, solver);
        int bits = (solver.chroma ? 2 : 5);
        for (size_t c = 0; c < count; ++c) {
            auto const& cls = trial.classes[c];
            bits += 2 + std::bit_width(static_cast<unsigned>(c));
            if (cls.match_index == 0) {
                bits += coefficient_bits(cls.coeffs, solver.chroma);
            }
        }
        if (!evaluate(&trial, map, std::nullopt, bits)) {
            break;
        }
    }
}

void choose_plane(LoopRestorationSearch& search, PictureControl& picture, size_t p) {
    auto& params = picture.coding->filters.params;
    auto& lr = params.restoration_units;
    auto& output = lr.planes[p];
    auto& data = search.planes[p];
    if (output.units.empty()) {
        return;
    }
    // Distortion covers a fraction of the samples. Scale the rate by that fraction too.
    int const step = sample_step(search.level);
    double const lambda =
        static_cast<double>(picture.rdmult) / (16 * pow2(rd_dist_shift) * step * step);
    int const set = pc_wiener_filter_set_index(lr.base_q_idx);
    WienerPlaneDecision decision{
        .data = data,
        .output = output,
        .solver = {.chroma = p != 0, .lambda = lambda},
        .set = set,
        .filters = {},
        .reference = {},
    };
    if (output.frame_type != RestorationType::WienerNonsep) {
        decision.evaluate(nullptr, {}, std::nullopt, 0);
    }
    if (output.frame_type != RestorationType::PcWiener) {
        auto const& derived = picture.frame.derived;
        for (uint8_t i = 0; i < derived.num_total_refs; ++i) {
            if (derived.order_hints[i] == restricted_order_hint) {
                continue;
            }
            auto const& saved = picture.references[i]->saved_wiener;
            auto const& trial = p != 0 && !saved[p] ? saved[3 - p] : saved[p];
            if (trial) {
                auto const map = class_map(data.classes, trial->num_classes, set);
                decision.evaluate(
                    &*trial,
                    map,
                    i,
                    2 + std::bit_width(static_cast<unsigned>(derived.num_total_refs - 1))
                );
            }
        }
        constexpr std::array<uint8_t, 8> counts{1, 2, 3, 4, 6, 8, 12, 16};
        for (uint8_t const count : counts) {
            if (count <= data.classes) {
                decision.refit(count);
            }
        }
    }
    output.frame_type = decision.type;
    params.restoration.types[p] = decision.type;
    output.frame_filters_on = decision.filters.has_value();
    params.restoration.temporal_ref[p] = decision.reference;
    params.restoration.frame_filters[p] = decision.filters;
    if (decision.type == RestorationType::None) {
        output.units.clear();
        output.unit_rows = 0;
        output.unit_cols = 0;
    }
    if (decision.filters) {
        if (p == 0) {
            lr.num_filter_classes = decision.filters->num_classes;
        }
        for (size_t i = 0; i < decision.filters->num_classes; ++i) {
            output.frame_filters[i] = decision.filters->classes[i].coeffs;
        }
    }
}

} // namespace

void prepare_restoration_search(PictureControl& picture, uint8_t level) {
    auto& state = picture.coding->filters;
    auto& search = state.restoration_search;
    search.level = level;
    if (level == 0) {
        return;
    }
    auto const& derived = picture.frame.derived;
    constexpr std::array<size_t, 4> levels{0, 1, 4, 16};
    size_t finest = levels[level];
    for (size_t i = 0; i < derived.num_total_refs; ++i) {
        auto const& saved = picture.references[i]->saved_wiener;
        auto& slots = picture.frame.context.slots;
        auto const& ref = slots[derived.ref_frame_idx[i]];
        if (!ref) {
            std::unreachable();
        }
        auto const counter = ref->counter;
        for (auto& slot : slots) {
            if (slot && slot->counter == counter) {
                slot->frame_filters = saved;
            }
        }
        auto const& luma = saved[0];
        if (luma) {
            finest = std::max<size_t>(finest, luma->num_classes);
        }
    }
    for (size_t p = 0; p < search.planes.size(); ++p) {
        auto& plane = search.planes[p];
        auto const count = state.params.restoration_units.planes[p].units.size();
        plane.classes = p == 0 ? finest : 1;
        plane.stats.assign(plane.classes * count, {});
        plane.pc_delta.assign(count, 0);
        plane.switches.resize(count);
    }
}

void LoopRestorationSearch::measure(
    SequenceControl const& sequence,
    PictureControl const& picture,
    int row,
    RestorationScratch& scratch
) {
    auto const& state = picture.coding->filters;
    LrAnalysis const input{
        .cdef = state.cdef_frame,
        .boundaries = state.lr_boundaries,
        .params = state.params.restoration_units,
        .blocks =
            {
                .tx_skip =
                    {
                        state.facts.tx_skip.data(),
                        sequence.mi_cols,
                        sequence.mi_cols,
                        sequence.mi_rows,
                    },
                .luma_lossless = {},
                .chroma_lossless = {},
            },
        .kernels = restoration_kernels(*sequence.kernels),
    };
    visit_lr_regions(input, scratch, row, sequence.sb_rows, [&](LrRegion const& region) {
        measure_region(
            planes[static_cast<size_t>(region.plane)],
            region,
            picture.source.coded_plane(region.plane),
            input.params,
            sample_step(level)
        );
    });
}

void LoopRestorationSearch::decide(SequenceControl const& /*sequence*/, PictureControl& picture) {
    auto& header = picture.coding->filters.params.restoration;
    if (level != 0) {
        for (size_t p = 0; p < planes.size(); ++p) {
            choose_plane(*this, picture, p);
        }
        if (header.types[0] == RestorationType::None) {
            header.luma_unit_shift = 3;
        }
        if (header.types[1] == RestorationType::None && header.types[2] == RestorationType::None) {
            header.chroma_unit_shift = 3;
        }
    }
    if (picture.reference) {
        auto& saved = picture.reference->saved_wiener;
        saved = header.frame_filters;
        for (auto& plane : saved) {
            if (plane) {
                for (auto& cls : plane->classes) {
                    cls.match_index = 0;
                }
            }
        }
    }
}

} // namespace nyav2
