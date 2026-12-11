// Rate-distortion optimised quantization: properties of the searches.
//
//  - Every result is codable, its dequantised coefficients are the decoder's (replayed here with
//    the spec's TCQ state table, independently of the library's replay), and its rate,
//    distortion and cost are the exact ones of the levels it returns.
//  - A search never costs more than plain rounding with the same offsets, nor than the all-zero
//    block: every transform size, type class, plane, 8 and 10 bits, every quantizer range, with
//    and without matrices, TCQ and parity hiding, and every speed option.
//  - Where the search's contexts are exact (TCQ with per-state views, and the plain search
//    without parity hiding), the rate the search accumulated equals the exact rate of its path.
//  - Exhaustive optimum on 4x4 blocks with a few coefficients: every level assignment near the
//    rounded one, costed exactly. The report gives how often each mode finds the optimum and the
//    mean and worst excess; the bounds below are tested.
//  - Determinism (a dirty workspace changes nothing) and no allocation in the searches.
//
// `--bench` runs the micro-benchmark per transform size and mode against `quantize_b`.

#include "Codec/rdoq.hpp"
#include "Common/block_size.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/scan.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
std::atomic<long> allocations{0};
} // namespace

// Counting allocator: every allocation of the process passes here. GCC cannot see that the
// replaced new and delete pair malloc with free.
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    std::abort();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t /*size*/) noexcept {
    std::free(p);
}

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace {

using namespace nyav2;
using Rng = std::mt19937;

// AV2 spec 5.20.7.27 `Tcq_Next_State[state][level & 1]`; a state's quantizer is its bit 1
// (spec 7.14.4).
constexpr std::array<std::array<int, 2>, rdoq_tcq_states> spec_next_state{
    {
        {0, 4},
        {4, 0},
        {1, 5},
        {5, 1},
        {6, 2},
        {2, 6},
        {7, 3},
        {3, 7},
    },
};

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

double uniform(Rng& rng) {
    return static_cast<double>(rng()) / 4294967296.0;
}

// Rate tables of the default CDFs of one qindex.
struct RateEnv {
    std::unique_ptr<FrameContext> fc = std::make_unique<FrameContext>();
    std::unique_ptr<CoeffRateTables> tables = std::make_unique<CoeffRateTables>();

    explicit RateEnv(int const qindex) {
        init_default(*fc, qindex, false);
        static_cast<void>(tables->refresh(*fc));
    }
};

RateEnv const& rate_env(int const qindex) {
    // Four buckets of AVM's TOKEN_CDF_Q_CTXS; one table set each is enough.
    static std::map<int, std::unique_ptr<RateEnv>> envs;
    int bucket = 220;
    for (auto const [limit, value] :
         {std::pair{90, 60}, std::pair{140, 120}, std::pair{190, 160}}) {
        if (qindex <= limit) {
            bucket = value;
            break;
        }
    }
    auto& slot = envs[bucket];
    if (!slot) {
        slot = std::make_unique<RateEnv>(bucket);
    }
    return *slot;
}

QmSet const& qm_set() {
    static QmSet const set = QmSet::init(3);
    return set;
}

// avm-enc's rdmult for a plane: av2_compute_rd_mult_based_on_qindex (all intra) and
// av2_compute_rdmult_for_plane with sharpness 0 and no AQ (rshift 2).
int64_t avm_rdmult(int const qindex, BitDepth const depth, int const plane, bool const is_inter) {
    int64_t const q = build_quantizer(qindex, depth, {}).planes[0].dequant[0];
    int64_t rdmult = ((q * q * 80 / 32) + 32) >> 6;
    if (depth == BitDepth::Ten) {
        rdmult = (rdmult + 8) >> 4;
    } else if (depth == BitDepth::Twelve) {
        rdmult = (rdmult + 128) >> 8;
    }
    rdmult = std::max<int64_t>(rdmult, 1);
    constexpr std::array<std::array<int, 2>, 2> plane_rd_mult{{{17, 13}, {16, 10}}};
    int const factor = plane_rd_mult[is_inter ? 1 : 0][plane > 0 ? 1 : 0]
                       << (2 * (bit_count(depth) - 8));
    return std::clamp<int64_t>(((rdmult * factor) + 2) >> 2, 0, (int64_t{1} << 32) - 1);
}

// One transform block and everything around it.
// The kernels of this machine (or of NYAV2_CPU_LEVEL), chosen once: the micro-benchmark
// builds a block per call.
KernelTable const& kernels() {
    static KernelTable const& table = select_kernel_table();
    return table;
}

struct Case {
    TxSize size = TxSize::Tx4x4;
    TxType type = TxType::DctDct;
    int plane = 0;
    BitDepth depth = BitDepth::Eight;
    int qindex = 100;
    bool is_inter = false;
    bool allow_tcq = false;
    bool allow_parity_hiding = false;
    int qm_level = -1; // -1: no matrix
    BlockSize plane_bsize = BlockSize::Block64x64;
    std::array<uint8_t, 16> above{};
    std::array<uint8_t, 16> left{};
    std::vector<Coeff> coeff;
    std::vector<uint8_t> rounding; // empty: uniform
    uint8_t uniform_rounding = round_to_nearest;
    double rdmult_scale = 1.0;

    // Derived by `prepare`.
    PlaneQuantizer quantizer;
    std::span<QmVal const> forward;
    std::span<QmVal const> inverse;
    CoeffRateContext ctx;
    int64_t rdmult = 0;

    [[nodiscard]] int count() const {
        return txb_width(size) * txb_height(size);
    }

    [[nodiscard]] CoeffBlock syntax(std::span<Coeff const> levels) const {
        return {
            .coeffs = levels,
            .tx_size = size,
            .tx_type = type,
            .plane = plane,
            .plane_bsize = plane_bsize,
            .neighbours =
                {
                    .above = std::span{above}.first(static_cast<size_t>(tx_width_unit(size))),
                    .left = std::span{left}.first(static_cast<size_t>(tx_height_unit(size))),
                },
            .eob_u_nonzero = plane == 2,
            .flags = {
                .is_inter = is_inter,
                .fsc_mode = false,
                .enable_fsc = false,
                .lossless = false,
                .allow_tcq = allow_tcq,
                .allow_parity_hiding = allow_parity_hiding,
            },
        };
    }

    void prepare() {
        coeff.resize(static_cast<size_t>(count()), 0);
        quantizer = build_quantizer(qindex, depth, {}).planes[static_cast<size_t>(plane)];
        forward = {};
        inverse = {};
        if (qm_level >= 0 && tx_class(type) == TxClass::Class2d && type != TxType::Idtx) {
            TxSize const coded = coded_tx_size(size);
            forward = qm_set().qmatrix(qm_level, plane, coded);
            inverse = qm_set().iqmatrix(qm_level, plane, coded);
        }
        ctx = coeff_rate_context(*rate_env(qindex).tables, syntax(coeff));
        rdmult = static_cast<int64_t>(
            static_cast<double>(avm_rdmult(qindex, depth, plane, is_inter)) * rdmult_scale
        );
        rdmult = std::clamp<int64_t>(rdmult, 0, (int64_t{1} << 32) - 1);
    }

    [[nodiscard]] RdoqBlock block() const {
        return {
            .coeff = coeff,
            .quant =
                {
                    .quantizer = quantizer,
                    .log_scale = tx_scale(size),
                    .matrices = {.forward = forward, .inverse = inverse},
                },
            .depth = depth,
            .syntax = syntax(coeff),
            .rate = &ctx,
            .rdmult = rdmult,
            .rounding = {.per_position = rounding, .uniform = uniform_rounding},
            .kernels = &kernels(),
        };
    }

    // One level step in coefficient units at `pos` (the dequantised value of level 1).
    [[nodiscard]] double step_at(int const pos) const {
        int32_t const step = dequant_step(quantizer.dequant, pos, inverse);
        return static_cast<double>(step)
               / static_cast<double>(1 << (quant_table_bits + tx_scale(size)));
    }
};

constexpr std::array<TxType, 16> all_types{
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::AdstAdst,
    TxType::FlipadstDct,
    TxType::DctFlipadst,
    TxType::FlipadstFlipadst,
    TxType::AdstFlipadst,
    TxType::FlipadstAdst,
    TxType::Idtx,
    TxType::VDct,
    TxType::HDct,
    TxType::VAdst,
    TxType::HAdst,
    TxType::VFlipadst,
    TxType::HFlipadst,
};

// Coefficient shapes.
enum class Shape : uint8_t {
    Decaying, // levels decaying along the scan, as residuals give
    Sparse, // a few coefficients anywhere
    Boundary, // every coefficient near a rounding decision
    Large, // levels in the escape range
    Extreme, // the largest magnitudes of the bit depth
};

void fill(Rng& rng, Case& k, Shape const shape) {
    int const n = k.count();
    k.coeff.assign(static_cast<size_t>(n), 0);
    auto const scan = scan_order(k.size, k.type).scan;
    int const limit = (1 << (bit_count(k.depth) + 8)) - 1;
    auto const put = [&](int const c, double const level) {
        int const pos = scan[static_cast<size_t>(c)];
        double const value = level * k.step_at(pos);
        auto magnitude = static_cast<int64_t>(std::llround(value));
        magnitude = std::min<int64_t>(magnitude, limit);
        k.coeff[static_cast<size_t>(pos)] = static_cast<Coeff>(coin(rng) ? -magnitude : magnitude);
    };
    switch (shape) {
    case Shape::Decaying: {
        int const end = 1 + below(rng, n);
        double const top = 0.5 + (uniform(rng) * 12.0);
        for (int c = 0; c < end; ++c) {
            double const decay = 1.0 - (static_cast<double>(c) / end);
            if (coin(rng, 30)) {
                continue;
            }
            put(c, top * decay * decay * uniform(rng) * 1.6);
        }
        break;
    }
    case Shape::Sparse: {
        int const count = 1 + below(rng, 6);
        for (int i = 0; i < count; ++i) {
            put(below(rng, n), 0.3 + (uniform(rng) * 4.0));
        }
        break;
    }
    case Shape::Boundary: {
        int const end = 1 + below(rng, std::min(n, 64));
        for (int c = 0; c < end; ++c) {
            // Halfway between two levels (or between TCQ points), give or take a little.
            double const base = below(rng, 6) + (below(rng, 4) * 0.25) + 0.5;
            put(c, base + ((uniform(rng) - 0.5) * 0.02));
        }
        break;
    }
    case Shape::Large: {
        int const end = 1 + below(rng, std::min(n, 48));
        for (int c = 0; c < end; ++c) {
            put(c, 10.0 + (uniform(rng) * 400.0));
        }
        break;
    }
    case Shape::Extreme: {
        int const end = 1 + below(rng, n);
        for (int c = 0; c < end; ++c) {
            int const pos = scan[static_cast<size_t>(c)];
            k.coeff[static_cast<size_t>(pos)] = coin(rng) ? -limit : limit;
        }
        break;
    }
    }
}

// Half decaying, then sparse, boundary, large and a few extreme.
Shape random_shape(Rng& rng) {
    int const r = below(rng, 100);
    for (auto const [limit, shape] : {
             std::pair{50, Shape::Decaying},
             std::pair{70, Shape::Sparse},
             std::pair{85, Shape::Boundary},
             std::pair{96, Shape::Large},
         }) {
        if (r < limit) {
            return shape;
        }
    }
    return Shape::Extreme;
}

Case random_case(Rng& rng, BitDepth const depth, TxSize const size, int const qindex) {
    Case k;
    k.size = size;
    k.depth = depth;
    k.qindex = qindex;
    k.plane = coin(rng, 60) ? 0 : 1 + below(rng, 2);
    k.is_inter = coin(rng, 30);
    k.type = all_types[static_cast<size_t>(below(rng, 16))];
    if (k.plane > 0 && coin(rng, 70)) {
        k.type = TxType::DctDct;
    }
    int const mode = below(rng, 3);
    k.allow_tcq = mode == 1;
    k.allow_parity_hiding = mode == 2;
    k.qm_level = coin(rng, 30) ? below(rng, qm_data_level_count) : -1;
    k.plane_bsize = static_cast<BlockSize>(below(rng, static_cast<int>(block_size_count)));
    for (auto& v : k.above) {
        v = static_cast<uint8_t>(below(rng, 8) | (below(rng, 3) << 3));
    }
    for (auto& v : k.left) {
        v = static_cast<uint8_t>(below(rng, 8) | (below(rng, 3) << 3));
    }
    if (coin(rng, 30)) {
        k.uniform_rounding = static_cast<uint8_t>(40 + below(rng, 100));
    }
    if (coin(rng, 15)) {
        k.rounding.resize(static_cast<size_t>(k.count()));
        for (auto& r : k.rounding) {
            r = static_cast<uint8_t>(below(rng, 256));
        }
    }
    k.rdmult_scale = coin(rng, 20) ? std::pow(2.0, (uniform(rng) * 8.0) - 4.0) : 1.0;
    // Quantizer matrices exist for the 2D transforms only; `prepare` drops them otherwise.
    k.prepare();
    fill(rng, k, random_shape(rng));
    k.prepare();
    return k;
}

// The decoder's reconstruction, written from the spec (7.14.4) with the spec's state
// machine rather than the library's replay.
std::vector<Coeff> decoder_reconstruction(Case const& k, std::span<Coeff const> levels) {
    auto const scan = scan_order(k.size, k.type).scan;
    bool const tcq = k.ctx.use_tcq;
    int eob = 0;
    for (int c = 0; c < k.count(); ++c) {
        if (levels[static_cast<size_t>(scan[static_cast<size_t>(c)])] != 0) {
            eob = c + 1;
        }
    }
    std::vector<Coeff> out(static_cast<size_t>(k.count()), 0);
    int state = 0;
    for (int c = eob - 1; c >= 0; --c) {
        int const pos = scan[static_cast<size_t>(c)];
        int32_t const level = std::abs(levels[static_cast<size_t>(pos)]);
        if (level != 0) {
            int32_t index = level;
            if (tcq) {
                // AVM tcq_quant: a bool, so quantizer 1 takes 2 * level - 1.
                int const qx = (state >> 1) & 1;
                index = std::max(0, (level << 1) - qx);
            }
            out[static_cast<size_t>(pos)] = dequantize_coefficient(
                levels[static_cast<size_t>(pos)] < 0 ? -index : index,
                dequant_step(k.quantizer.dequant, pos, k.inverse),
                tx_scale(k.size) + (tcq ? 1 : 0),
                k.depth
            );
        }
        if (tcq) {
            state = spec_next_state[static_cast<size_t>(state)][static_cast<size_t>(level & 1)];
        }
    }
    return out;
}

int64_t distortion(Case const& k, std::span<Coeff const> dq) {
    int64_t d = 0;
    for (size_t i = 0; i < dq.size(); ++i) {
        int64_t const e = (int64_t{k.coeff[i]} - dq[i]) * (int64_t{1} << tx_scale(k.size));
        d += e * e;
    }
    return d;
}

// The exact cost of `levels`, or nothing when the syntax cannot carry them.
struct Exact {
    bool codable = false;
    int64_t cost = 0;
    Rate rate;
    int64_t dist = 0;
};

Exact exact_cost(Case const& k, std::span<Coeff const> levels) {
    Exact e;
    CoeffBlock const b = k.syntax(levels);
    if (!is_codable(b)) {
        return e;
    }
    e.codable = true;
    e.rate = coeff_rate(*rate_env(k.qindex).tables, b).total();
    e.dist = distortion(k, decoder_reconstruction(k, levels));
    e.cost = rd_cost(k.rdmult, e.rate, e.dist);
    return e;
}

struct Outputs {
    std::vector<Coeff> q;
    std::vector<Coeff> dq;
    RdoqResult result;
};

Outputs run_search(
    Case const& k,
    RdoqOptions const& options,
    RdoqWorkspace& work,
    RdoqSink* sink = nullptr
) {
    Outputs o;
    o.q.assign(static_cast<size_t>(k.count()), 7);
    o.dq.assign(static_cast<size_t>(k.count()), 7);
    QuantOutput const out{.qcoeff = o.q, .dqcoeff = o.dq};
    o.result = k.ctx.use_tcq ? tcq_quantize(k.block(), options, work, out, sink)
                             : rdoq_quantize(k.block(), options, work, out, sink);
    return o;
}

Outputs run_rounding(Case const& k) {
    Outputs o;
    o.q.assign(static_cast<size_t>(k.count()), 7);
    o.dq.assign(static_cast<size_t>(k.count()), 7);
    o.result = round_levels(k.block(), {.qcoeff = o.q, .dqcoeff = o.dq});
    return o;
}

// Checks one result against an exact recomputation. Returns its exact cost.
int64_t check_result(Case const& k, Outputs const& o) {
    Exact const e = exact_cost(k, o.q);
    CHECK(e.codable);
    CHECK(o.dq == decoder_reconstruction(k, o.q));
    CHECK(o.result.rate.total() == e.rate);
    CHECK(o.result.distortion == e.dist);
    CHECK(o.result.cost == e.cost);
    CHECK(o.result.eob == non_zero_range(o.q, k.ctx.scan.scan).end);
    return e.cost;
}

std::vector<RdoqOptions> option_sets() {
    return {
        {},
        {
            .candidates = 1,
            .search_positions = 0,
            .exact_tcq_contexts = true,
            .parity_candidates = 4,
        },
        {
            .candidates = 2,
            .search_positions = 8,
            .exact_tcq_contexts = false,
            .parity_candidates = 0,
            .refine_positions = 1024,
        },
        {
            .candidates = 1,
            .search_positions = 3,
            .exact_tcq_contexts = false,
            .parity_candidates = 16,
            .refine_positions = 0,
        },
    };
}

// Never worse than rounding, exactness of results and of the search's own estimate.
void check_properties() {
    Rng rng(20261209); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto const work_owner = std::make_unique<RdoqWorkspace>();
    RdoqWorkspace& work = *work_owner;
    auto const options = option_sets();
    int cases = 0;
    int tcq_cases = 0;
    int hidden_cases = 0;
    int qm_cases = 0;
    int estimate_checked = 0;
    int estimate_equal = 0;
    std::array<int, 3> choices{};
    int better_than_rounding = 0;
    int rounding_codable = 0;
    double saving = 0;
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (size_t s = 0; s < tx_size_count; ++s) {
            auto const size = static_cast<TxSize>(s);
            for (int range = 0; range < 4; ++range) {
                for (int i = 0; i < 60; ++i) {
                    int const top = max_qindex(depth);
                    int const qindex =
                        std::clamp((range * top / 4) + below(rng, (top / 4) + 1), 1, top);
                    Case const k = random_case(rng, depth, size, qindex);
                    Outputs const rounding = run_rounding(k);
                    Exact const r = exact_cost(k, rounding.q);
                    CHECK(rounding.dq == decoder_reconstruction(k, rounding.q));
                    if (r.codable) {
                        ++rounding_codable;
                        CHECK(rounding.result.cost == r.cost);
                    } else {
                        CHECK(rounding.result.cost == rdoq_no_cost);
                    }
                    std::vector<Coeff> const zero(static_cast<size_t>(k.count()), 0);
                    int64_t const zero_cost = exact_cost(k, zero).cost;
                    for (size_t o = 0; o < options.size(); ++o) {
                        Outputs const out = run_search(k, options[o], work);
                        int64_t const cost = check_result(k, out);
                        CHECK(cost <= zero_cost);
                        if (r.codable) {
                            CHECK(cost <= r.cost);
                            if (o == 0) {
                                better_than_rounding += static_cast<int>(cost < r.cost);
                                saving += r.cost > 0 ? static_cast<double>(r.cost - cost)
                                                           / static_cast<double>(r.cost)
                                                     : 0.0;
                            }
                        }
                        if (o == 0) {
                            ++choices[static_cast<size_t>(out.result.choice)];
                        }
                        // The search's own rate is exact where its contexts are.
                        bool const exact_contexts =
                            k.ctx.use_tcq ? options[o].exact_tcq_contexts : !k.allow_parity_hiding;
                        if (exact_contexts && out.result.search_exact.value != 0) {
                            ++estimate_checked;
                            estimate_equal += static_cast<int>(
                                out.result.search_estimate == out.result.search_exact
                            );
                        }
                    }
                    ++cases;
                    tcq_cases += static_cast<int>(k.ctx.use_tcq);
                    hidden_cases += static_cast<int>(
                        k.allow_parity_hiding && k.plane == 0
                        && hidden_parity(k.syntax(rounding.q), k.ctx.scan.scan, rounding.result.eob)
                               .is_hidden
                    );
                    qm_cases += static_cast<int>(!k.inverse.empty());
                }
            }
        }
    }
    CHECK(estimate_checked > 1000);
    CHECK(estimate_equal == estimate_checked);
    CHECK(tcq_cases > 1000);
    CHECK(hidden_cases > 500);
    CHECK(qm_cases > 1000);
    CHECK(choices[0] > 0);
    CHECK(choices[2] > 0);
    std::println(
        "properties: {} blocks ({} TCQ, {} with hidden parity, {} with matrices) x {} option sets; "
        "search beat rounding on {} of {} codable roundings, mean saving {:.2f}%; "
        "returned search {} rounding {} all-zero {}; search estimate exact on {} of {}",
        cases,
        tcq_cases,
        hidden_cases,
        qm_cases,
        options.size(),
        better_than_rounding,
        rounding_codable,
        100.0 * saving / std::max(rounding_codable, 1),
        choices[0],
        choices[1],
        choices[2],
        estimate_equal,
        estimate_checked
    );
}

// ---------------------------------------------------------------------------------------------
// Exhaustive optimum.

struct ModeStats {
    std::string name;
    int blocks = 0;
    int optimal = 0;
    double excess_sum = 0;
    double worst = 0;

    void add(int64_t const cost, int64_t const optimum) {
        ++blocks;
        double const excess =
            optimum > 0 ? static_cast<double>(cost - optimum) / static_cast<double>(optimum) : 0.0;
        optimal += static_cast<int>(cost == optimum);
        excess_sum += excess;
        worst = std::max(worst, excess);
    }

    [[nodiscard]] double mean() const {
        return blocks > 0 ? excess_sum / blocks : 0.0;
    }
};

// The cheapest codable assignment of levels near the rounded ones: each coefficient that is not
// zero takes 0 or a level within [floor(u) - 1, floor(u) + 2] (u its value in level steps).
// With TCQ the coefficients of the first `tcq_span` scan positions that are zero take 0 or 1 as
// well (a level there can steer the state); every other coefficient is 0.
constexpr int tcq_span = 6;

int64_t exhaustive_optimum(Case const& k) {
    std::vector<int> positions;
    std::vector<std::vector<int32_t>> options;
    auto const scan = k.ctx.scan.scan;
    for (int c = 0; c < k.count(); ++c) {
        int const pos = scan[static_cast<size_t>(c)];
        Coeff const v = k.coeff[static_cast<size_t>(pos)];
        if (v == 0) {
            // Scan index 1 can hold a level 1 so that a block which cannot end at its DC alone
            // ends there.
            if ((k.ctx.use_tcq && c < tcq_span) || c == 1) {
                positions.push_back(pos);
                options.push_back({0, 1});
            }
            continue;
        }
        double const u = std::abs(static_cast<double>(v)) / k.step_at(pos);
        auto const f = static_cast<int32_t>(std::floor(u));
        std::vector<int32_t> levels{0};
        for (int32_t l = std::max(1, f - 1); l <= f + 2; ++l) {
            levels.push_back(v < 0 ? -l : l);
        }
        positions.push_back(pos);
        options.push_back(std::move(levels));
    }
    std::vector<Coeff> levels(static_cast<size_t>(k.count()), 0);
    int64_t best = std::numeric_limits<int64_t>::max();
    std::vector<size_t> choice(positions.size(), 0);
    while (true) {
        for (size_t i = 0; i < positions.size(); ++i) {
            levels[static_cast<size_t>(positions[i])] = options[i][choice[i]];
        }
        Exact const e = exact_cost(k, levels);
        if (e.codable && e.cost < best) {
            best = e.cost;
        }
        size_t i = 0;
        while (i < choice.size() && ++choice[i] == options[i].size()) {
            choice[i] = 0;
            ++i;
        }
        if (i == choice.size()) {
            break;
        }
    }
    return best;
}

struct Mode {
    std::string name;
    RdoqOptions options;
    bool tcq;
};

std::vector<Mode> exhaustive_modes() {
    return {
        {.name = "rdoq", .options = {}, .tcq = false},
        {
            .name = "rdoq, 2 candidates",
            .options =
                {
                    .candidates = 2,
                    .search_positions = 0,
                    .exact_tcq_contexts = true,
                    .parity_candidates = 4,
                },
            .tcq = false,
        },
        {
            .name = "rdoq, 1 candidate",
            .options =
                {
                    .candidates = 1,
                    .search_positions = 0,
                    .exact_tcq_contexts = true,
                    .parity_candidates = 4,
                },
            .tcq = false,
        },
        {
            .name = "rdoq, no parity tries",
            .options =
                {
                    .candidates = 3,
                    .search_positions = 0,
                    .exact_tcq_contexts = true,
                    .parity_candidates = 0,
                },
            .tcq = false,
        },
        {.name = "tcq", .options = {}, .tcq = true},
        {
            .name = "tcq, 2 candidates",
            .options =
                {
                    .candidates = 2,
                    .search_positions = 0,
                    .exact_tcq_contexts = true,
                    .parity_candidates = 4,
                },
            .tcq = true,
        },
        {
            .name = "tcq, shared contexts",
            .options =
                {
                    .candidates = 3,
                    .search_positions = 0,
                    .exact_tcq_contexts = false,
                    .parity_candidates = 4,
                },
            .tcq = true,
        },
        {
            .name = "tcq, 1 candidate",
            .options =
                {
                    .candidates = 1,
                    .search_positions = 0,
                    .exact_tcq_contexts = true,
                    .parity_candidates = 4,
                },
            .tcq = true,
        },
        {.name = "rdoq, no refinement", .options = {.refine_positions = 0}, .tcq = false},
    };
}

// A 4x4 luma block with a handful of coefficients (5 with parity hiding, so that it can apply),
// random or on rounding boundaries. Odd `i` use TCQ, every fourth parity hiding.
Case exhaustive_case(Rng& rng, int const i) {
    bool const tcq = (i & 1) != 0;
    bool const hidden = !tcq && (i % 4) == 0;
    Case k;
    k.size = TxSize::Tx4x4;
    k.depth = i % 3 == 0 ? BitDepth::Ten : BitDepth::Eight;
    k.qindex = 20 + below(rng, max_qindex(k.depth) - 20);
    k.plane = 0;
    k.type = coin(rng, 70) ? TxType::DctDct : TxType::AdstAdst;
    k.is_inter = coin(rng, 30);
    k.allow_tcq = tcq;
    k.allow_parity_hiding = hidden;
    k.rdmult_scale = std::pow(2.0, (uniform(rng) * 4.0) - 2.0);
    for (auto& v : k.above) {
        v = static_cast<uint8_t>(below(rng, 8));
    }
    k.prepare();
    k.coeff.assign(16, 0);
    auto const scan = scan_order(k.size, k.type).scan;
    std::vector<int> scan_indices;
    if (hidden) {
        // The DC and four of the next seven, so that the parity can be hidden.
        std::vector<int> pool{1, 2, 3, 4, 5, 6, 7};
        std::ranges::shuffle(pool, rng);
        scan_indices = {0, pool[0], pool[1], pool[2], pool[3]};
    } else {
        // With TCQ every position of the first `tcq_span` is enumerated, so the coefficients
        // stay there.
        int const count = 2 + below(rng, tcq ? 3 : 4);
        for (int j = 0; j < count; ++j) {
            scan_indices.push_back(below(rng, tcq ? tcq_span : 12));
        }
    }
    bool const boundary = coin(rng, 30);
    for (int const c : scan_indices) {
        int const pos = scan[static_cast<size_t>(c)];
        double const u = boundary ? below(rng, 4) + 0.5 + ((uniform(rng) - 0.5) * 0.05)
                                  : 0.2 + (uniform(rng) * 3.8);
        auto const m = static_cast<Coeff>(std::llround(u * k.step_at(pos)));
        k.coeff[static_cast<size_t>(pos)] = coin(rng) ? -m : m;
    }
    k.prepare();
    return k;
}

void print_stats(std::span<ModeStats const> const stats) {
    for (ModeStats const& s : stats) {
        std::println(
            "{:>22} {:>7} {:>8.1f}% {:>10.3f}% {:>10.2f}%",
            s.name,
            s.blocks,
            100.0 * s.optimal / std::max(s.blocks, 1),
            100.0 * s.mean(),
            100.0 * s.worst
        );
    }
}

void check_exhaustive() {
    Rng rng(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto const work_owner = std::make_unique<RdoqWorkspace>();
    RdoqWorkspace& work = *work_owner;
    std::vector<Mode> const modes = exhaustive_modes();
    std::vector<ModeStats> stats;
    std::vector<ModeStats> rounding_stats(2);
    rounding_stats[0].name = "rounding";
    rounding_stats[1].name = "tcq rounding";
    stats.reserve(modes.size());
    for (Mode const& m : modes) {
        stats.push_back({.name = m.name});
    }
    int beyond = 0;
    for (int i = 0; i < 2400; ++i) {
        bool const tcq = (i & 1) != 0;
        Case const k = exhaustive_case(rng, i);
        int64_t const optimum = exhaustive_optimum(k);
        if (optimum == std::numeric_limits<int64_t>::max()) {
            continue;
        }
        for (size_t m = 0; m < modes.size(); ++m) {
            if (modes[m].tcq != tcq) {
                continue;
            }
            Outputs const o = run_search(k, modes[m].options, work);
            int64_t const cost = check_result(k, o);
            if (cost < optimum) {
                // The TCQ search may put a level on a zero coefficient to steer the state, which
                // the enumeration leaves out.
                CHECK(tcq);
                ++beyond;
                stats[m].add(optimum, optimum);
            } else {
                stats[m].add(cost, optimum);
            }
        }
        Outputs const r = run_rounding(k);
        Exact const re = exact_cost(k, r.q);
        if (re.codable) {
            rounding_stats[tcq ? 1 : 0].add(std::max(re.cost, optimum), optimum);
        }
    }
    std::println("exhaustive optimum on 4x4 blocks (cost excess over the optimum):");
    std::println("{:>22} {:>7} {:>9} {:>11} {:>11}", "mode", "blocks", "optimal", "mean", "worst");
    print_stats(stats);
    print_stats(rounding_stats);
    std::println("tcq results below the enumerated optimum: {}", beyond);
    // The stated bounds, for the default options: RDOQ optimal on at least 90% of the blocks with
    // a mean excess below 0.3%, TCQ on at least 99% with a mean excess below 0.05%.
    CHECK(stats[0].blocks > 500);
    CHECK(stats[4].blocks > 500);
    CHECK(stats[0].optimal * 10 >= stats[0].blocks * 9);
    CHECK(stats[0].mean() < 0.003);
    CHECK(stats[4].optimal * 100 >= stats[4].blocks * 99);
    CHECK(stats[4].mean() < 0.0005);
}

// ---------------------------------------------------------------------------------------------
// The whole-block TCQ search (`tcq_block_quantize`).

Outputs run_block_search(Case const& k, RdoqWorkspace& work, RdoqSink* sink = nullptr) {
    Outputs o;
    o.q.assign(static_cast<size_t>(k.count()), 7);
    o.dq.assign(static_cast<size_t>(k.count()), 7);
    o.result = tcq_block_quantize(k.block(), work, {.qcoeff = o.q, .dqcoeff = o.dq}, sink);
    return o;
}

// The properties of every search on the TCQ blocks of the sweep of `check_properties`; the
// cost against the trellis with its default options; the 4x4 optimum; a dirty workspace and
// allocations.
// What the block search did over the sweep of `check_block_search_sweep`.
struct BlockSearchTally {
    int cases = 0;
    int qm_cases = 0;
    int better_than_rounding = 0;
    int rounding_codable = 0;
    int worse_than_trellis = 0;
    int better_than_trellis = 0;
    int differences = 0;
    long allocated = 0;
    std::array<int, 3> choices{};
    double block_total = 0;
    double trellis_total = 0;
};

// One block of the sweep: the properties of a result, and the tally.
void tally_block_search(
    Case const& k,
    RdoqWorkspace& work,
    RdoqWorkspace& dirty,
    BlockSearchTally& tally
) {
    Outputs const rounding = run_rounding(k);
    Exact const r = exact_cost(k, rounding.q);
    auto const n = static_cast<size_t>(k.count());
    std::vector<Coeff> const zero(n, 0);
    std::vector<Coeff> q(n);
    std::vector<Coeff> dq(n);
    RdoqBlock const block = k.block();
    long const before = allocations.load();
    static_cast<void>(tcq_block_quantize(block, work, {.qcoeff = q, .dqcoeff = dq}));
    tally.allocated += allocations.load() - before;
    Outputs const out = run_block_search(k, work);
    int64_t const cost = check_result(k, out);
    CHECK(cost <= exact_cost(k, zero).cost);
    if (r.codable) {
        ++tally.rounding_codable;
        CHECK(cost <= r.cost);
        tally.better_than_rounding += static_cast<int>(cost < r.cost);
    }
    ++tally.choices[static_cast<size_t>(out.result.choice)];
    Outputs const again = run_block_search(k, dirty);
    tally.differences += static_cast<int>(
        again.q != out.q || again.dq != out.dq || again.result.cost != out.result.cost
        || again.result.eob != out.result.eob || again.result.choice != out.result.choice
    );
    int64_t const trellis = run_search(k, {}, work).result.cost;
    tally.worse_than_trellis += static_cast<int>(cost > trellis);
    tally.better_than_trellis += static_cast<int>(cost < trellis);
    tally.block_total += static_cast<double>(cost);
    tally.trellis_total += static_cast<double>(trellis);
    ++tally.cases;
    tally.qm_cases += static_cast<int>(!k.inverse.empty());
}

// The block search on the TCQ blocks of the sweep: its result is exact, decodable, never
// dearer than all-zero or plain rounding, the same from a dirty workspace, allocates nothing,
// and costs close to the exact trellis in total.
void check_block_search_sweep() {
    Rng rng(20261211); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto const work = std::make_unique<RdoqWorkspace>();
    // Garbage wherever a search leaves nothing behind (see `check_determinism_and_allocation`).
    auto dirty = std::make_unique<RdoqWorkspace>();
    std::ranges::fill(std::as_writable_bytes(std::span{dirty.get(), 1}), std::byte{0xA5});
    for (auto& generation : dirty->tcq.views) {
        for (auto& view : generation) {
            view.fill(0);
        }
    }
    dirty->tcq.zero_view.fill(0);
    dirty->zero_view.fill(0);
    dirty->levels.fill(0);
    BlockSearchTally tally;
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (size_t s = 0; s < tx_size_count; ++s) {
            for (int i = 0; i < 240; ++i) {
                int const top = max_qindex(depth);
                int const qindex =
                    std::clamp(((i / 60) * top / 4) + below(rng, (top / 4) + 1), 1, top);
                Case const k = random_case(rng, depth, static_cast<TxSize>(s), qindex);
                if (k.ctx.use_tcq) {
                    tally_block_search(k, *work, *dirty, tally);
                }
            }
        }
    }
    CHECK(tally.cases > 1000);
    CHECK(tally.qm_cases > 300);
    CHECK(tally.choices[0] > 0);
    CHECK(tally.differences == 0);
    CHECK(tally.allocated == 0);
    double const excess = (tally.block_total - tally.trellis_total) / tally.trellis_total;
    // Measured 0.14% on this sweep: the approximations of Quant/tcq_block_search.hpp, which
    // cost most where the multiplier is several times the quantizer's own (a third candidate
    // pays there) and at the smallest quantizers.
    CHECK(excess < 0.003);
    std::println(
        "block search: {} TCQ blocks ({} with matrices); beat rounding on {} of {} codable "
        "roundings; returned search {} rounding {} all-zero {}; against the trellis worse on {}, "
        "better on {}, total cost {:+.4f}%; {} differences with a dirty workspace, {} allocations",
        tally.cases,
        tally.qm_cases,
        tally.better_than_rounding,
        tally.rounding_codable,
        tally.choices[0],
        tally.choices[1],
        tally.choices[2],
        tally.worse_than_trellis,
        tally.better_than_trellis,
        100.0 * excess,
        tally.differences,
        tally.allocated
    );
}

// The block search against the 4x4 optimum, on the TCQ blocks of `check_exhaustive`.
void check_block_search_optimum() {
    auto const work = std::make_unique<RdoqWorkspace>();
    Rng exhaustive_rng(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    ModeStats stats{.name = "block search"};
    for (int i = 0; i < 2400; ++i) {
        Case const k = exhaustive_case(exhaustive_rng, i);
        if ((i & 1) == 0) {
            continue;
        }
        int64_t const optimum = exhaustive_optimum(k);
        if (optimum == std::numeric_limits<int64_t>::max()) {
            continue;
        }
        int64_t const cost = check_result(k, run_block_search(k, *work));
        stats.add(std::max(cost, optimum), optimum);
    }
    std::println("{:>22} {:>7} {:>9} {:>11} {:>11}", "mode", "blocks", "optimal", "mean", "worst");
    print_stats(std::span{&stats, 1});
    // Optimal on at least 98% of the blocks with a mean excess below 0.1% (measured 99.0% and
    // 0.046%; the trellis with its default options finds every optimum).
    CHECK(stats.blocks > 500);
    CHECK(stats.optimal * 100 >= stats.blocks * 98);
    CHECK(stats.mean() < 0.001);
}

void check_block_search() {
    check_block_search_sweep();
    check_block_search_optimum();
}

// ---------------------------------------------------------------------------------------------
// Determinism, allocation and the log.

// A search given the cost `round_levels` returned for the block makes the same choice at the
// same cost as one that rounds the block itself, with the same levels unless rounding is the
// choice, which it then reports by its cost alone.
void check_known_rounding() {
    Rng rng(20261212); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto const work = std::make_unique<RdoqWorkspace>();
    int cases = 0;
    std::array<int, 3> choices{};
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (size_t s = 0; s < tx_size_count; ++s) {
            for (int i = 0; i < 80; ++i) {
                int const top = max_qindex(depth);
                int const qindex =
                    std::clamp(((i / 20) * top / 4) + below(rng, (top / 4) + 1), 1, top);
                Case const k = random_case(rng, depth, static_cast<TxSize>(s), qindex);
                Outputs const rounding = run_rounding(k);
                // The search of the block's kind, and the whole-block search where it applies.
                for (bool const whole_block : {false, true}) {
                    if (whole_block && !k.ctx.use_tcq) {
                        continue;
                    }
                    auto const search = [&](std::optional<int64_t> const known) {
                        Outputs o;
                        o.q.assign(static_cast<size_t>(k.count()), 7);
                        o.dq.assign(static_cast<size_t>(k.count()), 7);
                        QuantOutput const out{.qcoeff = o.q, .dqcoeff = o.dq};
                        if (whole_block) {
                            o.result = tcq_block_quantize(
                                k.block(),
                                *work,
                                out,
                                nullptr,
                                {.rounding = known}
                            );
                        } else if (k.ctx.use_tcq) {
                            o.result = tcq_quantize(
                                k.block(),
                                {},
                                *work,
                                out,
                                nullptr,
                                {.rounding = known}
                            );
                        } else {
                            o.result = rdoq_quantize(
                                k.block(),
                                {},
                                *work,
                                out,
                                nullptr,
                                {.rounding = known}
                            );
                        }
                        return o;
                    };
                    Outputs const alone = search(std::nullopt);
                    Outputs const given = search(rounding.result.cost);
                    ++cases;
                    ++choices[static_cast<size_t>(alone.result.choice)];
                    CHECK(given.result.choice == alone.result.choice);
                    CHECK(given.result.cost == alone.result.cost);
                    if (alone.result.choice == RdoqChoice::Rounding) {
                        CHECK(alone.q == rounding.q);
                        CHECK(given.result.cost == rounding.result.cost);
                    } else {
                        CHECK(given.result.eob == alone.result.eob);
                        CHECK(given.result.rate.total() == alone.result.rate.total());
                        CHECK(given.result.distortion == alone.result.distortion);
                        CHECK(given.result.search_estimate == alone.result.search_estimate);
                        CHECK(given.result.search_exact == alone.result.search_exact);
                        CHECK(given.q == alone.q);
                        CHECK(given.dq == alone.dq);
                    }
                }
            }
        }
    }
    CHECK(cases > 4000);
    CHECK(choices[0] > 500);
    CHECK(choices[1] > 100);
    CHECK(choices[2] > 100);
    std::println(
        "known rounding: {} searches, the same with the rounding cost given (search {}, "
        "rounding {}, all-zero {})",
        cases,
        choices[0],
        choices[1],
        choices[2]
    );
}

void check_determinism_and_allocation() {
    Rng rng(99); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    // `dirty` serves every block in turn and starts with garbage in all but its level buffers,
    // which are zero between calls (RdoqWorkspace); `clean` is new for each block. A search that
    // leaves a level behind changes a later block's contexts in `dirty` only.
    auto dirty = std::make_unique<RdoqWorkspace>();
    std::ranges::fill(std::as_writable_bytes(std::span{dirty.get(), 1}), std::byte{0xA5});
    for (auto& generation : dirty->tcq.views) {
        for (auto& view : generation) {
            view.fill(0);
        }
    }
    dirty->tcq.zero_view.fill(0);
    dirty->zero_view.fill(0);
    dirty->levels.fill(0);
    auto const options = option_sets();
    std::vector<Case> cases;
    for (int i = 0; i < 300; ++i) {
        auto const size = static_cast<TxSize>(below(rng, static_cast<int>(tx_size_count)));
        cases.push_back(
            random_case(rng, coin(rng) ? BitDepth::Eight : BitDepth::Ten, size, 1 + below(rng, 254))
        );
    }
    std::vector<Coeff> q1(rdoq_max_coeffs);
    std::vector<Coeff> dq1(rdoq_max_coeffs);
    std::vector<Coeff> q2(rdoq_max_coeffs);
    std::vector<Coeff> dq2(rdoq_max_coeffs);
    int differences = 0;
    long allocated = 0;
    for (Case const& k : cases) {
        auto const n = static_cast<size_t>(k.count());
        RdoqBlock const block = k.block();
        for (RdoqOptions const& o : options) {
            auto const clean = std::make_unique<RdoqWorkspace>();
            QuantOutput const a{
                .qcoeff = std::span{q1}.first(n),
                .dqcoeff = std::span{dq1}.first(n),
            };
            QuantOutput const b{
                .qcoeff = std::span{q2}.first(n),
                .dqcoeff = std::span{dq2}.first(n),
            };
            long const before = allocations.load();
            RdoqResult const ra = k.ctx.use_tcq ? tcq_quantize(block, o, *clean, a)
                                                : rdoq_quantize(block, o, *clean, a);
            RdoqResult const rb = k.ctx.use_tcq ? tcq_quantize(block, o, *dirty, b)
                                                : rdoq_quantize(block, o, *dirty, b);
            RdoqResult const rc = round_levels(block, b);
            allocated += allocations.load() - before;
            static_cast<void>(rc);
            RdoqResult const rd = k.ctx.use_tcq ? tcq_quantize(block, o, *dirty, b)
                                                : rdoq_quantize(block, o, *dirty, b);
            bool const same = std::ranges::equal(a.qcoeff, b.qcoeff)
                              && std::ranges::equal(a.dqcoeff, b.dqcoeff) && ra.cost == rb.cost
                              && ra.eob == rb.eob && ra.choice == rb.choice && rb.cost == rd.cost
                              && ra.search_estimate == rb.search_estimate;
            differences += static_cast<int>(!same);
        }
        // The dirty workspace sees another block size next, as in a transform search.
    }
    CHECK(differences == 0);
    CHECK(allocated == 0);
    std::println(
        "determinism: {} blocks x {} option sets, {} differences, {} allocations",
        cases.size(),
        options.size(),
        differences,
        allocated
    );
}

struct CollectingSink final : RdoqSink {
    std::vector<RdoqSample> samples;

    void record(RdoqSample const& sample) override {
        samples.push_back(sample);
    }
};

void check_log() {
    Rng rng(5); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto work = std::make_unique<RdoqWorkspace>();
    int blocks = 0;
    for (int i = 0; i < 400; ++i) {
        auto const size = static_cast<TxSize>(below(rng, static_cast<int>(tx_size_count)));
        Case const k = random_case(rng, BitDepth::Eight, size, 1 + below(rng, 254));
        CollectingSink sink;
        Outputs const o = run_search(k, {}, *work, &sink);
        auto const scan = k.ctx.scan.scan;
        CHECK(std::cmp_greater_equal(sink.samples.size(), o.result.eob));
        for (size_t c = 0; c < sink.samples.size(); ++c) {
            RdoqSample const& s = sink.samples[c];
            CHECK(std::cmp_equal(s.scan_idx, c));
            CHECK(s.pos == scan[c]);
            CHECK(s.level == o.q[static_cast<size_t>(s.pos)]);
            CHECK(s.eob == o.result.eob);
            CHECK(s.is_last == (static_cast<int>(c) == o.result.eob - 1));
            CHECK((s.base_ctx >= 0) == std::cmp_less(c, o.result.eob));
            CHECK((s.tcq_quantizer >= 0) == (k.ctx.use_tcq && std::cmp_less(c, o.result.eob)));
            CHECK(s.step == dequant_step(k.quantizer.dequant, s.pos, k.inverse));
        }
        blocks += static_cast<int>(!sink.samples.empty());
    }
    CHECK(blocks > 300);
}

// ---------------------------------------------------------------------------------------------
// The sweep digest: what the searches return on a fixed random sweep, hashed. A change of the
// searches that is meant to keep their output (a faster structure, a SIMD variant) must keep the
// digest; one that changes results on purpose records the new digest here and says why.

struct Digest {
    uint64_t value = 14695981039346656037ULL; // FNV-1a 64

    void add(int64_t const v) {
        auto u = static_cast<uint64_t>(v);
        for (int i = 0; i < 8; ++i) {
            value = (value ^ (u & 0xFFU)) * 1099511628211ULL;
            u >>= 8U;
        }
    }

    void add(RdoqResult const& r) {
        add(r.eob);
        for (Rate const part :
             {r.rate.all_zero, r.rate.eob, r.rate.levels, r.rate.signs, r.rate.escapes}) {
            add(part.value);
        }
        add(r.distortion);
        add(r.cost);
        add(static_cast<int64_t>(r.choice));
        add(r.search_estimate.value);
        add(r.search_exact.value);
    }

    void add(Outputs const& o) {
        for (Coeff const v : o.q) {
            add(v);
        }
        for (Coeff const v : o.dq) {
            add(v);
        }
        add(o.result);
    }

    void add(RdoqSample const& s) {
        for (int64_t const v : {
                 int64_t{static_cast<int>(s.tx_size)},
                 int64_t{static_cast<int>(s.tx_type)},
                 int64_t{s.plane},
                 int64_t{s.pos},
                 int64_t{s.scan_idx},
                 s.scaled_value,
                 int64_t{s.level},
                 int64_t{s.rounded_level},
                 int64_t{s.tcq_quantizer},
                 int64_t{s.base_ctx},
                 int64_t{s.br_ctx},
                 int64_t{s.is_last},
                 int64_t{s.eob},
                 int64_t{s.step},
                 s.rdmult,
             }) {
            add(v);
        }
    }
};

// Recorded from the searches of ticket 65 (the scalar trellis before ticket 67 restructured it).
constexpr uint64_t expected_sweep_digest = 0x3f6c10efd69efb69;

void check_sweep_digest() {
    Rng rng(6767); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto const work = std::make_unique<RdoqWorkspace>();
    std::vector<RdoqOptions> options = option_sets();
    // The fast options of mode decision (decision_search.cpp `trellis_options`).
    options.push_back({.candidates = 2, .search_positions = 0, .exact_tcq_contexts = false});
    options.push_back({
        .candidates = 2,
        .search_positions = 16,
        .exact_tcq_contexts = false,
        .parity_candidates = 1,
        .refine_positions = 0,
    });
    Digest digest;
    int blocks = 0;
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (size_t s = 0; s < tx_size_count; ++s) {
            auto const size = static_cast<TxSize>(s);
            for (int range = 0; range < 4; ++range) {
                for (int i = 0; i < 16; ++i) {
                    int const top = max_qindex(depth);
                    int const qindex =
                        std::clamp((range * top / 4) + below(rng, (top / 4) + 1), 1, top);
                    Case const k = random_case(rng, depth, size, qindex);
                    digest.add(run_rounding(k));
                    for (size_t o = 0; o < options.size(); ++o) {
                        CollectingSink sink;
                        digest.add(run_search(k, options[o], *work, o == 0 ? &sink : nullptr));
                        for (RdoqSample const& sample : sink.samples) {
                            digest.add(sample);
                        }
                    }
                    ++blocks;
                }
            }
        }
    }
    std::println(
        "sweep digest: {} blocks x {} option sets: {:016x}",
        blocks,
        options.size(),
        digest.value
    );
    CHECK(digest.value == expected_sweep_digest);
}

// ---------------------------------------------------------------------------------------------
// Micro-benchmark.

template<class F>
double nanoseconds_per_call(int const calls, F&& f) {
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        f(i);
    }
    auto const stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(stop - start).count() / calls;
}

void benchmark() {
    Rng rng(3); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    auto work = std::make_unique<RdoqWorkspace>();
    std::vector<Coeff> q(rdoq_max_coeffs);
    std::vector<Coeff> dq(rdoq_max_coeffs);
    std::println(
        "ns per block (per coded position), luma DCT_DCT, 8 bits, qindex 120, decaying levels:"
    );
    std::println(
        "{:>8} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}",
        "size",
        "quantize_b",
        "round_levels",
        "rdoq",
        "rdoq fast",
        "tcq round",
        "tcq",
        "tcq fast"
    );
    RdoqOptions const fast{
        .candidates = 1,
        .search_positions = 16,
        .exact_tcq_contexts = false,
        .parity_candidates = 1,
    };
    for (TxSize const size : {
             TxSize::Tx4x4,
             TxSize::Tx8x8,
             TxSize::Tx16x16,
             TxSize::Tx32x32,
             TxSize::Tx64x64,
             TxSize::Tx16x4,
             TxSize::Tx8x32,
         }) {
        std::vector<Case> plain;
        std::vector<Case> tcq;
        for (int i = 0; i < 64; ++i) {
            Case k;
            k.size = size;
            k.qindex = 120;
            k.allow_parity_hiding = true;
            k.prepare();
            fill(rng, k, Shape::Decaying);
            k.prepare();
            plain.push_back(k);
            k.allow_parity_hiding = false;
            k.allow_tcq = true;
            k.prepare();
            tcq.push_back(k);
        }
        int const n = plain[0].count();
        auto const out = [&] {
            return QuantOutput{
                .qcoeff = std::span{q}.first(static_cast<size_t>(n)),
                .dqcoeff = std::span{dq}.first(static_cast<size_t>(n)),
            };
        };
        int const calls = std::max(2000, 2000000 / n);
        auto const coded = [&](std::vector<Case> const& cases) {
            double positions = 0;
            for (Case const& k : cases) {
                positions += non_zero_range(k.coeff, k.ctx.scan.scan).end;
            }
            return positions / static_cast<double>(cases.size());
        };
        double const per = std::max(coded(plain), 1.0);
        double const t_b = nanoseconds_per_call(calls, [&](int const i) {
            Case const& k = plain[static_cast<size_t>(i) & 63];
            static_cast<void>(quantize_b(k.coeff, k.block().quant, k.ctx.scan.scan, out()));
        });
        double const t_round = nanoseconds_per_call(calls, [&](int const i) {
            static_cast<void>(round_levels(plain[static_cast<size_t>(i) & 63].block(), out()));
        });
        double const t_rdoq = nanoseconds_per_call(calls, [&](int const i) {
            static_cast<void>(
                rdoq_quantize(plain[static_cast<size_t>(i) & 63].block(), {}, *work, out())
            );
        });
        double const t_fast = nanoseconds_per_call(calls, [&](int const i) {
            static_cast<void>(
                rdoq_quantize(plain[static_cast<size_t>(i) & 63].block(), fast, *work, out())
            );
        });
        double const t_tround = nanoseconds_per_call(calls, [&](int const i) {
            static_cast<void>(round_levels(tcq[static_cast<size_t>(i) & 63].block(), out()));
        });
        double const t_tcq = nanoseconds_per_call(calls / 4, [&](int const i) {
            static_cast<void>(
                tcq_quantize(tcq[static_cast<size_t>(i) & 63].block(), {}, *work, out())
            );
        });
        double const t_tfast = nanoseconds_per_call(calls / 4, [&](int const i) {
            static_cast<void>(
                tcq_quantize(tcq[static_cast<size_t>(i) & 63].block(), fast, *work, out())
            );
        });
        auto const cell = [&](double const t) {
            return std::format("{:.0f} ({:.1f})", t, t / per);
        };
        std::println(
            "{:>8} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}",
            std::format("{}x{}", tx_width(size), tx_height(size)),
            cell(t_b),
            cell(t_round),
            cell(t_rdoq),
            cell(t_fast),
            cell(t_tround),
            cell(t_tcq),
            cell(t_tfast)
        );
    }
}

} // namespace

// NOLINTEND(bugprone-signed-bitwise)

int main(int const argc, char const* const* const argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--bench") {
        benchmark();
        return EXIT_SUCCESS;
    }
    check_properties();
    check_exhaustive();
    check_block_search();
    check_known_rounding();
    check_determinism_and_allocation();
    check_log();
    check_sweep_digest();
    return check_result();
}
