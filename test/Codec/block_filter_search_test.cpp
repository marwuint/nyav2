#include "Codec/block_filter_search.hpp"
#include "Codec/decision_search.hpp"
#include "Codec/inter_frame.hpp"
#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

namespace {
size_t allocations = 0;
} // namespace

// Count allocations during ranking. The replacement new and delete pair malloc with free.
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* data = std::malloc(std::max<size_t>(1, bytes))) {
        return data;
    }
    std::abort();
}

void operator delete(void* data) noexcept {
    std::free(data);
}

void operator delete(void* data, std::size_t /*bytes*/) noexcept {
    std::free(data);
}

namespace {

using namespace nyav2;

void ranking_keeps_ties_without_allocating() {
    DecisionPicture picture;
    picture.speed.inter_reference_count = refs_per_frame;
    picture.speed.inter_compound_count = max_compound_pairs;
    InterFeatures singles;
    singles.block.picture = &picture;
    PresetPolicy const policy;
    for (uint8_t ref = 0; ref < refs_per_frame; ++ref) {
        singles.references.push_back({.ref = ref, .distance = 1});
        CompoundFeatures const pairs{.block = singles.block, .references = singles.references};
        size_t const before = allocations;
        auto const single = policy.inter_references(singles);
        auto const compound = policy.compound_references(pairs);
        CHECK(allocations == before);
        CHECK(single.items.back() == ref);
        CHECK(compound.items.size() == singles.references.size() * ref / 2);
        // Equal rank sums keep the pair generated first.
        CHECK(std::ranges::is_sorted(compound.items, {}, [](CompoundPair p) {
            return std::pair{p.first + p.second, p.first};
        }));
    }

    auto buffers = std::make_unique<ModeDecisionScratch::Buffers>(16, ChromaFormat::Yuv420);
    auto& candidates = buffers->inter_candidates;
    // Every pair can add a global, one NEAR_NEAR per predictor combination,
    // three NEW modes per predictor and up to four wedges per plain mode.
    constexpr size_t predictors = max_compound_predictors;
    constexpr size_t plain = 1 + (predictors * predictors) + (3 * predictors);
    size_t const before = allocations;
    for (size_t i = 0; i < max_compound_pairs * plain * 5; ++i) {
        candidates.push_back({.choice = {}, .prediction = i, .score = static_cast<RdCost>(i % 11)});
    }
    CHECK(allocations == before);
    size_t const filled = allocations;
    buffers->sort_inter_candidates();
    CHECK(allocations == filled);
    CHECK(std::ranges::is_sorted(candidates, {}, [](auto const& c) {
        return std::pair{c.score, c.prediction};
    }));
}

// 5.20.7.6 forces the same filter when the decoder refines the pair and when
// a wedge declines that refinement. A later neighbour sees it in either case.
void compound_neighbour_filter() {
    using enum decision::RefineMv;
    for (auto const refine : {Off, On, Declined}) {
        decision::LeafDecision leaf{.is_inter = true};
        leaf.inter.refs = {0, 1};
        leaf.inter.mode = PredictionMode::NearNearMv;
        leaf.inter.filter = InterpFilter::EightTapSmooth;
        leaf.inter.refinemv = refine;
        leaf.inter.wedge = refine == Declined ? 0 : -1;
        auto const motion =
            decision::motion_record({.size = BlockSize::Block16x16, .chroma = {}}, leaf);
        auto const neighbour = inter_neighbour(
            false,
            false,
            leaf.inter.wedge >= 0,
            MvPrecision::EighthPel,
            motion,
            InterpFilter::EightTap
        );
        auto const expected =
            refine == Off ? InterpFilter::EightTapSmooth : InterpFilter::EightTapSharp;
        CHECK(neighbour.interp_filter == expected);
        CHECK(neighbour.comp_group_idx == (refine == Declined ? 1 : 0));
    }
}

// CwpIdx is the signed weight, stored in the bank as a byte.
void compound_bank_weight() {
    for (int const weight : {12, -4}) {
        decision::LeafDecision leaf{.is_inter = true};
        leaf.inter.refs = {0, 1};
        leaf.inter.mode = PredictionMode::NearNearMv;
        leaf.inter.cwp = static_cast<int8_t>(weight);
        auto const motion =
            decision::motion_record({.size = BlockSize::Block16x16, .chroma = {}}, leaf);
        MvBanks banks;
        record_block_in_banks(banks, BlockSize::Block64x64, motion);
        CHECK(banks.ref_mv_hits == 1);
        CHECK(std::ranges::any_of(banks.ref_mv, [weight](auto const& list) {
            return static_cast<int8_t>(list.front().cwp_idx) == weight;
        }));
    }
}

} // namespace

int main() {
    using namespace nyav2;
    using enum BlockSize;
    CHECK(decision::switchable_block(Block8x8, PredictionMode::NewMv, false));
    CHECK(decision::switchable_block(Block4x8, PredictionMode::GlobalMv, false));
    CHECK(!decision::switchable_block(Block8x8, PredictionMode::GlobalMv, false));
    CHECK(!decision::switchable_block(Block32x32, PredictionMode::GlobalGlobalMv, false));
    CHECK(!decision::switchable_block(Block32x32, PredictionMode::NearNearMv, true));
    ranking_keeps_ties_without_allocating();
    compound_neighbour_filter();
    compound_bank_weight();
    return check_result();
}
