#include "Codec/block_filter_search.hpp"
#include "Codec/decision_search.hpp"
#include "Codec/inter_frame.hpp"
#include "check.hpp"

#include <algorithm>
#include <cstdint>

namespace {

using namespace nyav2;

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
    compound_neighbour_filter();
    compound_bank_weight();
    return check_result();
}
