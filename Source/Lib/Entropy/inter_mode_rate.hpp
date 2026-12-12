#pragma once

#include "Entropy/inter_mode_writer.hpp"
#include "Entropy/rate_estimator.hpp"

#include <array>

namespace nyav2 {

// Rates for plain inter candidates with frame precision, fixed interpolation and no
// derived signs. Each ordinary compound names two different references.
struct InterModeRates {
    [[nodiscard]] static bool supported(InterFrameTools const& tools);

    InterModeRates(FrameContext const& fc, int max_drl_bits) NY_PRE(
        max_drl_bits >= 1 && max_drl_bits < max_ref_mv_stack_size
    );

    using DrlRates = std::array<Rate, max_ref_mv_stack_size>;
    std::array<DrlRates, new_mv_contexts> drl{};
    DrlRates skip_drl{};
    RateRows<decltype(FrameContext::inter_single_mode_cdf)> single{};
    RateRows<decltype(FrameContext::inter_compound_mode_non_joint_type_cdf)> compound{};
};

// The part common to one reference or pair, through the non-joint flag for a compound.
[[nodiscard]] Rate inter_reference_rate(FrameContext& fc, InterBlockSyntax const& block) NY_PRE(
    block.is_inter
) NY_PRE(InterModeRates::supported(block.tools));

} // namespace nyav2
