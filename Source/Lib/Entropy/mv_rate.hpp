#pragma once

#include "Entropy/rate_estimator.hpp"

#include <array>
#include <cstddef>

namespace nyav2 {

// Frozen read_mv costs at one frame precision. The shell codes the sum of the
// magnitudes. Only the split of that sum depends on the individual components.
class MvMagnitudeRates {
  public:
    MvMagnitudeRates(NmvContext& context, MvPrecision precision) NY_PRE(is_valid(precision));

    // Search points outside the coded range or off the precision grid cost 64 bits.
    [[nodiscard]] Rate rate(Mv diff);

  private:
    [[nodiscard]] Rate split_rate(unsigned row, unsigned col);

    static constexpr size_t side = 32;
    std::array<std::array<Rate, side>, side> small_{};
    NmvContext& context_;
    MvPrecision precision_;
    std::array<Rate, 512> shells_{};
    std::array<std::array<Rate, 3>, 3> pair_{};
    std::array<std::array<Rate, 3>, 4> direction_{};
};

} // namespace nyav2
