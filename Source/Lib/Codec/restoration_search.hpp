#pragma once

#include "Common/restoration_syntax.hpp"
#include "Filter/restoration_frame.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace nyav2 {

struct PictureControl;
class SequenceControl;

// The lower triangle of E and the target correlations b, for one unit and subclass.
// The constant unfiltered SSE cancels when comparing any two filters.
struct WienerStats {
    static constexpr size_t taps = wiener_ns_chroma_coeffs;
    std::array<int64_t, taps*(taps + 1) / 2> e{};
    std::array<int64_t, taps> b{};
    int64_t samples = 0;

    void add(WienerStats const& other);
    [[nodiscard]] double delta(WienerNsCoeffs const& filter, size_t count) const;
};

struct LoopRestorationSearch {
    uint8_t level = 0;

    struct Plane {
        size_t classes = 1;
        std::vector<WienerStats> stats;
        std::vector<int64_t> pc_delta;
        std::vector<RestorationType> switches;
    };

    std::array<Plane, 3> planes;

    void measure(
        SequenceControl const& sequence,
        PictureControl const& picture,
        int row,
        RestorationScratch& scratch
    );
    void decide(SequenceControl const& sequence, PictureControl& picture);
};

void prepare_restoration_search(PictureControl& picture, uint8_t level);

} // namespace nyav2
