#pragma once

#include "Bitstream/frame_header.hpp"

#include <array>
#include <cstdint>
#include <inplace_vector>
#include <vector>

namespace nyav2 {

struct PictureControl;
class SequenceControl;

// One entry of a CCSO block's histogram. A block has at most 256*256 samples.
struct CcsoBin {
    int count = 0;
    int difference = 0;
};

using CcsoHistogram = std::array<CcsoBin, ccso_max_offsets>;

struct CcsoSearch {
    uint8_t level = 0;

    struct Plane {
        // Band only, then up to three thresholds on seven supports, plus a reference.
        std::inplace_vector<CcsoPlaneParams, 23> classifiers;
        std::optional<uint8_t> reference;
        CcsoPlaneParams saved;
        std::vector<CcsoHistogram> histograms;
    };

    std::array<Plane, 3> planes;
    // The decision folds the full histograms into these smaller tables, one per unit.
    std::vector<CcsoHistogram> folded;
    std::vector<uint8_t> enabled;

    void measure(SequenceControl const& sequence, PictureControl const& picture, int row);
    void decide(SequenceControl const& sequence, PictureControl& picture);
};

void prepare_ccso_search(SequenceControl const& sequence, PictureControl& picture, uint8_t level);

} // namespace nyav2
