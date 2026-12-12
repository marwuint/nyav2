#pragma once

#include "Filter/gdf_frame.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace nyav2 {

struct PictureControl;
class SequenceControl;

struct GdfInputs {
    GdfFrameParams params;
    GdfPicture picture;
};

// The search and final application share the same reference distances and stripes.
[[nodiscard]] GdfInputs make_gdf_inputs(SequenceControl const& sequence, PictureControl& picture);

struct GdfSearch {
    uint8_t level = 0;
    // One entry per superblock row and GDF block column. The decision joins rows
    // when a block spans two superblocks.
    using Costs = std::array<std::array<int64_t, 4>, 4>;
    std::vector<Costs> rows;
    std::vector<Costs> blocks;

    void measure(SequenceControl const& sequence, PictureControl& picture, int row);
    void decide(SequenceControl const& sequence, PictureControl& picture);
};

void prepare_gdf_search(SequenceControl const& sequence, PictureControl& picture, uint8_t level);

} // namespace nyav2
