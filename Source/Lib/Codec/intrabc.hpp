#pragma once

#include "Codec/block_geometry.hpp"
#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Inter/mv_prediction.hpp"

#include <vector>

namespace nyav2 {

// A conservative subset of AV2 spec 6.19.7.12. Shared tree blocks, integer
// displacements even on subsampled planes, with no interpolation border.
[[nodiscard]] bool copy_reference_allowed(BlockRect block, Mv mv, MiTile tile, int sb_mi) NY_PRE(
    is_valid(block.size)
) NY_PRE(sb_mi == 16 || sb_mi == 32);

// A chain per hash of a source 4x4. Only earlier positions appear in the
// chain. Build once before mode decision, then all workers can read it.
class CopyIndex {
  public:
    void reserve(int rows, int cols);
    void build(ConstPlaneView source);

    [[nodiscard]] int previous(int cell) const NY_PRE(
        cell >= 0 && static_cast<size_t>(cell) < links_.size()
    ) {
        return links_[static_cast<size_t>(cell)];
    }

  private:
    std::vector<int> heads_;
    std::vector<int> links_;
};

} // namespace nyav2
