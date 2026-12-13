#pragma once

#include "Common/mv.hpp"
#include "Common/sample.hpp"
#include "Inter/motion_search.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

struct PlaneRect;
struct TplBlock;
struct TplStats;

// Whether adjacent pairs of lookahead blocks show two distinct motions
// separated by a horizontal or vertical boundary in the superblock.
[[nodiscard]] bool has_motion_boundary(TplStats const& stats, PlaneRect rect);

// A dominant full-sample translation among well-predicted lookahead blocks
// of one reference. Zero is also the ordinary search's first seed.
[[nodiscard]] FullpelMv translation_seed(std::span<TplBlock const> blocks, int ref);

// Each quadrant centre, translated by the winning MV in eighths of a sample,
// must land in a reference block at least as large in both dimensions.
[[nodiscard]] bool projected_partition_support(
    std::span<uint8_t const> sides,
    int width,
    int height,
    SearchRect block,
    Mv mv
);

// Two-bit saturating skip counters per 16x16 cell, published with the
// reconstructed reference. All positions are in luma samples, MVs in eighths.
class SkipHistory {
  public:
    void reset(int width, int height);

    // Advance a complete cell along the reference actually chosen by its block.
    // Cells without one covering inter block stay at zero.
    void update(int x, int y, SkipHistory const& previous, Mv mv, bool skip);

    // Whether the whole motion-compensated footprint has a strong history.
    [[nodiscard]] bool confident(int x, int y, int side, Mv mv) const;

    // Only the SAD of a complete, aligned square searched at its own size
    // can confirm the projected history.
    [[nodiscard]] bool stable(SearchRect block, Mv mv, uint32_t sad, BitDepth depth) const;

  private:
    [[nodiscard]] size_t slot(int col, int row) const;

    int width_ = 0;
    int height_ = 0;
    std::vector<uint8_t> counts_;
};

} // namespace nyav2
