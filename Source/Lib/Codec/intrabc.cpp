#include "Codec/intrabc.hpp"

#include <algorithm>
#include <cstdlib>

namespace nyav2 {

// AV2 spec 6.19.7.12 is_mv_valid and check_valid_local_ibc. Restrict local
// copies to the current 64x64 buffer and to rectangles guaranteed to precede
// this block under every partition of its ancestors. This also holds if a
// leaf is replayed with different neighbours. Use no extra global range.
bool copy_reference_allowed(BlockRect block, Mv mv, MiTile tile, int sb_mi) {
    if (mv.row % 16 != 0 || mv.col % 16 != 0 || mv.row < -16384 || mv.row > 16384 || mv.col < -16384
        || mv.col > 16384) {
        return false;
    }
    int const x = block.mi_col * 4;
    int const y = block.mi_row * 4;
    int const width = block_width(block.size);
    int const height = block_height(block.size);
    int const left = x + (mv.col / 8);
    int const top = y + (mv.row / 8);
    int const right = left + width - 1;
    int const bottom = top + height - 1;
    if (left < tile.col_start * 4 || top < tile.row_start * 4 || right >= tile.col_end * 4
        || bottom >= tile.row_end * 4) {
        return false;
    }
    if (left / 64 == x / 64 && right / 64 == x / 64 && top / 64 == y / 64 && bottom / 64 == y / 64
        && ((right < x && top <= y) || (bottom < y && left <= x))) {
        return true;
    }
    // Same superblock row or the preceding one. The bottom-right sample
    // determines both the delay and wavefront bounds.
    int const row = block.mi_row / sb_mi;
    int const source_row = bottom / (sb_mi * 4);
    int const distance = row - source_row;
    int const cols = (tile.col_end - tile.col_start + 15) / 16;
    int const ahead = (right / 64) - (x / 64);
    constexpr int delay = 4;
    return distance >= 0 && distance <= 1 && top / (sb_mi * 4) == source_row
           && ahead < (distance * cols) - delay
           && ahead < (distance * (delay + (sb_mi / 16))) - delay;
}

void CopyIndex::reserve(int rows, int cols) {
    heads_.resize(16384);
    links_.resize(area(rows, cols));
}

void CopyIndex::build(ConstPlaneView source) {
    std::ranges::fill(heads_, -1);
    int cell = 0;
    for (int y = 0; y + 4 <= source.height; y += 4) {
        for (int x = 0; x + 4 <= source.width; x += 4) {
            uint32_t hash = 2166136261U;
            for (int i = 0; i < 4; ++i) {
                for (auto const v : source.row(y + i).subspan(static_cast<size_t>(x), 4)) {
                    hash = (hash ^ v) * 16777619U;
                }
            }
            int& head = heads_[hash >> 18U];
            links_[static_cast<size_t>(cell)] = head;
            head = cell++;
        }
    }
}

} // namespace nyav2
