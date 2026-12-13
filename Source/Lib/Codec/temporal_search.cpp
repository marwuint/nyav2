#include "Codec/temporal_search.hpp"

#include "Codec/tpl.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace nyav2 {

bool has_motion_boundary(TplStats const& stats, PlaneRect rect) {
    auto const same = [](TplBlock const& a, TplBlock const& b) {
        return a.reference == b.reference && std::abs(a.mv.row - b.mv.row) <= 1
               && std::abs(a.mv.col - b.mv.col) <= 1;
    };
    auto const useful = [](TplBlock const& block) {
        return block.reference >= 0 && block.inter_cost <= block.intra_cost / 2;
    };
    // A sliding 2x2 group also straddles the middle of a 64x64 square.
    auto const stride = static_cast<size_t>(stats.cols);
    int const right = (rect.x + rect.width) / tpl_block_side;
    int const bottom = (rect.y + rect.height) / tpl_block_side;
    for (int y = rect.y / tpl_block_side; y + 1 < bottom; ++y) {
        for (int x = rect.x / tpl_block_side; x + 1 < right; ++x) {
            auto const i = (static_cast<size_t>(y) * stride) + static_cast<size_t>(x);
            auto const& a = stats.blocks[i];
            auto const& b = stats.blocks[i + 1];
            auto const& c = stats.blocks[i + stride];
            auto const& d = stats.blocks[i + stride + 1];
            if (useful(a) && useful(b) && useful(c) && useful(d) && !same(a, d)
                && ((same(a, b) && same(c, d)) || (same(a, c) && same(b, d)))) {
                return true;
            }
        }
    }
    return false;
}

FullpelMv translation_seed(std::span<TplBlock const> blocks, int ref) {
    // Majority vote followed by verification. Ambiguous texture and small
    // moving objects should not add a search centre to the whole frame.
    auto const useful = [ref](TplBlock const& block) {
        return block.reference == ref && block.inter_cost <= block.intra_cost / 2;
    };
    TplMv candidate{};
    int votes = 0;
    int total = 0;
    for (auto const& block : blocks) {
        if (useful(block)) {
            if (votes == 0) {
                candidate = block.mv;
            }
            votes += candidate == block.mv ? 1 : -1;
            ++total;
        }
    }
    if (votes == 0 || std::max(std::abs(candidate.row), std::abs(candidate.col)) <= 4) {
        return {};
    }
    auto const support = std::ranges::count_if(blocks, [&](TplBlock const& block) {
        return useful(block) && candidate == block.mv;
    });
    if (support < 8 || support * 2 <= total || support * 4 < std::ssize(blocks)) {
        return {};
    }
    return {.row = candidate.row, .col = candidate.col};
}

bool projected_partition_support(
    std::span<uint8_t const> sides,
    int width,
    int height,
    SearchRect block,
    Mv mv
) {
    int const side = block.width;
    if (sides.empty() || side != block.height || (side != 16 && side != 32 && side != 64)) {
        return false;
    }
    int const left = (block.x * 8) + mv.col;
    int const top = (block.y * 8) + mv.row;
    if (left < 0 || top < 0 || left + (side * 8) > width * 8 || top + (side * 8) > height * 8) {
        return false;
    }
    // partition_sides has one entry per 16x16, including partial edge cells.
    auto const stride = (static_cast<size_t>(width) + 15) / 16;
    for (int const dy : {2, 6}) {
        int const row = (top + (dy * side)) / 128;
        for (int const dx : {2, 6}) {
            int const col = (left + (dx * side)) / 128;
            auto const slot = (static_cast<size_t>(row) * stride) + static_cast<size_t>(col);
            if (slot >= sides.size() || std::cmp_less(sides[slot], side)) {
                return false;
            }
        }
    }
    return true;
}

void SkipHistory::reset(int width, int height) {
    width_ = width;
    height_ = height;
    counts_.assign(static_cast<size_t>(width / 16) * static_cast<size_t>(height / 16), 0);
}

size_t SkipHistory::slot(int col, int row) const {
    return (static_cast<size_t>(row) * static_cast<size_t>(width_ / 16)) + static_cast<size_t>(col);
}

void SkipHistory::update(int x, int y, SkipHistory const& previous, Mv mv, bool skip) {
    if (x + 16 > width_ || y + 16 > height_) {
        return;
    }
    // Project the centre before rounding to a cell. Check negative coordinates
    // in eighths as division would otherwise truncate them toward zero.
    int const cx = ((x + 8) * 8) + mv.col;
    int const cy = ((y + 8) * 8) + mv.row;
    int count = 0;
    if (cx >= 0 && cy >= 0 && cx / 128 < previous.width_ / 16 && cy / 128 < previous.height_ / 16) {
        count = previous.counts_[previous.slot(cx / 128, cy / 128)];
    }
    counts_[slot(x / 16, y / 16)] = static_cast<uint8_t>(std::clamp(count + (skip ? 1 : -1), 0, 3));
}

bool SkipHistory::stable(SearchRect block, Mv mv, uint32_t sad, BitDepth depth) const {
    auto const [x, y, width, height] = block;
    if (width != height || (width != 16 && width != 32 && width != 64) || x % width != 0
        || y % height != 0 || x + width > width_ || y + height > height_) {
        return false;
    }
    // At most one 8-bit level of mean absolute error against the decoded
    // reference, including when a previously static shot starts moving.
    auto const samples = static_cast<uint32_t>(width * height);
    if (sad > (samples << static_cast<unsigned>(bit_count(depth) - 8))) {
        return false;
    }
    return confident(x, y, width, mv);
}

bool SkipHistory::confident(int x, int y, int side, Mv mv) const {
    int const left = (x * 8) + mv.col;
    int const top = (y * 8) + mv.row;
    int const right = left + (side * 8);
    int const bottom = top + (side * 8);
    if (left < 0 || top < 0 || right > (width_ / 16) * 128 || bottom > (height_ / 16) * 128) {
        return false;
    }
    // Check every touched cell, also the strip exposed by a non-aligned move.
    for (int row = top / 128; row <= (bottom - 1) / 128; ++row) {
        for (int col = left / 128; col <= (right - 1) / 128; ++col) {
            if (counts_[slot(col, row)] < 2) {
                return false;
            }
        }
    }
    return true;
}

} // namespace nyav2
