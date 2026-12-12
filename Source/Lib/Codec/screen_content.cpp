#include "Codec/screen_content.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <utility>

namespace nyav2 {

bool detect_screen_content(ConstPlaneView luma, BitDepth depth) {
    constexpr int side = 16;
    constexpr int samples = side * side;
    constexpr int span = 64 * side;
    int const dx = side * (1 + (luma.width / span));
    int const dy = side * (1 + (luma.height / span));
    int const contrast = depth == BitDepth::Ten ? 64 : 16;
    int total = 0;
    int flat = 0;
    int sparse = 0;
    int text = 0;
    int repeated = 0;
    // A direct-mapped table of fingerprints. A collision can only affect the heuristic.
    std::array<uint32_t, 256> recent{};
    for (int y = 0; y + side <= luma.height; y += dy) {
        for (int x = 0; x + side <= luma.width; x += dx) {
            ++total;
            auto const block = luma.subview(x, y, side, side);
            std::array<int, 1024> histogram{};
            Sample low = max_sample(depth);
            Sample high = 0;
            int colors = 0;
            int peak = 0;
            uint32_t hash = 2166136261U;
            for (int row = 0; row < side; ++row) {
                for (Sample const value : block.row(row)) {
                    low = std::min(low, value);
                    high = std::max(high, value);
                    int& count = histogram[value];
                    colors += count == 0 ? 1 : 0;
                    peak = std::max(peak, ++count);
                    hash = (hash ^ value) * 16777619U;
                }
            }
            auto& previous = recent[hash >> 24U];
            repeated += previous == hash && hash != 0 ? 1 : 0;
            previous = hash;
            flat += colors == 1 ? 1 : 0;
            if (high - low >= contrast) {
                sparse += colors <= 4 ? 1 : 0;
                // Antialiased glyphs still have many pixels at the background level.
                text += peak * 4 >= samples * 3 ? 1 : 0;
            }
        }
    }
    // Different glyphs rarely repeat a whole tile. Require some repeated background
    // to distinguish their dominant colour from smooth regions of natural video.
    if (repeated * 8 > total && text * 16 > total) {
        return true;
    }
    // On repeated backgrounds, judge the artwork by its non-flat blocks. Keep at least
    // a quarter of the picture in the denominator so a small logo cannot qualify alone.
    if (repeated * 2 > total) {
        return sparse * 40 > std::max(total, 4 * (total - flat));
    }
    return sparse * 10 > total;
}

namespace {

constexpr int scroll_step = 32;
constexpr int scroll_limit = 2048;

// Fingerprint a subsampled 8x8 patch. Hash collisions only propose an extra
// search centre. The block search scores it against the reconstruction.
[[nodiscard]] uint32_t patch_hash(ConstPlaneView plane, int x, int y) {
    uint32_t hash = 2166136261U;
    for (int j = 0; j < 8; j += 2) {
        auto const row = plane.row(y + j).subspan(static_cast<size_t>(x), 8);
        for (size_t i = 0; i < 8; i += 2) {
            hash = (hash ^ row[i]) * 16777619U;
        }
    }
    return hash;
}

struct Scroll {
    int delta = 0;
    int count = 0;
};

// Probe only the rows and columns through a sparse grid of changed patches.
// Ignore ambiguous patches on the grid, such as a recurring table border.
[[nodiscard]] Scroll scroll_axis(ConstPlaneView current, ConstPlaneView reference, bool vertical) {
    std::array<int, (2 * scroll_limit) + 1> votes{};
    Scroll best;
    int const length = vertical ? current.height : current.width;
    int const breadth = vertical ? current.width : current.height;
    for (int line = 0; line + 8 <= breadth; line += scroll_step) {
        auto const fingerprint = [&](ConstPlaneView plane, int pos) {
            return vertical ? patch_hash(plane, line, pos) : patch_hash(plane, pos, line);
        };

        struct Entry {
            uint32_t hash = 0;
            int position = -1;
        };

        std::array<Entry, 256> table{};
        bool changed = false;
        for (int pos = 0; pos + 8 <= length; pos += scroll_step) {
            uint32_t const hash = fingerprint(current, pos);
            if (hash == fingerprint(reference, pos)) {
                continue;
            }
            changed = true;
            auto& entry = table[hash >> 24U];
            entry = {.hash = hash, .position = entry.hash == hash ? -1 : pos};
        }
        if (!changed) {
            continue;
        }
        for (int pos = 0; pos + 8 <= length; ++pos) {
            uint32_t const hash = fingerprint(reference, pos);
            auto const& entry = table[hash >> 24U];
            int const delta = pos - entry.position;
            if (entry.position < 0 || entry.hash != hash || std::abs(delta) > scroll_limit) {
                continue;
            }
            int const index = scroll_limit + delta;
            int const count = ++votes[static_cast<size_t>(index)];
            if (count > best.count) {
                best = {.delta = delta, .count = count};
            }
        }
    }
    return best;
}

// A long pan can advance in both directions. Search the full reference only
// after a large change with weak support for either axis. Each unique patch
// may vote once, regardless of how often it occurs in the reference.
struct Patch {
    uint32_t hash = 0;
    int x = -1;
    int y = -1;
};

[[nodiscard]] FullpelMv diagonal_scroll(
    ConstPlaneView current,
    ConstPlaneView reference,
    int grid
) {
    std::array<Patch, 4096> patches{};
    int changes = 0;
    for (int y = 0; y + 8 <= current.height; y += scroll_step) {
        for (int x = 0; x + 8 <= current.width; x += scroll_step) {
            uint32_t const hash = patch_hash(current, x, y);
            if (hash == patch_hash(reference, x, y)) {
                continue;
            }
            auto& prev = patches[hash >> 20U];
            prev = {.hash = hash, .x = prev.hash == hash ? -1 : x, .y = y};
            ++changes;
        }
    }
    if (changes < std::max(32, grid / 2)) {
        return {};
    }
    std::map<std::pair<int, int>, int> votes;
    int count = 0;
    FullpelMv best;
    for (int y = 0; y + 8 <= reference.height; ++y) {
        for (int x = 0; x + 8 <= reference.width; ++x) {
            uint32_t const hash = patch_hash(reference, x, y);
            auto& entry = patches[hash >> 20U];
            if (entry.x < 0 || entry.hash != hash) {
                continue;
            }
            int const dx = x - entry.x;
            int const dy = y - entry.y;
            entry.x = -1;
            int const n = ++votes[{dx, dy}];
            if (n > count) {
                count = n;
                best = {.row = dy, .col = dx};
            }
        }
    }
    if (count < std::max(8, grid / 128) || std::abs(best.row) > scroll_limit
        || std::abs(best.col) > scroll_limit) {
        return {};
    }
    return best;
}

} // namespace

FullpelMv screen_scroll(ConstPlaneView current, ConstPlaneView reference) {
    Scroll const x = scroll_axis(current, reference, false);
    Scroll const y = scroll_axis(current, reference, true);
    // Leave short translations to the ordinary motion search. Require agreement
    // from at least one in 64 grid points, and at least eight on small pictures.
    Scroll const best = x.count > y.count ? x : y;
    int const grid = (current.width / scroll_step) * (current.height / scroll_step);
    if (best.count < std::max(8, grid / 32)) {
        FullpelMv const motion = diagonal_scroll(current, reference, grid);
        if (motion.row != 0 && motion.col != 0) {
            return motion;
        }
    }
    if (best.count < std::max(8, grid / 64) || std::abs(best.delta) <= 16) {
        return {};
    }
    return x.count > y.count ? FullpelMv{.col = x.delta} : FullpelMv{.row = y.delta};
}

} // namespace nyav2
