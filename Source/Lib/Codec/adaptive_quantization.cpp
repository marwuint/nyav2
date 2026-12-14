#include "Codec/adaptive_quantization.hpp"

#include "Codec/learned_features.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace nyav2 {

void balance_offsets(std::span<SuperblockCell> cells, int limit, std::span<uint8_t const> limits) {
    constexpr int step = 4;
    NY_ASSERT(limits.empty() || limits.size() == cells.size());
    auto const steps = [&](size_t i, int centre) {
        int const bound = (limits.empty() ? limit : std::min<int>(limit, limits[i])) / step;
        auto const score = cells[i].qindex_offset;
        // Floor division also for negative differences.
        return std::clamp(((score - centre + 256) / step) - (256 / step), -bound, bound);
    };
    // Find adjacent centres bracketing a zero sum *after* clipping and rounding.
    int lo = -128;
    int hi = 128;
    int64_t deficit = 0;
    while (hi - lo > 1) {
        int const mid = lo + ((hi - lo) / 2);
        int64_t sum = 0;
        for (size_t i = 0; i < cells.size(); ++i) {
            sum += steps(i, mid);
        }
        if (sum > 0) {
            lo = mid;
        } else {
            hi = mid;
            deficit = -sum;
        }
    }
    // Only ties move between the two centres, by one step each.
    for (size_t i = 0; i < cells.size(); ++i) {
        int value = steps(i, hi);
        if (deficit > 0 && value < steps(i, lo)) {
            ++value;
            --deficit;
        }
        cells[i].qindex_offset = static_cast<int8_t>(step * value);
    }
    NY_ASSERT(deficit == 0);
}

void measure_temporal_activity(
    SequenceControl const& sequence,
    PictureControl& picture,
    PictureControl const& previous
) {
    NY_ASSERT(picture.sb_change.size() == picture.sb_activity.size());
    auto const current = std::as_const(picture.source).coded_plane(0);
    auto const prior = previous.source.coded_plane(0);
    auto const floor = static_cast<uint32_t>(
        probe_size * probe_size * (bit_count(sequence.bit_depth) == 8 ? 1 : 4)
    );
    int const log_floor = learned_log2(floor);
    for (int row = 0; row < sequence.sb_rows; ++row) {
        for (int col = 0; col < sequence.sb_cols; ++col) {
            PlaneRect const rect = sequence.superblock_rect(0, row, col);
            uint32_t change = 0;
            for (int y = rect.y; y < rect.y + rect.height; y += probe_step) {
                for (int x = rect.x; x < rect.x + rect.width; x += probe_step) {
                    auto const sad = sequence.kernels->sad(
                        current.subview(x, y, probe_size, probe_size),
                        prior.subview(x, y, probe_size, probe_size)
                    );
                    // Average log activity so one moving edge cannot mask a static background.
                    int const log_change = learned_log2(sad + floor) - log_floor;
                    change += static_cast<uint32_t>(
                        ((12 * log_change) + (learned_one / 2)) / learned_one
                    );
                }
            }
            picture.sb_change[static_cast<size_t>(sequence.superblock_index(row, col))] = change;
        }
    }
}

void adaptive_quantization(SequenceControl const& sequence, PictureControl& picture) {
    bool const temporal = picture.features.temporal_aq != 0 && !picture.sb_change.empty();
    if ((!sequence.lookahead_tools.aq && !temporal) || !sequence.lookahead_tools.delta_q) {
        return;
    }
    // Analysis precedes the choice of frame type. A 256x256 inter
    // superblock covers up to four of the original 128x128 probe grids.
    SequenceControl const& grid = sequence.for_frame(picture.is_intra());
    int const span = grid.superblock_size_mi / sequence.superblock_size_mi;
    auto& cells = picture.superblock_priors;
    cells.resize(static_cast<size_t>(grid.superblock_count()));
    for (int row = 0; row < grid.sb_rows; ++row) {
        for (int col = 0; col < grid.sb_cols; ++col) {
            auto const i = static_cast<size_t>(grid.superblock_index(row, col));
            PlaneRect const rect = grid.superblock_rect(0, row, col);
            uint32_t activity = 0;
            uint32_t change = 0;
            int const end_row = std::min((row + 1) * span, sequence.sb_rows);
            int const end_col = std::min((col + 1) * span, sequence.sb_cols);
            for (int r = row * span; r < end_row; ++r) {
                for (int c = col * span; c < end_col; ++c) {
                    auto const index = static_cast<size_t>(sequence.superblock_index(r, c));
                    activity += picture.sb_activity[index];
                    if (temporal) {
                        change += picture.sb_change[index];
                    }
                }
            }
            int const nx = (rect.width + probe_step - 1) / probe_step;
            int const ny = (rect.height + probe_step - 1) / probe_step;
            auto const samples = static_cast<uint32_t>(nx * ny * probe_size * probe_size);
            // Three qindex units per doubling of local variance, with a noise floor of
            // two sample levels RMS. A textured superblock can mask more error.
            uint32_t const variance = activity / samples;
            int score = sequence.lookahead_tools.aq
                            ? ((3 * learned_log2(variance + 4)) + (learned_one / 2)) / learned_one
                            : 0;
            if (temporal) {
                int const probes = nx * ny;
                // The common bias cancels in balance_offsets and keeps combined scores in int8_t.
                score += ((static_cast<int>(change) + (probes / 2)) / probes) - 48;
            }
            cells[i].qindex_offset = static_cast<int8_t>(cells[i].qindex_offset + score);
        }
    }
    int const limit = temporal && sequence.lookahead_tools.aq_segments == AqSegments::Off ? 16 : 8;
    balance_offsets(
        cells,
        std::min({limit, picture.qindex - 1, max_qindex(sequence.bit_depth) - picture.qindex})
    );
}

} // namespace nyav2
