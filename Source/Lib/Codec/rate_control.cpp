#include "Codec/rate_control.hpp"

#include "Codec/dev_knobs.hpp"
#include "Codec/tpl.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

constexpr int qindex_per_depth_bit = 24;

// Quantizer index offsets by structure and number of temporal layers: {key, layer 0, ...,
// layer 5}. The top layer is coded at the `--qp` base, as in AVM, the base layer below it in
// even steps, and the key 16 below the base. Measured on 17 frames of the four 1080p clips at
// `--qp` 110 to 210, preset 12, by the mean BD-rate of PSNR-Y and XPSNR (ticket 65): random
// access 4 layers with steps of 6 and 5 layers with steps of 4, low delay 4 layers with steps
// of 4. The rows not measured put the base layer 16 below the top.
using OffsetRow = std::array<int8_t, 1 + max_hierarchical_levels>;
constexpr std::array<OffsetRow, max_hierarchical_levels> random_access_offsets{
    OffsetRow{-16, 0, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, -8, 0, 0, 0, 0},
    OffsetRow{-34, -18, -12, -6, 0, 0, 0},
    OffsetRow{-32, -16, -12, -8, -4, 0, 0},
    OffsetRow{-32, -16, -13, -10, -6, -3, 0},
};
constexpr std::array<OffsetRow, max_hierarchical_levels> low_delay_offsets{
    OffsetRow{-16, 0, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, 0, 0, 0, 0, 0},
    OffsetRow{-32, -16, -8, 0, 0, 0, 0},
    OffsetRow{-28, -12, -8, -4, 0, 0, 0},
    OffsetRow{-32, -16, -12, -8, -4, 0, 0},
    OffsetRow{-32, -16, -13, -10, -6, -3, 0},
};

} // namespace

LayerOffsets layer_offsets(StructureConfig const& structure) {
    if (structure.key_interval == 1) {
        return {};
    }
    auto const& table =
        structure.kind == StructureKind::LowDelay ? low_delay_offsets : random_access_offsets;
    OffsetRow const& row = table[static_cast<size_t>(structure.levels - 1)];
    LayerOffsets offsets{.key = row[0]};
    std::ranges::copy(std::span{row}.subspan(1), offsets.layers.begin());
    return offsets;
}

QpDecision assign_qp(RateControlConfig const& config, RateControlInput const& input) {
    int const depth_offset = (bit_count(input.bit_depth) - 8) * qindex_per_depth_bit;
    int const lowest = min_qindex + 1;
    int const highest = max_qindex(input.bit_depth);
    int const picture_offset = input.type == FrameType::Key
                                   ? config.offsets.key
                                   : config.offsets.layers[input.temporal_layer];
    int const table = std::clamp(config.qp + depth_offset + picture_offset, lowest, highest);
    if (!input.retained_q16) {
        return {.qindex = table};
    }
    // The model may code a picture finer than the table, never coarser. Unbounded, it coded keys
    // up to 32 indices coarser, which gained in PSNR-Y and lost in SSIM and XPSNR (ticket 68).
    int const leaf = std::clamp(config.qp + depth_offset, lowest, highest);
    int const modelled = leaf + tpl_picture_offset(*input.retained_q16, leaf, input.bit_depth);
    if (dev_knob("RC_NOFLOOR", 0) != 0) {
        return {.qindex = std::clamp(modelled, lowest, highest)};
    }
    return {.qindex = std::min(table, modelled)};
}

} // namespace nyav2
