#pragma once

#include "Common/sample.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/palette_tokens.hpp"

#include <inplace_vector>

namespace nyav2 {

struct PaletteChoice {
    Palette palette{};
    PaletteDirection direction = PaletteDirection::Rows;
};

using PaletteCandidates = std::inplace_vector<Palette, 4>;

// Fit a few palettes to the visible part of a luma block. Ignore flat and textured blocks.
[[nodiscard]] PaletteCandidates
fit_palettes(ConstPlaneView source, PaletteCache const& cache, BitDepth depth) NY_PRE(
    source.width > 0 && source.width <= max_palette_block_side
) NY_PRE(source.height > 0 && source.height <= max_palette_block_side) NY_PRE(depth == BitDepth::Eight || depth == BitDepth::Ten);

// Build ColorMapY once per candidate. Returns prediction SSE over the visible samples.
[[nodiscard]] int64_t palette_map(
    ConstPlaneView source,
    BlockSize size,
    Palette const& palette,
    ColorMap& map
) NY_PRE(palette_tokens_args_valid(size, {source.width, source.height}, palette.size));

// AV2 spec 7.13.4. The transform block starts at (x,y) relative to the luma block.
void predict_palette(PlaneView prediction, Palette const& palette, ColorMap const& map, int x, int y) NY_PRE(
    x >= 0 && y >= 0 && x + prediction.width <= max_palette_block_side
    && y + prediction.height <= max_palette_block_side
) NY_PRE(palette.size >= palette_min_size && palette.size <= palette_max_size);

} // namespace nyav2
