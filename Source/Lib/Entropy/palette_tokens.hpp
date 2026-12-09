// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/tokenize.c (the choice of identity_row_y), av2/encoder/bitstream.c

#pragma once

#include "Common/block_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

// The luma colour index map of a palette block: AV2 spec 5.20.8.4 (palette_tokens), 5.20.8.5
// (get_palette_color_context), 6.19.8.3 and the CDF selection of 8.3.2 (identity_row_y,
// palette_color_idx_y).
//
// The spec codes a colour map for the luma plane only: `palette_tokens` guards on
// `PlaneStart == 0 && PaletteSizeY`, and there is no chroma palette syntax (the UV palette
// CDFs of FrameContext are never coded; see Docs/avm-spec-divergences.md). A block of the
// chroma tree, or with no palette, writes nothing.
//
// `write_palette_tokens` goes after the block's mode info (`write_intra_frame_mode_info`) and
// before its transform size, as in decode_block. It adapts the CDFs it uses.

namespace nyav2 {

// AVM: PALETTE_ROW_FLAG_CONTEXTS; the spec's PALETTE_ROW_FLAG_CONTEXTS.
inline constexpr int palette_row_flag_contexts = 4;
// AVM: PALETTE_COLOR_INDEX_CONTEXTS; the spec's PALETTE_COLOR_CONTEXTS.
inline constexpr int palette_color_contexts = 5;
// AVM: PALETTE_NUM_NEIGHBORS (left, top-left and top).
inline constexpr int palette_num_neighbors = 3;
// Largest side of a block that can hold a palette: the spec's palette_allowed rule needs
// width and height of at most 64.
inline constexpr int max_palette_block_side = 64;
// palette_direction is read only when both sides are below this.
inline constexpr int transverse_palette_limit = 64;

// The spec's palette_direction: whether the map is coded row by row or column by column.
enum class PaletteDirection : uint8_t {
    Rows, // palette_direction 0
    Columns, // palette_direction 1
};

// The spec's ColorMapY of one block: palette indices in raster order, stride
// `max_palette_block_side`. The block's width and height are not stored; callers pass them
// with the block size.
struct ColorMap {
    std::array<uint8_t, size_t{max_palette_block_side} * max_palette_block_side> index{};

    [[nodiscard]] uint8_t& at(int const row, int const col) NY_PRE(
        row >= 0 && row < max_palette_block_side && col >= 0 && col < max_palette_block_side
    ) {
        return index
            [(static_cast<size_t>(row) * max_palette_block_side) + static_cast<size_t>(col)];
    }

    [[nodiscard]] uint8_t at(int const row, int const col) const NY_PRE(
        row >= 0 && row < max_palette_block_side && col >= 0 && col < max_palette_block_side
    ) {
        return index
            [(static_cast<size_t>(row) * max_palette_block_side) + static_cast<size_t>(col)];
    }
};

// The part of the block inside the frame, in luma samples: the spec's onscreenWidth and
// onscreenHeight. Only this part is coded.
struct OnscreenSize {
    int width = 0;
    int height = 0;

    [[nodiscard]] bool operator==(OnscreenSize const&) const = default;
};

// Spec 5.20.8.4: `Min(block size, (MiCols - MiCol) * MI_SIZE)` and the same for the height.
// `mi_row` and `mi_col` are in 4x4 units and inside the frame.
[[nodiscard]] OnscreenSize
onscreen_size(BlockSize size, int mi_row, int mi_col, int mi_rows, int mi_cols) NY_PRE(
    is_valid(size)
) NY_PRE(mi_row >= 0 && mi_row < mi_rows && mi_col >= 0 && mi_col < mi_cols);

// Spec 5.20.8.4: whether `palette_direction` is coded (both sides below 64); otherwise the
// map is coded by rows.
[[nodiscard]] bool palette_direction_coded(BlockSize size) NY_PRE(is_valid(size));

// Result of get_palette_color_context (5.20.8.5) for one sample.
struct PaletteColorContext {
    // Palette_Color_Context[ ColorContextHash ]: the CDF context of palette_color_idx_y.
    int context = 0;
    // ColorOrder: ColorOrder[ palette_color_idx_y ] is the palette index the symbol stands
    // for. Entries past the palette size hold the indices that no neighbour uses.
    std::array<uint8_t, 8> order{};
};

// Arguments of `palette_color_context`: sample (row, col) is not the first and lies inside a
// block that holds a palette of `palette_size` colours.
[[nodiscard]] constexpr bool palette_color_context_args_valid(
    int const row,
    int const col,
    int const palette_size
) {
    return row >= 0 && row < max_palette_block_side && col >= 0 && col < max_palette_block_side
           && (row > 0 || col > 0) && palette_size >= 2 && palette_size <= 8;
}

// Spec 5.20.8.5, from the three neighbours left, top-left and top of sample (row, col). The
// samples read must already hold palette indices below `palette_size`.
[[nodiscard]] PaletteColorContext palette_color_context(
    ColorMap const& map,
    int row,
    int col,
    int palette_size
) NY_PRE(palette_color_context_args_valid(row, col, palette_size));

// Arguments of `extend_color_map` and `write_palette_tokens`: a block that holds a palette
// and an onscreen part that is a 4x4-aligned part of it.
[[nodiscard]] constexpr bool palette_tokens_args_valid(
    BlockSize const size,
    OnscreenSize const onscreen,
    int const palette_size
) {
    return is_valid(size) && block_width(size) <= max_palette_block_side
           && block_height(size) <= max_palette_block_side && onscreen.width >= 4
           && onscreen.width <= block_width(size) && onscreen.height >= 4
           && onscreen.height <= block_height(size) && palette_size >= 2 && palette_size <= 8;
}

// The colour map the decoder rebuilds (the end of 5.20.8.4): the coded onscreen part is kept,
// and the columns right of it repeat the last onscreen column, the rows below repeat the last
// onscreen row. The encoder's reconstruction reads this map.
void extend_color_map(ColorMap& map, BlockSize size, OnscreenSize onscreen) NY_PRE(
    is_valid(size) && block_width(size) <= max_palette_block_side
    && block_height(size) <= max_palette_block_side && onscreen.width >= 1
    && onscreen.width <= block_width(size) && onscreen.height >= 1
    && onscreen.height <= block_height(size)
);

// The value `identity_row_y` takes for line `line` of the map, chosen the way AVM's tokenizer
// does: 2 (copy the previous line) when the line equals it, else 1 (one colour) when the line is
// constant, else 0. A "line" is a row for `Rows` and a column for `Columns`. Line 0 never
// gets 2.
[[nodiscard]] int
identity_row_choice(ColorMap const& map, OnscreenSize onscreen, PaletteDirection direction, int line) NY_PRE(
    onscreen.width >= 1 && onscreen.height >= 1
) NY_PRE(line >= 0 && line < (direction == PaletteDirection::Columns ? onscreen.width : onscreen.height));

// The decisions of one block's colour map.
struct PaletteTokensSyntax {
    BlockSize size = BlockSize::Block8x8;
    TreeType tree = TreeType::Shared;
    int palette_size = 0; // PaletteSizeY; 0 for no palette
    OnscreenSize onscreen;
    // Codes the map by rows or by columns. Columns only where `palette_direction_coded`.
    PaletteDirection direction = PaletteDirection::Rows;
};

// Whether the block codes a colour map at all (`PlaneStart == 0 && PaletteSizeY`).
[[nodiscard]] constexpr bool palette_tokens_coded(PaletteTokensSyntax const& block) {
    return block.tree != TreeType::Chroma && block.palette_size > 0;
}

// `Encoder` is `RangeEncoder`, or `CostCounter` (rate_estimator.hpp) to cost the syntax
// without coding it; the .cpp instantiates both.
// Writes palette_tokens (5.20.8.4) for a block and adapts `identity_row_y` and
// `palette_color_idx_y` CDFs. Only the onscreen part of `map` is read, and every index there
// must be below `palette_size` (a test checks this; the contract cannot scan the map).
template<class Encoder>
void write_palette_tokens(
    Encoder& encoder,
    FrameContext& fc,
    PaletteTokensSyntax const& block,
    ColorMap const& map
)
    NY_PRE(!palette_tokens_coded(block) || palette_tokens_args_valid(block.size, block.onscreen, block.palette_size))
        NY_PRE(block.palette_size == 0 || (block.palette_size >= 2 && block.palette_size <= 8))
            NY_PRE(block.direction == PaletteDirection::Rows || palette_direction_coded(block.size));

} // namespace nyav2
