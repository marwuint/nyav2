// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/tokenize.c (the choice of identity_row_y), av2/encoder/bitstream.c

#include "Entropy/palette_tokens.hpp"

#include "Common/block_size.hpp"
#include "Common/syntax_limits.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace nyav2 {

namespace {

// The spec's PALETTE_COLORS: entries of ColorOrder and of the score array.
constexpr size_t palette_colors = 8;
// The spec's PALETTE_MAX_COLOR_CONTEXT_HASH.
constexpr size_t max_color_context_hash = 8;

// Palette_Color_Hash_Multipliers and Palette_Color_Context. The spec's attachments
// (palette_color_hash_multipliers.h, palette_color_context.h) are not in our spec checkout, so
// the values are the ones that reproduce AVM's colour context for every neighbour pattern; the
// oracle checks all of them. A negative entry is a hash no neighbour pattern reaches.
constexpr std::array<int, palette_num_neighbors> color_hash_multipliers{1, 2, 2};
constexpr std::array<int, max_color_context_hash + 1> color_context_of_hash{
    -1,
    -1,
    0,
    -1,
    -1,
    4,
    3,
    2,
    1,
};

// The spec's (r, c) of position `j` on line `i`: a row for `Rows`, a column for `Columns`.
struct Position {
    int row = 0;
    int col = 0;
};

[[nodiscard]] Position position_of(PaletteDirection const direction, int const line, int const j) {
    return direction == PaletteDirection::Columns ? Position{.row = j, .col = line}
                                                  : Position{.row = line, .col = j};
}

// The spec's NS(n) for a value in 0 to n - 1: AVM write_uniform. `n` is at least 2.
template<class Encoder>
void write_uniform(Encoder& encoder, int const n, int const value) NY_PRE(
    n >= 2 && n <= 8
) NY_PRE(value >= 0 && value < n) {
    int const w = std::bit_width(static_cast<unsigned>(n)); // FloorLog2( n ) + 1
    int const m = static_cast<int>(1U << static_cast<unsigned>(w)) - n;
    if (value < m) {
        encoder.encode_bypass(static_cast<uint32_t>(value), w - 1);
    } else {
        encoder.encode_bypass(static_cast<uint32_t>(m + ((value - m) / 2)), w - 1);
        encoder.encode_bypass_bool((value - m) % 2 != 0);
    }
}

} // namespace

OnscreenSize onscreen_size(
    BlockSize const size,
    int const mi_row,
    int const mi_col,
    int const mi_rows,
    int const mi_cols
) {
    return {
        .width = std::min(block_width(size), (mi_cols - mi_col) * mi_size),
        .height = std::min(block_height(size), (mi_rows - mi_row) * mi_size),
    };
}

bool palette_direction_coded(BlockSize const size) {
    return block_width(size) < transverse_palette_limit
           && block_height(size) < transverse_palette_limit;
}

// AV2 spec 5.20.8.5.
PaletteColorContext palette_color_context(
    ColorMap const& map,
    int const row,
    int const col,
    int const palette_size
) {
    std::array<int, palette_colors> scores{};
    PaletteColorContext result;
    for (size_t i = 0; i < palette_colors; ++i) {
        result.order[i] = static_cast<uint8_t>(i);
    }
    if (col > 0) {
        scores[map.at(row, col - 1)] += 2;
    }
    if (row > 0 && col > 0) {
        scores[map.at(row - 1, col - 1)] += 1;
    }
    if (row > 0) {
        scores[map.at(row - 1, col)] += 2;
    }
    auto const n = static_cast<size_t>(palette_size);
    for (size_t i = 0; i < palette_num_neighbors; ++i) {
        int max_score = scores[i];
        size_t max_index = i;
        for (size_t j = i + 1; j < n; ++j) {
            // A higher score wins; on a tie the left neighbour's colour does.
            bool const tie_to_left =
                scores[j] > 0 && scores[j] == max_score && col > 0 && j == map.at(row, col - 1);
            if (scores[j] > max_score || tie_to_left) {
                max_score = scores[j];
                max_index = j;
            }
        }
        if (max_index != i) {
            max_score = scores[max_index];
            uint8_t const max_order = result.order[max_index];
            for (size_t k = max_index; k > i; --k) {
                scores[k] = scores[k - 1];
                result.order[k] = result.order[k - 1];
            }
            scores[i] = max_score;
            result.order[i] = max_order;
        }
    }
    int hash = 0;
    for (size_t i = 0; i < palette_num_neighbors; ++i) {
        hash += scores[i] * color_hash_multipliers[i];
    }
    NY_ASSERT(hash >= 0 && std::cmp_less(hash, color_context_of_hash.size()));
    result.context = color_context_of_hash[static_cast<size_t>(hash)];
    NY_ASSERT(result.context >= 0 && result.context < palette_color_contexts);
    return result;
}

// AV2 spec 5.20.8.4, the two fill loops at the end.
void extend_color_map(ColorMap& map, BlockSize const size, OnscreenSize const onscreen) {
    int const width = block_width(size);
    int const height = block_height(size);
    for (int i = 0; i < onscreen.height; ++i) {
        for (int j = onscreen.width; j < width; ++j) {
            map.at(i, j) = map.at(i, onscreen.width - 1);
        }
    }
    for (int i = onscreen.height; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            map.at(i, j) = map.at(onscreen.height - 1, j);
        }
    }
}

int identity_row_choice(
    ColorMap const& map,
    OnscreenSize const onscreen,
    PaletteDirection const direction,
    int const line
) {
    int const length = direction == PaletteDirection::Columns ? onscreen.height : onscreen.width;
    if (line > 0) {
        bool copy = true;
        for (int j = 0; j < length && copy; ++j) {
            Position const p = position_of(direction, line, j);
            Position const before = position_of(direction, line - 1, j);
            copy = map.at(p.row, p.col) == map.at(before.row, before.col);
        }
        if (copy) {
            return 2;
        }
    }
    for (int j = 1; j < length; ++j) {
        Position const p = position_of(direction, line, j);
        Position const before = position_of(direction, line, j - 1);
        if (map.at(p.row, p.col) != map.at(before.row, before.col)) {
            return 0;
        }
    }
    return 1;
}

// AV2 spec 5.20.8.4.
template<class Encoder>
void write_palette_tokens(
    Encoder& encoder,
    FrameContext& fc,
    PaletteTokensSyntax const& block,
    ColorMap const& map
) {
    if (!palette_tokens_coded(block)) {
        return;
    }
    if (palette_direction_coded(block.size)) {
        encoder.encode_bypass_bool(block.direction == PaletteDirection::Columns);
    }
    bool const columns = block.direction == PaletteDirection::Columns;
    int const outer_limit = columns ? block.onscreen.width : block.onscreen.height;
    int const inner_limit = columns ? block.onscreen.height : block.onscreen.width;
    // prevIdentityRow starts at PALETTE_ROW_FLAG_CONTEXTS - 1, the context of the first line.
    int previous_identity_row = palette_row_flag_contexts - 1;
    for (int i = 0; i < outer_limit; ++i) {
        int const identity_row = identity_row_choice(map, block.onscreen, block.direction, i);
        encoder.encode_symbol(
            identity_row,
            fc.identity_row_cdf_y[static_cast<size_t>(previous_identity_row)],
            3
        );
        for (int j = 0; j < inner_limit; ++j) {
            if (identity_row == 2 || (identity_row == 1 && j > 0)) {
                continue; // copied from a neighbour, nothing is coded
            }
            Position const p = position_of(block.direction, i, j);
            int const value = map.at(p.row, p.col);
            NY_ASSERT(value < block.palette_size);
            if (p.row == 0 && p.col == 0) {
                write_uniform(encoder, block.palette_size, value);
                continue;
            }
            PaletteColorContext const color =
                palette_color_context(map, p.row, p.col, block.palette_size);
            auto const* const found = std::ranges::find(color.order, static_cast<uint8_t>(value));
            NY_ASSERT(found != color.order.end());
            encoder.encode_symbol(
                static_cast<int>(found - color.order.begin()),
                fc.palette_y_color_index_cdf[static_cast<size_t>(block.palette_size - 2)]
                                            [static_cast<size_t>(color.context)],
                block.palette_size
            );
        }
        previous_identity_row = identity_row;
    }
}

// The syntax is written by the range encoder and costed by the rate estimator.
template void write_palette_tokens<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    PaletteTokensSyntax const&,
    ColorMap const&
);
template void write_palette_tokens<CostCounter>(
    CostCounter&,
    FrameContext&,
    PaletteTokensSyntax const&,
    ColorMap const&
);

} // namespace nyav2
