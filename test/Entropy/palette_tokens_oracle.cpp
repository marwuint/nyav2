// Palette colour map syntax (palette_tokens, spec 5.20.8.4 and 5.20.8.5) against AVM.
//
// Three checks:
//  1. The colour context and colour order of every neighbour pattern, against
//     av2_get_palette_color_index_context.
//  2. Our writer's stream, decoded by AVM's av2_decode_palette_tokens: the map (all of the
//     block, so the edge extension too), the sentinel after each block and every byte of the
//     adapted FRAME_CONTEXT.
//  3. AVM's tokenizer (av2_tokenize_color_map) and its packing loop (pack_map_tokens, static in
//     bitstream.c, transcribed here) against our writer: the bytes, and the CDFs the
//     tokenizer and the packer adapt.
// Every block size palette allows, every palette size, both directions, the shared, luma and
// chroma trees, and blocks that cross the frame edge take part.

#include "Common/block_size.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/palette_tokens.hpp"
#include "Entropy/range_encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <print>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/blockd.h"
#include "av2/decoder/decoder.h"
#include "av2/encoder/block.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/avm_dsp_rtcd.h"

// av2/common/entropymode.h and av2/decoder/detokenize.h.
int av2_get_palette_color_index_context(
    uint8_t const* color_map,
    int stride,
    int r,
    int c,
    uint8_t* color_order,
    int* color_idx
);
void av2_decode_palette_tokens(MACROBLOCKD* xd, int plane, avm_reader* r);

// av2/encoder/tokenize.h, which cannot be included next to the decoder headers.
typedef struct {
    int8_t color_map_palette_size_idx;
    int8_t color_map_ctx_idx;
    uint8_t token;
    uint8_t identity_row_flag;
    uint8_t identity_row_ctx;
    uint8_t direction;
} TokenExtra;

void av2_tokenize_color_map(
    MACROBLOCK const* x,
    int plane,
    TokenExtra** t,
    BLOCK_SIZE bsize,
    TX_SIZE tx_size,
    COLOR_MAP_TYPE type,
    int allow_update_cdf,
    struct FRAME_COUNTS* counts
);
}

namespace {

using nyav2::BlockSize;
using nyav2::ColorMap;
using nyav2::FrameContext;
using nyav2::OnscreenSize;
using nyav2::PaletteDirection;
using nyav2::PaletteTokensSyntax;
using nyav2::RangeEncoder;
using nyav2::TreeType;

// frame_context_oracle checks the layout; FRAME_CONTEXT adds `int initialized` after the CDFs.
static_assert(sizeof(FrameContext) <= offsetof(FRAME_CONTEXT, initialized));
static_assert(static_cast<int>(TreeType::Shared) == SHARED_PART);
static_assert(static_cast<int>(TreeType::Luma) == LUMA_PART);
static_assert(static_cast<int>(TreeType::Chroma) == CHROMA_PART);
static_assert(nyav2::palette_row_flag_contexts == PALETTE_ROW_FLAG_CONTEXTS);
static_assert(nyav2::palette_color_contexts == PALETTE_COLOR_INDEX_CONTEXTS);
static_assert(nyav2::palette_num_neighbors == 3);
static_assert(nyav2::palette_min_size == PALETTE_MIN_SIZE);
static_assert(nyav2::palette_max_size == PALETTE_MAX_SIZE);
static_assert(PALETTE_MAP == 0);

constexpr int sentinel_bits = 8;
constexpr int side = nyav2::max_palette_block_side;
constexpr int map_kinds = 11;

using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

BlockSize block(int const i) {
    return static_cast<BlockSize>(i);
}

// Prints the first mismatches, then counts each as a failure.
void same(char const* const what, int const ours, int const theirs, int const where) {
    if (ours == theirs) {
        return;
    }
    static int printed = 0;
    if (printed++ < 40) {
        std::println(stderr, "{}: ours {} AVM {} (case {})", what, ours, theirs, where);
    }
    CHECK(ours == theirs);
}

bool same_contexts(FrameContext const& ours, FRAME_CONTEXT const& theirs, int const index) {
    if (std::memcmp(&ours, &theirs, sizeof(FrameContext)) == 0) {
        return true;
    }
    static int printed = 0;
    if (printed++ < 10) {
        auto const* a = reinterpret_cast<uint8_t const*>(&ours);
        auto const* b = reinterpret_cast<uint8_t const*>(&theirs);
        size_t offset = 0;
        while (a[offset] == b[offset]) {
            ++offset;
        }
        std::println(stderr, "adapted CDFs differ after block {} at byte {}", index, offset);
    }
    CHECK(false);
    return false;
}

// The block sizes palette allows (spec 5.20.5.3), checked against AVM's av2_allow_palette.
std::vector<int> allowed_sizes() {
    std::vector<int> sizes;
    for (int i = 0; i < BLOCK_SIZES_ALL; ++i) {
        nyav2::IntraBlockSyntax syntax;
        syntax.tools.allow_screen_content_tools = true;
        syntax.size = block(i);
        syntax.tree = TreeType::Shared;
        syntax.luma.mode = nyav2::PredictionMode::Dc;
        bool const ours = nyav2::palette_allowed(syntax);
        same(
            "palette_allowed",
            ours,
            av2_allow_palette(PLANE_TYPE_Y, 1, static_cast<BLOCK_SIZE>(i)),
            i
        );
        same(
            "palette_direction_coded",
            nyav2::palette_direction_coded(block(i)),
            block_size_wide[i] < 64 && block_size_high[i] < 64,
            i
        );
        if (ours) {
            sizes.push_back(i);
        }
    }
    return sizes;
}

// ---------------------------------------------------------------------------------------
// 1. Colour context and order.

// Every pattern of left, top-left and top colours, for every palette size and several sample
// positions (interior, first row, first column), against AVM.
void check_color_context() {
    constexpr std::array<std::array<int, 2>, 7> positions{{
        {1, 1},
        {5, 9},
        {63, 63},
        {0, 1},
        {0, 40},
        {1, 0},
        {30, 0},
    }};
    ColorMap map;
    std::array<uint8_t, side * side> theirs_map{};
    int where = 0;
    for (int n = nyav2::palette_min_size; n <= nyav2::palette_max_size; ++n) {
        for (auto const& [r, c] : positions) {
            int const left_values = c > 0 ? n : 1;
            int const top_values = r > 0 ? n : 1;
            int const corner_values = (r > 0 && c > 0) ? n : 1;
            for (int a = 0; a < left_values; ++a) {
                for (int b = 0; b < corner_values; ++b) {
                    for (int t = 0; t < top_values; ++t) {
                        for (int v = 0; v < n; ++v, ++where) {
                            if (c > 0) {
                                map.at(r, c - 1) = static_cast<uint8_t>(a);
                            }
                            if (r > 0 && c > 0) {
                                map.at(r - 1, c - 1) = static_cast<uint8_t>(b);
                            }
                            if (r > 0) {
                                map.at(r - 1, c) = static_cast<uint8_t>(t);
                            }
                            map.at(r, c) = static_cast<uint8_t>(v);
                            theirs_map = map.index;
                            std::array<uint8_t, PALETTE_MAX_SIZE> order{};
                            int index = -1;
                            int const ctx = av2_get_palette_color_index_context(
                                theirs_map.data(),
                                side,
                                r,
                                c,
                                order.data(),
                                &index
                            );
                            auto const ours = nyav2::palette_color_context(map, r, c, n);
                            same("color context", ours.context, ctx, where);
                            for (size_t i = 0; i < order.size(); ++i) {
                                same("color order", ours.order[i], order[i], where);
                            }
                            auto const found =
                                std::ranges::find(ours.order, static_cast<uint8_t>(v));
                            same(
                                "color order index",
                                static_cast<int>(found - ours.order.begin()),
                                index,
                                where
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Block cases.

struct Case {
    BlockSize size = BlockSize::Block8x8;
    TreeType tree = TreeType::Shared;
    int palette_size = 0;
    int mi_row = 0;
    int mi_col = 0;
    int mi_rows = 0;
    int mi_cols = 0;
    OnscreenSize onscreen;
    PaletteDirection direction = PaletteDirection::Rows; // for the decode check
    ColorMap map; // extended
    int kind = 0;
    int sentinel = 0;

    [[nodiscard]] PaletteTokensSyntax syntax(PaletteDirection const d) const {
        return {
            .size = size,
            .tree = tree,
            .palette_size = palette_size,
            .onscreen = onscreen,
            .direction = d,
        };
    }

    // `PlaneStart == 0 && PaletteSizeY`, written out here so a wrong library predicate shows.
    [[nodiscard]] bool coded() const {
        return tree != TreeType::Chroma && palette_size > 0;
    }
};

// A map of `kind`, covering the whole block, with colours below `n`:
//  0 random, 1 one colour, 2 constant rows (stripes), 3 constant columns, 4 rows that copy
//  the row above, 5 columns that copy the column on the left, 6 runs, 7 checkerboard,
//  8 two random colours, 9 diagonal ramp, 10 a constant first row under random rows.
void random_map(Rng& rng, ColorMap& map, int const kind, int const n, int const w, int const h) {
    auto const colour = [&] {
        return static_cast<uint8_t>(below(rng, n));
    };
    uint8_t const a = colour();
    uint8_t const b = colour();
    std::array<uint8_t, side> stripe{};
    for (int i = 0; i < side; ++i) {
        stripe[static_cast<size_t>(i)] =
            i > 0 && coin(rng) ? stripe[static_cast<size_t>(i) - 1] : colour();
    }
    for (int r = 0; r < h; ++r) {
        bool const copy_row = r > 0 && coin(rng, 60);
        for (int c = 0; c < w; ++c) {
            uint8_t v = 0;
            switch (kind) {
            case 0:
                v = colour();
                break;
            case 1:
                v = a;
                break;
            case 2:
                v = stripe[static_cast<size_t>(r)];
                break;
            case 3:
                v = stripe[static_cast<size_t>(c)];
                break;
            case 4:
                v = copy_row ? map.at(r - 1, c) : colour();
                break;
            case 5: // filled column by column below
                break;
            case 6:
                v = c > 0 && coin(rng, 85)   ? map.at(r, c - 1)
                    : r > 0 && coin(rng, 50) ? map.at(r - 1, c)
                                             : colour();
                break;
            case 7:
                v = ((r + c) & 1) != 0 ? a : b;
                break;
            case 8:
                v = coin(rng) ? a : b;
                break;
            case 9:
                v = static_cast<uint8_t>((r + c) % n);
                break;
            default:
                v = r == 0 ? a : colour();
                break;
            }
            map.at(r, c) = v;
        }
    }
    if (kind == 5) {
        // Columns copy the one on the left, or take a fresh random column.
        for (int c = 0; c < w; ++c) {
            bool const copy_column = c > 0 && coin(rng, 55);
            for (int r = 0; r < h; ++r) {
                map.at(r, c) = copy_column ? map.at(r, c - 1) : colour();
            }
        }
    }
}

Case random_case(Rng& rng, int const counter, std::vector<int> const& sizes) {
    Case k;
    int const size_count = static_cast<int>(sizes.size());
    k.size = block(sizes[static_cast<size_t>(counter % size_count)]);
    k.palette_size =
        nyav2::palette_min_size + ((counter / size_count) % (nyav2::palette_max_size - 1));
    int const tree_roll = below(rng, 100);
    k.tree = tree_roll < 55 ? TreeType::Shared : tree_roll < 85 ? TreeType::Luma : TreeType::Chroma;
    if (below(rng, 100) < 4) {
        k.palette_size = 0; // a block that has no palette
    }
    int const w = nyav2::block_width(k.size);
    int const h = nyav2::block_height(k.size);
    int const wmi = nyav2::block_width_mi(k.size);
    int const hmi = nyav2::block_height_mi(k.size);
    k.mi_row = below(rng, 6) * hmi;
    k.mi_col = below(rng, 6) * wmi;
    // The frame ends below or right of the block, or inside it.
    k.mi_rows = coin(rng, 55) ? k.mi_row + hmi + below(rng, 4) : k.mi_row + 1 + below(rng, hmi);
    k.mi_cols = coin(rng, 55) ? k.mi_col + wmi + below(rng, 4) : k.mi_col + 1 + below(rng, wmi);
    k.onscreen = nyav2::onscreen_size(k.size, k.mi_row, k.mi_col, k.mi_rows, k.mi_cols);
    k.direction = nyav2::palette_direction_coded(k.size) && coin(rng) ? PaletteDirection::Columns
                                                                        : PaletteDirection::Rows;
    k.kind = below(rng, map_kinds);
    int const n = std::max(k.palette_size, nyav2::palette_min_size);
    random_map(rng, k.map, k.kind, n, w, h);
    nyav2::extend_color_map(k.map, k.size, k.onscreen);
    k.sentinel = below(rng, 1 << sentinel_bits);
    same(
        "palette_tokens_coded",
        nyav2::palette_tokens_coded(k.syntax(k.direction)),
        k.coded(),
        counter
    );
    return k;
}

// The decoder's xd for one block: edges in 1/8 sample units, as set_mi_row_col does.
void set_geometry(MACROBLOCKD& xd, MB_MODE_INFO& mbmi, Case const& k) {
    int const wmi = nyav2::block_width_mi(k.size);
    int const hmi = nyav2::block_height_mi(k.size);
    xd.mb_to_right_edge = (k.mi_cols - wmi - k.mi_col) * 4 * 8;
    xd.mb_to_bottom_edge = (k.mi_rows - hmi - k.mi_row) * 4 * 8;
    xd.plane[0].subsampling_x = 0;
    xd.plane[0].subsampling_y = 0;
    mbmi = MB_MODE_INFO{};
    mbmi.sb_type[0] = static_cast<BLOCK_SIZE>(k.size);
    mbmi.palette_mode_info.palette_size[0] = static_cast<uint8_t>(k.palette_size);
}

struct Coverage {
    // [size][palette size][direction] over blocks that code a map.
    std::array<std::array<std::array<int, 2>, 9>, BLOCK_SIZES_ALL> block_runs{};
    std::array<int, 3> trees{};
    std::array<int, 3> cropped{}; // right, bottom, both
    int no_palette = 0;
    std::array<std::array<int, 3>, 4> identity{}; // [previous identity row context][flag]
    std::array<std::array<int, nyav2::palette_color_contexts>, 9> contexts{}; // [size][context]
    std::array<std::array<int, 2>, 9> uniform_branch{}; // [palette size][value >= m]
    std::array<int, map_kinds> kinds{};
    int edge_fill_columns = 0;
    int edge_fill_rows = 0;

    void check() const {
        for (int i = 0; i < BLOCK_SIZES_ALL; ++i) {
            if (!av2_allow_palette(PLANE_TYPE_Y, 1, static_cast<BLOCK_SIZE>(i))) {
                continue;
            }
            for (int n = nyav2::palette_min_size; n <= nyav2::palette_max_size; ++n) {
                for (int d = 0; d < 2; ++d) {
                    if (d == 1 && !nyav2::palette_direction_coded(block(i))) {
                        continue;
                    }
                    if (block_runs[static_cast<size_t>(i)][static_cast<size_t>(n)]
                                  [static_cast<size_t>(d)]
                        == 0) {
                        std::println(
                            stderr,
                            "size {} palette {} direction {} never coded",
                            i,
                            n,
                            d
                        );
                        CHECK(false);
                    }
                }
            }
        }
        for (size_t t = 0; t < trees.size(); ++t) {
            CHECK(trees[t] > 0);
        }
        for (size_t const c : std::array<size_t, 3>{0, 1, 2}) {
            CHECK(cropped[c] > 0);
        }
        CHECK(no_palette > 0);
        for (size_t prev = 0; prev < identity.size(); ++prev) {
            for (size_t flag = 0; flag < 3; ++flag) {
                if (prev == 3 && flag == 2) {
                    continue; // the first line cannot copy the one before it
                }
                if (identity[prev][flag] == 0) {
                    std::println(
                        stderr,
                        "identity_row context {} value {} never coded",
                        prev,
                        flag
                    );
                    CHECK(false);
                }
            }
        }
        for (int n = nyav2::palette_min_size; n <= nyav2::palette_max_size; ++n) {
            for (int ctx = 0; ctx < nyav2::palette_color_contexts; ++ctx) {
                if (ctx == 1 && n < 3) {
                    continue; // three different neighbours need three colours
                }
                if (contexts[static_cast<size_t>(n)][static_cast<size_t>(ctx)] == 0) {
                    std::println(stderr, "palette {} colour context {} never coded", n, ctx);
                    CHECK(false);
                }
            }
        }
        // NS(n) of the first index: a value below m is one literal short, the rest take
        // the extra bit. Palette sizes 2, 4 and 8 are powers of two and never take the extra bit.
        for (int n = nyav2::palette_min_size; n <= nyav2::palette_max_size; ++n) {
            bool const power_of_two = (n & (n - 1)) == 0;
            CHECK(uniform_branch[static_cast<size_t>(n)][0] > 0);
            CHECK(power_of_two == (uniform_branch[static_cast<size_t>(n)][1] == 0));
        }
        for (int kind = 0; kind < map_kinds; ++kind) {
            CHECK(kinds[static_cast<size_t>(kind)] > 0);
        }
        CHECK(edge_fill_columns > 0);
        CHECK(edge_fill_rows > 0);
    }
};

// Counts what a block exercises, from AVM's own tokens (`tokens` is rows * cols, in coding
// order, so the tokens of one line are consecutive).
void count_block(Coverage& cov, Case const& k, PaletteDirection const d, TokenExtra const* tokens) {
    auto const size = static_cast<size_t>(k.size);
    auto const n = static_cast<size_t>(k.palette_size);
    ++cov.block_runs[size][n][d == PaletteDirection::Columns ? 1 : 0];
    ++cov.kinds[static_cast<size_t>(k.kind)];
    bool const right = k.onscreen.width < nyav2::block_width(k.size);
    bool const bottom = k.onscreen.height < nyav2::block_height(k.size);
    cov.edge_fill_columns += right ? 1 : 0;
    cov.edge_fill_rows += bottom ? 1 : 0;
    ++cov.cropped[right && bottom ? 2 : right ? 0 : 1];
    int const line_length = d == PaletteDirection::Columns ? k.onscreen.height : k.onscreen.width;
    int const lines = d == PaletteDirection::Columns ? k.onscreen.width : k.onscreen.height;
    int index = 0;
    for (int line = 0; line < lines; ++line) {
        TokenExtra const& first = tokens[index];
        ++cov.identity[first.identity_row_ctx][first.identity_row_flag];
        for (int j = 0; j < line_length; ++j, ++index) {
            TokenExtra const& t = tokens[index];
            if (line == 0 && j == 0) {
                int const w = std::bit_width(static_cast<unsigned>(k.palette_size));
                int const m = (1 << w) - k.palette_size;
                ++cov.uniform_branch[n][t.token >= m ? 1 : 0];
            } else if (t.identity_row_flag != 2 && (t.identity_row_flag != 1 || j == 0)) {
                ++cov.contexts[n][static_cast<size_t>(t.color_map_ctx_idx)];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// 2. Our stream, decoded by AVM.

struct AvmDecoder {
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    std::unique_ptr<FRAME_CONTEXT> fc = std::make_unique<FRAME_CONTEXT>();
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mi = &mbmi;
    std::array<uint8_t, side * side> color_map{};
};

void check_decode(
    Rng& rng,
    std::vector<Case>& cases,
    FrameContext const& initial,
    int const frame
) {
    (void)rng;
    FrameContext fc = initial;
    RangeEncoder encoder;
    std::vector<FrameContext> after;
    for (Case const& k : cases) {
        nyav2::write_palette_tokens(encoder, fc, k.syntax(k.direction), k.map);
        encoder.encode_bypass(static_cast<uint32_t>(k.sentinel), sentinel_bits);
        after.push_back(fc);
    }
    std::vector<uint8_t> const bytes = encoder.finish();

    AvmDecoder avm;
    std::memset(avm.fc.get(), 0, sizeof(FRAME_CONTEXT));
    std::memcpy(avm.fc.get(), &initial, sizeof(FrameContext));
    MACROBLOCKD& xd = *avm.xd;
    xd = MACROBLOCKD{};
    xd.tile_ctx = avm.fc.get();
    xd.mi = &avm.mi;
    xd.plane[0].color_index_map = avm.color_map.data();
    xd.color_index_map_offset[0] = 0;

    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    int index = 0;
    for (Case const& k : cases) {
        int const where = (frame * static_cast<int>(cases.size())) + index;
        set_geometry(xd, avm.mbmi, k);
        // Our onscreen size is what AVM computes from the geometry.
        int rows = 0;
        int cols = 0;
        av2_get_block_dimensions(
            static_cast<BLOCK_SIZE>(k.size),
            0,
            &xd,
            nullptr,
            nullptr,
            &rows,
            &cols
        );
        same("onscreen width", k.onscreen.width, cols, where);
        same("onscreen height", k.onscreen.height, rows, where);
        if (k.coded()) {
            avm.color_map.fill(0xff);
            av2_decode_palette_tokens(&xd, 0, &reader);
            int const bw = nyav2::block_width(k.size);
            int const bh = nyav2::block_height(k.size);
            for (int r = 0; r < bh; ++r) {
                for (int c = 0; c < bw; ++c) {
                    same(
                        "color map",
                        k.map.at(r, c),
                        avm.color_map
                            [(static_cast<size_t>(r) * static_cast<size_t>(bw))
                             + static_cast<size_t>(c)],
                        where
                    );
                }
            }
        }
        same("sentinel", k.sentinel, avm_read_literal(&reader, sentinel_bits, ACCT_INFO()), where);
        if (!same_contexts(after[static_cast<size_t>(index)], *avm.fc, where)) {
            break;
        }
        ++index;
    }
}

// ---------------------------------------------------------------------------------------
// 3. AVM's tokenizer and packer.

// AVM pack_map_tokens (av2/encoder/bitstream.c, static), transcribed. `ctx` is the
// xd->tile_ctx it reads and adapts through avm_write_symbol.
void pack_map_tokens(
    FRAME_CONTEXT* ctx,
    avm_writer* w,
    TokenExtra const** tp,
    int const n,
    int const cols,
    int const rows,
    bool const direction_allowed
) {
    TokenExtra const* p = *tp;
    int const direction = direction_allowed ? p->direction : 0;
    if (direction_allowed) {
        avm_write_bit(w, p->direction);
    }
    int const ax1_limit = direction ? rows : cols;
    int const ax2_limit = direction ? cols : rows;
    for (int ax2 = 0; ax2 < ax2_limit; ax2++) {
        int const identity_row_flag = p->identity_row_flag;
        avm_write_symbol(w, identity_row_flag, ctx->identity_row_cdf_y[p->identity_row_ctx], 3);
        for (int ax1 = 0; ax1 < ax1_limit; ax1++) {
            if (ax2 == 0 && ax1 == 0) {
                // write_uniform( w, n, p->token )
                int const l = get_unsigned_bits(static_cast<unsigned>(n));
                int const m = (1 << l) - n;
                if (p->token < m) {
                    avm_write_literal(w, p->token, l - 1);
                } else {
                    avm_write_literal(w, m + ((p->token - m) >> 1), l - 1);
                    avm_write_literal(w, (p->token - m) & 1, 1);
                }
            } else if (!(identity_row_flag == 2) && (!(identity_row_flag == 1) || ax1 == 0)) {
                avm_write_symbol(
                    w,
                    p->token,
                    ctx->palette_y_color_index_cdf[p->color_map_palette_size_idx]
                                                  [p->color_map_ctx_idx],
                    n
                );
            }
            p++;
        }
    }
    *tp = p;
}

struct AvmEncoder {
    std::unique_ptr<MACROBLOCK> x{static_cast<MACROBLOCK*>(std::calloc(1, sizeof(MACROBLOCK)))};
    std::unique_ptr<FRAME_CONTEXT> scratch = std::make_unique<FRAME_CONTEXT>();
    std::unique_ptr<FRAME_CONTEXT> packed = std::make_unique<FRAME_CONTEXT>();
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mi = &mbmi;
    std::array<uint8_t, side * side> color_map{};
    std::vector<TokenExtra> tokens = std::vector<TokenExtra>(side * side);
};

void check_encode(
    Rng& rng,
    std::vector<Case> const& cases,
    FrameContext const& initial,
    Coverage& cov,
    int const frame
) {
    AvmEncoder avm;
    std::memset(avm.scratch.get(), 0, sizeof(FRAME_CONTEXT));
    std::memcpy(avm.scratch.get(), &initial, sizeof(FrameContext));
    std::memcpy(avm.packed.get(), avm.scratch.get(), sizeof(FRAME_CONTEXT));
    MACROBLOCK& x = *avm.x;
    MACROBLOCKD& xd = x.e_mbd;
    xd.tile_ctx = avm.scratch.get();
    xd.mi = &avm.mi;
    xd.plane[0].color_index_map = avm.color_map.data();

    std::vector<uint8_t> buffer(1 << 20);
    avm_writer writer{};
    writer.allow_update_cdf = 1;
    avm_start_encode(&writer, buffer.data());

    FrameContext fc = initial;
    RangeEncoder encoder;
    int index = 0;
    for (Case const& k : cases) {
        int const where = (frame * static_cast<int>(cases.size())) + index;
        ++index;
        ++cov.trees[static_cast<size_t>(k.tree)];
        cov.no_palette += k.palette_size == 0 ? 1 : 0;
        if (!k.coded()) {
            continue; // AVM tokenizes and packs the planes that hold a palette only
        }
        set_geometry(xd, avm.mbmi, k);
        int const bw = nyav2::block_width(k.size);
        int const bh = nyav2::block_height(k.size);
        // The tokenizer reads the map with the block width as stride.
        for (int r = 0; r < bh; ++r) {
            for (int c = 0; c < bw; ++c) {
                avm.color_map
                    [(static_cast<size_t>(r) * static_cast<size_t>(bw)) + static_cast<size_t>(c)] =
                    k.map.at(r, c);
            }
        }
        // Random costs choose between the two directions.
        for (auto& row : x.mode_costs.palette_y_row_flag_cost) {
            for (int& cost : row) {
                cost = below(rng, 2000);
            }
        }
        for (auto& by_size : x.mode_costs.palette_y_color_cost) {
            for (auto& by_context : by_size) {
                for (int& cost : by_context) {
                    cost = below(rng, 2000);
                }
            }
        }
        TokenExtra* end = avm.tokens.data();
        av2_tokenize_color_map(
            &x,
            0,
            &end,
            static_cast<BLOCK_SIZE>(k.size),
            TX_4X4,
            PALETTE_MAP,
            1,
            nullptr
        );
        same(
            "token count",
            static_cast<int>(end - avm.tokens.data()),
            k.onscreen.width * k.onscreen.height,
            where
        );
        auto const direction = static_cast<PaletteDirection>(avm.tokens[0].direction);
        count_block(cov, k, direction, avm.tokens.data());

        TokenExtra const* tp = avm.tokens.data();
        int rows = 0;
        int cols = 0;
        av2_get_block_dimensions(
            static_cast<BLOCK_SIZE>(k.size),
            0,
            &xd,
            nullptr,
            nullptr,
            &rows,
            &cols
        );
        pack_map_tokens(
            avm.packed.get(),
            &writer,
            &tp,
            k.palette_size,
            cols,
            rows,
            bw < 64 && bh < 64
        );
        nyav2::write_palette_tokens(encoder, fc, k.syntax(direction), k.map);
        // The tokenizer adapts its context the way the packer does, and ours follows both.
        if (!same_contexts(fc, *avm.scratch, where) || !same_contexts(fc, *avm.packed, where)) {
            return;
        }
    }
    avm_stop_encode(&writer);
    std::vector<uint8_t> const ours = encoder.finish();
    std::vector<uint8_t> const theirs(buffer.begin(), buffer.begin() + writer.pos);
    CHECK(ours == theirs);
}

void check_frame(
    Rng& rng,
    std::vector<int> const& sizes,
    int const frame,
    Coverage& cov,
    int& counter
) {
    FrameContext initial;
    nyav2::init_default(initial, below(rng, nyav2::max_base_qindex + 1), coin(rng));
    constexpr int blocks_per_frame = 12;
    std::vector<Case> cases;
    for (int i = 0; i < blocks_per_frame; ++i) {
        cases.push_back(random_case(rng, counter++, sizes));
    }
    check_decode(rng, cases, initial, frame);
    check_encode(rng, cases, initial, cov, frame);
}

} // namespace

int main() {
    // The range decoder runs through an rtcd pointer; pin it to the C kernel.
    setenv("AVM_SIMD_CAPS", "0", 1);
    avm_dsp_rtcd();

    std::vector<int> const sizes = allowed_sizes();
    CHECK(sizes.size() == 20);
    check_color_context();

    Rng rng(20261209);
    Coverage coverage;
    int counter = 0;
    for (int frame = 0; frame < 400; ++frame) {
        check_frame(rng, sizes, frame, coverage, counter);
    }
    coverage.check();
    return check_result();
}
