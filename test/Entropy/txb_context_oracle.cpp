#include "Common/block_size.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/txb_context.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/txb_common.h"
}

namespace {

using nyav2::BlockSize;
using nyav2::TxClass;
using nyav2::TxSize;
using nyav2::TxType;

constexpr std::array<TxClass, 3> all_classes{TxClass::Class2d, TxClass::Horiz, TxClass::Vert};

// The AVM and ours must have the same numeric class and padding constants.
static_assert(static_cast<int>(TxClass::Class2d) == TX_CLASS_2D);
static_assert(static_cast<int>(TxClass::Horiz) == TX_CLASS_HORIZ);
static_assert(static_cast<int>(TxClass::Vert) == TX_CLASS_VERT);
static_assert(nyav2::tx_pad_hor == TX_PAD_HOR);
static_assert(nyav2::tx_pad_hor_log2 == TX_PAD_HOR_LOG2);
static_assert(nyav2::tx_pad_left == TX_PAD_LEFT);
static_assert(nyav2::tx_pad_top == TX_PAD_TOP);
static_assert(nyav2::tx_pad_bottom == TX_PAD_BOTTOM);
static_assert(nyav2::tx_pad_ver == TX_PAD_VER);
static_assert(nyav2::tx_pad_end == TX_PAD_END);
static_assert(nyav2::tx_pad_2d == TX_PAD_2D);
static_assert(nyav2::num_base_levels == NUM_BASE_LEVELS);
static_assert(nyav2::lf_num_base_levels == LF_NUM_BASE_LEVELS);
static_assert(nyav2::coeff_base_range == COEFF_BASE_RANGE);
static_assert(nyav2::max_val_br_ctx == MAX_VAL_BR_CTX);
static_assert(nyav2::coeff_context_bits == COEFF_CONTEXT_BITS);
static_assert(nyav2::coeff_context_mask == COEFF_CONTEXT_MASK);
static_assert(nyav2::txb_skip_contexts == TXB_SKIP_CONTEXTS);
static_assert(nyav2::v_txb_skip_context_offset == V_TXB_SKIP_CONTEXT_OFFSET);
static_assert(nyav2::coeff_base_ph_contexts == COEFF_BASE_PH_CONTEXTS);
static_assert(nyav2::lf_sig_coef_contexts_2d == LF_SIG_COEF_CONTEXTS_2D);
static_assert(nyav2::lf_sig_coef_contexts_2d_uv == LF_SIG_COEF_CONTEXTS_2D_UV);

// Prints the first mismatches of each kind, then counts them all as one failure.
void same(char const* const what, int const ours, int const theirs, int const where) {
    if (ours == theirs) {
        return;
    }
    static int printed = 0;
    if (printed++ < 40) {
        std::println(stderr, "{}: ours {} AVM {} (at {})", what, ours, theirs, where);
    }
    CHECK(ours == theirs);
}

// Uniform draw below `limit`.
uint32_t below(std::mt19937& rng, uint32_t const limit) {
    return static_cast<uint32_t>(rng() % limit);
}

// A random level: mostly 0 and small, sometimes large, rarely any byte (the AVM clip tables
// cover all 256 values; real buffers hold at most 127).
uint8_t random_level(std::mt19937& rng) {
    uint32_t const pick = below(rng, 100);
    if (pick < 45) {
        return 0;
    }
    if (pick < 75) {
        return static_cast<uint8_t>(1 + below(rng, 3));
    }
    if (pick < 90) {
        return static_cast<uint8_t>(4 + below(rng, 8));
    }
    if (pick < 97) {
        return static_cast<uint8_t>(below(rng, 128));
    }
    return static_cast<uint8_t>(below(rng, 256));
}

struct Geometry {
    int bwl;
    int width;
    int height;
    int stride;
};

Geometry geometry_of(TxSize const size) {
    int const bwl = nyav2::txb_bwl(size);
    return {
        .bwl = bwl,
        .width = nyav2::txb_width(size),
        .height = nyav2::txb_height(size),
        .stride = nyav2::levels_stride(bwl),
    };
}

// Right padded layout, exactly the documented minimum size.
std::vector<uint8_t> right_padded_levels(Geometry const& g, std::mt19937& rng) {
    std::vector<uint8_t> levels(
        static_cast<size_t>((g.height + nyav2::tx_pad_bottom) * g.stride)
    );
    for (int row = 0; row < g.height; ++row) {
        for (int col = 0; col < g.width; ++col) {
            levels[static_cast<size_t>(row * g.stride + col)] = random_level(rng);
        }
    }
    return levels;
}

// Left padded layout, exactly the documented minimum size.
struct LeftPadded {
    std::vector<uint8_t> levels;
    std::vector<int8_t> signs;
};

LeftPadded left_padded_levels(Geometry const& g, std::mt19937& rng) {
    size_t const size = static_cast<size_t>((nyav2::tx_pad_top + g.height) * g.stride);
    LeftPadded buffers{std::vector<uint8_t>(size), std::vector<int8_t>(size)};
    for (int row = 0; row < g.height; ++row) {
        for (int col = 0; col < g.width; ++col) {
            auto const at = static_cast<size_t>(
                (nyav2::tx_pad_top + row) * g.stride + nyav2::tx_pad_left + col
            );
            buffers.levels[at] = random_level(rng);
            // AVM stores -1 for a zero coefficient; the context ignores it.
            buffers.signs[at] = (rng() & 1U) == 0 ? int8_t{1} : int8_t{-1};
        }
    }
    return buffers;
}

void check_tables() {
    for (size_t i = 0; i < nyav2::eob_group_start.size(); ++i) {
        same(
            "eob_group_start",
            nyav2::eob_group_start[i],
            av2_eob_group_start[i],
            static_cast<int>(i)
        );
        same(
            "eob_offset_bits",
            nyav2::eob_offset_bits[i],
            av2_eob_offset_bits[i],
            static_cast<int>(i)
        );
        // The spec derives both from eobPt.
        int const pt = static_cast<int>(i);
        same(
            "eob_group_start spec",
            nyav2::eob_group_start[i],
            pt < 2 ? pt : (1 << (pt - 2)) + 1,
            pt
        );
        same("eob_offset_bits spec", nyav2::eob_offset_bits[i], std::max(0, pt - 2), pt);
    }
    for (size_t t = 0; t < nyav2::tx_type_count; ++t) {
        same(
            "tx_class",
            static_cast<int>(nyav2::tx_class(TxType{static_cast<uint8_t>(t)})),
            tx_type_to_class[t],
            static_cast<int>(t)
        );
    }
    // The clipping tables are `min(level, 3)` and `min(level, 5)`.
    for (int level = 0; level < 256; ++level) {
        same("clip_max3", std::min(level, 3), clip_max3[level], level);
        same("clip_max5", std::min(level, 5), clip_max5[level], level);
    }
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        TxSize const size{static_cast<uint8_t>(s)};
        auto const theirs = static_cast<TX_SIZE>(s);
        same("txb_bwl", nyav2::txb_bwl(size), get_txb_bwl(theirs), static_cast<int>(s));
        same("txb_width", nyav2::txb_width(size), get_txb_wide(theirs), static_cast<int>(s));
        same("txb_height", nyav2::txb_height(size), get_txb_high(theirs), static_cast<int>(s));
    }
    for (int bwl = 2; bwl <= 5; ++bwl) {
        for (int idx = 0; idx < (1 << bwl) * 32; ++idx) {
            same("padded_idx", nyav2::padded_idx(idx, bwl), get_padded_idx(idx, bwl), idx);
            same(
                "padded_idx_left",
                nyav2::padded_idx_left(idx, bwl),
                get_padded_idx_left(idx, bwl),
                idx
            );
        }
    }
    for (int cul = 0; cul <= nyav2::coeff_context_mask; ++cul) {
        for (int const dc : {-100000, -1, 0, 1, 7, 100000}) {
            int theirs = cul;
            set_dc_sign(&theirs, dc);
            same("with_dc_sign", nyav2::with_dc_sign(cul, dc), theirs, cul * 1000 + dc);
        }
    }
    for (int row = 0; row < 32; ++row) {
        for (int col = 0; col < 32; ++col) {
            for (TxClass const cls : all_classes) {
                for (int plane = 0; plane < 3; ++plane) {
                    same(
                        "lf_limits",
                        nyav2::lf_limits(row, col, cls, plane) ? 1 : 0,
                        get_lf_limits(row, col, static_cast<TX_CLASS>(cls), plane),
                        row * 32 + col
                    );
                }
            }
        }
    }
}

// Every context that reads the right padded layout, at every position of the block.
void check_right_padded(TxSize const size, std::mt19937& rng) {
    Geometry const g = geometry_of(size);
    int const bwl = g.bwl;
    int const count = g.width * g.height;
    std::vector<uint8_t> const buffer = right_padded_levels(g, rng);
    std::span<uint8_t const> const levels{buffer};
    uint8_t const* const theirs = buffer.data();

    for (int scan_idx = 0; scan_idx < count; ++scan_idx) {
        same(
            "base_ctx_eob",
            nyav2::base_ctx_eob(bwl, g.height, scan_idx),
            get_lower_levels_ctx_eob(bwl, g.height, scan_idx),
            scan_idx
        );
        same(
            "base_ctx_bob",
            nyav2::base_ctx_bob(bwl, g.height, scan_idx),
            get_lower_levels_ctx_bob(bwl, g.height, scan_idx),
            scan_idx
        );
    }

    for (int idx = 0; idx < count; ++idx) {
        size_t const offset = static_cast<size_t>(nyav2::padded_idx(idx, bwl));
        uint8_t const* const at = theirs + offset;
        for (TxClass const cls : all_classes) {
            auto const tcls = static_cast<TX_CLASS>(cls);
            int const tag = idx * 10 + static_cast<int>(cls);
            auto const here = levels.subspan(offset);

            int const mag = nyav2::nz_mag(here, bwl, cls);
            int const mag_lf = nyav2::nz_mag_lf(here, bwl, cls);
            int const mag_chroma = nyav2::nz_mag_chroma(here, bwl, cls);
            int const mag_lf_chroma = nyav2::nz_mag_lf_chroma(here, bwl, cls);
            same("nz_mag", mag, get_nz_mag(at, bwl, tcls), tag);
            same("nz_mag_lf", mag_lf, get_nz_mag_lf(at, bwl, tcls), tag);
            same("nz_mag_chroma", mag_chroma, get_nz_mag_chroma(at, bwl, tcls), tag);
            same("nz_mag_lf_chroma", mag_lf_chroma, get_nz_mag_lf_chroma(at, bwl, tcls), tag);

            same(
                "base_ctx_ph",
                nyav2::base_ctx_ph(levels, idx, bwl, cls),
                get_base_ctx_ph(theirs, idx, bwl, tcls),
                tag
            );
            same(
                "br_ctx",
                nyav2::br_ctx(levels, idx, bwl, cls),
                get_br_ctx(theirs, idx, bwl, tcls),
                tag
            );
            same(
                "br_ctx_lf",
                nyav2::br_ctx_lf(levels, idx, bwl, cls),
                get_br_lf_ctx(theirs, idx, bwl, tcls),
                tag
            );
            same(
                "br_ctx_chroma",
                nyav2::br_ctx_chroma(levels, idx, bwl, cls),
                get_br_ctx_chroma(theirs, idx, bwl, tcls),
                tag
            );
            same(
                "br_ctx_lf_eob",
                nyav2::br_ctx_lf_eob(idx, cls),
                get_br_ctx_lf_eob(idx, tcls),
                tag
            );

            // Luma base context: the region decides which function applies.
            if (nyav2::is_lf_coeff(idx, bwl, cls, 0)) {
                same(
                    "base_ctx_lf",
                    nyav2::base_ctx_lf(levels, idx, bwl, cls),
                    get_lower_levels_lf_ctx(theirs, idx, bwl, tcls),
                    tag
                );
                same(
                    "base_ctx_lf_from_stats",
                    nyav2::base_ctx_lf_from_stats(mag_lf, idx, bwl, cls),
                    get_nz_map_ctx_from_stats_lf(mag_lf, idx, bwl, tcls),
                    tag
                );
            } else {
                same(
                    "base_ctx",
                    nyav2::base_ctx(levels, idx, bwl, cls),
                    get_lower_levels_ctx(theirs, idx, bwl, tcls, 0),
                    tag
                );
                same(
                    "base_ctx_from_stats",
                    nyav2::base_ctx_from_stats(mag, idx, bwl, cls),
                    get_nz_map_ctx_from_stats(mag, idx, bwl, tcls, 0),
                    tag
                );
            }

            for (int plane = 1; plane < 3; ++plane) {
                if (nyav2::is_lf_coeff(idx, bwl, cls, plane)) {
                    same(
                        "base_ctx_lf_chroma",
                        nyav2::base_ctx_lf_chroma(levels, idx, bwl, cls, plane),
                        get_lower_levels_lf_ctx_chroma(theirs, idx, bwl, tcls, plane),
                        tag
                    );
                    same(
                        "base_ctx_chroma_from_stats lf",
                        nyav2::base_ctx_chroma_from_stats(mag_lf_chroma, cls, plane),
                        get_nz_map_ctx_from_stats_lf_chroma(mag_lf_chroma, tcls, plane),
                        tag
                    );
                } else {
                    same(
                        "base_ctx_chroma",
                        nyav2::base_ctx_chroma(levels, idx, bwl, cls, plane),
                        get_lower_levels_ctx_chroma(theirs, idx, bwl, tcls, plane),
                        tag
                    );
                    same(
                        "base_ctx_chroma_from_stats",
                        nyav2::base_ctx_chroma_from_stats(mag_chroma, cls, plane),
                        get_nz_map_ctx_from_stats_chroma(mag_chroma, idx, tcls, plane),
                        tag
                    );
                }
            }

            // The encoder's general entry point, at the end of block or not.
            for (int plane = 0; plane < 3; ++plane) {
                for (bool const is_last : {false, true}) {
                    int const scan_idx = static_cast<int>(below(rng, static_cast<uint32_t>(count)));
                    same(
                        "base_ctx_general",
                        nyav2::base_ctx_general(
                            {scan_idx, is_last},
                            {bwl, g.height},
                            levels,
                            idx,
                            cls,
                            plane
                        ),
                        get_lower_levels_ctx_general(
                            is_last ? 1 : 0,
                            scan_idx,
                            bwl,
                            g.height,
                            theirs,
                            idx,
                            tcls,
                            plane
                        ),
                        tag * 10 + plane
                    );
                }
            }

            // AVM's decoder keeps 2D-only shortcuts; the general functions give the same values.
            if (cls == TxClass::Class2d && idx > 0) {
                same(
                    "br_ctx_2d",
                    nyav2::br_ctx(levels, idx, bwl, cls),
                    get_br_ctx_2d(theirs, idx, bwl),
                    tag
                );
                same(
                    "br_ctx_2d_chroma",
                    nyav2::br_ctx_chroma(levels, idx, bwl, cls),
                    get_br_ctx_2d_chroma(theirs, idx, bwl),
                    tag
                );
                same(
                    "br_lf_ctx_2d",
                    nyav2::br_ctx_lf(levels, idx, bwl, cls),
                    get_br_lf_ctx_2d(theirs, idx, bwl),
                    tag
                );
                if (nyav2::is_lf_coeff(idx, bwl, cls, 0)) {
                    same(
                        "lower_levels_ctx_lf_2d",
                        nyav2::base_ctx_lf(levels, idx, bwl, cls),
                        get_lower_levels_ctx_lf_2d(theirs, idx, bwl),
                        tag
                    );
                } else {
                    same(
                        "lower_levels_ctx_2d",
                        nyav2::base_ctx(levels, idx, bwl, cls),
                        get_lower_levels_ctx_2d(theirs, idx, bwl, 0),
                        tag
                    );
                }
                for (int plane = 1; plane < 3; ++plane) {
                    if (!nyav2::is_lf_coeff(idx, bwl, cls, plane)) {
                        same(
                            "lower_levels_ctx_2d_chroma",
                            nyav2::base_ctx_chroma(levels, idx, bwl, cls, plane),
                            get_lower_levels_ctx_2d_chroma(theirs, idx, bwl, plane),
                            tag
                        );
                    }
                }
            }
        }
    }
}

// The forward skip coding contexts, which read the left padded layout.
void check_left_padded(TxSize const size, std::mt19937& rng) {
    Geometry const g = geometry_of(size);
    int const bwl = g.bwl;
    int const count = g.width * g.height;
    LeftPadded const buffers = left_padded_levels(g, rng);
    std::span<uint8_t const> const levels{buffers.levels};
    std::span<int8_t const> const signs{buffers.signs};
    // AVM's set_levels / set_signs: the pointer after the top padding rows.
    auto const origin = static_cast<size_t>(nyav2::tx_pad_top * g.stride);
    uint8_t const* const theirs = buffers.levels.data() + origin;
    int8_t const* const their_signs = buffers.signs.data() + origin;

    for (int idx = 0; idx < count; ++idx) {
        uint8_t const* const at = theirs + get_padded_idx_left(idx, bwl);
        same("nz_mag_skip", nyav2::nz_mag_skip(levels, idx, bwl), get_nz_mag_skip(at, bwl), idx);
        same(
            "upper_levels_ctx_2d",
            nyav2::upper_levels_ctx_2d(levels, idx, bwl),
            get_upper_levels_ctx_2d(theirs, idx, bwl),
            idx
        );
        same(
            "br_ctx_skip",
            nyav2::br_ctx_skip(levels, idx, bwl),
            get_br_ctx_skip(theirs, idx, bwl),
            idx
        );
        same(
            "sign_ctx_skip",
            nyav2::sign_ctx_skip(signs, levels, idx, bwl),
            get_sign_ctx_skip(their_signs, theirs, idx, bwl),
            idx
        );
        for (bool const is_first : {false, true}) {
            int const scan_idx = static_cast<int>(below(rng, static_cast<uint32_t>(count)));
            same(
                "upper_levels_ctx_general",
                nyav2::upper_levels_ctx_general(is_first, scan_idx, bwl, g.height, levels, idx),
                get_upper_levels_ctx_general(
                    is_first ? 1 : 0,
                    scan_idx,
                    bwl,
                    g.height,
                    theirs,
                    idx
                ),
                idx
            );
        }
    }
}

// A context byte: level in bits 0..2, DC category (0, 1 or 2) in bits 3..4.
uint8_t random_context_byte(std::mt19937& rng, int const mode) {
    switch (mode) {
    case 0: // all zero
        return 0;
    case 1: // negative DC everywhere: the most negative DC sum
        return static_cast<uint8_t>(1 << nyav2::coeff_context_bits);
    case 2: // positive DC everywhere
        return static_cast<uint8_t>(2 << nyav2::coeff_context_bits);
    case 3: // DC only, no level
        return static_cast<uint8_t>(below(rng, 3) << nyav2::coeff_context_bits);
    default: {
        uint32_t const level = below(rng, 2) == 0 ? 0 : below(rng, 8);
        return static_cast<uint8_t>(level | (below(rng, 3) << nyav2::coeff_context_bits));
    }
    }
}

void check_txb_ctx(std::mt19937& rng) {
    constexpr int rounds = 24;
    for (size_t b = 0; b < nyav2::block_size_count; ++b) {
        BlockSize const bsize{static_cast<uint8_t>(b)};
        for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
            TxSize const size{static_cast<uint8_t>(s)};
            auto const w4 = static_cast<size_t>(nyav2::tx_width_unit(size));
            auto const h4 = static_cast<size_t>(nyav2::tx_height_unit(size));
            for (int round = 0; round < rounds; ++round) {
                // AVM reads the context with 16, 32 and 64 bit loads, so give it aligned room.
                alignas(8) std::array<uint8_t, 16> above{};
                alignas(8) std::array<uint8_t, 16> left{};
                int const above_mode = round < 5 ? round : 4;
                int const left_mode = round < 5 ? (round * 3) % 5 : 4;
                for (size_t k = 0; k < w4; ++k) {
                    above[k] = random_context_byte(rng, above_mode);
                }
                for (size_t k = 0; k < h4; ++k) {
                    left[k] = random_context_byte(rng, left_mode);
                }
                for (int plane = 0; plane < 3; ++plane) {
                    for (bool const fsc : {false, true}) {
                        TXB_CTX theirs{};
                        get_txb_ctx(
                            static_cast<BLOCK_SIZE>(b),
                            static_cast<TX_SIZE>(s),
                            plane,
                            reinterpret_cast<char const*>(above.data()),
                            reinterpret_cast<char const*>(left.data()),
                            &theirs,
                            fsc ? 1 : 0
                        );
                        for (bool const eob_u : {false, true}) {
                            auto const ours = nyav2::txb_ctx(
                                bsize,
                                size,
                                plane,
                                nyav2::NeighbourContexts{
                                    .above = std::span<uint8_t const>{above}.first(w4),
                                    .left = std::span<uint8_t const>{left}.first(h4),
                                },
                                fsc,
                                eob_u
                            );
                            // AVM adds the V plane's EobU offset outside get_txb_ctx.
                            int const eob_u_offset =
                                plane == 2 && eob_u ? V_TXB_SKIP_CONTEXT_OFFSET : 0;
                            int const tag = static_cast<int>(b * 1000 + s * 10) + plane;
                            same(
                                "txb_skip_ctx",
                                ours.txb_skip_ctx,
                                theirs.txb_skip_ctx + eob_u_offset,
                                tag
                            );
                            same("dc_sign_ctx", ours.dc_sign_ctx, theirs.dc_sign_ctx, tag);
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng{20260528};
    check_tables();
    constexpr int buffers_per_size = 6;
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        TxSize const size{static_cast<uint8_t>(s)};
        for (int round = 0; round < buffers_per_size; ++round) {
            check_right_padded(size, rng);
            check_left_padded(size, rng);
        }
    }
    check_txb_ctx(rng);
    return check_result();
}
