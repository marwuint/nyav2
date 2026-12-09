// Compares the loop restoration unit syntax with AVM:
// - restoration_units_in_superblock against av2_loop_restoration_corners_in_sb for every
//   superblock and plane of random frames (64, 128 and 256 superblocks, 4:2:0, 4:2:2, 4:4:4 and
//   monochrome, odd sizes, several tile rows and columns, every legal unit size);
// - write_restoration_unit over whole tiles: random units for every frame restoration type,
//   plane and unit size, with the Wiener bank carried across the tile and reset per tile. The
//   bytes and adapted CDFs must equal AVM's writer (loop_restoration_write_sb_coeffs and
//   write_wienerns_filter, bitstream.c), and AVM's reader (loop_restoration_read_sb_coeffs and
//   read_wienerns_filter, decodeframe.c) must read back every unit type and coefficient, with
//   its bank equal to ours after every unit. AVM's writer and reader are static, so they are
//   transcribed below on top of AVM's exported bank and bit coder functions;
// - coverage counters fail the test when a tracked branch is never reached.
//
// The syntax does not depend on the bit depth (AVM's get_wienerns_parameters ignores the
// quantizer), so there is no per-bit-depth case.

#include "Common/restoration_syntax.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/restoration_writer.hpp"
#include "check.hpp"
#include "random_cdf.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/restoration.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::FrameContext;
using Lr = nyav2::RestorationType;
using nyav2::RestorationUnitArea;
using nyav2::RestorationUnitRange;
using nyav2::RestorationUnitSyntax;
using nyav2::WienerNsBank;
using nyav2::WienerNsCoeffs;

static_assert(offsetof(FRAME_CONTEXT, initialized) >= sizeof(FrameContext));
static_assert(
    offsetof(FrameContext, switchable_flex_restore_cdf)
    == offsetof(FRAME_CONTEXT, switchable_flex_restore_cdf)
);
static_assert(
    offsetof(FrameContext, wienerns_restore_cdf) == offsetof(FRAME_CONTEXT, wienerns_restore_cdf)
);
static_assert(
    offsetof(FrameContext, wienerns_length_cdf) == offsetof(FRAME_CONTEXT, wienerns_length_cdf)
);
static_assert(
    offsetof(FrameContext, wienerns_uv_sym_cdf) == offsetof(FRAME_CONTEXT, wienerns_uv_sym_cdf)
);
static_assert(
    offsetof(FrameContext, wienerns_4part_cdf) == offsetof(FRAME_CONTEXT, wienerns_4part_cdf)
);
static_assert(
    offsetof(FrameContext, pc_wiener_restore_cdf) == offsetof(FRAME_CONTEXT, pc_wiener_restore_cdf)
);
static_assert(static_cast<int>(Lr::None) == RESTORE_NONE);
static_assert(static_cast<int>(Lr::PcWiener) == RESTORE_PC_WIENER);
static_assert(static_cast<int>(Lr::WienerNonsep) == RESTORE_WIENER_NONSEP);
static_assert(static_cast<int>(Lr::Switchable) == RESTORE_SWITCHABLE);
static_assert(nyav2::lr_bank_size == LR_BANK_SIZE);
static_assert(nyav2::wiener_ns_classes == WIENERNS_MAX_CLASSES);
static_assert(nyav2::wiener_ns_chroma_coeffs == WIENERNS_SIGNALED_TAPS_MAX);

using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

// Branches the random cases reached; every name in `expected_branches` must be hit.
std::map<std::string_view, int>& coverage() {
    static std::map<std::string_view, int> hits;
    return hits;
}

void hit(std::string_view const branch, bool const reached = true) {
    if (reached) {
        ++coverage()[branch];
    }
}

// ---------------------------------------------------------------------------------------
// Tables against AVM's.

void check_tables() {
    for (int chroma = 0; chroma < 2; ++chroma) {
        WienernsFilterParameters const* const params = get_wienerns_parameters(0, chroma);
        CHECK(params->ncoeffs == nyav2::wiener_ns_coeff_count(chroma != 0));
        CHECK(params->nsubsets == nyav2::wiener_ns_subset_count(chroma != 0));
        for (int j = 0; j < params->ncoeffs; ++j) {
            CHECK(params->coeffs[j][WIENERNS_MIN_ID] == nyav2::wiener_ns_min(chroma != 0, j));
            CHECK(params->coeffs[j][WIENERNS_BIT_ID] == nyav2::wiener_ns_k(chroma != 0, j));
            CHECK(params->coeffs[j][WIENERNS_PAR_ID] == 0); // one wiener_ns_base CDF
        }
        for (int s = 0; s < params->nsubsets; ++s) {
            for (int j = 0; j < params->ncoeffs; ++j) {
                CHECK(
                    params->subset_config[s][j]
                    == nyav2::wiener_ns_taps_present[static_cast<size_t>(chroma)]
                                                      [static_cast<size_t>(s)]
                                                      [static_cast<size_t>(j)]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// AVM's writer and reader, transcribed from bitstream.c and decodeframe.c (static there).

// check_wienerns_bank_eq (av2/encoder/pickrst.h) for one class: the first k whose filter equals.
int avm_bank_match(
    WienerNonsepInfoBank const* const bank,
    WienerNonsepInfo const* const info,
    int const ncoeffs
) {
    for (int k = 0; k < std::max(1, bank->bank_size_for_class[0]); ++k) {
        WienerNonsepInfo const* const ref = av2_constref_from_wienerns_bank(bank, k, 0);
        if (std::memcmp(
                const_nsfilter_taps(info, 0),
                const_nsfilter_taps(ref, 0),
                static_cast<size_t>(ncoeffs) * sizeof(int16_t)
            )
            == 0) {
            return k;
        }
    }
    return -1;
}

// check_and_write_merge_info
int avm_write_merge_info(
    WienerNonsepInfo const* const info,
    WienerNonsepInfoBank const* const bank,
    WienernsFilterParameters const* const params,
    int* const ref_for_class,
    avm_writer* const w
) {
    int const equal = avm_bank_match(bank, info, params->ncoeffs);
    int const exact_match = equal >= 0;
    ref_for_class[0] = equal;
    avm_write_bit(w, exact_match);
    if (!exact_match) {
        ref_for_class[0] = info->bank_ref_for_class[0];
    }
    int const ref = ref_for_class[0];
    for (int k = 0; k < bank->bank_size_for_class[0] - 1; ++k) {
        int const match = k == ref;
        avm_write_literal(w, match, 1);
        if (match) {
            break;
        }
    }
    return exact_match;
}

bool is_asym_coeff(WienernsFilterParameters const* const params, int const i) {
    int ncoeffs1 = 0;
    int ncoeffs2 = 0;
    config2ncoeffs(&params->nsfilter_config, &ncoeffs1, &ncoeffs2);
    return i < params->nsfilter_config.asymmetric
           || (i >= ncoeffs1 && i - ncoeffs1 < params->nsfilter_config.asymmetric2);
}

// write_wienerns_filter with one class (frame filters off).
void avm_write_wienerns_filter(
    FRAME_CONTEXT* const fc,
    int const plane,
    WienerNonsepInfo const* const info,
    WienerNonsepInfoBank* const bank,
    avm_writer* const w
) {
    int const is_uv = plane > 0;
    WienernsFilterParameters const* const params = get_wienerns_parameters(0, is_uv);
    int ref_for_class[WIENERNS_MAX_CLASSES] = {};
    int const skip = avm_write_merge_info(info, bank, params, ref_for_class, w);
    if (skip) {
        if (bank->bank_size_for_class[0] == 0) {
            av2_add_to_wienerns_bank(bank, info, 0);
        }
        return;
    }
    WienerNonsepInfo const* const ref_info =
        av2_constref_from_wienerns_bank(bank, ref_for_class[0], 0);
    int16_t const* const taps = const_nsfilter_taps(info, 0);
    int16_t const* const ref_taps = const_nsfilter_taps(ref_info, 0);
    int const end_feat = params->ncoeffs;
    int s = 0;
    for (; s < params->nsubsets; ++s) {
        int i = 0;
        for (; i < end_feat; ++i) {
            if (params->subset_config[s][i] == 0 && taps[i] != 0) {
                break;
            }
        }
        if (i == end_feat) {
            break;
        }
    }
    int s_ = s;
    for (int i = 0; i < params->nsubsets - 1; ++i) {
        int const filter_length_bit = s_ > 0;
        avm_write_symbol(w, filter_length_bit, fc->wienerns_length_cdf[is_uv], 2);
        if (!filter_length_bit) {
            break;
        }
        --s_;
    }
    int sym = 1;
    if (!skip_sym_bit(params, s)) {
        for (int i = 0; i < end_feat; ++i) {
            if (!params->subset_config[s][i] || !is_asym_coeff(params, i)) {
                continue;
            }
            if (taps[i + 1] != taps[i]) {
                sym = 0;
                break;
            }
            ++i;
        }
        avm_write_symbol(w, sym, fc->wienerns_uv_sym_cdf, 2);
    }
    for (int i = 0; i < end_feat; ++i) {
        if (!params->subset_config[s][i]) {
            continue;
        }
        avm_write_4part_wref(
            w,
            ref_taps[i] - params->coeffs[i][WIENERNS_MIN_ID],
            taps[i] - params->coeffs[i][WIENERNS_MIN_ID],
            fc->wienerns_4part_cdf[params->coeffs[i][WIENERNS_PAR_ID]],
            params->coeffs[i][WIENERNS_BIT_ID]
        );
        if (sym && is_asym_coeff(params, i)) {
            ++i;
        }
    }
    av2_add_to_wienerns_bank(bank, info, 0);
}

// The frame facts of one plane both sides read.
struct PlaneSetup {
    Lr frame_type = Lr::None;
    bool frame_filters_on = false;
    int unit_size = 64;
    int disable_mask = 0; // lr_tools_disable_mask: bit t set when tool t is off
};

// loop_restoration_write_sb_coeffs
void avm_write_unit(
    FRAME_CONTEXT* const fc,
    PlaneSetup const& setup,
    int const plane,
    int const unit_type,
    WienerNonsepInfo const* const info,
    WienerNonsepInfoBank* const bank,
    avm_writer* const w
) {
    auto const frame_type = static_cast<int>(setup.frame_type);
    if (frame_type == RESTORE_SWITCHABLE) {
        for (int re = 0; re <= RESTORE_SWITCHABLE - 2; ++re) {
            if ((setup.disable_mask & (1 << re)) != 0) {
                continue;
            }
            int const found = re == unit_type;
            avm_write_symbol(w, found, fc->switchable_flex_restore_cdf[re][plane], 2);
            if (found) {
                break;
            }
        }
        if (unit_type == RESTORE_WIENER_NONSEP && !setup.frame_filters_on) {
            avm_write_wienerns_filter(fc, plane, info, bank, w);
        }
    } else if (frame_type == RESTORE_WIENER_NONSEP) {
        avm_write_symbol(w, unit_type != RESTORE_NONE, fc->wienerns_restore_cdf, 2);
        if (unit_type != RESTORE_NONE && !setup.frame_filters_on) {
            avm_write_wienerns_filter(fc, plane, info, bank, w);
        }
    } else if (frame_type == RESTORE_PC_WIENER) {
        avm_write_symbol(w, unit_type != RESTORE_NONE, fc->pc_wiener_restore_cdf, 2);
    }
}

// read_wienerns_filter with one class (frame filters off).
void avm_read_wienerns_filter(
    FRAME_CONTEXT* const fc,
    int const plane,
    WienerNonsepInfo* const info,
    WienerNonsepInfoBank* const bank,
    avm_reader* const rb
) {
    int const is_uv = plane > 0;
    int const exact_match = avm_read_bit(rb, ACCT_INFO("exact_match"));
    int ref = 0;
    for (; ref < bank->bank_size_for_class[0] - 1; ++ref) {
        if (avm_read_literal(rb, 1, ACCT_INFO("bank"))) {
            break;
        }
    }
    info->bank_ref_for_class[0] = ref;
    if (exact_match) {
        copy_nsfilter_taps_for_class(info, av2_constref_from_wienerns_bank(bank, ref, 0), 0);
        if (bank->bank_size_for_class[0] == 0) {
            av2_add_to_wienerns_bank(bank, info, 0);
        }
        return;
    }
    WienernsFilterParameters const* const params = get_wienerns_parameters(0, is_uv);
    WienerNonsepInfo const* const ref_info = av2_constref_from_wienerns_bank(bank, ref, 0);
    int16_t* const taps = nsfilter_taps(info, 0);
    int16_t const* const ref_taps = const_nsfilter_taps(ref_info, 0);
    std::memset(taps, 0, static_cast<size_t>(params->ncoeffs) * sizeof(taps[0]));
    int s = 0;
    for (int i = 0; i < params->nsubsets - 1; ++i) {
        int const filter_length_bit =
            avm_read_symbol(rb, fc->wienerns_length_cdf[is_uv], 2, ACCT_INFO("wienerns_length"));
        s += filter_length_bit;
        if (!filter_length_bit) {
            break;
        }
    }
    int sym = 1;
    if (!skip_sym_bit(params, s)) {
        sym = avm_read_symbol(rb, fc->wienerns_uv_sym_cdf, 2, ACCT_INFO("wienerns_uv_sym"));
    }
    for (int i = 0; i < params->ncoeffs; ++i) {
        if (!params->subset_config[s][i]) {
            continue;
        }
        taps[i] = static_cast<int16_t>(
            avm_read_4part_wref(
                rb,
                ref_taps[i] - params->coeffs[i][WIENERNS_MIN_ID],
                fc->wienerns_4part_cdf[params->coeffs[i][WIENERNS_PAR_ID]],
                params->coeffs[i][WIENERNS_BIT_ID],
                ACCT_INFO("wienerns_info_nsfilter")
            )
            + params->coeffs[i][WIENERNS_MIN_ID]
        );
        if (sym && is_asym_coeff(params, i)) {
            taps[i + 1] = taps[i];
            ++i;
        }
    }
    av2_add_to_wienerns_bank(bank, info, 0);
}

// loop_restoration_read_sb_coeffs: returns the unit's type.
int avm_read_unit(
    FRAME_CONTEXT* const fc,
    PlaneSetup const& setup,
    int const plane,
    WienerNonsepInfo* const info,
    WienerNonsepInfoBank* const bank,
    avm_reader* const r
) {
    auto const frame_type = static_cast<int>(setup.frame_type);
    int type = RESTORE_NONE;
    if (frame_type == RESTORE_SWITCHABLE) {
        type = RESTORE_SWITCHABLE - 1;
        for (int re = 0; re <= RESTORE_SWITCHABLE - 2; ++re) {
            if ((setup.disable_mask & (1 << re)) != 0) {
                continue;
            }
            if (avm_read_symbol(
                    r,
                    fc->switchable_flex_restore_cdf[re][plane],
                    2,
                    ACCT_INFO("found")
                )) {
                type = re;
                break;
            }
        }
    } else if (frame_type == RESTORE_WIENER_NONSEP) {
        if (avm_read_symbol(r, fc->wienerns_restore_cdf, 2, ACCT_INFO("wienerns_restore_cdf"))) {
            type = RESTORE_WIENER_NONSEP;
        }
    } else if (frame_type == RESTORE_PC_WIENER) {
        if (avm_read_symbol(r, fc->pc_wiener_restore_cdf, 2, ACCT_INFO("pc_wiener_restore_cdf"))) {
            type = RESTORE_PC_WIENER;
        }
    }
    if (type == RESTORE_WIENER_NONSEP && !setup.frame_filters_on) {
        avm_read_wienerns_filter(fc, plane, info, bank, r);
    }
    return type;
}

// ---------------------------------------------------------------------------------------
// Random frames.

struct Frame {
    int sb_mi_log2 = 5; // mib_size_log2: 4, 5 or 6
    int mi_rows = 0;
    int mi_cols = 0;
    int ss_x = 1;
    int ss_y = 1;
    bool monochrome = false;
    std::vector<int> col_starts_sb; // tile starts, then the end
    std::vector<int> row_starts_sb;
    std::array<PlaneSetup, 3> planes{};

    [[nodiscard]] int num_planes() const {
        return monochrome ? 1 : 3;
    }

    [[nodiscard]] int sb_mi() const {
        return 1 << sb_mi_log2;
    }
};

// Tile starts in superblocks: inner tiles are a multiple of `align` superblocks, as check_ru_size
// requires when a unit is larger than a superblock.
std::vector<int> random_tile_starts(Rng& rng, int const sbs, int const align) {
    std::vector<int> starts{0};
    int const tiles = 1 + below(rng, 4);
    for (int t = 1; t < tiles; ++t) {
        int const next = starts.back() + (align * (1 + below(rng, 3)));
        if (next >= sbs) {
            break;
        }
        starts.push_back(next);
    }
    starts.push_back(sbs);
    return starts;
}

Frame random_frame(Rng& rng) {
    Frame f;
    f.sb_mi_log2 = 4 + below(rng, 3);
    switch (below(rng, 4)) {
    case 0:
        f.ss_x = 1;
        f.ss_y = 1;
        break;
    case 1:
        f.ss_x = 1;
        f.ss_y = 0;
        break;
    case 2:
        f.ss_x = 0;
        f.ss_y = 0;
        break;
    default:
        f.monochrome = true;
        break;
    }
    hit("chroma_420", !f.monochrome && f.ss_x == 1 && f.ss_y == 1);
    hit("chroma_422", !f.monochrome && f.ss_x == 1 && f.ss_y == 0);
    hit("chroma_444", !f.monochrome && f.ss_x == 0);
    hit("monochrome", f.monochrome);
    // MiCols is 2 * ((width + 7) >> 3): even. Sizes up to 1280 samples.
    f.mi_cols = 2 * (1 + below(rng, 160));
    f.mi_rows = 2 * (1 + below(rng, 160));
    int const sb_size = 4 << f.sb_mi_log2;
    // Shifts lr_params can express: 256x256 codes half and max, 128x128 adds quarter, 64x64 eighth.
    int const max_shift = f.sb_mi_log2 == 6 ? 1 : f.sb_mi_log2 == 5 ? 2 : 3;
    int const chroma_base = 512 >> std::max(f.ss_x, f.ss_y);
    int max_unit = 0;
    for (int plane = 0; plane < f.num_planes(); ++plane) {
        PlaneSetup& p = f.planes[static_cast<size_t>(plane)];
        if (plane == 0) {
            p.unit_size = 512 >> below(rng, max_shift + 1);
            hit("luma_unit_64", p.unit_size == 64);
            hit("luma_unit_512", p.unit_size == 512);
        } else if (plane == 1) {
            // 6.17.7.7: at least 64 >> SubsamplingY.
            int shift = below(rng, max_shift + 1);
            while ((chroma_base >> shift) < (64 >> f.ss_y)) {
                --shift;
            }
            p.unit_size = chroma_base >> shift;
            hit("chroma_unit_32", p.unit_size == 32);
        } else {
            p.unit_size = f.planes[1].unit_size;
        }
        max_unit = std::max(max_unit, p.unit_size << (plane > 0 ? std::max(f.ss_x, f.ss_y) : 0));
        if (plane == 0) {
            constexpr std::array<Lr, 3> luma{
                Lr::PcWiener,
                Lr::WienerNonsep,
                Lr::Switchable,
            };
            p.frame_type = luma[static_cast<size_t>(below(rng, 3))];
            p.disable_mask = 0;
        } else {
            // Chroma has no pixel classified filter, so only RESTORE_WIENER_NONSEP.
            p.frame_type = coin(rng, 80) ? Lr::WienerNonsep : Lr::None;
            p.disable_mask = 1 << RESTORE_PC_WIENER;
        }
        p.frame_filters_on =
            p.frame_type != Lr::PcWiener && p.frame_type != Lr::None && coin(rng, 15);
        hit("frame_pc_wiener", p.frame_type == Lr::PcWiener);
        hit("frame_wiener_nonsep", p.frame_type == Lr::WienerNonsep);
        hit("frame_switchable", p.frame_type == Lr::Switchable);
        hit("frame_filters_on", p.frame_filters_on);
        hit("frame_none_chroma", plane > 0 && p.frame_type == Lr::None);
    }
    int const align = std::max(1, max_unit / sb_size);
    int const sb_cols = (f.mi_cols + f.sb_mi() - 1) >> f.sb_mi_log2;
    int const sb_rows = (f.mi_rows + f.sb_mi() - 1) >> f.sb_mi_log2;
    f.col_starts_sb = random_tile_starts(rng, sb_cols, align);
    f.row_starts_sb = random_tile_starts(rng, sb_rows, align);
    hit("tile_cols", f.col_starts_sb.size() > 2);
    hit("tile_rows", f.row_starts_sb.size() > 2);
    return f;
}

// The AV2_COMMON fields av2_loop_restoration_corners_in_sb reads.
class AvmFrame {
  public:
    explicit AvmFrame(Frame const& f)
        : cm_(std::make_unique<AV2_COMMON>()) {
        AV2_COMMON* const cm = cm_.get();
        cm->sb_size = f.sb_mi_log2 == 4   ? BLOCK_64X64
                      : f.sb_mi_log2 == 5 ? BLOCK_128X128
                                          : BLOCK_256X256;
        cm->mib_size_log2 = f.sb_mi_log2;
        cm->mib_size = f.sb_mi();
        cm->mi_params.mi_rows = f.mi_rows;
        cm->mi_params.mi_cols = f.mi_cols;
        cm->seq_params.subsampling_x = f.ss_x;
        cm->seq_params.subsampling_y = f.ss_y;
        cm->seq_params.monochrome = f.monochrome ? 1 : 0;
        cm->tiles.mi_rows = f.mi_rows;
        cm->tiles.mi_cols = f.mi_cols;
        cm->tiles.mib_size_log2 = f.sb_mi_log2;
        cm->tiles.cols = static_cast<int>(f.col_starts_sb.size()) - 1;
        cm->tiles.rows = static_cast<int>(f.row_starts_sb.size()) - 1;
        std::ranges::copy(f.col_starts_sb, cm->tiles.col_start_sb);
        std::ranges::copy(f.row_starts_sb, cm->tiles.row_start_sb);
        for (int plane = 0; plane < f.num_planes(); ++plane) {
            RestorationInfo* const rsi = &cm->rst_info[plane];
            rsi->restoration_unit_size = f.planes[static_cast<size_t>(plane)].unit_size;
            rsi->frame_restoration_type =
                static_cast<::RestorationType>(f.planes[static_cast<size_t>(plane)].frame_type);
            av2_alloc_restoration_struct(cm, rsi, plane > 0);
        }
        planes_ = f.num_planes();
    }

    ~AvmFrame() {
        for (int plane = 0; plane < planes_; ++plane) {
            av2_free_restoration_struct(&cm_->rst_info[plane]);
        }
    }

    AvmFrame(AvmFrame const&) = delete;
    AvmFrame& operator=(AvmFrame const&) = delete;

    // The units AVM finds, and whether it reports any.
    std::pair<RestorationUnitRange, bool> corners(
        int const plane,
        int const mi_row,
        int const mi_col
    ) const {
        int rcol0 = 0;
        int rcol1 = 0;
        int rrow0 = 0;
        int rrow1 = 0;
        bool const any = av2_loop_restoration_corners_in_sb(
                             cm_.get(),
                             plane,
                             mi_row,
                             mi_col,
                             cm_->sb_size,
                             &rcol0,
                             &rcol1,
                             &rrow0,
                             &rrow1
                         )
                         != 0;
        return {
            RestorationUnitRange{
                .row_begin = rrow0,
                .row_end = rrow1,
                .col_begin = rcol0,
                .col_end = rcol1
            },
            any
        };
    }

  private:
    std::unique_ptr<AV2_COMMON> cm_;
    int planes_ = 0;
};

// A unit both sides write: what we pass and what AVM's writer reads.
struct Unit {
    int plane = 0;
    Lr type = Lr::None;
    WienerNsCoeffs coeffs{};
    int reference = 0; // ours, after the merge search
};

int recentered_part(int const k, int const recentered) {
    int base = 3;
    while (base > 0 && recentered < (1 << (k - 4 + base))) {
        --base;
    }
    return base;
}

WienerNsCoeffs random_coeffs(Rng& rng, bool const chroma) {
    WienerNsCoeffs c{};
    int const style = below(rng, 6);
    for (int j = 0; j < nyav2::wiener_ns_coeff_count(chroma); ++j) {
        int const min = nyav2::wiener_ns_min(chroma, j);
        int const max = min + (1 << nyav2::wiener_ns_k(chroma, j)) - 1;
        int v = min + below(rng, max - min + 1);
        if (style == 1) {
            v = coin(rng) ? min : max; // extremes
        } else if (style == 2 && coin(rng, 30)) {
            v = 0;
        }
        c[static_cast<size_t>(j)] = static_cast<int16_t>(v);
    }
    // Zero the coefficients a smaller subset leaves out.
    if (style >= 3) {
        int const subset = below(rng, nyav2::wiener_ns_subset_count(chroma));
        auto const& present =
            nyav2::wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
        for (size_t j = 0; j < c.size(); ++j) {
            if (present[j] == 0) {
                c[j] = 0;
            }
        }
    }
    if (chroma && coin(rng, 40)) {
        for (size_t j = nyav2::wiener_ns_short_coeffs; j < c.size(); j += 2) {
            c[j + 1] = c[j];
        }
    }
    return c;
}

Unit random_unit(Rng& rng, int const plane, PlaneSetup const& setup, WienerNsBank const& bank) {
    Unit u;
    u.plane = plane;
    switch (setup.frame_type) {
    case Lr::Switchable: {
        constexpr std::array<Lr, 3> types{
            Lr::None,
            Lr::PcWiener,
            Lr::WienerNonsep,
        };
        u.type = types[static_cast<size_t>(below(rng, 3))];
        break;
    }
    default:
        u.type = coin(rng, 70) ? setup.frame_type : Lr::None;
        break;
    }
    if (u.type != Lr::WienerNonsep || setup.frame_filters_on) {
        return u;
    }
    bool const chroma = plane > 0;
    int const max_ref = bank.max_reference(plane);
    if (coin(rng, 30)) {
        u.coeffs = bank.reference(plane, below(rng, max_ref)); // merged
    } else {
        u.coeffs = random_coeffs(rng, chroma);
    }
    u.reference = bank.find(plane, u.coeffs).value_or(below(rng, max_ref));
    return u;
}

void count_unit(Unit const& u, PlaneSetup const& setup, WienerNsBank const& bank) {
    hit("unit_none", u.type == Lr::None);
    hit("unit_pc_wiener", u.type == Lr::PcWiener);
    hit("unit_wiener_nonsep", u.type == Lr::WienerNonsep);
    hit("switchable_pc_wiener", setup.frame_type == Lr::Switchable && u.type == Lr::PcWiener);
    hit("switchable_wiener_nonsep",
        setup.frame_type == Lr::Switchable && u.type == Lr::WienerNonsep);
    hit("switchable_none", setup.frame_type == Lr::Switchable && u.type == Lr::None);
    if (u.type != Lr::WienerNonsep) {
        return;
    }
    hit("unit_frame_filters", setup.frame_filters_on);
    if (setup.frame_filters_on) {
        return;
    }
    bool const chroma = u.plane > 0;
    WienerNsCoeffs const& ref = bank.reference(u.plane, u.reference);
    bool const merged = ref == u.coeffs;
    hit(chroma ? "chroma_coded" : "luma_coded");
    hit("merged", merged);
    hit("merged_empty_bank", merged && bank.size(u.plane) == 0);
    hit("new_filter", !merged);
    hit("bank_full_new", !merged && bank.size(u.plane) == nyav2::lr_bank_size);
    constexpr std::array<std::string_view, 4>
        refs{"reference_0", "reference_1", "reference_2", "reference_3"};
    hit(refs[static_cast<size_t>(u.reference)]);
    hit("reference_last_no_stop", u.reference > 0 && u.reference == bank.size(u.plane) - 1);
    if (merged) {
        return;
    }
    int const subset = nyav2::wiener_ns_subset(chroma, u.coeffs);
    constexpr std::array<std::string_view, 4>
        luma_subsets{"luma_subset_0", "luma_subset_1", "luma_subset_2", "luma_subset_3"};
    constexpr std::array<std::string_view, 3> chroma_subsets{
        "chroma_subset_0",
        "chroma_subset_1",
        "chroma_subset_2"
    };
    hit(chroma ? chroma_subsets[static_cast<size_t>(subset)]
               : luma_subsets[static_cast<size_t>(subset)]);
    hit("uv_sym", chroma && subset > 0 && nyav2::wiener_ns_symmetric(u.coeffs));
    hit("uv_asym", chroma && subset > 0 && !nyav2::wiener_ns_symmetric(u.coeffs));
    constexpr std::array<std::string_view, 4>
        parts{"4part_base_0", "4part_base_1", "4part_base_2", "4part_base_3"};
    for (int j = 0; j < nyav2::wiener_ns_coeff_count(chroma); ++j) {
        auto const at = static_cast<size_t>(j);
        int const min = nyav2::wiener_ns_min(chroma, j);
        int const k = nyav2::wiener_ns_k(chroma, j);
        int const r = nyav2::recenter_finite(1 << k, ref[at] - min, u.coeffs[at] - min);
        hit(parts[static_cast<size_t>(recentered_part(k, r))]);
        hit("coeff_min", u.coeffs[at] == min);
        hit("coeff_max", u.coeffs[at] == min + (1 << k) - 1);
    }
}

void to_avm(WienerNsCoeffs const& coeffs, int const reference, WienerNonsepInfo& info) {
    info.num_classes = 1;
    info.bank_ref_for_class[0] = reference;
    std::ranges::copy(coeffs, nsfilter_taps(&info, 0));
}

WienerNsCoeffs from_avm(WienerNonsepInfo const& info, bool const chroma) {
    WienerNsCoeffs coeffs{};
    std::copy_n(
        const_nsfilter_taps(&info, 0),
        nyav2::wiener_ns_coeff_count(chroma),
        coeffs.begin()
    );
    return coeffs;
}

bool same_bank(WienerNsBank const& ours, WienerNonsepInfoBank const& theirs, int const plane) {
    if (ours.size(plane) != theirs.bank_size_for_class[0]) {
        return false;
    }
    for (int k = 0; k < ours.max_reference(plane); ++k) {
        if (ours.reference(plane, k)
            != from_avm(*av2_constref_from_wienerns_bank(&theirs, k, 0), plane > 0)) {
            return false;
        }
    }
    return true;
}

bool same_lr_cdfs(FrameContext const& ours, FRAME_CONTEXT const& theirs) {
    auto const same = [&](auto const& member, size_t const offset) {
        return std::memcmp(&member, reinterpret_cast<char const*>(&theirs) + offset, sizeof(member))
               == 0;
    };
    return same(
               ours.switchable_flex_restore_cdf,
               offsetof(FRAME_CONTEXT, switchable_flex_restore_cdf)
           )
           && same(ours.wienerns_restore_cdf, offsetof(FRAME_CONTEXT, wienerns_restore_cdf))
           && same(ours.wienerns_length_cdf, offsetof(FRAME_CONTEXT, wienerns_length_cdf))
           && same(ours.wienerns_uv_sym_cdf, offsetof(FRAME_CONTEXT, wienerns_uv_sym_cdf))
           && same(ours.wienerns_4part_cdf, offsetof(FRAME_CONTEXT, wienerns_4part_cdf))
           && same(ours.pc_wiener_restore_cdf, offsetof(FRAME_CONTEXT, pc_wiener_restore_cdf));
}

// Replaces about half of the CDFs, each of `S` entries (an alphabet of S - 4 symbols).
template<size_t S, size_t M>
void randomize(std::array<std::array<nyav2::CdfProb, S>, M>& cdfs, Rng& rng) {
    for (auto& cdf : cdfs) {
        if (coin(rng)) {
            std::vector<nyav2::CdfProb> const r = random_cdf(rng, static_cast<int>(S - 4));
            std::ranges::copy(r, cdf.begin());
        }
    }
}

void init_frame_context(FrameContext& fc, Rng& rng) {
    nyav2::init_default(fc, below(rng, 256), false);
    if (coin(rng)) {
        return;
    }
    for (auto& per_tool : fc.switchable_flex_restore_cdf) {
        randomize(per_tool, rng);
    }
    randomize(fc.wienerns_length_cdf, rng);
    randomize(fc.wienerns_4part_cdf, rng);
}

int failures_printed = 0;

void fail(std::string_view const what, Frame const& f, int const tile, int const unit) {
    CHECK(false);
    if (failures_printed++ < 20) {
        std::println(
            stderr,
            "{}: tile {} unit {} (sb {}, {}x{} mi, ss {}{}, tiles {}x{})",
            what,
            tile,
            unit,
            4 << f.sb_mi_log2,
            f.mi_cols,
            f.mi_rows,
            f.ss_x,
            f.ss_y,
            f.col_starts_sb.size() - 1,
            f.row_starts_sb.size() - 1
        );
    }
}

// One tile: ours and AVM's writer over every superblock, then AVM's reader.
void run_tile(
    Frame const& f,
    AvmFrame const& avm,
    int const tile_row,
    int const tile_col,
    Rng& rng
) {
    int const tile = (tile_row * 100) + tile_col;
    RestorationUnitArea area{
        .mi_row_start = f.row_starts_sb[static_cast<size_t>(tile_row)] << f.sb_mi_log2,
        .mi_row_end =
            std::min(f.row_starts_sb[static_cast<size_t>(tile_row) + 1] << f.sb_mi_log2, f.mi_rows),
        .mi_col_start = f.col_starts_sb[static_cast<size_t>(tile_col)] << f.sb_mi_log2,
        .mi_col_end =
            std::min(f.col_starts_sb[static_cast<size_t>(tile_col) + 1] << f.sb_mi_log2, f.mi_cols),
    };
    FrameContext fc{};
    init_frame_context(fc, rng);
    auto const avm_fc = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(avm_fc.get(), &fc, sizeof(FrameContext));
    auto const start = std::make_unique<FRAME_CONTEXT>(*avm_fc);

    // decode_tile resets the bank; ours starts reset.
    WienerNsBank bank;
    std::array<WienerNonsepInfoBank, 3> avm_banks{};
    for (int plane = 0; plane < 3; ++plane) {
        av2_reset_wienerns_bank(&avm_banks[static_cast<size_t>(plane)], 0, 1, plane > 0);
    }
    nyav2::RangeEncoder encoder;
    avm_writer writer{};
    avm_od_ec_enc_init(&writer.ec, 1);
    writer.allow_update_cdf = 1;

    std::vector<Unit> units;
    int units_in_tile = 0;
    for (int mi_row = area.mi_row_start; mi_row < area.mi_row_end; mi_row += f.sb_mi()) {
        for (int mi_col = area.mi_col_start; mi_col < area.mi_col_end; mi_col += f.sb_mi()) {
            for (int plane = 0; plane < f.num_planes(); ++plane) {
                PlaneSetup const& setup = f.planes[static_cast<size_t>(plane)];
                if (setup.frame_type == Lr::None) {
                    continue;
                }
                RestorationUnitArea plane_area = area;
                plane_area.unit_size = setup.unit_size;
                plane_area.ss_x = plane > 0 ? f.ss_x : 0;
                plane_area.ss_y = plane > 0 ? f.ss_y : 0;
                RestorationUnitRange const ours =
                    nyav2::restoration_units_in_superblock(plane_area, mi_row, mi_col, f.sb_mi());
                auto const [theirs, any] = avm.corners(plane, mi_row, mi_col);
                bool const ours_any =
                    ours.row_begin < ours.row_end && ours.col_begin < ours.col_end;
                if (ours_any != any || (any && ours != theirs)) {
                    fail("unit range", f, tile, units_in_tile);
                    std::println(
                        stderr,
                        "  plane {} at ({}, {}): ours rows {}..{} cols {}..{}, AVM rows {}..{} "
                        "cols {}..{}",
                        plane,
                        mi_row,
                        mi_col,
                        ours.row_begin,
                        ours.row_end,
                        ours.col_begin,
                        ours.col_end,
                        theirs.row_begin,
                        theirs.row_end,
                        theirs.col_begin,
                        theirs.col_end
                    );
                }
                int const count = std::max(0, ours.row_end - ours.row_begin)
                                  * std::max(0, ours.col_end - ours.col_begin);
                hit("sb_without_units", count == 0);
                hit("sb_with_several_units", count > 1);
                for (int u = 0; u < count; ++u) {
                    Unit const unit = random_unit(rng, plane, setup, bank);
                    count_unit(unit, setup, bank);
                    RestorationUnitSyntax const syntax{
                        .frame_type = setup.frame_type,
                        .frame_filters_on = setup.frame_filters_on,
                        .type = unit.type,
                        .coeffs =
                            std::span<int16_t const>(unit.coeffs)
                                .first(
                                    static_cast<size_t>(nyav2::wiener_ns_coeff_count(plane > 0))
                                ),
                        .reference = unit.reference,
                    };
                    CHECK(nyav2::restoration_unit_codable(plane, syntax, bank));
                    nyav2::write_restoration_unit(encoder, fc, bank, plane, syntax);
                    WienerNonsepInfo info{};
                    // AVM's writer searches the bank itself and falls back to the encoder's ref.
                    to_avm(unit.coeffs, unit.reference, info);
                    avm_write_unit(
                        avm_fc.get(),
                        setup,
                        plane,
                        static_cast<int>(unit.type),
                        &info,
                        &avm_banks[static_cast<size_t>(plane)],
                        &writer
                    );
                    if (!same_bank(bank, avm_banks[static_cast<size_t>(plane)], plane)) {
                        fail("bank after writing", f, tile, units_in_tile);
                    }
                    if (!same_lr_cdfs(fc, *avm_fc)) {
                        fail("adapted CDFs after writing", f, tile, units_in_tile);
                    }
                    units.push_back(unit);
                    ++units_in_tile;
                }
            }
        }
    }
    hit("tile_with_many_units", units_in_tile > 40);
    std::vector<uint8_t> const bytes = encoder.finish();
    uint32_t nbytes = 0;
    unsigned char const* const avm_bytes = avm_od_ec_enc_done(&writer.ec, &nbytes);
    bool const same_bytes =
        avm_bytes != nullptr && bytes.size() == nbytes
        && std::equal(bytes.begin(), bytes.end(), avm_bytes, avm_bytes + nbytes);
    if (!same_bytes) {
        fail("bytes", f, tile, units_in_tile);
    }
    avm_od_ec_enc_clear(&writer.ec);

    // AVM's reader over the same tile, with a fresh bank and the starting CDFs.
    auto const read_fc = std::make_unique<FRAME_CONTEXT>(*start);
    std::array<WienerNonsepInfoBank, 3> read_banks{};
    for (int plane = 0; plane < 3; ++plane) {
        av2_reset_wienerns_bank(&read_banks[static_cast<size_t>(plane)], 0, 1, plane > 0);
    }
    WienerNsBank replay;
    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    for (size_t i = 0; i < units.size(); ++i) {
        Unit const& unit = units[i];
        PlaneSetup const& setup = f.planes[static_cast<size_t>(unit.plane)];
        WienerNonsepInfo info{};
        info.num_classes = 1;
        auto& read_bank = read_banks[static_cast<size_t>(unit.plane)];
        int const type =
            avm_read_unit(read_fc.get(), setup, unit.plane, &info, &read_bank, &reader);
        if (type != static_cast<int>(unit.type)) {
            fail("type read back", f, tile, static_cast<int>(i));
            break;
        }
        if (unit.type == Lr::WienerNonsep && !setup.frame_filters_on) {
            if (from_avm(info, unit.plane > 0) != unit.coeffs) {
                fail("coefficients read back", f, tile, static_cast<int>(i));
                break;
            }
            replay.update(
                unit.plane,
                replay.reference(unit.plane, unit.reference) == unit.coeffs,
                unit.coeffs
            );
            if (!same_bank(replay, read_bank, unit.plane)) {
                fail("bank after reading", f, tile, static_cast<int>(i));
            }
        }
    }
    if (std::memcmp(read_fc.get(), avm_fc.get(), sizeof(FrameContext)) != 0) {
        fail("adapted CDFs after reading", f, tile, units_in_tile);
    }
}

void check_frames() {
    Rng rng(0x1e57'043U);
    constexpr int frames = 300;
    for (int i = 0; i < frames; ++i) {
        Frame const f = random_frame(rng);
        AvmFrame const avm(f);
        for (int tr = 0; tr + 1 < static_cast<int>(f.row_starts_sb.size()); ++tr) {
            for (int tc = 0; tc + 1 < static_cast<int>(f.col_starts_sb.size()); ++tc) {
                run_tile(f, avm, tr, tc, rng);
            }
        }
    }
}

// The bank's own rules: reset contents, the ring order and find.
void check_bank() {
    WienerNsBank bank;
    for (int plane = 0; plane < 3; ++plane) {
        CHECK(bank.size(plane) == 0);
        CHECK(bank.max_reference(plane) == 1);
        CHECK(bank.reference(plane, 0) == nyav2::wiener_ns_default_filter(plane > 0));
        CHECK(bank.find(plane, nyav2::wiener_ns_default_filter(plane > 0)) == 0);
    }
    bank.update(0, true, {});
    CHECK(bank.size(0) == 1);
    for (int n = 0; n < 6; ++n) {
        WienerNsCoeffs c{};
        c[0] = static_cast<int16_t>(n);
        bank.update(0, false, c);
    }
    CHECK(bank.size(0) == nyav2::lr_bank_size);
    for (int k = 0; k < nyav2::lr_bank_size; ++k) {
        CHECK(bank.reference(0, k)[0] == 5 - k);
    }
    WienerNsCoeffs three{};
    three[0] = 3;
    CHECK(bank.find(0, three) == 2);
    CHECK(bank.size(1) == 0);
    WienerNsBank fresh;
    CHECK(bank != fresh);
    bank.reset();
    CHECK(bank == fresh);
}

} // namespace

int main() {
    avm_dsp_rtcd();
    check_tables();
    check_bank();
    check_frames();

    constexpr auto expected_branches = std::to_array<std::string_view>({
        "chroma_420",
        "chroma_422",
        "chroma_444",
        "monochrome",
        "luma_unit_64",
        "luma_unit_512",
        "chroma_unit_32",
        "frame_pc_wiener",
        "frame_wiener_nonsep",
        "frame_switchable",
        "frame_filters_on",
        "frame_none_chroma",
        "tile_cols",
        "tile_rows",
        "sb_without_units",
        "sb_with_several_units",
        "tile_with_many_units",
        "unit_none",
        "unit_pc_wiener",
        "unit_wiener_nonsep",
        "switchable_none",
        "switchable_pc_wiener",
        "switchable_wiener_nonsep",
        "unit_frame_filters",
        "luma_coded",
        "chroma_coded",
        "merged",
        "merged_empty_bank",
        "new_filter",
        "bank_full_new",
        "reference_0",
        "reference_1",
        "reference_2",
        "reference_3",
        "reference_last_no_stop",
        "luma_subset_0",
        "luma_subset_1",
        "luma_subset_2",
        "luma_subset_3",
        "chroma_subset_0",
        "chroma_subset_1",
        "chroma_subset_2",
        "uv_sym",
        "uv_asym",
        "4part_base_0",
        "4part_base_1",
        "4part_base_2",
        "4part_base_3",
        "coeff_min",
        "coeff_max",
    });
    for (std::string_view const branch : expected_branches) {
        bool const reached = coverage().contains(branch);
        CHECK(reached);
        if (!reached) {
            std::println(stderr, "branch never reached: {}", branch);
        }
    }
    std::println("branch hits:");
    for (auto const& [branch, count] : coverage()) {
        std::println("  {} {}", branch, count);
    }
    return check_result();
}
