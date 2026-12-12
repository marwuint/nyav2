#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/scan.hpp"
#include "Entropy/tx_writer.hpp"
#include "Entropy/txb_context.hpp"
#include "Intra/intra_block.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <set>
#include <span>
#include <tuple>
#include <vector>

extern "C" {
#include "av2/common/reconintra.h"
#include "av2/common/scan.h"
#include "av2/common/txb_common.h"
#include "av2/decoder/decoder.h"
#include "av2/decoder/decodetxb.h"
#include "av2/encoder/block.h"
#include "avm/internal/avm_codec_internal.h"
#include "avm_dsp/bitreader.h"
#include "avm_dsp/bitwriter.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"

// av2/encoder/encodetxb.h, which cannot be included next to the decoder headers.
int av2_write_sig_txtype(
    AV2_COMMON const* cm,
    MACROBLOCK* x,
    avm_writer* w,
    int blk_row,
    int blk_col,
    int plane,
    int block,
    TX_SIZE tx_size
);
void av2_write_coeffs_txb(
    AV2_COMMON const* cm,
    MACROBLOCK* x,
    avm_writer* w,
    int blk_row,
    int blk_col,
    int plane,
    int block,
    TX_SIZE tx_size
);
void av2_write_coeffs_txb_skip(
    AV2_COMMON const* cm,
    MACROBLOCK* x,
    avm_writer* w,
    int blk_row,
    int blk_col,
    int plane,
    int block,
    TX_SIZE tx_size
);
uint8_t av2_get_txb_entropy_context(
    tran_low_t const* qcoeff,
    SCAN_ORDER const* scan_order,
    int eob
);
}

namespace {

using nyav2::BlockSize;
using nyav2::CoeffBlock;
using nyav2::FrameContext;
using nyav2::TxClass;
using nyav2::TxSize;
using nyav2::TxType;

// FRAME_CONTEXT holds the same CDFs at the same offsets (frame_context_oracle checks each),
// followed by `initialized`.
static_assert(
    offsetof(FRAME_CONTEXT, cctx_type_cdf) + sizeof(FRAME_CONTEXT::cctx_type_cdf)
    == sizeof(FrameContext)
);

// encodetxb.h: how the encoder packs the contexts it stores per transform block.
constexpr int dc_sign_ctx_shift = 5;
// Largest level the decode check can recover from AVM's dequantized output (see `dequant`).
constexpr int32_t max_decodable_level = (1 << 17) - 1;

// One transform block and the coding state around it.
struct BlockCase {
    TxSize tx_size = TxSize::Tx4x4;
    int plane = 0;
    BlockSize plane_bsize = BlockSize::Block4x4;
    bool is_inter = false;
    bool fsc_mode = false;
    bool enable_fsc = false;
    bool lossless = false;
    bool allow_tcq = false;
    bool allow_parity_hiding = false;
    // The luma transform type AVM keeps in tx_type_map, and the chroma intra mode; AVM derives
    // the block's type from them (`tx_type`).
    TX_TYPE map_type = DCT_DCT;
    UV_PREDICTION_MODE uv_mode = UV_DC_PRED;
    int uv_angle_delta = 0;
    TxType tx_type = TxType::DctDct;
    bool eob_u_nonzero = false;
    alignas(8) std::array<uint8_t, 16> above{};
    alignas(8) std::array<uint8_t, 16> left{};
    std::vector<int32_t> coeffs;

    [[nodiscard]] CoeffBlock view() const {
        return {
            .coeffs = coeffs,
            .tx_size = tx_size,
            .tx_type = tx_type,
            .plane = plane,
            .plane_bsize = plane_bsize,
            .neighbours =
                {
                    .above = std::span<uint8_t const>{above}.first(
                        static_cast<size_t>(nyav2::tx_width_unit(tx_size))
                    ),
                    .left = std::span<uint8_t const>{left}.first(
                        static_cast<size_t>(nyav2::tx_height_unit(tx_size))
                    ),
                },
            .eob_u_nonzero = eob_u_nonzero,
            .flags = {
                .is_inter = is_inter,
                .fsc_mode = fsc_mode,
                .enable_fsc = enable_fsc,
                .lossless = lossless,
                .allow_tcq = allow_tcq,
                .allow_parity_hiding = allow_parity_hiding,
            },
        };
    }

    [[nodiscard]] bool uses_tcq() const {
        return allow_tcq && plane == 0 && !lossless
               && nyav2::tx_class(tx_type) == TxClass::Class2d && !nyav2::uses_fsc(view());
    }
};

// The AVM encoder and decoder state one transform block at (0, 0) needs. Both sides share the
// mode info, the transform type map and the frame flags.
struct AvmState {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<MACROBLOCK> x = std::make_unique<MACROBLOCK>();
    std::unique_ptr<CB_COEFF_BUFFER> coeff_buffer = std::make_unique<CB_COEFF_BUFFER>();
    std::unique_ptr<MB_MODE_INFO_EXT_FRAME> ext = std::make_unique<MB_MODE_INFO_EXT_FRAME>();
    std::unique_ptr<DecoderCodingBlock> dcb = std::make_unique<DecoderCodingBlock>();
    std::unique_ptr<MB_MODE_INFO> mbmi = std::make_unique<MB_MODE_INFO>();
    MB_MODE_INFO* mbmi_ptr = mbmi.get();
    std::array<TX_TYPE, 1> tx_type_map{};
    avm_internal_error_info error_info{};
    std::array<eob_info, 3> eob_data{};
    std::array<eob_info, 3> bob_data{};
    std::vector<tran_low_t> dqcoeff = std::vector<tran_low_t>(32 * 32);

    AvmState() {
        x->cb_coef_buff = coeff_buffer.get();
        x->mbmi_ext_frame = ext.get();
        setup_xd(x->e_mbd);
        setup_xd(dcb->xd);
        for (size_t p = 0; p < 3; ++p) {
            dcb->eob_data[p] = &eob_data[p];
            dcb->bob_data[p] = &bob_data[p];
            dcb->dqcoeff_block[p] = dqcoeff.data();
        }
    }

    void setup_xd(MACROBLOCKD& xd) {
        xd.mi = &mbmi_ptr;
        xd.tx_type_map = tx_type_map.data();
        xd.tx_type_map_stride = 1;
        xd.tree_type = SHARED_PART;
        xd.bd = 12;
        xd.error_info = &error_info;
    }

    // Frame, mode info and per block state of `b`, for the encoder (`xd == x->e_mbd`) or the
    // decoder.
    void configure(BlockCase const& b, MACROBLOCKD& xd) {
        cm->seq_params.enable_fsc = b.enable_fsc ? 1 : 0;
        // No transform type syntax inside the coefficient syntax: no secondary transform and no
        // cctx_type, and `skip_txfm` below stops the primary type (lossless has none).
        cm->seq_params.enable_ist = 0;
        cm->seq_params.enable_inter_ist = 0;
        cm->seq_params.enable_cctx = 0;
        cm->seq_params.enable_chroma_dctonly = 0;
        cm->features.reduced_tx_set_used = 0;
        cm->features.tcq_mode = b.allow_tcq ? 1 : 0;
        cm->features.allow_parity_hiding = b.allow_parity_hiding;
        cm->features.coded_lossless = b.lossless;
        mbmi->ref_frame[0] = b.is_inter ? 0 : INTRA_FRAME;
        mbmi->fsc_mode[0] = b.fsc_mode ? 1 : 0;
        mbmi->skip_txfm[0] = b.lossless ? 0 : 1;
        mbmi->mode = DC_PRED;
        mbmi->uv_mode = b.uv_mode;
        mbmi->angle_delta[1] = static_cast<int8_t>(b.uv_angle_delta);
        mbmi->tx_size = static_cast<TX_SIZE>(b.tx_size);
        // The decoder maps a wide angle before it derives a chroma type (read_coeffs_txb), and
        // the mapping stays in the mode info: set it for this block, as the decoder would.
        if (b.plane > 0 && !b.is_inter) {
            wide_angle_mapping(
                mbmi.get(),
                b.uv_angle_delta * ANGLE_STEP,
                static_cast<TX_SIZE>(b.tx_size),
                get_uv_mode(b.uv_mode),
                b.plane
            );
        } else {
            mbmi->is_wide_angle[1][0] = 0;
            mbmi->mapped_intra_mode[1][0] = DC_PRED;
        }
        tx_type_map[0] = b.map_type;
        xd.lossless[0] = b.lossless ? 1 : 0;
        xd.eob_u_flag = b.eob_u_nonzero ? 1 : 0;
        xd.tile_ctx = nullptr;
    }

    // The type AVM codes the block with.
    TxType derive_tx_type(BlockCase const& b) {
        configure(b, x->e_mbd);
        auto const plane_type = static_cast<PLANE_TYPE>(b.plane > 0 ? 1 : 0);
        TX_TYPE const t = av2_get_tx_type(
            &x->e_mbd,
            plane_type,
            0,
            0,
            static_cast<TX_SIZE>(b.tx_size),
            is_reduced_tx_set_used(cm.get(), plane_type)
        );
        return static_cast<TxType>(get_primary_tx_type(t));
    }
};

int last_plus_one(BlockCase const& b) {
    auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    int end = 0;
    for (size_t c = 0; c < b.coeffs.size(); ++c) {
        if (b.coeffs[static_cast<size_t>(scan[c])] != 0) {
            end = static_cast<int>(c) + 1;
        }
    }
    return end;
}

int first_non_zero(BlockCase const& b) {
    auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    for (size_t c = 0; c < b.coeffs.size(); ++c) {
        if (b.coeffs[static_cast<size_t>(scan[c])] != 0) {
            return static_cast<int>(c);
        }
    }
    return static_cast<int>(b.coeffs.size());
}

TXB_CTX avm_txb_ctx(BlockCase const& b) {
    TXB_CTX ctx{};
    get_txb_ctx(
        static_cast<BLOCK_SIZE>(b.plane_bsize),
        static_cast<TX_SIZE>(b.tx_size),
        b.plane,
        reinterpret_cast<char const*>(b.above.data()),
        reinterpret_cast<char const*>(b.left.data()),
        &ctx,
        b.fsc_mode && b.enable_fsc ? 1 : 0
    );
    return ctx;
}

// Our side writes the one transform type symbol AVM leaves in the coefficient syntax here.
void write_tx_type(nyav2::RangeEncoder& enc, FrameContext& fc, BlockCase const& b) {
    if (b.lossless && b.is_inter && b.plane == 0 && b.tx_size == TxSize::Tx4x4) {
        enc.encode_symbol(b.tx_type == TxType::Idtx ? 1 : 0, fc.lossless_inter_tx_type_cdf, 2);
    }
}

void avm_write_block(AvmState& avm, avm_writer& w, FRAME_CONTEXT& fc, BlockCase const& b) {
    avm.configure(b, avm.x->e_mbd);
    avm.x->e_mbd.tile_ctx = &fc;
    auto const p = static_cast<size_t>(b.plane);
    std::ranges::copy(b.coeffs, avm.coeff_buffer->tcoeff[p]);
    avm.coeff_buffer->eobs[p][0] = static_cast<uint16_t>(last_plus_one(b));
    avm.coeff_buffer->bobs[p][0] =
        static_cast<uint16_t>(static_cast<int>(b.coeffs.size()) - first_non_zero(b));
    TXB_CTX const ctx = avm_txb_ctx(b);
    avm.coeff_buffer->entropy_ctx[p][0] =
        static_cast<uint8_t>(ctx.txb_skip_ctx | (ctx.dc_sign_ctx << dc_sign_ctx_shift));
    auto const tx_size = static_cast<TX_SIZE>(b.tx_size);
    if (av2_write_sig_txtype(avm.cm.get(), avm.x.get(), &w, 0, 0, b.plane, 0, tx_size) != 0) {
        if (nyav2::uses_fsc(b.view())) {
            av2_write_coeffs_txb_skip(avm.cm.get(), avm.x.get(), &w, 0, 0, b.plane, 0, tx_size);
        } else {
            av2_write_coeffs_txb(avm.cm.get(), avm.x.get(), &w, 0, 0, b.plane, 0, tx_size);
        }
    }
}

// What AVM's decoder reads back; checks the levels and returns the context byte.
uint8_t avm_read_block(AvmState& avm, avm_reader& r, FRAME_CONTEXT& fc, BlockCase const& b) {
    MACROBLOCKD& xd = avm.dcb->xd;
    avm.configure(b, xd);
    xd.tile_ctx = &fc;
    // Dequantizers that make the decoder's output the level itself (shifted back by the
    // transform scale; with TCQ the output is the TCQ index 2 * level - Qx).
    int const shift = nyav2::tx_scale(b.tx_size) + (b.uses_tcq() ? 1 : 0);
    auto const p = static_cast<size_t>(b.plane);
    xd.plane[p].seg_dequant_QTX[0][0] = 1 << (QUANT_TABLE_BITS + shift);
    xd.plane[p].seg_dequant_QTX[0][1] = 1 << (QUANT_TABLE_BITS + shift);
    std::ranges::fill(avm.dqcoeff, 0);
    TXB_CTX const ctx = avm_txb_ctx(b);
    auto const tx_size = static_cast<TX_SIZE>(b.tx_size);
    uint8_t const rest =
        av2_read_sig_txtype(avm.cm.get(), avm.dcb.get(), &r, 0, 0, b.plane, &ctx, tx_size);
    // av2_read_tx_type writes DCT_DCT to the map when it reads no type.
    avm.tx_type_map[0] = b.map_type;
    CHECK((rest != 0) == (last_plus_one(b) > 0));
    uint8_t cul_level = 0;
    if (rest != 0) {
        cul_level =
            nyav2::uses_fsc(b.view())
                ? av2_read_coeffs_txb_skip(avm.cm.get(), avm.dcb.get(), &r, 0, 0, b.plane, tx_size)
                : av2_read_coeffs_txb(
                      avm.cm.get(),
                      avm.dcb.get(),
                      &r,
                      0,
                      0,
                      b.plane,
                      &ctx,
                      tx_size
                  );
    }
    int mismatches = 0;
    for (size_t i = 0; i < b.coeffs.size(); ++i) {
        int32_t decoded = avm.dqcoeff[i];
        if (b.uses_tcq() && decoded != 0) {
            decoded = decoded < 0 ? -((-decoded + 1) >> 1) : (decoded + 1) >> 1;
        }
        mismatches += static_cast<int>(decoded != b.coeffs[i]);
    }
    CHECK(mismatches == 0);
    return cul_level;
}

int random_level(std::mt19937& rng, int32_t const max_level) {
    int const r = static_cast<int>(rng() % 100);
    int32_t level = 0;
    if (r < 50) {
        level = 1 + static_cast<int32_t>(rng() % 3);
    } else if (r < 80) {
        level = 4 + static_cast<int32_t>(rng() % 12);
    } else if (r < 95) {
        level = 16 + static_cast<int32_t>(rng() % 285);
    } else {
        level = 300 + static_cast<int32_t>(rng() % static_cast<uint32_t>(max_level - 299));
    }
    return static_cast<int>(std::min(level, max_level));
}

// Fills `b.coeffs` with one of several shapes, then makes the block codable: an intra luma
// block whose only coefficient is the first must be DCT_DCT, and a hidden DC parity must match.
void fill_coeffs(std::mt19937& rng, BlockCase& b, int const shape, int32_t const max_level) {
    auto const n =
        static_cast<size_t>(nyav2::txb_width(b.tx_size) * nyav2::txb_height(b.tx_size));
    b.coeffs.assign(n, 0);
    auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
    auto const set = [&](size_t const c) {
        int const level = random_level(rng, max_level);
        b.coeffs[static_cast<size_t>(scan[c])] = (rng() & 1U) != 0 ? -level : level;
    };
    switch (shape) {
    case 0: // sparse
        for (int k = 1 + static_cast<int>(rng() % 4); k > 0; --k) {
            set(rng() % std::min<size_t>(n, 1 + (rng() % n)));
        }
        break;
    case 1: // dense
        for (size_t c = 0; c < n; ++c) {
            set(c);
        }
        break;
    case 2: { // random end of block, half the coefficients before it set
        size_t const eob = 1 + (rng() % n);
        for (size_t c = 0; c + 1 < eob; ++c) {
            if ((rng() & 1U) != 0) {
                set(c);
            }
        }
        set(eob - 1);
        break;
    }
    case 3: // the first scan positions only
        for (size_t c = 0; c < std::min<size_t>(n, 1 + (rng() % 16)); ++c) {
            if (rng() % 4 != 0) {
                set(c);
            }
        }
        break;
    case 4: // a single coefficient
        set(rng() % std::min<size_t>(n, 1 + (rng() % 8)));
        break;
    default: // all zero
        break;
    }
    if (b.plane == 0 && !b.is_inter && !b.fsc_mode && b.tx_type != TxType::DctDct
        && last_plus_one(b) == 1) {
        b.coeffs[static_cast<size_t>(scan[1])] = 1;
    }
    bool const parity_hiding =
        b.allow_parity_hiding && !b.lossless && b.plane == 0 && b.tx_type != TxType::Idtx;
    int const eob = last_plus_one(b);
    if (parity_hiding && eob > 0) {
        int num_nz = 0;
        int parity = 0;
        for (int c = eob - 1; c > 0; --c) {
            int const level = std::abs(b.coeffs[static_cast<size_t>(scan[static_cast<size_t>(c)])]);
            parity ^= std::min(level, 6) & 1;
            num_nz += static_cast<int>(level != 0);
        }
        int32_t& dc = b.coeffs[0];
        if (num_nz >= 4 && (std::abs(dc) & 1) != parity) {
            int32_t const level = std::abs(dc);
            int32_t const fixed = level == 0 ? 1 : (level == 1 ? 2 : level - 1);
            dc = dc < 0 ? -fixed : fixed;
        }
    }
}

// Every chroma mode.
constexpr std::array<UV_PREDICTION_MODE, 14> uv_modes{
    UV_DC_PRED,
    UV_V_PRED,
    UV_H_PRED,
    UV_D45_PRED,
    UV_D135_PRED,
    UV_D113_PRED,
    UV_D157_PRED,
    UV_D203_PRED,
    UV_D67_PRED,
    UV_SMOOTH_PRED,
    UV_SMOOTH_V_PRED,
    UV_SMOOTH_H_PRED,
    UV_PAETH_PRED,
    UV_CFL_PRED,
};

// `chroma_tx_type` of a chroma block of a frame that is not lossless, whose type AVM derived
// as `b.tx_type`.
[[nodiscard]] TxType our_chroma_tx_type(BlockCase const& b) {
    auto mode = nyav2::to_prediction_mode(static_cast<nyav2::UvPredictionMode>(b.uv_mode));
    if (nyav2::is_directional_mode(mode)) {
        mode = nyav2::intra_direction(
                   mode,
                   b.uv_angle_delta,
                   0,
                   nyav2::tx_width(b.tx_size),
                   nyav2::tx_height(b.tx_size)
        )
                   .mode;
    }
    return nyav2::chroma_tx_type(
        b.tx_size,
        b.is_inter,
        false,
        static_cast<TxType>(b.map_type),
        mode
    );
}

uint8_t random_context_byte(std::mt19937& rng) {
    switch (rng() % 4) {
    case 0:
        return 0;
    case 1:
        return static_cast<uint8_t>(rng() % 8);
    case 2:
        return static_cast<uint8_t>((rng() % 8) | ((1 + (rng() % 2)) << 3));
    default:
        return static_cast<uint8_t>((rng() % 3) << 3);
    }
}

// A block for `tx_size`, `plane` and AVM map type `map_type`, with random flags. The type AVM
// derives from the map (or the chroma intra mode) is the one both writers use.
BlockCase random_block(
    std::mt19937& rng,
    AvmState& avm,
    TxSize const tx_size,
    int const plane,
    int const map_type,
    int32_t const max_level,
    std::optional<bool> const is_inter = std::nullopt
) {
    // A targeted block (`is_inter` given) has coefficients and no lossless override, so it
    // keeps the transform class it was chosen for; its chroma intra mode follows `map_type`.
    bool const targeted = is_inter.has_value();
    BlockCase b;
    b.tx_size = tx_size;
    b.plane = plane;
    b.plane_bsize = static_cast<BlockSize>(rng() % nyav2::block_size_count);
    b.is_inter = is_inter.value_or((rng() & 1U) != 0);
    b.enable_fsc = rng() % 3 != 0;
    b.fsc_mode = b.enable_fsc && !b.is_inter && rng() % 3 == 0;
    b.lossless = !targeted && rng() % 8 == 0;
    if (!b.lossless) {
        switch (rng() % 3) {
        case 0:
            b.allow_tcq = true;
            break;
        case 1:
            b.allow_parity_hiding = true;
            break;
        default:
            break;
        }
    }
    // Lossless inter luma 4x4 codes DCT_DCT or IDTX only (lossless_inter_tx_type).
    b.map_type =
        static_cast<TX_TYPE>(b.lossless ? ((map_type & 1) != 0 ? IDTX : DCT_DCT) : map_type);
    b.uv_mode = uv_modes
        [targeted ? static_cast<size_t>(map_type) % uv_modes.size() : rng() % uv_modes.size()];
    if (av2_is_directional_mode(get_uv_mode(b.uv_mode))) {
        b.uv_angle_delta = static_cast<int>(rng() % 7) - 3;
    }
    b.eob_u_nonzero = (rng() & 1U) != 0;
    for (uint8_t& v : b.above) {
        v = random_context_byte(rng);
    }
    for (uint8_t& v : b.left) {
        v = random_context_byte(rng);
    }
    b.tx_type = avm.derive_tx_type(b);
    if (b.plane > 0 && !b.lossless) {
        CHECK(our_chroma_tx_type(b) == b.tx_type);
    }
    fill_coeffs(rng, b, static_cast<int>(rng() % (targeted ? 5 : 6)), max_level);
    return b;
}

struct Coverage {
    std::set<std::tuple<int, int, int>> size_class_plane;
    int fsc = 0;
    int hidden = 0;
    int tcq = 0;
    int lossless = 0;
    int large = 0;
    int blocks = 0;
};

void count(Coverage& cov, BlockCase const& b) {
    ++cov.blocks;
    if (last_plus_one(b) == 0) {
        return;
    }
    cov.size_class_plane.emplace(
        static_cast<int>(b.tx_size),
        static_cast<int>(nyav2::tx_class(b.tx_type)),
        b.plane
    );
    cov.fsc += static_cast<int>(nyav2::uses_fsc(b.view()));
    cov.tcq += static_cast<int>(b.uses_tcq());
    cov.lossless += static_cast<int>(b.lossless);
    cov.large += static_cast<int>(std::ranges::any_of(b.coeffs, [](int32_t v) {
        return std::abs(v) >= 300;
    }));
    if (b.allow_parity_hiding && b.plane == 0 && b.tx_type != TxType::Idtx && !b.lossless) {
        auto const scan = nyav2::scan_order(b.tx_size, b.tx_type).scan;
        int nz = 0;
        for (int c = last_plus_one(b) - 1; c > 0; --c) {
            nz +=
                static_cast<int>(b.coeffs[static_cast<size_t>(scan[static_cast<size_t>(c)])] != 0);
        }
        cov.hidden += static_cast<int>(nz >= 4);
    }
}

// Writes `blocks` with both encoders from the default CDFs of `qindex`, checks the CDFs and
// context byte after each block and the final bytes, then decodes the bytes with AVM.
void run_stream(
    AvmState& avm,
    std::vector<BlockCase> const& blocks,
    int const qindex,
    bool const decode
) {
    auto ours_fc = std::make_unique<FrameContext>();
    nyav2::init_coeff_cdfs(*ours_fc, qindex);
    nyav2::init_non_coeff_cdfs(*ours_fc, false);
    auto initial = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(initial.get(), ours_fc.get(), sizeof(FrameContext));
    auto avm_fc = std::make_unique<FRAME_CONTEXT>(*initial);

    nyav2::RangeEncoder enc;
    std::vector<uint8_t> buffer(1 << 22);
    avm_writer w{};
    avm_start_encode(&w, buffer.data());
    w.allow_update_cdf = 1;

    std::vector<uint8_t> context_bytes;
    for (BlockCase const& b : blocks) {
        uint8_t const ours = nyav2::write_coefficients(enc, *ours_fc, b.view(), [&](int) {
            write_tx_type(enc, *ours_fc, b);
        });
        avm_write_block(avm, w, *avm_fc, b);
        CHECK(std::memcmp(ours_fc.get(), avm_fc.get(), sizeof(FrameContext)) == 0);
        auto const tx_size = static_cast<TX_SIZE>(b.tx_size);
        auto const tx_type = static_cast<TX_TYPE>(b.tx_type);
        int const ctx_eob = nyav2::uses_fsc(b.view()) && last_plus_one(b) > 0
                                ? static_cast<int>(b.coeffs.size())
                                : last_plus_one(b);
        CHECK(
            ours
            == av2_get_txb_entropy_context(b.coeffs.data(), get_scan(tx_size, tx_type), ctx_eob)
        );
        context_bytes.push_back(ours);
    }
    std::vector<uint8_t> const ours_bytes = enc.finish();
    avm_stop_encode(&w);
    bool const same_bytes = std::ranges::equal(ours_bytes, std::span{buffer.data(), w.pos});
    CHECK(same_bytes);
    if (!same_bytes || !decode) {
        return;
    }

    avm_reader r{};
    CHECK(avm_reader_init(&r, ours_bytes.data(), ours_bytes.size()) == 0);
    r.allow_update_cdf = 1;
    auto read_fc = std::make_unique<FRAME_CONTEXT>(*initial);
    for (size_t i = 0; i < blocks.size(); ++i) {
        CHECK(avm_read_block(avm, r, *read_fc, blocks[i]) == context_bytes[i]);
    }
    CHECK(std::memcmp(read_fc.get(), ours_fc.get(), sizeof(FrameContext)) == 0);
}

// Every transform size, plane and AVM map type, each as the first block of a short stream
// followed by random blocks.
void check_all_sizes_types_planes(AvmState& avm, Coverage& cov) {
    std::mt19937 rng(20261209);
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        for (int plane = 0; plane < 3; ++plane) {
            for (int map_type = 0; map_type < static_cast<int>(nyav2::tx_type_count);
                 ++map_type) {
                for (bool const is_inter : {false, true}) {
                    std::vector<BlockCase> blocks;
                    blocks.push_back(random_block(
                        rng,
                        avm,
                        static_cast<TxSize>(s),
                        plane,
                        map_type,
                        max_decodable_level,
                        is_inter
                    ));
                    for (int k = static_cast<int>(rng() % 3); k > 0; --k) {
                        blocks.push_back(random_block(
                            rng,
                            avm,
                            static_cast<TxSize>(rng() % nyav2::tx_size_count),
                            static_cast<int>(rng() % 3),
                            static_cast<int>(rng() % nyav2::tx_type_count),
                            max_decodable_level
                        ));
                    }
                    for (BlockCase const& b : blocks) {
                        count(cov, b);
                    }
                    run_stream(
                        avm,
                        blocks,
                        static_cast<int>(rng() % (nyav2::max_base_qindex + 1)),
                        true
                    );
                }
            }
        }
    }
}

// The (transform size, class, plane) combinations AVM can code: the class of the type it
// derives from each map type, inter and intra, outside lossless.
std::set<std::tuple<int, int, int>> reachable_size_class_plane(AvmState& avm) {
    std::set<std::tuple<int, int, int>> reachable;
    for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
        for (int plane = 0; plane < 3; ++plane) {
            for (int map_type = 0; map_type < static_cast<int>(nyav2::tx_type_count);
                 ++map_type) {
                for (bool const is_inter : {false, true}) {
                    BlockCase b;
                    b.tx_size = static_cast<TxSize>(s);
                    b.plane = plane;
                    b.is_inter = is_inter;
                    b.map_type = static_cast<TX_TYPE>(map_type);
                    for (UV_PREDICTION_MODE const uv_mode : uv_modes) {
                        b.uv_mode = uv_mode;
                        bool const directional = av2_is_directional_mode(get_uv_mode(uv_mode));
                        for (int delta = directional ? -3 : 0;
                             plane > 0 && delta <= (directional ? 3 : 0);
                             ++delta) {
                            b.uv_angle_delta = delta;
                            CHECK(our_chroma_tx_type(b) == avm.derive_tx_type(b));
                        }
                        b.uv_angle_delta = 0;
                        reachable.emplace(
                            static_cast<int>(s),
                            static_cast<int>(nyav2::tx_class(avm.derive_tx_type(b))),
                            plane
                        );
                    }
                }
            }
        }
    }
    return reachable;
}

// Long streams, so the CDFs adapt far from their defaults.
void check_long_streams(AvmState& avm, Coverage& cov) {
    std::mt19937 rng(7);
    for (int stream = 0; stream < 8; ++stream) {
        std::vector<BlockCase> blocks;
        for (int k = 0; k < 300; ++k) {
            blocks.push_back(random_block(
                rng,
                avm,
                static_cast<TxSize>(rng() % nyav2::tx_size_count),
                static_cast<int>(rng() % 3),
                static_cast<int>(rng() % nyav2::tx_type_count),
                max_decodable_level
            ));
            count(cov, blocks.back());
        }
        run_stream(avm, blocks, static_cast<int>(rng() % (nyav2::max_base_qindex + 1)), true);
    }
}

// Levels up to the largest a stream may carry. AVM's decoder cannot return them through its
// dequantizer, so only the bytes and CDFs are compared.
void check_extreme_levels(AvmState& avm, Coverage& cov) {
    std::mt19937 rng(99);
    for (int stream = 0; stream < 200; ++stream) {
        std::vector<BlockCase> blocks;
        for (int k = 0; k < 4; ++k) {
            BlockCase b = random_block(
                rng,
                avm,
                static_cast<TxSize>(rng() % nyav2::tx_size_count),
                static_cast<int>(rng() % 3),
                static_cast<int>(rng() % nyav2::tx_type_count),
                nyav2::max_coeff_level
            );
            int32_t& v = b.coeffs[rng() % b.coeffs.size()];
            if (v != 0 && !b.allow_parity_hiding) {
                v = v < 0 ? -nyav2::max_coeff_level : nyav2::max_coeff_level;
            }
            count(cov, b);
            blocks.push_back(std::move(b));
        }
        run_stream(avm, blocks, static_cast<int>(rng() % (nyav2::max_base_qindex + 1)), false);
    }
}

} // namespace

int main() {
    // The writer and reader call av2_txb_init_levels and the range decoder through rtcd; pin
    // them to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    AvmState avm;
    Coverage cov;
    check_all_sizes_types_planes(avm, cov);
    check_long_streams(avm, cov);
    check_extreme_levels(avm, cov);

    // Coverage: every transform size, class and plane combination AVM can code (all 25 sizes
    // in every plane; 1D classes except where AVM forces DCT_DCT or the chroma set excludes
    // them), and each tool.
    auto const reachable = reachable_size_class_plane(avm);
    CHECK(std::ranges::includes(cov.size_class_plane, reachable));
    for (int plane = 0; plane < 3; ++plane) {
        for (size_t s = 0; s < nyav2::tx_size_count; ++s) {
            CHECK(cov.size_class_plane.contains({static_cast<int>(s), 0, plane}));
        }
    }
    CHECK(
        cov.fsc > 100 && cov.hidden > 100 && cov.tcq > 100 && cov.lossless > 100 && cov.large > 100
    );
    std::println(
        "blocks {}, size/class/plane combinations {} of {} reachable, fsc {}, hidden parity {}, "
        "tcq {}, lossless {}, "
        "levels >= 300 {}",
        cov.blocks,
        cov.size_class_plane.size(),
        reachable.size(),
        cov.fsc,
        cov.hidden,
        cov.tcq,
        cov.lossless,
        cov.large
    );
    return check_result();
}
