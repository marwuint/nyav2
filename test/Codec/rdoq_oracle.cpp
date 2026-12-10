// Rate-distortion optimised quantization against AVM's decoder: the levels each search returns,
// written by our coefficient writer and read back by AVM's `av2_read_coeffs_txb` with AVM's own
// dequantizers and quantizer matrices, decode to exactly the dequantised coefficients the search
// states. Every transform size, 8 and 10 bits, each qindex range, with and without TCQ, parity
// hiding and quantizer matrices, plain rounding and the searches at several speed options, and
// coefficients up to the largest of the bit depth (where the decoder clamps).
//
// The trellis starts each path in state 0 at its last coefficient, which is where the decoder
// starts; a TCQ result decoded in the wrong state would reconstruct other values here.

#include "Codec/rdoq.hpp"
#include "Common/block_size.hpp"
#include "Common/qindex.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Entropy/scan.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <tuple>
#include <vector>

extern "C" {
#include "av2/common/quant_common.h"
#include "av2/common/scan.h"
#include "av2/common/txb_common.h"
#include "av2/decoder/decoder.h"
#include "av2/decoder/decodetxb.h"
#include "avm/internal/avm_codec_internal.h"
#include "avm_dsp/bitreader.h"
#include "config/av2_rtcd.h"
#include "config/avm_dsp_rtcd.h"
}

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace {

using namespace nyav2;
using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

double uniform(Rng& rng) {
    return static_cast<double>(rng()) / 4294967296.0;
}

constexpr std::array<UV_PREDICTION_MODE, 5> non_directional_uv_modes{
    UV_DC_PRED,
    UV_SMOOTH_PRED,
    UV_SMOOTH_V_PRED,
    UV_SMOOTH_H_PRED,
    UV_PAETH_PRED,
};

// Which tools a block uses.
enum class Tools : uint8_t {
    None,
    ParityHiding,
    Tcq,
};

// One transform block, the quantizer and the coding state around it.
// The kernels of this machine (or of NYAV2_CPU_LEVEL), chosen once.
KernelTable const& kernels() {
    static KernelTable const& table = select_kernel_table();
    return table;
}

struct Case {
    TxSize size = TxSize::Tx4x4;
    int plane = 0;
    BlockSize plane_bsize = BlockSize::Block64x64;
    bool is_inter = false;
    Tools tools = Tools::None;
    TX_TYPE map_type = DCT_DCT;
    UV_PREDICTION_MODE uv_mode = UV_DC_PRED;
    TxType type = TxType::DctDct; // the type AVM derives from map_type or uv_mode
    BitDepth depth = BitDepth::Eight;
    int qindex = 100;
    int qm_level = -1; // -1: no matrix
    std::array<uint8_t, 16> above{};
    std::array<uint8_t, 16> left{};
    std::vector<Coeff> coeff;
    std::vector<uint8_t> rounding; // empty: uniform
    uint8_t uniform_rounding = round_to_nearest;
    double rdmult_scale = 1.0;

    // Derived by `prepare`.
    PlaneQuantizer quantizer;
    std::span<QmVal const> forward;
    std::span<QmVal const> inverse;
    CoeffRateContext ctx;
    int64_t rdmult = 0;

    [[nodiscard]] int count() const {
        return txb_width(size) * txb_height(size);
    }

    [[nodiscard]] bool uses_matrix() const {
        return qm_level >= 0 && tx_class(type) == TxClass::Class2d && type != TxType::Idtx;
    }

    [[nodiscard]] CoeffBlock syntax(std::span<Coeff const> levels) const {
        return {
            .coeffs = levels,
            .tx_size = size,
            .tx_type = type,
            .plane = plane,
            .plane_bsize = plane_bsize,
            .neighbours =
                {
                    .above = std::span{above}.first(static_cast<size_t>(tx_width_unit(size))),
                    .left = std::span{left}.first(static_cast<size_t>(tx_height_unit(size))),
                },
            .eob_u_nonzero = plane == 2,
            .flags = {
                .is_inter = is_inter,
                .fsc_mode = false,
                .enable_fsc = false,
                .lossless = false,
                .allow_tcq = tools == Tools::Tcq,
                .allow_parity_hiding = tools == Tools::ParityHiding,
            },
        };
    }

    [[nodiscard]] RdoqBlock block() const {
        return {
            .coeff = coeff,
            .quant =
                {
                    .quantizer = quantizer,
                    .log_scale = tx_scale(size),
                    .matrices = {.forward = forward, .inverse = inverse},
                },
            .depth = depth,
            .syntax = syntax(coeff),
            .rate = &ctx,
            .rdmult = rdmult,
            .rounding = {.per_position = rounding, .uniform = uniform_rounding},
            .kernels = &kernels(),
        };
    }

    [[nodiscard]] double step_at(int const pos) const {
        int32_t const step = dequant_step(quantizer.dequant, pos, inverse);
        return static_cast<double>(step)
               / static_cast<double>(1 << (quant_table_bits + tx_scale(size)));
    }
};

// Rate tables of the default CDFs, one per TOKEN_CDF_Q_CTXS bucket.
CoeffRateTables const& rate_tables(int const qindex) {
    static std::map<int, std::unique_ptr<CoeffRateTables>> tables;
    int const bucket = qindex <= 90 ? 60 : qindex <= 140 ? 120 : qindex <= 190 ? 160 : 220;
    auto& slot = tables[bucket];
    if (!slot) {
        auto fc = std::make_unique<FrameContext>();
        init_default(*fc, bucket, false);
        slot = std::make_unique<CoeffRateTables>();
        static_cast<void>(slot->refresh(*fc));
    }
    return *slot;
}

QmSet const& qm_set() {
    static QmSet const set = QmSet::init(3);
    return set;
}

// avm-enc's per-plane rdmult (all intra, sharpness 0, no AQ).
int64_t avm_rdmult(int const qindex, BitDepth const depth, int const plane, bool const is_inter) {
    int64_t const q = build_quantizer(qindex, depth, {}).planes[0].dequant[0];
    int64_t rdmult = ((q * q * 80 / 32) + 32) >> 6;
    if (depth == BitDepth::Ten) {
        rdmult = (rdmult + 8) >> 4;
    }
    rdmult = std::max<int64_t>(rdmult, 1);
    constexpr std::array<std::array<int, 2>, 2> plane_rd_mult{{{17, 13}, {16, 10}}};
    int const factor = plane_rd_mult[is_inter ? 1 : 0][plane > 0 ? 1 : 0]
                       << (2 * (bit_count(depth) - 8));
    return std::clamp<int64_t>(((rdmult * factor) + 2) >> 2, 0, (int64_t{1} << 32) - 1);
}

// AVM's decoder state for one transform block at (0, 0).
struct AvmDecoder {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::unique_ptr<DecoderCodingBlock> dcb = std::make_unique<DecoderCodingBlock>();
    std::unique_ptr<MB_MODE_INFO> mbmi = std::make_unique<MB_MODE_INFO>();
    MB_MODE_INFO* mbmi_ptr = mbmi.get();
    std::array<TX_TYPE, 1> tx_type_map{};
    avm_internal_error_info error_info{};
    std::array<eob_info, 3> eob_data{};
    std::array<eob_info, 3> bob_data{};
    std::vector<tran_low_t> dqcoeff = std::vector<tran_low_t>(32 * 32);

    AvmDecoder() {
        MACROBLOCKD& xd = dcb->xd;
        xd.mi = &mbmi_ptr;
        xd.tx_type_map = tx_type_map.data();
        xd.tx_type_map_stride = 1;
        xd.tree_type = SHARED_PART;
        xd.error_info = &error_info;
        for (size_t p = 0; p < 3; ++p) {
            dcb->eob_data[p] = &eob_data[p];
            dcb->bob_data[p] = &bob_data[p];
            dcb->dqcoeff_block[p] = dqcoeff.data();
        }
        av2_qm_init(&cm->quant_params, 3);
    }

    void configure(Case const& k) {
        MACROBLOCKD& xd = dcb->xd;
        cm->seq_params.enable_fsc = 0;
        cm->seq_params.enable_ist = 0;
        cm->seq_params.enable_inter_ist = 0;
        cm->seq_params.enable_cctx = 0;
        cm->seq_params.enable_chroma_dctonly = 0;
        cm->features.reduced_tx_set_used = 0;
        cm->features.tcq_mode = k.tools == Tools::Tcq ? 1 : 0;
        cm->features.allow_parity_hiding = k.tools == Tools::ParityHiding;
        cm->features.coded_lossless = false;
        mbmi->ref_frame[0] = k.is_inter ? 0 : INTRA_FRAME;
        mbmi->fsc_mode[0] = 0;
        // No primary transform type inside the coefficient syntax.
        mbmi->skip_txfm[0] = 1;
        mbmi->mode = DC_PRED;
        mbmi->uv_mode = k.uv_mode;
        mbmi->tx_size = static_cast<TX_SIZE>(k.size);
        mbmi->segment_id = 0;
        tx_type_map[0] = k.map_type;
        xd.lossless[0] = 0;
        xd.eob_u_flag = k.plane == 2 ? 1 : 0;
        xd.bd = bit_count(k.depth);
        xd.tile_ctx = nullptr;
    }

    TxType derive_tx_type(Case const& k) {
        configure(k);
        auto const plane_type = static_cast<PLANE_TYPE>(k.plane > 0 ? 1 : 0);
        TX_TYPE const t = av2_get_tx_type(
            &dcb->xd,
            plane_type,
            0,
            0,
            static_cast<TX_SIZE>(k.size),
            is_reduced_tx_set_used(cm.get(), plane_type)
        );
        return static_cast<TxType>(get_primary_tx_type(t));
    }

    // Decodes `bytes` (one block) with AVM's dequantizers and matrices.
    std::vector<Coeff> decode(
        Case const& k,
        std::span<uint8_t const> const bytes,
        FRAME_CONTEXT& fc
    ) {
        MACROBLOCKD& xd = dcb->xd;
        configure(k);
        xd.tile_ctx = &fc;
        auto const p = static_cast<size_t>(k.plane);
        auto const avm_depth = static_cast<avm_bit_depth_t>(bit_count(k.depth));
        xd.plane[p].seg_dequant_QTX[0][0] = av2_dc_quant_QTX(k.qindex, 0, 0, avm_depth);
        xd.plane[p].seg_dequant_QTX[0][1] = av2_ac_quant_QTX(k.qindex, 0, 0, avm_depth);
        auto const tx = static_cast<TX_SIZE>(k.size);
        TX_SIZE const qm_tx_size = av2_get_adjusted_tx_size(tx);
        // AVM picks the matrix by transform type itself (av2_get_iqmatrix); the frame's matrix
        // level goes in the plane's segment slot.
        xd.plane[p].seg_iqmatrix[0][qm_tx_size] =
            k.qm_level >= 0 ? av2_iqmatrix(&cm->quant_params, k.qm_level, k.plane, tx) : nullptr;
        std::ranges::fill(dqcoeff, 0);
        avm_reader r{};
        CHECK(avm_reader_init(&r, bytes.data(), bytes.size()) == 0);
        r.allow_update_cdf = 1;
        TXB_CTX ctx{};
        get_txb_ctx(
            static_cast<BLOCK_SIZE>(k.plane_bsize),
            tx,
            k.plane,
            reinterpret_cast<char const*>(k.above.data()),
            reinterpret_cast<char const*>(k.left.data()),
            &ctx,
            0
        );
        uint8_t const rest = av2_read_sig_txtype(cm.get(), dcb.get(), &r, 0, 0, k.plane, &ctx, tx);
        tx_type_map[0] = k.map_type;
        if (rest != 0) {
            static_cast<void>(
                av2_read_coeffs_txb(cm.get(), dcb.get(), &r, 0, 0, k.plane, &ctx, tx)
            );
        }
        std::vector<Coeff> out(static_cast<size_t>(k.count()));
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = dqcoeff[i];
        }
        return out;
    }
};

// Coefficient shapes.
enum class Shape : uint8_t {
    Decaying,
    Sparse,
    Boundary,
    Large,
    Extreme,
};

void fill(Rng& rng, Case& k, Shape const shape) {
    int const n = k.count();
    k.coeff.assign(static_cast<size_t>(n), 0);
    auto const scan = scan_order(k.size, k.type).scan;
    int const limit = (1 << (bit_count(k.depth) + 8)) - 1;
    auto const put = [&](int const c, double const level) {
        int const pos = scan[static_cast<size_t>(c)];
        auto magnitude = static_cast<int64_t>(std::llround(level * k.step_at(pos)));
        magnitude = std::min<int64_t>(magnitude, limit);
        k.coeff[static_cast<size_t>(pos)] = static_cast<Coeff>(coin(rng) ? -magnitude : magnitude);
    };
    switch (shape) {
    case Shape::Decaying: {
        int const end = 1 + below(rng, n);
        double const top = 0.5 + (uniform(rng) * 12.0);
        for (int c = 0; c < end; ++c) {
            double const decay = 1.0 - (static_cast<double>(c) / end);
            if (!coin(rng, 30)) {
                put(c, top * decay * decay * uniform(rng) * 1.6);
            }
        }
        break;
    }
    case Shape::Sparse:
        for (int i = 1 + below(rng, 6); i > 0; --i) {
            put(below(rng, n), 0.3 + (uniform(rng) * 4.0));
        }
        break;
    case Shape::Boundary:
        for (int c = 0, end = 1 + below(rng, std::min(n, 64)); c < end; ++c) {
            put(c, below(rng, 6) + (below(rng, 4) * 0.25) + 0.5 + ((uniform(rng) - 0.5) * 0.02));
        }
        break;
    case Shape::Large:
        for (int c = 0, end = 1 + below(rng, std::min(n, 48)); c < end; ++c) {
            put(c, 10.0 + (uniform(rng) * 400.0));
        }
        break;
    case Shape::Extreme:
        for (int c = 0, end = 1 + below(rng, n); c < end; ++c) {
            int const pos = scan[static_cast<size_t>(c)];
            k.coeff[static_cast<size_t>(pos)] = coin(rng) ? -limit : limit;
        }
        break;
    }
}

Case random_case(
    Rng& rng,
    AvmDecoder& avm,
    BitDepth const depth,
    TxSize const size,
    int const qindex,
    Tools const tools,
    bool const qm
) {
    Case k;
    k.size = size;
    k.depth = depth;
    k.qindex = qindex;
    k.tools = tools;
    // TCQ and parity hiding are luma tools; chroma blocks test the plain search.
    k.plane = tools == Tools::None && coin(rng, 50) ? 1 + below(rng, 2) : 0;
    k.is_inter = coin(rng, 30);
    k.map_type = static_cast<TX_TYPE>(coin(rng, 40) ? DCT_DCT : below(rng, TX_TYPES));
    k.uv_mode = non_directional_uv_modes[static_cast<size_t>(below(rng, 5))];
    k.plane_bsize = static_cast<BlockSize>(below(rng, static_cast<int>(block_size_count)));
    for (auto& v : k.above) {
        v = static_cast<uint8_t>(below(rng, 8) | (below(rng, 3) << 3));
    }
    for (auto& v : k.left) {
        v = static_cast<uint8_t>(below(rng, 8) | (below(rng, 3) << 3));
    }
    k.type = avm.derive_tx_type(k);
    k.qm_level = qm ? below(rng, qm_data_level_count) : -1;
    k.quantizer = build_quantizer(qindex, depth, {}).planes[static_cast<size_t>(k.plane)];
    if (k.uses_matrix()) {
        TxSize const coded = coded_tx_size(size);
        k.forward = qm_set().qmatrix(k.qm_level, k.plane, coded);
        k.inverse = qm_set().iqmatrix(k.qm_level, k.plane, coded);
    }
    if (coin(rng, 30)) {
        k.uniform_rounding = static_cast<uint8_t>(40 + below(rng, 100));
    }
    if (coin(rng, 15)) {
        k.rounding.resize(static_cast<size_t>(k.count()));
        for (auto& r : k.rounding) {
            r = static_cast<uint8_t>(below(rng, 256));
        }
    }
    k.rdmult_scale = coin(rng, 20) ? std::pow(2.0, (uniform(rng) * 8.0) - 4.0) : 1.0;
    int const shape = below(rng, 100);
    fill(
        rng,
        k,
        shape < 50   ? Shape::Decaying
        : shape < 70 ? Shape::Sparse
        : shape < 85 ? Shape::Boundary
        : shape < 95 ? Shape::Large
                     : Shape::Extreme
    );
    k.ctx = coeff_rate_context(rate_tables(qindex), k.syntax(k.coeff));
    k.rdmult = std::clamp<int64_t>(
        static_cast<int64_t>(
            static_cast<double>(avm_rdmult(qindex, depth, k.plane, k.is_inter)) * k.rdmult_scale
        ),
        0,
        (int64_t{1} << 32) - 1
    );
    return k;
}

struct Coverage {
    std::set<std::tuple<int, int, int>> size_tools_qm; // decoded blocks with non-zero levels
    std::set<int> classes;
    int tcq = 0;
    int hidden = 0; // parity hiding in effect (at least 4 non-zero levels after the DC)
    int matrix = 0;
    int ten_bit = 0;
    int clamped = 0; // a dequantised value at the decoder's clamp
    int searches = 0;
    int search_returned = 0;
};

// Writes `levels` with our writer, decodes with AVM and compares with `dqcoeff`.
void check_decode(
    AvmDecoder& avm,
    Case const& k,
    std::span<Coeff const> levels,
    std::span<Coeff const> dqcoeff,
    Coverage& cov
) {
    CoeffBlock const syntax = k.syntax(levels);
    CHECK(is_codable(syntax));
    auto fc = std::make_unique<FrameContext>();
    init_coeff_cdfs(*fc, k.qindex);
    init_non_coeff_cdfs(*fc, false);
    auto avm_fc = std::make_unique<FRAME_CONTEXT>();
    std::memcpy(avm_fc.get(), fc.get(), sizeof(FrameContext));
    RangeEncoder enc;
    static_cast<void>(write_coefficients(enc, *fc, syntax, [](int) {}));
    std::vector<uint8_t> const bytes = enc.finish();
    std::vector<Coeff> const decoded = avm.decode(k, bytes, *avm_fc);
    CHECK(std::ranges::equal(decoded, dqcoeff));

    auto const scan = k.ctx.scan.scan;
    int const eob = non_zero_range(levels, scan).end;
    if (eob == 0) {
        return;
    }
    int num_nz = 0;
    for (int c = 1; c < eob; ++c) {
        num_nz += static_cast<int>(levels[static_cast<size_t>(scan[static_cast<size_t>(c)])] != 0);
    }
    bool const hidden =
        k.tools == Tools::ParityHiding && k.plane == 0 && k.type != TxType::Idtx && num_nz >= 4;
    cov.size_tools_qm.emplace(
        static_cast<int>(k.size),
        static_cast<int>(k.tools),
        static_cast<int>(k.uses_matrix())
    );
    cov.classes.insert(static_cast<int>(tx_class(k.type)));
    cov.tcq += static_cast<int>(k.ctx.use_tcq);
    cov.hidden += static_cast<int>(hidden);
    cov.matrix += static_cast<int>(k.uses_matrix());
    cov.ten_bit += static_cast<int>(k.depth == BitDepth::Ten);
    int32_t const clamp_high = (1 << (7 + bit_count(k.depth))) - 1;
    cov.clamped += static_cast<int>(std::ranges::any_of(dqcoeff, [&](Coeff const v) {
        return v == clamp_high || v == -clamp_high - 1;
    }));
}

void check_all(AvmDecoder& avm, Coverage& cov) {
    Rng rng(20261209);
    auto const work_owner = std::make_unique<RdoqWorkspace>();
    RdoqWorkspace& work = *work_owner;
    std::array<RdoqOptions, 3> const options{
        RdoqOptions{},
        RdoqOptions{
            .candidates = 2,
            .search_positions = 8,
            .exact_tcq_contexts = false,
            .parity_candidates = 1,
            .refine_positions = 1024
        },
        RdoqOptions{
            .candidates = 1,
            .search_positions = 0,
            .exact_tcq_contexts = true,
            .parity_candidates = 16,
            .refine_positions = 0
        },
    };
    std::array<int, 4> const qindices{40, 120, 170, 240};
    std::vector<Coeff> q(rdoq_max_coeffs);
    std::vector<Coeff> dq(rdoq_max_coeffs);
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        for (size_t s = 0; s < tx_size_count; ++s) {
            for (int const base : qindices) {
                for (Tools const tools : {Tools::None, Tools::ParityHiding, Tools::Tcq}) {
                    for (bool const qm : {false, true}) {
                        for (int i = 0; i < 4; ++i) {
                            int const qindex =
                                std::clamp(base + below(rng, 40) - 20, 1, max_qindex(depth));
                            Case const k = random_case(
                                rng,
                                avm,
                                depth,
                                static_cast<TxSize>(s),
                                qindex,
                                tools,
                                qm
                            );
                            auto const n = static_cast<size_t>(k.count());
                            QuantOutput const out{
                                .qcoeff = std::span{q}.first(n),
                                .dqcoeff = std::span{dq}.first(n)
                            };
                            static_cast<void>(round_levels(k.block(), out));
                            // Plain rounding may give levels the syntax cannot carry (see
                            // rdoq.hpp).
                            if (rdoq_codable(k.block(), out.qcoeff)) {
                                check_decode(avm, k, out.qcoeff, out.dqcoeff, cov);
                            }
                            RdoqOptions const& o = options[static_cast<size_t>(i) % options.size()];
                            RdoqResult const r = k.ctx.use_tcq
                                                     ? tcq_quantize(k.block(), o, work, out)
                                                     : rdoq_quantize(k.block(), o, work, out);
                            check_decode(avm, k, out.qcoeff, out.dqcoeff, cov);
                            ++cov.searches;
                            cov.search_returned +=
                                static_cast<int>(r.choice == RdoqChoice::Search && r.eob > 0);
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    // The reader calls the range decoder through rtcd; pin it to C.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    avm_dsp_rtcd();
    auto avm = std::make_unique<AvmDecoder>();
    Coverage cov;
    check_all(*avm, cov);

    // Coverage: every size with each tool, matrices on and off (TCQ and parity hiding exist
    // for luma; a size whose 2D types AVM never derives has no matrix there, see below).
    int with_matrix = 0;
    for (size_t s = 0; s < tx_size_count; ++s) {
        for (int t = 0; t < 3; ++t) {
            CHECK(cov.size_tools_qm.contains({static_cast<int>(s), t, 0}));
            with_matrix +=
                static_cast<int>(cov.size_tools_qm.contains({static_cast<int>(s), t, 1}));
        }
    }
    CHECK(with_matrix == static_cast<int>(tx_size_count) * 3);
    CHECK(cov.classes.size() == 3);
    CHECK(
        cov.tcq > 1000 && cov.hidden > 300 && cov.matrix > 1000 && cov.ten_bit > 1000
        && cov.clamped > 10
    );
    CHECK(cov.search_returned > cov.searches / 2);
    std::println(
        "decoded {} searches (search result returned {}), tcq {}, hidden parity {}, matrices {}, "
        "10-bit {}, at the decoder clamp {}, size/tool/matrix combinations {}",
        cov.searches,
        cov.search_returned,
        cov.tcq,
        cov.hidden,
        cov.matrix,
        cov.ten_bit,
        cov.clamped,
        cov.size_tools_qm.size()
    );
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
