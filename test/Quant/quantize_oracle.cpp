#include "Common/sample.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/scan.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "Quant/quantizer.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/idct.h"
#include "av2/common/quant_common.h"
#include "av2/common/scan.h"
#include "av2/encoder/av2_quantize.h"
#include "avm_dsp/avm_dsp_common.h"
#include "avm_dsp/quantize.h"

// No public header declares these; both are `T` symbols of libavm.a.
void av2_highbd_quantize_fp_c(
    tran_low_t const* coeff_ptr,
    intptr_t count,
    int32_t const* zbin_ptr,
    int32_t const* round_ptr,
    int32_t const* quant_ptr,
    int32_t const* quant_shift_ptr,
    tran_low_t* qcoeff_ptr,
    tran_low_t* dqcoeff_ptr,
    int32_t const* dequant_ptr,
    uint16_t* eob_ptr,
    int16_t const* scan,
    int16_t const* iscan,
    int log_scale
);
}

namespace {

using nyav2::BitDepth;
using nyav2::PlaneQuantizer;
using nyav2::QmSet;
using nyav2::QmVal;
using nyav2::QuantDeltas;
using nyav2::QuantMatrices;
using nyav2::TxSize;
using nyav2::TxType;

constexpr std::array<BitDepth, 3> bit_depths = {
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

avm_bit_depth_t to_avm(BitDepth depth) {
    return static_cast<avm_bit_depth_t>(nyav2::bit_count(depth));
}

int random_int(std::mt19937& rng, int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

QuantDeltas random_deltas(std::mt19937& rng) {
    constexpr int range = 64;
    QuantDeltas deltas;
    deltas.y_dc = random_int(rng, -range, range);
    deltas.u_dc = random_int(rng, -range, range);
    deltas.u_ac = random_int(rng, -range, range);
    deltas.v_dc = random_int(rng, -range, range);
    deltas.v_ac = random_int(rng, -range, range);
    deltas.base_y_dc = random_int(rng, -range, range);
    deltas.base_uv_dc = random_int(rng, -range, range);
    deltas.base_uv_ac = random_int(rng, -range, range);
    return deltas;
}

// --- Quantizer tables ---------------------------------------------------------------------

// The arrays of one plane and one qindex in AVM's QUANTS and Dequants.
struct AvmPlane {
    int32_t const* quant;
    int32_t const* quant_shift;
    int32_t const* zbin;
    int32_t const* round;
    int32_t const* quant_fp;
    int32_t const* round_fp;
    int32_t const* dequant;
};

AvmPlane avm_plane(QUANTS const& q, Dequants const& d, size_t plane, int qindex) {
    switch (plane) {
    case 0:
        return {
            q.y_quant[qindex],
            q.y_quant_shift[qindex],
            q.y_zbin[qindex],
            q.y_round[qindex],
            q.y_quant_fp[qindex],
            q.y_round_fp[qindex],
            d.y_dequant_QTX[qindex],
        };
    case 1:
        return {
            q.u_quant[qindex],
            q.u_quant_shift[qindex],
            q.u_zbin[qindex],
            q.u_round[qindex],
            q.u_quant_fp[qindex],
            q.u_round_fp[qindex],
            d.u_dequant_QTX[qindex],
        };
    default:
        return {
            q.v_quant[qindex],
            q.v_quant_shift[qindex],
            q.v_zbin[qindex],
            q.v_round[qindex],
            q.v_quant_fp[qindex],
            q.v_round_fp[qindex],
            d.v_dequant_QTX[qindex],
        };
    }
}

void check_deltas(BitDepth depth, QuantDeltas const& deltas) {
    auto quants = std::make_unique<QUANTS>();
    auto dequants = std::make_unique<Dequants>();
    av2_build_quantizer(
        to_avm(depth),
        deltas.y_dc,
        deltas.u_dc,
        deltas.u_ac,
        deltas.v_dc,
        deltas.v_ac,
        deltas.base_y_dc,
        deltas.base_uv_dc,
        deltas.base_uv_ac,
        quants.get(),
        dequants.get()
    );
    for (int qindex = nyav2::min_qindex; qindex <= nyav2::max_qindex(depth); ++qindex) {
        nyav2::QuantizerTables const ours = nyav2::build_quantizer(qindex, depth, deltas);
        for (size_t plane = 0; plane < 3; ++plane) {
            AvmPlane const theirs = avm_plane(*quants, *dequants, plane, qindex);
            PlaneQuantizer const& mine = ours.planes[plane];
            for (size_t band = 0; band < 2; ++band) {
                CHECK(mine.quant[band] == theirs.quant[band]);
                CHECK(mine.quant_shift[band] == theirs.quant_shift[band]);
                CHECK(mine.zbin[band] == theirs.zbin[band]);
                CHECK(mine.round[band] == theirs.round[band]);
                CHECK(mine.quant_fp[band] == theirs.quant_fp[band]);
                CHECK(mine.round_fp[band] == theirs.round_fp[band]);
                CHECK(mine.dequant[band] == theirs.dequant[band]);
            }
        }
    }
}

void check_tables(std::mt19937& rng) {
    QuantDeltas extreme;
    extreme.y_dc = extreme.u_dc = extreme.u_ac = extreme.v_dc = extreme.v_ac = 64;
    extreme.base_y_dc = extreme.base_uv_dc = extreme.base_uv_ac = 64;
    QuantDeltas negative;
    negative.y_dc = negative.u_dc = negative.u_ac = negative.v_dc = negative.v_ac = -64;
    negative.base_y_dc = negative.base_uv_dc = negative.base_uv_ac = -64;

    for (BitDepth const depth : bit_depths) {
        check_deltas(depth, QuantDeltas{});
        check_deltas(depth, extreme);
        check_deltas(depth, negative);
        for (int round = 0; round < 40; ++round) {
            check_deltas(depth, random_deltas(rng));
        }
    }
}

void check_quantizer_ids() {
    for (BitDepth const depth : bit_depths) {
        for (int quantizer = 0; quantizer < nyav2::quantizer_count; ++quantizer) {
            CHECK(
                nyav2::quantizer_to_qindex(quantizer, depth)
                == av2_quantizer_to_qindex(quantizer, to_avm(depth))
            );
        }
        // Past the range at both ends too: the search falls back to 63.
        for (int qindex = -4; qindex <= nyav2::max_qindex(depth) + 8; ++qindex) {
            CHECK(
                nyav2::qindex_to_quantizer(qindex, depth)
                == av2_qindex_to_quantizer(qindex, to_avm(depth))
            );
        }
    }
}

// --- Quantization kernels -----------------------------------------------------------------

constexpr int coefficient_modes = 8;

// A coefficient block that exercises one regime of the kernels.
std::vector<int32_t> make_coefficients(
    std::mt19937& rng,
    int mode,
    size_t count,
    PlaneQuantizer const& quantizer,
    int log_scale,
    BitDepth depth,
    QuantMatrices const& matrices,
    std::span<int16_t const> scan
) {
    int32_t const limit = 1 << (7 + nyav2::bit_count(depth));
    std::vector<int32_t> coeff(count, 0);
    auto unit = [&](size_t position) {
        int32_t const dequant = quantizer.dequant[position != 0 ? 1 : 0];
        return std::max<int32_t>(1, dequant >> (nyav2::quant_table_bits + log_scale));
    };
    auto signed_value = [&](int32_t magnitude) {
        magnitude = std::min(magnitude, limit);
        return random_int(rng, 0, 1) != 0 ? -magnitude : magnitude;
    };
    for (size_t position = 0; position < count; ++position) {
        size_t const band = position != 0 ? 1 : 0;
        int32_t const step = unit(position);
        int const weight = matrices.forward.empty() ? 32 : matrices.forward[position];
        switch (mode) {
        case 0: // dense, a few steps wide
            coeff[position] = signed_value(random_int(rng, 0, 6 * step));
            break;
        case 1: // sparse
            if (random_int(rng, 0, 9) == 0) {
                coeff[position] = signed_value(random_int(rng, 0, 3 * step));
            }
            break;
        case 2: { // on the zero-bin edge of the b quantizers
            int const zbin = (quantizer.zbin[band] + ((1 << log_scale) >> 1)) >> log_scale;
            coeff[position] = signed_value((zbin * 32 / weight) + random_int(rng, -2, 2));
            break;
        }
        case 3: { // on the dead-zone edge of the fp quantizer
            int64_t const edge = (int64_t{quantizer.dequant[band]} << (5 - (1 + log_scale)))
                                 / (int64_t{weight} << 3);
            coeff[position] = signed_value(static_cast<int32_t>(edge) + random_int(rng, -2, 2));
            break;
        }
        case 4: // the extremes of the coefficient range
            coeff[position] = signed_value(
                random_int(rng, 0, 3) == 0 ? limit - random_int(rng, 0, 1)
                                           : random_int(rng, 0, step)
            );
            break;
        case 5: // a few large levels early in scan order, small ones after
            coeff[position] = signed_value(random_int(rng, 0, 2 * step));
            break;
        default: { // on the edges the adaptive quantizer tests (EOB_FACTOR, and with the skip
                   // adjust)
            int const zbin = (quantizer.zbin[band] + ((1 << log_scale) >> 1)) >> log_scale;
            int const factor = random_int(rng, 0, 1) != 0 ? 325 : 525;
            int const add = (quantizer.dequant[band] * factor + 512) >> 10;
            int const edge = ((zbin * 32) + add) / weight;
            coeff[position] = mode == 6 ? 0 : signed_value(edge + random_int(rng, -2, 2));
            break;
        }
        }
    }
    if (mode == 6 && !scan.empty()) {
        // A single level on the edge, at a random place in scan order.
        size_t const position = static_cast<size_t>(
            scan[static_cast<size_t>(random_int(rng, 0, static_cast<int>(scan.size()) - 1))]
        );
        size_t const band = position != 0 ? 1 : 0;
        int const zbin = (quantizer.zbin[band] + ((1 << log_scale) >> 1)) >> log_scale;
        int const factor = random_int(rng, 0, 1) != 0 ? 325 : 525;
        int const add = (quantizer.dequant[band] * factor + 512) >> 10;
        int const weight = matrices.forward.empty() ? 32 : matrices.forward[position];
        coeff[position] = signed_value((((zbin * 32) + add) / weight) + random_int(rng, -2, 2));
    }
    if (mode == 5) {
        for (size_t i = 0; i < std::min<size_t>(4, scan.size()); ++i) {
            size_t const position = static_cast<size_t>(scan[i]);
            int32_t const step = unit(position);
            coeff[position] = signed_value(random_int(rng, step, 40 * step));
        }
    }
    return coeff;
}

// AVM reads four SIMD lanes at least, so its tables hold eight entries.
struct AvmTables {
    alignas(32) std::array<int32_t, 8> zbin{};
    alignas(32) std::array<int32_t, 8> round{};
    alignas(32) std::array<int32_t, 8> quant{};
    alignas(32) std::array<int32_t, 8> quant_shift{};
    alignas(32) std::array<int32_t, 8> quant_fp{};
    alignas(32) std::array<int32_t, 8> round_fp{};
    alignas(32) std::array<int32_t, 8> dequant{};

    explicit AvmTables(PlaneQuantizer const& q) {
        auto fill = [](std::array<int32_t, 8>& out, std::array<int32_t, 2> const& in) {
            out.fill(in[1]);
            out[0] = in[0];
        };
        fill(zbin, q.zbin);
        fill(round, q.round);
        fill(quant, q.quant);
        fill(quant_shift, q.quant_shift);
        fill(quant_fp, q.quant_fp);
        fill(round_fp, q.round_fp);
        fill(dequant, q.dequant);
    }
};

struct Outputs {
    std::vector<int32_t> qcoeff;
    std::vector<int32_t> dqcoeff;
    uint16_t eob = 0;

    // Garbage that a kernel has to overwrite.
    explicit Outputs(size_t count, int32_t fill)
        : qcoeff(count, fill)
        , dqcoeff(count, fill) {}

    nyav2::QuantOutput view() {
        return {qcoeff, dqcoeff};
    }

    bool operator==(Outputs const&) const = default;
};

void report(char const* kernel, TxSize size, TxType type, int trial, bool matrices) {
    std::println(
        stderr,
        "{} differs: size {} type {} trial {} matrices {}",
        kernel,
        nyav2::to_index(size),
        nyav2::to_index(type),
        trial,
        matrices
    );
}

struct Block {
    TxSize size;
    TxType type;
    int trial;
    nyav2::QuantParams params;
    std::span<int16_t const> scan;
    std::span<int16_t const> iscan;
    std::span<int32_t const> coeff;
};

// The matrices as AVM's pointers: null when there is none.
QmVal const* avm_matrix(std::span<QmVal const> matrix) {
    return matrix.empty() ? nullptr : matrix.data();
}

void check_kernels(Block const& block) {
    size_t const count = block.scan.size();
    AvmTables const tables(block.params.quantizer);
    bool const with_matrices = !block.params.matrices.forward.empty();
    auto const intptr_count = static_cast<intptr_t>(count);

    {
        Outputs ours(count, 0x1234);
        Outputs theirs(count, 0x4321);
        ours.eob = nyav2::quantize_fp(block.coeff, block.params, block.scan, ours.view());
        if (with_matrices) {
            auto plane = std::make_unique<MACROBLOCK_PLANE>();
            plane->quant_fp_QTX = tables.quant_fp.data();
            plane->round_fp_QTX = tables.round_fp.data();
            plane->quant_shift_QTX = tables.quant_shift.data();
            plane->zbin_QTX = tables.zbin.data();
            plane->dequant_QTX = tables.dequant.data();
            SCAN_ORDER const order = {block.scan.data(), block.iscan.data()};
            QUANT_PARAM param = {};
            param.log_scale = block.params.log_scale;
            param.qmatrix = avm_matrix(block.params.matrices.forward);
            param.iqmatrix = avm_matrix(block.params.matrices.inverse);
            av2_highbd_quantize_fp_facade(
                block.coeff.data(),
                intptr_count,
                plane.get(),
                theirs.qcoeff.data(),
                theirs.dqcoeff.data(),
                &theirs.eob,
                &order,
                &param
            );
        } else {
            av2_highbd_quantize_fp_c(
                block.coeff.data(),
                intptr_count,
                tables.zbin.data(),
                tables.round_fp.data(),
                tables.quant_fp.data(),
                tables.quant_shift.data(),
                theirs.qcoeff.data(),
                theirs.dqcoeff.data(),
                tables.dequant.data(),
                &theirs.eob,
                block.scan.data(),
                block.iscan.data(),
                block.params.log_scale
            );
        }
        CHECK(ours == theirs);
        if (!(ours == theirs)) {
            report("fp", block.size, block.type, block.trial, with_matrices);
        }
    }

    {
        Outputs ours(count, 0x1234);
        Outputs theirs(count, 0x4321);
        ours.eob = nyav2::quantize_b(block.coeff, block.params, block.scan, ours.view());
        avm_highbd_quantize_b_helper_c(
            block.coeff.data(),
            intptr_count,
            tables.zbin.data(),
            tables.round.data(),
            tables.quant.data(),
            tables.quant_shift.data(),
            theirs.qcoeff.data(),
            theirs.dqcoeff.data(),
            tables.dequant.data(),
            &theirs.eob,
            block.scan.data(),
            block.iscan.data(),
            avm_matrix(block.params.matrices.forward),
            avm_matrix(block.params.matrices.inverse),
            block.params.log_scale
        );
        CHECK(ours == theirs);
        if (!(ours == theirs)) {
            report("b", block.size, block.type, block.trial, with_matrices);
        }
    }

    {
        Outputs ours(count, 0x1234);
        Outputs theirs(count, 0x4321);
        ours.eob = nyav2::quantize_b_adaptive(block.coeff, block.params, block.scan, ours.view());
        avm_highbd_quantize_b_adaptive_helper_c(
            block.coeff.data(),
            intptr_count,
            tables.zbin.data(),
            tables.round.data(),
            tables.quant.data(),
            tables.quant_shift.data(),
            theirs.qcoeff.data(),
            theirs.dqcoeff.data(),
            tables.dequant.data(),
            &theirs.eob,
            block.scan.data(),
            block.iscan.data(),
            avm_matrix(block.params.matrices.forward),
            avm_matrix(block.params.matrices.inverse),
            block.params.log_scale
        );
        CHECK(ours == theirs);
        if (!(ours == theirs)) {
            report("b_adaptive", block.size, block.type, block.trial, with_matrices);
        }
    }

    {
        Outputs ours(count, 0x1234);
        Outputs theirs(count, 0x4321);
        ours.eob = nyav2::quantize_dc(block.coeff, block.params, ours.view());
        auto plane = std::make_unique<MACROBLOCK_PLANE>();
        plane->quant_fp_QTX = tables.quant_fp.data();
        plane->round_QTX = tables.round.data();
        plane->dequant_QTX = tables.dequant.data();
        SCAN_ORDER const order = {block.scan.data(), block.iscan.data()};
        QUANT_PARAM param = {};
        param.log_scale = block.params.log_scale;
        param.qmatrix = avm_matrix(block.params.matrices.forward);
        param.iqmatrix = avm_matrix(block.params.matrices.inverse);
        av2_highbd_quantize_dc_facade(
            block.coeff.data(),
            intptr_count,
            plane.get(),
            theirs.qcoeff.data(),
            theirs.dqcoeff.data(),
            &theirs.eob,
            &order,
            &param
        );
        CHECK(ours == theirs);
        if (!(ours == theirs)) {
            report("dc", block.size, block.type, block.trial, with_matrices);
        }
    }
}

void check_all_sizes(std::mt19937& rng) {
    QmSet const qm_set = QmSet::init(3);
    constexpr std::array<TxType, 4> types = {
        TxType::DctDct,
        TxType::Idtx,
        TxType::VDct,
        TxType::HAdst,
    };
    constexpr int trials = 48;
    for (size_t size_index = 0; size_index < nyav2::tx_size_count; ++size_index) {
        TxSize const size{static_cast<uint8_t>(size_index)};
        int const log_scale = nyav2::quant_log_scale(size);
        CHECK(log_scale == av2_get_tx_scale(static_cast<TX_SIZE>(size_index)));
        for (TxType const type : types) {
            nyav2::ScanOrder const order = nyav2::scan_order(size, type);
            size_t const count = order.scan.size();
            for (int trial = 0; trial < trials; ++trial) {
                BitDepth const depth = bit_depths[static_cast<size_t>(random_int(rng, 0, 2))];
                int const qindex = random_int(rng, 0, nyav2::max_qindex(depth));
                size_t const plane = static_cast<size_t>(random_int(rng, 0, 2));
                QuantDeltas const deltas = random_deltas(rng);
                PlaneQuantizer const quantizer =
                    nyav2::build_quantizer(qindex, depth, deltas).planes[plane];

                // Half of the blocks use a matrix of the coded size, every level in turn.
                QuantMatrices matrices;
                if ((trial % 2) == 1) {
                    int const level = random_int(rng, 0, nyav2::qm_data_level_count - 1);
                    TxSize const coded = nyav2::coded_tx_size(size);
                    matrices.forward = qm_set.qmatrix(level, static_cast<int>(plane), coded);
                    matrices.inverse = qm_set.iqmatrix(level, static_cast<int>(plane), coded);
                }
                std::vector<int32_t> const coeff = make_coefficients(
                    rng,
                    trial % coefficient_modes,
                    count,
                    quantizer,
                    log_scale,
                    depth,
                    matrices,
                    order.scan
                );
                check_kernels({
                    .size = size,
                    .type = type,
                    .trial = trial,
                    .params = {quantizer, log_scale, matrices},
                    .scan = order.scan,
                    .iscan = order.iscan,
                    .coeff = coeff,
                });
            }
        }
    }
}

// --- Dequantization -----------------------------------------------------------------------
// No AVM function does this on its own: the decoder expands it inline in
// av2_read_coeffs_txb (decodetxb.c). The first reference below restates that code, the second
// follows spec 7.14.4 literally.

// decodetxb.c: get_dqv.
int avm_get_dqv(int32_t const* dequant, int coeff_idx, QmVal const* iqmatrix) {
    int dqv = dequant[coeff_idx != 0 ? 1 : 0];
    if (iqmatrix != nullptr) {
        dqv = ((iqmatrix[coeff_idx] * dqv) + (1 << (AVM_QM_BITS - 1))) >> AVM_QM_BITS;
    }
    return dqv;
}

// decodetxb.c: the dq_coeff computation, for a level that is already non-negative.
int32_t avm_dequantize(int32_t level, bool negative, int dqv, int shift, int bd) {
    int32_t const max_value = (1 << (7 + bd)) - 1;
    int32_t const min_value = -(1 << (7 + bd));
    int64_t const dq_coeff_hp = static_cast<int64_t>(level) * dqv & 0xffffff;
    auto dq_coeff = static_cast<tran_low_t>(
        (dq_coeff_hp + ((int64_t{1} << QUANT_TABLE_BITS) >> 1)) >> QUANT_TABLE_BITS
    );
    dq_coeff = dq_coeff >> shift;
    if (negative) {
        dq_coeff = -dq_coeff;
    }
    return std::clamp(dq_coeff, min_value, max_value);
}

int64_t round2(int64_t value, int n) {
    return (value + ((int64_t{1} << n) >> 1)) >> n;
}

// Spec 7.14.4, steps 1 to 8, for one coefficient. `m` is 0 without a matrix.
int32_t spec_dequantize(int32_t qc, int32_t q, int m, int shift, BitDepth depth) {
    int64_t const q2 = m != 0 ? round2(int64_t{q} * m, 5) : q;
    int64_t const sign = qc < 0 ? -1 : 1;
    int64_t const dq_high = int64_t{std::abs(qc)} * q2;
    int64_t const dq = round2(dq_high & 0xFFFFFF, QUANT_TABLE_BITS);
    int64_t const dq2 = sign * (dq / (int64_t{1} << shift));
    int64_t const limit = int64_t{1} << (7 + nyav2::bit_count(depth));
    return static_cast<int32_t>(std::clamp(dq2, -limit, limit - 1));
}

int32_t random_level(std::mt19937& rng) {
    int32_t magnitude = 0;
    switch (random_int(rng, 0, 4)) {
    case 0:
        magnitude = random_int(rng, 0, 3);
        break;
    case 1:
        magnitude = random_int(rng, 0, 255);
        break;
    case 2:
        magnitude = random_int(rng, 0, nyav2::max_level);
        break;
    case 3:
        magnitude = nyav2::max_level - random_int(rng, 0, 2);
        break;
    default:
        magnitude = random_int(rng, 0, 20000);
        break;
    }
    return random_int(rng, 0, 1) != 0 ? -magnitude : magnitude;
}

void check_dequantization(std::mt19937& rng) {
    QmSet const qm_set = QmSet::init(3);
    for (int round = 0; round < 200000; ++round) {
        BitDepth const depth = bit_depths[static_cast<size_t>(random_int(rng, 0, 2))];
        int const qindex = random_int(rng, 0, nyav2::max_qindex(depth));
        size_t const plane = static_cast<size_t>(random_int(rng, 0, 2));
        PlaneQuantizer const quantizer =
            nyav2::build_quantizer(qindex, depth, random_deltas(rng)).planes[plane];
        int const shift = random_int(rng, 0, 3);
        int32_t const level = random_level(rng);
        int const step = quantizer.dequant[static_cast<size_t>(random_int(rng, 0, 1))];

        int32_t const ours = nyav2::dequantize_coefficient(level, step, shift, depth);
        CHECK(
            ours
            == avm_dequantize(std::abs(level), level < 0, step, shift, nyav2::bit_count(depth))
        );
        CHECK(ours == spec_dequantize(level, step, 0, shift, depth));
    }

    // Whole blocks, every transform size, with and without the inverse matrix.
    for (size_t size_index = 0; size_index < nyav2::tx_size_count; ++size_index) {
        TxSize const size{static_cast<uint8_t>(size_index)};
        TxSize const coded = nyav2::coded_tx_size(size);
        size_t const width = static_cast<size_t>(nyav2::coded_tx_width(size));
        size_t const count = width * static_cast<size_t>(nyav2::coded_tx_height(size));
        for (int trial = 0; trial < 40; ++trial) {
            BitDepth const depth = bit_depths[static_cast<size_t>(random_int(rng, 0, 2))];
            int const qindex = random_int(rng, 0, nyav2::max_qindex(depth));
            size_t const plane = static_cast<size_t>(random_int(rng, 0, 2));
            PlaneQuantizer const quantizer =
                nyav2::build_quantizer(qindex, depth, random_deltas(rng)).planes[plane];
            // Trellis-coded quantization adds one to the shift.
            int const shift = nyav2::quant_log_scale(size) + random_int(rng, 0, 1);

            std::span<QmVal const> inverse;
            if ((trial % 2) == 1) {
                inverse = qm_set.iqmatrix(
                    random_int(rng, 0, nyav2::qm_data_level_count - 1),
                    static_cast<int>(plane),
                    coded
                );
            }
            std::vector<int32_t> levels(count);
            for (int32_t& level : levels) {
                level = random_level(rng);
            }
            std::vector<int32_t> ours(count, -1);
            nyav2::dequantize_block(levels, quantizer.dequant, inverse, shift, depth, ours);

            for (size_t i = 0; i < count; ++i) {
                int const dqv =
                    avm_get_dqv(quantizer.dequant.data(), static_cast<int>(i), avm_matrix(inverse));
                CHECK(
                    ours[i]
                    == avm_dequantize(
                        std::abs(levels[i]),
                        levels[i] < 0,
                        dqv,
                        shift,
                        nyav2::bit_count(depth)
                    )
                );
                // Spec: q is the DC step at (0, 0), the AC step elsewhere, and m is the inverse
                // matrix entry at row i / width and column i % width of the coded size.
                int32_t const q = quantizer.dequant[i == 0 ? 0 : 1];
                int const m = inverse.empty() ? 0 : inverse[i];
                CHECK(ours[i] == spec_dequantize(levels[i], q, m, shift, depth));
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260609);
    check_tables(rng);
    check_quantizer_ids();
    check_all_sizes(rng);
    check_dequantization(rng);
    return check_result();
}
