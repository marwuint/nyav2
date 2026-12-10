// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/av2_quantize.c, av2/encoder/av2_quantize.h,
// avm_dsp/quantize.c, av2/decoder/decodetxb.c

#pragma once

#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace nyav2 {

// Fractional bits of every quantizer step (AVM QUANT_TABLE_BITS, spec QUANT_TABLE_BITS).
// Fractional bits of a quantization matrix weight (AVM AVM_QM_BITS).
inline constexpr int qm_weight_bits = 5;
// Weight of a position that has no quantization matrix.
inline constexpr int qm_unit_weight = 32; // 1 << qm_weight_bits
// Extra fractional bits of the fp quantizer reciprocal (AVM QUANT_FP_BITS).
inline constexpr int quant_fp_bits = 4;
// Number of quantizer ids (AVM av2_quantizer_to_qindex takes 0 to 63).
inline constexpr int quantizer_count = 64;

// The quantizer deltas of one frame (AVM CommonQuantParams and the sequence header).
struct QuantDeltas {
    int y_dc = 0;
    int u_dc = 0;
    int u_ac = 0;
    int v_dc = 0;
    int v_ac = 0;
    int base_y_dc = 0;
    int base_uv_dc = 0;
    int base_uv_ac = 0;
};

// Quantizer values of one plane at one qindex. Index 0 applies to the DC coefficient and
// index 1 to every AC coefficient. AVM keeps the AC value in 2 to 7 as well, to fill a SIMD
// register; those copies are not stored here.
struct PlaneQuantizer {
    std::array<int32_t, 2> zbin{};
    std::array<int32_t, 2> round{};
    std::array<int32_t, 2> quant{};
    std::array<int32_t, 2> quant_shift{};
    std::array<int32_t, 2> quant_fp{};
    std::array<int32_t, 2> round_fp{};
    // Step size with quant_table_bits fractional bits. The decoder uses only this field.
    std::array<int32_t, 2> dequant{};
};

// Y, U and V.
struct QuantizerTables {
    std::array<PlaneQuantizer, 3> planes;
};

// Quantizer tables of one qindex. AVM: av2_build_quantizer, for one value of q.
// Encoder-only; the decoder needs `dequant` alone, which is AV2 spec 7.14.2.
[[nodiscard]] QuantizerTables build_quantizer(
    int qindex,
    BitDepth depth,
    QuantDeltas const& deltas
) NY_PRE(qindex >= min_qindex && qindex <= max_qindex(depth));

// Quantizer id (0 to 63) to qindex. AVM: av2_quantizer_to_qindex.
[[nodiscard]] int quantizer_to_qindex(int quantizer, BitDepth depth) NY_PRE(
    quantizer >= 0 && quantizer < quantizer_count
);

// The smallest quantizer id whose qindex reaches `qindex`, or 63. AVM: av2_qindex_to_quantizer.
[[nodiscard]] int qindex_to_quantizer(int qindex, BitDepth depth);

// Quantization matrices of one block: the forward weights and their inverse. Both are empty
// (no matrix) or both hold one weight per coded coefficient, in raster order.
struct QuantMatrices {
    std::span<QmVal const> forward;
    std::span<QmVal const> inverse;
};

// What a quantization kernel needs besides the coefficients: the plane's quantizer, the
// transform's `tx_scale` and the matrices (empty for none).
struct QuantParams {
    PlaneQuantizer quantizer;
    int log_scale = 0;
    QuantMatrices matrices;
};

// Quantized levels and their dequantized values. A kernel overwrites all of both.
struct QuantOutput {
    std::span<Coeff> qcoeff;
    std::span<Coeff> dqcoeff;
};

// Quantization kernels. `coeff` and the output hold one value per coded coefficient in raster
// order, and `scan` (Entropy `ScanOrder::scan`) lists those positions in coding order. Each
// kernel returns the end of block: one past the scan index of the last non-zero level, or 0
// when every level is zero. A matrix, when given, holds one weight per coded coefficient.
//
// Fast-path quantizer. AVM: av2_highbd_quantize_fp_c and, with matrices,
// highbd_quantize_fp_helper_c.
[[nodiscard]] uint16_t quantize_fp(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) NY_PRE(coeff.size() == scan.size() && out.qcoeff.size() == scan.size())
    NY_PRE(out.dqcoeff.size() == scan.size() && params.log_scale >= 0 && params.log_scale <= 2)
        NY_PRE(params.matrices.forward.size() == params.matrices.inverse.size())
            NY_PRE(
                params.matrices.forward.empty() || params.matrices.forward.size() == scan.size()
            );

// Quantizer with a zero bin. AVM: avm_highbd_quantize_b_helper_c.
[[nodiscard]] uint16_t quantize_b(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) NY_PRE(coeff.size() == scan.size() && out.qcoeff.size() == scan.size())
    NY_PRE(out.dqcoeff.size() == scan.size() && params.log_scale >= 0 && params.log_scale <= 2)
        NY_PRE(params.matrices.forward.size() == params.matrices.inverse.size())
            NY_PRE(
                params.matrices.forward.empty() || params.matrices.forward.size() == scan.size()
            );

// `quantize_b` that trims trailing coefficients which barely clear the zero bin, and drops a
// lone +-1 level that is the only one left. AVM: avm_highbd_quantize_b_adaptive_helper_c.
[[nodiscard]] uint16_t quantize_b_adaptive(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) NY_PRE(coeff.size() == scan.size() && out.qcoeff.size() == scan.size())
    NY_PRE(out.dqcoeff.size() == scan.size() && params.log_scale >= 0 && params.log_scale <= 2)
        NY_PRE(params.matrices.forward.size() == params.matrices.inverse.size())
            NY_PRE(
                params.matrices.forward.empty() || params.matrices.forward.size() == scan.size()
            );

// Quantizer of the DC coefficient only (position 0); every other level is zero. Rounds with
// `round` and divides with `quant_fp`, as AVM does. AVM: highbd_quantize_dc, reached through
// av2_highbd_quantize_dc_facade.
[[nodiscard]] uint16_t quantize_dc(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    QuantOutput const& out
) NY_PRE(!coeff.empty() && out.qcoeff.size() == coeff.size())
    NY_PRE(out.dqcoeff.size() == coeff.size() && params.log_scale >= 0 && params.log_scale <= 2)
        NY_PRE(params.matrices.forward.size() == params.matrices.inverse.size())
            NY_PRE(
                params.matrices.forward.empty() || params.matrices.forward.size() == coeff.size()
            );

// Largest level magnitude a decoder accepts (it rejects `level >> 20 != 0`).
inline constexpr int32_t max_level = 1048575; // 2^20 - 1

// Step size of one coefficient: `dequant[0]` for the DC position and `dequant[1]` for the rest,
// weighted by the inverse matrix when there is one. AVM: get_dqv. AV2 spec 7.14.4 (`q2`).
// `inverse` is empty or covers `position`.
[[nodiscard]] int32_t dequant_step(
    std::array<int32_t, 2> const& dequant,
    int position,
    std::span<QmVal const> inverse
) NY_PRE(position >= 0 && (inverse.empty() || static_cast<size_t>(position) < inverse.size()));

// Dequantize one level with step `step` (from `dequant_step`) and clamp to the coefficient
// range of `depth`. `shift` is `tx_scale`, plus 1 for a transform coded with
// trellis-coded quantization (whose `level` is then the doubled index). AVM: the dq_coeff
// expression of av2_read_coeffs_txb. AV2 spec 7.14.4 steps 4 to 8.
[[nodiscard]] inline int32_t dequantize_coefficient(
    int32_t const level,
    int32_t const step,
    int const shift,
    BitDepth const depth
) NY_PRE(level >= -max_level && level <= max_level) NY_PRE(step >= 0) NY_PRE(shift >= 0 && shift <= 3) {
    // The decoder keeps 24 bits of the product, which bounds the result for any level. They
    // are the low 24 bits of the 32-bit product too (a 64-bit product here gets the step
    // spilled with a 32-bit store and read back with a 64-bit load, which stalls).
    uint32_t const masked =
        (static_cast<uint32_t>(level < 0 ? -level : level) * static_cast<uint32_t>(step))
        & 0xFFFFFFU;
    uint32_t const rounded = (masked + (1U << static_cast<unsigned>(quant_table_bits - 1)))
                             >> static_cast<unsigned>(quant_table_bits);
    auto const dq = static_cast<int32_t>(rounded >> static_cast<unsigned>(shift));
    auto const limit = static_cast<int32_t>(1U << static_cast<unsigned>(7 + bit_count(depth)));
    return std::clamp(level < 0 ? -dq : dq, -limit, limit - 1);
}

// True when `dequantize_block` accepts its arguments, checked in O(1): the steps and shift of
// `dequantize_coefficient`, and `out` and the matrix as long as `levels`. Each level must also
// lie in [-max_level, max_level], which the scalar kernel checks per coefficient.
[[nodiscard]] constexpr bool dequantize_args_valid(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    std::span<Coeff const> out
) {
    return shift >= 0 && shift <= 3 && dequant[0] >= 0 && dequant[1] >= 0
           && out.size() == levels.size()
           && (inverse_matrix.empty() || inverse_matrix.size() == levels.size());
}

// Dequantize every coded coefficient of a transform. `levels` and `out` hold the coded
// coefficients in raster order (`coded_tx_width` wide); position 0 is the DC coefficient.
// `inverse_matrix` is empty or the inverse matrix of the coded transform size. With TCQ the
// levels are the signed TCQ indices. AV2 spec 7.14.4.
void dequantize_block(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    BitDepth depth,
    std::span<Coeff> out
) NY_PRE(dequantize_args_valid(levels, dequant, inverse_matrix, shift, out));

// Largest `bits` of `scale_coefficients`: |coeff| << bits stays below 2^52.
inline constexpr int max_scale_bits = 20;

// `out[i] = (|coeff[i]| << bits) / max(step[i], 1)`, rounded down: each coefficient in units of
// 2^-bits of its step, where a trellis measures the distance to the reconstruction points.
void scale_coefficients(std::span<Coeff const> coeff, std::span<int32_t const> step, int bits, std::span<int64_t> out) NY_PRE(
    bits >= 0 && bits <= max_scale_bits
) NY_PRE(step.size() == coeff.size() && out.size() == coeff.size());

// The largest magnitude of a value `coeff_error` takes: the difference of two then fits 32
// bits.
inline constexpr int32_t max_error_value = 0x3FFFFFFF;

// The squared error of a transform's reconstruction, `sum (coeff - dqcoeff)^2`, and the energy
// of its coefficients, `sum coeff^2` (the error of reconstructing zero).
struct CoeffError {
    int64_t error = 0;
    int64_t energy = 0;
};

// Each value must lie in [-max_error_value, max_error_value], which the scalar kernel checks
// per coefficient, and the sums must fit 63 bits, as they do for the coefficients of a coded
// transform (below 2^24 in magnitude, at most 4096 of them).
[[nodiscard]] CoeffError coeff_error(
    std::span<Coeff const> coeff,
    std::span<Coeff const> dqcoeff
) NY_PRE(dqcoeff.size() == coeff.size());

// The AVX2 variants (quantize_avx2.cpp): the same contracts and results.
namespace avx2 {

void dequantize_block(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    BitDepth depth,
    std::span<Coeff> out
) NY_PRE(dequantize_args_valid(levels, dequant, inverse_matrix, shift, out));

void scale_coefficients(std::span<Coeff const> coeff, std::span<int32_t const> step, int bits, std::span<int64_t> out) NY_PRE(
    bits >= 0 && bits <= max_scale_bits
) NY_PRE(step.size() == coeff.size() && out.size() == coeff.size());

[[nodiscard]] CoeffError coeff_error(
    std::span<Coeff const> coeff,
    std::span<Coeff const> dqcoeff
) NY_PRE(dqcoeff.size() == coeff.size());

} // namespace avx2

// The AVX-512 variants (quantize_avx512.cpp): the same contracts and results.
namespace avx512 {

void dequantize_block(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    BitDepth depth,
    std::span<Coeff> out
) NY_PRE(dequantize_args_valid(levels, dequant, inverse_matrix, shift, out));

void scale_coefficients(std::span<Coeff const> coeff, std::span<int32_t const> step, int bits, std::span<int64_t> out) NY_PRE(
    bits >= 0 && bits <= max_scale_bits
) NY_PRE(step.size() == coeff.size() && out.size() == coeff.size());

} // namespace avx512

} // namespace nyav2
