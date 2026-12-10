// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/av2_quantize.c, avm_dsp/quantize.c, av2/decoder/decodetxb.c

#include "Quant/quantize.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace nyav2 {
namespace {

// AVM: EOB_FACTOR and SKIP_EOB_FACTOR_ADJUST (av2_quantize.h).
constexpr int eob_factor = 325;
constexpr int skip_eob_factor_adjust = 200;

// AVM shifts signed values here. Each one is either non-negative or meant to round down.
// NOLINTBEGIN(bugprone-signed-bitwise)
template<std::signed_integral T>
constexpr T shift_left(T value, int n) {
    return value << n;
}

template<std::signed_integral T>
constexpr T shift_right(T value, int n) {
    return value >> n;
}

// NOLINTEND(bugprone-signed-bitwise)

// AVM: ROUND_POWER_OF_TWO and ROUND_POWER_OF_TWO_64, for a non-negative value and n >= 0.
template<std::signed_integral T>
constexpr T round_shift(T value, int n) {
    return shift_right<T>(value + shift_right<T>(shift_left<T>(1, n), 1), n);
}

// AVM: (value ^ sign) - sign with `sign` the coefficient's sign mask.
constexpr int with_sign(int magnitude, bool negative) {
    return negative ? -magnitude : magnitude;
}

constexpr size_t band_of(int position) {
    return position != 0 ? 1U : 0U;
}

constexpr size_t index_of(int position) {
    return static_cast<size_t>(position);
}

// Weight of one position, or the unit weight when there is no matrix.
constexpr int weight_at(std::span<QmVal const> matrix, int position) {
    return matrix.empty() ? qm_unit_weight : matrix[index_of(position)];
}

// Quantizer step with the inverse matrix weight folded in.
constexpr int weighted_step(int32_t step, int inverse_weight) {
    return shift_right((step * inverse_weight) + shift_left(1, qm_weight_bits - 1), qm_weight_bits);
}

// The dequantized magnitude that every quantizer stores next to a level.
constexpr int32_t dequantized_magnitude(int abs_qcoeff, int step, int log_scale) {
    return shift_right(
        static_cast<int32_t>(round_shift(int64_t{abs_qcoeff} * step, quant_table_bits)),
        log_scale
    );
}

// Coefficients inside this many weighted units of the zero bin quantize to zero.
constexpr int weighted_bin(int zbin) {
    return zbin * qm_unit_weight;
}

void clear(QuantOutput const& out) {
    std::ranges::fill(out.qcoeff, 0);
    std::ranges::fill(out.dqcoeff, 0);
}

// Level and dequantized value of one position of the `b` quantizers.
void store_b(int32_t coeff, int position, QuantParams const& params, QuantOutput const& out) {
    PlaneQuantizer const& quantizer = params.quantizer;
    size_t const band = band_of(position);
    int const weight = weight_at(params.matrices.forward, position);
    bool const negative = coeff < 0;
    int const abs_coeff = with_sign(coeff, negative);
    int64_t const tmp1 = abs_coeff + round_shift(quantizer.round[band], params.log_scale);
    int64_t const tmpw = tmp1 * weight;
    int64_t const tmp2 = shift_right(tmpw * quantizer.quant[band], 16) + tmpw;
    auto const abs_qcoeff = static_cast<int>(
        shift_right(tmp2 * quantizer.quant_shift[band], 16 - params.log_scale + qm_weight_bits)
    );
    out.qcoeff[index_of(position)] = with_sign(abs_qcoeff, negative);
    int const step =
        weighted_step(quantizer.dequant[band], weight_at(params.matrices.inverse, position));
    out.dqcoeff[index_of(position)] =
        with_sign(dequantized_magnitude(abs_qcoeff, step, params.log_scale), negative);
}

// Zero bins of both bands, rounded for the transform's scale.
std::array<int, 2> scaled_zbins(PlaneQuantizer const& quantizer, int log_scale) {
    return {
        round_shift(quantizer.zbin[0], log_scale),
        round_shift(quantizer.zbin[1], log_scale),
    };
}

// AVM: invert_quant. `step` is below 2^20 here, which keeps the shift non-negative.
void invert_quant(int32_t& quant, int32_t& shift, int step) {
    auto remaining = static_cast<uint32_t>(step);
    int log2_step = 0;
    for (; remaining > 1; ++log2_step) {
        remaining >>= 1U;
    }
    int const capped = std::min(log2_step, 15);
    auto const m = static_cast<int>(
        1U
        + ((1U << static_cast<unsigned>(16 + capped))
           / static_cast<uint32_t>(shift_right(step, log2_step - capped)))
    );
    quant = m - shift_left(1, 16);
    shift = shift_left(1, 16 - log2_step + quant_table_bits);
}

// AVM: get_qzbin_factor.
int qzbin_factor(int qindex, int base_y_dc_delta_q, BitDepth depth) {
    if (qindex == 0) {
        return 64;
    }
    int32_t const quant = dc_quant(qindex, 0, base_y_dc_delta_q, depth);
    int limit = 0;
    switch (depth) {
    case BitDepth::Eight:
        limit = 148;
        break;
    case BitDepth::Ten:
        limit = 592;
        break;
    case BitDepth::Twelve:
        limit = 2368;
        break;
    }
    return quant < shift_left(limit, quant_table_bits) ? 84 : 80;
}

// The DC (band 0) or AC (band 1) entry of a plane.
void fill_band(PlaneQuantizer& plane, size_t band, int32_t step, int zbin_factor, int qindex) {
    int const rounding_factor = qindex == 0 ? 64 : 48;
    constexpr int rounding_factor_fp = 64;
    invert_quant(plane.quant[band], plane.quant_shift[band], step);
    plane.quant_fp[band] = shift_left(1, 16 + quant_fp_bits + quant_table_bits) / step;
    plane.round_fp[band] = shift_right(rounding_factor_fp * step, 7 + quant_table_bits);
    plane.zbin[band] = round_shift(zbin_factor * step, 7 + quant_table_bits);
    plane.round[band] = shift_right(rounding_factor * step, 7 + quant_table_bits);
    plane.dequant[band] = step;
}

// AVM: quantizer_to_qindex, qindex_10b_offset and qindex_12b_offset (av2_quantize.c/.h).
constexpr std::array<int, quantizer_count> quantizer_to_qindex_8bit = {
    0,   4,   8,   12,  16,  20,  24,  28,  32,  36,  40,  44,  48,  52,  56,  60,
    64,  68,  72,  76,  80,  84,  88,  92,  96,  100, 104, 108, 112, 116, 120, 124,
    128, 132, 136, 140, 144, 148, 152, 156, 160, 164, 168, 172, 176, 180, 184, 188,
    192, 196, 200, 204, 208, 212, 216, 220, 224, 228, 232, 236, 240, 244, 249, 255,
};
constexpr std::array<int, 2> qindex_10bit_offset = {0, 48};
constexpr std::array<int, 2> qindex_12bit_offset = {0, 96};

} // namespace

// The quantizers and the tables behind them are encoder-only: the spec does not define them,
// so AVM is their only reference.

QuantizerTables build_quantizer(int qindex, BitDepth depth, QuantDeltas const& deltas) {
    int const zbin_factor = qzbin_factor(qindex, deltas.base_y_dc, depth);
    QuantizerTables tables;
    auto const fill = [&](size_t plane, int dc_step, int ac_step) {
        fill_band(tables.planes[plane], 0, dc_step, zbin_factor, qindex);
        fill_band(tables.planes[plane], 1, ac_step, zbin_factor, qindex);
    };
    fill(0, dc_quant(qindex, deltas.y_dc, deltas.base_y_dc, depth), ac_quant(qindex, 0, 0, depth));
    fill(
        1,
        dc_quant(qindex, deltas.u_dc, deltas.base_uv_dc, depth),
        ac_quant(qindex, deltas.u_ac, deltas.base_uv_ac, depth)
    );
    fill(
        2,
        dc_quant(qindex, deltas.v_dc, deltas.base_uv_dc, depth),
        ac_quant(qindex, deltas.v_ac, deltas.base_uv_ac, depth)
    );
    return tables;
}

int quantizer_to_qindex(int quantizer, BitDepth depth) {
    int const base = quantizer_to_qindex_8bit[static_cast<size_t>(quantizer)];
    size_t const nonzero = quantizer != 0 ? 1U : 0U;
    switch (depth) {
    case BitDepth::Eight:
        return base;
    case BitDepth::Ten:
        return base + qindex_10bit_offset[nonzero];
    case BitDepth::Twelve:
        break;
    }
    return base + qindex_12bit_offset[nonzero];
}

int qindex_to_quantizer(int qindex, BitDepth depth) {
    for (int quantizer = 0; quantizer < quantizer_count; ++quantizer) {
        if (quantizer_to_qindex(quantizer, depth) >= qindex) {
            return quantizer;
        }
    }
    return quantizer_count - 1;
}

uint16_t quantize_fp(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) {
    PlaneQuantizer const& quantizer = params.quantizer;
    int const log_scale = params.log_scale;
    int const shift = 16 - log_scale + quant_fp_bits;
    int eob = -1;
    for (size_t i = 0; i < scan.size(); ++i) {
        int const position = scan[i];
        size_t const band = band_of(position);
        int const value = coeff[index_of(position)];
        int const weight = weight_at(params.matrices.forward, position);
        int const step =
            weighted_step(quantizer.dequant[band], weight_at(params.matrices.inverse, position));
        bool const negative = value < 0;
        int64_t const abs_coeff = with_sign(value, negative);
        // The level is zero without rounding up while the coefficient is below the dead zone.
        auto const dead_zone =
            shift_left<int64_t>(quantizer.dequant[band], qm_weight_bits - (1 + log_scale));
        if (shift_left<int64_t>(abs_coeff * weight, quant_table_bits) >= dead_zone) {
            int64_t const tmp = abs_coeff + round_shift(quantizer.round_fp[band], log_scale);
            auto const abs_qcoeff = static_cast<int>(
                shift_right(tmp * quantizer.quant_fp[band] * weight, shift + qm_weight_bits)
            );
            out.qcoeff[index_of(position)] = with_sign(abs_qcoeff, negative);
            out.dqcoeff[index_of(position)] =
                with_sign(dequantized_magnitude(abs_qcoeff, step, log_scale), negative);
            if (abs_qcoeff != 0) {
                eob = static_cast<int>(i);
            }
        } else {
            out.qcoeff[index_of(position)] = 0;
            out.dqcoeff[index_of(position)] = 0;
        }
    }
    return static_cast<uint16_t>(eob + 1);
}

uint16_t quantize_b(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) {
    std::array<int, 2> const zbins = scaled_zbins(params.quantizer, params.log_scale);
    clear(out);
    int eob = -1;
    for (size_t i = 0; i < scan.size(); ++i) {
        int const position = scan[i];
        size_t const band = band_of(position);
        int const weighted =
            coeff[index_of(position)] * weight_at(params.matrices.forward, position);
        // A coefficient inside the zero bin quantizes to zero.
        if (weighted >= weighted_bin(zbins[band]) || weighted <= -weighted_bin(zbins[band])) {
            store_b(coeff[index_of(position)], position, params, out);
            if (out.qcoeff[index_of(position)] != 0) {
                eob = static_cast<int>(i);
            }
        }
    }
    return static_cast<uint16_t>(eob + 1);
}

uint16_t quantize_b_adaptive(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    std::span<int16_t const> scan,
    QuantOutput const& out
) {
    PlaneQuantizer const& quantizer = params.quantizer;
    std::array<int, 2> const zbins = scaled_zbins(quantizer, params.log_scale);
    clear(out);

    // True when the weighted coefficient lies inside the zero bin widened by `extra`.
    auto const inside = [&](int weighted, size_t band, int extra) {
        return weighted < weighted_bin(zbins[band]) + extra
               && weighted > -weighted_bin(zbins[band]) - extra;
    };
    auto const widening = [&](size_t band, int factor) {
        return round_shift(quantizer.dequant[band] * factor, 7 + quant_table_bits);
    };
    auto const weighted_at = [&](int position) {
        return coeff[index_of(position)] * weight_at(params.matrices.forward, position);
    };

    // Pre-scan: trailing coefficients that stay inside the widened zero bin are skipped.
    int non_zero_count = static_cast<int>(scan.size());
    for (int i = non_zero_count - 1; i >= 0; --i) {
        int const position = scan[static_cast<size_t>(i)];
        size_t const band = band_of(position);
        if (!inside(weighted_at(position), band, widening(band, eob_factor))) {
            break;
        }
        --non_zero_count;
    }

    int eob = -1;
    int first = -1;
    for (int i = 0; i < non_zero_count; ++i) {
        int const position = scan[static_cast<size_t>(i)];
        size_t const band = band_of(position);
        int const value = coeff[index_of(position)];
        int const abs_coeff = with_sign(value, value < 0);
        if (abs_coeff * weight_at(params.matrices.forward, position) >= weighted_bin(zbins[band])) {
            store_b(value, position, params, out);
            if (out.qcoeff[index_of(position)] != 0) {
                eob = i;
                if (first == -1) {
                    first = eob;
                }
            }
        }
    }

    // A single +-1 level close to the bin edge is not worth coding.
    if (eob >= 0 && first == eob) {
        int const position = scan[static_cast<size_t>(eob)];
        size_t const band = band_of(position);
        int const level = out.qcoeff[index_of(position)];
        if ((level == 1 || level == -1)
            && inside(
                weighted_at(position),
                band,
                widening(band, eob_factor + skip_eob_factor_adjust)
            )) {
            out.qcoeff[index_of(position)] = 0;
            out.dqcoeff[index_of(position)] = 0;
            eob = -1;
        }
    }
    return static_cast<uint16_t>(eob + 1);
}

uint16_t quantize_dc(
    std::span<Coeff const> coeff,
    QuantParams const& params,
    QuantOutput const& out
) {
    PlaneQuantizer const& quantizer = params.quantizer;
    clear(out);
    int const weight = weight_at(params.matrices.forward, 0);
    int const value = coeff[0];
    bool const negative = value < 0;
    int const abs_coeff = with_sign(value, negative);
    int64_t const tmpw =
        int64_t{abs_coeff + round_shift(quantizer.round[0], params.log_scale)} * weight;
    int const shift = 16 - params.log_scale + quant_fp_bits;
    auto const abs_qcoeff =
        static_cast<int>(shift_right(tmpw * quantizer.quant_fp[0], shift + qm_weight_bits));
    out.qcoeff[0] = with_sign(abs_qcoeff, negative);
    int const step = weighted_step(quantizer.dequant[0], weight_at(params.matrices.inverse, 0));
    out.dqcoeff[0] = with_sign(dequantized_magnitude(abs_qcoeff, step, params.log_scale), negative);
    return abs_qcoeff != 0 ? 1 : 0;
}

// AV2 spec 7.14.4: dequantization process.

int32_t dequant_step(
    std::array<int32_t, 2> const& dequant,
    int position,
    std::span<QmVal const> inverse
) {
    int32_t step = dequant[band_of(position)];
    if (!inverse.empty()) {
        step = weighted_step(step, inverse[index_of(position)]);
    }
    return step;
}

void dequantize_block(
    std::span<Coeff const> levels,
    std::array<int32_t, 2> const& dequant,
    std::span<QmVal const> inverse_matrix,
    int shift,
    BitDepth depth,
    std::span<Coeff> out
) {
    for (size_t position = 0; position < levels.size(); ++position) {
        out[position] = dequantize_coefficient(
            levels[position],
            dequant_step(dequant, static_cast<int>(position), inverse_matrix),
            shift,
            depth
        );
    }
}

void scale_coefficients(
    std::span<Coeff const> coeff,
    std::span<int32_t const> step,
    int bits,
    std::span<int64_t> out
) {
    for (size_t i = 0; i < coeff.size(); ++i) {
        int64_t const magnitude = coeff[i] < 0 ? -int64_t{coeff[i]} : int64_t{coeff[i]};
        out[i] = shift_left(magnitude, bits) / std::max(step[i], 1);
    }
}

CoeffError coeff_error(std::span<Coeff const> coeff, std::span<Coeff const> dqcoeff) {
    CoeffError sums;
    for (size_t i = 0; i < coeff.size(); ++i) {
        NY_ASSERT(coeff[i] >= -max_error_value && coeff[i] <= max_error_value);
        NY_ASSERT(dqcoeff[i] >= -max_error_value && dqcoeff[i] <= max_error_value);
        int64_t const difference = int64_t{coeff[i]} - dqcoeff[i];
        sums.error += difference * difference;
        sums.energy += int64_t{coeff[i]} * coeff[i];
    }
    return sums;
}

} // namespace nyav2
