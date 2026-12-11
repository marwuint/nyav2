#pragma once

#include "Common/sample.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"
#include "Quant/qmatrix.hpp"
#include "Quant/quantize.hpp"
#include "Quant/tcq_search.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// Whole-block fast TCQ trellis quantizer: fuses scaling, proximal 2D context estimation,
// normalized fixed-point candidate cost precomputation with Johnson potential reweighting,
// 4-way chunked 16-bit 8-state Viterbi search, traceback/dequantization and exact rate
// evaluation into one kernel.
//
// The scalar kernel is the specification; `avx2::tcq_quantize_block` and
// `avx512::tcq_quantize_block` compute bit-identical quantized levels, reconstructions,
// rates and costs for every valid input.

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

struct TcqQuantizeArgs {
    // Forward transform coefficients in raster order (coded width x coded height).
    std::span<Coeff const> coeff;
    std::array<int32_t, 2> dequant{};
    std::span<QmVal const> inverse_qm;
    int log_scale = 0;
    BitDepth depth = BitDepth::Eight;
    // Block rate context: luma, 2D class, TCQ enabled, no forward skip coding.
    CoeffRateContext const* rate = nullptr;
    int64_t rdmult = 0;
    // False when the syntax forbids ending the block at DC alone (intra luma non-DCT_DCT).
    bool dc_only = true;
};

struct TcqQuantizeResult {
    int eob = 0;
    CoeffRate rate;
    int64_t distortion = 0;
    int64_t cost = 0;
    bool all_zero = true;
};

// Scratch memory of `tcq_quantize_block` (one per worker thread, inside `RdoqWorkspace`).
// Nothing persists across calls; the kernel clears only the active region it touches.
struct TcqQuantizeScratch {
    static constexpr size_t padded_bytes = ((32 + 4) * (32 + 8)) + 32;
    static constexpr size_t max_coeffs = tcq_search_max_coeffs;
    static constexpr size_t padded_coeffs = max_coeffs + 32;

    alignas(64) std::array<uint8_t, padded_bytes> est_map;
    alignas(64) std::array<uint8_t, padded_bytes> est_base;
    alignas(64) std::array<uint8_t, padded_bytes> est_br;
    alignas(64) std::array<uint8_t, padded_bytes> final_map;
    alignas(64) std::array<uint8_t, padded_bytes> final_base;
    alignas(64) std::array<uint8_t, padded_bytes> final_br;

    alignas(64) std::array<uint32_t, padded_coeffs> u_q8;
    alignas(64) std::array<int32_t, padded_coeffs> raw_ev0;
    alignas(64) std::array<int32_t, padded_coeffs> raw_od0;
    alignas(64) std::array<int32_t, padded_coeffs> raw_ev1;
    alignas(64) std::array<int32_t, padded_coeffs> raw_od1;
    alignas(64) std::array<int32_t, padded_coeffs> raw_eob0;
    alignas(64) std::array<int32_t, padded_coeffs> raw_eob4;

    // Packed [ev_q0 | (ev_q1 << 16)] and [od_q0 | (od_q1 << 16)] as non-negative int16 costs.
    alignas(64) std::array<uint32_t, padded_coeffs> packed_ev;
    alignas(64) std::array<uint32_t, padded_coeffs> packed_od;
    alignas(64) std::array<int16_t, padded_coeffs> eob0_rel;
    alignas(64) std::array<int16_t, padded_coeffs> eob4_rel;

    alignas(64) std::array<int32_t, padded_coeffs> lev_ev0;
    alignas(64) std::array<int32_t, padded_coeffs> lev_od0;
    alignas(64) std::array<int32_t, padded_coeffs> lev_ev1;
    alignas(64) std::array<int32_t, padded_coeffs> lev_od1;
    alignas(64) std::array<int32_t, padded_coeffs> lev_eob0;

    // Bits 0..7: odd won per state; bit 8: eob0 won state 0; bit 9: eob4 won state 4.
    alignas(64) std::array<uint16_t, padded_coeffs> decisions;

    alignas(64) std::array<int32_t, padded_coeffs> chosen_level;
    alignas(64) std::array<int16_t, padded_coeffs> chosen_pos;
    alignas(64) std::array<uint8_t, padded_coeffs> chosen_q;
    alignas(64) std::array<uint8_t, padded_coeffs> chosen_coded;
};

[[nodiscard]] constexpr bool tcq_quantize_args_valid(
    TcqQuantizeArgs const& a,
    QuantOutput const& out
) {
    return a.rate != nullptr && a.rate->use_tcq && a.rate->plane == 0
           && a.rate->cls == TxClass::Class2d && !a.rate->use_fsc && a.log_scale >= 0
           && a.log_scale <= 2 && a.dequant[0] >= 0 && a.dequant[1] >= 0 && a.rdmult >= 0
           && a.rdmult < (int64_t{1} << 32) && a.coeff.size() <= tcq_search_max_coeffs
           && std::cmp_equal(a.coeff.size(), a.rate->seg_eob) && out.qcoeff.size() == a.coeff.size()
           && out.dqcoeff.size() == a.coeff.size()
           && (a.inverse_qm.empty() || a.inverse_qm.size() == a.coeff.size());
}

[[nodiscard]] TcqQuantizeResult tcq_quantize_block(
    TcqQuantizeArgs const& args,
    QuantOutput const& out,
    TcqQuantizeScratch& scratch
) NY_PRE(tcq_quantize_args_valid(args, out));

namespace avx2 {
[[nodiscard]] TcqQuantizeResult tcq_quantize_block(
    TcqQuantizeArgs const& args,
    QuantOutput const& out,
    TcqQuantizeScratch& scratch
) NY_PRE(tcq_quantize_args_valid(args, out));
} // namespace avx2

namespace avx512 {
[[nodiscard]] TcqQuantizeResult tcq_quantize_block(
    TcqQuantizeArgs const& args,
    QuantOutput const& out,
    TcqQuantizeScratch& scratch
) NY_PRE(tcq_quantize_args_valid(args, out));
} // namespace avx512

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
