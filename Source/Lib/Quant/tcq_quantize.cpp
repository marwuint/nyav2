#include "Quant/tcq_quantize.hpp"

#include "Common/syntax_limits.hpp"
#include "Entropy/coeff_writer.hpp"
#include "Entropy/txb_context.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <utility>

// Shifts and masks below work on non-negative values: coordinates, levels, rates and costs.
// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {
namespace {

constexpr int32_t max_tcq_index = (1 << 20) - 1;
constexpr int32_t max_even_q0 = (max_tcq_index - 1) >> 1; // 524286 (index 1048572)
constexpr int32_t max_odd_q0 = max_even_q0 + 1; // 524287 (index 1048574)
constexpr int32_t max_even_q1 = max_even_q0 + 2; // 524288 (index 1048575)
constexpr int32_t max_odd_q1 = max_odd_q0; // 524287 (index 1048573)
constexpr uint32_t max_u_q8 = static_cast<uint32_t>(max_tcq_index) << 8U;
constexpr int rd_dist_shift_local = 7;

constexpr int32_t inf32 = 1 << 28;
constexpr int16_t inf16 = 30000;
constexpr int chunk_min_end = 64;
constexpr int chunk_warmup = 12;
constexpr int lf_scan_end = 10;

// Source state for each destination state 0..7 under even (0) and odd (1) coded level parity.
constexpr std::array<std::array<uint8_t, 8>, 2> src_state_lut{{
    {0, 2, 5, 7, 1, 3, 4, 6},
    {1, 3, 4, 6, 0, 2, 5, 7},
}};

[[nodiscard]] size_t idx(int const i) {
    return static_cast<size_t>(i);
}

[[nodiscard]] int diagonal_of(int const pos, int const bwl) {
    int const row = pos >> bwl;
    return row + (pos - (row << bwl));
}

struct Recip {
    uint32_t mul;
    int shift;
};

[[nodiscard]] Recip make_recip(int32_t const step, int const total_shift) {
    uint32_t const s = static_cast<uint32_t>(std::max(step, 1));
    int const p = std::bit_width(s);
    int const rshift = 30 + p - total_shift;
    uint32_t const mul = static_cast<uint32_t>(((uint64_t{1} << (30 + p)) + s - 1U) / s);
    return {.mul = mul, .shift = rshift};
}

[[nodiscard]] uint32_t scale_with_recip(int32_t const abs_c, Recip const r) {
    uint64_t const q = (static_cast<uint64_t>(abs_c) * r.mul) >> static_cast<unsigned>(r.shift);
    return static_cast<uint32_t>(std::min<uint64_t>(q, max_u_q8));
}

[[nodiscard]] int16_t sat_add16(int16_t const a, int16_t const b) {
    int32_t const s = int32_t{a} + int32_t{b};
    return static_cast<int16_t>(std::min<int32_t>(s, 32767));
}

// Compute 5-neighbor luma 2D base and br contexts on `rows x cols` of a right-padded map.
void compute_2d_contexts(
    uint8_t const* const map,
    int const stride,
    int const rows,
    int const cols,
    uint8_t* const base_out,
    uint8_t* const br_out
) {
    for (int row = 0; row < rows; ++row) {
        int const row_off = row * stride;
        for (int col = 0; col < cols; ++col) {
            int const at = row_off + col;
            int const r = map[at + 1];
            int const b = map[at + stride];
            int const d = map[at + stride + 1];
            int const r2 = map[at + 2];
            int const b2 = map[at + (2 * stride)];
            int const stats = std::min(r, 3) + std::min(b, 3) + std::min(d, 3) + std::min(r2, 3)
                              + std::min(b2, 3);
            int const diag = row + col;
            int const diag_off = diag < 6 ? 0 : (diag < 8 ? 5 : 10);
            base_out[at] = static_cast<uint8_t>(std::min((stats + 1) >> 1, 4) + diag_off);
            int const br_sum = std::min(r, max_val_br_ctx) + std::min(b, max_val_br_ctx)
                               + std::min(d, max_val_br_ctx);
            br_out[at] = static_cast<uint8_t>(std::min((br_sum + 1) >> 1, 6));
        }
    }
}

// Non-LF level rate (coeff_base + coeff_br + sign + escape with pred=0) for candidate L in q.
[[nodiscard]] int32_t non_lf_cand_rate(
    CoeffRateTables const& t,
    size_t const txs,
    int const base_ctx,
    int const br_ctx,
    int const q,
    int32_t const level
) {
    if (level == 0) {
        return t.base[txs][idx(base_ctx)][idx(q)][0];
    }
    SplitLevel const sp = split_level(level, max_base_br_range, true);
    int const sym = std::min(sp.coded, num_base_levels + 1);
    int32_t r = t.base[txs][idx(base_ctx)][idx(q)][idx(sym)] + rate_per_bit;
    if (sp.coded >= num_base_levels + 1) {
        r += t.br[idx(br_ctx)][idx(sp.coded - (num_base_levels + 1))];
    }
    if (sp.escape >= 0) {
        r += escape_rate(sp.escape, 0).value;
    }
    return r;
}

// Non-LF last-coefficient rate (coeff_base_eob + coeff_br[0] + sign + escape with pred=0).
[[nodiscard]] int32_t non_lf_eob_cand_rate(
    CoeffRateTables const& t,
    size_t const txs,
    int const eob_ctx,
    int32_t const eob_bits,
    int32_t const level
) {
    SplitLevel const sp = split_level(level, max_base_br_range, true);
    int const sym = std::min(sp.coded, num_base_levels + 1) - 1;
    int32_t r = eob_bits + t.base_eob[txs][idx(eob_ctx)][idx(sym)] + rate_per_bit;
    if (sp.coded >= num_base_levels + 1) {
        r += t.br[0][idx(sp.coded - (num_base_levels + 1))];
    }
    if (sp.escape >= 0) {
        r += escape_rate(sp.escape, 0).value;
    }
    return r;
}

[[nodiscard]] int32_t lf_cand_rate(
    LevelRates const& lr,
    int const q,
    int32_t const sign_bits,
    int32_t const level
) {
    if (level == 0) {
        return lr.coded_rate(0, q).value;
    }
    SplitLevel const sp = split_level(level, lr.max_level, true);
    int32_t r = lr.coded_rate(sp.coded, q).value + sign_bits;
    if (sp.escape >= 0) {
        r += escape_rate(sp.escape, 0).value;
    }
    return r;
}

// One 8-state Viterbi step at scan index `c`, updating `cost` and optionally writing `decisions`.
void viterbi_step(
    std::array<int16_t, 8>& cost,
    uint32_t const packed_ev,
    uint32_t const packed_od,
    int16_t const eob0,
    int16_t const eob4,
    uint16_t* const dec_out
) {
    std::array<int16_t, 2> const tev{
        static_cast<int16_t>(packed_ev & 0xFFFFU),
        static_cast<int16_t>(packed_ev >> 16U),
    };
    std::array<int16_t, 2> const tod{
        static_cast<int16_t>(packed_od & 0xFFFFU),
        static_cast<int16_t>(packed_od >> 16U),
    };
    std::array<int16_t, 8> next{};
    uint16_t mask = 0;
    for (int s = 0; s < 8; ++s) {
        int const q = s & 1;
        int16_t const ev = sat_add16(cost[src_state_lut[0][idx(s)]], tev[idx(q)]);
        int16_t const od = sat_add16(cost[src_state_lut[1][idx(s)]], tod[idx(q)]);
        if (od < ev) {
            next[idx(s)] = od;
            mask |= static_cast<uint16_t>(1U << static_cast<unsigned>(s));
        } else {
            next[idx(s)] = ev;
        }
    }
    if (eob0 < next[0]) {
        next[0] = eob0;
        mask |= static_cast<uint16_t>(1U << 8U);
    }
    if (eob4 < next[4]) {
        next[4] = eob4;
        mask |= static_cast<uint16_t>(1U << 9U);
    }
    cost = next;
    if (dec_out != nullptr) {
        *dec_out = mask;
    }
}

[[nodiscard]] TcqQuantizeResult make_all_zero(
    TcqQuantizeArgs const& args,
    QuantOutput const& out,
    int64_t const energy
) {
    std::ranges::fill(out.qcoeff, 0);
    std::ranges::fill(out.dqcoeff, 0);
    CoeffRate rate;
    rate.all_zero = {.value = args.rate->all_zero[1]};
    int64_t const distortion = energy << (2 * args.log_scale);
    int64_t const cost =
        rate_cost(args.rdmult, rate.total().value) + (distortion << rd_dist_shift_local);
    return {
        .eob = 0,
        .rate = rate,
        .distortion = distortion,
        .cost = cost,
        .all_zero = true,
    };
}

} // namespace

TcqQuantizeResult tcq_quantize_block(
    TcqQuantizeArgs const& args,
    QuantOutput const& out,
    TcqQuantizeScratch& scratch
) {
    CoeffRateContext const& ctx = *args.rate;
    CoeffRateTables const& tables = *ctx.tables;
    std::span<int16_t const> const scan = ctx.scan.scan;
    std::span<int16_t const> const iscan = ctx.scan.iscan;
    int const n = ctx.seg_eob;
    int const bwl = ctx.bwl;
    int const width = 1 << bwl;
    int const height = ctx.height;
    int const stride = levels_stride(bwl);
    int const total_shift = quant_table_bits + 1 + 8 + args.log_scale; // 12 + log_scale
    bool const has_qm = !args.inverse_qm.empty();

    int32_t const step_dc = std::max(args.dequant[0], 1);
    int32_t const step_ac = std::max(args.dequant[1], 1);
    Recip const recip_dc = make_recip(step_dc, total_shift);
    Recip const recip_ac = make_recip(step_ac, total_shift);

    // Pass 1: compute block energy and scan end (last position with u_q8 >= 128).
    int64_t energy = 0;
    int end = 0;
    if (!has_qm) {
        int32_t const thresh_ac = static_cast<int32_t>(
            ((uint64_t{128} << static_cast<unsigned>(recip_ac.shift)) + recip_ac.mul - 1U)
            / recip_ac.mul
        );
        for (int pos = 0; pos < n; ++pos) {
            int32_t const c = args.coeff[idx(pos)];
            int32_t const a = c < 0 ? -c : c;
            energy += int64_t{c} * c;
            bool const active =
                pos == 0 ? (scale_with_recip(a, recip_dc) >= 128U) : (a >= thresh_ac);
            if (active) {
                end = std::max(end, static_cast<int>(iscan[idx(pos)]) + 1);
            }
        }
    } else {
        for (int pos = 0; pos < n; ++pos) {
            int32_t const c = args.coeff[idx(pos)];
            int32_t const a = c < 0 ? -c : c;
            energy += int64_t{c} * c;
            int32_t const st = std::max(dequant_step(args.dequant, pos, args.inverse_qm), 1);
            uint64_t const u = (static_cast<uint64_t>(a) << static_cast<unsigned>(total_shift))
                               / static_cast<uint64_t>(st);
            uint32_t const u_clamped = static_cast<uint32_t>(std::min<uint64_t>(u, max_u_q8));
            scratch.u_q8[idx(pos)] = u_clamped;
            if (u_clamped >= 128U) {
                end = std::max(end, static_cast<int>(iscan[idx(pos)]) + 1);
            }
        }
    }

    if (end == 1 && !args.dc_only && n > 1) {
        end = 2;
    }
    if (end == 0) {
        return make_all_zero(args, out, energy);
    }

    // Dynamic integer cost scaling: normally dist_shift = 10 (1 half-step^2 = 64 units),
    // increased if rdmult / step_ac^2 is abnormally large so 1 bit <= 256 cost units.
    uint64_t const w2 = static_cast<uint64_t>(step_ac) * static_cast<uint64_t>(step_ac);
    int dist_shift = 10;
    while (dist_shift < 22
           && (static_cast<uint64_t>(args.rdmult) << static_cast<unsigned>(17 - dist_shift))
                  > 256ULL * w2) {
        ++dist_shift;
    }
    uint32_t const lambda_q16 = static_cast<uint32_t>(
        ((static_cast<uint64_t>(args.rdmult) << static_cast<unsigned>(24 - dist_shift))
         + (w2 >> 1U))
        / w2
    );
    uint32_t const half_dist = 1U << static_cast<unsigned>(dist_shift - 1);
    uint32_t const u_cap_limit =
        std::min<uint32_t>(128U << static_cast<unsigned>(dist_shift >> 1), 46000U);
    uint32_t const cost_per_bit = ((512U * lambda_q16) + 32768U) >> 16U;
    uint32_t const dead_q8 = std::clamp<uint32_t>(256U + (cost_per_bit * 3U), 192U, 512U);
    uint32_t const w_dc_q8 = static_cast<uint32_t>(std::clamp<uint64_t>(
        (((static_cast<uint64_t>(step_dc) * static_cast<uint64_t>(step_dc)) << 8U) + (w2 >> 1U))
            / w2,
        1U,
        65535U
    ));

    // Active 2D bounding box of scan[0..end-1].
    int const d_max = diagonal_of(scan[idx(end - 1)], bwl);
    int const active_rows = std::min(height, d_max + 1);
    int const active_cols = std::min(width, d_max + 1);
    size_t const est_clear = static_cast<size_t>((active_rows + 2) * stride) + 16U;
    std::fill_n(scratch.est_map.data(), est_clear, uint8_t{0});

    // Pass 1b: scale active bounding box and build proximal coded level map.
    for (int row = 0; row < active_rows; ++row) {
        int const row_pos = row << bwl;
        int const row_pad = row * stride;
        for (int col = 0; col < active_cols; ++col) {
            int const pos = row_pos + col;
            uint32_t u = 0;
            if (!has_qm) {
                int32_t const c = args.coeff[idx(pos)];
                int32_t const a = c < 0 ? -c : c;
                u = scale_with_recip(a, pos == 0 ? recip_dc : recip_ac);
                scratch.u_q8[idx(pos)] = u;
            } else {
                u = scratch.u_q8[idx(pos)];
            }
            uint32_t const est_lev =
                u < dead_q8 ? 0U : std::min<uint32_t>((u + 512U - dead_q8) >> 9U, 5U);
            scratch.est_map[idx(row_pad + col)] = static_cast<uint8_t>(est_lev);
        }
    }

    // Pass 2: 5-neighbor SIMD-friendly context stencil on active bounding box (for c >= 10).
    if (end > lf_scan_end) {
        compute_2d_contexts(
            scratch.est_map.data(),
            stride,
            active_rows,
            active_cols,
            scratch.est_base.data(),
            scratch.est_br.data()
        );
    }

    auto const txs = static_cast<size_t>(ctx.txs_ctx);
    auto const scale_rate = [lambda_q16](int32_t const r) -> int32_t {
        return static_cast<int32_t>(((static_cast<uint64_t>(r) * lambda_q16) + 32768ULL) >> 16U);
    };

    // Pass 3 (non-LF bulk: c = 10 .. end-1): fully parallelizable candidate precomputation.
    int const lf_end = std::min(end, lf_scan_end);
    if (end > lf_scan_end) {
        int32_t eob_bits = 0;
        int eob_run_end = 0;
        for (int c = lf_scan_end; c < end; ++c) {
            if (c + 1 > eob_run_end) {
                eob_bits = eob_rate(ctx, c + 1).value;
                eob_run_end = eob_rate_run_end(c + 1);
            }
            int const pos = scan[idx(c)];
            uint32_t const u = scratch.u_q8[idx(pos)];
            uint32_t const u_cap = std::min(u, u_cap_limit);
            int32_t const d0 = static_cast<int32_t>(((u_cap * u_cap) + half_dist) >> dist_shift);

            uint32_t w_q8 = 256U;
            if (has_qm) {
                int32_t const st = std::max(dequant_step(args.dequant, pos, args.inverse_qm), 1);
                w_q8 = static_cast<uint32_t>(std::clamp<uint64_t>(
                    (((static_cast<uint64_t>(st) * static_cast<uint64_t>(st)) << 8U) + (w2 >> 1U))
                        / w2,
                    1U,
                    65535U
                ));
            }

            auto const dist_delta = [&](int32_t const level, int const q) -> int32_t {
                if (level == 0) {
                    return 0;
                }
                uint32_t const k = static_cast<uint32_t>((2 * level) - q);
                uint32_t const k_q8 = k << 8U;
                uint32_t const diff = std::min<uint32_t>(u >= k_q8 ? u - k_q8 : k_q8 - u, 46000U);
                int32_t const dk = static_cast<int32_t>(((diff * diff) + half_dist) >> dist_shift);
                int32_t delta = dk - d0;
                if (w_q8 != 256U) {
                    delta = static_cast<int32_t>(std::clamp<int64_t>(
                        ((int64_t{delta} * static_cast<int64_t>(w_q8)) + 128) >> 8,
                        -16384,
                        16384
                    ));
                }
                return delta;
            };

            int32_t const ev0_raw =
                std::min<int32_t>(static_cast<int32_t>(((u + 512U) >> 10U) << 1U), max_even_q0);
            int32_t const od0 =
                std::min<int32_t>(static_cast<int32_t>(((u >> 10U) << 1U) + 1U), max_odd_q0);
            int32_t const ev1_raw =
                std::min<int32_t>(static_cast<int32_t>(((u + 768U) >> 10U) << 1U), max_even_q1);
            int32_t const od1 = std::min<int32_t>(
                static_cast<int32_t>((((u + 256U) >> 10U) << 1U) + 1U),
                max_odd_q1
            );

            int const at = padded_idx(pos, bwl);
            int const bctx = scratch.est_base[idx(at)];
            int const rctx = scratch.est_br[idx(at)];
            int const ectx = base_ctx_eob(bwl, height, c);

            int32_t const c_z0 = scale_rate(tables.base[txs][idx(bctx)][0][0]);
            int32_t const c_ev0_raw =
                dist_delta(ev0_raw, 0)
                + scale_rate(non_lf_cand_rate(tables, txs, bctx, rctx, 0, ev0_raw));
            if (ev0_raw > 0 && c_z0 <= c_ev0_raw) {
                scratch.raw_ev0[idx(c)] = c_z0;
                scratch.lev_ev0[idx(c)] = 0;
            } else {
                scratch.raw_ev0[idx(c)] = c_ev0_raw;
                scratch.lev_ev0[idx(c)] = ev0_raw;
            }
            scratch.raw_od0[idx(c)] =
                dist_delta(od0, 0) + scale_rate(non_lf_cand_rate(tables, txs, bctx, rctx, 0, od0));
            scratch.lev_od0[idx(c)] = od0;

            int32_t const c_z1 = scale_rate(tables.base[txs][idx(bctx)][1][0]);
            int32_t const c_ev1_raw =
                dist_delta(ev1_raw, 1)
                + scale_rate(non_lf_cand_rate(tables, txs, bctx, rctx, 1, ev1_raw));
            if (ev1_raw > 0 && c_z1 <= c_ev1_raw) {
                scratch.raw_ev1[idx(c)] = c_z1;
                scratch.lev_ev1[idx(c)] = 0;
            } else {
                scratch.raw_ev1[idx(c)] = c_ev1_raw;
                scratch.lev_ev1[idx(c)] = ev1_raw;
            }
            scratch.raw_od1[idx(c)] =
                dist_delta(od1, 1) + scale_rate(non_lf_cand_rate(tables, txs, bctx, rctx, 1, od1));
            scratch.lev_od1[idx(c)] = od1;

            scratch.raw_eob4[idx(c)] =
                dist_delta(od0, 0)
                + scale_rate(non_lf_eob_cand_rate(tables, txs, ectx, eob_bits, od0));
            if (ev0_raw > 0) {
                scratch.raw_eob0[idx(c)] =
                    dist_delta(ev0_raw, 0)
                    + scale_rate(non_lf_eob_cand_rate(tables, txs, ectx, eob_bits, ev0_raw));
                scratch.lev_eob0[idx(c)] = ev0_raw;
            } else {
                scratch.raw_eob0[idx(c)] = inf32;
                scratch.lev_eob0[idx(c)] = 0;
            }
        }
    }

    // Johnson potential reweighting on c = end-1 down to lf_scan_end.
    int32_t next_ref = inf32;
    for (int c = end - 1; c >= lf_scan_end; --c) {
        int32_t const min_t = std::min(
            std::min(scratch.raw_ev0[idx(c)], scratch.raw_od0[idx(c)]),
            std::min(scratch.raw_ev1[idx(c)], scratch.raw_od1[idx(c)])
        );
        int32_t const min_eob = std::min(scratch.raw_eob0[idx(c)], scratch.raw_eob4[idx(c)]);
        int32_t const cont_ref = next_ref == inf32 ? inf32 : next_ref + min_t;
        int32_t const cur_ref = std::min(cont_ref, min_eob);
        int32_t const step_ref = next_ref == inf32 ? min_t : (cur_ref - next_ref);
        auto const clamp16 = [](int32_t const v) -> int16_t {
            return static_cast<int16_t>(std::clamp<int32_t>(v, 0, inf16));
        };
        int16_t const ev0 = clamp16(scratch.raw_ev0[idx(c)] - step_ref);
        int16_t const ev1 = clamp16(scratch.raw_ev1[idx(c)] - step_ref);
        int16_t const od0 = clamp16(scratch.raw_od0[idx(c)] - step_ref);
        int16_t const od1 = clamp16(scratch.raw_od1[idx(c)] - step_ref);
        scratch.packed_ev[idx(c)] = static_cast<uint32_t>(static_cast<uint16_t>(ev0))
                                    | (static_cast<uint32_t>(static_cast<uint16_t>(ev1)) << 16U);
        scratch.packed_od[idx(c)] = static_cast<uint32_t>(static_cast<uint16_t>(od0))
                                    | (static_cast<uint32_t>(static_cast<uint16_t>(od1)) << 16U);
        scratch.eob0_rel[idx(c)] =
            scratch.raw_eob0[idx(c)] >= inf32 ? inf16 : clamp16(scratch.raw_eob0[idx(c)] - cur_ref);
        scratch.eob4_rel[idx(c)] =
            scratch.raw_eob4[idx(c)] >= inf32 ? inf16 : clamp16(scratch.raw_eob4[idx(c)] - cur_ref);
        next_ref = cur_ref;
    }

    // Pass 4a (non-LF bulk): 8-state 16-bit Viterbi from end-1 down to lf_scan_end.
    std::array<int32_t, 8> lf_cost{};
    lf_cost.fill(inf32);
    if (end > lf_scan_end) {
        std::array<int16_t, 8> cost16{};
        int32_t tail_excess = 0;
        int const non_lf_len = end - lf_scan_end;
        if (non_lf_len < chunk_min_end) {
            cost16.fill(inf16);
            for (int c = end - 1; c >= lf_scan_end; --c) {
                viterbi_step(
                    cost16,
                    scratch.packed_ev[idx(c)],
                    scratch.packed_od[idx(c)],
                    scratch.eob0_rel[idx(c)],
                    scratch.eob4_rel[idx(c)],
                    &scratch.decisions[idx(c)]
                );
            }
        } else {
            std::array<int, 5> const p{
                lf_scan_end,
                lf_scan_end + (non_lf_len / 4),
                lf_scan_end + (non_lf_len / 2),
                lf_scan_end + ((3 * non_lf_len) / 4),
                end,
            };
            for (int chunk = 0; chunk < 4; ++chunk) {
                std::array<int16_t, 8> cost{};
                if (chunk == 3) {
                    cost.fill(inf16);
                } else {
                    cost.fill(0);
                    int const warm_hi = std::min(p[idx(chunk + 1)] + chunk_warmup, end);
                    for (int c = warm_hi - 1; c >= p[idx(chunk + 1)]; --c) {
                        viterbi_step(
                            cost,
                            scratch.packed_ev[idx(c)],
                            scratch.packed_od[idx(c)],
                            scratch.eob0_rel[idx(c)],
                            scratch.eob4_rel[idx(c)],
                            nullptr
                        );
                    }
                    int16_t wmin = inf16;
                    for (int16_t const v : cost) {
                        wmin = std::min(wmin, v);
                    }
                    if (wmin < inf16) {
                        for (int16_t& v : cost) {
                            v = static_cast<int16_t>(v - wmin);
                        }
                    }
                }
                for (int c = p[idx(chunk + 1)] - 1; c >= p[idx(chunk)]; --c) {
                    viterbi_step(
                        cost,
                        scratch.packed_ev[idx(c)],
                        scratch.packed_od[idx(c)],
                        scratch.eob0_rel[idx(c)],
                        scratch.eob4_rel[idx(c)],
                        &scratch.decisions[idx(c)]
                    );
                }
                if (chunk == 0) {
                    cost16 = cost;
                } else {
                    int16_t bmin = inf16;
                    for (int16_t const v : cost) {
                        bmin = std::min(bmin, v);
                    }
                    if (bmin < inf16) {
                        tail_excess += bmin;
                    }
                }
            }
        }
        // Unshift into exact int32 costs for the final <= 10 LF coefficients.
        for (int s = 0; s < 8; ++s) {
            lf_cost[idx(s)] = cost16[idx(s)] >= inf16
                                  ? inf32
                                  : (next_ref + tail_excess + int32_t{cost16[idx(s)]});
        }
    }

    // Pass 4b (LF core: c = min(9, end-1) down to 0, at most 10 coefficients):
    // Exact per-state contexts on the 4 LF anti-diagonals using small per-state level maps
    // (only the 21 positions on diagonals 0..5 that LF contexts can ever read).
    // LF positions (c < 10) record exact chosen level per state directly in `lf_state_level`.
    std::array<std::array<int32_t, 8>, lf_scan_end> lf_state_level{};
    std::array<std::array<uint8_t, 8>, lf_scan_end> lf_state_from{};
    // Per-state compact neighbor map covering diagonals 0..5 (first 6 rows x 6 cols, padded).
    constexpr int lf_map_stride = 8;
    constexpr int lf_map_size = 8 * lf_map_stride;
    std::array<std::array<uint8_t, lf_map_size>, 8> lf_views{};
    // Initialize diagonals 4 & 5 of all 8 views from the non-LF survivor path at c = 10.
    if (end > lf_scan_end) {
        for (int s = 0; s < 8; ++s) {
            if (lf_cost[idx(s)] >= inf32) {
                continue;
            }
            int st = s;
            for (int c = lf_scan_end; c < end; ++c) {
                int const pos = scan[idx(c)];
                int const row = pos >> bwl;
                int const col = pos - (row << bwl);
                if (row + col > 5) {
                    break;
                }
                uint16_t const dec = scratch.decisions[idx(c)];
                bool const is_e0 = st == 0 && (dec & (1U << 8U)) != 0;
                bool const is_e4 = st == 4 && (dec & (1U << 9U)) != 0;
                int32_t lev = 0;
                if (is_e0) {
                    lev = scratch.lev_eob0[idx(c)];
                } else if (is_e4) {
                    lev = scratch.lev_od0[idx(c)];
                } else {
                    int const odd = (dec >> static_cast<unsigned>(st)) & 1U;
                    int const q = st & 1;
                    lev = q == 0 ? (odd != 0 ? scratch.lev_od0[idx(c)] : scratch.lev_ev0[idx(c)])
                                 : (odd != 0 ? scratch.lev_od1[idx(c)] : scratch.lev_ev1[idx(c)]);
                    st = src_state_lut[idx(odd)][idx(st)];
                }
                int const coded = split_level(lev, max_base_br_range, true).coded;
                lf_views[idx(s)][idx((row * lf_map_stride) + col)] = static_cast<uint8_t>(coded);
                if (is_e0 || is_e4) {
                    break;
                }
            }
        }
    }

    auto const lf_ctx_of =
        [](std::array<uint8_t, lf_map_size> const& m, int const row, int const col) {
            int const at = (row * lf_map_stride) + col;
            int const r = m[idx(at + 1)];
            int const b = m[idx(at + lf_map_stride)];
            int const d = m[idx(at + lf_map_stride + 1)];
            int const r2 = m[idx(at + 2)];
            int const b2 = m[idx(at + (2 * lf_map_stride))];
            int const stats = std::min(r, 5) + std::min(b, 5) + std::min(d, 5) + std::min(r2, 5)
                              + std::min(b2, 5);
            int const diag = row + col;
            constexpr std::array<int, 4> kmax{8, 6, 4, 4};
            constexpr std::array<int, 4> offset{0, 9, 16, 16};
            int const bctx = std::min((stats + 1) >> 1, kmax[idx(diag)]) + offset[idx(diag)];
            int const br_sum = std::min(r, max_val_br_ctx) + std::min(b, max_val_br_ctx)
                               + std::min(d, max_val_br_ctx);
            int const br_ctx = std::min((br_sum + 1) >> 1, 6) + (diag == 0 ? 0 : 7);
            return std::pair{bctx, br_ctx};
        };

    for (int c = lf_end - 1; c >= 0; --c) {
        int const pos = scan[idx(c)];
        int const row = pos >> bwl;
        int const col = pos - (row << bwl);
        uint32_t const u = scratch.u_q8[idx(pos)];
        uint32_t const u_cap = std::min(u, u_cap_limit);
        int32_t const d0 = static_cast<int32_t>(((u_cap * u_cap) + half_dist) >> dist_shift);
        uint32_t w_q8 = 256U;
        if (has_qm) {
            int32_t const st = std::max(dequant_step(args.dequant, pos, args.inverse_qm), 1);
            w_q8 = static_cast<uint32_t>(std::clamp<uint64_t>(
                (((static_cast<uint64_t>(st) * static_cast<uint64_t>(st)) << 8U) + (w2 >> 1U)) / w2,
                1U,
                65535U
            ));
        } else if (pos == 0) {
            w_q8 = w_dc_q8;
        }
        auto const dist_delta = [&](int32_t const level, int const q) -> int32_t {
            if (level == 0) {
                return 0;
            }
            uint32_t const k = static_cast<uint32_t>((2 * level) - q);
            uint32_t const k_q8 = k << 8U;
            uint32_t const diff = std::min<uint32_t>(u >= k_q8 ? u - k_q8 : k_q8 - u, 46000U);
            int32_t const dk = static_cast<int32_t>(((diff * diff) + half_dist) >> dist_shift);
            int32_t delta = dk - d0;
            if (w_q8 != 256U) {
                delta = static_cast<int32_t>(std::clamp<int64_t>(
                    ((int64_t{delta} * static_cast<int64_t>(w_q8)) + 128) >> 8,
                    -16384,
                    16384
                ));
            }
            return delta;
        };

        // For LF (only <= 10 coeffs!), test up to 4 candidates per quantizer (0, low, high, low-2).
        auto const build_cands = [&](int const q) {
            std::array<int32_t, 4> cands{};
            int cnt = 0;
            auto const add = [&](int32_t const lev) {
                int32_t const top = q == 0 ? max_odd_q0 : max_even_q1;
                int32_t const clamped = std::clamp<int32_t>(lev, 0, top);
                for (int i = 0; i < cnt; ++i) {
                    if (cands[idx(i)] == clamped) {
                        return;
                    }
                }
                cands[idx(cnt++)] = clamped;
            };
            add(0);
            int32_t const lo = q == 0
                                   ? static_cast<int32_t>(u >> 9U)
                                   : (u < 256U ? 0 : static_cast<int32_t>(((u - 256U) >> 9U) + 1U));
            add(lo);
            add(lo + 1);
            if (lo > 1) {
                add(lo - 1);
            }
            return std::pair{cands, cnt};
        };
        auto const [cands0, cnt0] = build_cands(0);
        auto const [cands1, cnt1] = build_cands(1);
        std::array<int32_t, 4> delta0{};
        std::array<int32_t, 4> delta1{};
        for (int i = 0; i < cnt0; ++i) {
            delta0[idx(i)] = dist_delta(cands0[idx(i)], 0);
        }
        for (int i = 0; i < cnt1; ++i) {
            delta1[idx(i)] = dist_delta(cands1[idx(i)], 1);
        }

        int32_t const sign_bits = sign_rate(ctx, pos, args.coeff[idx(pos)] < 0, false).value;
        constexpr int lf_max_level = lf_num_base_levels + coeff_base_range + 1;

        std::array<int32_t, 8> next_cost{};
        next_cost.fill(inf32);
        std::array<std::array<uint8_t, lf_map_size>, 8> next_views{};

        for (int s = 0; s < 8; ++s) {
            if (lf_cost[idx(s)] >= inf32) {
                continue;
            }
            int const q = (s >> 1) & 1;
            auto const [bctx, rctx] = lf_ctx_of(lf_views[idx(s)], row, col);
            LevelRates lr;
            lr.base = {
                tables.base_lf[txs][idx(bctx)][0].data(),
                tables.base_lf[txs][idx(bctx)][1].data(),
            };
            lr.br = tables.br_lf[idx(rctx)].data();
            lr.base_cap = lf_num_base_levels + 1;
            lr.max_level = lf_max_level;
            lr.is_last = false;
            lr.use_tcq = true;
            auto const& cands = q == 0 ? cands0 : cands1;
            auto const& deltas = q == 0 ? delta0 : delta1;
            int const cnt = q == 0 ? cnt0 : cnt1;
            for (int i = 0; i < cnt; ++i) {
                int32_t const lev = cands[idx(i)];
                int32_t const total = lf_cost[idx(s)] + deltas[idx(i)]
                                      + scale_rate(lf_cand_rate(lr, q, sign_bits, lev));
                int const to = next_tcq_state(s, lev);
                if (total < next_cost[idx(to)]) {
                    next_cost[idx(to)] = total;
                    lf_state_level[idx(c)][idx(to)] = lev;
                    lf_state_from[idx(c)][idx(to)] = static_cast<uint8_t>(s);
                    next_views[idx(to)] = lf_views[idx(s)];
                    int const coded = split_level(lev, lf_max_level, true).coded;
                    next_views[idx(to)][idx((row * lf_map_stride) + col)] =
                        static_cast<uint8_t>(coded);
                }
            }
        }

        // EOB starts at LF position c (from state 0, quantizer 0).
        if (c > 0 || args.dc_only) {
            int32_t const eob_bits = eob_rate(ctx, c + 1).value;
            int const ectx = base_ctx_eob(bwl, height, c);
            LevelRates lr_last;
            lr_last.base = {
                tables.base_lf_eob[txs][idx(ectx)].data(),
                tables.base_lf_eob[txs][idx(ectx)].data(),
            };
            lr_last.br = tables.br_lf[idx(br_ctx_lf_eob(pos, TxClass::Class2d))].data();
            lr_last.base_cap = lf_num_base_levels + 1;
            lr_last.max_level = lf_max_level;
            lr_last.is_last = true;
            lr_last.use_tcq = true;
            auto const try_start = [&](int32_t const lev, int32_t const delta) {
                int32_t const total =
                    delta + scale_rate(eob_bits + lf_cand_rate(lr_last, 0, sign_bits, lev));
                int const to = next_tcq_state(0, lev);
                if (total < next_cost[idx(to)]) {
                    next_cost[idx(to)] = total;
                    lf_state_level[idx(c)][idx(to)] = lev;
                    lf_state_from[idx(c)][idx(to)] = tcq_path_start;
                    next_views[idx(to)].fill(0);
                    int const coded = split_level(lev, lf_max_level, true).coded;
                    next_views[idx(to)][idx((row * lf_map_stride) + col)] =
                        static_cast<uint8_t>(coded);
                }
            };
            bool has_one = false;
            for (int i = 0; i < cnt0; ++i) {
                int32_t const lev = cands0[idx(i)];
                if (lev != 0) {
                    has_one = has_one || lev == 1;
                    try_start(lev, delta0[idx(i)]);
                }
            }
            if (c == 1 && !args.dc_only && !has_one) {
                try_start(1, dist_delta(1, 0));
            }
        }
        lf_cost = next_cost;
        lf_views = next_views;
    }

    // Pick cheapest state at scan index 0 (ties keep lowest state).
    int best_state = 0;
    for (int s = 1; s < 8; ++s) {
        if (lf_cost[idx(s)] < lf_cost[idx(best_state)]) {
            best_state = s;
        }
    }
    if (lf_cost[idx(best_state)] >= inf32) {
        return make_all_zero(args, out, energy);
    }

    // Pass 5: traceback + dequantization + build exact final coded-level map.
    std::ranges::fill(out.qcoeff, 0);
    std::ranges::fill(out.dqcoeff, 0);
    std::fill_n(scratch.final_map.data(), est_clear, uint8_t{0});

    int const dq_shift = args.log_scale + 1;
    int state = best_state;
    int eob = 0;
    int64_t delta_dist = 0;
    for (int c = 0; c < end; ++c) {
        int const pos = scan[idx(c)];
        int32_t level = 0;
        int q = 0;
        bool is_end = false;
        if (c < lf_end) {
            level = lf_state_level[idx(c)][idx(state)];
            uint8_t const from = lf_state_from[idx(c)][idx(state)];
            if (from == tcq_path_start) {
                q = 0;
                eob = c + 1;
                is_end = true;
            } else {
                q = (from >> 1) & 1;
                state = from;
            }
        } else {
            uint16_t const dec = scratch.decisions[idx(c)];
            bool const is_eob0 = state == 0 && (dec & (1U << 8U)) != 0;
            bool const is_eob4 = state == 4 && (dec & (1U << 9U)) != 0;
            if (is_eob0) {
                level = scratch.lev_eob0[idx(c)];
                q = 0;
                eob = c + 1;
                is_end = true;
            } else if (is_eob4) {
                level = scratch.lev_od0[idx(c)];
                q = 0;
                eob = c + 1;
                is_end = true;
            } else {
                int const odd = (dec >> static_cast<unsigned>(state)) & 1U;
                q = state & 1;
                if (q == 0) {
                    level = odd != 0 ? scratch.lev_od0[idx(c)] : scratch.lev_ev0[idx(c)];
                } else {
                    level = odd != 0 ? scratch.lev_od1[idx(c)] : scratch.lev_ev1[idx(c)];
                }
                state = src_state_lut[idx(odd)][idx(state)];
            }
        }
        scratch.chosen_level[idx(c)] = level;
        scratch.chosen_pos[idx(c)] = static_cast<int16_t>(pos);
        scratch.chosen_q[idx(c)] = static_cast<uint8_t>(q);
        int const max_lev =
            c < lf_scan_end ? (lf_num_base_levels + coeff_base_range + 1) : max_base_br_range;
        uint8_t const coded = static_cast<uint8_t>(split_level(level, max_lev, true).coded);
        scratch.chosen_coded[idx(c)] = coded;
        scratch.final_map[idx(padded_idx(pos, bwl))] = coded;
        if (level != 0) {
            int32_t const orig = args.coeff[idx(pos)];
            bool const neg = orig < 0;
            out.qcoeff[idx(pos)] = neg ? -level : level;
            int32_t const tcq_idx = (2 * level) - q;
            int32_t const st = has_qm ? dequant_step(args.dequant, pos, args.inverse_qm)
                                      : (pos == 0 ? args.dequant[0] : args.dequant[1]);
            int32_t const dq =
                dequantize_coefficient(neg ? -tcq_idx : tcq_idx, st, dq_shift, args.depth);
            out.dqcoeff[idx(pos)] = dq;
            int64_t const err = int64_t{orig} - dq;
            delta_dist += (err * err) - (int64_t{orig} * orig);
        }
        if (is_end) {
            break;
        }
    }

    if (eob == 0) {
        return make_all_zero(args, out, energy);
    }

    // Pass 6: exact CoeffRate evaluation from final_map + all-zero comparison.
    int const eob_dmax = diagonal_of(scan[idx(eob - 1)], bwl);
    int const eob_rows = std::min(height, eob_dmax + 1);
    int const eob_cols = std::min(width, eob_dmax + 1);
    if (eob > lf_scan_end) {
        compute_2d_contexts(
            scratch.final_map.data(),
            stride,
            eob_rows,
            eob_cols,
            scratch.final_base.data(),
            scratch.final_br.data()
        );
    }

    std::span<uint8_t const> const final_map_span(scratch.final_map.data(), levels_extent(ctx));
    int hr_level_avg = 0;
    int32_t level_rate = 0;
    int32_t sign_rate_sum = 0;
    int32_t escape_rate_sum = 0;
    for (int c = eob - 1; c >= 0; --c) {
        int const pos = scratch.chosen_pos[idx(c)];
        int32_t const level = scratch.chosen_level[idx(c)];
        int const q = scratch.chosen_q[idx(c)];
        SplitLevel sp{};
        if (c != eob - 1 && c >= lf_scan_end) {
            int const at = padded_idx(pos, bwl);
            int const coded = scratch.chosen_coded[idx(c)];
            int const bctx = scratch.final_base[idx(at)];
            int const rctx = scratch.final_br[idx(at)];
            int const sym = std::min(coded, num_base_levels + 1);
            int32_t r = tables.base[txs][idx(bctx)][idx(q)][idx(sym)];
            if (coded >= num_base_levels + 1) {
                r += tables.br[idx(rctx)][idx(coded - (num_base_levels + 1))];
            }
            level_rate += r;
            sp = level >= max_base_br_range - 1 ? split_level(level, max_base_br_range, true)
                                                : SplitLevel{.coded = coded, .escape = -1};
        } else {
            LevelRates const lr =
                level_rates(ctx, final_map_span, {.scan_idx = c, .is_last = c == eob - 1}, pos);
            sp = split_level(level, lr.max_level, true);
            level_rate += lr.coded_rate(sp.coded, q).value;
        }
        if (level == 0) {
            continue;
        }
        sign_rate_sum += sign_rate(ctx, pos, args.coeff[idx(pos)] < 0, false).value;
        if (sp.escape >= 0) {
            escape_rate_sum += escape_rate(sp.escape, hr_level_avg).value;
            hr_level_avg = (sp.escape + hr_level_avg) >> 1;
        }
    }

    CoeffRate rate;
    rate.all_zero = {.value = ctx.all_zero[0]};
    rate.eob = eob_rate(ctx, eob);
    rate.levels = {.value = level_rate};
    rate.signs = {.value = sign_rate_sum};
    rate.escapes = {.value = escape_rate_sum};

    int64_t const distortion = (energy + delta_dist) << (2 * args.log_scale);
    int64_t const cost =
        rate_cost(args.rdmult, rate.total().value) + (distortion << rd_dist_shift_local);
    int64_t const zero_dist = energy << (2 * args.log_scale);
    int64_t const zero_cost =
        rate_cost(args.rdmult, ctx.all_zero[1]) + (zero_dist << rd_dist_shift_local);
    if (zero_cost < cost) {
        return make_all_zero(args, out, energy);
    }
    return {
        .eob = eob,
        .rate = rate,
        .distortion = distortion,
        .cost = cost,
        .all_zero = false,
    };
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
