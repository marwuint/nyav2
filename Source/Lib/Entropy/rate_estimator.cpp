#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <type_traits>

// Shifts and masks below work on non-negative values: positions, levels and bit counts.
// NOLINTBEGIN(bugprone-signed-bitwise)

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace nyav2 {

namespace {

// Rebuilds the rate rows of a FrameContext member whose CDFs differ from `seen`, or every row
// with `all`, and records the CDFs it built them from. Returns the number of rows rebuilt.
template<class T, size_t K, class Rows>
int refresh_rows(std::array<T, K> const& live, std::array<T, K>& seen, Rows& rows, bool all) {
    if constexpr (std::is_same_v<T, CdfProb>) {
        constexpr size_t n = K - 4;
        auto const probs = std::span(live).first(n - 1);
        if (!all && std::ranges::equal(probs, std::span(seen).first(n - 1))) {
            return 0;
        }
        std::ranges::copy(probs, seen.begin());
        symbol_rates(live, static_cast<int>(n), rows);
        return 1;
    } else {
        int rebuilt = 0;
        for (size_t k = 0; k < K; ++k) {
            rebuilt += refresh_rows(live[k], seen[k], rows[k], all);
        }
        return rebuilt;
    }
}

template<class Row>
Rate row_rate(Row const& row, int const symbol) {
    return {.value = row[static_cast<size_t>(symbol)]};
}

// Bytes of the right padded levels buffer the contexts of a block `1 << bwl` wide and `height`
// high read: the block, its row padding, `tx_pad_bottom` zero rows and the end padding.
size_t right_padded_extent(int const bwl, int const height) {
    int const extent = ((height + tx_pad_bottom) * levels_stride(bwl)) + tx_pad_end;
    return static_cast<size_t>(extent);
}

using LevelsBuffer = std::array<uint8_t, tx_pad_2d>;

// Spec 5.20.7.27, reverse scan branch; mirrors write_levels_reverse (levels, signs and escapes
// in one pass: both of the writer's passes run from `eob - 1` down to 0).
void reverse_scan_rate(
    CoeffRateContext const& ctx,
    CoeffBlock const& block,
    int const eob,
    CoeffRate& out
) {
    CoeffRateTables const& t = *ctx.tables;
    std::span<int16_t const> const scan = ctx.scan.scan;
    HiddenParity const hidden = hidden_parity(block, scan, eob);
    // Only the block's extent is cleared and read.
    [[gnu::uninitialized]] LevelsBuffer buffer;
    std::span<uint8_t> const levels(buffer.data(), right_padded_extent(ctx.bwl, ctx.height));
    std::ranges::fill(levels, uint8_t{0});
    int tcq_state = 0;
    int hr_level_avg = 0;
    int32_t level_rate = 0;
    int32_t sign_rate_sum = 0;
    int32_t escape_rate_sum = 0;
    for (int c = eob - 1; c >= 0; --c) {
        int const pos = scan[static_cast<size_t>(c)];
        int32_t const coeff = block.coeffs[static_cast<size_t>(pos)];
        int const level = std::abs(coeff);
        if (hidden.is_hidden && c == 0) {
            int const ph_ctx = base_ctx_ph(levels, pos, ctx.bwl, ctx.cls);
            level_rate +=
                row_rate(t.base_ph[static_cast<size_t>(ph_ctx)], std::min(level >> 1, 3)).value;
            if (coeff != 0) {
                sign_rate_sum += sign_rate(ctx, pos, coeff < 0, true).value;
                int const half = level >> 1;
                if (half >= num_base_levels + 1) {
                    escape_rate_sum +=
                        escape_rate(half - (num_base_levels + 1), hr_level_avg >> 1).value;
                }
            }
            continue;
        }
        LevelRates const lr =
            level_rates(ctx, levels, {.scan_idx = c, .is_last = c == eob - 1}, pos);
        SplitLevel const split = split_level(level, lr.max_level, ctx.use_tcq);
        level_rate += lr.coded_rate(split.coded, (tcq_state >> 1) & 1).value;
        if (ctx.use_tcq) {
            tcq_state = next_tcq_state(tcq_state, split.coded);
        }
        levels[static_cast<size_t>(padded_idx(pos, ctx.bwl))] = static_cast<uint8_t>(split.coded);
        if (coeff == 0) {
            continue;
        }
        sign_rate_sum += sign_rate(ctx, pos, coeff < 0, hidden.is_hidden).value;
        if (split.escape >= 0) {
            escape_rate_sum += escape_rate(split.escape, hr_level_avg).value;
            hr_level_avg = (split.escape + hr_level_avg) >> 1;
        }
    }
    out.levels = {.value = level_rate};
    out.signs = {.value = sign_rate_sum};
    out.escapes = {.value = escape_rate_sum};
}

// `next_tcq_state` by arithmetic (matches Codec/rdoq.cpp): the state chain is serial, and a
// table load per step is slower.
[[nodiscard]] constexpr int tcq_state_after(int const state, int const level) {
    return ((0x37265140 >> (4 * state)) & 7) ^ ((level & 1) << 2);
}

static_assert([] {
    for (int state = 0; state < 8; ++state) {
        for (int level = 0; level < 2; ++level) {
            if (tcq_state_after(state, level) != next_tcq_state(state, level)) {
                return false;
            }
        }
    }
    return true;
}());

struct MapRows {
    std::span<uint16_t const> base;
    std::span<uint16_t const> br;
    std::span<uint16_t const> base_lf;
    std::span<uint16_t const> br_lf;
};

template<class Rows>
[[nodiscard]] std::span<uint16_t const> flat_rows(Rows const& rows) {
    static_assert(sizeof(Rows) % sizeof(uint16_t) == 0 && alignof(Rows) == alignof(uint16_t));
    // The rows are nested arrays of `uint16_t` and nothing else.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    return {reinterpret_cast<uint16_t const*>(&rows), sizeof(Rows) / sizeof(uint16_t)};
}

[[nodiscard]] MapRows map_rows(CoeffRateContext const& ctx) {
    CoeffRateTables const& t = *ctx.tables;
    if (ctx.plane == 0) {
        auto const txs = static_cast<size_t>(ctx.txs_ctx);
        return {
            .base = flat_rows(t.base[txs]),
            .br = flat_rows(t.br),
            .base_lf = flat_rows(t.base_lf[txs]),
            .br_lf = flat_rows(t.br_lf),
        };
    }
    return {.base = flat_rows(t.base_uv), .br = flat_rows(t.br_uv), .base_lf = {}, .br_lf = {}};
}

// The rate of a block's escapes, from the rows of escaped positions the level map kernel
// wrote (`mapped` is what it returned). The predictor of an escape is the running average of
// those coded before it, so they are visited in reverse scan order: few positions have one,
// and a bit set by scan index puts them in order without a sort.
[[nodiscard]] int32_t escape_rates(
    CoeffRateContext const& ctx,
    CoeffBlock const& block,
    int const eob,
    HiddenParity const hidden,
    std::span<uint32_t const> const escape_rows,
    LevelMapRate const& mapped
) {
    std::span<int16_t const> const scan = ctx.scan.scan;
    int32_t sum = 0;
    int hr_level_avg = 0;
    if (mapped.escapes != 0) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
        [[gnu::uninitialized]] std::array<uint64_t, level_map_max_coeffs / 64> by_scan;
        auto const words = static_cast<size_t>((eob + 63) >> 6);
        std::ranges::fill(std::span{by_scan}.first(words), uint64_t{0});
        for (size_t row = 0; row < escape_rows.size(); ++row) {
            for (uint32_t columns = escape_rows[row]; columns != 0; columns &= columns - 1) {
                auto const pos = (row << static_cast<size_t>(ctx.bwl))
                                 + static_cast<size_t>(std::countr_zero(columns));
                auto const c = static_cast<size_t>(ctx.scan.iscan[pos]);
                by_scan[c >> 6] |= uint64_t{1} << (c & 63);
            }
        }
        // A hidden first coefficient has its own escape, below.
        if (hidden.is_hidden) {
            by_scan[0] &= ~uint64_t{1};
        }
        for (size_t word = words; word-- > 0;) {
            for (uint64_t bits = by_scan[word]; bits != 0;) {
                int const bit = std::bit_width(bits) - 1;
                bits &= ~(uint64_t{1} << static_cast<unsigned>(bit));
                int const pos = scan[(word << 6) + static_cast<size_t>(bit)];
                int const row = pos >> ctx.bwl;
                bool const lf = lf_limits(row, pos - (row << ctx.bwl), ctx.cls, ctx.plane);
                SplitLevel const split = split_level(
                    std::abs(block.coeffs[static_cast<size_t>(pos)]),
                    coeff_max_level(lf, ctx.plane),
                    ctx.use_tcq
                );
                NY_ASSERT(split.escape >= 0);
                sum += escape_rate(split.escape, hr_level_avg).value;
                hr_level_avg = (split.escape + hr_level_avg) >> 1;
            }
        }
    }
    if (hidden.is_hidden) {
        int const half = std::abs(block.coeffs[static_cast<size_t>(scan[0])]) >> 1;
        if (half >= num_base_levels + 1) {
            sum += escape_rate(half - (num_base_levels + 1), hr_level_avg >> 1).value;
        }
    }
    return sum;
}

// `reverse_scan_rate` for the 2D class, from the whole level map (Entropy/level_map_rate.hpp).
// Every neighbour a context reads comes later in the scan (the decoder reads the levels in
// reverse), so the finished map holds what the progressive map of `reverse_scan_rate` holds at
// each coefficient: both give the same contexts. The kernel adds the rates of the positions
// whose rate is a look-up. What is left is added here: the last coefficient, a first
// coefficient that hides its parity and the first of a chroma block, which have contexts of
// their own, the signs, and the escapes, whose predictor runs along the scan.
void reverse_scan_rate_by_map(
    CoeffRateContext const& ctx,
    CoeffBlock const& block,
    int const eob,
    LevelMapRateFn const level_map_rate,
    std::span<uint8_t const> known_quantizer,
    CoeffRate& out
) {
    CoeffRateTables const& t = *ctx.tables;
    std::span<int16_t const> const scan = ctx.scan.scan;
    HiddenParity const hidden = hidden_parity(block, scan, eob);
    int const width = 1 << ctx.bwl;
    int const last = eob - 1;
    int const last_pos = scan[static_cast<size_t>(last)];
    // The scan walks the anti-diagonals in turn, so the block ends on its last one.
    int const diagonals = (last_pos >> ctx.bwl) + (last_pos & (width - 1)) + 1;
    int const rows = std::min(ctx.height, diagonals);
    // Written before they are read: the map is cleared over the rows the contexts read, the
    // quantizers are set for the block's coefficients and the kernel writes a row of escapes
    // for each row of the region.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] LevelsBuffer map_buffer;
    [[gnu::uninitialized]] std::array<uint8_t, level_map_max_coeffs> quantizer_buffer;
    [[gnu::uninitialized]] std::array<uint32_t, 32> escape_rows;
    // NOLINTEND(cppcoreguidelines-pro-type-member-init)
    std::span<uint8_t> const levels(map_buffer.data(), level_map_extent(ctx.bwl, rows));
    std::ranges::fill(levels, uint8_t{0});
    auto const count = static_cast<size_t>(ctx.seg_eob);
    if (ctx.use_tcq && known_quantizer.empty()) {
        int state = 0;
        for (int c = last; c >= 0; --c) {
            auto const pos = static_cast<size_t>(scan[static_cast<size_t>(c)]);
            quantizer_buffer[pos] = static_cast<uint8_t>((state >> 1) & 1);
            state = tcq_state_after(state, block.coeffs[pos]);
        }
        known_quantizer = std::span{quantizer_buffer}.first(count);
    }
    MapRows const map = map_rows(ctx);
    LevelMapRate const mapped = level_map_rate(
        {
            .coeff = block.coeffs,
            .scan = ctx.scan,
            .quantizer = ctx.use_tcq ? known_quantizer : std::span<uint8_t const>{},
            .base = map.base,
            .br = map.br,
            .base_lf = map.base_lf,
            .br_lf = map.br_lf,
            .bwl = ctx.bwl,
            .height = ctx.height,
            .plane = ctx.plane,
            .tcq = ctx.use_tcq,
            .rows = rows,
            .cols = std::min(width, diagonals),
            .last = last,
            .first = hidden.is_hidden ? 1 : 0,
        },
        levels,
        escape_rows
    );
    auto const quantizer_at = [&](int const pos) {
        return ctx.use_tcq ? int{known_quantizer[static_cast<size_t>(pos)]} : 0;
    };
    int32_t level_rate = mapped.rate;
    auto const add_level = [&](int const c) {
        int const pos = scan[static_cast<size_t>(c)];
        LevelRates const lr = level_rates(ctx, levels, {.scan_idx = c, .is_last = c == last}, pos);
        int const coded = levels[static_cast<size_t>(padded_idx(pos, ctx.bwl))];
        level_rate += lr.coded_rate(coded, quantizer_at(pos)).value;
    };
    if (hidden.is_hidden) {
        int const level = std::abs(block.coeffs[static_cast<size_t>(scan[0])]);
        int const ph_ctx = base_ctx_ph(levels, scan[0], ctx.bwl, ctx.cls);
        level_rate +=
            row_rate(t.base_ph[static_cast<size_t>(ph_ctx)], std::min(level >> 1, 3)).value;
    } else if (ctx.plane != 0 && last > 0) {
        // The low-frequency region of a chroma block.
        add_level(0);
    }
    if (!hidden.is_hidden || last > 0) {
        add_level(last);
    }
    // Every sign but that of the first coefficient is a bit.
    int32_t const dc = block.coeffs[static_cast<size_t>(scan[0])];
    int32_t sign_rate_sum = Rate::bits(mapped.nonzero).value;
    if (dc != 0) {
        sign_rate_sum +=
            sign_rate(ctx, scan[0], dc < 0, hidden.is_hidden).value - Rate::bits(1).value;
    }
    out.levels = {.value = level_rate};
    out.signs = {.value = sign_rate_sum};
    out.escapes = {
        .value = escape_rates(
            ctx,
            block,
            eob,
            hidden,
            std::span{escape_rows}.first(static_cast<size_t>(rows)),
            mapped
        ),
    };
}

// Spec 5.20.7.27, forward skip coding branch; mirrors write_levels_fsc.
void forward_skip_rate(
    CoeffRateContext const& ctx,
    CoeffBlock const& block,
    int const bob,
    CoeffRate& out
) {
    CoeffRateTables const& t = *ctx.tables;
    std::span<int16_t const> const scan = ctx.scan.scan;
    auto const size_ctx = static_cast<size_t>(fsc_size_ctx(block.tx_size));
    auto const& base_bob = t.base_bob[size_ctx];
    auto const& base_idtx = t.base_idtx[size_ctx];
    auto const& br_idtx = t.br_idtx[size_ctx];
    auto const& idtx_sign = t.idtx_sign[size_ctx];
    // Left padded layout (see txb_context.hpp), filled as coded.
    LevelsBuffer levels{};
    std::array<int8_t, tx_pad_2d> signs{};
    auto const at = [&](int const pos) {
        int const index = (tx_pad_top * levels_stride(ctx.bwl)) + padded_idx_left(pos, ctx.bwl);
        return static_cast<size_t>(index);
    };
    int32_t level_rate = 0;
    for (int c = bob; c < ctx.seg_eob; ++c) {
        int const pos = scan[static_cast<size_t>(c)];
        int const coded =
            std::min(std::abs(block.coeffs[static_cast<size_t>(pos)]), max_base_br_range);
        if (c == bob) {
            auto const b = static_cast<size_t>(base_ctx_bob(ctx.bwl, ctx.height, c));
            level_rate += row_rate(base_bob[b], std::min(coded, 3) - 1).value;
        } else {
            auto const b = static_cast<size_t>(nz_mag_skip(levels, pos, ctx.bwl));
            level_rate += row_rate(base_idtx[b], std::min(coded, 3)).value;
        }
        if (coded > num_base_levels) {
            auto const b = static_cast<size_t>(br_ctx_skip(levels, pos, ctx.bwl));
            level_rate += row_rate(br_idtx[b], coded - 3).value;
        }
        levels[at(pos)] = static_cast<uint8_t>(coded);
    }
    int32_t sign_rate_sum = 0;
    int32_t escape_rate_sum = 0;
    int hr_level_avg = 0;
    for (int c = bob; c < ctx.seg_eob; ++c) {
        int const pos = scan[static_cast<size_t>(c)];
        int32_t const coeff = block.coeffs[static_cast<size_t>(pos)];
        if (coeff == 0) {
            continue;
        }
        auto const s = static_cast<size_t>(sign_ctx_skip(signs, levels, pos, ctx.bwl));
        sign_rate_sum += row_rate(idtx_sign[s], coeff < 0 ? 1 : 0).value;
        signs[at(pos)] = static_cast<int8_t>(coeff < 0 ? -1 : 1);
        SplitLevel const split = split_level(std::abs(coeff), max_base_br_range, false);
        if (split.escape >= 0) {
            escape_rate_sum += escape_rate(split.escape, hr_level_avg).value;
            hr_level_avg = (split.escape + hr_level_avg) >> 1;
        }
    }
    out.levels = {.value = level_rate};
    out.signs = {.value = sign_rate_sum};
    out.escapes = {.value = escape_rate_sum};
}

} // namespace

void symbol_rates(
    std::span<CdfProb const> const cdf,
    int const nsymbs,
    std::span<uint16_t> const rates
) {
    int previous = scaled_prob_top;
    for (int s = 0; s < nsymbs; ++s) {
        int const current = scaled_icdf(cdf, s, nsymbs);
        rates[static_cast<size_t>(s)] = prob_rate_table[static_cast<size_t>(previous - current)];
        previous = current;
    }
}

Rate partition_rate(FrameContext& fc, PartitionSyntax const& syntax, Adaptation const adaptation) {
    CostCounter counter(adaptation);
    write_partition(counter, fc, syntax);
    return counter.rate();
}

Rate intra_mode_info_rate(
    FrameContext& fc,
    IntraBlockSyntax const& block,
    Adaptation const adaptation
) {
    CostCounter counter(adaptation);
    write_intra_frame_mode_info(counter, fc, block);
    return counter.rate();
}

Rate inter_frame_mode_info_rate(
    FrameContext& fc,
    InterBlockSyntax const& block,
    Adaptation const adaptation
) {
    CostCounter counter(adaptation);
    write_inter_frame_mode_info(counter, fc, block);
    return counter.rate();
}

Rate mv_difference_rate(NmvContext& nmvc, Mv const diff, MvPrecision const precision) {
    CostCounter counter(Adaptation::Frozen);
    write_mv_magnitudes(counter, nmvc, diff, precision, false);
    return counter.rate();
}

Rate palette_tokens_rate(
    FrameContext& fc,
    PaletteTokensSyntax const& block,
    ColorMap const& map,
    Adaptation const adaptation
) {
    CostCounter counter(adaptation);
    write_palette_tokens(counter, fc, block, map);
    return counter.rate();
}

Rate block_tx_size_rate(FrameContext& fc, BlockTxSyntax const& block, Adaptation const adaptation) {
    CostCounter counter(adaptation);
    write_block_tx_size(counter, fc, block);
    return counter.rate();
}

Rate transform_type_rate(
    FrameContext& fc,
    TxTypeSyntax const& syntax,
    int const eob,
    Adaptation const adaptation
) {
    CostCounter counter(adaptation);
    write_transform_type(counter, fc, syntax, eob);
    return counter.rate();
}

Rate cctx_type_rate(
    FrameContext& fc,
    CctxContext const& ctx,
    CctxType const type,
    int const eob,
    Adaptation const adaptation
) {
    CostCounter counter(adaptation);
    write_cctx_type(counter, fc, ctx, type, eob);
    return counter.rate();
}

int CoeffRateTables::refresh(FrameContext const& fc) {
    int rebuilt = 0;
    // A CDF of zeros equals the initial `seen_`, so the first call cannot rely on the comparison.
    bool const all = !built_;
    built_ = true;
    auto const sync = [&](auto const member, auto& rows) {
        rebuilt += refresh_rows(fc.*member, seen_.*member, rows, all);
    };
    sync(&FrameContext::txb_skip_cdf, txb_skip);
    sync(&FrameContext::v_txb_skip_cdf, v_txb_skip);
    sync(&FrameContext::eob_extra_cdf, eob_extra);
    sync(&FrameContext::dc_sign_cdf, dc_sign);
    sync(&FrameContext::eob_flag_cdf16, eob_flag16);
    sync(&FrameContext::eob_flag_cdf32, eob_flag32);
    sync(&FrameContext::eob_flag_cdf64, eob_flag64);
    sync(&FrameContext::eob_flag_cdf128, eob_flag128);
    sync(&FrameContext::eob_flag_cdf256, eob_flag256);
    sync(&FrameContext::eob_flag_cdf512, eob_flag512);
    sync(&FrameContext::eob_flag_cdf1024, eob_flag1024);
    sync(&FrameContext::coeff_base_lf_cdf, base_lf);
    sync(&FrameContext::coeff_base_lf_eob_cdf, base_lf_eob);
    sync(&FrameContext::coeff_base_cdf, base);
    sync(&FrameContext::coeff_base_eob_cdf, base_eob);
    sync(&FrameContext::coeff_br_lf_cdf, br_lf);
    sync(&FrameContext::coeff_br_cdf, br);
    sync(&FrameContext::coeff_base_lf_uv_cdf, base_lf_uv);
    sync(&FrameContext::coeff_base_lf_eob_uv_cdf, base_lf_eob_uv);
    sync(&FrameContext::coeff_base_uv_cdf, base_uv);
    sync(&FrameContext::coeff_base_eob_uv_cdf, base_eob_uv);
    sync(&FrameContext::coeff_br_uv_cdf, br_uv);
    sync(&FrameContext::idtx_sign_cdf, idtx_sign);
    sync(&FrameContext::coeff_base_cdf_idtx, base_idtx);
    sync(&FrameContext::coeff_br_cdf_idtx, br_idtx);
    sync(&FrameContext::coeff_base_bob_cdf, base_bob);
    sync(&FrameContext::coeff_base_ph_cdf, base_ph);
    return rebuilt;
}

// AV2 spec 8.3.2 (`all_zero`, `dc_sign`, the end of block CDFs). Mirrors
// write_all_zero_and_eob and write_eob.
CoeffRateContext coeff_rate_context(CoeffRateTables const& tables, CoeffBlock const& block) {
    CoeffCodingFlags const& flags = block.flags;
    CoeffRateContext ctx;
    ctx.tables = &tables;
    ctx.scan = scan_order(block.tx_size, block.tx_type);
    ctx.bwl = txb_bwl(block.tx_size);
    ctx.height = txb_height(block.tx_size);
    ctx.seg_eob = ctx.height << ctx.bwl;
    ctx.plane = block.plane;
    ctx.cls = tx_class(block.tx_type);
    ctx.txs_ctx = tx_size_ctx(block.tx_size);
    ctx.use_fsc = uses_fsc(block);
    ctx.use_tcq = uses_tcq(block);
    TxbCtx const txb = txb_ctx(
        block.plane_bsize,
        block.tx_size,
        block.plane,
        block.neighbours,
        flags.fsc_mode && flags.enable_fsc,
        block.eob_u_nonzero
    );
    auto const skip_ctx = static_cast<size_t>(txb.txb_skip_ctx);
    if (block.plane == 2) {
        ctx.all_zero = tables.v_txb_skip[skip_ctx];
    } else {
        auto const pred_ctx = static_cast<size_t>(flags.is_inter || flags.fsc_mode);
        ctx.all_zero = tables.txb_skip[pred_ctx][static_cast<size_t>(ctx.txs_ctx)][skip_ctx];
    }
    ctx.dc_sign_ctx = txb.dc_sign_ctx;
    ctx.eob_ctx = block.plane > 0 ? 2 : static_cast<int>(flags.is_inter);
    ctx.eob_multisize = eob_multisize(block.tx_size);
    return ctx;
}

Rate eob_rate(CoeffRateContext const& ctx, int const eob) {
    CoeffRateTables const& t = *ctx.tables;
    auto const e = static_cast<size_t>(ctx.eob_ctx);
    int const pt = eob_pos_token(eob);
    Rate r;
    switch (ctx.eob_multisize) {
    case 0:
        r = row_rate(t.eob_flag16[e], pt - 1);
        break;
    case 1:
        r = row_rate(t.eob_flag32[e], pt - 1);
        break;
    case 2:
        r = row_rate(t.eob_flag64[e], pt - 1);
        break;
    case 3:
        r = row_rate(t.eob_flag128[e], pt - 1);
        break;
    default: {
        int const low = std::min(pt - 1, eob_pt_index_count - 1);
        if (ctx.eob_multisize == 4) {
            r = row_rate(t.eob_flag256[e], low);
        } else if (ctx.eob_multisize == 5) {
            r = row_rate(t.eob_flag512[e], low);
        } else {
            r = row_rate(t.eob_flag1024[e], low);
        }
        if (low == eob_pt_index_count - 1) {
            r += Rate::bits(ctx.eob_multisize == 4 ? 1 : 2);
        }
        break;
    }
    }
    int const offset_bits = eob_offset_bits[static_cast<size_t>(pt)];
    if (offset_bits > 0) {
        int const extra = eob - eob_group_start[static_cast<size_t>(pt)];
        r += row_rate(t.eob_extra, (extra >> (offset_bits - 1)) & 1);
        r += Rate::bits(offset_bits - 1);
    }
    return r;
}

CoeffRate coeff_rate(CoeffRateContext const& ctx, CoeffBlock const& block) {
    return coeff_rate(ctx, block, non_zero_range(block.coeffs, ctx.scan));
}

CoeffRate coeff_rate(
    CoeffRateContext const& ctx,
    CoeffBlock const& block,
    NonZeroRange const nz,
    LevelMapRateFn const level_map_rate,
    std::span<uint8_t const> const quantizer
) {
    CoeffRate out;
    if (nz.end == 0) {
        out.all_zero = {.value = ctx.all_zero[1]};
        return out;
    }
    out.all_zero = {.value = ctx.all_zero[0]};
    if (ctx.use_fsc) {
        out.eob = eob_rate(ctx, ctx.seg_eob - nz.first);
        forward_skip_rate(ctx, block, nz.first, out);
    } else {
        out.eob = eob_rate(ctx, nz.end);
        if (level_map_rate != nullptr && ctx.cls == TxClass::Class2d) {
            reverse_scan_rate_by_map(ctx, block, nz.end, level_map_rate, quantizer, out);
        } else {
            reverse_scan_rate(ctx, block, nz.end, out);
        }
    }
    return out;
}

CoeffRate coeff_rate(CoeffRateTables const& tables, CoeffBlock const& block) {
    return coeff_rate(coeff_rate_context(tables, block), block);
}

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)

// NOLINTEND(bugprone-signed-bitwise)
