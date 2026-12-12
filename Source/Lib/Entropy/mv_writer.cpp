#include "Entropy/mv_writer.hpp"

#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/mv_rate.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <span>

// Shifts and masks below work on non-negative values: magnitudes, shell indices, class counts
// and the sign parity.
// NOLINTBEGIN(bugprone-signed-bitwise)

namespace nyav2 {

namespace {

using enum PredictionMode;

// MV_JOINT_* (6.19.7.18): bit 1 is a non-zero row, bit 0 a non-zero col.
constexpr int mv_joint_count = 4;
// MAX_COL_TRUNCATED_UNARY_VAL, NUM_CTX_COL_MV_INDEX.
constexpr int max_col_truncated_unary = 2;
constexpr int col_mv_index_contexts = 4;
// The 8.3.2 pb_mv_precision CDF row for FrameMvPrecision HalfPel.
constexpr int pb_mv_precision_symbols = 3;

// NS(n) (4.10.10): `value` below `n`.
template<class Encoder>
void write_ns(Encoder& encoder, uint32_t const n, uint32_t const value) NY_PRE(n >= 1) NY_PRE(
    value < n
) {
    int const w = std::bit_width(n); // FloorLog2( n ) + 1
    uint32_t const m = (uint32_t{1} << static_cast<unsigned>(w)) - n;
    if (value < m) {
        encoder.encode_literal(value, w - 1);
        return;
    }
    encoder.encode_literal(m + ((value - m) >> 1U), w - 1);
    encoder.encode_bypass_bool(((value - m) & 1U) != 0);
}

[[nodiscard]] NmvContext& nmv_context(FrameContext& fc, MvContext const context) {
    return context == MvContext::Inter ? fc.nmvc : fc.ndvc;
}

// Index of |component| in Amvd_Index_To_Mvd, or -1.
[[nodiscard]] int amvd_index(int32_t const component) {
    int32_t const magnitude = component < 0 ? -component : component;
    auto const* const it = std::ranges::find(amvd_index_to_mvd, magnitude);
    return it == amvd_index_to_mvd.end()
               ? -1
               : static_cast<int>(std::distance(amvd_index_to_mvd.begin(), it));
}

// 5.20.7.20, IsAdaptiveMvd branch, and 5.20.7.21.
template<class Encoder>
void write_adaptive_magnitudes(Encoder& encoder, NmvContext& ctx, Mv const diff) {
    int const joint = (diff.row != 0 ? 2 : 0) | (diff.col != 0 ? 1 : 0);
    encoder.encode_symbol(joint, ctx.amvd_joints_cdf, mv_joint_count);
    if (diff.row != 0) {
        encoder.encode_symbol(amvd_index(diff.row), ctx.comps[0].amvd_indices_cdf, max_amvd_index);
    }
    if (diff.col != 0) {
        encoder.encode_symbol(amvd_index(diff.col), ctx.comps[1].amvd_indices_cdf, max_amvd_index);
    }
}

// shell_set, shell_class and joint_shell_last_two_classes for `shell_class`.
template<class Encoder>
void write_shell_class(
    Encoder& encoder,
    NmvContext& ctx,
    int const shell_class,
    MvPrecision const precision
) {
    auto const p = static_cast<size_t>(to_int(precision));
    int const classes = shell_class_count(precision);
    int const first_set = classes >> 1; // (11 + MvPrecision) >> 1
    if (shell_class < first_set) {
        encoder.encode_flag(false, ctx.joint_shell_set_cdf);
        encoder.encode_symbol(shell_class, ctx.joint_shell_class_cdf_0[p], first_set);
        return;
    }
    encoder.encode_flag(true, ctx.joint_shell_set_cdf);
    int const second_set = classes - first_set;
    if (precision != MvPrecision::EighthPel) {
        encoder.encode_symbol(shell_class - first_set, ctx.joint_shell_class_cdf_1[p], second_set);
        return;
    }
    // The last two classes share the last symbol; a flag tells them apart.
    int const last_shared = second_set - 2;
    int const coded = std::min(shell_class - first_set, last_shared);
    encoder.encode_symbol(coded, ctx.joint_shell_class_cdf_1[p], second_set - 1);
    if (coded == last_shared) {
        encoder.encode_flag(
            shell_class - first_set > last_shared,
            ctx.joint_shell_last_two_classes_cdf
        );
    }
}

// shellClassOffset: shell_offset_low_class, shell_offset_class2(_high) or
// shell_offset_other_class.
template<class Encoder>
void write_shell_offset(
    Encoder& encoder,
    NmvContext& ctx,
    int const shell_class,
    int const offset
) {
    if (shell_class < 2) {
        encoder.encode_flag(
            offset != 0,
            ctx.shell_offset_low_class_cdf[static_cast<size_t>(shell_class)]
        );
        return;
    }
    if (shell_class == 2) {
        // Truncated unary over 0 to 3: the first bin adaptive, the rest bypass.
        encoder.encode_flag(offset != 0, ctx.shell_offset_class2_cdf);
        for (int i = 1; i < 3 && offset >= i; ++i) {
            encoder.encode_bypass_bool(offset != i);
        }
        return;
    }
    for (int i = 0; i < shell_class; ++i) {
        encoder.encode_flag(
            ((offset >> i) & 1) != 0,
            ctx.shell_offset_other_class_cdf[0][static_cast<size_t>(i)]
        );
    }
}

// col_mv_greater, col_remainder and col_mv_index: which split of `shell_index` into row + col.
template<class Encoder>
void write_col(
    Encoder& encoder,
    NmvContext& ctx,
    int const shell_index,
    int const shell_class,
    int const col
) {
    int const max_pair = shell_index >> 1; // maximumPairIndex
    int const pair = col <= max_pair ? col : shell_index - col;
    if (max_pair > 0) {
        int const coded = std::min(pair, max_col_truncated_unary);
        int const bins = std::min(max_pair, max_col_truncated_unary);
        for (int i = 0; i < bins; ++i) {
            encoder.encode_flag(coded != i, ctx.col_mv_greater_flags_cdf[static_cast<size_t>(i)]);
            if (coded == i) {
                break;
            }
        }
        if (max_pair > max_col_truncated_unary && pair >= max_col_truncated_unary) {
            write_ns(
                encoder,
                static_cast<uint32_t>(max_pair - 1),
                static_cast<uint32_t>(pair - max_col_truncated_unary)
            );
        }
    }
    bool const skip_col_bit = pair == max_pair && (shell_index & 1) == 0;
    if (!skip_col_bit) {
        auto const ctx_index =
            static_cast<size_t>(std::min(shell_class, col_mv_index_contexts - 1));
        encoder.encode_flag(col > max_pair, ctx.col_mv_index_cdf[ctx_index]);
    }
}

[[nodiscard]] int threshold(MvdSyntax const& syntax) {
    return syntax.new_new ? 4 : 1;
}

} // namespace

bool mv_difference_codable(Mv const diff, MvPrecision const precision, bool const adaptive) {
    if (adaptive) {
        return (diff.row == 0 || amvd_index(diff.row) >= 0)
               && (diff.col == 0 || amvd_index(diff.col) >= 0);
    }
    if (!is_precision_compliant(diff, precision)) {
        return false;
    }
    int const shift = precision_shift(precision);
    int64_t const shell_index =
        (std::abs(int64_t{diff.row}) >> shift) + (std::abs(int64_t{diff.col}) >> shift);
    return shell_index < (int64_t{1} << shell_class_count(precision));
}

Mv mv_difference(Mv const mv, Mv const pred, MvPrecision const precision, bool const adaptive) {
    Mv const base =
        !adaptive && precision < MvPrecision::HalfPel ? lower_mv_precision(pred, precision) : pred;
    return {.row = mv.row - base.row, .col = mv.col - base.col};
}

template<class Encoder>
void write_mv_magnitudes(
    Encoder& encoder,
    NmvContext& ctx,
    Mv const diff,
    MvPrecision const precision,
    bool const adaptive
) {
    if (adaptive) {
        write_adaptive_magnitudes(encoder, ctx, diff);
        return;
    }
    int const shift = precision_shift(precision);
    int const row = std::abs(diff.row) >> shift;
    int const col = std::abs(diff.col) >> shift;
    int const shell_index = row + col;
    int const shell_class =
        shell_index < 2 ? 0 : std::bit_width(static_cast<unsigned>(shell_index)) - 1;
    int const offset = shell_index - (shell_class == 0 ? 0 : 1 << shell_class);
    write_shell_class(encoder, ctx, shell_class, precision);
    write_shell_offset(encoder, ctx, shell_class, offset);
    if (shell_index > 0) {
        write_col(encoder, ctx, shell_index, shell_class, col);
    }
}

MvMagnitudeRates::MvMagnitudeRates(NmvContext& context, MvPrecision const precision)
    : context_(context)
    , precision_(precision) {
    auto const& flags = context.col_mv_greater_flags_cdf;
    pair_[1][0] = symbol_rate(flags[0], 0, 2);
    pair_[2][0] = pair_[1][0];
    pair_[1][1] = symbol_rate(flags[0], 1, 2);
    pair_[2][1] = pair_[1][1] + symbol_rate(flags[1], 0, 2);
    pair_[2][2] = pair_[1][1] + symbol_rate(flags[1], 1, 2);
    for (size_t i = 0; i < direction_.size(); ++i) {
        direction_[i][0] = symbol_rate(context.col_mv_index_cdf[i], 0, 2);
        direction_[i][1] = symbol_rate(context.col_mv_index_cdf[i], 1, 2);
        // Equal magnitudes omit col_mv_index.
    }
}

Rate MvMagnitudeRates::rate(Mv const diff) {
    if (!is_precision_compliant(diff, precision_)) {
        return Rate::bits(64);
    }
    int const shift = precision_shift(precision_);
    auto const row = std::abs(int64_t{diff.row}) >> shift;
    auto const col = std::abs(int64_t{diff.col}) >> shift;
    if (row + col >= static_cast<int64_t>(shells_.size())) {
        return row + col < (int64_t{1} << shell_class_count(precision_))
                   ? mv_difference_rate(context_, diff, precision_)
                   : Rate::bits(64);
    }
    auto const r = static_cast<unsigned>(row);
    auto const c = static_cast<unsigned>(col);
    if (r >= side || c >= side) {
        return split_rate(r, c);
    }
    // Every shell codes at least one flag with nonzero cost.
    Rate& cached = small_[r][c];
    if (cached.value == 0) {
        cached = split_rate(r, c);
    }
    return cached;
}

Rate MvMagnitudeRates::split_rate(unsigned const row, unsigned const col) {
    unsigned const shell = row + col;
    int const cls = std::bit_width(shell | 1U) - 1;
    Rate& base = shells_[shell];
    if (base.value == 0) {
        CostCounter counter;
        write_shell_class(counter, context_, cls, precision_);
        write_shell_offset(
            counter,
            context_,
            cls,
            static_cast<int>(shell) - (cls > 0 ? 1 << cls : 0)
        );
        base = counter.rate();
    }
    unsigned const half = shell / 2;
    unsigned const pair = std::min(row, col);
    Rate cost = base + pair_[std::min(half, 2U)][std::min(pair, 2U)];
    if (half > 2 && pair >= 2) {
        // NS(half - 1) codes pair - 2. Values below the cutoff use one bit less.
        int const width = std::bit_width(half - 1);
        unsigned const cutoff = (1U << width) - (half - 1);
        cost += Rate::bits(width - int{pair - 2 < cutoff});
    }
    return cost
           + direction_[static_cast<size_t>(std::min(cls, 3))]
                       [row == col ? 2U : unsigned{col > row}];
}

std::optional<DerivedSign> derived_sign(MvdSyntax const& syntax) {
    if (!syntax.sign_derivation_allowed) {
        return std::nullopt;
    }
    int const shift = precision_shift(syntax.precision);
    int nonzero = 0;
    uint32_t sum = 0; // lastSign; only its parity is read
    DerivedSign last;
    for (size_t i = 0; i < syntax.diffs.size(); ++i) {
        std::optional<Mv> const& diff = syntax.diffs[i];
        if (!diff.has_value()) {
            continue;
        }
        std::array<int32_t, 2> const components{diff->row, diff->col};
        for (size_t comp = 0; comp < 2; ++comp) {
            if (components[comp] == 0) {
                continue;
            }
            last = {
                .list = static_cast<int>(i),
                .component = static_cast<int>(comp),
                .negative = components[comp] < 0,
            };
            sum += static_cast<uint32_t>(std::abs(components[comp]) >> shift);
            ++nonzero;
        }
    }
    if (nonzero < threshold(syntax)) {
        return std::nullopt;
    }
    last.negative = (sum & 1U) != 0;
    return last;
}

bool mvd_syntax_codable(MvdSyntax const& syntax) {
    if (syntax.adaptive && syntax.context != MvContext::Inter) {
        return false;
    }
    for (std::optional<Mv> const& diff : syntax.diffs) {
        if (diff && !mv_difference_codable(*diff, syntax.precision, syntax.adaptive)) {
            return false;
        }
    }
    std::optional<DerivedSign> const derived = derived_sign(syntax);
    if (!derived) {
        return true;
    }
    std::optional<Mv> const& diff = syntax.diffs[static_cast<size_t>(derived->list)];
    if (!diff.has_value()) {
        return false;
    }
    int32_t const component = derived->component == 0 ? diff->row : diff->col;
    return (component < 0) == derived->negative;
}

template<class Encoder>
void write_mv_differences(Encoder& encoder, FrameContext& fc, MvdSyntax const& syntax) {
    NmvContext& ctx = nmv_context(fc, syntax.context);
    for (std::optional<Mv> const& diff : syntax.diffs) {
        if (diff) {
            write_mv_magnitudes(encoder, ctx, *diff, syntax.precision, syntax.adaptive);
        }
    }
    std::optional<DerivedSign> const derived = derived_sign(syntax);
    for (int i = 0; i < std::ssize(syntax.diffs); ++i) {
        std::optional<Mv> const& diff = syntax.diffs[static_cast<size_t>(i)];
        if (!diff.has_value()) {
            continue;
        }
        std::array<int32_t, 2> const components{diff->row, diff->col};
        for (int comp = 0; comp < 2; ++comp) {
            if (components[static_cast<size_t>(comp)] == 0) {
                continue;
            }
            if (derived && derived->list == i && derived->component == comp) {
                continue;
            }
            encoder.encode_bypass_bool(components[static_cast<size_t>(comp)] < 0); // mv_sign
        }
    }
}

bool has_newmv(PredictionMode const mode) {
    switch (mode) {
    case NewMv:
    case NewNewMv:
    case NearNewMv:
    case NewNearMv:
    case WarpNewMv:
    case JointNewMv:
    case NewNewMvOptflow:
    case NearNewMvOptflow:
    case NewNearMvOptflow:
    case JointNewMvOptflow:
        return true;
    default:
        return false;
    }
}

bool has_nearmv(PredictionMode const mode) {
    switch (mode) {
    case NearMv:
    case NearNearMv:
    case NearNewMv:
    case NewNearMv:
    case NearNearMvOptflow:
    case NearNewMvOptflow:
    case NewNearMvOptflow:
        return true;
    default:
        return false;
    }
}

bool mvd_sign_derivation_allowed(SignDerivationInputs const& in) {
    if (in.use_intrabc || !in.enable_mvd_sign_derive || !in.simple_motion || in.adaptive_mvd
        || in.skip_mode || in.allow_screen_content_tools
        || in.frame_precision > MvPrecision::QuarterPel || in.precision >= MvPrecision::QuarterPel
        || has_nearmv(in.mode)) {
        return false;
    }
    return !in.compound || in.ref_mv_idx == 0;
}

bool amvd_allowed(bool const enable_adaptive_mvd, PredictionMode const mode) {
    if (!enable_adaptive_mvd) {
        return false;
    }
    switch (mode) {
    case NewMv:
    case NewNewMv:
    case NearNewMv:
    case NewNearMv:
    case JointNewMv:
    case NewNewMvOptflow:
    case NearNewMvOptflow:
    case NewNearMvOptflow:
    case JointNewMvOptflow:
        return true;
    default:
        return false;
    }
}

int amvd_cdf_index(PredictionMode const mode) {
    switch (mode) {
    case NearNewMv:
        return 0;
    case NewNearMv:
        return 1;
    case NearNewMvOptflow:
        return 2;
    case NewNearMvOptflow:
        return 3;
    case NewMv:
        return 4;
    case JointNewMv:
        return 5;
    case JointNewMvOptflow:
        return 6;
    case NewNewMv:
        return 7;
    default:
        return 8; // NEW_NEWMV with use_optflow
    }
}

int amvd_context(std::span<AmvdNeighbour const> const neighbours, int const ref_frame) {
    return static_cast<int>(std::ranges::count_if(neighbours, [&](AmvdNeighbour const& n) {
        return n.ref_frame == ref_frame && n.use_amvd;
    }));
}

template<class Encoder>
void write_use_amvd(
    Encoder& encoder,
    FrameContext& fc,
    PredictionMode const mode,
    bool const use_amvd,
    int const context
) {
    encoder.encode_flag(
        use_amvd,
        fc.amvd_mode_cdf[static_cast<size_t>(amvd_cdf_index(mode))][static_cast<size_t>(context)]
    );
}

bool mv_precision_coded(bool const flex_mvres, PredictionMode const mode, bool const adaptive_mvd) {
    return !adaptive_mvd && flex_mvres && has_newmv(mode);
}

MvPrecision precision_from_pb_index(MvPrecision const frame, int const pb_mv_precision) {
    // adjustedPrecision, which skips TwoPel.
    using enum MvPrecision;
    constexpr std::array<MvPrecision, mv_precision_count> by_value{
        EightPel,
        FourPel,
        TwoPel,
        OnePel,
        HalfPel,
        QuarterPel,
        EighthPel,
    };
    int const adjusted = std::max(to_int(OnePel), to_int(frame) - 2) - pb_mv_precision;
    return by_value[static_cast<size_t>(adjusted <= to_int(TwoPel) ? adjusted - 1 : adjusted)];
}

bool per_block_precision_codable(MvPrecision const frame, MvPrecision const precision) {
    return is_valid(frame) && is_valid(precision) && frame >= MvPrecision::HalfPel
           && block_precision_allowed(frame, precision);
}

bool block_precision_allowed(MvPrecision const frame, MvPrecision const precision) {
    if (precision == frame) {
        return true;
    }
    if (frame < MvPrecision::HalfPel) {
        return false;
    }
    for (int i = 0; i < pb_mv_precision_symbols; ++i) {
        if (precision_from_pb_index(frame, i) == precision) {
            return true;
        }
    }
    return false;
}

int pb_index_from_precision(MvPrecision const frame, MvPrecision const precision) {
    int index = 0;
    while (precision_from_pb_index(frame, index) != precision) {
        ++index;
    }
    return index;
}

int most_probable_precision_context(std::span<PrecisionNeighbour const> const neighbours) {
    return static_cast<int>(std::ranges::count_if(neighbours, [](PrecisionNeighbour const& n) {
        return n.use_most_probable_precision;
    }));
}

int pb_mv_precision_context(
    std::span<PrecisionNeighbour const> const neighbours,
    MvPrecision const frame
) {
    return std::ranges::any_of(
               neighbours,
               [&](PrecisionNeighbour const& n) {
                   return n.precision < frame;
               }
           )
               ? 1
               : 0;
}

template<class Encoder>
void write_mv_precision(
    Encoder& encoder,
    FrameContext& fc,
    MvPrecision const frame,
    MvPrecision const precision,
    std::span<PrecisionNeighbour const> const neighbours
) {
    bool const most_probable = precision == frame;
    auto const mpp_ctx = static_cast<size_t>(most_probable_precision_context(neighbours));
    encoder.encode_flag(most_probable, fc.pb_mv_mpp_flag_cdf[mpp_ctx]);
    if (most_probable) {
        return;
    }
    auto const down_ctx = static_cast<size_t>(pb_mv_precision_context(neighbours, frame));
    auto const row = static_cast<size_t>(to_int(frame) - to_int(MvPrecision::HalfPel));
    encoder.encode_symbol(
        pb_index_from_precision(frame, precision),
        fc.pb_mv_precision_cdf[down_ctx][row],
        pb_mv_precision_symbols
    );
}

int morph_pred_context(std::span<bool const> const neighbour_morph_preds) {
    return static_cast<int>(std::ranges::count(neighbour_morph_preds, true));
}

bool intrabc_syntax_codable(IntrabcSyntax const& block) {
    IntrabcTools const& tools = block.tools;
    if (tools.max_bvp_drl_bits < 1 || tools.max_bvp_drl_bits >= max_ref_bv_stack_size) {
        return false;
    }
    if (block.ref_mv_idx < 0 || block.ref_mv_idx > tools.max_bvp_drl_bits) {
        return false;
    }
    if (block.morph_context < 0 || block.morph_context > 2
        || (block.morph_pred && !tools.morph_pred_allowed)) {
        return false;
    }
    bool const precision_coded = !block.intrabc_mode && !tools.force_integer_mv;
    MvPrecision const default_precision =
        tools.force_integer_mv ? MvPrecision::OnePel : MvPrecision::QuarterPel;
    if (precision_coded
            ? block.precision != MvPrecision::OnePel && block.precision != MvPrecision::QuarterPel
            : block.precision != default_precision) {
        return false;
    }
    return block.intrabc_mode || mv_difference_codable(block.diff, block.precision, false);
}

template<class Encoder>
void write_intrabc_info(Encoder& encoder, FrameContext& fc, IntrabcSyntax const& block) {
    IntrabcTools const& tools = block.tools;
    encoder.encode_flag(block.intrabc_mode, fc.intrabc_mode_cdf);
    for (int idx = 0; idx < tools.max_bvp_drl_bits; ++idx) {
        encoder.encode_bypass_bool(block.ref_mv_idx != idx); // intrabc_drl_mode
        if (block.ref_mv_idx == idx) {
            break;
        }
    }
    if (!block.intrabc_mode && !tools.force_integer_mv) {
        encoder.encode_flag(
            block.precision == MvPrecision::QuarterPel,
            fc.intrabc_bv_precision_cdf[0]
        );
    }
    if (!block.intrabc_mode) {
        MvdSyntax const syntax{
            .diffs = {block.diff, std::nullopt},
            .precision = block.precision,
            .adaptive = false,
            .context = MvContext::IntraBlockCopy,
            .sign_derivation_allowed = false,
            .new_new = false,
        };
        write_mv_differences(encoder, fc, syntax);
    }
    if (tools.morph_pred_allowed) {
        encoder.encode_flag(
            block.morph_pred,
            fc.morph_pred_cdf[static_cast<size_t>(block.morph_context)]
        );
    }
}

template void write_mv_magnitudes<RangeEncoder>(RangeEncoder&, NmvContext&, Mv, MvPrecision, bool);
template void write_mv_magnitudes<CostCounter>(CostCounter&, NmvContext&, Mv, MvPrecision, bool);
template void write_mv_differences<RangeEncoder>(RangeEncoder&, FrameContext&, MvdSyntax const&);
template void write_mv_differences<CostCounter>(CostCounter&, FrameContext&, MvdSyntax const&);
template void write_use_amvd<RangeEncoder>(RangeEncoder&, FrameContext&, PredictionMode, bool, int);
template void write_use_amvd<CostCounter>(CostCounter&, FrameContext&, PredictionMode, bool, int);
template void write_mv_precision<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    MvPrecision,
    MvPrecision,
    std::span<PrecisionNeighbour const>
);
template void write_mv_precision<CostCounter>(
    CostCounter&,
    FrameContext&,
    MvPrecision,
    MvPrecision,
    std::span<PrecisionNeighbour const>
);
template void write_intrabc_info<RangeEncoder>(RangeEncoder&, FrameContext&, IntrabcSyntax const&);
template void write_intrabc_info<CostCounter>(CostCounter&, FrameContext&, IntrabcSyntax const&);

} // namespace nyav2

// NOLINTEND(bugprone-signed-bitwise)
