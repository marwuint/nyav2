#pragma once

#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/syntax_limits.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/range_encoder.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Motion vector difference syntax: AV2 spec 5.20.7.20 (read_mv), 5.20.7.21
// (read_mv_component), the coding half of 5.20.7.13 (assign_mv: which differences are read,
// their signs and the sign derivation), the use_amvd flag and the per-block precision of
// 5.20.7.6 (inter_block_mode_info), and the intra block copy syntax of 5.20.5.4
// (read_intrabc_info), with the CDF selection of 8.3.2.
//
// Differences are in 1/8 samples, signed. The writer does not predict vectors: the caller
// subtracts the predicted vector (see `mv_difference`) and passes the neighbour values the
// contexts read.

namespace nyav2 {

// MvCtx: which of the two sets of motion vector CDFs a difference uses.
enum class MvContext : uint8_t {
    Inter, // MvCtx 0, FrameContext::nmvc
    IntraBlockCopy, // MV_INTRABC_CONTEXT, FrameContext::ndvc
};

// MAX_AMVD_INDEX and Amvd_Index_To_Mvd (5.20.7.21): the magnitudes an adaptive difference
// component can take, in 1/8 samples.
inline constexpr int max_amvd_index = 8;
inline constexpr std::array<int32_t, max_amvd_index> amvd_index_to_mvd{
    2,
    4,
    6,
    8,
    16,
    32,
    64,
    128,
};

// MAX_REF_BV_STACK_SIZE: max_bvp_drl_bits_minus_1 + 1 is at most this minus one.

// Number of shell classes at a precision, 11 + MvPrecision (AVM get_default_num_shell_class).
// A difference whose scaled |row| + |col| is below 1 << classes is codable.
[[nodiscard]] constexpr int shell_class_count(MvPrecision const precision) NY_PRE(
    is_valid(precision)
) {
    return 11 + to_int(precision);
}

// Whether read_mv can produce `diff` (signs aside): with `adaptive` (IsAdaptiveMvd) each
// component is 0 or plus or minus an Amvd_Index_To_Mvd entry; otherwise both components are
// multiples of the precision's step and their scaled magnitudes sum below
// 1 << shell_class_count.
[[nodiscard]] bool mv_difference_codable(Mv diff, MvPrecision precision, bool adaptive) NY_PRE(
    is_valid(precision)
);

// The difference the encoder codes for vector `mv` from predicted vector `pred` (assign_mv):
// the prediction is first lowered to `precision` when that is coarser than half a sample and
// the block does not use the adaptive difference. Not for WARPMV with a difference, which never
// lowers its prediction.
[[nodiscard]] Mv mv_difference(Mv mv, Mv pred, MvPrecision precision, bool adaptive) NY_PRE(
    is_valid(precision)
);

// 5.20.7.20 and 5.20.7.21: the magnitudes of one difference, without its signs (which
// write_mv_differences codes after every difference of the block).
template<class Encoder>
void write_mv_magnitudes(
    Encoder& encoder,
    NmvContext& ctx,
    Mv diff,
    MvPrecision precision,
    bool adaptive
) NY_PRE(is_valid(precision)) NY_PRE(mv_difference_codable(diff, precision, adaptive));

// The differences of one block and how assign_mv reads them.
struct MvdSyntax {
    // diffMvs[ i ] for each list i with mvdRead[ i ] equal to 1; nullopt where the list reads no
    // difference (a NEAR or GLOBAL list, the projected list of JOINT_NEWMV).
    std::array<std::optional<Mv>, 2> diffs{};
    MvPrecision precision = MvPrecision::EighthPel; // MvPrecision
    bool adaptive = false; // IsAdaptiveMvd; only for MvContext::Inter
    MvContext context = MvContext::Inter; // MvCtx
    // is_mvd_sign_derive_allowed( isCompound ), see mvd_sign_derivation_allowed.
    bool sign_derivation_allowed = false;
    // YMode is NEW_NEWMV: the derivation then needs four non-zero components instead of one.
    bool new_new = false;
};

// The sign assign_mv derives instead of reading: the last non-zero component in coding order
// takes the parity of the sum of the scaled magnitudes.
struct DerivedSign {
    int list = 0;
    int component = 0; // 0 row, 1 col
    bool negative = false;
};

[[nodiscard]] std::optional<DerivedSign> derived_sign(MvdSyntax const& syntax) NY_PRE(
    is_valid(syntax.precision)
);

// Whether every difference is codable, the adaptive difference is used for MvContext::Inter
// only, and the derived sign, if any, is the difference's own sign. An encoder whose choice fails
// the second test must change a difference (for example move the last non-zero component by one
// step), or the decoder reconstructs another vector.
[[nodiscard]] bool mvd_syntax_codable(MvdSyntax const& syntax) NY_PRE(is_valid(syntax.precision));

// 5.20.7.13: every read_mv of the block, then the mv_sign of each non-zero component except
// a derived one.
template<class Encoder>
void write_mv_differences(Encoder& encoder, FrameContext& fc, MvdSyntax const& syntax) NY_PRE(
    is_valid(syntax.precision)
) NY_PRE(mvd_syntax_codable(syntax));

// The values is_mvd_sign_derive_allowed (5.20.7.13) reads.
struct SignDerivationInputs {
    bool use_intrabc = false;
    bool enable_mvd_sign_derive = false; // sequence header
    bool simple_motion = true; // motion_mode == SIMPLE
    bool adaptive_mvd = false; // IsAdaptiveMvd
    bool skip_mode = false;
    bool allow_screen_content_tools = false;
    MvPrecision frame_precision = MvPrecision::EighthPel; // FrameMvPrecision
    MvPrecision precision = MvPrecision::EighthPel; // MvPrecision
    // YMode. The *Optflow values are the spec's mode with use_optflow 1.
    PredictionMode mode = PredictionMode::NewMv;
    bool compound = false; // isCompound
    int ref_mv_idx = 0; // RefMvIdx
};

// 5.20.7.13 is_mvd_sign_derive_allowed.
[[nodiscard]] bool mvd_sign_derivation_allowed(SignDerivationInputs const& in) NY_PRE(
    is_valid(in.frame_precision) && is_valid(in.precision)
) NY_PRE(is_valid(in.mode));

// 5.20.7.6 has_newmv and has_nearmv; the *Optflow modes count as their base mode.
[[nodiscard]] bool has_newmv(PredictionMode mode) NY_PRE(is_valid(mode));
[[nodiscard]] bool has_nearmv(PredictionMode mode) NY_PRE(is_valid(mode));

// 5.20.7.6 allow_amvd_mode: whether the block codes use_amvd.
[[nodiscard]] bool amvd_allowed(bool enable_adaptive_mvd, PredictionMode mode) NY_PRE(
    is_valid(mode)
);

// 8.3.2 use_amvd: the first index of TileUseAmvdCdf.
[[nodiscard]] int amvd_cdf_index(PredictionMode mode) NY_PRE(amvd_allowed(true, mode));

// What the use_amvd context reads from one entry of NPosBuf: NRefFrame[ n ][ 0 ] and
// UsesAmvds. `ref_frame` is any numbering of RefFrame[ 0 ] the caller uses consistently.
struct AmvdNeighbour {
    int ref_frame = -1;
    bool use_amvd = false;
};

// 8.3.2 use_amvd: the neighbours (NNumBuf, at most two) with the block's RefFrame[ 0 ] that
// use the adaptive difference.
[[nodiscard]] int amvd_context(std::span<AmvdNeighbour const> neighbours, int ref_frame) NY_PRE(
    neighbours.size() <= 2
);

// 5.20.7.6 use_amvd.
template<class Encoder>
void write_use_amvd(
    Encoder& encoder,
    FrameContext& fc,
    PredictionMode mode,
    bool use_amvd,
    int context
) NY_PRE(amvd_allowed(true, mode)) NY_PRE(context >= 0 && context <= 2);

// What the precision contexts read from one entry of NPos: UseMostProbablePrecisions and
// MvPrecisions (5.20.4.1). An intra block stores 0 and FrameMvPrecision.
struct PrecisionNeighbour {
    bool use_most_probable_precision = false;
    MvPrecision precision = MvPrecision::EighthPel;
};

// 5.20.7.6: whether the block codes use_most_probable_precision. `flex_mvres` is
// enable_flex_mvres && UsePerBlockMvPrecision.
[[nodiscard]] bool mv_precision_coded(
    bool flex_mvres,
    PredictionMode mode,
    bool adaptive_mvd
) NY_PRE(is_valid(mode));

// The precisions a block can choose at FrameMvPrecision `frame` (HalfPel or finer): the frame's
// own and the three pb_mv_precision codes.
[[nodiscard]] bool block_precision_allowed(MvPrecision frame, MvPrecision precision) NY_PRE(
    is_valid(frame) && is_valid(precision)
);

// 5.20.7.6 pb_mv_precision and its inverse. The coded value for a precision other than the
// frame's.
[[nodiscard]] MvPrecision precision_from_pb_index(MvPrecision frame, int pb_mv_precision) NY_PRE(
    frame >= MvPrecision::HalfPel && is_valid(frame)
) NY_PRE(pb_mv_precision >= 0 && pb_mv_precision < 3);
[[nodiscard]] int pb_index_from_precision(MvPrecision frame, MvPrecision precision) NY_PRE(
    frame >= MvPrecision::HalfPel && is_valid(frame)
) NY_PRE(precision != frame && block_precision_allowed(frame, precision));

// 8.3.2 use_most_probable_precision and pb_mv_precision. `neighbours` is NPos (NNum, at most
// two).
[[nodiscard]] int most_probable_precision_context(
    std::span<PrecisionNeighbour const> neighbours
) NY_PRE(neighbours.size() <= 2);
[[nodiscard]] int pb_mv_precision_context(
    std::span<PrecisionNeighbour const> neighbours,
    MvPrecision frame
) NY_PRE(neighbours.size() <= 2) NY_PRE(is_valid(frame));

// Whether write_mv_precision can code `precision`: `frame` is HalfPel or finer and allows it.
[[nodiscard]] bool per_block_precision_codable(MvPrecision frame, MvPrecision precision);

// 5.20.7.6 use_most_probable_precision and pb_mv_precision, for a block where
// mv_precision_coded holds.
template<class Encoder>
void write_mv_precision(
    Encoder& encoder,
    FrameContext& fc,
    MvPrecision frame,
    MvPrecision precision,
    std::span<PrecisionNeighbour const> neighbours
) NY_PRE(per_block_precision_codable(frame, precision)) NY_PRE(neighbours.size() <= 2);

// Frame values read_intrabc_info reads.
struct IntrabcTools {
    bool force_integer_mv = false;
    int max_bvp_drl_bits = 1; // max_bvp_drl_bits_minus_1 + 1
    bool morph_pred_allowed = false; // FrameIsIntra && allow_screen_content_tools && enable_bawp
};

// An intra block copy block (use_intrabc 1).
struct IntrabcSyntax {
    IntrabcTools tools;
    // 1: the vector is the predicted one, no difference is coded; 0: a difference follows.
    bool intrabc_mode = false;
    int ref_mv_idx = 0; // RefMvIdx, at most max_bvp_drl_bits
    // MvPrecision: OnePel or QuarterPel when intrabc_precision is coded (intrabc_mode 0 and no
    // force_integer_mv); otherwise the default, OnePel with force_integer_mv and QuarterPel
    // without.
    MvPrecision precision = MvPrecision::QuarterPel;
    // BlockMvs[ 0 ] minus the lowered prediction (mv_difference with adaptive false), when
    // intrabc_mode is 0.
    Mv diff;
    bool morph_pred = false;
    int morph_context = 0; // 8.3.2 morph_pred: the MorphPreds of NPos, see morph_pred_context
};

// 8.3.2 morph_pred: how many of the NPos neighbours (at most two) have MorphPreds set.
[[nodiscard]] int morph_pred_context(std::span<bool const> neighbour_morph_preds) NY_PRE(
    neighbour_morph_preds.size() <= 2
);

// Whether the syntax can code the block: the ranges above, and a codable difference. A zero
// difference is legal syntax.
[[nodiscard]] bool intrabc_syntax_codable(IntrabcSyntax const& block);

// 5.20.5.4 read_intrabc_info, after use_intrabc: intrabc_mode, intrabc_drl_mode,
// intrabc_precision, the difference through assign_mv( 0 ) with MV_INTRABC_CONTEXT, and
// morph_pred. The predicted vector (find_mv_stack) and the bitstream conformance requirement on
// the resulting vector (is_mv_valid, 6.19.7.12) are the caller's.
template<class Encoder>
void write_intrabc_info(Encoder& encoder, FrameContext& fc, IntrabcSyntax const& block) NY_PRE(
    intrabc_syntax_codable(block)
);

} // namespace nyav2
