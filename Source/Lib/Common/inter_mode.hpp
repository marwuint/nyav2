#pragma once

#include "Common/block_size.hpp"
#include "Common/syntax_limits.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

// Values of an inter block that both the syntax (Entropy) and inter prediction (Inter) read:
// reference frames, motion modes, compound types, inter-intra modes and interpolation filters
// (AV2 spec 6.19.7).

namespace nyav2 {

// ----- Reference frames -----

// RefFrame[ i ] values (6.19.7.9): 0 to 6 are the frame's ranked references, then two named
// values. AVM numbers the named values differently (INTRA_FRAME 35, TIP_FRAME 36).
inline constexpr int max_inter_refs = 7; // REFS_PER_FRAME
inline constexpr int tip_frame = 7; // TIP_FRAME
// INTRA_FRAME: RefFrame[ 0 ] of an intra block, RefFrame[ 1 ] of an inter-intra block.
inline constexpr int intra_frame = 8;

// Spec MAX_WARP_REF_CANDIDATES: entries of a warp candidate list; warp_idx codes at most
// this minus one bits.
inline constexpr int max_warp_ref_candidates = 4;
inline constexpr int no_ref_frame = -1; // NONE

// 5.20.7.6 is_inter_ref_frame.
[[nodiscard]] constexpr bool is_inter_ref_frame(int const ref) {
    return ref != intra_frame && ref != no_ref_frame;
}

// ----- Motion modes -----

// motion_mode (spec MOTION_MODES); values equal AVM's MOTION_MODE.
enum class MotionMode : uint8_t {
    Simple, // SIMPLE (AVM SIMPLE_TRANSLATION)
    InterIntra, // INTERINTRA
    LocalWarp, // LOCALWARP (AVM WARP_CAUSAL): warp fitted to neighbour samples
    DeltaWarp, // DELTAWARP (AVM WARP_DELTA): a candidate warp, possibly with coded deltas
    ExtendWarp, // EXTENDWARP (AVM WARP_EXTEND): a neighbour's warp extended to the block
};

inline constexpr size_t motion_mode_count = 5;

// ----- Compound types -----

// compound_type (6.19.7.15), in the spec's order; AVM's COMPOUND_TYPE puts AVERAGE first.
enum class CompoundType : uint8_t {
    Wedge, // COMPOUND_WEDGE
    DiffWeighted, // COMPOUND_DIFFWTD
    Average, // COMPOUND_AVERAGE
    Intra, // COMPOUND_INTRA: smooth inter-intra
};

// ----- Compound weights and optical flow -----

// CWP_EQUAL: the weight of the first prediction in an average without a CWP index (cwp_idx 0).
inline constexpr int cwp_equal = 8;

// MAX_CWP_NUM and Cwp_Weighting_Factor (5.20.7.6): the weights cwp_idx chooses from, for
// references on opposite sides of the frame and for references on the same side.
inline constexpr int max_cwp_count = 5;
inline constexpr std::array<std::array<int8_t, max_cwp_count>, 2> cwp_weighting_factor{
    {
        {8, 12, 4, 10, 6},
        {8, 12, 4, 20, -4},
    },
};

// enable_opfl_refine (Table 6.5) and opfl_refine_type (5.18.3.2), which takes the first three.
enum class OpflRefine : uint8_t {
    None, // REFINE_NONE
    Switchable, // REFINE_SWITCHABLE: use_optflow is coded
    All, // REFINE_ALL: optical flow wherever allowed
    Auto, // REFINE_AUTO: the frame header picks one of the others
};

// ----- Inter-intra -----

// `interintra_mode` (Table 6.24).
enum class InterIntraMode : uint8_t {
    Dc, // II_DC_PRED: weight 32 everywhere
    V, // II_V_PRED: weight falls with the row
    H, // II_H_PRED: weight falls with the column
    Smooth, // II_SMOOTH_PRED: weight falls with the smaller of row and column
};

inline constexpr size_t inter_intra_mode_count = 4;

[[nodiscard]] constexpr bool is_valid(InterIntraMode mode) {
    return static_cast<size_t>(mode) < inter_intra_mode_count;
}

// ----- Wedges -----

inline constexpr int wedge_count = 68; // WEDGE_TYPES
inline constexpr int wedge_angle_count = 20; // WEDGE_ANGLES

// Which block sizes carry a wedge (Wedge_Bits[bsize] > 0). The spec takes `Wedge_Bits` from an
// attachment that our copy lacks; the set is AVM's `av2_is_wedge_used`: the ten sizes from 8x8
// to 64x64 with a side ratio of at most 2, the 1:4 shapes 8x32, 32x8, 16x64 and 64x16, and the
// 1:8 shapes 8x64 and 64x8.
[[nodiscard]] constexpr bool wedge_allowed(BlockSize size) {
    switch (size) {
    case BlockSize::Block8x8:
    case BlockSize::Block8x16:
    case BlockSize::Block16x8:
    case BlockSize::Block16x16:
    case BlockSize::Block16x32:
    case BlockSize::Block32x16:
    case BlockSize::Block32x32:
    case BlockSize::Block32x64:
    case BlockSize::Block64x32:
    case BlockSize::Block64x64:
    case BlockSize::Block8x32:
    case BlockSize::Block32x8:
    case BlockSize::Block16x64:
    case BlockSize::Block64x16:
    case BlockSize::Block8x64:
    case BlockSize::Block64x8:
        return true;
    default:
        return false;
    }
}

// ----- Interpolation filters -----

// The spec's `interpolation_filter` values 0 to 3 (6.17.5.1). The values equal AVM's
// EIGHTTAP_REGULAR, EIGHTTAP_SMOOTH, MULTITAP_SHARP and BILINEAR. SWITCHABLE (4) is a frame
// header value, never a block's filter, so it has no enumerator.
enum class InterpFilter : uint8_t {
    EightTap,
    EightTapSmooth,
    EightTapSharp,
    Bilinear,
};

inline constexpr int interp_filter_count = 4;

[[nodiscard]] constexpr bool is_valid(InterpFilter filter) {
    return static_cast<int>(filter) < interp_filter_count;
}

} // namespace nyav2
