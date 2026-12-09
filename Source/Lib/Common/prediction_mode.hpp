// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/enums.h, av2/common/blockd.h, av2/common/reconintra.h

#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Numeric values equal AVM's PREDICTION_MODE. The intra modes equal the spec's YMode
// (6.19.5.5). The inter modes do not: the spec numbers NEARMV as 14 and has no separate
// optical flow modes (see Docs/avm-spec-divergences.md). The values are never coded.
// NOLINTNEXTLINE(readability-enum-initial-value,cert-int09-c): Invalid keeps AVM's value 255.
enum class PredictionMode : uint8_t {
    Dc, // average of the above and left samples
    V, // vertical, 90 degrees
    H, // horizontal, 180 degrees
    D45,
    D135,
    D113,
    D157,
    D203,
    D67,
    Smooth, // blend of vertical and horizontal interpolation
    SmoothV, // vertical interpolation
    SmoothH, // horizontal interpolation
    Paeth, // the neighbour closest to the gradient estimate
    NearMv,
    GlobalMv,
    NewMv,
    WarpMv,
    WarpNewMv,
    NearNearMv,
    NearNewMv,
    NewNearMv,
    GlobalGlobalMv,
    NewNewMv,
    JointNewMv,
    NearNearMvOptflow,
    NearNewMvOptflow,
    NewNearMvOptflow,
    NewNewMvOptflow,
    JointNewMvOptflow,
    Invalid = 255,
};

// Numeric values equal AVM's UV_PREDICTION_MODE and the spec's UVMode (6.19.5.6).
// NOLINTNEXTLINE(readability-enum-initial-value,cert-int09-c): Invalid keeps AVM's value 15.
enum class UvPredictionMode : uint8_t {
    Dc,
    V,
    H,
    D45,
    D135,
    D113,
    D157,
    D203,
    D67,
    Smooth,
    SmoothV,
    SmoothH,
    Paeth,
    Cfl, // chroma from luma
    Invalid = 15,
};

// AVM: INTRA_MODES, MB_MODE_COUNT and UV_INTRA_MODES.
inline constexpr size_t intra_mode_count = 13;
inline constexpr size_t prediction_mode_count = 29;
inline constexpr size_t uv_intra_mode_count = 14;

[[nodiscard]] constexpr size_t to_index(PredictionMode mode) {
    return static_cast<size_t>(mode);
}

[[nodiscard]] constexpr size_t to_index(UvPredictionMode mode) {
    return static_cast<size_t>(mode);
}

[[nodiscard]] constexpr bool is_valid(PredictionMode mode) {
    return to_index(mode) < prediction_mode_count;
}

[[nodiscard]] constexpr bool is_valid(UvPredictionMode mode) {
    return to_index(mode) < uv_intra_mode_count;
}

[[nodiscard]] constexpr bool is_intra_mode(PredictionMode mode) {
    return to_index(mode) < intra_mode_count;
}

// AVM: av2_is_directional_mode. V to D67; spec is_directional_mode (5.20.7.31).
[[nodiscard]] constexpr bool is_directional_mode(PredictionMode mode) {
    return mode >= PredictionMode::V && mode <= PredictionMode::D67;
}

// AVM: is_inter_mode.
[[nodiscard]] constexpr bool is_inter_mode(PredictionMode mode) {
    return mode >= PredictionMode::NearMv && is_valid(mode);
}

// AVM: is_inter_singleref_mode. NearMv to WarpNewMv.
[[nodiscard]] constexpr bool is_single_ref_inter_mode(PredictionMode mode) {
    return mode >= PredictionMode::NearMv && mode <= PredictionMode::WarpNewMv;
}

// AVM: is_inter_compound_mode. NearNearMv to JointNewMvOptflow.
[[nodiscard]] constexpr bool is_compound_inter_mode(PredictionMode mode) {
    return mode >= PredictionMode::NearNearMv && is_valid(mode);
}

// AVM: get_uv_mode. The luma mode with the same prediction; chroma from luma predicts its
// base with Dc.
[[nodiscard]] constexpr PredictionMode to_prediction_mode(UvPredictionMode mode) NY_PRE(
    is_valid(mode)
) {
    if (mode == UvPredictionMode::Cfl) {
        return PredictionMode::Dc;
    }
    return static_cast<PredictionMode>(to_index(mode));
}

} // namespace nyav2
