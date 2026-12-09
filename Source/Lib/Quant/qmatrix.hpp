// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/quant_common.c, av2/common/quant_common.h

#pragma once

#include "Common/tx_size.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nyav2 {

// One quantization matrix weight (AVM qm_val_t).
using QmVal = uint8_t;

// AVM: NUM_QM_LEVELS. The last level means "no matrix" and has no data.
inline constexpr int qm_level_count = 16;
inline constexpr int qm_flat_level = qm_level_count - 1;
// Levels that carry matrices (AVM NUM_CUSTOM_QMS).
inline constexpr int qm_data_level_count = qm_flat_level;
// Samples of all distinct matrices of one level and plane (AVM QM_TOTAL_SIZE): the transform
// sizes up to 32 on a side, each stored once.
inline constexpr int qm_total_size = 3600;
inline constexpr int qm_max_planes = 3;

namespace detail {

// [level][luma = 0, chroma = 1][qm_total_size]
using QmTable = std::array<
    std::array<std::array<QmVal, qm_total_size>, 2>,
    static_cast<size_t>(qm_data_level_count)>;

// AVM: predefined_iwt_matrix_ref and predefined_wt_matrix_ref. Generated into
// predefined_qm.cpp by tools/gen_predefined_qm.py.
extern QmTable const predefined_iwt_matrix;
extern QmTable const predefined_wt_matrix;

} // namespace detail

// Weights of every quantization level, plane and transform size.
// AVM: the matrices av2_qm_init puts in CommonQuantParams.
class QmSet {
  public:
    // Fill the set with the predefined matrices of the first `num_planes` planes.
    // AVM: av2_qm_init.
    [[nodiscard]] static QmSet init(int num_planes) NY_PRE(num_planes >= 1) NY_PRE(
        num_planes <= qm_max_planes
    );

    [[nodiscard]] int num_planes() const {
        return num_planes_;
    }

    // Forward matrix (AVM av2_qmatrix). Empty for the flat level.
    [[nodiscard]] std::span<QmVal const> qmatrix(int level, int plane, TxSize size) const NY_PRE(
        level >= 0 && level < qm_level_count
    ) NY_PRE(plane >= 0 && plane < num_planes_) NY_PRE(is_valid(size));

    // Inverse matrix (AVM av2_iqmatrix). Empty for the flat level.
    [[nodiscard]] std::span<QmVal const> iqmatrix(int level, int plane, TxSize size) const NY_PRE(
        level >= 0 && level < qm_level_count
    ) NY_PRE(plane >= 0 && plane < num_planes_) NY_PRE(is_valid(size));

  private:
    explicit QmSet(int num_planes);

    [[nodiscard]] std::span<QmVal const> slice(
        std::vector<QmVal> const& store,
        int level,
        int plane,
        TxSize size
    ) const;

    int num_planes_;
    // Start of each transform size inside one plane's block of qm_total_size values.
    std::array<uint16_t, tx_size_count> offsets_{};
    // [data level][plane][qm_total_size], flattened.
    std::vector<QmVal> wt_;
    std::vector<QmVal> iwt_;
};

// Base matrices a stream can send: 8x8, 8x4 and 4x8 for every plane. AVM passes these to
// scale_tx as `qm_val_t***`.
struct FundamentalQm {
    std::array<std::array<QmVal, 64>, qm_max_planes> square;
    std::array<std::array<QmVal, 32>, qm_max_planes> wide;
    std::array<std::array<QmVal, 32>, qm_max_planes> tall;
};

// Matrix of `size` for `plane`, resampled from the base matrices. `out` holds
// tx_area(size) values. AVM: scale_tx.
void scale_tx(TxSize size, int plane, std::span<QmVal> out, FundamentalQm const& base) NY_PRE(
    is_valid(size)
) NY_PRE(plane >= 0 && plane < qm_max_planes) NY_PRE(out.size() == static_cast<size_t>(tx_area(size)));

// Forward matrix from the inverse one: wt = 1024 / iwt. Every iwt must exceed 4 or the
// result does not fit in a QmVal. AVM: calc_wt_matrix.
void calc_wt_matrix(std::span<QmVal const> iwt, std::span<QmVal> wt) NY_PRE(
    iwt.size() == wt.size()
);

// Whether quantization matrices apply. AVM: av2_use_qmatrix.
[[nodiscard]] constexpr bool use_qmatrix(bool using_qmatrix, bool lossless) {
    return using_qmatrix && !lossless;
}

} // namespace nyav2
