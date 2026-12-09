// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/common/quant_common.c

#include "Quant/qmatrix.hpp"

#include <algorithm>
#include <cassert>

namespace nyav2 {

namespace {

// Upsample by repeating samples. The output size is a multiple of the input size.
template<size_t InW, size_t InH>
void upsample(
    size_t output_w,
    size_t output_h,
    std::span<QmVal const> input,
    std::span<QmVal> output
) {
    static_assert(InW > 0 && InH > 0);
    assert(InW <= output_w && InH <= output_h);
    // The output is at least as large as the input, so the strides are at least 1.
    size_t const stride_h = std::max<size_t>(1, output_h / InH);
    size_t const stride_w = std::max<size_t>(1, output_w / InW);

    for (size_t y = 0; y < output_h; ++y) {
        for (size_t x = 0; x < output_w; ++x) {
            size_t const subsample_x = x / stride_w;
            size_t const subsample_y = y / stride_h;
            output[(y * output_w) + x] = input[(subsample_y * InW) + subsample_x];
        }
    }
}

// Downsample by picking every stride-th sample. AVM only uses it for 8x8 to 4x4.
template<size_t InW, size_t InH, size_t OutW, size_t OutH>
void downsample(std::span<QmVal const> input, std::span<QmVal> output) {
    static_assert(InW >= OutW && InH >= OutH && OutW > 0 && OutH > 0);
    constexpr size_t stride_w = InW / OutW;
    constexpr size_t stride_h = InH / OutH;

    for (size_t j = 0; j < OutH; ++j) {
        for (size_t i = 0; i < OutW; ++i) {
            output[(j * OutW) + i] = input[((j * stride_h) * InW) + (i * stride_w)];
        }
    }
}

} // namespace

QmSet::QmSet(int num_planes)
    : num_planes_(num_planes) {
    // The matrix of each distinct size is stored once; larger sizes share the 32-point one.
    int current = 0;
    for (size_t t = 0; t < tx_size_count; ++t) {
        TxSize const size{static_cast<uint8_t>(t)};
        TxSize const stored = coded_tx_size(size);
        if (stored == size) {
            offsets_[t] = static_cast<uint16_t>(current);
            current += tx_area(size);
        } else {
            assert(to_index(stored) < t);
            offsets_[t] = offsets_[to_index(stored)];
        }
    }
    assert(current == qm_total_size);

    auto const plane_count = static_cast<size_t>(num_planes);
    auto const total = static_cast<size_t>(qm_total_size);
    wt_.resize(static_cast<size_t>(qm_data_level_count) * plane_count * total);
    iwt_.resize(wt_.size());
    for (size_t level = 0; level < static_cast<size_t>(qm_data_level_count); ++level) {
        for (size_t plane = 0; plane < plane_count; ++plane) {
            // Chroma planes share one predefined set.
            size_t const set = plane >= 1 ? 1 : 0;
            auto const start = static_cast<ptrdiff_t>(((level * plane_count) + plane) * total);
            std::ranges::copy(detail::predefined_wt_matrix[level][set], wt_.begin() + start);
            std::ranges::copy(detail::predefined_iwt_matrix[level][set], iwt_.begin() + start);
        }
    }
}

QmSet QmSet::init(int num_planes) {
    return QmSet{num_planes};
}

std::span<QmVal const> QmSet::slice(
    std::vector<QmVal> const& store,
    int level,
    int plane,
    TxSize size
) const {
    if (level == qm_flat_level) {
        return {};
    }
    auto const plane_count = static_cast<size_t>(num_planes_);
    auto const total = static_cast<size_t>(qm_total_size);
    size_t const block = (static_cast<size_t>(level) * plane_count) + static_cast<size_t>(plane);
    size_t const start = (block * total) + offsets_[to_index(size)];
    return std::span<QmVal const>{store}.subspan(
        start,
        static_cast<size_t>(tx_area(coded_tx_size(size)))
    );
}

std::span<QmVal const> QmSet::qmatrix(int level, int plane, TxSize size) const {
    return slice(wt_, level, plane, size);
}

std::span<QmVal const> QmSet::iqmatrix(int level, int plane, TxSize size) const {
    return slice(iwt_, level, plane, size);
}

void scale_tx(TxSize size, int plane, std::span<QmVal> out, FundamentalQm const& base) {
    int const height = tx_height(size);
    int const width = tx_width(size);
    auto const h = static_cast<size_t>(height);
    auto const w = static_cast<size_t>(width);
    auto const p = static_cast<size_t>(plane);

    if (width == 4 && height == 4) {
        // TX4X4 is the only case using downsampling
        downsample<8, 8, 4, 4>(base.square[p], out);
    } else if (width == height) {
        upsample<8, 8>(w, h, base.square[p], out);
    } else if (width > height) {
        upsample<8, 4>(w, h, base.wide[p], out);
    } else {
        upsample<4, 8>(w, h, base.tall[p], out);
    }
}

void calc_wt_matrix(std::span<QmVal const> iwt, std::span<QmVal> wt) {
    for (size_t i = 0; i < iwt.size(); ++i) {
        // If iwt[i] <= 4, then 1024 / iwt[i] >= 256, which cannot be stored in wt[i]
        // without losing integer precision.
        assert(iwt[i] > 4);
        wt[i] = static_cast<QmVal>(1024 / iwt[i]);
    }
}

} // namespace nyav2
