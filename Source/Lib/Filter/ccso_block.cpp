// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/ccso.c
#include "Filter/ccso_block.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

namespace {

// Shifts of signed values. C++20 defines them as arithmetic shifts, as AVM relies on.
constexpr int shl(int value, int shift) {
    return value << shift; // NOLINT(bugprone-signed-bitwise)
}

constexpr int asr(int value, int shift) {
    return value >> shift; // NOLINT(bugprone-signed-bitwise)
}

// Filters the samples [x0, x1) x [y0, y1) of `dst`. Shared by both block kernels, which
// differ only in which samples they visit.
void filter_samples(
    PlaneView dst,
    ConstPlaneView luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params,
    std::array<int, 4> const rect // x0, y0, x1, y1
) {
    std::array<int, 2> const pos =
        ccso_sample_pos(static_cast<int>(luma.stride), params.filter_support);
    int const shift_bits = bit_count(params.depth) - params.max_band_log2;
    int const max_val = shl(1, bit_count(params.depth)) - 1;
    bool const single_band = params.max_band_log2 == 0;
    for (int y = rect[1]; y < rect[3]; y++) {
        for (int x = rect[0]; x < rect[2]; x++) {
            std::array<int, 2> classes{0, 0};
            if (!params.bo_only) {
                classes = ccso_classify(
                    luma,
                    shl(x, params.sub_x),
                    shl(y, params.sub_y),
                    pos,
                    params.quant_step,
                    params.edge_clf
                );
            }
            int const centre =
                luma.data[(shl(y, params.sub_y) * luma.stride) + shl(x, params.sub_x)];
            int const band = single_band ? 0 : asr(centre, shift_bits);
            int const index = shl(band, 4) + shl(classes[0], 2) + classes[1];
            Sample& out = dst.data[(y * dst.stride) + x];
            out = static_cast<Sample>(
                std::clamp(offsets[static_cast<size_t>(index)] + out, 0, max_val)
            );
        }
    }
}

} // namespace

// AV2 spec 7.19.1 ("Ccso_Pos")
std::array<int, 2> ccso_sample_pos(int const luma_stride, int const filter_support) {
    auto const& [dy, dx] = ccso_pos[static_cast<size_t>(filter_support)];
    int const first = (dy * luma_stride) + dx;
    return {first, -first};
}

// AV2 spec 7.19.1 (ccso_score)
std::array<int, 2> ccso_classify(
    ConstPlaneView const luma,
    int const x,
    int const y,
    std::array<int, 2> const sample_pos,
    int const quant_step,
    int const edge_clf
) {
    Sample const* const centre = luma.data + (y * luma.stride) + x;
    std::array<int, 2> classes{};
    for (size_t i = 0; i < 2; i++) {
        int const diff = centre[sample_pos[i]] - *centre;
        if (edge_clf == 0 && diff > quant_step) {
            classes[i] = 2;
        } else if (diff < -quant_step) {
            classes[i] = 0;
        } else {
            classes[i] = 1;
        }
    }
    return classes;
}

// AV2 spec 7.19.1
void ccso_filter_block(
    PlaneView const dst,
    ConstPlaneView const luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) {
    filter_samples(dst, luma, offsets, params, {0, 0, dst.width, dst.height});
}

// AV2 spec 7.19.1 (the `LosslessArray` test)
void ccso_filter_block_4x4(
    PlaneView const dst,
    ConstPlaneView const luma,
    BasicPlaneView<uint8_t const> const lossless,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) {
    int const min_width = asr(4, params.sub_x);
    int const min_height = asr(4, params.sub_y);
    for (int y = 0; y < dst.height; y += min_height) {
        for (int x = 0; x < dst.width; x += min_width) {
            if (lossless.data[((y / min_height) * lossless.stride) + (x / min_width)] != 0) {
                continue;
            }
            filter_samples(
                dst,
                luma,
                offsets,
                params,
                {x, y, std::min(x + min_width, dst.width), std::min(y + min_height, dst.height)}
            );
        }
    }
}

// Not normative: the spec clamps luma coordinates to the frame or tile instead of reading a
// border. The two agree for the reach of `ccso_classify`.
void ccso_extend_border(PlaneView const frame, int const d) {
    Sample* const origin = frame.data;
    for (int y = 0; y < frame.height; y++) {
        Sample* const row = origin + (y * frame.stride);
        std::fill_n(row - d, d, row[0]);
        std::fill_n(row + frame.width, d, row[frame.width - 1]);
    }
    auto const row_size = static_cast<size_t>(frame.width) + (2U * static_cast<size_t>(d));
    Sample const* const top = origin - d;
    Sample const* const bottom = origin + ((frame.height - 1) * frame.stride) - d;
    for (int y = 1; y <= d; y++) {
        std::copy_n(top, row_size, origin - d - (y * frame.stride));
        std::copy_n(bottom, row_size, origin - d + ((frame.height - 1 + y) * frame.stride));
    }
}

} // namespace nyav2
