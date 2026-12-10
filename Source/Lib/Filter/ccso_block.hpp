// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/ccso.c, av2/common/ccso.h
#pragma once

#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// AV2 spec 7.19 (CCSO process) and 5.18.7.12 (CCSO params syntax).
//
// Cross-component sample offset adds an offset to each sample of a plane. The offset is picked
// from a table by the band of the co-located luma sample, and by how two luma neighbours of
// that sample compare with it. Luma is read from the frame before CDEF, the plane from the
// frame after CDEF.

// Luma samples that AVM keeps around the frame so that a kernel needs no bounds checks. The
// kernels here read at most 2 columns and 1 row beyond the luma block they filter.
inline constexpr int ccso_padding_size = 5;
inline constexpr int ccso_band_num = 64; // CCSO_BAND_NUM
inline constexpr int ccso_filter_support_count = 7; // ccso_ext_filter is in [0, 7)

// CCSO_Quant_Sz[ccso_scale_idx][ccso_quant_idx]. Zero means the classifier is flat.
inline constexpr auto ccso_quant_sz = std::to_array<std::array<uint16_t, 4>>({
    {16, 8, 32, 0},
    {56, 40, 64, 128},
    {48, 24, 96, 192},
    {80, 112, 160, 256},
});

// Classes per neighbour for each `ccso_edge_clf` (AVM `edge_clf_to_edge_interval`). The spec
// computes this as `CCSO_INPUT_INTERVAL - ccso_edge_clf`.
inline constexpr std::array<int, 2> ccso_edge_clf_to_edge_interval{3, 2};

// Offsets of one plane, `CcsoFilterOffset[band][class0][class1]` stored as AVM does at index
// `(band << 4) + (class0 << 2) + class1`. Entries that the parameters do not use are ignored.
inline constexpr size_t ccso_offset_count = static_cast<size_t>(ccso_band_num) * 16U;
using CcsoOffsets = std::array<int8_t, ccso_offset_count>;

// Position of the first neighbour relative to the filtered luma sample as {dy, dx}, indexed by
// `ccso_ext_filter` (Ccso_Pos). The second neighbour is at {-dy, -dx}.
//   4 2 0 3 5
//   6 1 x 1 6
//   5 3 0 2 4
inline constexpr auto ccso_pos = std::to_array<std::array<int, 2>>({
    {-1, 0},
    {0, -1},
    {-1, -1},
    {-1, 1},
    {-1, -2},
    {1, -2},
    {0, 2},
});

// Linear offsets of the two neighbours in a luma plane of row stride `luma_stride`
// (derive_ccso_sample_pos). `filter_support` is `ccso_ext_filter`.
[[nodiscard]] std::array<int, 2> ccso_sample_pos(int luma_stride, int filter_support) NY_PRE(
    filter_support >= 0 && filter_support < ccso_filter_support_count
);

// Classes of the two neighbours of the luma sample at {x, y} of `luma` (cal_filter_support).
// `sample_pos` comes from `ccso_sample_pos` for the stride of `luma`; the neighbours may lie
// outside the view (see `ccso_padding_size`). `quant_step` is the entry of `ccso_quant_sz`,
// AVM's `thr`; AVM's `inv_quant_step` is always its negative.
[[nodiscard]] std::array<int, 2> ccso_classify(
    ConstPlaneView luma,
    int x,
    int y,
    std::array<int, 2> sample_pos,
    int quant_step,
    int edge_clf
) NY_PRE(x >= 0 && x < luma.width && y >= 0 && y < luma.height) NY_PRE(edge_clf == 0 || edge_clf == 1);

// What a block filter needs to know about the plane it filters.
struct CcsoBlockParams {
    int quant_step = 0; // entry of `ccso_quant_sz`
    int filter_support = 0; // ccso_ext_filter, [0, 7)
    int max_band_log2 = 0; // ccso_max_band_log2, [0, 6]; zero means one band
    int edge_clf = 0; // ccso_edge_clf
    bool bo_only = false; // ccso_bo_only: band offset only, both classes are 0
    BitDepth depth = BitDepth::Ten;
    int sub_x = 0; // plane subsampling shifts, 0 or 1; 0 for luma
    int sub_y = 0;
};

// Preconditions of `ccso_filter_block`: the parameters are in their ranges and `luma` is `dst`
// scaled by the subsampling.
[[nodiscard]] constexpr bool ccso_block_args_valid(
    PlaneView dst,
    ConstPlaneView luma,
    CcsoBlockParams const& params
) {
    return params.filter_support >= 0 && params.filter_support < ccso_filter_support_count
           && params.max_band_log2 >= 0 && params.max_band_log2 <= 6
           && (params.edge_clf == 0 || params.edge_clf == 1) && params.quant_step >= 0
           && (params.sub_x == 0 || params.sub_x == 1) && (params.sub_y == 0 || params.sub_y == 1)
           && luma.width == dst.width * (1 + params.sub_x)
           && luma.height == dst.height * (1 + params.sub_y);
}

// Filters one block of a plane in place (ccso_filter_block_hbd_wo_buf_c, and
// ccso_filter_block_hbd_wo_buf_bo_only_c when `params.bo_only` is set; they agree for it).
//
// `dst` is the block, already cut to the picture. `luma` is the unfiltered luma of the same
// area: `luma.data` is the luma sample that is co-located with `dst(0, 0)`, so sample `(x, y)`
// of the plane reads luma `(x << sub_x, y << sub_y)`. Its size is `dst`'s size scaled by the
// subsampling, and the border that `ccso_classify` reaches must be readable and hold the
// frame edge replicated (`ccso_extend_border`) or the tile edge. Luma samples must not exceed
// `max_sample(depth)`, which keeps the band below `1 << max_band_log2`.
void ccso_filter_block(
    PlaneView dst,
    ConstPlaneView luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) NY_PRE(ccso_block_args_valid(dst, luma, params));

// The AVX2 variant (ccso_block_avx2.cpp): the same contract and output. It reads whole vectors
// of luma: a subsampled block of 16 or more samples reads one luma column more on the right
// than the scalar kernel, still inside the two columns `ccso_classify` may reach.
namespace avx2 {

void ccso_filter_block(
    PlaneView dst,
    ConstPlaneView luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) NY_PRE(ccso_block_args_valid(dst, luma, params));

} // namespace avx2

// The AVX-512 variant (ccso_block_avx512.cpp): the same contract and output. It reads no luma
// beyond what the scalar kernel does.
namespace avx512 {

void ccso_filter_block(
    PlaneView dst,
    ConstPlaneView luma,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
) NY_PRE(ccso_block_args_valid(dst, luma, params));

} // namespace avx512

// The kernel `ccso_filter_rows` runs for a block without lossless parts: the scalar one by
// default, the encoder's dispatch table's when it passes it (`ccso_kernels` in
// Kernel/kernel_table.hpp; Filter cannot include Kernel).
struct CcsoKernels {
    void (*filter_block)(PlaneView, ConstPlaneView, CcsoOffsets const&, CcsoBlockParams const&) =
        ccso_filter_block;
};

// Same, but skips the minimum blocks that are lossless (ccso_filter_block_hbd_wo_buf_4x4_c).
// A minimum block is one mode info unit, 4x4 luma samples, so `4 >> sub_x` by `4 >> sub_y`
// samples of the plane. `dst` starts on a minimum block. `lossless` has one entry per minimum
// block, row by row, and an entry that is not zero marks the block as lossless.
//
// AVM finds the entries through `cm->mi_params.mi_grid_base`, the collocated chroma block and
// `cm->features.lossless_segment`; the spec reads `LosslessArray[ChromaSegmentIds[row][col]]`
// for chroma. The caller does that and passes the result.
void ccso_filter_block_4x4(
    PlaneView dst,
    ConstPlaneView luma,
    BasicPlaneView<uint8_t const> lossless,
    CcsoOffsets const& offsets,
    CcsoBlockParams const& params
)
    NY_PRE(params.filter_support >= 0 && params.filter_support < ccso_filter_support_count)
        NY_PRE(params.max_band_log2 >= 0 && params.max_band_log2 <= 6)
            NY_PRE(params.edge_clf == 0 || params.edge_clf == 1)
                NY_PRE(params.quant_step >= 0)
                    NY_PRE(params.sub_x == 0 || params.sub_x == 1)
                        NY_PRE(params.sub_y == 0 || params.sub_y == 1)
                            NY_PRE(luma.width == dst.width * (1 + params.sub_x))
                                NY_PRE(luma.height == dst.height * (1 + params.sub_y))
                                    NY_PRE(
                                        lossless.width
                                        == (dst.width + (4 / (1 + params.sub_x)) - 1) / (4 / (1 + params.sub_x))
                                    )
                                        NY_PRE(
                                            lossless.height
                                            == (dst.height + (4 / (1 + params.sub_y)) - 1)
                                                   / (4 / (1 + params.sub_y))
                                        );

// Replicates the edge samples of a frame into a border of `d` samples on every side
// (extend_ccso_border). `frame` is the frame inside a larger buffer: `frame.data` is its top
// left sample, and `d` samples around it, including the corners, are writable. AVM calls it
// with `d = ccso_padding_size`.
void ccso_extend_border(PlaneView frame, int d) NY_PRE(d >= 0) NY_PRE(
    frame.width > 0 && frame.height > 0 && frame.stride >= frame.width + (2 * d)
);

} // namespace nyav2
