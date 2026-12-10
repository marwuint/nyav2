// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: avm_dsp/loopfilter.c, avm_dsp/loopfilter.h
#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstdint>

namespace nyav2 {

// Direction of the edge being filtered. A horizontal edge lies between two rows, so its
// filter runs down the columns and its four samples are adjacent in a row.
enum class EdgeDirection : uint8_t {
    Horizontal,
    Vertical,
};

// Constants of AVM's high-bitdepth deblocking filter (avm_dsp/loopfilter.h).
inline constexpr int deblock_max_filter_taps = 8;
inline constexpr std::array<int, 8> deblock_w_mult{85, 51, 37, 28, 23, 20, 17, 15};
inline constexpr std::array<int, 8> deblock_q_thresh_mults{32, 25, 19, 19, 18, 18, 17, 17};
inline constexpr std::array<int, 5> deblock_q_first{45, 43, 40, 35, 32};

// Inputs of one edge. The thresholds are AVM's `q_thresh` and `side_thresh`. The filter lengths
// are the lengths on each side of the edge, as `av2_loopfilter.c` passes them.
struct DeblockEdgeParams {
    int filt_width_neg = 0;
    int filt_width_pos = 0;
    int q_thresh = 0;
    int side_thresh = 0;
    BitDepth depth = BitDepth::Ten;
    bool is_lossless_neg = false;
    bool is_lossless_pos = false;
};

// Preconditions shared by the public kernels. The negative side may be unfiltered (length 0).
// The positive side has one of the lengths AVM's decision accepts. The thresholds are uint16
// upstream.
[[nodiscard]] constexpr bool is_valid_edge_params(DeblockEdgeParams const& params) {
    bool const neg_ok = params.filt_width_neg == 0 || params.filt_width_neg == 4
                        || params.filt_width_neg == 6 || params.filt_width_neg == 8
                        || params.filt_width_neg == 10 || params.filt_width_neg == 14
                        || params.filt_width_neg == 18;
    bool const pos_ok = params.filt_width_pos == 4 || params.filt_width_pos == 8
                        || params.filt_width_pos == 10 || params.filt_width_pos == 14
                        || params.filt_width_pos == 18;
    bool const thresholds_ok = params.q_thresh >= 0 && params.q_thresh <= 65535
                               && params.side_thresh >= 0 && params.side_thresh <= 65535;
    return neg_ok && pos_ok && thresholds_ok;
}

// A segment is four samples long along the edge: a row for a horizontal edge, a column for a
// vertical one.
[[nodiscard]] constexpr bool is_edge_segment(EdgeDirection dir, PlaneView edge) {
    if (dir == EdgeDirection::Horizontal) {
        return edge.width == 4 && edge.height == 1;
    }
    return edge.width == 1 && edge.height == 4;
}

// Number of samples on the positive side that the filter modifies for the four-sample segment
// starting at `edge` (AVM's filt_choice_highbd). The result is 0 when the segment is left
// alone, and otherwise one of 1, 2, 3, 4, 6 or 8.
[[nodiscard]] int deblock_filter_choice(
    EdgeDirection dir,
    PlaneView edge,
    DeblockEdgeParams const& params
) NY_PRE(is_edge_segment(dir, edge)) NY_PRE(is_valid_edge_params(params));

// Deblocks one four-sample edge segment (avm_highbd_lpf_horizontal_generic_c and
// avm_highbd_lpf_vertical_generic_c). `edge.data` is the first sample on the q side of the edge
// (the sample just past it), and `edge.stride` is the image stride. The segment runs along the
// edge: four samples wide for a horizontal edge, four samples tall for a vertical one. The
// filter reads and writes up to eight samples on each side of the edge, so those must be in
// the buffer.
void deblock_edge(EdgeDirection dir, PlaneView edge, DeblockEdgeParams const& params) NY_PRE(
    is_edge_segment(dir, edge)
) NY_PRE(is_valid_edge_params(params));

// The AVX2 variant (deblock_kernels_avx2.cpp): the same contract and output, but the samples it
// reads on a side whose filter is at most 8 long are four, not the three of the scalar
// kernel's shortest read, and the edges of a picture, on the 4-sample grid inside the plane,
// always have four.
namespace avx2 {

void deblock_edge(EdgeDirection dir, PlaneView edge, DeblockEdgeParams const& params) NY_PRE(
    is_edge_segment(dir, edge)
) NY_PRE(is_valid_edge_params(params));

} // namespace avx2

// The AVX-512 variant (deblock_kernels_avx512.cpp): the contract of the AVX2 one.
namespace avx512 {

void deblock_edge(EdgeDirection dir, PlaneView edge, DeblockEdgeParams const& params) NY_PRE(
    is_edge_segment(dir, edge)
) NY_PRE(is_valid_edge_params(params));

} // namespace avx512

// The kernel `deblock_superblock_rows` runs: the scalar one by default, the encoder's dispatch
// table's when it passes it (`deblock_kernels` in Kernel/kernel_table.hpp; Filter cannot
// include Kernel).
struct DeblockKernels {
    void (*edge)(EdgeDirection, PlaneView, DeblockEdgeParams const&) = deblock_edge;
};

} // namespace nyav2
