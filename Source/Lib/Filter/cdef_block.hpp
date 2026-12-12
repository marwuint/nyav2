// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear

// Derived from avm: av2/common/cdef_block.c, av2/common/cdef_block.h, av2/common/cdef.h
#pragma once

#include "Common/sample.hpp"
#include "Dsp/distortion.hpp"
#include "Globals/contracts.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace nyav2 {

// Layout of AVM's padded 16-bit CDEF input buffer. A block is filtered from a window of this
// buffer: two rows above and below and eight columns left and right are readable, and samples
// that lie outside the frame hold `cdef_very_large`.
inline constexpr int cdef_max_sb_size = 256;
inline constexpr int cdef_vborder = 2;
inline constexpr int cdef_hborder = 8;
inline constexpr int cdef_bstride = (((cdef_max_sb_size + (2 * cdef_hborder)) + 7) / 8) * 8;
inline constexpr int cdef_inbuf_size = cdef_bstride * (cdef_max_sb_size + (2 * cdef_vborder));
inline constexpr Sample cdef_very_large = 0x4000;

// Direction offsets in the padded buffer, with two padding entries at each end so that
// `dir + 2` and `dir - 2` need no wrapping. Entry `i` of this table is direction `i - 2`.
inline constexpr auto cdef_directions_padded = std::to_array<std::array<int, 2>>({
    {(1 * cdef_bstride) + 0, (2 * cdef_bstride) + 0},
    {(1 * cdef_bstride) + 0, (2 * cdef_bstride) - 1},
    {(-1 * cdef_bstride) + 1, (-2 * cdef_bstride) + 2},
    {(0 * cdef_bstride) + 1, (-1 * cdef_bstride) + 2},
    {(0 * cdef_bstride) + 1, (0 * cdef_bstride) + 2},
    {(0 * cdef_bstride) + 1, (1 * cdef_bstride) + 2},
    {(1 * cdef_bstride) + 1, (2 * cdef_bstride) + 2},
    {(1 * cdef_bstride) + 0, (2 * cdef_bstride) + 1},
    {(1 * cdef_bstride) + 0, (2 * cdef_bstride) + 0},
    {(1 * cdef_bstride) + 0, (2 * cdef_bstride) - 1},
    {(-1 * cdef_bstride) + 1, (-2 * cdef_bstride) + 2},
    {(0 * cdef_bstride) + 1, (-1 * cdef_bstride) + 2},
});

// Offsets for direction `dir` in [-2, 9], where [0, 7] are the real directions.
[[nodiscard]] constexpr std::array<int, 2> cdef_direction(int dir) NY_PRE(dir >= -2 && dir <= 9) {
    // Unsigned wraparound makes `dir == -2` index 0.
    return cdef_directions_padded[static_cast<size_t>(dir) + 2U];
}

// Primary taps, selected by bit `coeff_shift` of the primary strength.
inline constexpr std::array<std::array<int, 2>, 2> cdef_pri_taps{{{{4, 2}}, {{3, 3}}}};
inline constexpr std::array<int, 2> cdef_sec_taps{{2, 1}};

// Result of the direction search on one 8x8 block.
struct CdefDirection {
    int dir = 0; // 0 is 45 degrees up-right, 2 is horizontal, and so on
    int32_t var = 0;

    friend constexpr bool operator==(CdefDirection const&, CdefDirection const&) = default;
};

[[nodiscard]] constexpr bool cdef_find_dir_args_valid(ConstPlaneView block) {
    return block.width == 8 && block.height == 8;
}

// Direction search on an 8x8 block of samples of bit depth `depth`
// (av2_cdef_find_dir_c). Samples must not exceed `max_sample(depth)`.
[[nodiscard]] CdefDirection cdef_find_dir(ConstPlaneView block, BitDepth depth) NY_PRE(
    cdef_find_dir_args_valid(block)
);

// Which taps a filter call uses. The values are AVM's `strength_index`, so
// `cdef_filter_kind` reproduces how `av2_cdef_filter_fb` picks `av2_cdef_filter_16_<n>`.
enum class CdefFilterKind : uint8_t {
    PrimaryAndSecondary = 0,
    PrimaryOnly = 1,
    SecondaryOnly = 2,
    Copy = 3,
};

[[nodiscard]] constexpr CdefFilterKind cdef_filter_kind(int pri_strength, int sec_strength) {
    return static_cast<CdefFilterKind>((sec_strength == 0 ? 1 : 0) + (pri_strength == 0 ? 2 : 0));
}

struct CdefFilterParams {
    int pri_strength = 0;
    int sec_strength = 0;
    int dir = 0; // [0, 7]
    int pri_damping = 0;
    int sec_damping = 0;
    BitDepth depth = BitDepth::Ten;
};

// The largest strength a filter takes. AVM's strengths are at most 15 << 4 (the primary one
// before its variance adjustment) and the sums of the taps then fit 16 bits with room to
// spare, which the SIMD variants rely on.
inline constexpr int cdef_max_strength = 1023;

[[nodiscard]] constexpr bool cdef_filter_args_valid(
    PlaneView dst,
    ConstPlaneView in,
    CdefFilterParams const& params
) {
    return in.stride == cdef_bstride && (in.width == 4 || in.width == 8)
           && (in.height == 4 || in.height == 8) && dst.width == in.width && dst.height == in.height
           && params.dir >= 0 && params.dir <= 7 && params.pri_strength >= 0
           && params.pri_strength <= cdef_max_strength && params.sec_strength >= 0
           && params.sec_strength <= cdef_max_strength;
}

// Filters one block (av2_cdef_filter_16_0_c to _3_c). `in` points at the block's own top left
// sample inside the padded buffer: its stride is `cdef_bstride` and its width and height are
// the block size (4 or 8). The border around it must be readable (see `cdef_vborder`,
// `cdef_hborder`): a kernel reads two rows above and below the block and two columns left and
// right of it. `dst` has the block size and any stride.
void cdef_filter_block(
    CdefFilterKind kind,
    PlaneView dst,
    ConstPlaneView in,
    CdefFilterParams const& params
) NY_PRE(cdef_filter_args_valid(dst, in, params));

// The AVX2 variants (cdef_block_avx2.cpp): the same contracts and output.
namespace avx2 {

[[nodiscard]] CdefDirection cdef_find_dir(ConstPlaneView block, BitDepth depth) NY_PRE(
    cdef_find_dir_args_valid(block)
);

void cdef_filter_block(
    CdefFilterKind kind,
    PlaneView dst,
    ConstPlaneView in,
    CdefFilterParams const& params
) NY_PRE(cdef_filter_args_valid(dst, in, params));

} // namespace avx2

// The AVX-512 variant of the filter (cdef_block_avx512.cpp): the same contract and output.
// There is none of `cdef_find_dir`.
namespace avx512 {

void cdef_filter_block(
    CdefFilterKind kind,
    PlaneView dst,
    ConstPlaneView in,
    CdefFilterParams const& params
) NY_PRE(cdef_filter_args_valid(dst, in, params));

} // namespace avx512

// The kernels `cdef_filter_unit_rows` and `cdef_search_unit` run: the scalar ones by default,
// the encoder's dispatch table's when it passes them (`cdef_kernels` in
// Kernel/kernel_table.hpp; Filter cannot include Kernel). Only the search measures `sse`.
struct CdefKernels {
    CdefDirection (*find_dir)(ConstPlaneView, BitDepth) = cdef_find_dir;
    void (*filter_block)(CdefFilterKind, PlaneView, ConstPlaneView, CdefFilterParams const&) =
        cdef_filter_block;
    int64_t (*sse)(ConstPlaneView, ConstPlaneView) = nyav2::sse;
};

} // namespace nyav2
