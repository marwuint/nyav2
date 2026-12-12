// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/reconintra.c, av2/common/reconintra.h,
// av2/common/pred_common.h, av2/common/pred_common.c, av2/common/av2_common_int.h,
// av2/common/cfl.h, av2/common/intra_dip.h, av2/encoder/palette.c, av2/decoder/decodemv.c

#include "Entropy/intra_mode_writer.hpp"

#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Entropy/cdf.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/mv_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "Entropy/rate_estimator.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

using enum PredictionMode;

// Spec Reordered_Y_Mode (AVM reordered_y_mode).
constexpr std::array<PredictionMode, intra_mode_count> reordered_y_mode{
    Dc,
    Smooth,
    SmoothV,
    SmoothH,
    Paeth,
    D45,
    D67,
    V,
    D113,
    D135,
    D157,
    H,
    D203,
};

// Spec Default_Mode_List_Y (AVM default_mode_list_y): directional joint modes minus 5.
constexpr int directional_joint_mode_count = luma_joint_mode_count - non_directional_mode_count;
constexpr std::array<uint8_t, directional_joint_mode_count> default_mode_list_y{
    // clang-format off
    17, 45, 3, 10, 24, 31, 38, 52,
    15, 19, 43, 47, 1, 5, 8, 12, 22, 26, 29, 33, 36, 40, 50, 54,
    16, 18, 44, 46, 2, 4, 9, 11, 23, 25, 30, 32, 37, 39, 51, 53,
    14, 20, 42, 48, 0, 6, 7, 13, 21, 27, 28, 34, 35, 41, 49, 55,
    // clang-format on
};

template<class T, size_t N>
constexpr std::array<int, N> inverse_order(std::array<T, N> const& order) {
    std::array<int, N> index{};
    for (size_t i = 0; i < N; ++i) {
        index[static_cast<size_t>(order[i])] = static_cast<int>(i);
    }
    return index;
}

constexpr auto y_mode_position = inverse_order(reordered_y_mode);
constexpr auto default_directional_index = inverse_order(default_mode_list_y);

// Spec Default_Mode_List_Uv.
constexpr std::array<UvPredictionMode, chroma_mode_list_size> default_mode_list_uv{
    UvPredictionMode::Dc,
    UvPredictionMode::Smooth,
    UvPredictionMode::SmoothV,
    UvPredictionMode::SmoothH,
    UvPredictionMode::Paeth,
    UvPredictionMode::V,
    UvPredictionMode::H,
    UvPredictionMode::D45,
    UvPredictionMode::D135,
    UvPredictionMode::D67,
    UvPredictionMode::D113,
    UvPredictionMode::D157,
    UvPredictionMode::D203,
};

// Spec Fsc_Bsize_Groups (AVM fsc_bsize_groups).
constexpr std::array<uint8_t, block_size_count> fsc_bsize_groups{
    // clang-format off
    0, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 3, 3, 4, 4, 6, 6, 4, 4, 6, 6,
    // clang-format on
};

// AVM size_group_lookup (spec Size_Group).
constexpr std::array<uint8_t, block_size_count> size_group_lookup{
    // clang-format off
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2,
    // clang-format on
};

// AVM: CFL_SIGN_ZERO, CFL_SIGN_NEG, CFL_SIGN_POS.
constexpr int cfl_sign_zero = 0;
constexpr int cfl_sign_neg = 1;
constexpr int cfl_sign_pos = 2;
constexpr int cfl_sign_count = 3;

// get_palette_cache reads the above palette only inside a 64-row area, in 4x4 units.
constexpr int palette_cache_rows = 16;

// avm_ceil_log2 (spec CeilLog2 for n >= 1).
[[nodiscard]] int ceil_log2(int const n) {
    return n < 2 ? 0 : std::bit_width(static_cast<unsigned>(n - 1));
}

[[nodiscard]] int lossless_segment(IntraBlockSyntax const& block) {
    return block.tools.lossless[static_cast<size_t>(block.segment_id)] ? 1 : 0;
}

[[nodiscard]] bool at_superblock_start(IntraBlockSyntax const& block) {
    int const sb_mi = block_width_mi(block.tools.sb_size);
    return block.mi_row % sb_mi == 0 && block.mi_col % sb_mi == 0;
}

[[nodiscard]] int num_planes(IntraFrameTools const& tools) {
    return tools.monochrome ? 1 : 3;
}

// AV2 spec 5.20.5.3 use_intrabc (AVM write_mb_modes_kf).
template<class Encoder>
void write_use_intrabc(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!intrabc_flag_coded(block)) {
        NY_ASSERT(!block.use_intrabc);
        return;
    }
    auto const ctx = static_cast<size_t>(intrabc_context(block.neighbours));
    encoder.encode_flag(block.use_intrabc, fc.intrabc_cdf[ctx]);
}

// AV2 spec 5.20.5.10 read_skip (AVM write_skip_txfm), for an intra block copy block.
template<class Encoder>
void write_skip(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!skip_flag_coded(block)) {
        NY_ASSERT(block.skip);
        return;
    }
    auto const ctx = static_cast<size_t>(skip_context(block.neighbour_skips, false));
    encoder.encode_flag(block.skip, fc.skip_txfm_cdfs[ctx]);
}

// AV2 spec 5.20.10.3 (AVM write_gdf).
template<class Encoder>
void write_gdf(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (gdf_flag_coded(block)) {
        encoder.encode_flag(block.filters.use_gdf, fc.gdf_cdf);
    }
}

// AV2 spec 5.20.10.1 (AVM write_cdef). A skipped block reads no index unless
// cdef_on_skip_txfm_frame_enable.
template<class Encoder>
void write_cdef(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    std::optional<int> const& coded = block.filters.cdef_index;
    NY_ASSERT(!coded || !block.skip || block.tools.cdef_on_skip || !block.tools.cdef_frame_enable);
    if (!coded || !cdef_index_coded(block)) {
        return;
    }
    int const strengths = block.tools.cdef_strengths;
    int const index = *coded;
    NY_ASSERT(index >= 0 && index < strengths);
    if (strengths == 1) {
        return;
    }
    auto const ctx =
        static_cast<size_t>(cdef_index0_context(block.filters.cdef_left, block.filters.cdef_above));
    encoder.encode_flag(index == 0, fc.cdef_strength_index0_cdf[ctx]);
    if (index != 0 && strengths > 2) {
        encoder.encode_symbol(
            index - 1,
            fc.cdef_cdf[static_cast<size_t>(strengths - 3)],
            strengths - 1
        );
    }
}

// AV2 spec 5.20.10.2 (AVM write_ccso).
template<class Encoder>
void write_ccso(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!ccso_flags_coded(block)) {
        return;
    }
    for (int plane = 0; plane < num_planes(block.tools); ++plane) {
        auto const p = static_cast<size_t>(plane);
        if (block.tools.ccso_planes[p]) {
            auto const ctx = static_cast<size_t>(ccso_context(block.filters.ccso_left[p]));
            encoder.encode_flag(block.filters.ccso_blk[p], fc.ccso_cdf[p][ctx]);
        }
    }
}

// AV2 spec 5.20.5.11 (AVM write_delta_qindex).
template<class Encoder>
void write_delta_qindex(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!delta_qindex_coded(block)) {
        return;
    }
    int const delta = block.filters.delta_qindex;
    NY_ASSERT(delta >= -max_delta_qindex && delta <= max_delta_qindex);
    int const abs = std::abs(delta);
    encoder.encode_symbol(
        abs < delta_q_small ? abs : delta_q_small,
        fc.delta_q_cdf,
        delta_q_small + 1
    );
    if (abs >= delta_q_small) {
        // delta_q_abs = delta_q_abs_bits + (1 << delta_q_rem_bits) + DELTA_Q_SMALL - 2.
        auto const above = static_cast<unsigned>(abs - (delta_q_small - 2));
        int const rem_bits = std::bit_width(above) - 1;
        encoder.encode_literal(static_cast<uint32_t>(rem_bits - 1), 3);
        encoder.encode_literal(above - std::bit_floor(above), rem_bits);
    }
    if (abs > 0) {
        encoder.encode_literal(delta < 0 ? 1U : 0U, 1);
    }
}

// The five non-directional modes always lead the list. Only a directional neighbour
// on a block at least BLOCK_8X8 in the size order can change the remaining indices.
[[nodiscard]] int luma_mode_index(IntraBlockSyntax const& block, int const joint, int const ctx) {
    if (joint < non_directional_mode_count) {
        return joint;
    }
    if (ctx == 0 || to_index(block.size) < to_index(BlockSize::Block8x8)) {
        auto const direction = static_cast<size_t>(joint - non_directional_mode_count);
        return non_directional_mode_count + default_directional_index[direction];
    }
    auto const list = luma_mode_list(block.size, block.left_joint_mode, block.above_joint_mode);
    auto const* const found = std::ranges::find(list, joint);
    NY_ASSERT(found != list.end());
    return static_cast<int>(found - list.begin());
}

// AV2 spec 5.20.5.5, the y_mode_set to y_second_mode part (AVM write_intra_luma_mode).
template<class Encoder>
void write_luma_mode(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    int const joint = luma_joint_mode(block.luma.mode, block.luma.angle_delta);
    int const context = y_mode_index_context(block.left_joint_mode, block.above_joint_mode);
    int const mode_idx = luma_mode_index(block, joint, context);
    NY_ASSERT(
        luma_mode_list(
            block.size,
            block.left_joint_mode,
            block.above_joint_mode
        )[static_cast<size_t>(mode_idx)]
        == joint
    );
    auto const ctx = static_cast<size_t>(context);
    int const mode_set =
        mode_idx < first_mode_count ? 0 : 1 + ((mode_idx - first_mode_count) / second_mode_count);
    encoder.encode_symbol(mode_set, fc.y_mode_set_cdf, intra_mode_set_count);
    if (mode_set == 0) {
        int const low = mode_idx < luma_mode_index_count - 1 ? mode_idx : luma_mode_index_count - 1;
        encoder.encode_symbol(low, fc.y_mode_idx_cdf[ctx], luma_mode_index_count);
        if (low == luma_mode_index_count - 1) {
            encoder.encode_symbol(
                mode_idx - low,
                fc.y_mode_idx_offset_cdf[ctx],
                luma_mode_offset_count
            );
        }
    } else {
        encoder.encode_literal(
            static_cast<uint32_t>(
                mode_idx - first_mode_count - ((mode_set - 1) * second_mode_count)
            ),
            4
        );
    }
}

// AV2 spec 5.20.5.5 (AVM write_intra_prediction_modes, the luma part).
template<class Encoder>
void write_intra_y_mode(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    LumaModeSyntax const& luma = block.luma;
    bool const lossless = lossless_segment(block) != 0;
    if (lossless) {
        encoder.encode_flag(luma.dpcm != Dpcm::Off, fc.dpcm_cdf);
    } else {
        NY_ASSERT(luma.dpcm == Dpcm::Off);
    }
    if (luma.dpcm != Dpcm::Off) {
        NY_ASSERT(luma.mode == (luma.dpcm == Dpcm::Horizontal ? H : V) && luma.angle_delta == 0);
        encoder.encode_flag(luma.dpcm == Dpcm::Horizontal, fc.dpcm_vert_horz_cdf);
    } else {
        write_luma_mode(encoder, fc, block);
    }
    if (fsc_allowed(block.tools, block.size)) {
        auto const ctx = static_cast<size_t>(fsc_mode_context(block));
        auto const group = static_cast<size_t>(fsc_size_group(block.size));
        encoder.encode_flag(luma.fsc_mode, fc.fsc_mode_cdf[ctx][group]);
    } else {
        NY_ASSERT(!luma.fsc_mode);
    }
    if (luma.dpcm == Dpcm::Off && block.tools.enable_mrls && is_directional_mode(luma.mode)) {
        NY_ASSERT(luma.mrl_index >= 0 && luma.mrl_index < mrl_line_count);
        auto const ctx = static_cast<size_t>(mrl_index_context(block.neighbours));
        encoder.encode_symbol(luma.mrl_index, fc.mrl_index_cdf[ctx], mrl_line_count);
        if (luma.mrl_index > 0) {
            auto const sec_ctx = static_cast<size_t>(mrl_sec_index_context(block.neighbours));
            encoder.encode_flag(luma.mrl_sec_index, fc.multi_line_mrl_cdf[sec_ctx]);
        } else {
            NY_ASSERT(!luma.mrl_sec_index);
        }
    } else {
        NY_ASSERT(luma.mrl_index == 0 && !luma.mrl_sec_index);
    }
}

[[nodiscard]] int cfl_sign(int const alpha) {
    if (alpha == 0) {
        return cfl_sign_zero;
    }
    return alpha < 0 ? cfl_sign_neg : cfl_sign_pos;
}

// AV2 spec 5.20.7.32 (AVM write_cfl_index, write_mh_dir and write_cfl_alphas).
template<class Encoder>
void write_cfl_alphas(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    ChromaModeSyntax const& chroma = block.chroma;
    if (mhccp_allowed(block)) {
        if (block.tools.enable_cfl_intra) {
            encoder.encode_flag(chroma.cfl_type == CflType::MultiHypothesis, fc.cfl_mhccp_cdf);
        } else {
            NY_ASSERT(chroma.cfl_type == CflType::MultiHypothesis);
        }
    } else {
        NY_ASSERT(chroma.cfl_type != CflType::MultiHypothesis);
    }
    if (chroma.cfl_type != CflType::MultiHypothesis) {
        encoder.encode_symbol(static_cast<int>(chroma.cfl_type), fc.cfl_index_cdf, 2);
    }
    if (chroma.cfl_type == CflType::MultiHypothesis) {
        NY_ASSERT(chroma.mh_dir >= 0 && chroma.mh_dir < mhccp_direction_count);
        auto const group = static_cast<size_t>(size_group(block.size));
        encoder.encode_symbol(chroma.mh_dir, fc.filter_dir_cdf[group], mhccp_direction_count);
    }
    if (chroma.cfl_type != CflType::Explicit) {
        return;
    }
    NY_ASSERT(chroma.alpha_u >= -cfl_alphabet_size && chroma.alpha_u <= cfl_alphabet_size);
    NY_ASSERT(chroma.alpha_v >= -cfl_alphabet_size && chroma.alpha_v <= cfl_alphabet_size);
    NY_ASSERT(chroma.alpha_u != 0 || chroma.alpha_v != 0);
    int const sign_u = cfl_sign(chroma.alpha_u);
    int const sign_v = cfl_sign(chroma.alpha_v);
    // cfl_alpha_signs: signU = (signs + 1) / 3, signV = (signs + 1) % 3.
    encoder.encode_symbol((sign_u * cfl_sign_count) + sign_v - 1, fc.cfl_sign_cdf, 8);
    if (sign_u != cfl_sign_zero) {
        int const ctx = ((sign_u - 1) * cfl_sign_count) + sign_v;
        encoder.encode_symbol(
            std::abs(chroma.alpha_u) - 1,
            fc.cfl_alpha_cdf[static_cast<size_t>(ctx)],
            cfl_alphabet_size
        );
    }
    if (sign_v != cfl_sign_zero) {
        int const ctx = ((sign_v - 1) * cfl_sign_count) + sign_u;
        encoder.encode_symbol(
            std::abs(chroma.alpha_v) - 1,
            fc.cfl_alpha_cdf[static_cast<size_t>(ctx)],
            cfl_alphabet_size
        );
    }
}

// AV2 spec 5.20.5.6 and 5.20.7.32 (AVM write_intra_prediction_modes, the chroma part, and
// write_intra_uv_mode).
template<class Encoder>
void write_intra_uv_mode(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    ChromaModeSyntax const& chroma = block.chroma;
    NY_ASSERT(is_valid(chroma.mode));
    if (lossless_segment(block) != 0) {
        encoder.encode_flag(chroma.dpcm != Dpcm::Off, fc.dpcm_uv_cdf);
        if (chroma.dpcm != Dpcm::Off) {
            NY_ASSERT(
                chroma.mode
                == (chroma.dpcm == Dpcm::Horizontal ? UvPredictionMode::H : UvPredictionMode::V)
            );
            encoder.encode_flag(chroma.dpcm == Dpcm::Horizontal, fc.dpcm_uv_vert_horz_cdf);
            return;
        }
    } else {
        NY_ASSERT(chroma.dpcm == Dpcm::Off);
    }
    if (cfl_allowed(block) || mhccp_allowed(block)) {
        auto const ctx =
            static_cast<size_t>(is_cfl_context(block.chroma_above_cfl, block.chroma_left_cfl));
        encoder.encode_flag(chroma.mode == UvPredictionMode::Cfl, fc.cfl_cdf[ctx]);
        if (chroma.mode == UvPredictionMode::Cfl) {
            write_cfl_alphas(encoder, fc, block);
            return;
        }
    } else {
        NY_ASSERT(chroma.mode != UvPredictionMode::Cfl);
    }
    std::array<UvPredictionMode, chroma_mode_list_size> const list =
        chroma_mode_list(block.luma.mode);
    int uv_mode = 0;
    while (list[static_cast<size_t>(uv_mode)] != chroma.mode) {
        ++uv_mode;
    }
    auto const ctx = static_cast<size_t>(is_directional_mode(block.luma.mode) ? 1 : 0);
    int const low = uv_mode < chroma_mode_index_count - 1 ? uv_mode : chroma_mode_index_count - 1;
    encoder.encode_symbol(low, fc.uv_mode_cdf[ctx], chroma_mode_index_count);
    if (low == chroma_mode_index_count - 1) {
        encoder.encode_literal(static_cast<uint32_t>(uv_mode - low), 3);
    }
}

// AV2 spec 5.20.8.1 (AVM write_palette_mode_info, write_palette_colors_y and
// delta_encode_palette_colors).
template<class Encoder>
void write_palette(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!palette_allowed(block)) {
        return;
    }
    Palette const& palette = block.palette;
    encoder.encode_flag(palette.size > 0, fc.palette_y_mode_cdf);
    if (palette.size == 0) {
        return;
    }
    encoder.encode_symbol(
        palette.size - palette_min_size,
        fc.palette_y_size_cdf,
        palette_max_size - palette_min_size + 1
    );
    int const bit_depth = bit_count(block.tools.bit_depth);
    int const levels = static_cast<int>(1U << static_cast<unsigned>(bit_depth));
    std::span<uint16_t const> const colors(
        palette.colors.data(),
        static_cast<size_t>(palette.size)
    );
    for (size_t i = 0; i < colors.size(); ++i) {
        NY_ASSERT(colors[i] < levels && (i == 0 || colors[i - 1] < colors[i]));
    }

    // use_palette_color_cache_y: set on the first copy of each cache color the palette holds,
    // as AVM's encoder does (av2_index_color_cache).
    PaletteCache const cache = palette_cache(block);
    std::span<uint16_t const> const cached(cache.colors.data(), static_cast<size_t>(cache.size));
    std::array<bool, palette_max_size> from_cache{};
    int taken = 0;
    for (size_t i = 0; i < cached.size() && taken < palette.size; ++i) {
        bool const repeat = std::ranges::find(cached.first(i), cached[i]) != cached.first(i).end();
        auto const match = std::ranges::find(colors, cached[i]);
        bool const use = !repeat && match != colors.end();
        encoder.encode_literal(use ? 1 : 0, 1);
        if (use) {
            from_cache[static_cast<size_t>(match - colors.begin())] = true;
            ++taken;
        }
    }

    // The other colors, ascending: the first in BitDepth bits, then each step minus one in a
    // width that starts wide enough for the largest step and narrows to what is left below
    // 1 << BitDepth.
    std::array<int, palette_max_size> rest{};
    size_t count = 0;
    for (size_t i = 0; i < colors.size(); ++i) {
        if (!from_cache[i]) {
            rest[count++] = colors[i];
        }
    }
    if (count == 0) {
        return;
    }
    encoder.encode_literal(static_cast<uint32_t>(rest[0]), bit_depth);
    if (count == 1) {
        return;
    }
    int max_delta = 0;
    for (size_t i = 1; i < count; ++i) {
        max_delta = std::max(max_delta, rest[i] - rest[i - 1]);
    }
    int const min_bits = bit_depth - 3;
    int bits = std::max(ceil_log2(max_delta), min_bits);
    encoder.encode_literal(static_cast<uint32_t>(bits - min_bits), 2);
    int range = levels - rest[0] - 1;
    for (size_t i = 1; i < count; ++i) {
        int const delta = rest[i] - rest[i - 1];
        encoder.encode_literal(static_cast<uint32_t>(delta - 1), bits);
        range -= delta;
        bits = std::min(bits, ceil_log2(range));
    }
}

// AV2 spec 5.20.7.9 (AVM write_intra_dip_mode_info). AVM writes dip_transpose only for sizes
// with a transposed mode, which is every size; the spec always reads it.
template<class Encoder>
void write_dip(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (!dip_allowed(block)) {
        return;
    }
    LumaModeSyntax const& luma = block.luma;
    auto const ctx = static_cast<size_t>(dip_context(block.neighbours));
    encoder.encode_flag(luma.use_dip, fc.intra_dip_cdf[ctx]);
    if (luma.use_dip) {
        encoder.encode_literal(luma.dip_transpose ? 1 : 0, 1);
        encoder.encode_symbol(luma.dip_mode, fc.intra_dip_mode_n6_cdf, dip_mode_count);
    }
}

} // namespace

int luma_joint_mode(PredictionMode const mode, int const angle_delta) {
    int const position = y_mode_position[to_index(mode)];
    if (position < non_directional_mode_count) {
        return position;
    }
    return non_directional_mode_count
           + ((position - non_directional_mode_count) * angle_delta_count) + angle_delta
           + max_angle_delta;
}

// AV2 spec 5.20.5.5, get_intra_y_mode_set.
std::array<uint8_t, luma_joint_mode_count> luma_mode_list(
    BlockSize const size,
    int const left_joint_mode,
    int const above_joint_mode
) {
    std::array<uint8_t, luma_joint_mode_count> list{};
    std::array<bool, luma_joint_mode_count> selected{};
    size_t count = 0;
    auto const add = [&](int const joint) {
        list[count++] = static_cast<uint8_t>(joint);
        selected[static_cast<size_t>(joint)] = true;
    };
    for (int mode = 0; mode < non_directional_mode_count; ++mode) {
        add(mode);
    }
    if (to_index(size) >= to_index(BlockSize::Block8x8)) {
        std::array<int, 2> dir_modes{};
        int dir_count = 0;
        for (int const joint : {left_joint_mode, above_joint_mode}) {
            if (joint >= non_directional_mode_count && (dir_count == 0 || joint != dir_modes[0])) {
                dir_modes[static_cast<size_t>(dir_count++)] = joint;
                add(joint);
            }
        }
        if (block_width(size) * block_height(size) > 64) {
            for (int i = 1; i <= 4; ++i) {
                for (int j = 0; j < dir_count; ++j) {
                    for (int const sign : {-1, 1}) {
                        int mode = dir_modes[static_cast<size_t>(j)] - non_directional_mode_count
                                   + (i * sign);
                        if (mode < 0) {
                            mode += directional_joint_mode_count;
                        } else if (mode >= directional_joint_mode_count) {
                            mode -= directional_joint_mode_count;
                        }
                        int const joint = mode + non_directional_mode_count;
                        if (!selected[static_cast<size_t>(joint)]) {
                            add(joint);
                        }
                    }
                }
            }
        }
    }
    for (uint8_t const mode : default_mode_list_y) {
        if (!selected[mode + size_t{non_directional_mode_count}]) {
            add(mode + non_directional_mode_count);
        }
    }
    NY_ASSERT(count == list.size());
    return list;
}

// AV2 spec 5.20.5.6, get_intra_uv_mode_set.
std::array<UvPredictionMode, chroma_mode_list_size> chroma_mode_list(PredictionMode const y_mode) {
    std::array<UvPredictionMode, chroma_mode_list_size> list{};
    size_t count = 0;
    bool const directional = is_directional_mode(y_mode);
    if (directional) {
        list[count++] = static_cast<UvPredictionMode>(to_index(y_mode));
    }
    for (UvPredictionMode const mode : default_mode_list_uv) {
        if (!directional || to_index(mode) != to_index(y_mode)) {
            list[count++] = mode;
        }
    }
    NY_ASSERT(count == list.size());
    return list;
}

// AV2 spec 8.3.2.
int y_mode_index_context(int const left_joint_mode, int const above_joint_mode) {
    return (left_joint_mode >= non_directional_mode_count ? 1 : 0)
           + (above_joint_mode >= non_directional_mode_count ? 1 : 0);
}

int fsc_mode_context(std::array<IntraNeighbour, 2> const& neighbours) {
    int ctx = 0;
    for (IntraNeighbour const& n : neighbours) {
        ctx += n.fsc_mode ? 1 : 0;
    }
    return ctx;
}

int fsc_mode_context(IntraBlockSyntax const& block) {
    constexpr int inter_context = 3;
    return block.tools.frame_is_intra || block.intra_region ? fsc_mode_context(block.neighbours)
                                                            : inter_context;
}

int fsc_size_group(BlockSize const size) {
    return fsc_bsize_groups[to_index(size)];
}

int mrl_index_context(std::array<IntraNeighbour, 2> const& neighbours) {
    int ctx = 0;
    for (IntraNeighbour const& n : neighbours) {
        ctx += n.uses_mrl > 0 ? 1 : 0;
    }
    return ctx;
}

int mrl_sec_index_context(std::array<IntraNeighbour, 2> const& neighbours) {
    int ctx = 0;
    for (IntraNeighbour const& n : neighbours) {
        ctx += n.uses_mrl == 2 ? 1 : 0;
    }
    return ctx;
}

int dip_context(std::array<IntraNeighbour, 2> const& neighbours) {
    int ctx = 0;
    for (IntraNeighbour const& n : neighbours) {
        ctx += n.use_dip ? 1 : 0;
    }
    return ctx;
}

int intrabc_context(std::array<IntraNeighbour, 2> const& neighbours) {
    int ctx = 0;
    for (IntraNeighbour const& n : neighbours) {
        ctx += n.intrabc ? 1 : 0;
    }
    return ctx;
}

int skip_context(std::array<bool, 2> const& neighbour_skips, bool const skip_mode) {
    constexpr int skip_mode_offset = 3; // SKIP_CONTEXTS >> 1
    int ctx = skip_mode ? skip_mode_offset : 0;
    for (bool const skip : neighbour_skips) {
        ctx += skip ? 1 : 0;
    }
    return ctx;
}

bool segment_skip_active(IntraBlockSyntax const& block) {
    return block.tools.segmentation_enabled
           && block.tools.seg_skip[static_cast<size_t>(block.segment_id)];
}

bool segment_globalmv_active(IntraBlockSyntax const& block) {
    return block.tools.segmentation_enabled
           && block.tools.seg_globalmv[static_cast<size_t>(block.segment_id)];
}

// AV2 spec 5.18.2: HasLosslessSegment over the MaxSegments segments (16 with enable_ext_seg,
// 8 without), as AVM's decoder computes has_lossless_segment.
bool has_lossless_segment(IntraFrameTools const& tools) {
    auto const segments =
        static_cast<size_t>(tools.enable_ext_seg ? max_segments : segment_id_alphabet_size);
    return std::ranges::any_of(std::span(tools.lossless).first(segments), [](bool const lossless) {
        return lossless;
    });
}

bool skip_flag_coded(IntraBlockSyntax const& block) {
    return !(block.tools.segid_preskip && segment_skip_active(block));
}

bool segment_id_coded(IntraFrameTools const& tools, bool const skip_flag) {
    return !skip_flag || has_lossless_segment(tools);
}

int is_cfl_context(bool const chroma_above_cfl, bool const chroma_left_cfl) {
    return (chroma_above_cfl ? 1 : 0) + (chroma_left_cfl ? 1 : 0);
}

int size_group(BlockSize const size) {
    return size_group_lookup[to_index(size)];
}

// AV2 spec 5.20.5.8 and 8.3.2 seg_id_ext_flag / segment_id.
SegmentPrediction predict_segment_id(SegmentNeighbours const& neighbours) {
    int const ul = neighbours.above_left;
    int const u = neighbours.above;
    int const l = neighbours.left;
    SegmentPrediction prediction;
    if (u == -1) {
        prediction.pred = l == -1 ? 0 : l;
    } else if (l == -1) {
        prediction.pred = u;
    } else {
        prediction.pred = ul == u ? u : l;
    }
    if (ul < 0) {
        prediction.context = 0;
    } else if (ul == u && ul == l) {
        prediction.context = 2;
    } else if (ul == u || ul == l || u == l) {
        prediction.context = 1;
    }
    return prediction;
}

int neg_interleave(int const segment_id, int const pred, int const max) {
    int const diff = segment_id - pred;
    if (pred == 0) {
        return segment_id;
    }
    if (pred >= max - 1) {
        return -segment_id + max - 1;
    }
    bool const near = 2 * pred < max ? std::abs(diff) <= pred : std::abs(diff) < max - pred;
    if (near) {
        return diff > 0 ? (diff * 2) - 1 : -diff * 2;
    }
    return 2 * pred < max ? segment_id : max - segment_id - 1;
}

int cdef_index0_context(std::optional<int> const left, std::optional<int> const above) {
    int ctx = 0;
    int count = 0;
    for (std::optional<int> const neighbour : {left, above}) {
        if (neighbour) {
            ctx += *neighbour == 0 ? 1 : 0;
            ++count;
        }
    }
    if (ctx != 0 && count == ctx) {
        ++ctx;
    }
    return ctx;
}

int ccso_context(std::optional<bool> const left) {
    return left && *left ? 2 : 0;
}

// AV2 spec 5.20.5.5, allow_fsc_intra.
bool fsc_allowed(IntraFrameTools const& tools, BlockSize const size) {
    constexpr int fsc_max = 32;
    return tools.enable_idtx_intra && block_width(size) <= fsc_max && block_height(size) <= fsc_max;
}

// AV2 spec 5.20.5.6, cflAllowed.
bool cfl_allowed(IntraBlockSyntax const& block) {
    IntraFrameTools const& tools = block.tools;
    if (!tools.enable_cfl_intra) {
        return false;
    }
    if (block.tree == TreeType::Chroma && tools.frame_is_intra && !block.cfl_allowed_in_sdp) {
        return false;
    }
    BlockSize const plane_size = subsampled_size(block.chroma_size, tools.ss_x, tools.ss_y);
    NY_ASSERT(is_valid(plane_size));
    if (lossless_segment(block) != 0) {
        return plane_size == BlockSize::Block4x4;
    }
    return block_width(plane_size) <= 64 && block_height(plane_size) <= 64;
}

// AV2 spec 5.20.5.6, is_mhccp_allowed.
bool mhccp_allowed(IntraBlockSyntax const& block) {
    IntraFrameTools const& tools = block.tools;
    if (!tools.enable_mhccp) {
        return false;
    }
    if (block.tree == TreeType::Chroma && tools.frame_is_intra && !block.cfl_allowed_in_sdp) {
        return false;
    }
    BlockSize const plane_size = subsampled_size(block.chroma_size, tools.ss_x, tools.ss_y);
    NY_ASSERT(is_valid(plane_size));
    if (lossless_segment(block) != 0) {
        return plane_size == BlockSize::Block4x4;
    }
    int const w = block_width(plane_size);
    int const h = block_height(plane_size);
    return (w > 4 || h > 4) && w <= 32 && h <= 32;
}

// AV2 spec 5.20.5.3: palette_mode_info for MiSize >= BLOCK_8X8 (by enum value) up to 64x64,
// and has_palette_y in it for luma with YMode DC_PRED.
bool palette_allowed(IntraBlockSyntax const& block) {
    return block.tools.allow_screen_content_tools
           && to_index(block.size) >= to_index(BlockSize::Block8x8) && block_width(block.size) <= 64
           && block_height(block.size) <= 64 && block.tree != TreeType::Chroma
           && block.luma.mode == PredictionMode::Dc;
}

// AV2 spec 5.20.8.1.
PaletteCache palette_cache(IntraBlockSyntax const& block) {
    Palette const none;
    Palette const& above = block.mi_row % palette_cache_rows != 0 ? block.above_palette : none;
    Palette const& left = block.left_palette;
    PaletteCache cache;
    auto const add = [&cache](uint16_t const color) {
        cache.colors[static_cast<size_t>(cache.size++)] = color;
    };
    for (size_t i = 0; std::cmp_less(i, above.size) || std::cmp_less(i, left.size); ++i) {
        if (std::cmp_less(i, above.size)) {
            add(above.colors[i]);
        }
        if (std::cmp_less(i, left.size)) {
            add(left.colors[i]);
        }
    }
    return cache;
}

// AV2 spec 5.20.7.9, called for the luma and shared trees.
bool dip_allowed(IntraBlockSyntax const& block) {
    int const w = block_width(block.size);
    int const h = block_height(block.size);
    return block.tools.enable_intra_dip && block.tree != TreeType::Chroma
           && block.luma.mode == PredictionMode::Dc && block.palette.size == 0 && w > 4 && h > 4
           && w * h >= 128;
}

// AV2 spec 5.20.5.3.
bool intrabc_flag_coded(IntraBlockSyntax const& block) {
    int const w = block_width(block.size);
    int const h = block_height(block.size);
    return block.tools.allow_intrabc && block.tree != TreeType::Chroma && w <= 64 && h <= 64
           && block.size != BlockSize::Block64x64;
}

bool codes_chroma(IntraBlockSyntax const& block) {
    return !block.tools.monochrome && block.tree != TreeType::Luma && block.is_chroma_ref;
}

// AV2 spec 5.20.10.3.
bool gdf_flag_coded(IntraBlockSyntax const& block) {
    IntraFrameTools const& tools = block.tools;
    if (!tools.gdf_per_block || block.tree == TreeType::Chroma || !at_superblock_start(block)) {
        return false;
    }
    int const sb_mi = block_width_mi(tools.sb_size);
    int const sb_per_gdf = tools.gdf_block_size / block_width(tools.sb_size);
    NY_ASSERT(sb_per_gdf >= 1);
    return (block.mi_row / sb_mi) % sb_per_gdf == 0 && (block.mi_col / sb_mi) % sb_per_gdf == 0;
}

// AV2 spec 5.20.10.1.
bool cdef_index_coded(IntraBlockSyntax const& block) {
    return block.tools.cdef_frame_enable && block.tree != TreeType::Chroma
           && (!block.skip || block.tools.cdef_on_skip) && block.filters.cdef_index.has_value();
}

// AV2 spec 5.20.10.2.
bool ccso_flags_coded(IntraBlockSyntax const& block) {
    IntraFrameTools const& tools = block.tools;
    unsigned const unit_mi = 1U << static_cast<unsigned>(tools.ccso_unit_log2 - 2);
    return tools.enable_ccso && block.tree != TreeType::Chroma
           && static_cast<unsigned>(block.mi_row) % unit_mi == 0
           && static_cast<unsigned>(block.mi_col) % unit_mi == 0;
}

// AV2 spec 5.20.5.11. ReadDeltas holds for the first block of a superblock, the one at its
// corner; a skipped block as large as the superblock reads no delta.
bool delta_qindex_coded(IntraBlockSyntax const& block) {
    return block.tools.delta_q_present && block.tree != TreeType::Chroma
           && at_superblock_start(block) && (block.size != block.tools.sb_size || !block.skip);
}

// AV2 spec 5.20.5.7 and 5.20.5.8 (AVM write_segment_id).
template<class Encoder>
void write_segment_id(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block,
    bool const skip_flag
) {
    IntraFrameTools const& tools = block.tools;
    NY_ASSERT(block.segment_id >= 0 && block.segment_id <= tools.last_active_segid);
    SegmentPrediction const prediction = predict_segment_id(block.segment_neighbours);
    if (!segment_id_coded(tools, skip_flag)) {
        NY_ASSERT(block.segment_id == prediction.pred);
        return;
    }
    int const coded_id =
        neg_interleave(block.segment_id, prediction.pred, tools.last_active_segid + 1);
    auto const ctx = static_cast<size_t>(prediction.context);
    bool const extended = coded_id >= segment_id_alphabet_size;
    if (tools.enable_ext_seg) {
        encoder.encode_flag(extended, fc.seg.seg_id_ext_flag_cdf[ctx]);
    } else {
        NY_ASSERT(!extended);
    }
    Cdf<8>& cdf = extended ? fc.seg.spatial_pred_seg_cdf1[ctx] : fc.seg.spatial_pred_seg_cdf[ctx];
    encoder.encode_symbol(
        extended ? coded_id - segment_id_alphabet_size : coded_id,
        cdf,
        segment_id_alphabet_size
    );
}

// AV2 spec 5.20.5.3 and 5.20.7.1.
template<class Encoder>
void write_block_filters(Encoder& encoder, FrameContext& fc, IntraBlockSyntax const& block) {
    if (block.tree == TreeType::Chroma) {
        return;
    }
    write_gdf(encoder, fc, block);
    write_cdef(encoder, fc, block);
    write_ccso(encoder, fc, block);
    write_delta_qindex(encoder, fc, block);
}

// AV2 spec 5.20.5.3 (after read_intrabc_info's branch) and 5.20.7.5.
template<class Encoder>
void write_intra_block_mode_info(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block
) {
    if (block.tree != TreeType::Chroma) {
        write_intra_y_mode(encoder, fc, block);
    }
    if (codes_chroma(block)) {
        write_intra_uv_mode(encoder, fc, block);
    }
    write_palette(encoder, fc, block);
    write_dip(encoder, fc, block);
}

bool intrabc_block_codable(IntraBlockSyntax const& block) {
    return intrabc_flag_coded(block) && intrabc_syntax_codable(block.intrabc)
           && (block.skip || skip_flag_coded(block)) && block.palette.size == 0
           && !block.luma.use_dip && !block.luma.fsc_mode && block.luma.dpcm == Dpcm::Off;
}

// AV2 spec 5.20.5.3 (AVM write_mb_modes_kf).
template<class Encoder>
void write_intra_frame_mode_info(
    Encoder& encoder,
    FrameContext& fc,
    IntraBlockSyntax const& block
) {
    IntraFrameTools const& tools = block.tools;
    bool const codes_segment = tools.segmentation_enabled && block.tree != TreeType::Chroma;
    // An intra block reads no skip_flag; SEG_LVL_SKIP is for inter and intra block copy blocks.
    NY_ASSERT(block.use_intrabc || (!block.skip && !segment_skip_active(block)));
    if (codes_segment && tools.segid_preskip) {
        write_segment_id(encoder, fc, block, false);
    }
    write_use_intrabc(encoder, fc, block);
    if (block.use_intrabc) {
        write_skip(encoder, fc, block);
    }
    if (codes_segment && !tools.segid_preskip) {
        write_segment_id(encoder, fc, block, block.skip);
    }
    write_block_filters(encoder, fc, block);
    if (block.use_intrabc) {
        write_intrabc_info(encoder, fc, block.intrabc);
    } else {
        write_intra_block_mode_info(encoder, fc, block);
    }
}

template void write_intra_frame_mode_info<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    IntraBlockSyntax const&
);
template void write_intra_frame_mode_info<CostCounter>(
    CostCounter&,
    FrameContext&,
    IntraBlockSyntax const&
);

template void write_segment_id<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    IntraBlockSyntax const&,
    bool
);
template void write_segment_id<CostCounter>(
    CostCounter&,
    FrameContext&,
    IntraBlockSyntax const&,
    bool
);
template void write_block_filters<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    IntraBlockSyntax const&
);
template void write_block_filters<CostCounter>(
    CostCounter&,
    FrameContext&,
    IntraBlockSyntax const&
);
template void write_intra_block_mode_info<RangeEncoder>(
    RangeEncoder&,
    FrameContext&,
    IntraBlockSyntax const&
);
template void write_intra_block_mode_info<CostCounter>(
    CostCounter&,
    FrameContext&,
    IntraBlockSyntax const&
);

} // namespace nyav2
