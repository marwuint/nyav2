// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c, av2/common/av2_common_int.h, av2/common/blockd.h,
// av2/common/common_data.h

#include "Entropy/partition_writer.hpp"

#include "Entropy/rate_estimator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

namespace {

[[nodiscard]] bool is_horz(PartitionType const p) {
    return p == PartitionType::Horz || p == PartitionType::Horz3 || p == PartitionType::Horz4A
           || p == PartitionType::Horz4B;
}

[[nodiscard]] bool is_vert(PartitionType const p) {
    return p == PartitionType::Vert || p == PartitionType::Vert3 || p == PartitionType::Vert4A
           || p == PartitionType::Vert4B;
}

// AV2 spec 5.20.3.1, H_Partition_Midsize: the size of the two middle parts of a 3-way split.
[[nodiscard]] BlockSize h_partition_midsize(BlockSize const size) {
    return subsize(PartitionType::Vert, subsize(PartitionType::Horz, size));
}

// AV2 spec 5.20.3.2: is_chroma_offset_for_subsize.
[[nodiscard]] bool is_chroma_offset_for_subsize(
    BlockSize const sub,
    int const ss_x,
    int const ss_y
) {
    return (ss_y != 0 && block_height_mi_log2(sub) == 0)
           || (ss_x != 0 && block_width_mi_log2(sub) == 0);
}

// AV2 spec 5.20.3.2: is_chroma_offset_for_partition.
[[nodiscard]] bool is_chroma_offset_for_partition(
    PartitionType const p,
    BlockSize const size,
    int const ss_x,
    int const ss_y
) {
    if (is_chroma_offset_for_subsize(partition_subsize(p, size), ss_x, ss_y)) {
        return true;
    }
    if (p == PartitionType::Horz3) {
        bool const middle_chroma = size == BlockSize::Block8x32 && ss_x != 0;
        if (!middle_chroma && is_chroma_offset_for_subsize(h_partition_midsize(size), ss_x, ss_y)) {
            return true;
        }
    }
    return false;
}

// AV2 spec 5.20.3.2: rect_type_implied_by_bsize; false when the size implies no direction.
[[nodiscard]] bool rect_type_implied_by_bsize(
    BlockSize const size,
    TreeType const tree_type,
    RectType& rect_type
) {
    using enum BlockSize;
    if (size == Block4x8 || size == Block64x128 || size == Block128x256 || size == Block4x16) {
        rect_type = RectType::Horz;
        return true;
    }
    if (size == Block8x4 || size == Block128x64 || size == Block256x128 || size == Block16x4) {
        rect_type = RectType::Vert;
        return true;
    }
    if (tree_type == TreeType::Chroma) {
        if (size == Block8x16 || size == Block8x32) {
            rect_type = RectType::Horz;
            return true;
        }
        if (size == Block16x8 || size == Block32x8) {
            rect_type = RectType::Vert;
            return true;
        }
    }
    return false;
}

// AV2 spec 5.20.3.2: is_ext_partition_allowed.
[[nodiscard]] bool is_ext_partition_allowed(
    PartitionPicture const& picture,
    TreeType const tree_type,
    BlockSize const size,
    RectType const rect_type
) {
    if (!picture.enable_ext_partitions) {
        return false;
    }
    int const w = block_width(size);
    int const h = block_height(size);
    return tree_type != TreeType::Chroma || (rect_type == RectType::Horz && h > 16 && w > 8)
           || (rect_type == RectType::Vert && w > 16 && h > 8);
}

// AV2 spec 5.20.3.2: is_uneven_4way_partition_allowed.
[[nodiscard]] bool is_uneven_4way_partition_allowed(
    PartitionPicture const& picture,
    TreeType const tree_type,
    BlockSize const size,
    RectType const rect_type
) {
    if (!picture.enable_uneven_4way_partitions) {
        return false;
    }
    return tree_type != TreeType::Chroma
           || (rect_type == RectType::Horz && block_height(size) == 64)
           || (rect_type == RectType::Vert && block_width(size) == 64);
}

// AV2 spec 5.20.3.2: check_chroma.
[[nodiscard]] bool check_chroma(PartitionPicture const& picture, PartitionBlock const& block) {
    if (subsampled_size(block.size, picture.ss_x, picture.ss_y) == BlockSize::Invalid) {
        return false;
    }
    return block.tree_type == TreeType::Luma && block_width(block.size) >= 64
           && block_height(block.size) >= 64;
}

// AV2 spec 5.20.3.2: block_coded.
[[nodiscard]] bool block_coded(PartitionPicture const& picture, int const r, int const c) {
    return r < picture.mi_rows && c < picture.mi_cols;
}

// The chromaOffset of is_partition_allowed once partition `p` is applied.
[[nodiscard]] bool chroma_offset_after(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    PartitionType const p
) {
    if (block.chroma.has_chroma && block.tree_type != TreeType::Chroma
        && !block.chroma.chroma_offset) {
        return is_chroma_offset_for_partition(p, block.size, picture.ss_x, picture.ss_y);
    }
    return block.chroma.chroma_offset;
}

// AV2 spec 5.20.3.2, is_partition_allowed: the chroma block of the first part of `p` has a
// size (get_plane_residual_size is not BLOCK_INVALID) wherever the syntax needs one.
[[nodiscard]] bool chroma_size_valid(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    PartitionType const p
) {
    bool const needs_chroma = (block.chroma.has_chroma && !chroma_offset_after(picture, block, p)
                               && block.tree_type != TreeType::Luma)
                              || check_chroma(picture, block);
    return !needs_chroma
           || subsampled_size(partition_subsize(p, block.size), picture.ss_x, picture.ss_y)
                  != BlockSize::Invalid;
}

// AV2 spec 5.20.3.2: is_partition_allowed.
[[nodiscard]] bool is_partition_allowed(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    PartitionType const p
) {
    BlockSize const size = block.size;
    BlockSize const sub = partition_subsize(p, size);
    if (sub == BlockSize::Invalid) {
        return false;
    }
    if (block.mixed_region && sub == BlockSize::Block4x4) {
        return false;
    }
    RectType implied_rect{};
    if (rect_type_implied_by_bsize(size, block.tree_type, implied_rect)
        && ((implied_rect == RectType::Vert && is_horz(p))
            || (implied_rect == RectType::Horz && is_vert(p)))) {
        return false;
    }
    int const bw = block_width(sub);
    int const bh = block_height(sub);
    int const max_ratio = picture.max_pb_aspect_ratio;
    if (bw > bh * max_ratio || bh > bw * max_ratio) {
        if (p == PartitionType::None) {
            return false;
        }
        if (bw >= bh * 8 || bh >= bw * 8) {
            return false;
        }
    }
    int const half_high = block_height_mi(size) / 2;
    int const half_wide = block_width_mi(size) / 2;
    bool const has_chroma = block.chroma.has_chroma;
    bool const chroma_offset = chroma_offset_after(picture, block, p);
    // The spec applies this to PARTITION_NONE too; AVM does not, and avmdec reads do_split
    // where the spec infers it. We follow AVM (Docs/avm-spec-divergences.md); is_codable keeps
    // the spec's rule as a constraint on the choice.
    if (p != PartitionType::None && !chroma_size_valid(picture, block, p)) {
        return false;
    }
    switch (p) {
    case PartitionType::Horz3:
        if (!is_ext_partition_allowed(picture, block.tree_type, size, RectType::Horz)) {
            return false;
        }
        break;
    case PartitionType::Vert3:
        if (!is_ext_partition_allowed(picture, block.tree_type, size, RectType::Vert)) {
            return false;
        }
        break;
    case PartitionType::Horz4A:
    case PartitionType::Horz4B:
        if (!is_ext_partition_allowed(picture, block.tree_type, size, RectType::Horz)
            || !is_uneven_4way_partition_allowed(picture, block.tree_type, size, RectType::Horz)) {
            return false;
        }
        break;
    case PartitionType::Vert4A:
    case PartitionType::Vert4B:
        if (!is_ext_partition_allowed(picture, block.tree_type, size, RectType::Vert)
            || !is_uneven_4way_partition_allowed(picture, block.tree_type, size, RectType::Vert)) {
            return false;
        }
        break;
    case PartitionType::None: {
        bool const has_rows = block.mi_row + half_high < picture.mi_rows;
        bool const has_cols = block.mi_col + half_wide < picture.mi_cols;
        bool const chroma_8x8 = block.tree_type == TreeType::Chroma && size == BlockSize::Block8x8;
        if (!chroma_8x8 && (!has_rows || !has_cols)) {
            return false;
        }
        break;
    }
    default:
        break;
    }
    int const r = block.mi_row;
    int const c = block.mi_col;
    bool const codes_chroma =
        has_chroma && block.tree_type != TreeType::Luma && !picture.monochrome;
    if (codes_chroma && !chroma_offset) {
        // Not in the spec, which only states the conformance requirement of 6.19.4.1: AVM
        // (is_chroma_ref_within_boundary) also needs the part that carries the middle chroma
        // block of an 8x32 HORZ_3 or 32x8 VERT_3 split inside the picture. We follow AVM
        // (Docs/avm-spec-divergences.md).
        if (p == PartitionType::Horz3 && size == BlockSize::Block8x32 && picture.ss_x != 0) {
            return block_coded(picture, r, c + half_wide);
        }
        if (p == PartitionType::Vert3 && size == BlockSize::Block32x8 && picture.ss_y != 0) {
            return block_coded(picture, r + half_high, c);
        }
    }
    if (codes_chroma && chroma_offset) {
        switch (p) {
        case PartitionType::Horz:
            return block_coded(picture, r + half_high, c);
        case PartitionType::Vert:
            return block_coded(picture, r, c + half_wide);
        case PartitionType::Horz3:
            return block_coded(picture, r + (3 * (half_high / 2)), c);
        case PartitionType::Vert3:
            return block_coded(picture, r, c + (3 * (half_wide / 2)));
        case PartitionType::Horz4A:
        case PartitionType::Horz4B:
            return block_coded(picture, r + (7 * block_height_mi(sub)), c);
        case PartitionType::Vert4A:
        case PartitionType::Vert4B:
            return block_coded(picture, r, c + (7 * block_width_mi(sub)));
        default:
            break;
        }
    }
    return true;
}

// AV2 spec 5.20.3.2: partition_implied_at_boundary; Invalid when nothing is implied.
[[nodiscard]] PartitionType partition_implied_at_boundary(
    PartitionPicture const& picture,
    PartitionBlock const& block
) {
    int const wide = block_width_mi(block.size);
    int const high = block_height_mi(block.size);
    int const r = block.mi_row;
    int const c = block.mi_col;
    bool const has_rows = r + (high / 2) < picture.mi_rows;
    bool const has_cols = c + (wide / 2) < picture.mi_cols;
    if (has_rows && has_cols) {
        return PartitionType::Invalid;
    }
    if (wide == high) {
        return has_rows ? PartitionType::Vert : PartitionType::Horz;
    }
    if (high > wide) {
        if (!has_rows) {
            return PartitionType::Horz;
        }
        bool const sub_has_cols = c + (wide / 4) < picture.mi_cols;
        return wide >= 4 && !sub_has_cols ? PartitionType::Horz : PartitionType::Invalid;
    }
    if (!has_cols) {
        return PartitionType::Vert;
    }
    bool const sub_has_rows = r + (high / 4) < picture.mi_rows;
    return high >= 4 && !sub_has_rows ? PartitionType::Vert : PartitionType::Invalid;
}

[[nodiscard]] PartitionType inferred_from(
    PartitionPicture const& picture,
    PartitionBlock const& block,
    PartitionSet const& allowed
) {
    PartitionType const implied = partition_implied(picture, block);
    if (implied != PartitionType::Invalid && allowed.contains(implied)) {
        return implied;
    }
    if (allowed.size() == 1) {
        for (size_t i = 0; i < partition_type_count; ++i) {
            auto const p = static_cast<PartitionType>(i);
            if (allowed.contains(p)) {
                return p;
            }
        }
    }
    if (!block.bru_active) {
        return PartitionType::None;
    }
    return PartitionType::Invalid;
}

// AV2 spec 8.3.2: Partition_Size_Adjust and Partition_Size_Adjust_Rect_Type, for the sizes
// that code a partition (the trailing zeros of the spec tables are never read).
constexpr std::array<uint8_t, 25> partition_size_adjust{
    0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};
constexpr std::array<uint8_t, 25> partition_size_adjust_rect_type{
    0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 13, 14, 13, 14,
};

[[nodiscard]] int width_log2(BlockSize const size) {
    return block_width_mi_log2(size);
}

[[nodiscard]] int height_log2(BlockSize const size) {
    return block_height_mi_log2(size);
}

// ctx1 * 2 + ctx2 of do_split and rect_type.
[[nodiscard]] int split_neighbour_context(BlockSize const size, PartitionNeighbours const& n) {
    int const bsw = std::max(width_log2(size), 1);
    int const bsh = std::max(height_log2(size), 1);
    int const ctx1 = height_log2(n.left) < bsh ? 1 : 0;
    int const ctx2 = width_log2(n.above) < bsw ? 1 : 0;
    return (ctx1 * 2) + ctx2;
}

template<class Encoder>
void encode_flag(Encoder& encoder, Cdf<2>& cdf, bool const value) {
    encoder.encode_symbol(value ? 1 : 0, std::span<CdfProb>(cdf), 2);
}

} // namespace

BlockSize partition_subsize(PartitionType const partition, BlockSize const size) {
    if (partition == PartitionType::Split) {
        bool const eligible = size == BlockSize::Block128x128 || size == BlockSize::Block256x256;
        return eligible ? subsize(PartitionType::Split, size) : BlockSize::Invalid;
    }
    if (!is_partition_point(size)) {
        return partition == PartitionType::None ? size : BlockSize::Invalid;
    }
    return subsize(partition, size);
}

// AV2 spec 5.20.3.2: init_allowed_partitions.
PartitionSet partition_allowed(PartitionPicture const& picture, PartitionBlock const& block) {
    PartitionSet allowed;
    for (size_t i = 0; i < partition_type_count; ++i) {
        auto const p = static_cast<PartitionType>(i);
        if (is_partition_allowed(picture, block, p)) {
            allowed.insert(p);
        }
    }
    if (allowed.size() == 0) {
        allowed.insert(PartitionType::None);
    }
    return allowed;
}

// AV2 spec 5.20.3.2: partition_implied.
PartitionType partition_implied(PartitionPicture const& picture, PartitionBlock const& block) {
    if (!is_partition_point(block.size)) {
        return PartitionType::None;
    }
    if (block.tree_type == TreeType::Chroma && block.size == BlockSize::Block8x8) {
        return PartitionType::None;
    }
    if (block.tree_type == TreeType::Chroma && block.size == BlockSize::Block64x64
        && block.followed_luma_partition != PartitionType::Invalid) {
        return block.followed_luma_partition;
    }
    return partition_implied_at_boundary(picture, block);
}

// AV2 spec 5.20.3.2: the returns of read_partition before its first symbol.
PartitionType inferred_partition(PartitionPicture const& picture, PartitionBlock const& block) {
    return inferred_from(picture, block, partition_allowed(picture, block));
}

bool is_codable(PartitionSyntax const& syntax) {
    if (!is_valid(syntax.block.size) || syntax.block.mi_row >= syntax.picture.mi_rows
        || syntax.block.mi_col >= syntax.picture.mi_cols) {
        return false;
    }
    PartitionSet const allowed = partition_allowed(syntax.picture, syntax.block);
    PartitionType const inferred = inferred_from(syntax.picture, syntax.block, allowed);
    if (inferred != PartitionType::Invalid) {
        // Outside an active BRU superblock this is PARTITION_NONE even where NONE is not
        // allowed (a block that crosses the picture edge).
        return syntax.partition == inferred;
    }
    // A chosen PARTITION_NONE needs a chroma block size (spec 5.20.3.2 and the conformance
    // requirement of 6.19.4.1), which partition_allowed does not check (see there).
    return allowed.contains(syntax.partition)
           && (syntax.partition != PartitionType::None
               || chroma_size_valid(syntax.picture, syntax.block, syntax.partition));
}

PartitionNeighbours partition_neighbours(
    std::span<BlockSize const> const above,
    std::span<BlockSize const> const left,
    BlockSize const size
) {
    auto const half_wide = static_cast<size_t>(block_width_mi(size) / 2);
    auto const half_high = static_cast<size_t>(block_height_mi(size) / 2);
    return {
        .above = above[0],
        .above_mid = above[half_wide],
        .left = left[0],
        .left_mid = left[half_high],
    };
}

// AV2 spec 5.20.4 decode_block: AboveMiSizes and LeftMiSizes.
void update_partition_context(
    std::span<BlockSize> const above,
    std::span<BlockSize> const left,
    BlockSize const size
) {
    std::ranges::fill(above.first(static_cast<size_t>(block_width_mi(size))), size);
    std::ranges::fill(left.first(static_cast<size_t>(block_height_mi(size))), size);
}

// AV2 spec 8.3.2, do_split.
int do_split_context(BlockSize const size, PartitionNeighbours const& neighbours) {
    return (partition_size_adjust[to_index(size)] * 4) + split_neighbour_context(size, neighbours);
}

// AV2 spec 8.3.2, do_square_split. The spec reads MiSizes[r - 1][c] when AvailU (and
// MiSizes[r][c - 1] when AvailL). Inside a tile those are the last blocks coded in column c
// and row r, which AboveMiSizes and LeftMiSizes hold; outside it the arrays hold the cleared
// 256x256, which is never smaller, so the contexts agree. AVM reads its partition context too.
int square_split_context(BlockSize const size, PartitionNeighbours const& neighbours) {
    int const above = width_log2(neighbours.above) < width_log2(size) ? 1 : 0;
    int const left = height_log2(neighbours.left) < height_log2(size) ? 1 : 0;
    return (size == BlockSize::Block256x256 ? 4 : 0) + (left * 2) + above;
}

// AV2 spec 8.3.2, rect_type.
int rect_type_context(BlockSize const size, PartitionNeighbours const& neighbours) {
    return (partition_size_adjust_rect_type[to_index(size)] * 4)
           + split_neighbour_context(size, neighbours);
}

// AV2 spec 8.3.2, do_ext_partition and do_uneven_4way_partition.
int ext_partition_context(
    BlockSize const size,
    RectType const rect_type,
    PartitionNeighbours const& neighbours
) {
    int ctx1 = 0;
    int ctx2 = 0;
    if (rect_type == RectType::Horz) {
        int const bsh = std::max(height_log2(size) - 1, 1);
        ctx1 = height_log2(neighbours.left) < bsh ? 1 : 0;
        ctx2 = height_log2(neighbours.left_mid) < bsh ? 1 : 0;
    } else {
        int const bsw = std::max(width_log2(size) - 1, 1);
        ctx1 = width_log2(neighbours.above) < bsw ? 1 : 0;
        ctx2 = width_log2(neighbours.above_mid) < bsw ? 1 : 0;
    }
    return (partition_size_adjust[to_index(size)] * 4) + (ctx1 * 2) + ctx2;
}

// AV2 spec 5.20.3.2: read_partition, writing instead of reading.
template<class Encoder>
void write_partition(Encoder& encoder, FrameContext& fc, PartitionSyntax const& syntax) {
    PartitionPicture const& picture = syntax.picture;
    PartitionBlock const& block = syntax.block;
    PartitionNeighbours const& neighbours = syntax.neighbours;
    PartitionType const p = syntax.partition;
    BlockSize const size = block.size;
    PartitionSet const allowed = partition_allowed(picture, block);
    if (inferred_from(picture, block, allowed) != PartitionType::Invalid) {
        return;
    }
    // PlaneStart.
    size_t const plane = block.tree_type == TreeType::Chroma ? 1 : 0;

    if (allowed.contains(PartitionType::None)) {
        auto const ctx = static_cast<size_t>(do_split_context(size, neighbours));
        encode_flag(encoder, fc.do_split_cdf[plane][ctx], p != PartitionType::None);
        if (p == PartitionType::None) {
            return;
        }
    }
    if (allowed.contains(PartitionType::Split)) {
        auto const ctx = static_cast<size_t>(square_split_context(size, neighbours));
        encode_flag(encoder, fc.do_square_split_cdf[plane][ctx], p == PartitionType::Split);
        if (p == PartitionType::Split) {
            return;
        }
    }

    RectType const rect_type = is_horz(p) ? RectType::Horz : RectType::Vert;
    RectType implied_rect{};
    if (!rect_type_implied_by_bsize(size, block.tree_type, implied_rect)) {
        bool const allow_horz =
            allowed.contains(PartitionType::Horz) || allowed.contains(PartitionType::Horz3)
            || allowed.contains(PartitionType::Horz4A) || allowed.contains(PartitionType::Horz4B);
        bool const allow_vert =
            allowed.contains(PartitionType::Vert) || allowed.contains(PartitionType::Vert3)
            || allowed.contains(PartitionType::Vert4A) || allowed.contains(PartitionType::Vert4B);
        if (allow_horz && allow_vert) {
            auto const ctx = static_cast<size_t>(rect_type_context(size, neighbours));
            encode_flag(encoder, fc.rect_type_cdf[plane][ctx], rect_type == RectType::Vert);
        }
    }

    bool const horz = rect_type == RectType::Horz;
    bool const non_ext_allowed = allowed.contains(horz ? PartitionType::Horz : PartitionType::Vert);
    bool const ext_allowed_3 = allowed.contains(horz ? PartitionType::Horz3 : PartitionType::Vert3);
    bool const ext_allowed_4 =
        allowed.contains(horz ? PartitionType::Horz4A : PartitionType::Vert4A)
        || allowed.contains(horz ? PartitionType::Horz4B : PartitionType::Vert4B);
    bool const do_ext_partition = p != PartitionType::Horz && p != PartitionType::Vert;
    if (non_ext_allowed && (ext_allowed_3 || ext_allowed_4)) {
        auto const ctx = static_cast<size_t>(ext_partition_context(size, rect_type, neighbours));
        encode_flag(encoder, fc.do_ext_partition_cdf[plane][0][ctx], do_ext_partition);
    }
    if (!do_ext_partition) {
        return;
    }
    bool const do_uneven_4way = p != PartitionType::Horz3 && p != PartitionType::Vert3;
    if (ext_allowed_3 && ext_allowed_4) {
        auto const ctx = static_cast<size_t>(ext_partition_context(size, rect_type, neighbours));
        encode_flag(encoder, fc.do_uneven_4way_partition_cdf[plane][0][ctx], do_uneven_4way);
    }
    if (do_uneven_4way) {
        // uneven_4way_partition_type, L(1): 0 for the A layout (1:2:4:1), 1 for B (1:4:2:1).
        encoder.encode_bypass(
            p == PartitionType::Horz4B || p == PartitionType::Vert4B ? 1U : 0U,
            1
        );
    }
}

// AV2 spec 5.20.3.1: the chromaOffset and hasChroma arguments of the recursive calls.
ChromaState child_chroma_state(
    ChromaState const parent,
    PartitionType const partition,
    BlockSize const size,
    int const index,
    int const ss_x,
    int const ss_y
) {
    bool const has_chroma = parent.has_chroma;
    bool chroma_offset = parent.chroma_offset;
    if (!chroma_offset && has_chroma) {
        chroma_offset = is_chroma_offset_for_partition(partition, size, ss_x, ss_y);
    }
    // The part that carries the chroma of a group keeps hasChroma; the parts before it lose it
    // once the chroma block stopped splitting.
    ChromaState const leading{
        .chroma_offset = chroma_offset,
        .has_chroma = has_chroma && !chroma_offset,
    };
    ChromaState const last{.chroma_offset = chroma_offset, .has_chroma = has_chroma};
    switch (partition) {
    case PartitionType::Horz:
    case PartitionType::Vert:
        return index == 1 ? last : leading;
    case PartitionType::Horz4A:
    case PartitionType::Horz4B:
    case PartitionType::Vert4A:
    case PartitionType::Vert4B:
        return index == 3 ? last : leading;
    case PartitionType::Split:
        return {.chroma_offset = false, .has_chroma = has_chroma};
    case PartitionType::Horz3:
    case PartitionType::Vert3: {
        // An 8x32 (32x8) block keeps the chroma of its two middle parts together.
        bool const middle_chroma = partition == PartitionType::Horz3
                                       ? size == BlockSize::Block8x32 && has_chroma && ss_x != 0
                                       : size == BlockSize::Block32x8 && has_chroma && ss_y != 0;
        switch (index) {
        case 0:
            return leading;
        case 1:
            return {
                .chroma_offset = chroma_offset || middle_chroma,
                .has_chroma = has_chroma && !chroma_offset && !middle_chroma,
            };
        case 2:
            return {
                .chroma_offset = chroma_offset || middle_chroma,
                .has_chroma = has_chroma && !chroma_offset,
            };
        default:
            return last;
        }
    }
    default:
        break;
    }
    return parent;
}

// AV2 spec 5.20.3.1: ChromaFollowsLuma.
bool chroma_follows_luma(PartitionType const luma, std::span<PartitionType const> const children) {
    bool const top_horz = luma == PartitionType::Horz || luma == PartitionType::Horz3;
    bool const top_vert = luma == PartitionType::Vert || luma == PartitionType::Vert3;
    bool follows = luma == PartitionType::None || top_horz || top_vert;
    for (PartitionType const child : children) {
        if (child == PartitionType::None || (top_horz && is_horz(child))
            || (top_vert && is_vert(child))) {
            follows = false;
        }
    }
    return follows;
}

// The syntax is written by the range encoder and costed by the rate estimator.
template void write_partition<RangeEncoder>(RangeEncoder&, FrameContext&, PartitionSyntax const&);
template void write_partition<CostCounter>(CostCounter&, FrameContext&, PartitionSyntax const&);

} // namespace nyav2
