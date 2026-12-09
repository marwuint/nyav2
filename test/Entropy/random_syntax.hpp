#pragma once

// Random legal syntax for the rate estimator test: one generator per syntax writer. Each call
// returns an independent case that the writer accepts (its NY_PRE contracts and internal
// NY_ASSERTs hold, and `is_codable` is true where the writer has one). The cases spread over
// the writer's branches and skew towards small values, as real streams do.

#include "Codec/block_geometry.hpp"
#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Common/sample.hpp"
#include "Common/syntax_limits.hpp"
#include "Common/tx_size.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/palette_tokens.hpp"
#include "Entropy/partition_writer.hpp"
#include "Entropy/tx_writer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <utility>
#include <vector>

// NOLINTBEGIN(bugprone-signed-bitwise)
namespace gen {

using Rng = std::mt19937;

namespace detail {

[[nodiscard]] inline int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

[[nodiscard]] inline bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

// The value of the first (limit, value) pair whose limit is above `roll`, else `otherwise`.
template<class T, size_t N>
[[nodiscard]] T pick(
    int const roll,
    std::array<std::pair<int, T>, N> const& below_limit,
    T const otherwise
) {
    for (auto const& [limit, value] : below_limit) {
        if (roll < limit) {
            return value;
        }
    }
    return otherwise;
}

[[nodiscard]] inline nyav2::BlockSize block_at(int const index) {
    return static_cast<nyav2::BlockSize>(index);
}

[[nodiscard]] inline nyav2::BlockSize any_block_size(Rng& rng) {
    return block_at(below(rng, static_cast<int>(nyav2::block_size_count)));
}

// ---------------------------------------------------------------------------------------
// Partition

using nyav2::BlockSize;
using nyav2::PartitionType;
using nyav2::TreeType;

struct Sampling {
    int ss_x;
    int ss_y;
    bool monochrome;
};

// The inferred partition if there is one, else None with probability `none_percent` (when it is
// codable), else any codable partition. Invalid when nothing is codable.
[[nodiscard]] inline PartitionType choose_partition(
    Rng& rng,
    nyav2::PartitionSyntax s,
    int const none_percent
) {
    PartitionType const inferred = nyav2::inferred_partition(s.picture, s.block);
    if (inferred != PartitionType::Invalid) {
        return inferred;
    }
    std::array<PartitionType, nyav2::partition_type_count> options{};
    size_t count = 0;
    for (size_t p = 0; p < nyav2::partition_type_count; ++p) {
        s.partition = static_cast<PartitionType>(p);
        if (nyav2::is_codable(s)) {
            options[count++] = s.partition;
        }
    }
    if (count == 0) {
        return PartitionType::Invalid;
    }
    if (options[0] == PartitionType::None && coin(rng, none_percent)) {
        return PartitionType::None;
    }
    return options[static_cast<size_t>(below(rng, static_cast<int>(count)))];
}

// Neighbour sizes as the contexts read them. The middle samples equal the end ones where the
// block is one 4x4 unit wide or high.
[[nodiscard]] inline nyav2::PartitionNeighbours partition_neighbours(
    Rng& rng,
    BlockSize const size
) {
    auto const neighbour = [&rng] {
        return coin(rng, 25) ? nyav2::cleared_partition_context : any_block_size(rng);
    };
    nyav2::PartitionNeighbours n;
    n.above = neighbour();
    n.left = neighbour();
    n.above_mid = nyav2::block_width_mi(size) <= 1 || coin(rng, 40) ? n.above : neighbour();
    n.left_mid = nyav2::block_height_mi(size) <= 1 || coin(rng, 40) ? n.left : neighbour();
    return n;
}

// The blocks of a luma 64x64 partition tree whose partition `luma` is already chosen: the
// partitions of its parts inside the picture. Empty when it fails to choose one.
[[nodiscard]] inline bool luma_children_follow(
    Rng& rng,
    nyav2::PartitionPicture const& picture,
    nyav2::PartitionBlock const& luma_block,
    PartitionType const luma,
    bool& follows
) {
    std::vector<PartitionType> children;
    if (luma != PartitionType::None) {
        nyav2::PartitionChildren const parts = nyav2::partition_children(luma, luma_block.size);
        for (size_t i = 0; i < parts.size(); ++i) {
            nyav2::PartitionBlock child = luma_block;
            child.size = parts[i].size;
            child.mi_row = luma_block.mi_row + parts[i].row_offset_mi;
            child.mi_col = luma_block.mi_col + parts[i].col_offset_mi;
            if (child.mi_row >= picture.mi_rows || child.mi_col >= picture.mi_cols
                || !nyav2::is_valid(child.size)) {
                continue;
            }
            child.chroma = nyav2::child_chroma_state(
                luma_block.chroma,
                luma,
                luma_block.size,
                static_cast<int>(i),
                picture.ss_x,
                picture.ss_y
            );
            nyav2::PartitionSyntax s;
            s.picture = picture;
            s.block = child;
            s.neighbours = partition_neighbours(rng, child.size);
            PartitionType const p = choose_partition(rng, s, 30);
            if (p == PartitionType::Invalid) {
                return false;
            }
            children.push_back(p);
        }
    }
    follows = nyav2::chroma_follows_luma(luma, children);
    return true;
}

// One attempt at a block: a random walk down a superblock tree of a random picture, stopped at
// a random depth, so the chroma state, tree and picture edge are as the decoder reaches them.
// A picture whose bottom and right edges often cut the superblock at (origin_row, origin_col).
[[nodiscard]] inline nyav2::PartitionPicture random_partition_picture(
    Rng& rng,
    Sampling const& sampling,
    int const sb_mi,
    int const origin_row,
    int const origin_col
) {
    nyav2::PartitionPicture picture;
    picture.mi_rows = coin(rng, 50) ? origin_row + 1 + below(rng, sb_mi)
                                    : origin_row + (sb_mi * (1 + below(rng, 2)));
    picture.mi_cols = coin(rng, 50) ? origin_col + 1 + below(rng, sb_mi)
                                    : origin_col + (sb_mi * (1 + below(rng, 2)));
    picture.ss_x = sampling.ss_x;
    picture.ss_y = sampling.ss_y;
    picture.monochrome = sampling.monochrome;
    picture.max_pb_aspect_ratio = 2 << below(rng, 3);
    picture.enable_ext_partitions = coin(rng, 80);
    picture.enable_uneven_4way_partitions = picture.enable_ext_partitions && coin(rng, 75);
    return picture;
}

[[nodiscard]] inline std::optional<nyav2::PartitionSyntax> try_partition(Rng& rng) {
    constexpr std::array<Sampling, 4> samplings{
        {
            {.ss_x = 1, .ss_y = 1, .monochrome = false},
            {.ss_x = 1, .ss_y = 0, .monochrome = false},
            {.ss_x = 0, .ss_y = 0, .monochrome = false},
            {.ss_x = 1, .ss_y = 1, .monochrome = true},
        },
    };
    constexpr std::array<BlockSize, 3> sb_sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256,
    };
    int const sampling_roll = below(rng, 100);
    Sampling const sampling = samplings[pick(
        sampling_roll,
        std::array{std::pair{55, 0U}, std::pair{70, 1U}, std::pair{85, 2U}},
        3U
    )];
    BlockSize const sb_size = sb_sizes[static_cast<size_t>(below(rng, 3))];
    int const sb_mi = nyav2::block_width_mi(sb_size);
    bool const intra = coin(rng, 60);
    bool const sdp = intra && !sampling.monochrome && coin(rng, 70);
    bool const extended_sdp = !intra && !sampling.monochrome && coin(rng, 60);
    int const none_percent = 5 + below(rng, 50);
    int const stop_percent = 15 + below(rng, 30);

    int const origin_row = below(rng, 3) * sb_mi;
    int const origin_col = below(rng, 3) * sb_mi;
    nyav2::PartitionPicture const picture =
        random_partition_picture(rng, sampling, sb_mi, origin_row, origin_col);

    nyav2::PartitionBlock block;
    block.size = sb_size;
    block.mi_row = origin_row;
    block.mi_col = origin_col;
    block.mixed_region = !intra;
    block.bru_active = !coin(rng, 5);

    while (true) {
        if (sdp && block.tree_type == TreeType::Shared && block.size == BlockSize::Block64x64) {
            block.chroma = {};
            if (coin(rng, 50)) {
                block.tree_type = TreeType::Luma;
            } else {
                nyav2::PartitionBlock luma = block;
                luma.tree_type = TreeType::Luma;
                nyav2::PartitionSyntax ls;
                ls.picture = picture;
                ls.block = luma;
                ls.neighbours = partition_neighbours(rng, luma.size);
                PartitionType const luma_partition = choose_partition(rng, ls, none_percent);
                bool follows = false;
                if (luma_partition == PartitionType::Invalid
                    || !luma_children_follow(rng, picture, luma, luma_partition, follows)) {
                    return std::nullopt;
                }
                block.tree_type = TreeType::Chroma;
                block.followed_luma_partition = follows ? luma_partition : PartitionType::Invalid;
            }
        }
        nyav2::PartitionSyntax s;
        s.picture = picture;
        s.block = block;
        s.neighbours = partition_neighbours(rng, block.size);
        s.partition = choose_partition(rng, s, none_percent);
        if (s.partition == PartitionType::Invalid) {
            return std::nullopt;
        }
        if (s.partition == PartitionType::None || coin(rng, stop_percent)) {
            return nyav2::is_codable(s) ? std::optional{s} : std::nullopt;
        }
        nyav2::PartitionChildren const parts =
            nyav2::partition_children(s.partition, block.size);
        std::array<size_t, 4> inside{};
        size_t inside_count = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (block.mi_row + parts[i].row_offset_mi < picture.mi_rows
                && block.mi_col + parts[i].col_offset_mi < picture.mi_cols) {
                inside[inside_count++] = i;
            }
        }
        if (inside_count == 0) {
            return nyav2::is_codable(s) ? std::optional{s} : std::nullopt;
        }
        size_t const index =
            inside[static_cast<size_t>(below(rng, static_cast<int>(inside_count)))];
        nyav2::PartitionBlock child = block;
        child.size = parts[index].size;
        child.mi_row = block.mi_row + parts[index].row_offset_mi;
        child.mi_col = block.mi_col + parts[index].col_offset_mi;
        child.chroma = nyav2::child_chroma_state(
            block.chroma,
            s.partition,
            block.size,
            static_cast<int>(index),
            picture.ss_x,
            picture.ss_y
        );
        child.followed_luma_partition = PartitionType::Invalid;
        if (!nyav2::is_valid(child.size)) {
            return std::nullopt;
        }
        // Extended SDP: a part of a mixed region becomes an intra region coded as a luma tree.
        if (extended_sdp && block.tree_type == TreeType::Shared && block.bru_active
            && block.size != sb_size && nyav2::block_width(block.size) <= 64
            && nyav2::block_height(block.size) <= 64 && coin(rng, 30)) {
            child.tree_type = TreeType::Luma;
            child.mixed_region = false;
        }
        block = child;
    }
}

// ---------------------------------------------------------------------------------------
// Intra mode info

using nyav2::CflType;
using nyav2::Dpcm;
using nyav2::IntraBlockSyntax;
using nyav2::IntraFrameTools;
using nyav2::PredictionMode;
using nyav2::UvPredictionMode;

// `size` distinct colors below `levels`, ascending, each taken from `pool` half the time.
[[nodiscard]] inline nyav2::Palette random_palette(
    Rng& rng,
    int const size,
    int const levels,
    std::vector<int> const& pool
) {
    std::vector<int> colors;
    while (std::cmp_less(colors.size(), size)) {
        bool const pooled = !pool.empty() && coin(rng);
        int const color = pooled
                              ? pool[static_cast<size_t>(below(rng, static_cast<int>(pool.size())))]
                              : below(rng, levels);
        if (std::ranges::find(colors, color) == colors.end()) {
            colors.push_back(color);
        }
    }
    std::ranges::sort(colors);
    nyav2::Palette p;
    p.size = size;
    for (size_t i = 0; i < colors.size(); ++i) {
        p.colors[i] = static_cast<uint16_t>(colors[i]);
    }
    return p;
}

// Palette sizes 2 to 8, small ones a little more often.
[[nodiscard]] inline int random_palette_size(Rng& rng) {
    int const count = nyav2::palette_max_size - nyav2::palette_min_size + 1;
    int const first = below(rng, count);
    return nyav2::palette_min_size + (coin(rng, 40) ? std::min(first, below(rng, count)) : first);
}

[[nodiscard]] inline IntraFrameTools random_tools(Rng& rng) {
    IntraFrameTools t;
    constexpr std::array<BlockSize, 3> sb_sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256,
    };
    t.sb_size = sb_sizes[static_cast<size_t>(below(rng, 3))];
    constexpr std::array<std::array<int, 2>, 3> formats{{{1, 1}, {1, 0}, {0, 0}}};
    auto const format = formats[static_cast<size_t>(below(rng, 3))];
    t.ss_x = format[0];
    t.ss_y = format[1];
    int const depth_roll = below(rng, 10);
    t.bit_depth = pick(
        depth_roll,
        std::array{std::pair{5, nyav2::BitDepth::Eight}, std::pair{9, nyav2::BitDepth::Ten}},
        nyav2::BitDepth::Twelve
    );
    t.monochrome = coin(rng, 10);
    t.allow_screen_content_tools = coin(rng, 60);
    t.allow_intrabc = coin(rng, 40);
    t.enable_intra_dip = coin(rng, 60);
    t.enable_mrls = coin(rng, 70);
    t.enable_idtx_intra = coin(rng, 70);
    t.enable_cfl_intra = coin(rng, 70);
    t.enable_mhccp = coin(rng, 70);
    t.segmentation_enabled = coin(rng, 40);
    t.segid_preskip = coin(rng);
    t.enable_ext_seg = coin(rng);
    t.last_active_segid = below(rng, t.enable_ext_seg ? nyav2::max_segments : 8);
    for (bool& lossless : t.lossless) {
        lossless = coin(rng, 25);
    }
    int const sb_width = nyav2::block_width(t.sb_size);
    t.gdf_per_block = coin(rng, 60);
    t.gdf_block_size =
        coin(rng) ? std::max(sb_width, 128) : std::max(sb_width, nyav2::min_gdf_block_size);
    t.cdef_frame_enable = coin(rng, 70);
    t.cdef_strengths = 1 + below(rng, nyav2::max_cdef_strengths);
    t.enable_ccso = coin(rng, 70);
    for (bool& plane : t.ccso_planes) {
        plane = coin(rng, 70);
    }
    t.ccso_unit_log2 =
        coin(rng) ? nyav2::max_ccso_unit_log2 : nyav2::block_width_mi_log2(t.sb_size) + 2;
    t.delta_q_present = coin(rng, 60);
    return t;
}

// A block size no larger than the superblock, valid for the chroma format when chroma has its
// own tree.
[[nodiscard]] inline BlockSize random_intra_size(
    Rng& rng,
    IntraFrameTools const& t,
    TreeType const tree
) {
    while (true) {
        BlockSize const size = any_block_size(rng);
        if (nyav2::block_width(size) > nyav2::block_width(t.sb_size)
            || nyav2::block_height(size) > nyav2::block_height(t.sb_size)) {
            continue;
        }
        if (tree == TreeType::Chroma
            && !nyav2::is_valid(nyav2::subsampled_size(size, t.ss_x, t.ss_y))) {
            continue;
        }
        return size;
    }
}

// Mostly small, sometimes anywhere up to the largest the escape code reaches.
[[nodiscard]] inline int random_delta_qindex(Rng& rng) {
    int const pick = below(rng, 10);
    int magnitude = 0;
    if (pick < 3) {
        magnitude = below(rng, 7);
    } else if (pick < 8) {
        magnitude = below(rng, 40);
    } else {
        magnitude = below(rng, nyav2::max_delta_qindex + 1);
    }
    return coin(rng) ? -magnitude : magnitude;
}

[[nodiscard]] inline nyav2::Palette neighbour_palette(
    Rng& rng,
    int const levels,
    nyav2::Palette const* const share
) {
    if (coin(rng, 30)) {
        return {};
    }
    std::vector<int> pool;
    if (share != nullptr && coin(rng)) {
        pool.assign(share->colors.begin(), share->colors.begin() + share->size);
    }
    return random_palette(rng, random_palette_size(rng), levels, pool);
}

// The chroma block of a shared-tree block: the block itself, or the larger block that carries
// the chroma of a 4xN or Nx4 block.
[[nodiscard]] inline BlockSize random_chroma_size(
    Rng& rng,
    IntraFrameTools const& t,
    BlockSize const size
) {
    int const w = nyav2::block_width(size);
    int const h = nyav2::block_height(size);
    int const want_w = t.ss_x != 0 && w == 4 ? 8 : w;
    int const want_h = t.ss_y != 0 && h == 4 ? 8 : h;
    for (size_t i = 0; i < nyav2::block_size_count; ++i) {
        BlockSize const candidate = block_at(static_cast<int>(i));
        if (nyav2::block_width(candidate) == want_w && nyav2::block_height(candidate) == want_h
            && nyav2::is_valid(nyav2::subsampled_size(candidate, t.ss_x, t.ss_y))) {
            return candidate;
        }
    }
    while (true) {
        BlockSize const candidate = any_block_size(rng);
        if (nyav2::is_valid(nyav2::subsampled_size(candidate, t.ss_x, t.ss_y))
            && nyav2::block_width(candidate) >= w && nyav2::block_height(candidate) >= h) {
            return candidate;
        }
    }
}

// Loop filter signalling and its neighbours, for a block placed in `t`'s superblocks.
inline void random_filters(Rng& rng, IntraBlockSyntax& b, IntraFrameTools const& t) {
    b.filters.use_gdf = coin(rng);
    constexpr int cdef_mi = 16;
    bool const unit_corner = b.mi_row % cdef_mi == 0 && b.mi_col % cdef_mi == 0;
    if (unit_corner || coin(rng, 30)) {
        b.filters.cdef_index = below(rng, t.cdef_strengths);
    }
    for (bool& flag : b.filters.ccso_blk) {
        flag = coin(rng);
    }
    b.filters.delta_qindex = random_delta_qindex(rng);
    if (b.mi_col - cdef_mi >= 0) {
        b.filters.cdef_left = below(rng, t.cdef_strengths + 1) - 1;
    }
    int const sb_log2 = nyav2::block_width_mi_log2(t.sb_size);
    if (b.mi_row - cdef_mi >= 0 && ((b.mi_row - cdef_mi) >> sb_log2) == (b.mi_row >> sb_log2)) {
        b.filters.cdef_above = below(rng, t.cdef_strengths + 1) - 1;
    }
    if (b.mi_col > 0) {
        for (std::optional<bool>& left : b.filters.ccso_left) {
            left = coin(rng);
        }
    }
}

// The spatial neighbours of the mode contexts.
inline void random_mode_neighbours(Rng& rng, IntraBlockSyntax& b) {
    for (nyav2::IntraNeighbour& n : b.neighbours) {
        if (!coin(rng, 70)) {
            continue;
        }
        // An intra block copy neighbour has no fsc_mode, mrl_index or dip.
        n.intrabc = coin(rng, 25);
        n.fsc_mode = !n.intrabc && coin(rng);
        int const mrl = n.intrabc ? 0 : below(rng, 4);
        n.uses_mrl = mrl > 0 ? 1 + static_cast<int>(coin(rng)) : 0;
        n.use_dip = !n.intrabc && coin(rng, 40);
    }
    b.left_joint_mode = coin(rng, 25) ? 0 : below(rng, nyav2::luma_joint_mode_count);
    b.above_joint_mode = coin(rng, 25) ? 0 : below(rng, nyav2::luma_joint_mode_count);
    b.chroma_above_cfl = coin(rng, 30);
    b.chroma_left_cfl = coin(rng, 30);
}

// The chroma mode decisions of a block whose luma decisions are made.
inline void random_chroma_modes(Rng& rng, IntraBlockSyntax& b, bool const lossless) {
    IntraFrameTools const& t = b.tools;
    nyav2::ChromaModeSyntax& chroma = b.chroma;
    if (nyav2::codes_chroma(b)) {
        chroma.dpcm = lossless ? static_cast<Dpcm>(below(rng, 3)) : Dpcm::Off;
        bool const cfl = nyav2::cfl_allowed(b);
        bool const mhccp = nyav2::mhccp_allowed(b);
        if (chroma.dpcm != Dpcm::Off) {
            chroma.mode =
                chroma.dpcm == Dpcm::Horizontal ? UvPredictionMode::H : UvPredictionMode::V;
        } else if ((cfl || mhccp) && coin(rng, 40)) {
            chroma.mode = UvPredictionMode::Cfl;
            if (mhccp && t.enable_cfl_intra) {
                chroma.cfl_type = static_cast<CflType>(below(rng, 3));
            } else if (mhccp) {
                chroma.cfl_type = CflType::MultiHypothesis;
            } else {
                chroma.cfl_type = static_cast<CflType>(below(rng, 2));
            }
            if (chroma.cfl_type == CflType::MultiHypothesis) {
                chroma.mh_dir = below(rng, nyav2::mhccp_direction_count);
            }
            // Each alpha is zero, negative or positive; not both zero. Small magnitudes first.
            do {
                std::array<int, 2> alphas{};
                for (int& alpha : alphas) {
                    int const sign = below(rng, 3);
                    int const magnitude =
                        1 + (coin(rng, 40) ? 0 : below(rng, nyav2::cfl_alphabet_size));
                    alpha = std::array{0, -magnitude, magnitude}[static_cast<size_t>(sign)];
                }
                chroma.alpha_u = alphas[0];
                chroma.alpha_v = alphas[1];
            } while (chroma.alpha_u == 0 && chroma.alpha_v == 0);
        } else {
            chroma.mode = static_cast<UvPredictionMode>(below(rng, nyav2::chroma_mode_list_size));
        }
    }
}

[[nodiscard]] inline IntraBlockSyntax random_intra_block(Rng& rng) {
    IntraBlockSyntax b;
    IntraFrameTools const t = random_tools(rng);
    b.tools = t;
    int const tree_roll = below(rng, 10);
    b.tree = pick(
        t.monochrome ? 0 : tree_roll,
        std::array{std::pair{5, TreeType::Shared}, std::pair{8, TreeType::Luma}},
        TreeType::Chroma
    );
    b.size = random_intra_size(rng, t, b.tree);

    // Position: a superblock, then an offset aligned to the block, often the corner.
    int const sb_mi = nyav2::block_width_mi(t.sb_size);
    int const w_mi = nyav2::block_width_mi(b.size);
    int const h_mi = nyav2::block_height_mi(b.size);
    b.mi_row = below(rng, 4) * sb_mi;
    b.mi_col = below(rng, 4) * sb_mi;
    if (coin(rng, 50)) {
        b.mi_row += below(rng, sb_mi / h_mi) * h_mi;
        b.mi_col += below(rng, sb_mi / w_mi) * w_mi;
    }

    // Chroma block.
    b.chroma_size = b.size;
    b.is_chroma_ref = true;
    if (b.tree == TreeType::Chroma) {
        b.cfl_allowed_in_sdp = coin(rng, 70);
    } else {
        b.chroma_size = random_chroma_size(rng, t, b.size);
        if (b.chroma_size != b.size) {
            b.is_chroma_ref = coin(rng);
        }
    }

    // Segmentation and its neighbours.
    b.segment_id = t.segmentation_enabled ? below(rng, t.last_active_segid + 1) : 0;
    bool const up_available = b.mi_row > 0 && coin(rng, 80);
    bool const left_available = b.mi_col > 0 && coin(rng, 80);
    std::array<int, 3> segment_ids{};
    for (int& id : segment_ids) {
        id = below(rng, t.last_active_segid + 1);
    }
    b.segment_neighbours.above_left = up_available && left_available ? segment_ids[0] : -1;
    b.segment_neighbours.above = up_available ? segment_ids[1] : -1;
    b.segment_neighbours.left = left_available ? segment_ids[2] : -1;
    bool const lossless = t.lossless[static_cast<size_t>(b.segment_id)];

    random_filters(rng, b, t);
    random_mode_neighbours(rng, b);

    // Luma decisions.
    nyav2::LumaModeSyntax& luma = b.luma;
    luma.dpcm = lossless ? static_cast<Dpcm>(below(rng, 3)) : Dpcm::Off;
    if (luma.dpcm != Dpcm::Off) {
        luma.mode = luma.dpcm == Dpcm::Horizontal ? PredictionMode::H : PredictionMode::V;
    } else {
        luma.mode = coin(rng, 35) ? PredictionMode::Dc
                                  : static_cast<PredictionMode>(
                                        below(rng, static_cast<int>(nyav2::intra_mode_count))
                                    );
        if (nyav2::is_directional_mode(luma.mode) && coin(rng, 60)) {
            luma.angle_delta = below(rng, nyav2::angle_delta_count) - nyav2::max_angle_delta;
        }
    }
    luma.fsc_mode = nyav2::fsc_allowed(t, b.size) && coin(rng);
    if (luma.dpcm == Dpcm::Off && t.enable_mrls && nyav2::is_directional_mode(luma.mode)) {
        luma.mrl_index = coin(rng, 45) ? 0 : below(rng, nyav2::mrl_line_count);
        luma.mrl_sec_index = luma.mrl_index > 0 && coin(rng);
    }

    // Palettes: the neighbours' first, so the block's can reuse their colors.
    int const levels = 1 << nyav2::bit_count(t.bit_depth);
    if (up_available) {
        b.above_palette = neighbour_palette(rng, levels, nullptr);
    }
    if (left_available) {
        b.left_palette = neighbour_palette(rng, levels, &b.above_palette);
    }
    if (nyav2::palette_allowed(b) && coin(rng, 60)) {
        nyav2::PaletteCache const cache = nyav2::palette_cache(b);
        std::vector<int> pool;
        if (coin(rng, 70)) {
            pool.assign(cache.colors.begin(), cache.colors.begin() + cache.size);
        }
        if (coin(rng, 20)) {
            pool.push_back(levels - 2);
            pool.push_back(levels - 1);
        }
        b.palette = random_palette(rng, random_palette_size(rng), levels, pool);
    }

    if (nyav2::dip_allowed(b) && coin(rng, 55)) {
        luma.use_dip = true;
        luma.dip_transpose = coin(rng);
        luma.dip_mode = below(rng, nyav2::dip_mode_count);
    }

    random_chroma_modes(rng, b, lossless);
    return b;
}

// ---------------------------------------------------------------------------------------
// Palette tokens

// The map of `kind` over the whole block, colors below `n`:
//  0 random, 1 one color, 2 constant rows (stripes), 3 constant columns, 4 rows that copy the
//  row above, 5 columns that copy the column on the left, 6 runs, 7 checkerboard, 8 two random
//  colors, 9 diagonal ramp, 10 a constant first row under random rows.
inline constexpr int palette_map_kinds = 11;

inline void random_map(
    Rng& rng,
    nyav2::ColorMap& map,
    int const kind,
    int const n,
    int const w,
    int const h
) {
    auto const color = [&rng, n] {
        return static_cast<uint8_t>(below(rng, n));
    };
    uint8_t const a = color();
    uint8_t const b = color();
    std::array<uint8_t, nyav2::max_palette_block_side> stripe{};
    for (size_t i = 0; i < stripe.size(); ++i) {
        stripe[i] = i > 0 && coin(rng) ? stripe[i - 1] : color();
    }
    for (int r = 0; r < h; ++r) {
        bool const copy_row = r > 0 && coin(rng, 60);
        for (int c = 0; c < w; ++c) {
            uint8_t v = 0;
            switch (kind) {
            case 0:
                v = color();
                break;
            case 1:
                v = a;
                break;
            case 2:
                v = stripe[static_cast<size_t>(r)];
                break;
            case 3:
                v = stripe[static_cast<size_t>(c)];
                break;
            case 4:
                v = copy_row ? map.at(r - 1, c) : color();
                break;
            case 5: // filled column by column below
                break;
            case 6:
                if (c > 0 && coin(rng, 85)) {
                    v = map.at(r, c - 1);
                } else if (r > 0 && coin(rng, 50)) {
                    v = map.at(r - 1, c);
                } else {
                    v = color();
                }
                break;
            case 7:
                v = ((r + c) & 1) != 0 ? a : b;
                break;
            case 8:
                v = coin(rng) ? a : b;
                break;
            case 9:
                v = static_cast<uint8_t>((r + c) % n);
                break;
            default:
                v = r == 0 ? a : color();
                break;
            }
            map.at(r, c) = v;
        }
    }
    if (kind == 5) {
        for (int c = 0; c < w; ++c) {
            bool const copy_column = c > 0 && coin(rng, 55);
            for (int r = 0; r < h; ++r) {
                map.at(r, c) = copy_column ? map.at(r, c - 1) : color();
            }
        }
    }
}

// The sizes a block with a palette can have.
[[nodiscard]] inline std::vector<BlockSize> palette_block_sizes() {
    std::vector<BlockSize> sizes;
    for (size_t i = 0; i < nyav2::block_size_count; ++i) {
        IntraBlockSyntax syntax;
        syntax.tools.allow_screen_content_tools = true;
        syntax.size = block_at(static_cast<int>(i));
        syntax.tree = TreeType::Shared;
        syntax.luma.mode = PredictionMode::Dc;
        if (nyav2::palette_allowed(syntax)) {
            sizes.push_back(syntax.size);
        }
    }
    return sizes;
}

// ---------------------------------------------------------------------------------------
// Transform size, type and cctx

[[nodiscard]] inline nyav2::TxType random_tx_type_of(Rng& rng, uint16_t const mask) {
    std::array<nyav2::TxType, 16> types{};
    size_t count = 0;
    for (int t = 0; t < 16; ++t) {
        if ((mask & (1U << static_cast<unsigned>(t))) != 0) {
            types[count++] = static_cast<nyav2::TxType>(t);
        }
    }
    if ((mask & 1U) != 0 && coin(rng, 25)) {
        return nyav2::TxType::DctDct;
    }
    if ((mask & (1U << static_cast<unsigned>(nyav2::TxType::AdstAdst))) != 0 && coin(rng, 20)) {
        return nyav2::TxType::AdstAdst;
    }
    return types[static_cast<size_t>(below(rng, static_cast<int>(count)))];
}

// An end of block in 1 to `area`: often tiny, so every limit of the secondary transform shows.
[[nodiscard]] inline int random_eob(Rng& rng, int const area) {
    int const pick = below(rng, 10);
    int limit = area;
    if (pick < 1) {
        limit = 1;
    } else if (pick < 3) {
        limit = 3;
    } else if (pick < 5) {
        limit = 8;
    } else if (pick < 7) {
        limit = 32;
    }
    return 1 + below(rng, std::min(limit, area));
}

} // namespace detail

// ---------------------------------------------------------------------------------------
// The generators

// For write_partition.
[[nodiscard]] inline nyav2::PartitionSyntax partition(Rng& rng) {
    while (true) {
        if (std::optional<nyav2::PartitionSyntax> const s = detail::try_partition(rng)) {
            return *s;
        }
    }
}

// For write_intra_frame_mode_info.
[[nodiscard]] inline nyav2::IntraBlockSyntax intra_block(Rng& rng) {
    return detail::random_intra_block(rng);
}

struct PaletteCase {
    nyav2::PaletteTokensSyntax block;
    nyav2::ColorMap map;
};

// For write_palette_tokens.
[[nodiscard]] inline PaletteCase palette_tokens(Rng& rng) {
    static std::vector<nyav2::BlockSize> const sizes = detail::palette_block_sizes();
    PaletteCase c;
    nyav2::PaletteTokensSyntax& s = c.block;
    s.size = sizes[static_cast<size_t>(detail::below(rng, static_cast<int>(sizes.size())))];
    s.palette_size = detail::random_palette_size(rng);
    int const tree_roll = detail::below(rng, 100);
    s.tree = detail::pick(
        tree_roll,
        std::array{
            std::pair{55, nyav2::TreeType::Shared},
            std::pair{95, nyav2::TreeType::Luma},
        },
        nyav2::TreeType::Chroma
    );
    if (detail::coin(rng, 3)) {
        s.palette_size = 0; // a block that has no palette
    }
    int const w = nyav2::block_width(s.size);
    int const h = nyav2::block_height(s.size);
    int const w_mi = nyav2::block_width_mi(s.size);
    int const h_mi = nyav2::block_height_mi(s.size);
    int const mi_row = detail::below(rng, 6) * h_mi;
    int const mi_col = detail::below(rng, 6) * w_mi;
    // The frame ends below or right of the block, or inside it.
    int const mi_rows = detail::coin(rng, 55) ? mi_row + h_mi + detail::below(rng, 4)
                                              : mi_row + 1 + detail::below(rng, h_mi);
    int const mi_cols = detail::coin(rng, 55) ? mi_col + w_mi + detail::below(rng, 4)
                                              : mi_col + 1 + detail::below(rng, w_mi);
    s.onscreen = nyav2::onscreen_size(s.size, mi_row, mi_col, mi_rows, mi_cols);
    s.direction = nyav2::palette_direction_coded(s.size) && detail::coin(rng)
                      ? nyav2::PaletteDirection::Columns
                      : nyav2::PaletteDirection::Rows;
    int const n = std::max(s.palette_size, nyav2::palette_min_size);
    detail::random_map(rng, c.map, detail::below(rng, detail::palette_map_kinds), n, w, h);
    nyav2::extend_color_map(c.map, s.size, s.onscreen);
    return c;
}

// For write_block_tx_size.
[[nodiscard]] inline nyav2::BlockTxSyntax block_tx(Rng& rng) {
    nyav2::BlockTxSyntax b;
    b.block_size = detail::any_block_size(rng);
    b.is_inter = detail::coin(rng, 45);
    b.skip = b.is_inter && detail::coin(rng, 30);
    b.lossless = detail::coin(rng, 15);
    b.fsc_mode = !b.is_inter && detail::coin(rng, 30);
    b.tx_mode_select = detail::coin(rng, 80);
    b.reduced_tx_part_set = detail::coin(rng, 30);
    if (nyav2::tx_partition_coded(b)) {
        std::array<nyav2::TxPartition, nyav2::tx_partition_count> options{};
        size_t count = 0;
        for (size_t p = 0; p < nyav2::tx_partition_count; ++p) {
            auto const partition = static_cast<nyav2::TxPartition>(p);
            if (nyav2::tx_partition_allowed(b.block_size, partition, b.reduced_tx_part_set)) {
                options[count++] = partition;
            }
        }
        b.partition =
            options[0] == nyav2::TxPartition::None && detail::coin(rng, 25)
                ? nyav2::TxPartition::None
                : options[static_cast<size_t>(detail::below(rng, static_cast<int>(count)))];
    }
    if (nyav2::lossless_tx_size_coded(b)) {
        b.lossless_tx_size = detail::coin(rng);
    }
    return b;
}

struct TxTypeCase {
    nyav2::TxTypeSyntax syntax;
    int eob;
};

// For write_transform_type.
[[nodiscard]] inline TxTypeCase tx_type(Rng& rng) {
    while (true) {
        nyav2::TxTypeSyntax s;
        nyav2::TxTypeContext& ctx = s.context;
        ctx.tx_size = static_cast<nyav2::TxSize>(
            detail::below(rng, static_cast<int>(nyav2::tx_size_count))
        );
        ctx.is_inter = detail::coin(rng, 45);
        ctx.lossless = detail::coin(rng, 8);
        ctx.fsc_mode = !ctx.is_inter && detail::coin(rng, 8);
        ctx.reduced_tx_set = detail::below(rng, 4);
        ctx.enable_intra_ist = detail::coin(rng, 75);
        ctx.enable_inter_ist = detail::coin(rng, 75);
        ctx.intra_mode = static_cast<nyav2::PredictionMode>(
            detail::below(rng, static_cast<int>(nyav2::intra_mode_count))
        );
        int const area = std::min(nyav2::tx_width(ctx.tx_size), 32)
                         * std::min(nyav2::tx_height(ctx.tx_size), 32);
        int const eob = detail::random_eob(rng, area);
        s.tx_type = detail::random_tx_type_of(rng, nyav2::allowed_tx_types(ctx, eob));
        if (nyav2::secondary_tx_coded(ctx, s.tx_type, eob)) {
            s.sec_tx_type = detail::coin(rng, 30) ? 0 : detail::below(rng, 4);
            if (s.sec_tx_type != 0 && !ctx.is_inter) {
                s.most_probable_stx_set = detail::below(
                    rng,
                    nyav2::most_probable_stx_set_count(ctx.tx_size, s.tx_type)
                );
            }
        }
        if (nyav2::is_codable(s, eob)) {
            return {.syntax = s, .eob = eob};
        }
    }
}

struct CctxCase {
    nyav2::CctxContext ctx;
    nyav2::CctxType type;
    int eob;
};

// For write_cctx_type; only cases where cctx_type_coded(ctx, eob) holds.
[[nodiscard]] inline CctxCase cctx(Rng& rng) {
    while (true) {
        nyav2::CctxContext ctx;
        ctx.enable_cctx = detail::coin(rng, 85);
        ctx.lossless = detail::coin(rng, 8);
        ctx.is_inter = detail::coin(rng, 40);
        int const format = detail::below(rng, 100);
        ctx.ss_x = format < 75 ? 1 : 0;
        ctx.ss_y = format < 50 ? 1 : 0;
        ctx.chroma_block_size = detail::any_block_size(rng);
        if (!nyav2::is_valid(ctx)) {
            continue;
        }
        int const eob = detail::random_eob(rng, 1024);
        if (!nyav2::cctx_type_coded(ctx, eob)) {
            continue;
        }
        auto const type = detail::coin(rng, 20)
                              ? nyav2::CctxType::None
                              : static_cast<nyav2::CctxType>(
                                    detail::below(rng, static_cast<int>(nyav2::cctx_type_count))
                                );
        return {.ctx = ctx, .type = type, .eob = eob};
    }
}

} // namespace gen

// NOLINTEND(bugprone-signed-bitwise)
