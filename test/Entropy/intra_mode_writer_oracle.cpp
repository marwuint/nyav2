#include "Common/block_size.hpp"
#include "Common/prediction_mode.hpp"
#include "Entropy/frame_context.hpp"
#include "Entropy/intra_mode_writer.hpp"
#include "Entropy/range_encoder.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/cfl.h"
#include "av2/common/common_data.h"
#include "av2/common/intra_dip.h"
#include "av2/common/reconintra.h"
#include "av2/decoder/decodemv.h"
#include "av2/decoder/decoder.h"
#include "avm_dsp/bitreader.h"
#include "config/avm_dsp_rtcd.h"

// Exported from bitstream.c without a header.
int av2_neg_interleave(int x, int ref, int max);
}

namespace {

using nyav2::BlockSize;
using nyav2::CflType;
using nyav2::Dpcm;
using nyav2::FrameContext;
using nyav2::IntraBlockSyntax;
using nyav2::IntraFrameTools;
using nyav2::IntraNeighbour;
using nyav2::PredictionMode;
using nyav2::RangeEncoder;
using nyav2::TreeType;
using nyav2::UvPredictionMode;

// frame_context_oracle checks the layout; FRAME_CONTEXT adds `int initialized` after the CDFs.
static_assert(sizeof(FrameContext) <= offsetof(FRAME_CONTEXT, initialized));
static_assert(static_cast<int>(TreeType::Shared) == SHARED_PART);
static_assert(static_cast<int>(TreeType::Luma) == LUMA_PART);
static_assert(static_cast<int>(TreeType::Chroma) == CHROMA_PART);
static_assert(static_cast<int>(CflType::Explicit) == CFL_EXPLICIT);
static_assert(static_cast<int>(CflType::DerivedAlpha) == CFL_DERIVED_ALPHA);
static_assert(static_cast<int>(CflType::MultiHypothesis) == CFL_MULTI_PARAM);
static_assert(nyav2::luma_joint_mode_count == LUMA_MODE_COUNT);
static_assert(nyav2::non_directional_mode_count == NON_DIRECTIONAL_MODES_COUNT);
static_assert(nyav2::angle_delta_count == TOTAL_ANGLE_DELTA_COUNT);
static_assert(nyav2::max_angle_delta == MAX_ANGLE_DELTA);
static_assert(nyav2::intra_mode_set_count == INTRA_MODE_SETS);
static_assert(nyav2::luma_mode_index_count == LUMA_INTRA_MODE_INDEX_COUNT);
static_assert(nyav2::luma_mode_offset_count == LUMA_INTRA_MODE_OFFSET_COUNT);
static_assert(nyav2::first_mode_count == FIRST_MODE_COUNT);
static_assert(nyav2::second_mode_count == SECOND_MODE_COUNT);
static_assert(nyav2::chroma_mode_index_count == CHROMA_INTRA_MODE_INDEX_COUNT);
static_assert(nyav2::chroma_mode_list_size == UV_INTRA_MODES - 1);
static_assert(nyav2::mrl_line_count == MRL_LINE_NUMBER);
static_assert(nyav2::mhccp_direction_count == MHCCP_MODE_NUM);
static_assert(nyav2::cfl_alphabet_size == CFL_ALPHABET_SIZE);
static_assert(nyav2::max_segments == MAX_SEGMENTS);
static_assert(nyav2::segment_id_alphabet_size == MAX_SEGMENTS_8);
static_assert(nyav2::delta_q_small == DELTA_Q_SMALL);
static_assert(nyav2::max_cdef_strengths == CDEF_STRENGTHS_NUM + 1);
static_assert(nyav2::dip_mode_count == INTRA_DIP_MODE_CNT);
static_assert(
    INTRA_DIP_HAS_TRANSPOSE == 1
); // AVM reads dip_transpose for every size, as the spec does

constexpr int frame_mi = 128; // a 512x512 frame
constexpr int sentinel_bits = 8;

using Rng = std::mt19937;

int below(Rng& rng, int const limit) {
    return static_cast<int>(rng() % static_cast<uint32_t>(limit));
}

bool coin(Rng& rng, int const percent = 50) {
    return below(rng, 100) < percent;
}

BlockSize block(int const i) {
    return static_cast<BlockSize>(i);
}

// Prints the first mismatches, then counts each as a failure.
void same(char const* const what, int const ours, int const theirs, int const where) {
    if (ours == theirs) {
        return;
    }
    static int printed = 0;
    if (printed++ < 40) {
        std::println(stderr, "{}: ours {} AVM {} (block {})", what, ours, theirs, where);
    }
    CHECK(ours == theirs);
}

// ---------------------------------------------------------------------------------------
// Pure functions against AVM's.

void check_tables() {
    for (int i = 0; i < BLOCK_SIZES_ALL; ++i) {
        same("fsc_size_group", nyav2::fsc_size_group(block(i)), fsc_bsize_groups[i], i);
        same("size_group", nyav2::size_group(block(i)), size_group_lookup[i], i);
    }
}

void check_joint_modes() {
    // AVM maps a joint mode back to mode and angle delta; ours goes the other way.
    for (int joint = 0; joint < LUMA_MODE_COUNT; ++joint) {
        MB_MODE_INFO mbmi{};
        av2_set_y_mode_and_delta_angle(joint, &mbmi);
        int const ours = nyav2::luma_joint_mode(
            static_cast<PredictionMode>(mbmi.mode),
            mbmi.angle_delta[PLANE_TYPE_Y]
        );
        same("luma_joint_mode", ours, joint, joint);
    }
}

void check_mode_lists() {
    MACROBLOCKD xd{};
    MB_MODE_INFO left{};
    MB_MODE_INFO above{};
    left.ref_frame[0] = INTRA_FRAME;
    above.ref_frame[0] = INTRA_FRAME;
    xd.bottom_left_mbmi = &left;
    xd.above_right_mbmi = &above;
    for (int size = 0; size < BLOCK_SIZES_ALL; ++size) {
        for (int l = 0; l < LUMA_MODE_COUNT; ++l) {
            for (int a = 0; a < LUMA_MODE_COUNT; ++a) {
                left.joint_y_mode_delta_angle = static_cast<uint8_t>(l);
                above.joint_y_mode_delta_angle = static_cast<uint8_t>(a);
                MB_MODE_INFO current{};
                current.sb_type[PLANE_TYPE_Y] = static_cast<BLOCK_SIZE>(size);
                get_y_intra_mode_set(&current, &xd);
                auto const ours = nyav2::luma_mode_list(block(size), l, a);
                for (size_t i = 0; i < ours.size(); ++i) {
                    same("luma_mode_list", ours[i], current.y_intra_mode_list[i], size);
                }
                same(
                    "y_mode_index_context",
                    nyav2::y_mode_index_context(l, a),
                    get_y_mode_idx_ctx(&xd),
                    size
                );
            }
        }
    }
    for (int mode = 0; mode < INTRA_MODES; ++mode) {
        MB_MODE_INFO current{};
        current.mode = static_cast<PREDICTION_MODE>(mode);
        get_uv_intra_mode_set(&current);
        auto const ours = nyav2::chroma_mode_list(static_cast<PredictionMode>(mode));
        for (size_t i = 0; i < ours.size(); ++i) {
            same(
                "chroma_mode_list",
                static_cast<int>(ours[i]),
                current.uv_intra_mode_list[i],
                mode
            );
        }
    }
}

void check_neg_interleave() {
    for (int max = 1; max <= MAX_SEGMENTS; ++max) {
        for (int pred = 0; pred < max; ++pred) {
            for (int id = 0; id < max; ++id) {
                same(
                    "neg_interleave",
                    nyav2::neg_interleave(id, pred, max),
                    av2_neg_interleave(id, pred, max),
                    max
                );
            }
        }
    }
}

// cflAllowed and is_mhccp_allowed (spec, chroma plane size only) against AVM's is_cfl_allowed
// and is_mhccp_allowed (luma size and transform size limits) for every size and format.
void check_cfl_allowed() {
    AV2_COMMON cm{};
    MACROBLOCKD xd{};
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mi = &mbmi;
    xd.mi = &mi;
    std::array<std::array<int, 2>, 3> const formats{{{1, 1}, {1, 0}, {0, 0}}};
    for (auto const [ss_x, ss_y] : formats) {
        xd.plane[AVM_PLANE_U].subsampling_x = ss_x;
        xd.plane[AVM_PLANE_U].subsampling_y = ss_y;
        for (int size = 0; size < BLOCK_SIZES_ALL; ++size) {
            if (get_plane_block_size(static_cast<BLOCK_SIZE>(size), ss_x, ss_y) == BLOCK_INVALID) {
                continue;
            }
            for (int variant = 0; variant < 16; ++variant) {
                bool const lossless = (variant & 1) != 0;
                bool const chroma_tree = (variant & 2) != 0;
                bool const sdp_allowed = (variant & 4) != 0 || !chroma_tree;
                bool const enable = (variant & 8) != 0;
                cm.seq_params.enable_cfl_intra = enable;
                cm.seq_params.enable_mhccp = enable;
                xd.tree_type = chroma_tree ? CHROMA_PART : SHARED_PART;
                xd.is_cfl_allowed_in_sdp =
                    sdp_allowed ? CFL_ALLOWED_FOR_CHROMA : CFL_DISALLOWED_FOR_CHROMA;
                xd.lossless[0] = lossless ? 1 : 0;
                mbmi.segment_id = 0;
                mbmi.sb_type[PLANE_TYPE_Y] = static_cast<BLOCK_SIZE>(size);
                mbmi.sb_type[PLANE_TYPE_UV] = static_cast<BLOCK_SIZE>(size);
                mbmi.chroma_ref_info.bsize_base = static_cast<BLOCK_SIZE>(size);

                IntraBlockSyntax b;
                b.tools.ss_x = ss_x;
                b.tools.ss_y = ss_y;
                b.tools.enable_cfl_intra = enable;
                b.tools.enable_mhccp = enable;
                b.tools.lossless[0] = lossless;
                b.tree = chroma_tree ? TreeType::Chroma : TreeType::Shared;
                b.cfl_allowed_in_sdp = sdp_allowed;
                b.size = block(size);
                b.chroma_size = block(size);
                same(
                    "cfl_allowed",
                    nyav2::cfl_allowed(b) ? 1 : 0,
                    is_cfl_allowed(enable, &xd) != 0 ? 1 : 0,
                    size
                );
                same(
                    "mhccp_allowed",
                    nyav2::mhccp_allowed(b) ? 1 : 0,
                    is_mhccp_allowed(&cm, &xd) != 0 ? 1 : 0,
                    size
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Random blocks.

// The neighbour blocks AVM's context functions dereference, built together with the values
// our struct carries.
struct Scene {
    int base_qindex = 0;
    bool up_available = false;
    bool left_available = false;
    std::array<int, 3> segment_ids{}; // above-left, above, left
    std::optional<MB_MODE_INFO> bottom_left;
    std::optional<MB_MODE_INFO> above_right;
    std::array<std::optional<MB_MODE_INFO>, 2> neighbors;
    std::optional<MB_MODE_INFO> chroma_above;
    std::optional<MB_MODE_INFO> chroma_left;
    std::optional<int> cdef_left;
    std::optional<int> cdef_above;
    std::optional<MB_MODE_INFO> above; // above_mbmi and left_mbmi: the palettes
    std::optional<MB_MODE_INFO> left;
};

struct Case {
    IntraBlockSyntax block;
    Scene scene;
    int sentinel = 0;
};

MB_MODE_INFO intra_mbmi() {
    MB_MODE_INFO mbmi{};
    mbmi.ref_frame[0] = INTRA_FRAME;
    mbmi.ref_frame[1] = NONE_FRAME;
    return mbmi;
}

// `size` distinct colors below `levels`, ascending, each taken from `pool` half the time.
nyav2::Palette random_palette(
    Rng& rng,
    int const size,
    int const levels,
    std::vector<int> const& pool
) {
    std::vector<int> colors;
    while (std::ssize(colors) < size) {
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

MB_MODE_INFO palette_mbmi(nyav2::Palette const& palette) {
    MB_MODE_INFO mbmi = intra_mbmi();
    mbmi.palette_mode_info.palette_size[0] = static_cast<uint8_t>(palette.size);
    for (size_t i = 0; i < palette.colors.size(); ++i) {
        mbmi.palette_mode_info.palette_colors[i] = palette.colors[i];
    }
    return mbmi;
}

IntraFrameTools random_tools(Rng& rng) {
    IntraFrameTools t;
    std::array<BlockSize, 3> const sb_sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256
    };
    t.sb_size = sb_sizes[static_cast<size_t>(below(rng, 3))];
    std::array<std::array<int, 2>, 3> const formats{{{1, 1}, {1, 0}, {0, 0}}};
    auto const format = formats[static_cast<size_t>(below(rng, 3))];
    t.ss_x = format[0];
    t.ss_y = format[1];
    t.bit_depth = coin(rng) ? nyav2::BitDepth::Eight : nyav2::BitDepth::Ten;
    t.monochrome = coin(rng, 10);
    t.allow_screen_content_tools = coin(rng);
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
    t.ccso_unit_log2 = coin(rng) ? 8 : nyav2::block_width_mi_log2(t.sb_size) + 2;
    t.delta_q_present = coin(rng, 60);
    return t;
}

// A block size no larger than the superblock, valid for the chroma format when chroma has its
// own tree.
BlockSize random_size(Rng& rng, IntraFrameTools const& t, TreeType const tree) {
    while (true) {
        BlockSize const size = block(below(rng, BLOCK_SIZES_ALL));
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

int random_delta_qindex(Rng& rng) {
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

Case random_case(Rng& rng, IntraFrameTools const& t) {
    Case c;
    IntraBlockSyntax& b = c.block;
    Scene& s = c.scene;
    b.tools = t;
    int const pick_tree = below(rng, 10);
    b.tree = pick_tree < 6 ? TreeType::Shared : (pick_tree < 8 ? TreeType::Luma : TreeType::Chroma);
    b.size = random_size(rng, t, b.tree);

    // Position: a superblock, then an offset aligned to the block, often the corner.
    int const sb_mi = nyav2::block_width_mi(t.sb_size);
    int const sbs = frame_mi / sb_mi;
    int const w_mi = nyav2::block_width_mi(b.size);
    int const h_mi = nyav2::block_height_mi(b.size);
    b.mi_row = below(rng, sbs) * sb_mi;
    b.mi_col = below(rng, sbs) * sb_mi;
    if (coin(rng, 60)) {
        b.mi_row += below(rng, sb_mi / h_mi) * h_mi;
        b.mi_col += below(rng, sb_mi / w_mi) * w_mi;
    }

    // Chroma.
    if (b.tree == TreeType::Chroma) {
        b.chroma_size = b.size;
        b.is_chroma_ref = true;
        b.cfl_allowed_in_sdp = coin(rng, 70);
    } else {
        b.chroma_size = b.size;
        b.is_chroma_ref = true;
        while (!nyav2::is_valid(nyav2::subsampled_size(b.chroma_size, t.ss_x, t.ss_y))
               || nyav2::block_width(b.chroma_size) < nyav2::block_width(b.size)
               || nyav2::block_height(b.chroma_size) < nyav2::block_height(b.size)) {
            b.chroma_size = block(below(rng, BLOCK_SIZES_ALL));
        }
        if (b.chroma_size != b.size) {
            b.is_chroma_ref = coin(rng);
        }
    }

    // Segmentation and its neighbours.
    b.segment_id = t.segmentation_enabled ? below(rng, t.last_active_segid + 1) : 0;
    s.up_available = b.mi_row > 0 && coin(rng, 80);
    s.left_available = b.mi_col > 0 && coin(rng, 80);
    for (int& id : s.segment_ids) {
        id = below(rng, t.last_active_segid + 1);
    }
    b.segment_neighbours.above_left = s.up_available && s.left_available ? s.segment_ids[0] : -1;
    b.segment_neighbours.above = s.up_available ? s.segment_ids[1] : -1;
    b.segment_neighbours.left = s.left_available ? s.segment_ids[2] : -1;
    bool const lossless = t.lossless[static_cast<size_t>(b.segment_id)];

    // Loop filter signalling and its neighbours.
    b.filters.use_gdf = coin(rng);
    // The first block of a CDEF unit is at its corner, or after a partition whose earlier
    // blocks start in other units (a three-way split, say) inside it.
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
        s.cdef_left = below(rng, t.cdef_strengths + 1) - 1;
    }
    int const sb_log2 = nyav2::block_width_mi_log2(t.sb_size);
    if (b.mi_row - cdef_mi >= 0 && ((b.mi_row - cdef_mi) >> sb_log2) == (b.mi_row >> sb_log2)) {
        s.cdef_above = below(rng, t.cdef_strengths + 1) - 1;
    }
    b.filters.cdef_left = s.cdef_left;
    b.filters.cdef_above = s.cdef_above;

    // Spatial neighbours (NPos). Where the CCSO flags are coded the block is at a superblock
    // top, so NPos holds the two left-column neighbours, which lie in the CCSO unit to the left.
    bool const ccso_coded = nyav2::ccso_flags_coded(b);
    for (size_t n = 0; n < 2; ++n) {
        bool const present = ccso_coded ? b.mi_col > 0 : coin(rng, 70);
        if (!present) {
            continue;
        }
        MB_MODE_INFO m = intra_mbmi();
        // An intra block copy neighbour has no fsc_mode or mrl_index.
        bool const intrabc = coin(rng, 25);
        bool const fsc = !intrabc && coin(rng);
        int const mrl = intrabc ? 0 : below(rng, 4);
        bool const sec = mrl > 0 && coin(rng);
        bool const dip = !intrabc && coin(rng, 40);
        m.use_intrabc[PLANE_TYPE_Y] = intrabc ? 1 : 0;
        m.use_intra_dip = dip ? 1 : 0;
        b.neighbours[n].intrabc = intrabc;
        b.neighbours[n].use_dip = dip;
        m.fsc_mode[PLANE_TYPE_Y] = fsc ? 1 : 0;
        m.mrl_index = static_cast<uint8_t>(mrl);
        m.multi_line_mrl = sec;
        b.neighbours[n].fsc_mode = fsc;
        b.neighbours[n].uses_mrl = mrl > 0 ? (sec ? 2 : 1) : 0;
        s.neighbors[n] = m;
    }
    if (ccso_coded && b.mi_col > 0) {
        int const unit_mi = 1 << (t.ccso_unit_log2 - 2);
        std::array<bool, 3> left{};
        for (size_t p = 0; p < 3; ++p) {
            left[p] = coin(rng);
            b.filters.ccso_left[p] = left[p];
        }
        for (size_t n = 0; n < 2; ++n) {
            MB_MODE_INFO& m = *s.neighbors[n];
            m.mi_row_start = b.mi_row + below(rng, unit_mi);
            m.mi_col_start = b.mi_col - unit_mi + below(rng, unit_mi);
            m.ccso_blk_y = left[0] ? 1 : 0;
            m.ccso_blk_u = left[1] ? 1 : 0;
            m.ccso_blk_v = left[2] ? 1 : 0;
        }
    }

    // get_joint_mode neighbours: missing, inter or intra block copy (all read as DC_PRED), or
    // intra.
    auto const joint_neighbour = [&](std::optional<MB_MODE_INFO>& slot) {
        int const pick = below(rng, 5);
        if (pick == 0) {
            return 0;
        }
        MB_MODE_INFO m = intra_mbmi();
        if (pick <= 2) {
            if (pick == 1) {
                m.ref_frame[0] = 0;
            } else {
                m.use_intrabc[PLANE_TYPE_Y] = 1;
            }
            m.joint_y_mode_delta_angle = static_cast<uint8_t>(below(rng, LUMA_MODE_COUNT));
            slot = m;
            return 0;
        }
        int const joint = below(rng, LUMA_MODE_COUNT);
        m.joint_y_mode_delta_angle = static_cast<uint8_t>(joint);
        slot = m;
        return joint;
    };
    b.left_joint_mode = joint_neighbour(s.bottom_left);
    b.above_joint_mode = joint_neighbour(s.above_right);
    for (auto* slot : {&s.chroma_above, &s.chroma_left}) {
        if (coin(rng, 70)) {
            MB_MODE_INFO m = intra_mbmi();
            m.uv_mode = static_cast<UV_PREDICTION_MODE>(
                coin(rng) ? static_cast<int>(UV_CFL_PRED) : below(rng, UV_CFL_PRED)
            );
            *slot = m;
        }
    }
    b.chroma_above_cfl = s.chroma_above && s.chroma_above->uv_mode == UV_CFL_PRED;
    b.chroma_left_cfl = s.chroma_left && s.chroma_left->uv_mode == UV_CFL_PRED;

    // Luma decisions.
    nyav2::LumaModeSyntax& luma = b.luma;
    int const dpcm_pick = lossless ? below(rng, 3) : 0;
    luma.dpcm = static_cast<Dpcm>(dpcm_pick);
    if (luma.dpcm != Dpcm::Off) {
        luma.mode = luma.dpcm == Dpcm::Horizontal ? PredictionMode::H : PredictionMode::V;
    } else {
        luma.mode = static_cast<PredictionMode>(below(rng, INTRA_MODES));
        if (nyav2::is_directional_mode(luma.mode)) {
            luma.angle_delta = below(rng, 7) - 3;
        }
    }
    luma.fsc_mode = nyav2::fsc_allowed(t, b.size) && coin(rng);
    if (luma.dpcm == Dpcm::Off && t.enable_mrls && nyav2::is_directional_mode(luma.mode)) {
        luma.mrl_index = below(rng, 4);
        luma.mrl_sec_index = luma.mrl_index > 0 && coin(rng);
    }

    // Palettes: the neighbours' first, so the block's can reuse their colors.
    int const levels = 1 << nyav2::bit_count(t.bit_depth);
    auto const neighbour_palette = [&](nyav2::Palette const* const share) {
        nyav2::Palette p;
        if (coin(rng, 30)) {
            return p;
        }
        p.size = nyav2::palette_min_size + below(rng, nyav2::palette_max_size - 1);
        std::vector<int> pool;
        if (share != nullptr && coin(rng)) {
            pool.assign(share->colors.begin(), share->colors.begin() + share->size);
        }
        p = random_palette(rng, p.size, levels, pool);
        return p;
    };
    if (s.up_available) {
        b.above_palette = neighbour_palette(nullptr);
        s.above = palette_mbmi(b.above_palette);
    }
    if (s.left_available) {
        b.left_palette = neighbour_palette(&b.above_palette);
        s.left = palette_mbmi(b.left_palette);
    }
    if (nyav2::palette_allowed(b) && coin(rng)) {
        nyav2::PaletteCache const cache = nyav2::palette_cache(b);
        std::vector<int> pool;
        if (coin(rng, 70)) {
            pool.assign(cache.colors.begin(), cache.colors.begin() + cache.size);
        }
        if (coin(rng, 20)) {
            pool.push_back(levels - 2);
            pool.push_back(levels - 1);
        }
        int const size = nyav2::palette_min_size + below(rng, nyav2::palette_max_size - 1);
        b.palette = random_palette(rng, size, levels, pool);
    }

    if (nyav2::dip_allowed(b) && coin(rng)) {
        b.luma.use_dip = true;
        b.luma.dip_transpose = coin(rng);
        b.luma.dip_mode = below(rng, nyav2::dip_mode_count);
    }

    // Chroma decisions.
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
            chroma.mh_dir = below(rng, 3);
            do {
                chroma.alpha_u = below(rng, 17) - 8;
                chroma.alpha_v = below(rng, 17) - 8;
            } while (chroma.alpha_u == 0 && chroma.alpha_v == 0);
        } else {
            chroma.mode = static_cast<UvPredictionMode>(below(rng, UV_CFL_PRED));
        }
    }
    c.sentinel = below(rng, 1 << sentinel_bits);
    return c;
}

// ---------------------------------------------------------------------------------------
// AVM decoder state for one frame.

struct Avm {
    AV2Decoder* pbi = static_cast<AV2Decoder*>(std::calloc(1, sizeof(AV2Decoder)));
    DecoderCodingBlock* dcb =
        static_cast<DecoderCodingBlock*>(std::calloc(1, sizeof(DecoderCodingBlock)));
    RefCntBuffer* frame = static_cast<RefCntBuffer*>(std::calloc(1, sizeof(RefCntBuffer)));
    std::vector<MB_MODE_INFO*> grid = std::vector<MB_MODE_INFO*>(frame_mi * frame_mi);
    std::vector<uint8_t> seg_map = std::vector<uint8_t>(frame_mi * frame_mi);
    std::array<std::vector<bool>, 3> ccso_store;
    std::array<std::unique_ptr<bool[]>, 3> ccso_control;
    std::vector<int> gdf_flags = std::vector<int>(frame_mi * frame_mi);
    std::unique_ptr<MB_MODE_INFO> background = std::make_unique<MB_MODE_INFO>();
    std::unique_ptr<MB_MODE_INFO> current = std::make_unique<MB_MODE_INFO>();
    std::unique_ptr<FRAME_CONTEXT> fc = std::make_unique<FRAME_CONTEXT>();
    std::array<MB_MODE_INFO, 2> cdef_cells{};

    Avm(Avm const&) = delete;
    Avm& operator=(Avm const&) = delete;

    Avm() {
        for (auto& control : ccso_control) {
            control = std::make_unique<bool[]>(frame_mi * frame_mi);
        }
    }

    ~Avm() {
        std::free(frame);
        std::free(dcb);
        std::free(pbi);
    }

    [[nodiscard]] AV2_COMMON& cm() const {
        return pbi->common;
    }

    [[nodiscard]] MACROBLOCKD& xd() const {
        return dcb->xd;
    }

    void set_frame(IntraFrameTools const& t, FrameContext const& ours) {
        AV2_COMMON& c = cm();
        c.current_frame.frame_type = KEY_FRAME;
        c.seq_params.monochrome = t.monochrome ? 1 : 0;
        c.seq_params.subsampling_x = t.ss_x;
        c.seq_params.subsampling_y = t.ss_y;
        c.seq_params.bit_depth = static_cast<avm_bit_depth_t>(nyav2::bit_count(t.bit_depth));
        c.seq_params.enable_mrls = t.enable_mrls ? 1 : 0;
        c.seq_params.enable_idtx_intra = t.enable_idtx_intra ? 1 : 0;
        c.seq_params.enable_cfl_intra = t.enable_cfl_intra;
        c.seq_params.enable_mhccp = t.enable_mhccp ? 1 : 0;
        c.seq_params.enable_intra_dip = t.enable_intra_dip ? 1 : 0;
        c.seq_params.enable_ccso = t.enable_ccso ? 1 : 0;
        c.seq_params.ccso_unit_matches_sb_size = t.ccso_unit_log2 != 8 ? 1 : 0;
        c.seq_params.enable_refmvbank = 0;
        c.seq_params.order_hint_info.enable_ref_frame_mvs = 0;
        c.features.allow_screen_content_tools = t.allow_screen_content_tools ? 1 : 0;
        c.features.allow_intrabc = t.allow_intrabc ? 1 : 0;
        c.features.coded_lossless = 0;
        c.tiles.cols = 1;
        c.tiles.rows = 1;
        c.sb_size = static_cast<BLOCK_SIZE>(t.sb_size);
        c.mib_size = nyav2::block_width_mi(t.sb_size);
        c.mib_size_log2 = nyav2::block_width_mi_log2(t.sb_size);

        std::memset(&c.seg, 0, sizeof(c.seg));
        c.seg.enabled = t.segmentation_enabled ? 1 : 0;
        c.seg.update_map = 1;
        c.seg.segid_preskip = t.segid_preskip ? 1 : 0;
        c.seg.enable_ext_seg = t.enable_ext_seg ? 1 : 0;
        c.seg.last_active_segid = t.last_active_segid;
        bool any_lossless = false;
        for (size_t i = 0; i < t.lossless.size(); ++i) {
            xd().lossless[i] = t.lossless[i] ? 1 : 0;
            any_lossless =
                any_lossless || (t.lossless[i] && static_cast<int>(i) <= t.last_active_segid);
        }
        c.features.has_lossless_segment = any_lossless;

        c.gdf_info.gdf_mode = t.gdf_per_block ? 2 : 1;
        c.gdf_info.gdf_block_size = t.gdf_block_size;
        int const gdf_blocks = (frame_mi * 4 + t.gdf_block_size - 1) / t.gdf_block_size;
        c.gdf_info.gdf_block_num_w = gdf_blocks;
        c.gdf_info.gdf_block_num_h = gdf_blocks;
        c.gdf_info.gdf_block_num = gdf_blocks * gdf_blocks;
        c.gdf_info.gdf_block_flags = gdf_flags.data();

        c.cdef_info.cdef_frame_enable = t.cdef_frame_enable ? 1 : 0;
        c.cdef_info.nb_cdef_strengths = t.cdef_strengths;
        c.cdef_info.cdef_on_skip_txfm_frame_enable = 0;
        for (int p = 0; p < 3; ++p) {
            // The frame header codes no chroma CCSO for a monochrome sequence.
            bool const plane = p == 0 || !t.monochrome;
            c.ccso_info.ccso_enable[p] =
                t.enable_ccso && t.ccso_planes[static_cast<size_t>(p)] && plane ? 1 : 0;
            c.ccso_info.sb_reuse_ccso[p] = 0;
            frame->ccso_info.sb_filter_control[p] = ccso_control[static_cast<size_t>(p)].get();
        }
        frame->seg_map = seg_map.data();
        c.cur_frame = frame;

        c.delta_q_info.delta_q_present_flag = t.delta_q_present ? 1 : 0;
        c.delta_q_info.delta_q_res = 1;

        c.mi_params.mi_rows = frame_mi;
        c.mi_params.mi_cols = frame_mi;
        c.mi_params.mi_stride = frame_mi;
        c.mi_params.mi_grid_base = grid.data();

        MACROBLOCKD& x = xd();
        x.tile.mi_row_start = 0;
        x.tile.mi_col_start = 0;
        x.tile.mi_row_end = frame_mi;
        x.tile.mi_col_end = frame_mi;
        x.mi_stride = frame_mi;
        x.error_info = &c.error;
        for (int p = 1; p < 3; ++p) {
            x.plane[p].subsampling_x = t.ss_x;
            x.plane[p].subsampling_y = t.ss_y;
        }
        std::memcpy(fc.get(), &ours, sizeof(FrameContext));
        x.tile_ctx = fc.get();
    }

    // Points AVM at one block and its neighbours.
    void set_block(Case const& k) {
        IntraBlockSyntax const& b = k.block;
        Scene const& s = k.scene;
        MACROBLOCKD& x = xd();
        std::ranges::fill(grid, background.get());
        *background = intra_mbmi();
        *current = intra_mbmi();
        MB_MODE_INFO& m = *current;
        m.mi_row_start = b.mi_row;
        m.mi_col_start = b.mi_col;
        m.segment_id = static_cast<uint8_t>(b.segment_id & 15);
        int const plane_type = b.tree == TreeType::Chroma ? 1 : 0;
        m.sb_type[plane_type] = static_cast<BLOCK_SIZE>(b.size);
        m.chroma_ref_info.bsize_base = static_cast<BLOCK_SIZE>(b.chroma_size);
        m.chroma_ref_info.is_chroma_ref = b.is_chroma_ref ? 1 : 0;
        if (b.tree == TreeType::Chroma) {
            m.mode = static_cast<PREDICTION_MODE>(b.luma.mode);
            m.angle_delta[PLANE_TYPE_Y] = static_cast<int8_t>(b.luma.angle_delta);
        }
        grid[static_cast<size_t>((b.mi_row * frame_mi) + b.mi_col)] = current.get();
        constexpr int cdef_mi = 16;
        if (s.cdef_left) {
            int const row = b.mi_row & ~(cdef_mi - 1);
            int const col = (b.mi_col - cdef_mi) & ~(cdef_mi - 1);
            cdef_cells[0] = intra_mbmi();
            cdef_cells[0].cdef_strength = *s.cdef_left < 0 ? -1 : (*s.cdef_left & 7);
            cdef_cells[0].mi_row_start = row;
            cdef_cells[0].mi_col_start = col;
            grid[static_cast<size_t>((row * frame_mi) + col)] = &cdef_cells[0];
        }
        if (s.cdef_above) {
            int const row = (b.mi_row - cdef_mi) & ~(cdef_mi - 1);
            int const col = b.mi_col & ~(cdef_mi - 1);
            cdef_cells[1] = intra_mbmi();
            cdef_cells[1].cdef_strength = *s.cdef_above < 0 ? -1 : (*s.cdef_above & 7);
            cdef_cells[1].mi_row_start = row;
            cdef_cells[1].mi_col_start = col;
            grid[static_cast<size_t>((row * frame_mi) + col)] = &cdef_cells[1];
        }
        x.mi = &grid[static_cast<size_t>((b.mi_row * frame_mi) + b.mi_col)];
        x.mi_row = b.mi_row;
        x.mi_col = b.mi_col;
        x.tree_type = static_cast<TREE_TYPE>(b.tree);
        x.is_chroma_ref = b.is_chroma_ref;
        x.is_cfl_allowed_in_sdp = b.tree != TreeType::Chroma || b.cfl_allowed_in_sdp
                                      ? CFL_ALLOWED_FOR_CHROMA
                                      : CFL_DISALLOWED_FOR_CHROMA;
        x.up_available = s.up_available;
        x.left_available = s.left_available;
        if (s.up_available && s.left_available) {
            seg_map[static_cast<size_t>(((b.mi_row - 1) * frame_mi) + b.mi_col - 1)] =
                static_cast<uint8_t>(s.segment_ids[0]);
        }
        if (s.up_available) {
            seg_map[static_cast<size_t>(((b.mi_row - 1) * frame_mi) + b.mi_col)] =
                static_cast<uint8_t>(s.segment_ids[1]);
        }
        if (s.left_available) {
            seg_map[static_cast<size_t>((b.mi_row * frame_mi) + b.mi_col - 1)] =
                static_cast<uint8_t>(s.segment_ids[2]);
        }
        auto const pointer = [](std::optional<MB_MODE_INFO> const& slot) {
            return slot ? const_cast<MB_MODE_INFO*>(&*slot) : nullptr;
        };
        x.bottom_left_mbmi = pointer(s.bottom_left);
        x.above_right_mbmi = pointer(s.above_right);
        x.neighbors[0] = pointer(s.neighbors[0]);
        x.neighbors[1] = pointer(s.neighbors[1]);
        x.chroma_above_mbmi = pointer(s.chroma_above);
        x.chroma_left_mbmi = pointer(s.chroma_left);
        x.above_mbmi = pointer(s.above);
        x.left_mbmi = pointer(s.left);
        x.current_base_qindex = s.base_qindex;
        std::memset(x.cdef_transmitted, 0, sizeof(x.cdef_transmitted));
        x.cdef_transmitted[av2_get_cdef_transmitted_index(b.mi_row, b.mi_col)] =
            !b.filters.cdef_index.has_value();
        std::ranges::fill(gdf_flags, 2);
    }
};

// How often the random blocks reached each path, so a generator change cannot quietly drop one.
struct Coverage {
    std::array<std::array<int, BLOCK_SIZES_ALL>, 3> sizes{}; // per tree
    int segment_ids = 0;
    std::array<int, 3> intrabc_contexts{};
    int extended_segment_ids = 0;
    int gdf = 0;
    int cdef_index = 0;
    int cdef_index_off_corner = 0;
    int ccso = 0;
    int delta_q = 0;
    int delta_q_escape = 0;
    int luma_dpcm = 0;
    int luma_set0_offset = 0;
    int luma_later_sets = 0;
    int fsc = 0;
    int mrl = 0;
    int mrl_sec = 0;
    std::array<int, 3> dip_contexts{};
    int dip_transposed = 0;
    int palette = 0;
    int palette_from_cache = 0;
    int palette_cache_repeat = 0;
    int palette_zero_bit_delta = 0;
    int chroma = 0;
    int chroma_dpcm = 0;
    int chroma_escape = 0;
    std::array<int, 3> cfl_types{};
    int cfl_zero_alpha = 0;

    void count(IntraBlockSyntax const& b) {
        IntraFrameTools const& t = b.tools;
        ++sizes[static_cast<size_t>(b.tree)][nyav2::to_index(b.size)];
        if (b.tree != TreeType::Chroma) {
            segment_ids += t.segmentation_enabled ? 1 : 0;
            if (nyav2::intrabc_flag_coded(b)) {
                ++intrabc_contexts[static_cast<size_t>(nyav2::intrabc_context(b.neighbours))];
            }
            extended_segment_ids += t.segmentation_enabled && b.segment_id >= 8 ? 1 : 0;
            gdf += nyav2::gdf_flag_coded(b) ? 1 : 0;
            if (nyav2::cdef_index_coded(b)) {
                ++cdef_index;
                cdef_index_off_corner += b.mi_row % 16 != 0 || b.mi_col % 16 != 0 ? 1 : 0;
            }
            ccso += nyav2::ccso_flags_coded(b) ? 1 : 0;
            if (nyav2::delta_qindex_coded(b)) {
                ++delta_q;
                delta_q_escape +=
                    std::abs(b.filters.delta_qindex) >= nyav2::delta_q_small ? 1 : 0;
            }
            luma_dpcm += b.luma.dpcm != Dpcm::Off ? 1 : 0;
            if (b.luma.dpcm == Dpcm::Off) {
                auto const list =
                    nyav2::luma_mode_list(b.size, b.left_joint_mode, b.above_joint_mode);
                int const joint = nyav2::luma_joint_mode(b.luma.mode, b.luma.angle_delta);
                int const idx = static_cast<int>(std::ranges::find(list, joint) - list.begin());
                luma_set0_offset += idx >= 7 && idx < nyav2::first_mode_count ? 1 : 0;
                luma_later_sets += idx >= nyav2::first_mode_count ? 1 : 0;
            }
            fsc += b.luma.fsc_mode ? 1 : 0;
            mrl += b.luma.mrl_index > 0 ? 1 : 0;
            mrl_sec += b.luma.mrl_sec_index ? 1 : 0;
            count_palette(b);
            if (nyav2::dip_allowed(b)) {
                ++dip_contexts[static_cast<size_t>(nyav2::dip_context(b.neighbours))];
                dip_transposed += b.luma.use_dip && b.luma.dip_transpose ? 1 : 0;
            }
        }
        if (nyav2::codes_chroma(b)) {
            ++chroma;
            chroma_dpcm += b.chroma.dpcm != Dpcm::Off ? 1 : 0;
            if (b.chroma.mode == UvPredictionMode::Cfl) {
                ++cfl_types[static_cast<size_t>(b.chroma.cfl_type)];
                bool const explicit_alpha = b.chroma.cfl_type == CflType::Explicit;
                cfl_zero_alpha +=
                    explicit_alpha && (b.chroma.alpha_u == 0 || b.chroma.alpha_v == 0) ? 1 : 0;
            } else if (b.chroma.dpcm == Dpcm::Off) {
                auto const list = nyav2::chroma_mode_list(b.luma.mode);
                chroma_escape += std::ranges::find(list, b.chroma.mode) - list.begin() >= 7 ? 1 : 0;
            }
        }
    }

    void count_palette(IntraBlockSyntax const& b) {
        if (b.palette.size == 0) {
            return;
        }
        ++palette;
        nyav2::PaletteCache const cache = nyav2::palette_cache(b);
        auto const cached = std::span(cache.colors).first(static_cast<size_t>(cache.size));
        auto const colors = std::span(b.palette.colors).first(static_cast<size_t>(b.palette.size));
        auto const in_cache = [&](int const color) {
            return std::ranges::find(cached, color) != cached.end();
        };
        bool any_cached = false;
        for (uint16_t const color : colors) {
            any_cached = any_cached || in_cache(color);
        }
        palette_from_cache += any_cached ? 1 : 0;
        for (size_t i = 1; i < cached.size(); ++i) {
            if (std::ranges::find(cached.first(i), cached[i]) != cached.first(i).end()
                && in_cache(cached[i]) && std::ranges::find(colors, cached[i]) != colors.end()) {
                ++palette_cache_repeat;
                break;
            }
        }
        // Coded after levels - 2, the step to levels - 1 has zero bits.
        int const levels = 1 << nyav2::bit_count(b.tools.bit_depth);
        bool const top_two = colors.size() >= 2 && colors[colors.size() - 2] == levels - 2
                             && colors.back() == levels - 1;
        palette_zero_bit_delta += top_two && !in_cache(levels - 2) && !in_cache(levels - 1) ? 1 : 0;
    }

    void check() const {
        // Every size AVM can code in each tree; the chroma tree only where 4:2:0 and 4:2:2
        // both have a chroma block.
        for (size_t tree = 0; tree < 3; ++tree) {
            for (int size = 0; size < BLOCK_SIZES_ALL; ++size) {
                bool const chroma_only_size =
                    get_plane_block_size(static_cast<BLOCK_SIZE>(size), 1, 0) == BLOCK_INVALID;
                if (tree == 2 && chroma_only_size) {
                    continue;
                }
                same(
                    "blocks of size per tree",
                    1,
                    sizes[tree][static_cast<size_t>(size)] > 0 ? 1 : 0,
                    size
                );
            }
        }
        std::array<std::pair<char const*, int>, 32> const paths{{
            {"use_dip, context 0", dip_contexts[0]},
            {"use_dip, context 1", dip_contexts[1]},
            {"use_dip, context 2", dip_contexts[2]},
            {"dip_transpose", dip_transposed},
            {"use_intrabc, context 0", intrabc_contexts[0]},
            {"use_intrabc, context 1", intrabc_contexts[1]},
            {"use_intrabc, context 2", intrabc_contexts[2]},
            {"palette", palette},
            {"palette color from the cache", palette_from_cache},
            {"palette color repeated in the cache", palette_cache_repeat},
            {"zero-bit palette delta", palette_zero_bit_delta},
            {"segment_id", segment_ids},
            {"segment_id >= 8", extended_segment_ids},
            {"use_gdf", gdf},
            {"cdef_idx", cdef_index},
            {"cdef_idx off a unit corner", cdef_index_off_corner},
            {"ccso_blk", ccso},
            {"delta_qindex", delta_q},
            {"delta_qindex escape", delta_q_escape},
            {"luma dpcm", luma_dpcm},
            {"y_mode_offset", luma_set0_offset},
            {"y_mode_set > 0", luma_later_sets},
            {"fsc_mode", fsc},
            {"mrl_index", mrl},
            {"mrl_sec_index", mrl_sec},
            {"chroma", chroma},
            {"chroma dpcm", chroma_dpcm},
            {"uv_mode_idx", chroma_escape},
            {"explicit CfL", cfl_types[0]},
            {"derived CfL", cfl_types[1]},
            {"multi-hypothesis CfL", cfl_types[2]},
            {"zero CfL alpha", cfl_zero_alpha},
        }};
        for (auto const& [what, count] : paths) {
            if (count == 0) {
                std::println(stderr, "no block reached {}", what);
            }
            CHECK(count > 0);
        }
    }
};

// Compares what AVM decoded with the block's decisions.
void check_decoded(Avm const& avm, Case const& k, int const index, int const max_qindex) {
    IntraBlockSyntax const& b = k.block;
    IntraFrameTools const& t = b.tools;
    MB_MODE_INFO const& m = *avm.current;
    if (b.tree != TreeType::Chroma) {
        if (t.segmentation_enabled) {
            same("segment_id", b.segment_id, m.segment_id, index);
        }
        if (nyav2::gdf_flag_coded(b)) {
            int const size = t.gdf_block_size;
            int const blk =
                ((b.mi_row * 4 / size) * avm.cm().gdf_info.gdf_block_num_w) + (b.mi_col * 4 / size);
            same(
                "use_gdf",
                b.filters.use_gdf ? 1 : 0,
                avm.gdf_flags[static_cast<size_t>(blk)],
                index
            );
        }
        if (nyav2::cdef_index_coded(b)) {
            // AVM stores the index in the block at the unit's corner.
            constexpr int cdef_mask = ~15;
            size_t const corner =
                static_cast<size_t>(((b.mi_row & cdef_mask) * frame_mi) + (b.mi_col & cdef_mask));
            same("cdef_index", *b.filters.cdef_index, avm.grid[corner]->cdef_strength, index);
        }
        if (nyav2::ccso_flags_coded(b)) {
            std::array<int, 3> const theirs{m.ccso_blk_y, m.ccso_blk_u, m.ccso_blk_v};
            for (size_t p = 0; p < 3; ++p) {
                if (t.ccso_planes[p] && (p == 0 || !t.monochrome)) {
                    same("ccso_blk", b.filters.ccso_blk[p] ? 1 : 0, theirs[p], index);
                }
            }
        }
        if (nyav2::delta_qindex_coded(b)) {
            int const expected =
                std::clamp(k.scene.base_qindex + b.filters.delta_qindex, 1, max_qindex);
            same("delta_qindex", expected, avm.xd().current_base_qindex, index);
        }
        same("use_intrabc", 0, m.use_intrabc[PLANE_TYPE_Y], index);
        same("use_dpcm_y", b.luma.dpcm != Dpcm::Off ? 1 : 0, m.use_dpcm_y, index);
        if (b.luma.dpcm != Dpcm::Off) {
            same("dpcm_mode_y", b.luma.dpcm == Dpcm::Horizontal ? 1 : 0, m.dpcm_mode_y, index);
        }
        same("y_mode", static_cast<int>(b.luma.mode), m.mode, index);
        same("angle_delta_y", b.luma.angle_delta, m.angle_delta[PLANE_TYPE_Y], index);
        same("fsc_mode", b.luma.fsc_mode ? 1 : 0, m.fsc_mode[PLANE_TYPE_Y], index);
        same("mrl_index", b.luma.mrl_index, m.mrl_index, index);
        same("mrl_sec_index", b.luma.mrl_sec_index ? 1 : 0, m.multi_line_mrl ? 1 : 0, index);
        same("palette_size", b.palette.size, m.palette_mode_info.palette_size[0], index);
        same("use_dip", b.luma.use_dip ? 1 : 0, m.use_intra_dip, index);
        if (b.luma.use_dip) {
            same(
                "dip_mode",
                ((b.luma.dip_transpose ? 1 : 0) << 4) + b.luma.dip_mode,
                m.intra_dip_mode,
                index
            );
        }
        for (size_t i = 0; std::cmp_less(i, b.palette.size); ++i) {
            same(
                "palette_color",
                b.palette.colors[i],
                m.palette_mode_info.palette_colors[i],
                index
            );
        }
    }
    if (nyav2::codes_chroma(b)) {
        nyav2::ChromaModeSyntax const& chroma = b.chroma;
        same("use_dpcm_uv", chroma.dpcm != Dpcm::Off ? 1 : 0, m.use_dpcm_uv, index);
        same("uv_mode", static_cast<int>(chroma.mode), m.uv_mode, index);
        if (chroma.mode == UvPredictionMode::Cfl) {
            same("cfl_index", static_cast<int>(chroma.cfl_type), m.cfl_idx, index);
            if (chroma.cfl_type == CflType::MultiHypothesis) {
                same("mh_dir", chroma.mh_dir, m.mh_dir, index);
            }
            if (chroma.cfl_type == CflType::Explicit) {
                int const sign_u = chroma.alpha_u == 0
                                       ? CFL_SIGN_ZERO
                                       : (chroma.alpha_u < 0 ? CFL_SIGN_NEG : CFL_SIGN_POS);
                int const sign_v = chroma.alpha_v == 0
                                       ? CFL_SIGN_ZERO
                                       : (chroma.alpha_v < 0 ? CFL_SIGN_NEG : CFL_SIGN_POS);
                same(
                    "cfl_alpha_signs",
                    (sign_u * CFL_SIGNS) + sign_v - 1,
                    m.cfl_alpha_signs,
                    index
                );
                int const idx_u = chroma.alpha_u == 0 ? 0 : std::abs(chroma.alpha_u) - 1;
                int const idx_v = chroma.alpha_v == 0 ? 0 : std::abs(chroma.alpha_v) - 1;
                same(
                    "cfl_alpha_idx",
                    (idx_u << CFL_ALPHABET_SIZE_LOG2) + idx_v,
                    m.cfl_alpha_idx,
                    index
                );
            }
        }
    }
}

bool same_contexts(FrameContext const& ours, FRAME_CONTEXT const& theirs, int const index) {
    if (std::memcmp(&ours, &theirs, sizeof(FrameContext)) == 0) {
        return true;
    }
    static int printed = 0;
    if (printed++ < 10) {
        auto const* a = reinterpret_cast<uint8_t const*>(&ours);
        auto const* b = reinterpret_cast<uint8_t const*>(&theirs);
        size_t offset = 0;
        while (a[offset] == b[offset]) {
            ++offset;
        }
        std::println(stderr, "adapted CDFs differ after block {} at byte {}", index, offset);
    }
    CHECK(false);
    return false;
}

// One frame: random tools, a run of random blocks written into one stream with our writer,
// then decoded block by block with AVM's av2_read_mode_info.
void check_frame(Rng& rng, Avm& avm, Coverage& coverage, int const frame) {
    IntraFrameTools const tools = random_tools(rng);
    int const max_qindex = tools.bit_depth == nyav2::BitDepth::Eight ? MAXQ_8_BITS : MAXQ_10_BITS;
    FrameContext fc;
    nyav2::init_default(fc, below(rng, nyav2::max_base_qindex + 1), coin(rng));
    avm.set_frame(tools, fc);

    int const blocks = 64;
    std::vector<Case> cases;
    std::vector<FrameContext> after;
    RangeEncoder encoder;
    for (int i = 0; i < blocks; ++i) {
        Case k = random_case(rng, tools);
        k.scene.base_qindex = 1 + below(rng, max_qindex);
        nyav2::write_intra_frame_mode_info(encoder, fc, k.block);
        encoder.encode_bypass(static_cast<uint32_t>(k.sentinel), sentinel_bits);
        cases.push_back(k);
        after.push_back(fc);
    }
    std::vector<uint8_t> const bytes = encoder.finish();

    avm_reader reader{};
    CHECK(avm_reader_init(&reader, bytes.data(), bytes.size()) == 0);
    reader.allow_update_cdf = 1;
    for (int i = 0; i < blocks; ++i) {
        Case const& k = cases[static_cast<size_t>(i)];
        avm.set_block(k);
        av2_read_mode_info(avm.pbi, avm.dcb, &reader, 1, 1);
        int const where = (frame * blocks) + i;
        check_decoded(avm, k, where, max_qindex);
        coverage.count(k.block);
        same("sentinel", k.sentinel, avm_read_literal(&reader, sentinel_bits, ACCT_INFO()), where);
        if (!same_contexts(after[static_cast<size_t>(i)], *avm.fc, where)) {
            break;
        }
    }
}

} // namespace

int main() {
    // The range decoder runs through an rtcd pointer; pin it to the C kernel.
    setenv("AVM_SIMD_CAPS", "0", 1);
    avm_dsp_rtcd();

    check_tables();
    check_joint_modes();
    check_mode_lists();
    check_neg_interleave();
    check_cfl_allowed();

    Rng rng(20261209);
    Avm avm;
    Coverage coverage;
    for (int frame = 0; frame < 400; ++frame) {
        check_frame(rng, avm, coverage, frame);
    }
    coverage.check();
    return check_result();
}
