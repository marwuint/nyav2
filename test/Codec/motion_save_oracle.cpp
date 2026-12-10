#include "Codec/block_geometry.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/reference_manager.hpp"
#include "Common/block_size.hpp"
#include "Common/inter_mode.hpp"
#include "Common/mv.hpp"
#include "Common/order_hint.hpp"
#include "Inter/motion_field.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/mv.h"
#include "av2/common/mvref_common.h"
}

// The motion field an inter frame saves (spec 7.22) against AVM's av2_copy_frame_mvs. Each scene
// is a frame of random partitions down to 4x4, with intra blocks, single references and pairs
// (one reference named twice among them) and vectors on both sides of REFMVS_LIMIT. AVM saves
// the blocks one by one in decode order; `save_block_motion` reads the finished frame. Blocks
// below 8x8 share an 8x8 position, so the field must keep the last of them in decode order.
namespace {

using namespace nyav2;

constexpr int refmvs_limit = (1 << 11) - 1; // REFMVS_LIMIT

class Rng {
  public:
    explicit Rng(uint64_t const seed)
        : gen_(seed) {}

    int uniform(int const lo, int const hi) {
        return std::uniform_int_distribution<int>(lo, hi)(gen_);
    }

    bool chance(int const percent) {
        return uniform(0, 99) < percent;
    }

  private:
    std::mt19937_64 gen_;
};

struct Coverage {
    int scenes = 0;
    int shared_positions = 0; // 8x8 positions whose blocks save different motion
    int pairs = 0;
    int same_pairs = 0;
    int switched = 0;
    int over_limit = 0;
    int intra = 0;
};

Coverage coverage;

// The block size of `w4` by `h4` 4x4 units, Invalid if AV2 has none.
BlockSize size_of(int const w4, int const h4) {
    for (int i = 0; i <= static_cast<int>(BlockSize::Block64x8); ++i) {
        auto const size = static_cast<BlockSize>(i);
        if (block_width_mi(size) == w4 && block_height_mi(size) == h4) {
            return size;
        }
    }
    return BlockSize::Invalid;
}

struct Block {
    BlockRect rect;
    bool is_inter = false;
    std::array<int8_t, 2> refs{no_ref_frame, no_ref_frame};
    std::array<Mv, 2> mvs{};
};

struct Scene {
    int mi_rows = 0;
    int mi_cols = 0;
    uint32_t order_hint = 0;
    std::array<int32_t, refs_per_frame> ref_hints{};
    std::vector<Block> blocks; // decode order
};

int component(Rng& rng) {
    if (rng.chance(5)) {
        ++coverage.over_limit;
        int const v = rng.uniform(refmvs_limit + 1, 4 * refmvs_limit);
        return rng.chance(50) ? v : -v;
    }
    return rng.uniform(-300, 300);
}

Block random_block(Rng& rng, BlockRect const rect) {
    Block block{.rect = rect};
    if (rng.chance(20)) {
        ++coverage.intra;
        return block;
    }
    block.is_inter = true;
    block.refs[0] = static_cast<int8_t>(rng.uniform(0, refs_per_frame - 1));
    if (rng.chance(50)) {
        ++coverage.pairs;
        block.refs[1] = rng.chance(15) ? block.refs[0]
                                       : static_cast<int8_t>(rng.uniform(0, refs_per_frame - 1));
        coverage.same_pairs += block.refs[1] == block.refs[0] ? 1 : 0;
    }
    for (size_t list = 0; list < 2; ++list) {
        if (block.refs[list] != no_ref_frame) {
            block.mvs[list] = {.row = component(rng), .col = component(rng)};
        }
    }
    return block;
}

// A random partition of the w4 x h4 area at (r, c), its leaves in decode order. Leaves whose
// top left lies outside the frame are not coded.
void partition(Rng& rng, Scene& sc, int const r, int const c, int const w4, int const h4) {
    if (r >= sc.mi_rows || c >= sc.mi_cols) {
        return;
    }
    BlockSize const size = size_of(w4, h4);
    bool const can_split = w4 > 1 || h4 > 1;
    if (size != BlockSize::Invalid && (!can_split || rng.chance(w4 * h4 <= 4 ? 45 : 20))) {
        sc.blocks.push_back(random_block(rng, {.mi_row = r, .mi_col = c, .size = size}));
        return;
    }
    int const kind = rng.uniform(0, 3);
    if ((kind == 0 && w4 > 1 && h4 > 1) || (w4 > 1 && h4 > 1 && w4 == h4 && kind == 3)) {
        for (int i = 0; i < 4; ++i) {
            partition(rng, sc, r + ((i / 2) * (h4 / 2)), c + ((i % 2) * (w4 / 2)), w4 / 2, h4 / 2);
        }
    } else if ((kind == 1 || w4 == 1) && h4 > 1) {
        partition(rng, sc, r, c, w4, h4 / 2);
        partition(rng, sc, r + (h4 / 2), c, w4, h4 / 2);
    } else {
        partition(rng, sc, r, c, w4 / 2, h4);
        partition(rng, sc, r, c + (w4 / 2), w4 / 2, h4);
    }
}

Scene make_scene(Rng& rng) {
    Scene sc;
    sc.mi_rows = 2 * rng.uniform(1, 24);
    sc.mi_cols = 2 * rng.uniform(1, 24);
    sc.order_hint = static_cast<uint32_t>(rng.uniform(20, 100));
    for (auto& hint : sc.ref_hints) {
        hint = static_cast<int32_t>(sc.order_hint) + rng.uniform(-16, 16);
    }
    for (int r = 0; r < sc.mi_rows; r += 16) {
        for (int c = 0; c < sc.mi_cols; c += 16) {
            partition(rng, sc, r, c, 16, 16);
        }
    }
    return sc;
}

SavedMotionField ours(Scene const& sc) {
    ModeInfoGrid grid(sc.mi_rows, sc.mi_cols);
    for (Block const& block : sc.blocks) {
        BlockModeInfo& info = grid.place(PlaneGroup::Luma, block.rect);
        info.is_inter = block.is_inter;
        info.ref_frame =
            block.is_inter ? block.refs : std::array<int8_t, 2>{intra_frame, no_ref_frame};
        info.mv = block.mvs;
    }
    FrameSetup frame;
    frame.order_hint = sc.order_hint;
    frame.derived.num_total_refs = refs_per_frame;
    frame.derived.order_hints = sc.ref_hints;
    SavedMotionField field;
    field.width8 = sc.mi_cols / 2;
    field.height8 = sc.mi_rows / 2;
    field.mvs.assign(static_cast<size_t>(field.width8) * static_cast<size_t>(field.height8), {});
    save_block_motion(grid, frame, field);
    return field;
}

std::vector<MV_REF> theirs(Scene const& sc) {
    auto cm = std::make_unique<AV2_COMMON>();
    auto xd = std::make_unique<MACROBLOCKD>();
    std::array<RefCntBuffer, refs_per_frame + 1> buffers{};
    std::array<WarpedMotionParams, REF_FRAMES + 1> global{};
    global.fill(::default_warp_params);
    xd->tree_type = SHARED_PART;
    xd->global_motion = global.data();
    xd->cur_frame_force_integer_mv = 0;
    cm->mi_params.mi_rows = sc.mi_rows;
    cm->mi_params.mi_cols = sc.mi_cols;
    cm->seq_params.order_hint_info.order_hint_bits_minus_1 = 6;
    cm->seq_params.enable_tip = 0;
    cm->features.tip_frame_mode = 0;
    RefCntBuffer& cur = buffers[refs_per_frame];
    cur.display_order_hint = sc.order_hint;
    cur.order_hint = sc.order_hint;
    std::vector<MV_REF> mvs(
        static_cast<size_t>((sc.mi_rows + 1) >> 1) * static_cast<size_t>((sc.mi_cols + 1) >> 1)
    );
    cur.mvs = mvs.data();
    cm->cur_frame = &cur;
    for (int i = 0; i < refs_per_frame; ++i) {
        auto const hint = static_cast<unsigned int>(sc.ref_hints[static_cast<size_t>(i)]);
        buffers[static_cast<size_t>(i)].display_order_hint = hint;
        buffers[static_cast<size_t>(i)].order_hint = hint;
        cm->ref_frame_map[i] = &buffers[static_cast<size_t>(i)];
        cm->remapped_ref_idx[i] = i;
    }
    cm->ref_frames_info.num_total_refs = refs_per_frame;
    for (Block const& block : sc.blocks) {
        MB_MODE_INFO mi{};
        mi.motion_mode = SIMPLE_TRANSLATION;
        mi.interinter_comp.type = COMPOUND_AVERAGE;
        mi.ref_frame[0] = block.is_inter ? block.refs[0] : INTRA_FRAME;
        mi.ref_frame[1] = block.is_inter ? block.refs[1] : NONE_FRAME;
        for (size_t list = 0; list < 2; ++list) {
            mi.mv[list].as_mv.row = static_cast<int16_t>(block.mvs[list].row);
            mi.mv[list].as_mv.col = static_cast<int16_t>(block.mvs[list].col);
        }
        int const w4 = std::min(block.rect.width_mi(), sc.mi_cols - block.rect.mi_col);
        int const h4 = std::min(block.rect.height_mi(), sc.mi_rows - block.rect.mi_row);
        av2_copy_frame_mvs(cm.get(), xd.get(), &mi, block.rect.mi_row, block.rect.mi_col, w4, h4);
    }
    return mvs;
}

// Positions where the blocks that save them disagree, and pairs the process reorders.
void note(Scene const& sc, std::vector<MV_REF> const& avm) {
    ++coverage.scenes;
    int const width8 = sc.mi_cols / 2;
    std::vector<int> first(avm.size(), -1);
    std::vector<bool> differs(avm.size(), false);
    for (size_t b = 0; b < sc.blocks.size(); ++b) {
        Block const& block = sc.blocks[b];
        for (int r = block.rect.mi_row; r < block.rect.mi_row + block.rect.height_mi(); ++r) {
            for (int c = block.rect.mi_col; c < block.rect.mi_col + block.rect.width_mi(); ++c) {
                if (r >= sc.mi_rows || c >= sc.mi_cols) {
                    continue;
                }
                auto const p = (static_cast<size_t>(r / 2) * static_cast<size_t>(width8))
                               + static_cast<size_t>(c / 2);
                if (first[p] < 0) {
                    first[p] = static_cast<int>(b);
                } else {
                    Block const& other = sc.blocks[static_cast<size_t>(first[p])];
                    differs[p] = differs[p] || other.refs != block.refs
                                 || other.mvs[0] != block.mvs[0] || other.mvs[1] != block.mvs[1];
                }
            }
        }
    }
    for (size_t p = 0; p < avm.size(); ++p) {
        coverage.shared_positions += differs[p] ? 1 : 0;
        Block const& block = sc.blocks[static_cast<size_t>(first[p])];
        coverage.switched +=
            block.is_inter && block.refs[1] != no_ref_frame && avm[p].ref_frame[0] == block.refs[1]
                    && avm[p].ref_frame[1] == block.refs[0] && block.refs[0] != block.refs[1]
                ? 1
                : 0;
    }
}

void run_scene(Rng& rng) {
    Scene const sc = make_scene(rng);
    SavedMotionField const field = ours(sc);
    std::vector<MV_REF> const avm = theirs(sc);
    note(sc, avm);
    for (int y8 = 0; y8 < field.height8; ++y8) {
        for (int x8 = 0; x8 < field.width8; ++x8) {
            SavedMv const& saved = field.at(y8, x8);
            MV_REF const& ref =
                avm[(static_cast<size_t>(y8) * static_cast<size_t>(field.width8))
                    + static_cast<size_t>(x8)];
            for (size_t list = 0; list < 2; ++list) {
                int const avm_ref =
                    ref.ref_frame[list] == NONE_FRAME ? no_ref_frame : ref.ref_frame[list];
                bool const same = static_cast<int>(saved.ref_frame[list]) == avm_ref
                                  && saved.mv[list].row == ref.mv[list].as_mv.row
                                  && saved.mv[list].col == ref.mv[list].as_mv.col;
                CHECK(same);
                if (!same) {
                    std::println(
                        stderr,
                        "scene {} position ({}, {}) list {}: ours ref {} mv ({}, {}), AVM ref {} "
                        "mv ({}, {})",
                        coverage.scenes,
                        y8,
                        x8,
                        list,
                        static_cast<int>(saved.ref_frame[list]),
                        saved.mv[list].row,
                        saved.mv[list].col,
                        avm_ref,
                        ref.mv[list].as_mv.row,
                        ref.mv[list].as_mv.col
                    );
                    return;
                }
            }
        }
    }
}

void report() {
    Coverage const& c = coverage;
    std::println(
        "scenes {} shared-positions {} pairs {} same-pairs {} switched {} over-limit {} intra {}",
        c.scenes,
        c.shared_positions,
        c.pairs,
        c.same_pairs,
        c.switched,
        c.over_limit,
        c.intra
    );
    CHECK(c.shared_positions > 0 && c.pairs > 0 && c.same_pairs > 0);
    CHECK(c.switched > 0 && c.over_limit > 0 && c.intra > 0);
}

} // namespace

int main(int const argc, char** const argv) {
    // An optional first argument sets the number of scenes, for a longer run.
    int const scenes = argc > 1 ? std::atoi(argv[1]) : 2000;
    Rng rng(0x5a7e'd0e5);
    for (int i = 0; i < scenes; ++i) {
        run_scene(rng);
    }
    report();
    return check_result();
}
