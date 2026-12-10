#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Inter/motion_field.hpp"
#include "Inter/mv_prediction.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/mv.h"
#include "av2/common/mvref_common.h"
#include "av2/common/pred_common.h"
#include "av2/common/tip.h"
}

// Motion field estimation (spec 7.9) against AVM's av2_setup_motion_field. Each scene is a
// random current frame with up to seven references, each with a random saved motion field and
// a random list of its own references; both sides get the same data and the projected motion
// field, the trajectories and the TIP pair are compared.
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

int avm_ref(RefFrame const ref) {
    return ref == RefFrame::None ? NONE_FRAME : static_cast<int>(ref);
}

// ---------------------------------------------------------------------------------------------
// Coverage

struct Coverage {
    int scenes = 0;
    int projected = 0;
    int early = 0;
    int tip = 0;
    int past_side = 0;
    int future_side = 0;
    int stack_records = 0;
    int overlay = 0;
    int restricted_refs = 0;
    int saved_restricted = 0;
    int type_ineligible = 0;
    int size_ineligible = 0;
    int distance_skips = 0;
    int bru_skips = 0;
    int reduced_cut = 0;
    int start_extensions = 0;
    int end_extensions = 0;
    int gap_fills = 0;
    int position_rejects = 0;
    int target_replacements = 0;
    int switch_frames = 0;
    int traj_scenes = 0;
    int max_projections = 0;
    std::array<int, 3> sb_sizes{};
    std::array<int, 2> steps{};
    int valid_samples = 0;
    int traj_samples = 0;
    int distance_31 = 0;
    int distance_32 = 0;
    int mv_limit = 0;
    int zero_mv = 0;
};

Coverage coverage;

// ---------------------------------------------------------------------------------------------
// Scene: the inputs of 7.9 as the spec side sees them, plus what AVM needs besides.

struct Scene {
    MvPredFrame frame;
    MotionFieldParams params;
    std::array<SavedMotionField, refs_per_frame> saved{};
    std::array<bool, refs_per_frame> restricted{};
    std::array<bool, refs_per_frame> key_frame{}; // an intra kind is a key frame, else intra only
    int cur_hint = 0;
    bool focus = false;
};

BlockSize sb_of(int const choice) {
    constexpr std::array sizes{
        BlockSize::Block64x64,
        BlockSize::Block128x128,
        BlockSize::Block256x256
    };
    return sizes[static_cast<size_t>(choice)];
}

// Distinct order hints near `cur`; `spread` is the largest distance.
std::vector<int> pick_hints(Rng& rng, int const cur, int const spread, int const count) {
    std::set<int> used;
    if (rng.chance(12)) {
        used.insert(cur);
    }
    if (rng.chance(20)) {
        // The edges of MAX_FRAME_DISTANCE.
        for (int const edge : {31, 32}) {
            if (static_cast<int>(used.size()) < count) {
                used.insert(rng.chance(50) ? cur - edge : cur + edge);
            }
        }
    }
    while (static_cast<int>(used.size()) < count) {
        used.insert(std::max(0, cur + rng.uniform(-spread, spread)));
    }
    std::vector<int> hints(used.begin(), used.end());
    for (size_t i = hints.size(); i > 1; --i) {
        std::swap(
            hints[i - 1],
            hints[static_cast<size_t>(rng.uniform(0, static_cast<int>(i) - 1))]
        );
    }
    hints.resize(static_cast<size_t>(count));
    return hints;
}

int random_component(Rng& rng) {
    int const kind = rng.uniform(0, 99);
    if (kind < 55) {
        return rng.uniform(-96, 96);
    }
    if (kind < 85) {
        return rng.uniform(-700, 700);
    }
    if (kind < 93) {
        return rng.uniform(-2047, 2047);
    }
    if (kind < 97) {
        return rng.chance(50) ? 2047 : -2047;
    }
    return 0;
}

// The spec's 7.8 on the references of a scene.
void derive_ref_lists(Scene& sc) {
    MvPredFrame& f = sc.frame;
    f.num_past_refs = 0;
    f.num_future_refs = 0;
    int closest_past = -1;
    int closest_future = -1;
    for (int i = 0; i < sc.params.num_total_refs; ++i) {
        int const hint = f.order_hints[static_cast<size_t>(i)];
        if (hint == restricted_order_hint) {
            continue;
        }
        int const dist = relative_dist(sc.cur_hint, hint);
        if (dist > 0) {
            ++f.num_past_refs;
            if (closest_past < 0
                || dist < relative_dist(
                       sc.cur_hint,
                       f.order_hints[static_cast<size_t>(closest_past)]
                   )) {
                closest_past = i;
            }
        } else if (dist < 0) {
            ++f.num_future_refs;
            if (closest_future < 0 || hint < f.order_hints[static_cast<size_t>(closest_future)]) {
                closest_future = i;
            }
        }
    }
    f.closest_past = closest_past < 0 ? RefFrame::None : inter_ref(closest_past);
    f.closest_future = closest_future < 0 ? RefFrame::None : inter_ref(closest_future);
    f.orig_closest_past = f.closest_past;
    f.orig_closest_future = f.closest_future;
}

SavedMv random_saved_mv(Rng& rng, int const refs, Mv const base, bool const coherent) {
    SavedMv out;
    if (refs == 0 || rng.chance(15)) {
        return out;
    }
    auto const make = [&]() {
        Mv mv = base;
        if (!coherent || rng.chance(20)) {
            mv = {.row = random_component(rng), .col = random_component(rng)};
        } else {
            mv.row = std::clamp(mv.row + rng.uniform(-24, 24), -2047, 2047);
            mv.col = std::clamp(mv.col + rng.uniform(-24, 24), -2047, 2047);
        }
        return mv;
    };
    auto const compress = [](Mv const mv) {
        return Mv{.row = compress_mv_component(mv.row), .col = compress_mv_component(mv.col)};
    };
    out.ref_frame[0] = inter_ref(rng.uniform(0, refs - 1));
    out.mv[0] = compress(make());
    if (rng.chance(45)) {
        out.ref_frame[1] = out.ref_frame[0];
        out.mv[1] = out.mv[0];
    } else if (rng.chance(75)) {
        out.ref_frame[1] = inter_ref(rng.uniform(0, refs - 1));
        out.mv[1] = compress(make());
    }
    return out;
}

// The hints a saved frame lists as its references.
std::vector<int> saved_hints(Rng& rng, Scene const& sc, int const own, int const count) {
    std::set<int> used;
    if (rng.chance(8)) {
        used.insert(own);
    }
    if (rng.chance(10)) {
        used.insert(std::max(0, own + (rng.chance(50) ? 31 : -32)));
    }
    std::vector<int> pool;
    for (int i = 0; i < sc.params.num_total_refs; ++i) {
        int const hint = sc.frame.order_hints[static_cast<size_t>(i)];
        if (hint != restricted_order_hint && hint != own) {
            pool.push_back(hint);
        }
    }
    int const spread = rng.chance(80) ? 12 : 45;
    int tries = 0;
    while (static_cast<int>(used.size()) < count && tries++ < 200) {
        int hint = 0;
        if (!pool.empty() && rng.chance(55)) {
            hint = pool[static_cast<size_t>(rng.uniform(0, static_cast<int>(pool.size()) - 1))];
        } else {
            hint = std::max(0, own + rng.uniform(-spread, spread));
        }
        if (hint != sc.cur_hint) {
            used.insert(hint);
        }
    }
    std::vector<int> hints(used.begin(), used.end());
    for (size_t i = hints.size(); i > 1; --i) {
        std::swap(
            hints[i - 1],
            hints[static_cast<size_t>(rng.uniform(0, static_cast<int>(i) - 1))]
        );
    }
    hints.resize(std::min(hints.size(), static_cast<size_t>(count)));
    return hints;
}

// `focus` makes a dense, coherent field of moderate vectors, so that trajectories cross the
// processing units of the frame.
void fill_saved_field(
    Rng& rng,
    SavedMotionField& saved,
    int const w8,
    int const h8,
    bool const focus
) {
    saved.width8 = w8;
    saved.height8 = h8;
    saved.mvs.assign(static_cast<size_t>(w8) * static_cast<size_t>(h8), SavedMv{});
    if (saved.num_total_refs == 0) {
        return;
    }
    Mv const base = focus ? Mv{.row = rng.uniform(-300, 300), .col = rng.uniform(-300, 300)}
                          : Mv{.row = random_component(rng), .col = random_component(rng)};
    bool const coherent = focus || rng.chance(60);
    int const density = !focus && rng.chance(20) ? 40 : 100;
    int const refs = saved.num_total_refs;
    for (auto& entry : saved.mvs) {
        if (rng.chance(density)) {
            entry = random_saved_mv(rng, refs, base, coherent);
        }
    }
}

void make_saved(Rng& rng, Scene& sc, int const index) {
    SavedMotionField& saved = sc.saved[static_cast<size_t>(index)];
    int const hint = sc.frame.order_hints[static_cast<size_t>(index)];
    if (hint == restricted_order_hint) {
        saved.kind = SavedFrameKind::Intra;
        saved.order_hint = restricted_order_hint;
        return;
    }
    saved.order_hint = hint;
    int const kind = rng.uniform(0, 99);
    saved.kind = kind < 76   ? SavedFrameKind::Inter
                 : kind < 84 ? SavedFrameKind::Switch
                             : SavedFrameKind::Intra;
    sc.key_frame[static_cast<size_t>(index)] = rng.chance(50);
    bool const same_size = rng.chance(90);
    saved.frame_width = sc.params.frame_width;
    saved.frame_height = sc.params.frame_height;
    if (!same_size) {
        int const which = rng.uniform(0, 2);
        int const delta = 8 * rng.uniform(1, 24);
        int& side = which == 1 ? saved.frame_height : saved.frame_width;
        side = side - delta >= 8 && rng.chance(50) ? side - delta : side + delta;
        if (which == 2) {
            saved.frame_height += 8;
        }
    }
    int const sw8 = (saved.frame_width + 7) >> 3;
    int const sh8 = (saved.frame_height + 7) >> 3;
    if (saved.kind == SavedFrameKind::Intra) {
        saved.num_total_refs = 0;
        fill_saved_field(rng, saved, sw8, sh8, sc.focus);
        return;
    }
    int const valid = rng.uniform(1, 7);
    int const restricted = rng.chance(25) ? rng.uniform(1, 7 - valid + 1) - 1 : 0;
    std::vector<int> const hints = saved_hints(rng, sc, hint, valid);
    saved.num_total_refs = static_cast<int>(hints.size()) + restricted;
    saved.saved_order_hints.fill(restricted_order_hint);
    for (size_t i = 0; i < hints.size(); ++i) {
        saved.saved_order_hints[i] = hints[i];
    }
    fill_saved_field(rng, saved, sw8, sh8, sc.focus);
}

int pick_width(Rng& rng, int const kind) {
    if (kind >= 100) {
        return rng.uniform(30, 70);
    }
    if (kind < 25) {
        return rng.uniform(1, 10);
    }
    return kind < 75 ? rng.uniform(11, 40) : rng.uniform(41, 90);
}

int pick_height(Rng& rng, int const kind) {
    if (kind >= 100) {
        return rng.uniform(8, 20);
    }
    if (kind < 25) {
        return rng.uniform(1, 10);
    }
    return kind < 80 ? rng.uniform(11, 30) : rng.uniform(31, 56);
}

Scene make_scene(Rng& rng) {
    Scene sc;
    int const sb = rng.uniform(0, 2);
    sc.frame.sb_size = sb_of(sb);
    sc.focus = rng.chance(25);
    int const kind = sc.focus ? 100 : rng.uniform(0, 99);
    int const w8 = pick_width(rng, kind);
    int const h8 = pick_height(rng, kind);
    sc.frame.mi_cols = w8 * 2;
    sc.frame.mi_rows = h8 * 2;
    sc.params.frame_width = sc.frame.mi_cols * 4 - rng.uniform(0, 7);
    sc.params.frame_height = sc.frame.mi_rows * 4 - rng.uniform(0, 7);
    int const valid = rng.chance(4) ? rng.uniform(0, 1) : rng.uniform(2, 7);
    int const restricted = valid < 7 && rng.chance(18) ? rng.uniform(1, 7 - valid) : 0;
    sc.params.num_total_refs = valid + restricted;
    sc.cur_hint = 300 + rng.uniform(0, 100);
    int const spread = rng.chance(60) ? 8 : rng.chance(70) ? 24 : 80;
    std::vector<int> const hints = pick_hints(rng, sc.cur_hint, std::max(spread, valid), valid);
    for (size_t i = 0; i < static_cast<size_t>(sc.params.num_total_refs); ++i) {
        sc.frame.order_hints[i] = i < hints.size() ? hints[i] : restricted_order_hint;
    }
    sc.frame.order_hint = sc.cur_hint;
    sc.frame.enable_mv_traj = sc.focus || rng.chance(65);
    sc.params.proj_step = rng.chance(50) ? 2 : 1;
    sc.params.enable_tip = rng.chance(65);
    sc.params.reduced_ref_frame_mvs_mode = rng.chance(15);
    if (sc.params.num_total_refs > 0 && rng.chance(18)) {
        sc.params.bru_ref = inter_ref(rng.uniform(0, sc.params.num_total_refs - 1));
    }
    derive_ref_lists(sc);
    for (int i = 0; i < sc.params.num_total_refs; ++i) {
        sc.restricted[static_cast<size_t>(i)] =
            sc.frame.order_hints[static_cast<size_t>(i)] == restricted_order_hint;
        make_saved(rng, sc, i);
    }
    return sc;
}

// ---------------------------------------------------------------------------------------------
// The AVM side

struct AvmFrame {
    std::unique_ptr<AV2_COMMON> cm = std::make_unique<AV2_COMMON>();
    std::array<RefCntBuffer, refs_per_frame + 1> buffers{};
    std::array<std::vector<MV_REF>, refs_per_frame> mvs;
    std::vector<TPL_MV_REF> tpl;
    std::vector<TPL_MV_REF*> tpl_rows;
    std::array<std::vector<int_mv>, refs_per_frame> id_offset;
    std::array<std::vector<int_mv*>, refs_per_frame> id_offset_rows;
    std::array<std::array<std::vector<int_mv>, refs_per_frame>, 3> blk_id;
    std::array<std::array<std::vector<int_mv*>, refs_per_frame>, 3> blk_id_rows;
};

FRAME_TYPE avm_frame_type(Scene const& sc, int const index) {
    switch (sc.saved[static_cast<size_t>(index)].kind) {
    case SavedFrameKind::Inter:
        return INTER_FRAME;
    case SavedFrameKind::Switch:
        return S_FRAME;
    case SavedFrameKind::Intra:
        return sc.key_frame[static_cast<size_t>(index)] ? KEY_FRAME : INTRA_ONLY_FRAME;
    }
    return INTER_FRAME;
}

void set_avm_buffer(Scene const& sc, AvmFrame& avm, int const index) {
    auto const i = static_cast<size_t>(index);
    SavedMotionField const& saved = sc.saved[i];
    RefCntBuffer& buf = avm.buffers[i];
    buf.is_restricted = sc.restricted[i] ? 1 : 0;
    // AVM marks a restricted reference with a display order hint far in the future.
    auto const hint =
        static_cast<unsigned int>(sc.restricted[i] ? REF_RESTRICTED_DOH : saved.order_hint);
    buf.display_order_hint = hint;
    buf.order_hint = hint;
    buf.frame_type = avm_frame_type(sc, index);
    buf.width = saved.frame_width;
    buf.height = saved.frame_height;
    int const mi_cols = sc.restricted[i] ? sc.frame.mi_cols : 2 * ((saved.frame_width + 7) >> 3);
    int const mi_rows = sc.restricted[i] ? sc.frame.mi_rows : 2 * ((saved.frame_height + 7) >> 3);
    if (sc.restricted[i]) {
        buf.width = sc.params.frame_width;
        buf.height = sc.params.frame_height;
    }
    buf.mi_cols = mi_cols;
    buf.mi_rows = mi_rows;
    // The decoder saves its references into the buffer (av2_setup_frame_buf_refs): a restricted
    // reference or a missing one is -1 with the restricted status set.
    for (int k = 0; k < INTER_REFS_PER_FRAME; ++k) {
        bool const used =
            !sc.restricted[i] && k < saved.num_total_refs
            && saved.saved_order_hints[static_cast<size_t>(k)] != restricted_order_hint;
        buf.ref_display_order_hint[k] = used ? saved.saved_order_hints[static_cast<size_t>(k)] : -1;
        buf.ref_order_hints[k] = buf.ref_display_order_hint[k];
        buf.refs_restricted_status[k] = used ? 0 : 1;
    }
    // The saved vectors, as av2_copy_frame_mvs keeps them, in ensure_mv_buffer's grid.
    auto& mvs = avm.mvs[i];
    size_t const size =
        static_cast<size_t>((mi_rows + 1) >> 1) * static_cast<size_t>((mi_cols + 1) >> 1);
    mvs.assign(size, MV_REF{});
    for (auto& entry : mvs) {
        entry.ref_frame[0] = NONE_FRAME;
        entry.ref_frame[1] = NONE_FRAME;
    }
    for (size_t p = 0; p < saved.mvs.size() && p < size; ++p) {
        for (size_t list = 0; list < 2; ++list) {
            mvs[p].ref_frame[list] =
                static_cast<MV_REFERENCE_FRAME>(avm_ref(saved.mvs[p].ref_frame[list]));
            mvs[p].mv[list].as_int = 0;
            mvs[p].mv[list].as_mv.row = saved.mvs[p].mv[list].row;
            mvs[p].mv[list].as_mv.col = saved.mvs[p].mv[list].col;
        }
    }
    buf.mvs = mvs.data();
}

// The allocations of ensure_mv_buffer: tpl_mvs, id_offset_map and blk_id_map, each with a
// pointer per row.
void allocate_avm_maps(Scene const& sc, AvmFrame& avm) {
    AV2_COMMON& cm = *avm.cm;
    size_t const rows = static_cast<size_t>((sc.frame.mi_rows + 1) >> 1);
    size_t const cols = static_cast<size_t>((sc.frame.mi_cols + 1) >> 1);
    avm.tpl.assign(rows * cols, TPL_MV_REF{});
    avm.tpl_rows.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        avm.tpl_rows[r] = avm.tpl.data() + (r * cols);
    }
    cm.tpl_mvs = avm.tpl.data();
    cm.tpl_mvs_rows = avm.tpl_rows.data();
    for (size_t rf = 0; rf < refs_per_frame; ++rf) {
        avm.id_offset[rf].assign(rows * cols, int_mv{});
        avm.id_offset_rows[rf].resize(rows);
        for (size_t r = 0; r < rows; ++r) {
            avm.id_offset_rows[rf][r] = avm.id_offset[rf].data() + (r * cols);
        }
        cm.id_offset_map[rf] = avm.id_offset[rf].data();
        cm.id_offset_map_rows[rf] = avm.id_offset_rows[rf].data();
        for (size_t k = 0; k < 3; ++k) {
            avm.blk_id[k][rf].assign(rows * cols, int_mv{});
            avm.blk_id_rows[k][rf].resize(rows);
            for (size_t r = 0; r < rows; ++r) {
                avm.blk_id_rows[k][rf][r] = avm.blk_id[k][rf].data() + (r * cols);
            }
            cm.blk_id_map[k][rf] = avm.blk_id[k][rf].data();
            cm.blk_id_map_rows[k][rf] = avm.blk_id_rows[k][rf].data();
        }
    }
}

BLOCK_SIZE avm_sb(BlockSize const size) {
    switch (size) {
    case BlockSize::Block64x64:
        return BLOCK_64X64;
    case BlockSize::Block128x128:
        return BLOCK_128X128;
    default:
        return BLOCK_256X256;
    }
}

void setup_avm_frame(Scene const& sc, AvmFrame& avm) {
    AV2_COMMON& cm = *avm.cm;
    cm.mi_params.mi_rows = sc.frame.mi_rows;
    cm.mi_params.mi_cols = sc.frame.mi_cols;
    cm.width = sc.params.frame_width;
    cm.height = sc.params.frame_height;
    cm.sb_size = avm_sb(sc.frame.sb_size);
    cm.seq_params.sb_size = cm.sb_size;
    cm.seq_params.mib_size_log2 = block_width_mi_log2(sc.frame.sb_size);
    cm.mib_size_log2 = cm.seq_params.mib_size_log2;
    cm.seq_params.order_hint_info.order_hint_bits_minus_1 = 6;
    cm.seq_params.order_hint_info.reduced_ref_frame_mvs_mode =
        sc.params.reduced_ref_frame_mvs_mode ? 1 : 0;
    cm.seq_params.enable_tip = sc.params.enable_tip ? 1 : 0;
    cm.seq_params.enable_mv_traj = sc.frame.enable_mv_traj ? 1 : 0;
    cm.tmvp_sample_step = sc.params.proj_step;
    cm.tmvp_sample_stepl2 = sc.params.proj_step == 2 ? 1 : 0;
    cm.bru.enabled = sc.params.bru_ref != RefFrame::None ? 1 : 0;
    cm.bru.update_ref_idx = avm_ref(sc.params.bru_ref);
    cm.tip_ref.ref_frame[0] = NONE_FRAME;
    cm.tip_ref.ref_frame[1] = NONE_FRAME;
    RefCntBuffer& cur = avm.buffers[refs_per_frame];
    cur.display_order_hint = static_cast<unsigned int>(sc.cur_hint);
    cur.order_hint = cur.display_order_hint;
    cm.cur_frame = &cur;
    cm.current_frame.order_hint = cur.order_hint;
    int const total = sc.params.num_total_refs;
    int valid = 0;
    std::array<RefScoreData, REF_FRAMES> scores{};
    for (int i = 0; i < total; ++i) {
        set_avm_buffer(sc, avm, i);
        cm.ref_frame_map[i] = &avm.buffers[static_cast<size_t>(i)];
        cm.remapped_ref_idx[i] = i;
        valid += sc.restricted[static_cast<size_t>(i)] ? 0 : 1;
        scores[static_cast<size_t>(i)].distance =
            sc.restricted[static_cast<size_t>(i)] ? 0
                                                  : get_relative_dist(
                                                        &cm.seq_params.order_hint_info,
                                                        sc.cur_hint,
                                                        sc.saved[static_cast<size_t>(i)].order_hint
                                                    );
    }
    cm.ref_frames_info.num_total_refs = total;
    cm.ref_frames_info.num_valid_refs_without_restricted_ref = valid;
    av2_get_past_future_cur_ref_lists(&cm, scores.data());
    allocate_avm_maps(sc, avm);
}

// ---------------------------------------------------------------------------------------------
// Comparison

bool same_mv(Mv const ours, MV const theirs) {
    return ours.row == theirs.row && ours.col == theirs.col;
}

void compare_field(Scene const& sc, AvmFrame const& avm, MotionField const& field) {
    AV2_COMMON const& cm = *avm.cm;
    CHECK(field.width8 == sc.frame.mi_cols / 2 && field.height8 == sc.frame.mi_rows / 2);
    CHECK(motion_field_valid(field, sc.frame));
    for (int y8 = 0; y8 < field.height8; ++y8) {
        for (int x8 = 0; x8 < field.width8; ++x8) {
            TPL_MV_REF const& theirs = cm.tpl_mvs_rows[y8][x8];
            MotionFieldSample const& ours = field.at(y8, x8);
            bool const valid = theirs.mfmv0.as_int != INVALID_MV;
            CHECK(ours.valid == valid);
            CHECK(ours.offset == theirs.ref_frame_offset);
            if (valid && ours.valid) {
                CHECK(same_mv(ours.mv, theirs.mfmv0.as_mv));
                ++coverage.valid_samples;
            }
        }
    }
}

void compare_traj(Scene const& sc, AvmFrame const& avm, MotionField const& field) {
    AV2_COMMON const& cm = *avm.cm;
    for (int rf = 0; rf < refs_per_frame; ++rf) {
        for (int y8 = 0; y8 < field.height8; ++y8) {
            for (int x8 = 0; x8 < field.width8; ++x8) {
                TrajSample const& ours = field.traj_at(inter_ref(rf), y8, x8);
                if (!sc.frame.enable_mv_traj || rf >= sc.params.num_total_refs) {
                    CHECK(!ours.valid);
                    continue;
                }
                int_mv const theirs = cm.id_offset_map_rows[rf][y8][x8];
                bool const valid = theirs.as_int != INVALID_MV;
                CHECK(ours.valid == valid);
                if (valid && ours.valid) {
                    CHECK(same_mv(ours.mv, theirs.as_mv));
                    ++coverage.traj_samples;
                }
            }
        }
    }
}

size_t sb_index(BlockSize const size) {
    if (size == BlockSize::Block64x64) {
        return 0;
    }
    return size == BlockSize::Block128x128 ? 1 : 2;
}

// Scene facts: references at the edges of MAX_FRAME_DISTANCE and saved vectors at the limit.
void note_edges(Scene const& sc) {
    for (int i = 0; i < sc.params.num_total_refs; ++i) {
        int const hint = sc.frame.order_hints[static_cast<size_t>(i)];
        if (hint == restricted_order_hint) {
            continue;
        }
        int const dist = std::abs(relative_dist(hint, sc.cur_hint));
        coverage.distance_31 += dist == max_frame_distance ? 1 : 0;
        coverage.distance_32 += dist == max_frame_distance + 1 ? 1 : 0;
        for (auto const& entry : sc.saved[static_cast<size_t>(i)].mvs) {
            for (Mv const mv : entry.mv) {
                coverage.mv_limit +=
                    std::abs(mv.row) == compress_mv_component(refmvs_limit) ? 1 : 0;
            }
            if (entry.ref_frame[0] != RefFrame::None && entry.mv[0] == Mv{}) {
                ++coverage.zero_mv;
            }
        }
    }
}

void note_coverage(Scene const& sc, ProjectedMotionField const& out) {
    MotionFieldTrace const& t = out.trace;
    ++coverage.scenes;
    coverage.sb_sizes[sb_index(sc.frame.sb_size)] += 1;
    coverage.restricted_refs += std::ranges::any_of(sc.restricted, std::identity{}) ? 1 : 0;
    note_edges(sc);
    for (auto const& saved : sc.saved) {
        coverage.switch_frames += saved.kind == SavedFrameKind::Switch ? 1 : 0;
    }
    if (t.terminated_early != 0) {
        ++coverage.early;
        return;
    }
    ++coverage.projected;
    coverage.steps[sc.params.proj_step == 2 ? 1 : 0] += 1;
    coverage.traj_scenes += sc.frame.enable_mv_traj ? 1 : 0;
    coverage.tip += t.tip_projection ? 1 : 0;
    for (int i = 0; i < t.projection_count; ++i) {
        if (t.projections[static_cast<size_t>(i)].bwd) {
            ++coverage.past_side;
        } else {
            ++coverage.future_side;
        }
    }
    coverage.max_projections = std::max(coverage.max_projections, t.recorded_count);
    coverage.stack_records += t.stack_records > 0 ? 1 : 0;
    coverage.overlay += t.overlay_skips > 0 ? 1 : 0;
    coverage.saved_restricted += t.saved_restricted > 0 ? 1 : 0;
    coverage.type_ineligible += t.ineligible_type_skips > 0 ? 1 : 0;
    coverage.size_ineligible += t.ineligible_size_skips > 0 ? 1 : 0;
    coverage.distance_skips += t.distance_skips > 0 ? 1 : 0;
    coverage.bru_skips += t.bru_skips > 0 ? 1 : 0;
    coverage.reduced_cut += t.recorded_count > t.projection_count ? 1 : 0;
    coverage.start_extensions += t.start_extensions > 0 ? 1 : 0;
    coverage.end_extensions += t.end_extensions > 0 ? 1 : 0;
    coverage.gap_fills += t.gap_fills > 0 ? 1 : 0;
    coverage.position_rejects += t.position_rejects > 0 ? 1 : 0;
    coverage.target_replacements += t.target_replacements > 0 ? 1 : 0;
}

void compare_closest(Scene const& sc, AvmFrame const& avm, ProjectedMotionField const& out) {
    if (out.trace.terminated_early != 0) {
        // Nothing is assigned: 7.9 leaves the 7.8 references.
        CHECK(out.closest_past == sc.frame.closest_past);
        CHECK(out.closest_future == sc.frame.closest_future);
        return;
    }
    CHECK(avm_ref(out.closest_past) == avm.cm->tip_ref.ref_frame[0]);
    CHECK(avm_ref(out.closest_future) == avm.cm->tip_ref.ref_frame[1]);
}

void run_scene(Rng& rng) {
    Scene sc = make_scene(rng);
    auto avm = std::make_unique<AvmFrame>();
    setup_avm_frame(sc, *avm);
    // The reference lists AVM derives are the spec's 7.8.
    CHECK(avm->cm->ref_frames_info.num_past_refs == sc.frame.num_past_refs);
    CHECK(avm->cm->ref_frames_info.num_future_refs == sc.frame.num_future_refs);
    av2_setup_motion_field(avm->cm.get());

    std::array<SavedMotionField const*, refs_per_frame> refs{};
    for (size_t i = 0; i < refs.size(); ++i) {
        refs[i] = &sc.saved[i];
    }
    MotionFieldScratch scratch;
    MotionField field;
    ProjectedMotionField const out = project_motion_field(
        sc.frame,
        sc.params,
        std::span<SavedMotionField const* const>(refs).first(
            static_cast<size_t>(sc.params.num_total_refs)
        ),
        scratch,
        field
    );
    compare_field(sc, *avm, field);
    compare_traj(sc, *avm, field);
    compare_closest(sc, *avm, out);
    note_coverage(sc, out);
}

// The compression of saved vectors is spec 7.22; AVM's compression_mv and uncompression_mv.
void check_compression() {
    for (int v = -2047; v <= 2047; ++v) {
        int const packed = compression_mv(static_cast<int16_t>(v));
        CHECK(compress_mv_component(v) == packed);
        CHECK(uncompress_mv_component(packed) == uncompression_mv(static_cast<int16_t>(packed)));
    }
}

// AVM scales a vector with tip_derive_scale_factor and tip_get_mv_projection; the spec divides
// with Div_Mult in get_mv_projection (7.9.4). A negative denominator moves its sign into the
// numerator. Every combination the process reaches, and more, gives the same vector.
void check_projection_scale() {
    constexpr std::array<int, 11> values{0, 1, -1, 7, -7, 100, -333, 2047, -2047, 65535, -65535};
    for (int den = -33; den <= 33; ++den) {
        for (int num = -70; num <= 70; ++num) {
            int const sign = den < 0 ? -1 : 1;
            int const scale = tip_derive_scale_factor(num, den);
            for (int const row : values) {
                for (int const col : values) {
                    MV theirs{};
                    tip_get_mv_projection(&theirs, MV{.row = row, .col = col}, scale);
                    Mv const ours =
                        get_mv_projection(Mv{.row = row, .col = col}, num * sign, std::abs(den));
                    CHECK(same_mv(ours, theirs));
                }
            }
        }
    }
}

void report() {
    Coverage const& c = coverage;
    std::println(
        "scenes {} projected {} early {} tip {} past {} future {} stack {} overlay {} "
        "restricted {} saved-restricted {} type-skip {} size-skip {} distance {} bru {} reduced {}",
        c.scenes,
        c.projected,
        c.early,
        c.tip,
        c.past_side,
        c.future_side,
        c.stack_records,
        c.overlay,
        c.restricted_refs,
        c.saved_restricted,
        c.type_ineligible,
        c.size_ineligible,
        c.distance_skips,
        c.bru_skips,
        c.reduced_cut
    );
    std::println(
        "start-ext {} end-ext {} gap {} rejects {} replace {} switch {} traj-scenes {} max-proj {} "
        "sb {}/{}/{} step {}/{} samples {} traj {} dist31 {} dist32 {} mv-limit {} zero-mv {}",
        c.start_extensions,
        c.end_extensions,
        c.gap_fills,
        c.position_rejects,
        c.target_replacements,
        c.switch_frames,
        c.traj_scenes,
        c.max_projections,
        c.sb_sizes[0],
        c.sb_sizes[1],
        c.sb_sizes[2],
        c.steps[0],
        c.steps[1],
        c.valid_samples,
        c.traj_samples,
        c.distance_31,
        c.distance_32,
        c.mv_limit,
        c.zero_mv
    );
    CHECK(c.projected > 0 && c.early > 0 && c.tip > 0);
    CHECK(c.past_side > 0 && c.future_side > 0 && c.stack_records > 0);
    CHECK(c.overlay > 0 && c.restricted_refs > 0 && c.saved_restricted > 0);
    CHECK(c.type_ineligible > 0 && c.size_ineligible > 0 && c.distance_skips > 0);
    CHECK(c.bru_skips > 0 && c.reduced_cut > 0 && c.switch_frames > 0);
    CHECK(c.start_extensions > 0 && c.end_extensions > 0 && c.gap_fills > 0);
    CHECK(c.position_rejects > 0 && c.target_replacements > 0);
    CHECK(c.max_projections == MotionFieldTrace::max_projections);
    CHECK(c.sb_sizes[0] > 0 && c.sb_sizes[1] > 0 && c.sb_sizes[2] > 0);
    CHECK(c.steps[0] > 0 && c.steps[1] > 0);
    CHECK(c.valid_samples > 0 && c.traj_samples > 0);
    CHECK(c.distance_31 > 0 && c.distance_32 > 0 && c.mv_limit > 0 && c.zero_mv > 0);
}

} // namespace

int main(int const argc, char** const argv) {
    // An optional first argument sets the number of scenes, for a longer run.
    int const scenes = argc > 1 ? std::atoi(argv[1]) : 4000;
    check_compression();
    check_projection_scale();
    Rng rng(0x7e57'0057);
    for (int i = 0; i < scenes; ++i) {
        run_scene(rng);
    }
    report();
    return check_result();
}
