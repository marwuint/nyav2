#include "Common/block_size.hpp"
#include "Common/mv.hpp"
#include "Common/prediction_mode.hpp"
#include "Inter/mv_prediction.hpp"
#include "Inter/warp.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/blockd.h"
#include "av2/common/mvref_common.h"
#include "av2/common/scale.h"
#include "av2/common/tip.h"
}

// Motion vector prediction (spec 7.12) against AVM's av2_find_mv_refs, av2_findSamples and the
// bank updates. Each frame is a random partition decoded in tile, superblock and partition
// order; before a block is written, it is the current block of one or more find_mv_stack calls
// with random references. Both sides see the same decoded blocks, motion field and banks.
namespace {

using namespace nyav2;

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

    template<typename T>
    T const& pick(std::span<T const> values) {
        return values[static_cast<size_t>(uniform(0, static_cast<int>(values.size()) - 1))];
    }

  private:
    std::mt19937_64 gen_;
};

std::optional<BlockSize> size_of(int const w4, int const h4) {
    for (int i = 0; i <= static_cast<int>(BlockSize::Block64x8); ++i) {
        auto const size = static_cast<BlockSize>(i);
        if (block_width_mi(size) == w4 && block_height_mi(size) == h4) {
            return size;
        }
    }
    return std::nullopt;
}

int avm_ref(RefFrame const ref) {
    switch (ref) {
    case RefFrame::None:
        return NONE_FRAME;
    case RefFrame::Tip:
        return TIP_FRAME;
    case RefFrame::Intra:
        return INTRA_FRAME;
    default:
        return static_cast<int>(ref);
    }
}

bool same_mv(Mv const ours, int_mv const theirs) {
    return ours.row == theirs.as_mv.row && ours.col == theirs.as_mv.col;
}

// ---------------------------------------------------------------------------------------------
// Coverage

struct Coverage {
    std::array<int, 13> sources{}; // by MvSource
    std::array<int, 6> warp_sources{}; // by WarpSource
    int single = 0;
    int compound = 0;
    int same_ref_compound = 0;
    int tip_block = 0;
    int skip_mode = 0;
    int second_drl = 0;
    int intrabc = 0;
    int full_stack = 0;
    int sorted = 0;
    int temporal_first = 0;
    int tile_edge = 0;
    int frame_edge = 0;
    int sb_border = 0;
    int clamped = 0;
    int bank_full = 0;
    int bank_wrapped = 0;
    int warp_bank_full = 0;
    int warp_samples = 0;
    int warp_samples_full = 0;
    int warp_samples_none = 0;
    int bank_hit_limit = 0;
    std::array<int, 4> sb_sizes{}; // 64, 128, 256
    int bank_updates = 0;
    int restricted = 0;
    int restricted_warp = 0;
    int intrabc_large = 0;
    std::array<int, block_size_count> block_sizes{}; // current blocks by BlockSize
};

Coverage coverage;

// ---------------------------------------------------------------------------------------------
// Scene: one frame of decoded blocks, both as the spec view and as AVM's mode info grid.

struct BlockInfo {
    MvRefBlock block;
    bool intrabc = false;
    int motion_mode = SIMPLE_TRANSLATION;
    std::vector<std::array<Mv, 2>> sub_mv; // per 4x4 unit of the block, row-major
};

struct FrameSetup {
    bool intra = false; // a key frame with intra block copy
    BlockSize sb_size = BlockSize::Block128x128;
    int mi_rows = 0;
    int mi_cols = 0;
    std::vector<int> tile_rows; // boundaries in mi, first 0, last mi_rows
    std::vector<int> tile_cols;
    int num_refs = 1;
    bool tip = false;
    bool enable_tip_refinemv = false;
    MvPredFrame frame;
};

constexpr int display_base = 1000;

class Scene {
  public:
    Scene(FrameSetup setup, Rng& rng);

    void run();

  private:
    // Generation
    void decode_tile(MiTile const& tile);
    void decode_partition(MiTile const& tile, int row, int col, int w4, int h4);
    BlockInfo random_block(int row, int col, BlockSize size);
    Mv random_mv();
    WarpModel random_warp();
    void random_motion_field();
    void random_banks();

    // Writing a decoded block
    void write_block(BlockInfo const& info, MiTile const& tile);
    void update_banks(BlockInfo const& info);

    // Tests at a block before it is written
    void test_block(MiTile const& tile, int row, int col, BlockSize size);
    void compare_stack(
        MvPredBlock const& block,
        MvStack const& ours,
        CANDIDATE_MV const* theirs,
        int their_count,
        std::string_view what
    );
    void prepare_avm_block(MiTile const& tile, MvPredBlock const& block, int avm_mode);
    void check_warp_samples(MvPredBlock const& block);
    void check_banks();

    [[nodiscard]] MvRefGrid grid() const {
        return MvRefGrid{
            .blocks = blocks_,
            .units = units_,
            .stride = setup_.mi_cols,
            .mi_rows = setup_.mi_rows,
            .mi_cols = setup_.mi_cols,
        };
    }

    [[nodiscard]] size_t unit_index(int const row, int const col) const {
        return (static_cast<size_t>(row) * static_cast<size_t>(setup_.mi_cols))
               + static_cast<size_t>(col);
    }

    FrameSetup setup_;
    Rng& rng_;
    std::vector<Mv> mv_pool_;
    std::vector<WarpModel> warp_pool_;

    // The spec side.
    std::vector<MvRefBlock> blocks_;
    std::vector<MvRefUnit> units_;
    MotionField field_;
    MvBanks banks_{};

    // The AVM side.
    std::unique_ptr<AV2_COMMON> cm_;
    std::unique_ptr<MACROBLOCKD> xd_;
    std::deque<MB_MODE_INFO> mbmi_;
    std::vector<MB_MODE_INFO*> mi_grid_;
    std::vector<SUBMB_INFO> submi_;
    std::vector<SUBMB_INFO*> submi_grid_;
    std::vector<TPL_MV_REF> tpl_;
    std::vector<TPL_MV_REF*> tpl_rows_;
    std::array<std::vector<int_mv>, INTER_REFS_PER_FRAME> traj_;
    std::array<std::vector<int_mv*>, INTER_REFS_PER_FRAME> traj_rows_;
    std::unique_ptr<RefCntBuffer[]> buffers_;
    MB_MODE_INFO current_{};
    int sb_row_ = 0;
    int sb_col_ = 0;
};

Scene::Scene(FrameSetup setup, Rng& rng)
    : setup_(std::move(setup))
    , rng_(rng)
    , cm_(std::make_unique<AV2_COMMON>())
    , xd_(std::make_unique<MACROBLOCKD>())
    , buffers_(std::make_unique<RefCntBuffer[]>(INTER_REFS_PER_FRAME + 1)) {
    int const rows = setup_.mi_rows;
    int const cols = setup_.mi_cols;
    auto const units = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    units_.assign(units, MvRefUnit{});
    field_ = make_motion_field(rows, cols);
    mi_grid_.assign(units, nullptr);
    submi_.assign(units, SUBMB_INFO{});
    submi_grid_.resize(units);
    for (size_t i = 0; i < units; ++i) {
        submi_grid_[i] = &submi_[i];
    }
    int const w8 = cols >> 1;
    int const h8 = rows >> 1;
    tpl_.assign(static_cast<size_t>(w8) * static_cast<size_t>(h8), TPL_MV_REF{});
    tpl_rows_.resize(static_cast<size_t>(h8));
    for (size_t ref = 0; ref < traj_.size(); ++ref) {
        traj_[ref].assign(tpl_.size(), int_mv{});
        traj_rows_[ref].resize(static_cast<size_t>(h8));
    }
    for (int y = 0; y < h8; ++y) {
        size_t const offset = static_cast<size_t>(y) * static_cast<size_t>(w8);
        tpl_rows_[static_cast<size_t>(y)] = tpl_.data() + offset;
        for (size_t ref = 0; ref < traj_.size(); ++ref) {
            traj_rows_[ref][static_cast<size_t>(y)] = traj_[ref].data() + offset;
        }
    }

    for (int i = 0; i < 6; ++i) {
        mv_pool_.push_back(random_mv());
    }
    for (int i = 0; i < 3; ++i) {
        warp_pool_.push_back(random_warp());
    }

    MvPredFrame const& f = setup_.frame;
    AV2_COMMON& cm = *cm_;
    cm.mi_params.mi_rows = rows;
    cm.mi_params.mi_cols = cols;
    cm.mi_params.mi_stride = cols;
    cm.mi_params.mi_grid_base = mi_grid_.data();
    cm.mi_params.submi_grid_base = submi_grid_.data();
    cm.sb_size = static_cast<BLOCK_SIZE>(setup_.sb_size);
    cm.mib_size = block_width_mi(setup_.sb_size);
    cm.mib_size_log2 = block_width_mi_log2(setup_.sb_size);
    cm.seq_params.sb_size = cm.sb_size;
    cm.seq_params.mib_size = cm.mib_size;
    cm.seq_params.mib_size_log2 = cm.mib_size_log2;
    cm.current_frame.frame_type = setup_.intra ? KEY_FRAME : INTER_FRAME;
    cm.features.allow_intrabc = setup_.intra ? 1 : 0;
    cm.features.allow_ref_frame_mvs = f.use_ref_frame_mvs ? 1 : 0;
    cm.features.fr_mv_precision = static_cast<MvSubpelPrecision>(f.frame_mv_precision);
    cm.features.max_drl_bits = f.max_drl_bits_minus_1 + 1;
    cm.features.max_bvp_drl_bits = f.max_bvp_drl_bits_minus_1 + 1;
    cm.features.tip_frame_mode = setup_.tip ? TIP_FRAME_AS_REF : TIP_FRAME_DISABLED;
    cm.seq_params.enable_mv_traj = f.enable_mv_traj ? 1 : 0;
    cm.seq_params.enable_refmvbank = f.enable_refmvbank ? 1 : 0;
    cm.seq_params.enable_drl_reorder = static_cast<int>(f.drl_reorder);
    cm.seq_params.enable_tip_refinemv = setup_.enable_tip_refinemv ? 1 : 0;
    cm.seq_params.order_hint_info.enable_ref_frame_mvs = f.use_ref_frame_mvs ? 1 : 0;
    cm.seq_params.order_hint_info.order_hint_bits_minus_1 = 6;
    cm.ref_frames_info.num_total_refs = setup_.num_refs;
    cm.current_frame.order_hint = static_cast<unsigned int>(f.order_hint);

    RefCntBuffer& cur = buffers_[INTER_REFS_PER_FRAME];
    cur.display_order_hint = static_cast<unsigned int>(f.order_hint);
    cur.order_hint = static_cast<unsigned int>(f.order_hint);
    cm.cur_frame = &cur;
    int const width = cols * 4;
    int const height = rows * 4;
    for (int r = 0; r < INTER_REFS_PER_FRAME; ++r) {
        RefCntBuffer& buf = buffers_[static_cast<size_t>(r)];
        int const hint = r < setup_.num_refs ? f.order_hints[static_cast<size_t>(r)] : 0;
        buf.is_restricted = hint == restricted_order_hint;
        coverage.restricted += buf.is_restricted;
        // AVM marks a restricted reference with a display order hint far in the future.
        auto const avm_hint =
            static_cast<unsigned int>(buf.is_restricted ? REF_RESTRICTED_DOH : hint);
        buf.display_order_hint = avm_hint;
        buf.order_hint = avm_hint;
        cm.ref_frame_map[r] = &buf;
        cm.remapped_ref_idx[r] = r;
        av2_setup_scale_factors_for_frame(&cm.ref_scale_factors[r], width, height, width, height);
        WarpedMotionParams& gm = cm.global_motion[r];
        gm = default_warp_params;
        auto const& params = f.gm_params[static_cast<size_t>(r)];
        std::ranges::copy(params.params, gm.wmmat);
        switch (f.gm_type[static_cast<size_t>(r)]) {
        case WarpModelType::Identity:
            gm.wmtype = IDENTITY;
            break;
        case WarpModelType::RotZoom:
            gm.wmtype = ROTZOOM;
            break;
        case WarpModelType::Affine:
            gm.wmtype = AFFINE;
            break;
        }
        // As the decoder: a restricted reference has no global motion; the spec gives it the
        // identity model.
        gm.invalid =
            r < setup_.num_refs && f.order_hints[static_cast<size_t>(r)] == restricted_order_hint
                ? 1
                : 0;
    }
    av2_setup_ref_frame_sides(cm_.get());
    cm.has_both_sides_refs = f.num_past_refs > 0 && f.num_future_refs > 0 ? 1 : 0;
    if (setup_.tip) {
        // As tip_config_tip_parameter.
        TIP& tip = cm.tip_ref;
        tip.ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(avm_ref(f.closest_past));
        tip.ref_frame[1] = static_cast<MV_REFERENCE_FRAME>(avm_ref(f.closest_future));
        OrderHintInfo const* const info = &cm.seq_params.order_hint_info;
        int const cur_hint = f.order_hint;
        int const ref0 = f.order_hints[ref_index(f.closest_past)];
        int const ref1 = f.order_hints[ref_index(f.closest_future)];
        int const to_ref0 = get_relative_dist(info, cur_hint, ref0);
        int const to_ref1 = get_relative_dist(info, cur_hint, ref1);
        int const offset = cm.has_both_sides_refs ? get_relative_dist(info, ref1, ref0)
                                                  : get_relative_dist(info, ref0, ref1);
        tip.ref_frames_offset_sf[0] = tip_derive_scale_factor(to_ref0, offset);
        tip.ref_frames_offset_sf[1] = tip_derive_scale_factor(to_ref1, offset);
        tip.ref_frames_offset = std::min(offset, MAX_FRAME_DISTANCE);
    }
    cm.tpl_mvs = tpl_.data();
    cm.tpl_mvs_rows = tpl_rows_.data();
    for (size_t r = 0; r < traj_.size(); ++r) {
        cm.id_offset_map[r] = traj_[r].data();
        cm.id_offset_map_rows[r] = traj_rows_[r].data();
    }

    MACROBLOCKD& xd = *xd_;
    xd.mi_stride = cols;
    xd.tree_type = SHARED_PART;
    xd.global_motion = cm.global_motion;
    xd.is_mi_coded_stride = cm.mib_size;
    xd.plane[0].dst.width = width;
    xd.plane[0].dst.height = height;
    xd.error_info = &cm.error;

    random_motion_field();
}

Mv Scene::random_mv() {
    int const kind = rng_.uniform(0, 99);
    if (kind < 70) {
        return Mv{.row = rng_.uniform(-300, 300), .col = rng_.uniform(-300, 300)};
    }
    if (kind < 90) {
        return Mv{.row = rng_.uniform(-4000, 4000), .col = rng_.uniform(-4000, 4000)};
    }
    std::array<int32_t, 4> const extremes{mv_low + 1, mv_upp - 1, mv_low + 8, mv_upp - 8};
    return Mv{
        .row = rng_.chance(50) ? rng_.pick(std::span<int32_t const>(extremes)) : 0,
        .col = rng_.pick(std::span<int32_t const>(extremes)),
    };
}

WarpModel Scene::random_warp() {
    WarpModel model;
    int const spread = rng_.chance(80) ? 1500 : 30000;
    model.params[0] = rng_.uniform(-(1 << 22), 1 << 22);
    model.params[1] = rng_.uniform(-(1 << 22), 1 << 22);
    model.params[2] = warpedmodel_one + rng_.uniform(-spread, spread);
    model.params[3] = rng_.uniform(-spread, spread);
    model.params[4] = rng_.uniform(-spread, spread);
    model.params[5] = warpedmodel_one + rng_.uniform(-spread, spread);
    return reduce_warp_model(model);
}

void Scene::random_motion_field() {
    MvPredFrame const& f = setup_.frame;
    int const w8 = setup_.mi_cols >> 1;
    int const h8 = setup_.mi_rows >> 1;
    int const valid_percent = rng_.pick(std::span<int const>(std::array{0, 30, 70, 100}));
    int const traj_percent =
        f.enable_mv_traj ? rng_.pick(std::span<int const>(std::array{0, 40, 90})) : 0;
    for (int y = 0; y < h8; ++y) {
        for (int x = 0; x < w8; ++x) {
            auto const i =
                (static_cast<size_t>(y) * static_cast<size_t>(w8)) + static_cast<size_t>(x);
            MotionFieldSample& ours = field_.samples[i];
            TPL_MV_REF& theirs = tpl_[i];
            ours.valid = rng_.chance(valid_percent);
            ours.mv = Mv{.row = rng_.uniform(-2047, 2047), .col = rng_.uniform(-2047, 2047)};
            if (rng_.chance(20)) {
                ours.mv = Mv{.row = rng_.uniform(-8, 8) * 8, .col = 0};
            }
            ours.offset = static_cast<int8_t>(rng_.uniform(1, 31));
            theirs.ref_frame_offset = static_cast<uint8_t>(ours.offset);
            if (ours.valid) {
                theirs.mfmv0.as_mv.row = ours.mv.row;
                theirs.mfmv0.as_mv.col = ours.mv.col;
            } else {
                theirs.mfmv0.as_int = INVALID_MV;
            }
            for (int r = 0; r < INTER_REFS_PER_FRAME; ++r) {
                TrajSample& traj = field_.traj[static_cast<size_t>(r)][i];
                int_mv& their_traj = traj_[static_cast<size_t>(r)][i];
                // 7.9.2 fills trajectories between sampled positions, where the linear field
                // stays invalid.
                traj.valid = r < setup_.num_refs
                             && rng_.chance(ours.valid ? traj_percent : traj_percent / 2);
                traj.mv = Mv{.row = rng_.uniform(-2047, 2047), .col = rng_.uniform(-2047, 2047)};
                if (traj.valid) {
                    their_traj.as_mv.row = traj.mv.row;
                    their_traj.as_mv.col = traj.mv.col;
                } else {
                    their_traj.as_int = INVALID_MV;
                }
            }
        }
    }
}

// Random bank contents, as a bank in any fill state would hold them.
void Scene::random_banks() {
    REF_MV_BANK& theirs = xd_->ref_mv_bank;
    WARP_PARAM_BANK& their_warp = xd_->warp_param_bank;
    MvPredFrame const& f = setup_.frame;
    for (size_t list = 0; list < bank_refs_per_frame; ++list) {
        int const count = rng_.uniform(0, ref_mv_bank_size);
        int const start = rng_.uniform(0, ref_mv_bank_size - 1);
        banks_.ref_mv_size[list] = static_cast<uint8_t>(count);
        banks_.ref_mv_start[list] = static_cast<uint8_t>(start);
        theirs.rmb_count[list] = count;
        theirs.rmb_start_idx[list] = start;
        for (size_t i = 0; i < ref_mv_bank_size; ++i) {
            // A list holds entries of its own references; list 8 mixes the rest.
            std::array<RefFrame, 2> refs{RefFrame::None, RefFrame::None};
            if (setup_.intra) {
                refs[0] = RefFrame::Intra;
            } else if (list <= 5) {
                refs[0] = inter_ref(static_cast<int>(list));
            } else if (list == 6) {
                refs = {inter_ref(0), inter_ref(0)};
            } else if (list == 7) {
                refs = {inter_ref(0), inter_ref(1)};
            } else {
                int const kind = rng_.uniform(0, 2);
                if (kind == 0) {
                    refs[0] = setup_.tip ? RefFrame::Tip : inter_ref(6);
                } else if (kind == 1) {
                    refs[0] = inter_ref(6);
                } else {
                    int const a = rng_.uniform(0, setup_.num_refs - 1);
                    int const b = rng_.uniform(std::max(a, 1), std::max(a, 1) + 5);
                    refs = {inter_ref(a), inter_ref(std::min(b, refs_per_frame - 1))};
                    if (refs[0] == inter_ref(0)
                        && (refs[1] == inter_ref(0) || refs[1] == inter_ref(1))) {
                        refs[1] = inter_ref(2);
                    }
                }
            }
            bool const compound = is_inter_ref_frame(refs[1]);
            RefMvBankEntry entry{
                .cwp_idx = static_cast<uint8_t>(compound ? rng_.uniform(2, 14) : cwp_equal),
                .key = 0,
                .mv = {random_mv(), compound ? random_mv() : Mv{}},
            };
            if (rng_.chance(30) && !mv_pool_.empty()) {
                entry.mv[0] = rng_.pick(std::span<Mv const>(mv_pool_));
            }
            if (setup_.intra) {
                entry.mv[0] = Mv{.row = rng_.uniform(-40, 0) * 8, .col = rng_.uniform(-40, 4) * 8};
            }
            int const r0 = static_cast<int>(refs[0]);
            int const r1 = static_cast<int>(refs[1]);
            entry.key = static_cast<int16_t>(compound ? r0 + ((r1 + 1) * bank_refs_per_frame) : r0);
            banks_.ref_mv[list][i] = entry;
            CANDIDATE_MV& cand = theirs.rmb_buffer[list][i];
            cand.this_mv.as_mv.row = entry.mv[0].row;
            cand.this_mv.as_mv.col = entry.mv[0].col;
            cand.comp_mv.as_mv.row = entry.mv[1].row;
            cand.comp_mv.as_mv.col = entry.mv[1].col;
            cand.cwp_idx = static_cast<int8_t>(entry.cwp_idx);
            if (list == 8) {
                std::array<MV_REFERENCE_FRAME, 2> rf{
                    static_cast<MV_REFERENCE_FRAME>(avm_ref(refs[0])),
                    static_cast<MV_REFERENCE_FRAME>(avm_ref(refs[1])),
                };
                theirs.rmb_ref_frame[i] = av2_ref_frame_type(rf.data());
            }
        }
        coverage.bank_full += count == ref_mv_bank_size;
        coverage.bank_wrapped += start + count > ref_mv_bank_size;
    }
    for (size_t ref = 0; ref < refs_per_frame; ++ref) {
        int const count = rng_.uniform(0, warp_param_bank_size);
        int const start = rng_.uniform(0, warp_param_bank_size - 1);
        banks_.warp_size[ref] = static_cast<uint8_t>(count);
        banks_.warp_start[ref] = static_cast<uint8_t>(start);
        their_warp.wpb_count[ref] = count;
        their_warp.wpb_start_idx[ref] = start;
        for (size_t i = 0; i < warp_param_bank_size; ++i) {
            WarpModel const model = random_warp();
            banks_.warp[ref][i] = model;
            WarpedMotionParams& p = their_warp.wpb_buffer[ref][i];
            p = default_warp_params;
            std::ranges::copy(model.params, p.wmmat);
            p.wmtype = AFFINE;
            p.invalid = 0;
        }
        coverage.warp_bank_full += count == warp_param_bank_size;
    }
    (void)f;
}

void Scene::run() {
    for (size_t tr = 0; tr + 1 < setup_.tile_rows.size(); ++tr) {
        for (size_t tc = 0; tc + 1 < setup_.tile_cols.size(); ++tc) {
            MiTile const tile{
                .row_start = setup_.tile_rows[tr],
                .row_end = setup_.tile_rows[tr + 1],
                .col_start = setup_.tile_cols[tc],
                .col_end = setup_.tile_cols[tc + 1],
            };
            decode_tile(tile);
        }
    }
}

void Scene::decode_tile(MiTile const& tile) {
    MACROBLOCKD& xd = *xd_;
    xd.tile.mi_row_start = tile.row_start;
    xd.tile.mi_row_end = tile.row_end;
    xd.tile.mi_col_start = tile.col_start;
    xd.tile.mi_col_end = tile.col_end;
    int const sb4 = block_width_mi(setup_.sb_size);
    for (int row = tile.row_start; row < tile.row_end; row += sb4) {
        clear_mv_banks(banks_);
        std::memset(&xd.ref_mv_bank, 0, sizeof(xd.ref_mv_bank));
        std::memset(&xd.warp_param_bank, 0, sizeof(xd.warp_param_bank));
        for (int col = tile.col_start; col < tile.col_end; col += sb4) {
            sb_row_ = row;
            sb_col_ = col;
            reset_refmv_bank(banks_, grid(), setup_.frame, row, col, row == tile.row_start);
            TileInfo info = xd.tile;
            av2_reset_refmv_bank(cm_.get(), &xd, &info, row, col);
            check_banks();
            std::memset(xd.is_mi_coded, 0, sizeof(xd.is_mi_coded));
            decode_partition(tile, row, col, sb4, sb4);
        }
    }
}

void Scene::decode_partition(
    MiTile const& tile,
    int const row,
    int const col,
    int const w4,
    int const h4
) {
    if (row >= setup_.mi_rows || col >= setup_.mi_cols) {
        return;
    }
    auto const size = size_of(w4, h4);
    bool const crosses = row + h4 > setup_.mi_rows || col + w4 > setup_.mi_cols;
    int const area = w4 * h4;
    int const leaf_percent = area >= 256 ? 10 : (area >= 64 ? 35 : (area >= 16 ? 55 : 75));
    bool const can_split = w4 > 1 || h4 > 1;
    if (size && (!can_split || (!crosses && rng_.chance(leaf_percent)))) {
        test_block(tile, row, col, *size);
        BlockInfo const info = random_block(row, col, *size);
        write_block(info, tile);
        update_banks(info);
        return;
    }
    // Splits: 0 horizontal halves, 1 vertical halves, 2 quad, 3 and 4 the 1:2:1 splits.
    std::vector<int> options;
    if (h4 >= 2) {
        options.push_back(0);
    }
    if (w4 >= 2) {
        options.push_back(1);
    }
    if (w4 >= 2 && h4 >= 2) {
        options.push_back(2);
    }
    if (h4 >= 4) {
        options.push_back(3);
    }
    if (w4 >= 4) {
        options.push_back(4);
    }
    switch (rng_.pick(std::span<int const>(options))) {
    case 0:
        decode_partition(tile, row, col, w4, h4 / 2);
        decode_partition(tile, row + (h4 / 2), col, w4, h4 / 2);
        break;
    case 1:
        decode_partition(tile, row, col, w4 / 2, h4);
        decode_partition(tile, row, col + (w4 / 2), w4 / 2, h4);
        break;
    case 2:
        decode_partition(tile, row, col, w4 / 2, h4 / 2);
        decode_partition(tile, row, col + (w4 / 2), w4 / 2, h4 / 2);
        decode_partition(tile, row + (h4 / 2), col, w4 / 2, h4 / 2);
        decode_partition(tile, row + (h4 / 2), col + (w4 / 2), w4 / 2, h4 / 2);
        break;
    case 3:
        decode_partition(tile, row, col, w4, h4 / 4);
        decode_partition(tile, row + (h4 / 4), col, w4, h4 / 2);
        decode_partition(tile, row + (3 * h4 / 4), col, w4, h4 / 4);
        break;
    default:
        decode_partition(tile, row, col, w4 / 4, h4);
        decode_partition(tile, row, col + (w4 / 4), w4 / 2, h4);
        decode_partition(tile, row, col + (3 * w4 / 4), w4 / 4, h4);
        break;
    }
}

BlockInfo Scene::random_block(int const row, int const col, BlockSize const size) {
    BlockInfo info;
    MvRefBlock& b = info.block;
    b.mi_row = row;
    b.mi_col = col;
    b.size = size;
    int const bw = block_width(size);
    int const bh = block_height(size);
    auto const pooled_mv = [&] {
        return rng_.chance(60) ? rng_.pick(std::span<Mv const>(mv_pool_)) : random_mv();
    };
    int const kind = rng_.uniform(0, 99);
    if (setup_.intra) {
        if (kind < 40) {
            b.mode = PredictionMode::Dc;
            b.ref_frame = {RefFrame::Intra, RefFrame::None};
        } else {
            info.intrabc = true;
            b.is_inter = true;
            b.mode = PredictionMode::Dc;
            b.ref_frame = {RefFrame::Intra, RefFrame::None};
            b.mv[0] = rng_.chance(50)
                          ? Mv{.row = rng_.uniform(-64, 0) * 8, .col = rng_.uniform(-64, 8) * 8}
                          : Mv{.row = -bh * 8, .col = 0};
        }
    } else if (kind < 10) {
        b.mode = PredictionMode::Paeth;
        b.ref_frame = {RefFrame::Intra, RefFrame::None};
    } else if (kind < 60 || (kind >= 85 && !setup_.tip)) {
        b.is_inter = true;
        b.ref_frame = {inter_ref(rng_.uniform(0, setup_.num_refs - 1)), RefFrame::None};
        std::array const modes{
            PredictionMode::NearMv,
            PredictionMode::GlobalMv,
            PredictionMode::NewMv
        };
        b.mode = rng_.pick(std::span<PredictionMode const>(modes));
        b.mv[0] = pooled_mv();
        if (std::min(bw, bh) >= 8 && rng_.chance(30)) {
            b.is_warp = true;
            info.motion_mode = WARP_CAUSAL;
            b.mode = rng_.chance(50) ? PredictionMode::WarpMv : b.mode;
            b.warp =
                rng_.chance(40) ? rng_.pick(std::span<WarpModel const>(warp_pool_)) : random_warp();
        } else if (rng_.chance(8)) {
            b.ref_frame[1] = RefFrame::Intra; // inter-intra
            info.motion_mode = INTERINTRA;
        }
    } else if (kind < 85) {
        b.is_inter = true;
        int const a = rng_.uniform(0, setup_.num_refs - 1);
        int const c = rng_.chance(15) ? a : rng_.uniform(a, setup_.num_refs - 1);
        b.ref_frame = {inter_ref(a), inter_ref(c)};
        std::array const modes{
            PredictionMode::NearNearMv,
            PredictionMode::GlobalGlobalMv,
            PredictionMode::NewNewMv,
            PredictionMode::NearNewMv,
            PredictionMode::NewNearMv,
        };
        b.mode = rng_.pick(std::span<PredictionMode const>(modes));
        b.mv = {pooled_mv(), pooled_mv()};
        b.cwp_idx = static_cast<uint8_t>(rng_.chance(50) ? cwp_equal : rng_.uniform(2, 14));
    } else {
        b.is_inter = true;
        b.ref_frame = {RefFrame::Tip, RefFrame::None};
        b.mode = PredictionMode::NearMv;
        b.mv[0] = rng_.chance(50) ? Mv{} : pooled_mv();
        b.tip_16x16 =
            setup_.enable_tip_refinemv ? (bw == 256 && bh == 256) : (bw >= 16 && bh >= 16);
    }
    int const w4 = block_width_mi(size);
    int const h4 = block_height_mi(size);
    info.sub_mv.assign(static_cast<size_t>(w4 * h4), b.mv);
    if (b.is_warp) {
        // A warp block stores the motion of each 8x8 sub-block.
        std::vector<Mv> per8(static_cast<size_t>(((w4 + 1) / 2) * ((h4 + 1) / 2)));
        for (Mv& mv : per8) {
            mv = rng_.chance(30) ? b.mv[0]
                                 : Mv{.row = std::clamp(
                                          b.mv[0].row + rng_.uniform(-24, 24),
                                          mv_low + 1,
                                          mv_upp - 1
                                      ),
                                      .col = std::clamp(
                                          b.mv[0].col + rng_.uniform(-24, 24),
                                          mv_low + 1,
                                          mv_upp - 1
                                      )};
        }
        for (int y = 0; y < h4; ++y) {
            for (int x = 0; x < w4; ++x) {
                info.sub_mv[static_cast<size_t>((y * w4) + x)][0] =
                    per8[static_cast<size_t>(((y / 2) * ((w4 + 1) / 2)) + (x / 2))];
            }
        }
    }
    return info;
}

void Scene::write_block(BlockInfo const& info, MiTile const& tile) {
    MvRefBlock const& b = info.block;
    auto const index = static_cast<int32_t>(blocks_.size());
    blocks_.push_back(b);
    MB_MODE_INFO& m = mbmi_.emplace_back();
    std::memset(&m, 0, sizeof(m));
    m.sb_type[0] = static_cast<BLOCK_SIZE>(b.size);
    m.sb_type[1] = static_cast<BLOCK_SIZE>(b.size);
    m.mi_row_start = b.mi_row;
    m.mi_col_start = b.mi_col;
    m.mode = static_cast<PREDICTION_MODE>(b.mode);
    m.ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(avm_ref(b.ref_frame[0]));
    m.ref_frame[1] = static_cast<MV_REFERENCE_FRAME>(avm_ref(b.ref_frame[1]));
    for (size_t i = 0; i < 2; ++i) {
        m.mv[i].as_mv.row = b.mv[i].row;
        m.mv[i].as_mv.col = b.mv[i].col;
    }
    m.motion_mode = static_cast<MOTION_MODE>(info.motion_mode);
    m.wm_params[0] = default_warp_params;
    m.wm_params[1] = default_warp_params;
    if (b.is_warp) {
        std::ranges::copy(b.warp.params, m.wm_params[0].wmmat);
        m.wm_params[0].wmtype = AFFINE;
    }
    m.cwp_idx = static_cast<int8_t>(b.cwp_idx);
    m.use_intrabc[0] = info.intrabc ? 1 : 0;
    m.use_intrabc[1] = m.use_intrabc[0];
    int const w4 = block_width_mi(b.size);
    int const h4 = block_height_mi(b.size);
    int const sb4 = block_width_mi(setup_.sb_size);
    for (int y = 0; y < h4 && b.mi_row + y < setup_.mi_rows; ++y) {
        for (int x = 0; x < w4 && b.mi_col + x < setup_.mi_cols; ++x) {
            size_t const u = unit_index(b.mi_row + y, b.mi_col + x);
            auto const& sub = info.sub_mv[static_cast<size_t>((y * w4) + x)];
            units_[u] = MvRefUnit{.block = index, .sub_mv = sub};
            mi_grid_[u] = &m;
            for (size_t i = 0; i < 2; ++i) {
                submi_[u].mv[i].as_mv.row = sub[i].row;
                submi_[u].mv[i].as_mv.col = sub[i].col;
            }
            int const sr = b.mi_row + y - sb_row_;
            int const sc = b.mi_col + x - sb_col_;
            if (sr >= 0 && sr < sb4 && sc >= 0 && sc < sb4) {
                xd_->is_mi_coded[0][(sr * xd_->is_mi_coded_stride) + sc] = 1;
            }
        }
    }
    (void)tile;
}

void Scene::update_banks(BlockInfo const& info) {
    MvRefBlock const& b = info.block;
    MvPredFrame const& f = setup_.frame;
    MACROBLOCKD& xd = *xd_;
    xd.mi_row = b.mi_row;
    xd.mi_col = b.mi_col;
    xd.mi = &mi_grid_[unit_index(b.mi_row, b.mi_col)];
    MB_MODE_INFO* const m = xd.mi[0];
    if (f.enable_refmvbank) {
        if (banks_.ref_mv_hits < max_rmb_sb_hits) {
            BankBlock const where{
                .sb_size = setup_.sb_size,
                .mi_row = b.mi_row,
                .mi_col = b.mi_col,
                .size = b.size
            };
            if (b.is_inter) {
                update_ref_mv_bank(banks_, b.ref_frame, b.mv, b.cwp_idx, true, where);
                ++coverage.bank_updates;
            } else {
                update_ref_mv_count(banks_, setup_.sb_size, b.mi_row, b.mi_col, b.size);
            }
        } else {
            ++coverage.bank_hit_limit;
        }
        if (is_inter_block(m, SHARED_PART)) {
            av2_update_ref_mv_bank(cm_.get(), &xd, 1, m);
        } else {
            decide_rmb_unit_update_count(cm_.get(), &xd, m);
        }
    }
    if (b.is_inter && b.is_warp) {
        update_warp_param_bank(banks_, b.ref_frame, {b.warp, b.warp}, false);
    }
    if (is_inter_block(m, SHARED_PART)) {
        av2_update_warp_param_bank(cm_.get(), &xd, 0, m);
    }
    check_banks();
}

// The banks hold the same entries in the same order; hit counters agree while they matter.
void Scene::check_banks() {
    REF_MV_BANK const& theirs = xd_->ref_mv_bank;
    for (size_t list = 0; list < bank_refs_per_frame; ++list) {
        int const count = banks_.ref_mv_size[list];
        CHECK(count == theirs.rmb_count[list]);
        if (count != theirs.rmb_count[list]) {
            return;
        }
        for (int i = 0; i < count; ++i) {
            auto const ours_idx =
                static_cast<size_t>((banks_.ref_mv_start[list] + i) % ref_mv_bank_size);
            auto const their_idx =
                static_cast<size_t>((theirs.rmb_start_idx[list] + i) % ref_mv_bank_size);
            RefMvBankEntry const& entry = banks_.ref_mv[list][ours_idx];
            CANDIDATE_MV const& cand = theirs.rmb_buffer[list][their_idx];
            bool const compound = entry.key >= bank_refs_per_frame;
            bool const same = same_mv(entry.mv[0], cand.this_mv)
                              && (!compound || same_mv(entry.mv[1], cand.comp_mv))
                              && entry.cwp_idx == static_cast<uint8_t>(cand.cwp_idx);
            CHECK(same);
            if (!same) {
                std::println(stderr, "bank list {} entry {}", list, i);
                return;
            }
        }
    }
    WARP_PARAM_BANK const& their_warp = xd_->warp_param_bank;
    for (size_t ref = 0; ref < refs_per_frame; ++ref) {
        int const count = banks_.warp_size[ref];
        CHECK(count == their_warp.wpb_count[ref]);
        if (count != their_warp.wpb_count[ref]) {
            return;
        }
        for (int i = 0; i < count; ++i) {
            auto const ours_idx =
                static_cast<size_t>((banks_.warp_start[ref] + i) % warp_param_bank_size);
            auto const their_idx =
                static_cast<size_t>((their_warp.wpb_start_idx[ref] + i) % warp_param_bank_size);
            CHECK(
                std::ranges::equal(
                    banks_.warp[ref][ours_idx].params,
                    std::span(their_warp.wpb_buffer[ref][their_idx].wmmat, 6)
                )
            );
        }
    }
    CHECK(banks_.ref_mv_hits == theirs.rmb_sb_hits);
    CHECK(banks_.warp_hits == their_warp.wpb_sb_hits);
    if (banks_.ref_mv_hits < max_rmb_sb_hits) {
        CHECK(banks_.ref_mv_remain_hits == theirs.remain_hits);
        CHECK(banks_.ref_mv_unit_hits == theirs.rmb_unit_hits);
    }
}

void Scene::prepare_avm_block(MiTile const& tile, MvPredBlock const& block, int const avm_mode) {
    MACROBLOCKD& xd = *xd_;
    int const w4 = block_width_mi(block.size);
    int const h4 = block_height_mi(block.size);
    current_ = MB_MODE_INFO{};
    std::memset(&current_, 0, sizeof(current_));
    current_.sb_type[0] = static_cast<BLOCK_SIZE>(block.size);
    current_.sb_type[1] = static_cast<BLOCK_SIZE>(block.size);
    current_.mi_row_start = block.mi_row;
    current_.mi_col_start = block.mi_col;
    current_.mode = static_cast<PREDICTION_MODE>(avm_mode);
    current_.ref_frame[0] = static_cast<MV_REFERENCE_FRAME>(avm_ref(block.ref_frame[0]));
    current_.ref_frame[1] = static_cast<MV_REFERENCE_FRAME>(avm_ref(block.ref_frame[1]));
    current_.skip_mode = block.skip_mode ? 1 : 0;
    current_.use_intrabc[0] = block.use_intrabc ? 1 : 0;
    current_.use_intrabc[1] = current_.use_intrabc[0];
    current_.cwp_idx = CWP_EQUAL;
    for (int y = 0; y < h4 && block.mi_row + y < setup_.mi_rows; ++y) {
        for (int x = 0; x < w4 && block.mi_col + x < setup_.mi_cols; ++x) {
            mi_grid_[unit_index(block.mi_row + y, block.mi_col + x)] = &current_;
        }
    }
    xd.mi_row = block.mi_row;
    xd.mi_col = block.mi_col;
    // As set_mi_row_col.
    xd.mb_to_top_edge = -(block.mi_row * 32);
    xd.mb_to_bottom_edge = (setup_.mi_rows - h4 - block.mi_row) * 32;
    xd.mb_to_left_edge = -(block.mi_col * 32);
    xd.mb_to_right_edge = (setup_.mi_cols - w4 - block.mi_col) * 32;
    xd.width = static_cast<uint8_t>(w4);
    xd.height = static_cast<uint8_t>(h4);
    xd.up_available = block.mi_row > tile.row_start;
    xd.left_available = block.mi_col > tile.col_start;
    xd.mi = &mi_grid_[unit_index(block.mi_row, block.mi_col)];
    xd.submi = &submi_grid_[unit_index(block.mi_row, block.mi_col)];
}

void Scene::compare_stack(
    MvPredBlock const& block,
    MvStack const& ours,
    CANDIDATE_MV const* theirs,
    int const their_count,
    std::string_view const what
) {
    bool const compound = is_inter_ref_frame(block.ref_frame[1]);
    bool ok = ours.count == their_count;
    for (int i = 0; ok && i < ours.count; ++i) {
        MvCandidate const& o = ours.candidates[static_cast<size_t>(i)];
        CANDIDATE_MV const& t = theirs[i];
        ok = same_mv(o.mv[0], t.this_mv) && (!compound || same_mv(o.mv[1], t.comp_mv));
        if (ok && !block.use_intrabc) {
            ok = o.cwp_idx == static_cast<uint8_t>(t.cwp_idx);
        }
        // AVM records no offset for compound candidates and an offset for a single candidate
        // taken from a TIP neighbour; only single spatial offsets are ever read.
        if (ok && !compound && o.source != MvSource::TipNeighbour) {
            ok = o.row_offset == t.row_offset && o.col_offset == t.col_offset;
        }
    }
    CHECK(ok);
    if (!ok) {
        std::println(
            stderr,
            "{}: block ({}, {}) size {} refs {} {} intrabc {} skip {}: ours {} theirs {}",
            what,
            block.mi_row,
            block.mi_col,
            static_cast<int>(block.size),
            static_cast<int>(block.ref_frame[0]),
            static_cast<int>(block.ref_frame[1]),
            block.use_intrabc,
            block.skip_mode,
            ours.count,
            their_count
        );
        for (int i = 0; i < std::max(ours.count, their_count); ++i) {
            MvCandidate const& o = ours.candidates[static_cast<size_t>(std::min(i, 5))];
            CANDIDATE_MV const& t = theirs[std::min(i, 5)];
            std::println(
                stderr,
                "  {}: ours ({}, {}) ({}, {}) cwp {} off ({}, {}) src {} | theirs ({}, {}) ({}, "
                "{}) cwp {} off ({}, {})",
                i,
                o.mv[0].row,
                o.mv[0].col,
                o.mv[1].row,
                o.mv[1].col,
                o.cwp_idx,
                o.row_offset,
                o.col_offset,
                static_cast<int>(o.source),
                t.this_mv.as_mv.row,
                t.this_mv.as_mv.col,
                t.comp_mv.as_mv.row,
                t.comp_mv.as_mv.col,
                t.cwp_idx,
                t.row_offset,
                t.col_offset
            );
        }
    }
    for (int i = 0; i < ours.count; ++i) {
        ++coverage.sources[static_cast<size_t>(ours.candidates[static_cast<size_t>(i)].source)];
    }
    coverage.full_stack += ours.count == max_ref_mv_stack_size;
    CHECK(ours.count > 0); // the global candidates or the default block vectors always fill in
}

void Scene::check_warp_samples(MvPredBlock const& block) {
    WarpSamples const ours = find_warp_samples(block, setup_.frame, grid(), 0);
    std::array<int, 2 * least_squares_samples_max> pts{};
    std::array<int, 2 * least_squares_samples_max> pts_inref{};
    int const count = av2_findSamples(cm_.get(), xd_.get(), pts.data(), pts_inref.data(), 0);
    bool ok = ours.count == count;
    int32_t const row0 = block.mi_row * 32;
    int32_t const col0 = block.mi_col * 32;
    for (int i = 0; ok && i < count; ++i) {
        WarpSample const& s = ours.samples[static_cast<size_t>(i)];
        auto const n = static_cast<size_t>(2 * i);
        ok = s.src_col == pts[n] + col0 && s.src_row == pts[n + 1] + row0
             && s.dst_col == pts_inref[n] + col0 && s.dst_row == pts_inref[n + 1] + row0;
    }
    CHECK(ok);
    if (!ok) {
        std::println(
            stderr,
            "warp samples: block ({}, {}) size {}: ours {} theirs {}",
            block.mi_row,
            block.mi_col,
            static_cast<int>(block.size),
            ours.count,
            count
        );
    }
    coverage.warp_samples += count > 0;
    coverage.warp_samples_full += count == least_squares_samples_max;
    coverage.warp_samples_none += count == 0;
}

void Scene::test_block(MiTile const& tile, int const row, int const col, BlockSize const size) {
    MvPredFrame const& f = setup_.frame;
    int const tests = rng_.uniform(1, 2);
    for (int t = 0; t < tests; ++t) {
        if (f.enable_refmvbank && rng_.chance(30)) {
            random_banks();
        }
        MvPredBlock block{
            .mi_row = row,
            .mi_col = col,
            .size = size,
            .ref_frame = {RefFrame::None, RefFrame::None},
            .skip_mode = false,
            .use_intrabc = false,
            .derive_wrl = false,
            .tile = tile,
        };
        int const bw = block_width(size);
        int const bh = block_height(size);
        int avm_mode = static_cast<int>(PredictionMode::NewMv);
        bool second_drl = false;
        if (setup_.intra) {
            block.ref_frame = {RefFrame::Intra, RefFrame::None};
            block.use_intrabc = true;
            avm_mode = static_cast<int>(PredictionMode::Dc);
            ++coverage.intrabc;
            coverage.intrabc_large += bw > 32 && bh > 32; // where the spec would mix candidates
        } else {
            int const kind = rng_.uniform(0, 99);
            int const a = rng_.uniform(0, setup_.num_refs - 1);
            int const c = rng_.chance(15) ? a : rng_.uniform(a, setup_.num_refs - 1);
            if (kind < 40 || (kind >= 90 && !setup_.tip)) {
                block.ref_frame = {inter_ref(a), RefFrame::None};
                block.derive_wrl = bw >= 8 && bh >= 8;
                ++coverage.single;
            } else if (kind < 65) {
                block.ref_frame = {inter_ref(a), inter_ref(c)};
                ++coverage.compound;
                coverage.same_ref_compound += a == c;
            } else if (kind < 75) {
                block.ref_frame = {inter_ref(a), rng_.chance(70) ? inter_ref(c) : RefFrame::None};
                block.skip_mode = true;
                ++coverage.skip_mode;
            } else if (kind < 90) {
                block.ref_frame = {inter_ref(a), inter_ref(c)};
                avm_mode = static_cast<int>(PredictionMode::NearNearMv);
                second_drl = true;
                ++coverage.second_drl;
            } else {
                block.ref_frame = {RefFrame::Tip, RefFrame::None};
                ++coverage.tip_block;
            }
        }
        coverage.tile_edge += row == tile.row_start || col == tile.col_start
                              || row + block_height_mi(size) >= tile.row_end
                              || col + block_width_mi(size) >= tile.col_end;
        coverage.frame_edge += row + block_height_mi(size) >= setup_.mi_rows
                               || col + block_width_mi(size) >= setup_.mi_cols;
        coverage.sb_border += (row & (block_height_mi(setup_.sb_size) - 1)) == 0;
        ++coverage.block_sizes[static_cast<size_t>(size)];

        prepare_avm_block(tile, block, avm_mode);
        AV2_COMMON const* const cm = cm_.get();
        MACROBLOCKD* const xd = xd_.get();
        std::array<uint8_t, MODE_CTX_REF_FRAMES> counts{};
        auto stacks = std::make_unique<
            std::array<std::array<CANDIDATE_MV, MAX_REF_MV_STACK_SIZE>, MODE_CTX_REF_FRAMES>>();
        auto weights = std::make_unique<
            std::array<std::array<uint16_t, MAX_REF_MV_STACK_SIZE>, MODE_CTX_REF_FRAMES>>();
        std::array<int_mv, MODE_CTX_REF_FRAMES> global_mvs{};
        auto warps = std::make_unique<std::array<
            std::array<WARP_CANDIDATE, MAX_WARP_REF_CANDIDATES>,
            INTER_REFS_PER_FRAME>>();
        std::array<uint8_t, INTER_REFS_PER_FRAME> warp_counts{};
        av2_initialize_warp_wrl_list(
            reinterpret_cast<WARP_CANDIDATE(*)[MAX_WARP_REF_CANDIDATES]>(warps->data()),
            warp_counts.data()
        );
        std::array<MV_REFERENCE_FRAME, 2> rf{current_.ref_frame[0], current_.ref_frame[1]};
        MV_REFERENCE_FRAME const ref_type = av2_ref_frame_type(rf.data());
        av2_find_mv_refs(
            cm,
            xd,
            &current_,
            ref_type,
            counts.data(),
            reinterpret_cast<CANDIDATE_MV(*)[MAX_REF_MV_STACK_SIZE]>(stacks->data()),
            reinterpret_cast<uint16_t (*)[MAX_REF_MV_STACK_SIZE]>(weights->data()),
            nullptr,
            global_mvs.data(),
            reinterpret_cast<WARP_CANDIDATE(*)[MAX_WARP_REF_CANDIDATES]>(warps->data()),
            MAX_WARP_REF_CANDIDATES,
            warp_counts.data()
        );

        MvRefGrid const view = grid();
        if (second_drl) {
            for (size_t list = 0; list < 2; ++list) {
                MvPredBlock single = block;
                single.ref_frame = {block.ref_frame[list], RefFrame::None};
                MvStack const ours = find_mv_stack(single, f, view, field_, banks_);
                auto const ref = static_cast<size_t>(avm_ref(single.ref_frame[0]));
                compare_stack(single, ours, (*stacks)[ref].data(), counts[ref], "second drl");
            }
        } else {
            MvStack const ours = find_mv_stack(block, f, view, field_, banks_);
            if (block.skip_mode) {
                SKIP_MODE_MVP_LIST const& skip = xd->skip_mvp_candidate_list;
                compare_stack(block, ours, skip.ref_mv_stack, skip.ref_mv_count, "skip mode");
            } else {
                auto const ref = static_cast<size_t>(ref_type);
                compare_stack(block, ours, (*stacks)[ref].data(), counts[ref], "stack");
            }
            if (is_frame_ref(block.ref_frame[0]) && block.ref_frame[1] == RefFrame::None
                && !block.skip_mode) {
                CHECK(same_mv(ours.global_mvs[0], global_mvs[static_cast<size_t>(ref_type)]));
            }
            if (block.derive_wrl) {
                auto const ref = static_cast<size_t>(ref_type);
                // AVM leaves out the global model of a restricted reference, which the spec
                // lists as the identity; every slot still holds the same parameters, since the
                // unused slots start as the identity on both sides.
                bool const restricted = f.order_hints[ref] == restricted_order_hint;
                int const their_count = warp_counts[ref];
                bool ok = restricted ? ours.warp_count
                                               == std::min(their_count + 1, max_warp_ref_candidates)
                                           || ours.warp_count == max_warp_ref_candidates
                                     : ours.warp_count == their_count;
                coverage.restricted_warp += restricted && ours.warp_count != their_count;
                for (size_t i = 0; ok && i < max_warp_ref_candidates; ++i) {
                    ok = std::ranges::equal(
                        ours.warp_params[i].params,
                        std::span((*warps)[ref][i].wm_params.wmmat, 6)
                    );
                }
                for (int i = 0; i < ours.warp_count; ++i) {
                    ++coverage.warp_sources[static_cast<size_t>(
                        ours.warp_sources[static_cast<size_t>(i)]
                    )];
                }
                CHECK(ok);
                if (!ok) {
                    std::println(
                        stderr,
                        "warp list: block ({}, {}) size {}: ours {} theirs {}",
                        row,
                        col,
                        static_cast<int>(size),
                        ours.warp_count,
                        warp_counts[ref]
                    );
                }
                check_warp_samples(block);
            }
        }
        // The block is written later with its own mode info.
        for (int y = 0; y < block_height_mi(size) && row + y < setup_.mi_rows; ++y) {
            for (int x = 0; x < block_width_mi(size) && col + x < setup_.mi_cols; ++x) {
                mi_grid_[unit_index(row + y, col + x)] = nullptr;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Frames

std::vector<int> boundaries(Rng& rng, int const size, int const sb4) {
    std::vector<int> out{0};
    int const sbs = (size + sb4 - 1) / sb4;
    if (sbs > 1 && rng.chance(50)) {
        out.push_back(rng.uniform(1, sbs - 1) * sb4);
    }
    out.push_back(size);
    return out;
}

FrameSetup random_frame(Rng& rng, bool const intra) {
    FrameSetup s;
    s.intra = intra;
    std::array const sbs{BlockSize::Block64x64, BlockSize::Block128x128, BlockSize::Block256x256};
    s.sb_size = rng.pick(std::span<BlockSize const>(sbs));
    int const max_mi = s.sb_size == BlockSize::Block256x256 ? 96 : 64;
    s.mi_rows = 2 * rng.uniform(1, max_mi / 2);
    s.mi_cols = 2 * rng.uniform(1, max_mi / 2);
    int const sb4 = block_width_mi(s.sb_size);
    s.tile_rows = boundaries(rng, s.mi_rows, sb4);
    s.tile_cols = boundaries(rng, s.mi_cols, sb4);
    MvPredFrame& f = s.frame;
    f.mi_rows = s.mi_rows;
    f.mi_cols = s.mi_cols;
    f.sb_size = s.sb_size;
    f.order_hint = display_base + rng.uniform(0, 64);
    std::array const precisions{
        MvPrecision::EighthPel,
        MvPrecision::QuarterPel,
        MvPrecision::HalfPel,
        MvPrecision::OnePel,
    };
    f.frame_mv_precision = rng.pick(std::span<MvPrecision const>(precisions));
    f.enable_refmvbank = rng.chance(75);
    f.drl_reorder = static_cast<DrlReorder>(rng.uniform(0, 2));
    f.max_drl_bits_minus_1 = rng.uniform(0, 4);
    f.max_bvp_drl_bits_minus_1 = rng.uniform(0, 2);
    f.frame_is_intra = intra;
    if (intra) {
        s.num_refs = 1;
        return s;
    }
    f.use_ref_frame_mvs = rng.chance(70);
    f.enable_mv_traj = rng.chance(60);
    s.num_refs = rng.uniform(1, refs_per_frame);
    bool const low_delay = rng.chance(30);
    for (int r = 0; r < s.num_refs; ++r) {
        int const spread = rng.chance(20) ? 40 : 8;
        int hint = f.order_hint + rng.uniform(-spread, spread);
        if (low_delay) {
            hint = f.order_hint - rng.uniform(1, spread);
        }
        if (rng.chance(8)) {
            hint = restricted_order_hint;
        }
        f.order_hints[static_cast<size_t>(r)] = hint;
        int const distance = relative_dist(f.order_hint, hint);
        f.frame_distance[static_cast<size_t>(r)] =
            hint == restricted_order_hint ? -distance : distance;
    }
    // Closest references by order hint (spec 7.20, the reference frame update setup).
    for (int r = 0; r < s.num_refs; ++r) {
        int const hint = f.order_hints[static_cast<size_t>(r)];
        if (hint == restricted_order_hint) {
            continue;
        }
        if (hint < f.order_hint) {
            ++f.num_past_refs;
            if (f.orig_closest_past == RefFrame::None
                || f.order_hints[ref_index(f.orig_closest_past)] < hint) {
                f.orig_closest_past = inter_ref(r);
            }
        } else if (hint > f.order_hint) {
            ++f.num_future_refs;
            if (f.orig_closest_future == RefFrame::None
                || hint < f.order_hints[ref_index(f.orig_closest_future)]) {
                f.orig_closest_future = inter_ref(r);
            }
        }
    }
    // TIP references as spec 7.9.1 chooses them: the two nearest sides, or the two nearest
    // past references.
    bool const both = f.num_past_refs > 0 && f.num_future_refs > 0;
    if (rng.chance(50) && (both || f.num_past_refs >= 2)) {
        f.closest_past = f.orig_closest_past;
        if (both) {
            f.closest_future = f.orig_closest_future;
        } else {
            RefFrame second = RefFrame::None;
            for (int r = 0; r < s.num_refs; ++r) {
                int const hint = f.order_hints[static_cast<size_t>(r)];
                if (inter_ref(r) == f.closest_past || hint == restricted_order_hint
                    || hint >= f.order_hint || hint == f.order_hints[ref_index(f.closest_past)]) {
                    continue;
                }
                if (second == RefFrame::None || f.order_hints[ref_index(second)] < hint) {
                    second = inter_ref(r);
                }
            }
            f.closest_future = second;
        }
        s.tip = f.closest_future != RefFrame::None;
        if (!s.tip) {
            f.closest_past = RefFrame::None;
        }
        s.enable_tip_refinemv = rng.chance(50);
    }
    for (size_t r = 0; r < refs_per_frame; ++r) {
        int const kind = f.order_hints[r] == restricted_order_hint ? 0 : rng.uniform(0, 2);
        f.gm_type[r] = static_cast<WarpModelType>(kind);
        if (kind == 0) {
            f.gm_params[r] = default_warp_model;
            continue;
        }
        WarpModel model;
        model.params[0] = rng.uniform(-(1 << 20), 1 << 20) * 64;
        model.params[1] = rng.uniform(-(1 << 20), 1 << 20) * 64;
        model.params[2] = warpedmodel_one + (rng.uniform(-511, 511) * 64);
        model.params[3] = rng.uniform(-511, 511) * 64;
        model.params[4] = kind == 1 ? -model.params[3] : rng.uniform(-511, 511) * 64;
        model.params[5] =
            kind == 1 ? model.params[2] : warpedmodel_one + (rng.uniform(-511, 511) * 64);
        f.gm_params[r] = model;
    }
    return s;
}

void run_frames(int const frames, uint64_t const seed) {
    Rng rng(seed);
    for (int i = 0; i < frames; ++i) {
        FrameSetup setup = random_frame(rng, i % 6 == 5);
        ++coverage.sb_sizes[static_cast<size_t>(block_width_mi_log2(setup.sb_size) - 4)];
        Scene scene(std::move(setup), rng);
        scene.run();
    }
}

void report() {
    auto const& c = coverage;
    std::println(
        "mv_prediction: single {} compound {} same-ref {} tip {} skip {} second-drl {} intrabc {} "
        "(large {})",
        c.single,
        c.compound,
        c.same_ref_compound,
        c.tip_block,
        c.skip_mode,
        c.second_drl,
        c.intrabc,
        c.intrabc_large
    );
    std::println(
        "  sources: spatial {} tip {} temporal {} trajectory {} projected {} derived-traj {} "
        "derived-tip {} pair {} bank {} global {} mixed {} bv {}",
        c.sources[static_cast<size_t>(MvSource::Spatial)],
        c.sources[static_cast<size_t>(MvSource::TipNeighbour)],
        c.sources[static_cast<size_t>(MvSource::Temporal)],
        c.sources[static_cast<size_t>(MvSource::TemporalTrajectory)],
        c.sources[static_cast<size_t>(MvSource::DerivedProjected)],
        c.sources[static_cast<size_t>(MvSource::DerivedTrajectory)],
        c.sources[static_cast<size_t>(MvSource::DerivedTip)],
        c.sources[static_cast<size_t>(MvSource::DerivedPair)],
        c.sources[static_cast<size_t>(MvSource::Bank)],
        c.sources[static_cast<size_t>(MvSource::Global)],
        c.sources[static_cast<size_t>(MvSource::Mixed)],
        c.sources[static_cast<size_t>(MvSource::BlockVector)]
    );
    std::println(
        "  warp: corner {} neighbour {} bank {} global {} default {}; samples {} full {} none {}",
        c.warp_sources[static_cast<size_t>(WarpSource::Corner)],
        c.warp_sources[static_cast<size_t>(WarpSource::Neighbour)],
        c.warp_sources[static_cast<size_t>(WarpSource::Bank)],
        c.warp_sources[static_cast<size_t>(WarpSource::Global)],
        c.warp_sources[static_cast<size_t>(WarpSource::Default)],
        c.warp_samples,
        c.warp_samples_full,
        c.warp_samples_none
    );
    std::println(
        "  full {} tile-edge {} frame-edge {} sb-border {} bank-full {} bank-wrapped {} "
        "warp-bank-full {} bank-updates {} hit-limit {} restricted {} restricted-warp {}",
        c.full_stack,
        c.tile_edge,
        c.frame_edge,
        c.sb_border,
        c.bank_full,
        c.bank_wrapped,
        c.warp_bank_full,
        c.bank_updates,
        c.bank_hit_limit,
        c.restricted,
        c.restricted_warp
    );
    for (size_t s = 1; s < c.sources.size(); ++s) {
        CHECK(c.sources[s] > 0);
    }
    for (size_t s = 1; s < c.warp_sources.size(); ++s) {
        CHECK(c.warp_sources[s] > 0);
    }
    CHECK(c.single > 0 && c.compound > 0 && c.same_ref_compound > 0 && c.tip_block > 0);
    CHECK(c.skip_mode > 0 && c.second_drl > 0 && c.intrabc > 0 && c.intrabc_large > 0);
    CHECK(c.full_stack > 0 && c.tile_edge > 0 && c.frame_edge > 0);
    CHECK(c.sb_border > 0 && c.bank_full > 0 && c.bank_wrapped > 0 && c.warp_bank_full > 0);
    CHECK(c.warp_samples > 0 && c.warp_samples_full > 0 && c.warp_samples_none > 0);
    CHECK(c.bank_updates > 0 && c.restricted > 0 && c.restricted_warp > 0);
    CHECK(c.sb_sizes[0] > 0 && c.sb_sizes[1] > 0 && c.sb_sizes[2] > 0);
    for (size_t size = 0; size < c.block_sizes.size(); ++size) {
        CHECK(c.block_sizes[size] > 0);
        if (c.block_sizes[size] == 0) {
            std::println(stderr, "block size {} never tested", size);
        }
    }
}

} // namespace

int main() {
    run_frames(600, 57);
    report();
    return check_result();
}
