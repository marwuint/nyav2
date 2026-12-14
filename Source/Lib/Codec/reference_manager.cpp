#include "Codec/reference_manager.hpp"

#include "Codec/loop_filter.hpp"
#include "Codec/mode_info.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/stream_headers.hpp"
#include "Codec/tip_field.hpp"
#include "Codec/tpl.hpp"
#include "Codec/warp_search.hpp"
#include "Common/inter_mode.hpp"
#include "Common/order_hint.hpp"
#include "Entropy/frame_context.hpp"
#include "Inter/masks.hpp"
#include "Inter/motion_field.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <optional>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] MvPrecision inter_mv_precision(PictureFeatures const& features) {
    switch (features.inter_mv_precision) {
    case 0:
        return MvPrecision::OnePel;
    case 1:
        return MvPrecision::HalfPel;
    case 2:
        return MvPrecision::QuarterPel;
    default:
        break;
    }
    return MvPrecision::EighthPel;
}

} // namespace

ReferenceManager::ReferenceManager(SequenceControl const& sequence)
    : sequence_(sequence) {}

void ReferenceManager::start(PictureControl& picture, PoolPtr<ReferenceEntry> entry) {
    PicturePlan const& plan = picture.plan;
    if (plan.kind == PictureKind::ClosedKey) {
        // AV2 spec 5.4.7 and 5.18.3.3. Only a new coded video sequence changes the sequence header.
        header_ = make_sequence_header(
            sequence_,
            picture.screen_content,
            picture.cfl_filter,
            picture.intra_edges
        );
        // startCVS: no slot stays valid.
        entries_ = {};
        context_.slots = {};
        context_.olk_refresh = 0;
        open_key_ = false;
        uint32_t const mask = (1U << header_.inter.order_hint_bits) - 1;
        key_display_order_ = plan.display_order;
        key_order_hint_ = static_cast<uint32_t>(plan.display_order) & mask;
    } else if (open_key_ && plan.kind == PictureKind::Inter && !plan.leading) {
        // The first regular frame after an open loop key leaves only the slots the key and the
        // frames of its temporal unit refreshed (AV2 spec 5.18.2).
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (((context_.olk_refresh >> i) & 1U) == 0) {
                entries_[i].reset();
                context_.slots[i].reset();
            }
        }
        context_.olk_refresh = 0;
        open_key_ = false;
    }

    picture.qindex = assign_qp(
                         sequence_.rate_control,
                         {
                             .base_qp = picture.base_qp,
                             .type = picture.type,
                             .temporal_layer = picture.temporal_layer,
                             .bit_depth = sequence_.bit_depth,
                             .retained_q16 = tpl_retained_q16(picture.tpl),
                         }
    )
                         .qindex;
    FrameSetup& frame = picture.frame;
    frame.screen_sequence = header_.screen_content.screen_content_tools == SeqForce::PerFrame;
    picture.screen_content &= frame.screen_sequence;
    frame.allow_intrabc = sequence_.intrabc && picture.screen_content && picture.is_intra()
                          && sequence_.sequence_superblock_size != BlockSize::Block256x256;
    frame.copy_reorder = header_.inter.drl_reorder;
    frame.max_bvp_drl_bits = header_.inter.max_bvp_drl_bits;
    frame.context = context_;
    // get_disp_order_hint recovers it from its low bits and the slots' order hints.
    frame.order_hint =
        key_order_hint_ + static_cast<uint32_t>(plan.display_order - key_display_order_);
    frame.inter = {
        .mv_precision = inter_mv_precision(picture.features),
        .reference_select = false,
        .skip_mode_present = false,
        // The header derives the TIP pair with it, so it is set before the header is made.
        .use_ref_frame_mvs =
            picture.features.inter_ref_frame_mvs != 0 && header_.inter.enable_ref_frame_mvs,
        .global_motion = std::nullopt,
    };
    SequenceControl const& grid = sequence_.for_frame(picture.is_intra());
    FrameHeader const header = make_frame_header(grid, header_, picture, LoopFilterParams{});
    if (header.inter) {
        frame.derived = derive_references(header_, frame.context, header);
        DerivedReferences const& derived = frame.derived;
        // Neither choice changes what the decoder derives. A compound needs two references;
        // skip mode predicts from the first twice when there is one.
        frame.inter.reference_select =
            picture.features.inter_compound_count > 0 && derived.num_total_refs >= 2;
        frame.inter.skip_mode_present = picture.features.inter_skip_mode != 0;
        frame.cdf_sources = cdf_sources(derived);
    }

    for (size_t i = 0; i < plan.references.size(); ++i) {
        PoolRef<ReferenceEntry> const& held = entries_[plan.reference_slots[i]];
        // The plan named a slot that does not hold the picture.
        NY_ASSERT(static_cast<bool>(held) && held->display_order == plan.references[i]);
        picture.references.emplace_back(held);
    }
    if (header.inter) {
        find_primary_alternatives(picture, header);
    }
    entry->display_order = plan.display_order;
    picture.reference = std::move(entry).share();

    // What the reference frame update process (7.23) saves of the frame's header.
    ReferenceFrame saved;
    saved.counter = ++counter_;
    saved.frame_type = header.frame_type;
    saved.order_hint = static_cast<int32_t>(frame.order_hint);
    saved.frame_width = header.frame_width;
    saved.frame_height = header.frame_height;
    saved.immediate_output = header.immediate_output;
    saved.implicit_output = header.implicit_output;
    saved.base_q_idx = header.quantization.base_q_idx;
    saved.delta_q_u_ac = header.quantization.delta_q_u_ac;
    saved.delta_q_v_ac = header.quantization.delta_q_v_ac;
    if (header.inter) {
        saved.num_total_refs = frame.derived.num_total_refs;
        saved.saved_order_hints = frame.derived.order_hints;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (((header.refresh_frame_flags >> i) & 1U) != 0) {
            entries_[i] = picture.reference;
            context_.slots[i] = saved;
        }
    }
    if (plan.kind == PictureKind::OpenKey) {
        open_key_ = true;
        context_.olk_refresh = header.refresh_frame_flags;
    }
}

void ReferenceManager::finish() {
    entries_ = {};
}

std::inplace_vector<uint8_t, 2> ReferenceManager::cdf_sources(
    DerivedReferences const& derived
) const {
    std::inplace_vector<uint8_t, 2> sources;
    if (derived.primary_ref_frame == primary_ref_none || derived.disable_cross_frame_cdf_init) {
        return sources;
    }
    sources.push_back(derived.primary_ref_frame);
    uint8_t const blend = derived.primary_ref_frame == derived.derived_primary_ref_frame
                              ? derived.derived_secondary_ref_frame
                              : derived.derived_primary_ref_frame;
    if (sequence_.cdf_averaging == CdfAveraging::Frames && blend != primary_ref_none) {
        sources.push_back(blend);
    }
    return sources;
}

void ReferenceManager::find_primary_alternatives(
    PictureControl& picture,
    FrameHeader header
) const {
    FrameSetup& frame = picture.frame;
    DerivedReferences const& derived = frame.derived;
    uint8_t const level = picture.features.primary_ref_search;
    if (level == 0 || frame.cdf_sources.empty() || !header.inter) {
        return;
    }
    InterFrameParams& inter = *header.inter;
    // dav2d blends nothing for a signalled primary when the decoder derives no second choice
    // (Docs/avm-spec-divergences.md); then no other inter reference exists to signal anyway.
    if (sequence_.cdf_averaging == CdfAveraging::Frames
        && derived.derived_secondary_ref_frame == primary_ref_none) {
        return;
    }
    for (uint8_t ref = 0; ref < derived.num_total_refs; ++ref) {
        if (ref == derived.primary_ref_frame
            || (level == 1 && ref != derived.derived_secondary_ref_frame)) {
            continue;
        }
        // AVM searches the inter references (encoder.c, the primary_ref_frame loop). A frame
        // listed twice is one candidate.
        std::optional<ReferenceFrame> const& saved =
            frame.context.slots[static_cast<size_t>(derived.ref_frame_idx[ref])];
        auto const same_picture = [&](uint8_t const other) {
            return &*picture.references[other] == &*picture.references[ref];
        };
        bool repeated = same_picture(derived.primary_ref_frame);
        for (uint8_t earlier = 0; earlier < ref; ++earlier) {
            repeated = repeated || same_picture(earlier);
        }
        if (!saved || saved->frame_type != FrameType::Inter
            || derived.order_hints[ref] == restricted_order_hint || repeated) {
            continue;
        }
        inter.primary_ref_frame = ref;
        DerivedReferences const signalled = derive_references(header_, frame.context, header);
        frame.primary_alternatives.push_back({
            .ref = ref,
            .secondary = signalled.derived_secondary_ref_frame,
            .cdf_sources = cdf_sources(signalled),
        });
    }
}

void signal_primary_reference(PictureControl& picture, PrimaryAlternative const& choice) {
    FrameSetup& frame = picture.frame;
    frame.inter.primary_ref_frame = choice.ref;
    // set_primary_ref_frame_and_ctx with signal_primary_ref_frame: the signalled reference is
    // the derived one from here on.
    frame.derived.primary_ref_frame = choice.ref;
    frame.derived.derived_primary_ref_frame = choice.ref;
    frame.derived.derived_secondary_ref_frame = choice.secondary;
    frame.cdf_sources = choice.cdf_sources;
}

void load_cdfs(FrameContext& fc, PictureControl const& picture, std::span<uint8_t const> sources) {
    if (sources.empty()) {
        init_default(fc, picture.qindex, false);
        return;
    }
    fc = picture.references[sources[0]]->saved_cdfs();
    if (sources.size() > 1) {
        blend_cdfs(fc, picture.references[sources[1]]->saved_cdfs());
    }
}

void load_frame_cdfs(SequenceControl const& /*sequence*/, PictureControl& picture) {
    load_cdfs(*picture.coding->initial_cdfs, picture, picture.frame.cdf_sources);
}

void save_frame_cdfs(SequenceControl const& sequence, PictureControl& picture) {
    std::vector<FrameContext> const& tiles = picture.coding->tile_cdfs;
    FrameContext& saved = picture.reference->cdfs();
    if (sequence.cdf_averaging == CdfAveraging::Tiles) {
        average_tile_cdfs(saved, tiles, std::bit_width(tiles.size()) - 1);
    } else {
        saved = tiles.front();
    }
    reset_symbol_counters(saved);
}

namespace {

// REFMVS_LIMIT: the largest vector component 7.22 saves.
constexpr int32_t refmvs_limit = 2047;

// allowList of 7.22 for the 8x8 position at (`x`, `y`) of a wedge compound: a list is left
// out where the other has nearly all of the position's 64 weights.
[[nodiscard]] std::array<bool, 2> wedge_lists(
    BlockModeInfo const& block,
    int const x,
    int const y
) {
    std::array<MaskWeight, 64> weights{};
    wedge_mask_at(
        block.size,
        static_cast<int>(unsigned{block.wedge} & ~unsigned{wedge_sign_bit}),
        (unsigned{block.wedge} & unsigned{wedge_sign_bit}) != 0 ? 1 : 0,
        x,
        y,
        MaskView(weights.data(), 8, 8, 8)
    );
    auto const first = std::ranges::count_if(weights, [](MaskWeight m) {
        return m > 60;
    });
    auto const second = std::ranges::count_if(weights, [](MaskWeight m) {
        return m < 4;
    });
    if (first >= 60) {
        return {true, false};
    }
    return {second < 60, true};
}

// The motion 7.22 saves for the 8x8 position at luma sample (`x`, `y`), which `block` covers.
SavedMv saved_mv(
    ModeInfoGrid const& grid,
    BlockModeInfo const& block,
    FrameSetup const& frame,
    int const x,
    int const y
) {
    std::array<int, 2> refs{no_ref_frame, no_ref_frame};
    std::array<Mv, 2> mvs{};
    std::array<bool, 2> allowed{true, true};
    if (has_wedge(block)) {
        allowed = wedge_lists(block, x - (block.mi_col * 4), y - (block.mi_row * 4));
    }
    for (size_t list = 0; list < 2 && block.is_inter; ++list) {
        int const ref{block.ref_frame[list]};
        if (!is_inter_ref_frame(ref) || !allowed[list]) {
            continue;
        }
        Mv mv = block.mv[list];
        if (has_refined_mvs(block)) {
            // The decoder saves the refined pair (mvMethod 2).
            mv = grid.refined_mv(y / 4, x / 4)[list];
        } else if (
            block.inter_mode == PredictionMode::WarpNewMv
            || block.inter_mode == PredictionMode::WarpMv
        ) {
            mv = grid.mv_ref_grid().unit(y / 4, x / 4).sub_mv[list];
        } else if (block.inter_mode == PredictionMode::GlobalMv && frame.inter.global_motion) {
            // GLOBALMV projects at the 8x8 centre only for the temporal field.
            auto const& model = frame.inter.global_motion->models[static_cast<size_t>(ref)];
            if (model.type != GlobalMotionType::Identity) {
                mv = warp_sub_mv(WarpModel{model.params}, x, y);
            }
        }
        if (std::abs(mv.row) <= refmvs_limit && std::abs(mv.col) <= refmvs_limit) {
            refs[list] = ref;
            mvs[list] = mv;
        }
    }
    if (refs[0] != no_ref_frame && refs[1] == no_ref_frame) {
        refs[1] = refs[0];
        mvs[1] = mvs[0];
    } else if (refs[1] != no_ref_frame && refs[0] == no_ref_frame) {
        refs[0] = refs[1];
        mvs[0] = mvs[1];
    } else if (refs[0] != no_ref_frame) {
        auto const hint = [&](int ref) {
            return frame.derived.order_hints[static_cast<size_t>(ref)];
        };
        auto const current = static_cast<int32_t>(frame.order_hint);
        int const d0 = relative_dist(hint(refs[0]), current);
        int const d1 = relative_dist(hint(refs[1]), current);
        bool const swap = (d0 < 0 && d1 < 0) || (d0 > 0 && d1 > 0)
                              ? relative_dist(hint(refs[0]), hint(refs[1])) < 0
                              : d0 > 0 && d1 < 0;
        if (swap) {
            std::swap(refs[0], refs[1]);
            std::swap(mvs[0], mvs[1]);
        }
    }
    SavedMv saved;
    for (size_t list = 0; list < 2; ++list) {
        saved.ref_frame[list] = static_cast<RefFrame>(refs[list]);
        saved.mv[list] = {
            .row = compress_mv_component(mvs[list].row),
            .col = compress_mv_component(mvs[list].col),
        };
    }
    return saved;
}

} // namespace

void save_motion_field(SequenceControl const& sequence, PictureControl const& picture) {
    SavedMotionField& field = picture.reference->motion_field();
    auto& sides = picture.reference->partition_sides;
    sides.clear();
    // The sides are read by the refinement rule and by a joint partition net, whatever the
    // level of the rule.
    bool const sides_read =
        picture.features.partition_refinement != 0 || sequence.asks_partition_net();
    bool const save_sides = picture.plan.is_reference && sides_read;
    bool const save_history = picture.plan.is_reference && picture.features.temporal_reuse != 0
                              && !picture.is_intra() && !picture.scene_cut;
    auto& history = picture.reference->skip_history;
    history.reset(save_history ? sequence.width : 0, save_history ? sequence.height : 0);
    if (save_sides || save_history) {
        for (int y = 0; y < sequence.mi_rows; y += 4) {
            for (int x = 0; x < sequence.mi_cols; x += 4) {
                auto const* info = picture.coding->mode_info.find(PlaneGroup::Luma, y, x);
                NY_ASSERT(info != nullptr);
                int const w = block_width(info->size);
                int const h = block_height(info->size);
                if (save_sides) {
                    sides.push_back(static_cast<uint8_t>(std::min(w, h)));
                }
                int const ref{info->ref_frame[0]};
                if (save_history && info->is_inter && ref >= 0
                    && std::cmp_less(ref, picture.references.size())
                    && info->ref_frame[1] == no_ref_frame && (info->mi_col * 4) + w >= (x + 4) * 4
                    && (info->mi_row * 4) + h >= (y + 4) * 4) {
                    auto const& previous =
                        picture.references[static_cast<size_t>(ref)]->skip_history;
                    history.update(x * 4, y * 4, previous, info->mv[0], info->skip);
                }
            }
        }
    }
    FrameSetup const& frame = picture.frame;
    field.kind = picture.is_intra() ? SavedFrameKind::Intra : SavedFrameKind::Inter;
    field.frame_width = sequence.width;
    field.frame_height = sequence.height;
    field.order_hint = static_cast<int>(frame.order_hint);
    field.num_total_refs = frame.derived.num_total_refs;
    std::ranges::copy(frame.derived.order_hints, field.saved_order_hints.begin());
    // Intra blocks save no reference and no vector.
    std::ranges::fill(field.mvs, SavedMv{});
    if (!picture.is_intra()) {
        save_block_motion(
            picture.coding->mode_info,
            frame,
            field,
            picture.inter ? &picture.inter->prediction : nullptr,
            &picture.coding->motion_field
        );
    }
}

void save_block_motion(
    ModeInfoGrid const& grid,
    FrameSetup const& frame,
    SavedMotionField& field,
    MvPredFrame const* prediction,
    MotionField const* projected
) {
    // 7.22 runs for every block in decode order, and each block saves the 8x8 positions its
    // 8x8 steps start in. Of the blocks that save a position, the one that holds its bottom
    // right 4x4 comes last, so it is the one the field keeps.
    for (int y8 = 0; y8 < field.height8; ++y8) {
        for (int x8 = 0; x8 < field.width8; ++x8) {
            BlockModeInfo const* block = grid.find(PlaneGroup::Luma, (2 * y8) + 1, (2 * x8) + 1);
            NY_ASSERT(block != nullptr);
            // A TIP block stores its base vector for spatial prediction. For
            // temporal prediction, expand each 16x16 region to the two lists.
            BlockModeInfo expanded;
            if (block->ref_frame[0] == tip_frame || frame.inter.tip == TipFrameMode::AsOutput) {
                NY_ASSERT(prediction != nullptr && projected != nullptr);
                [[assume(prediction != nullptr && projected != nullptr)]];
                bool const output = frame.inter.tip == TipFrameMode::AsOutput;
                auto const origin = [output](int pos8, int base4) {
                    return output ? (pos8 / 2) * 2
                                  : (base4 + ((((2 * pos8) + 1 - base4) / 4) * 4)) / 2;
                };
                expanded.is_inter = true;
                expanded.ref_frame = {
                    static_cast<int8_t>(prediction->closest_past),
                    static_cast<int8_t>(prediction->closest_future),
                };
                expanded.mv = tip_vectors(
                    *prediction,
                    *projected,
                    origin(y8, block->mi_row),
                    origin(x8, block->mi_col),
                    output ? Mv{} : block->mv[0]
                );
                block = &expanded;
            }
            field.mvs
                [(static_cast<size_t>(y8) * static_cast<size_t>(field.width8))
                 + static_cast<size_t>(x8)] = saved_mv(grid, *block, frame, x8 * 8, y8 * 8);
        }
    }
}

} // namespace nyav2
