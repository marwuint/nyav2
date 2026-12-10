#include "Codec/reference_manager.hpp"

#include "Codec/loop_filter.hpp"
#include "Codec/rate_control.hpp"
#include "Codec/stream_headers.hpp"
#include "Entropy/frame_context.hpp"

#include <algorithm>
#include <bit>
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
    : sequence_(sequence)
    , header_(make_sequence_header(sequence)) {}

void ReferenceManager::start(PictureControl& picture, PoolPtr<ReferenceEntry> entry) {
    PicturePlan const& plan = picture.plan;
    if (plan.kind == PictureKind::ClosedKey) {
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
                             .type = picture.type,
                             .temporal_layer = picture.temporal_layer,
                             .bit_depth = sequence_.bit_depth,
                         }
    )
                         .qindex;
    FrameSetup& frame = picture.frame;
    frame.context = context_;
    // get_disp_order_hint recovers it from its low bits and the slots' order hints.
    frame.order_hint =
        key_order_hint_ + static_cast<uint32_t>(plan.display_order - key_display_order_);
    frame.inter = {
        .mv_precision = inter_mv_precision(picture.features),
        .reference_select = false,
        .skip_mode_present = false,
        .use_ref_frame_mvs = false,
    };
    FrameHeader const header = make_frame_header(sequence_, header_, picture, LoopFilterParams{});
    if (header.inter) {
        frame.derived = derive_references(header_, frame.context, header);
        DerivedReferences const& derived = frame.derived;
        // Neither choice changes what the decoder derives. A compound needs two references;
        // skip mode predicts from the first twice when there is one.
        frame.inter.reference_select =
            picture.features.inter_compound_count > 0 && derived.num_total_refs >= 2;
        frame.inter.skip_mode_present = picture.features.inter_skip_mode != 0;
        if (derived.primary_ref_frame != primary_ref_none
            && !derived.disable_cross_frame_cdf_init) {
            frame.cdf_sources.push_back(derived.primary_ref_frame);
            uint8_t const blend = derived.primary_ref_frame == derived.derived_primary_ref_frame
                                      ? derived.derived_secondary_ref_frame
                                      : derived.derived_primary_ref_frame;
            if (sequence_.cdf_averaging == CdfAveraging::Frames && blend != primary_ref_none) {
                frame.cdf_sources.push_back(blend);
            }
        }
    }

    for (size_t i = 0; i < plan.references.size(); ++i) {
        PoolRef<ReferenceEntry> const& held = entries_[plan.reference_slots[i]];
        // The plan named a slot that does not hold the picture.
        NY_ASSERT(static_cast<bool>(held) && held->display_order == plan.references[i]);
        picture.references.emplace_back(held);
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

void load_frame_cdfs(SequenceControl const& /*sequence*/, PictureControl& picture) {
    FrameContext& fc = *picture.coding->initial_cdfs;
    std::inplace_vector<uint8_t, 2> const& sources = picture.frame.cdf_sources;
    if (sources.empty()) {
        init_default(fc, picture.qindex, false);
        return;
    }
    fc = picture.references[sources[0]]->saved_cdfs();
    if (sources.size() > 1) {
        blend_cdfs(fc, picture.references[sources[1]]->saved_cdfs());
    }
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

void save_motion_field(SequenceControl const& sequence, PictureControl const& picture) {
    SavedMotionField& field = picture.reference->motion_field();
    FrameSetup const& frame = picture.frame;
    field.kind = picture.is_intra() ? SavedFrameKind::Intra : SavedFrameKind::Inter;
    field.frame_width = sequence.width;
    field.frame_height = sequence.height;
    field.order_hint = static_cast<int>(frame.order_hint);
    field.num_total_refs = frame.derived.num_total_refs;
    std::ranges::copy(frame.derived.order_hints, field.saved_order_hints.begin());
    // Intra blocks save no reference and no vector.
    std::ranges::fill(field.mvs, SavedMv{});
}

} // namespace nyav2
