// Copyright (c) 2021, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Derived from avm: av2/encoder/bitstream.c (write_uncompressed_header and the encode_* and
// write_* functions it calls), av2/common/tile_common.{c,h} (tile limits and scaling factors)
#include "Bitstream/frame_header.hpp"

#include "Common/div_lut.hpp"
#include "Common/qindex.hpp"
#include "Common/syntax_limits.hpp"
#include "Globals/contracts.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <utility>

namespace nyav2 {

namespace {

using Error = std::unexpected<std::string_view>;

constexpr uint32_t gdf_min_size = 128; // GDF_MIN_SIZE
constexpr int ccso_offset_idx_max = 7; // tu(7)
constexpr uint32_t max_tile_width = 4096; // MAX_TILE_WIDTH
constexpr uint32_t max_tile_area = 4096 * 2304; // MAX_TILE_AREA
constexpr int max_long_term_refs = 7; // num_key_ref_frames is f(3)
constexpr int delta_q_bits = 7; // su(7) of read_delta_q
constexpr int8_t max_delta_q = 63;

// Tile_Width_Scaling_Factor and Tile_Area_Scaling_Factor [seq_tier][seq_level_idx] for the
// defined levels 0..21 (AVM av2_tile_width_scaling_factor, av2_tile_area_scaling_factor).
constexpr auto tile_width_scaling_factor =
    std::to_array<std::array<uint32_t, defined_level_count>>({
        {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8},
        {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16},
    });
constexpr auto tile_area_scaling_factor = std::to_array<std::array<uint32_t, defined_level_count>>({
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16},
    {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 16, 16, 16, 16, 32, 32, 32, 32},
});

// CCSO_Quant_Sz[ccso_scale_idx][ccso_quant_idx], AV2 spec 7.19.
constexpr auto ccso_quant_size = std::to_array<std::array<uint16_t, 4>>({
    {16, 8, 32, 0},
    {56, 40, 64, 128},
    {48, 24, 96, 192},
    {80, 112, 160, 256},
});

// --- Derived values ----------------------------------------------------------------------------

bool is_key_obu(ObuType const type) {
    return type == ObuType::ClosedLoopKey || type == ObuType::OpenLoopKey;
}

bool is_tile_group_obu(ObuType const type) {
    return type == ObuType::RegularTileGroup || type == ObuType::LeadingTileGroup;
}

int num_planes(SequenceHeader const& sequence) {
    return sequence.chroma_format == ChromaFormat::Yuv400 ? 1 : 3;
}

// Max(SubsamplingX, SubsamplingY) of the chroma planes.
int max_chroma_subsampling(SequenceHeader const& sequence) {
    return sequence.chroma_format == ChromaFormat::Yuv444 ? 0 : 1;
}

int subsampling_y(SequenceHeader const& sequence) {
    ChromaFormat const format = sequence.chroma_format;
    return format == ChromaFormat::Yuv420 || format == ChromaFormat::Yuv400 ? 1 : 0;
}

// Mi_Width_Log2[get_seq_sb_size()]
int seq_sb_mi_log2(SequenceHeader const& sequence) {
    return 4 + static_cast<int>(sequence.partition.sb_size);
}

uint32_t mi_count(uint32_t const samples) {
    return 2 * ((samples + 7) >> 3U);
}

bool frame_size_override(SequenceHeader const& sequence, FrameHeader const& frame) {
    return frame.frame_width != sequence.max_frame_width
           || frame.frame_height != sequence.max_frame_height;
}

int max_segment_count(SequenceHeader const& sequence) {
    return sequence.segment.enable_ext_seg ? max_segments : max_segments / 2;
}

bool same_features(SegmentFeatures const& a, SegmentFeatures const& b) {
    return a.alt_q == b.alt_q && a.skip == b.skip && a.global_mv == b.global_mv;
}

bool same_features(
    std::array<SegmentFeatures, max_segments> const& a,
    std::array<SegmentFeatures, max_segments> const& b
) {
    return std::ranges::equal(a, b, [](SegmentFeatures const& x, SegmentFeatures const& y) {
        return same_features(x, y);
    });
}

// LosslessArray[segmentId], AV2 spec 5.18.2, with get_qindex(1, segmentId) of 7.12.2.
bool segment_is_lossless(SequenceHeader const& sequence, FrameHeader const& frame, int const id) {
    QuantizationParams const& q = frame.quantization;
    int qindex = q.base_q_idx;
    if (frame.segmentation) {
        std::optional<int16_t> const alt_q =
            frame.segmentation->segments[static_cast<size_t>(id)].alt_q;
        if (alt_q) {
            qindex = std::clamp(qindex + *alt_q, 0, max_qindex(sequence.bit_depth));
        }
    }
    TransformQuantEntropyTools const& base = sequence.transform_quant_entropy;
    return qindex == 0 && !frame.delta_q_res && q.delta_q_y_dc + base.base_y_dc_delta_q <= 0
           && q.delta_q_u_dc + base.base_uv_dc_delta_q <= 0
           && q.delta_q_v_dc + base.base_uv_dc_delta_q <= 0
           && q.delta_q_u_ac + base.base_uv_ac_delta_q <= 0
           && q.delta_q_v_ac + base.base_uv_ac_delta_q <= 0;
}

// CodedLossless
bool coded_lossless(SequenceHeader const& sequence, FrameHeader const& frame) {
    for (int id = 0; id < max_segment_count(sequence); ++id) {
        if (!segment_is_lossless(sequence, frame, id)) {
            return false;
        }
    }
    return true;
}

// --- Frame forms -------------------------------------------------------------------------------

bool is_tip_obu(ObuType const type) {
    return type == ObuType::RegularTip || type == ObuType::LeadingTip;
}

bool is_sef_obu(ObuType const type) {
    return type == ObuType::RegularSef || type == ObuType::LeadingSef;
}

// IsRegular
bool is_regular_obu(ObuType const type) {
    switch (type) {
    case ObuType::OpenLoopKey:
    case ObuType::RegularTileGroup:
    case ObuType::RegularTip:
    case ObuType::RegularSef:
    case ObuType::Switch:
    case ObuType::RasFrame:
    case ObuType::BridgeFrame:
        return true;
    default:
        return false;
    }
}

// FrameIsIntra
bool frame_is_intra(FrameHeader const& frame) {
    return frame.frame_type == FrameType::Key || frame.frame_type == FrameType::IntraOnly;
}

bool is_switch(FrameHeader const& frame) {
    return frame.frame_type == FrameType::Switch;
}

bool restricted_switch(FrameHeader const& frame) {
    return is_switch(frame) && frame.inter && frame.inter->restricted_prediction_switch;
}

// The inter parameters of a frame its caller knows to be inter, and the TIP parameters of a
// frame it knows to use TIP. clang-tidy cannot read the contracts, so its optional access check
// is silenced here and nowhere else.
InterFrameParams const& inter_of(FrameHeader const& frame) NY_PRE(frame.inter.has_value()) {
    return *frame.inter; // NOLINT(bugprone-unchecked-optional-access)
}

TipParams const& tip_of(InterFrameParams const& inter) NY_PRE(inter.tip.has_value()) {
    return *inter.tip; // NOLINT(bugprone-unchecked-optional-access)
}

// ref_frame_idx[ref] for a reference index that is set (ClosestPast and the TIP references are -1
// for none).
uint8_t slot_of(DerivedReferences const& derived, int const ref) NY_PRE(
    ref >= 0 && ref < derived.num_total_refs
) {
    return derived.ref_frame_idx[static_cast<size_t>(ref)];
}

// TipFrameMode == TIP_FRAME_AS_OUTPUT
bool tip_output(FrameHeader const& frame) {
    return frame.inter && frame.inter->tip && frame.inter->tip->mode == TipFrameMode::AsOutput;
}

bool bru_inactive(FrameHeader const& frame) {
    return frame.inter && frame.inter->bru && frame.inter->bru->inactive;
}

// A TIP output frame and a frame with bru_inactive end their header after the film grain
// config: no tile data follows.
bool header_only(FrameHeader const& frame) {
    return tip_output(frame) || bru_inactive(frame);
}

// Mi_Width_Log2[SbSize]: intra frames of a 256x256 sequence use 128x128 superblocks.
int frame_sb_mi_log2(SequenceHeader const& sequence, FrameHeader const& frame) {
    return frame_is_intra(frame) ? std::min(seq_sb_mi_log2(sequence), 5) : seq_sb_mi_log2(sequence);
}

// EnableTipOutput
bool tip_output_enabled(SequenceHeader const& sequence) {
    return sequence.inter.tip == TipMode::Enabled;
}

// ActiveNumRefFrames
int active_num_ref_frames(SequenceHeader const& sequence) {
    return std::min(refs_per_frame, int{sequence.inter.num_ref_frames});
}

// --- Reference state, AV2 spec 5.18.2, 7.7 and 7.8 ---------------------------------------------

constexpr int dist_weight_bits = 6; // DIST_WEIGHT_BITS
constexpr int decay_dist_cap = 6; // DECAY_DIST_CAP
constexpr std::array<int, decay_dist_cap + 1> dist_score_lookup{0, 64, 96, 112, 120, 124, 126};
constexpr int32_t max_display_order_hint = pow2(29); // 1 << (DISPLAY_ORDER_HINT_BITS - 1)

// MLayerDependencyMap[curr][ref] of the sequence header.
bool mlayer_depends(LayerConfig const& layers, int const curr, int const ref) {
    if (layers.mlayer_dependency) {
        return (*layers.mlayer_dependency)[static_cast<size_t>(curr)][static_cast<size_t>(ref)];
    }
    return ref <= curr && std::cmp_less_equal(curr, layers.max_mlayer_id);
}

// TLayerDependencyMap[m][curr][ref] of the sequence header.
bool tlayer_depends(LayerConfig const& layers, int const m, int const curr, int const ref) {
    if (layers.tlayer_dependency) {
        return layers.tlayer_dependency
            ->map[static_cast<size_t>(m)][static_cast<size_t>(curr)][static_cast<size_t>(ref)];
    }
    return ref <= curr && std::cmp_less_equal(curr, layers.max_tlayer_id)
           && std::cmp_less_equal(m, layers.max_mlayer_id);
}

// MLayerPresenceMap[mlayer][ref] of the sequence header.
bool mlayer_present(LayerConfig const& layers, int const mlayer, int const ref) {
    std::array<std::array<bool, max_num_mlayers>, max_num_mlayers> presence{};
    for (int m = 0; m <= mlayer; ++m) {
        for (int r = 0; r < max_num_mlayers; ++r) {
            if (m != r && !mlayer_depends(layers, m, r)) {
                continue;
            }
            auto& row = presence[static_cast<size_t>(m)];
            row[static_cast<size_t>(r)] = true;
            for (int d = 0; d < r; ++d) {
                row[static_cast<size_t>(d)] =
                    row[static_cast<size_t>(d)]
                    || presence[static_cast<size_t>(r)][static_cast<size_t>(d)];
            }
        }
    }
    return presence[static_cast<size_t>(mlayer)][static_cast<size_t>(ref)];
}

// get_relative_dist(a, b), AV2 spec 5.18.3.1.
int relative_dist(int32_t const a, int32_t const b) {
    if (a == restricted_order_hint && b == restricted_order_hint) {
        return 0;
    }
    if (a == restricted_order_hint) {
        return 127;
    }
    if (b == restricted_order_hint) {
        return -127;
    }
    return static_cast<int>(std::clamp<int64_t>(int64_t{a} - b, -127, 127));
}

// FloorLog2(RefFrameWidth * RefFrameHeight)
int area_log2(ReferenceFrame const& ref) {
    return std::bit_width(uint64_t{ref.frame_width} * ref.frame_height) - 1;
}

// The reference slots as a header reads them: a restricted switch frame first marks every slot
// of an embedded layer it can see (MLayerPresenceMap[RefMLayerId[i]][obu_mlayer_id]) as
// restricted.
class References {
  public:
    References(
        SequenceHeader const& sequence,
        FrameHeaderContext const& context,
        bool const restrict_all
    )
        : sequence_(sequence)
        , context_(context)
        , restrict_all_(restrict_all) {}

    [[nodiscard]] int count() const {
        return sequence_.inter.num_ref_frames;
    }

    // RefValid
    [[nodiscard]] bool valid(int const slot) const {
        return slot < count() && context_.slots[static_cast<size_t>(slot)].has_value();
    }

    [[nodiscard]] ReferenceFrame const& at(int const slot) const NY_PRE(valid(slot)) {
        // The contract is the check clang-tidy cannot read.
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        return *context_.slots[static_cast<size_t>(slot)];
    }

    // RefOrderHint
    [[nodiscard]] int32_t order_hint(int const slot) const NY_PRE(valid(slot)) {
        ReferenceFrame const& ref = at(slot);
        int const mlayer = context_.layers.mlayer_id;
        if (restrict_all_ && mlayer_present(sequence_.layers, ref.mlayer_id, mlayer)) {
            return restricted_order_hint;
        }
        return ref.order_hint;
    }

    [[nodiscard]] bool restricted(int const slot) const {
        return order_hint(slot) == restricted_order_hint;
    }

    // TLayerDependencyMap and MLayerDependencyMap allow the current OBU to use the slot.
    [[nodiscard]] bool dependent(int const slot) const NY_PRE(valid(slot)) {
        FrameLayerIds const& layers = context_.layers;
        ReferenceFrame const& ref = at(slot);
        return tlayer_depends(sequence_.layers, layers.mlayer_id, layers.tlayer_id, ref.tlayer_id)
               && mlayer_depends(sequence_.layers, layers.mlayer_id, ref.mlayer_id);
    }

    // first_slot_with_ref
    [[nodiscard]] bool first_slot_with_ref(int const slot) const {
        if (!valid(slot)) {
            return false;
        }
        for (int j = 0; j < slot; ++j) {
            if (valid(j) && at(j).counter == at(slot).counter) {
                return false;
            }
        }
        return true;
    }

  private:
    SequenceHeader const& sequence_;
    FrameHeaderContext const& context_;
    bool restrict_all_;
};

References references(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    return References{sequence, context, restricted_switch(frame)};
}

// get_disp_order_hint() for OrderHintLsbs `lsbs`, without the restricted switch case.
uint32_t display_order_hint(
    SequenceHeader const& sequence,
    References const& refs,
    uint32_t const lsbs
) {
    int32_t max_disp = 0;
    for (int i = 0; i < refs.count(); ++i) {
        if (refs.valid(i) && refs.dependent(i)
            && (refs.at(i).implicit_output || refs.at(i).immediate_output)) {
            max_disp = std::max(max_disp, refs.order_hint(i));
        }
    }
    int const bits = sequence.inter.order_hint_bits;
    int64_t const offset = int64_t{max_disp} - pow2(bits - 1) - lsbs;
    uint64_t disp = lsbs;
    if (offset >= 0) {
        // offset >> bits, which is not negative here.
        uint64_t const periods = (static_cast<uint64_t>(offset) >> static_cast<unsigned>(bits)) + 1;
        disp += periods << static_cast<unsigned>(bits);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(disp, UINT32_MAX));
}

uint32_t order_hint_mask(SequenceHeader const& sequence) {
    return (1U << sequence.inter.order_hint_bits) - 1;
}

// The OrderHint get_disp_order_hint gives the frame's order_hint lsbs.
uint32_t frame_display_order_hint(
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame
) {
    uint32_t const lsbs = frame.order_hint & order_hint_mask(sequence);
    if (frame.obu_type == ObuType::ClosedLoopKey || restricted_switch(frame)) {
        return lsbs;
    }
    return display_order_hint(sequence, refs, lsbs);
}

// AllowedFrames
uint32_t allowed_frames(FrameHeaderContext const& context, FrameHeader const& frame) {
    if (context.in_olk_temporal_unit && is_regular_obu(frame.obu_type)) {
        return context.olk_refresh;
    }
    return UINT32_MAX;
}

bool slot_allowed(uint32_t const allowed, int const slot) {
    return ((allowed >> static_cast<unsigned>(slot)) & 1U) != 0;
}

// ref_frame_idx[0..NumTotalRefs)
struct RefList {
    int count = 0;
    std::array<uint8_t, refs_per_frame> slots{};
};

// valid_ref_frame_size(1, slot)
bool valid_ref_frame_size(ReferenceFrame const& ref, uint32_t const width, uint32_t const height) {
    return 2 * uint64_t{width} >= ref.frame_width && 2 * uint64_t{height} >= ref.frame_height
           && width <= 16 * uint64_t{ref.frame_width} && height <= 16 * uint64_t{ref.frame_height};
}

// One distinct reference get_ref_frames ranks.
struct RankedRef {
    int slot = 0;
    int32_t score = 0;
    int32_t order_hint = 0;
    int distance = 0;
    int base_q_idx = 0;
    int mlayer = 0;
};

// get_unmapped_ref(qThresh)
int unmapped_ref(std::span<RankedRef const> const ranked, int const q_thresh) {
    int past = 0;
    int future = 0;
    int max_past = 0;
    int max_future = 0;
    int past_idx = 0;
    int future_idx = 0;
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (ranked[i].base_q_idx < q_thresh) {
            continue;
        }
        int const d = ranked[i].distance;
        if (d > 0) {
            if (d > max_past) {
                max_past = d;
                past_idx = static_cast<int>(i);
            }
            ++past;
        } else if (d < 0) {
            if (-d > max_future) {
                max_future = -d;
                future_idx = static_cast<int>(i);
            }
            ++future;
        }
    }
    if (past != future) {
        return past > future ? past_idx : future_idx;
    }
    if (past > 0) {
        return max_past >= max_future ? past_idx : future_idx;
    }
    return -1;
}

// The get ref frames process, AV2 spec 7.7, for a frame of `width` x `height` (checkRes 1) or
// of any size (checkRes 0).
RefList implicit_ref_list(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    References const& refs,
    FrameHeader const& frame,
    std::optional<std::pair<uint32_t, uint32_t>> const size
) {
    auto const order_hint = static_cast<int32_t>(frame.order_hint);
    uint32_t const allowed = allowed_frames(context, frame);
    int const mlayer = context.layers.mlayer_id;
    std::array<std::optional<int32_t>, num_ref_frames> map_order_hint{};
    int32_t max_disp = 0;
    for (int i = 0; i < refs.count(); ++i) {
        if (!refs.first_slot_with_ref(i) || refs.restricted(i) || !slot_allowed(allowed, i)
            || !refs.dependent(i)) {
            continue;
        }
        ReferenceFrame const& ref = refs.at(i);
        if (!size || valid_ref_frame_size(ref, size->first, size->second)) {
            map_order_hint[static_cast<size_t>(i)] = ref.order_hint;
        }
        max_disp = std::max(max_disp, ref.order_hint);
    }
    std::array<RankedRef, num_ref_frames> storage{};
    size_t ranked_count = 0;
    int min_q = 0;
    int max_q = 0;
    for (int i = 0; i < refs.count(); ++i) {
        std::optional<int32_t> const d = map_order_hint[static_cast<size_t>(i)];
        if (!d) {
            continue;
        }
        ReferenceFrame const& ref = refs.at(i);
        int const q = ref.base_q_idx;
        int const disp_diff = relative_dist(order_hint, *d);
        int const t_dist = std::abs(disp_diff) + mlayer - ref.mlayer_id;
        int32_t score =
            max_disp > order_hint
                ? (t_dist * pow2(dist_weight_bits)) + q
                : dist_score_lookup[static_cast<size_t>(std::min(t_dist, decay_dist_cap))]
                      + std::max(t_dist - decay_dist_cap, 0) + q;
        score -= area_log2(ref) * 32;
        std::span<RankedRef const> const ranked{storage.data(), ranked_count};
        bool const known = std::ranges::any_of(ranked, [&](RankedRef const& r) {
            return r.order_hint == *d && r.score == score
                   && std::cmp_equal(r.mlayer, ref.mlayer_id);
        });
        if (known) {
            continue;
        }
        min_q = ranked_count == 0 ? q : std::min(q, min_q);
        max_q = ranked_count == 0 ? q : std::max(q, max_q);
        storage[ranked_count++] = RankedRef{
            .slot = i,
            .score = score,
            .order_hint = *d,
            .distance = disp_diff,
            .base_q_idx = q,
            .mlayer = ref.mlayer_id,
        };
    }
    std::span<RankedRef> const ranked{storage.data(), ranked_count};
    if (std::cmp_greater(ranked_count, refs_per_frame)) {
        int const unmapped = unmapped_ref(ranked, (max_q + min_q + 1) / 2);
        if (unmapped >= 0) {
            ranked[static_cast<size_t>(unmapped)].score = INT32_MAX;
        }
    }
    // bubble_sort_ref_scores: stable, so equal scores keep their slot order.
    std::ranges::stable_sort(ranked, {}, &RankedRef::score);
    RefList list;
    int const active = active_num_ref_frames(sequence);
    list.count = std::min(static_cast<int>(ranked_count), active);
    for (size_t i = 0; std::cmp_less(i, list.count); ++i) {
        list.slots[i] = static_cast<uint8_t>(ranked[i].slot);
    }
    if (size) {
        for (int i = 0; i < refs.count() && list.count < active; ++i) {
            if (refs.valid(i) && refs.restricted(i) && refs.dependent(i)
                && slot_allowed(allowed, i)) {
                list.slots[static_cast<size_t>(list.count++)] = static_cast<uint8_t>(i);
            }
        }
    }
    return list;
}

RefList explicit_ref_list(std::vector<uint8_t> const& slots) {
    RefList list;
    list.count = static_cast<int>(slots.size());
    std::ranges::copy(slots, list.slots.begin());
    return list;
}

// ref_frame_idx as frame_size_with_refs() reads it: before the frame size is known.
RefList size_ref_list(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    References const& refs,
    FrameHeader const& frame
) {
    InterFrameParams const& inter = inter_of(frame);
    if (inter.ref_frame_idx) {
        return explicit_ref_list(*inter.ref_frame_idx);
    }
    return implicit_ref_list(sequence, context, refs, frame, std::nullopt);
}

// The final ref_frame_idx of an inter frame.
RefList ref_list(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    References const& refs,
    FrameHeader const& frame
) {
    InterFrameParams const& inter = inter_of(frame);
    if (inter.ref_frame_idx) {
        return explicit_ref_list(*inter.ref_frame_idx);
    }
    return implicit_ref_list(
        sequence,
        context,
        refs,
        frame,
        std::pair{frame.frame_width, frame.frame_height}
    );
}

// is_ref_better(refDisp, bestDisp, refRatio, bestRatio)
bool is_ref_better(
    int32_t const order_hint,
    int32_t const ref_disp,
    int32_t const best_disp,
    int const ref_ratio,
    int const best_ratio
) {
    int const d0 = std::abs(relative_dist(order_hint, ref_disp)) - (ref_ratio * 2);
    int const d1 = std::abs(relative_dist(order_hint, best_disp)) - (best_ratio * 2);
    return d0 < d1 || (d0 == d1 && relative_dist(ref_disp, best_disp) > 0);
}

// ClosestPast and ClosestFuture as motion_field_estimation() sets them (AV2 spec 7.9.1), from
// the references sorted by order hint.
void tip_references(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences& derived
) {
    int const total = derived.num_total_refs;
    auto const hint = [&](int const ref) {
        return derived.order_hints[static_cast<size_t>(ref)];
    };
    std::array<int, refs_per_frame> sort_ref{};
    std::ranges::iota(sort_ref, 0);
    for (size_t i = 0; std::cmp_less(i, total); ++i) {
        for (size_t j = i + 1; std::cmp_less(j, total); ++j) {
            if (relative_dist(hint(sort_ref[j]), hint(sort_ref[i])) < 0) {
                std::swap(sort_ref[i], sort_ref[j]);
            }
        }
    }
    auto const order_hint = static_cast<int32_t>(frame.order_hint);
    int cur_idx = -1;
    for (int i = 0; i < total; ++i) {
        if (relative_dist(hint(sort_ref[static_cast<size_t>(i)]), order_hint) >= 0) {
            break;
        }
        cur_idx = i;
    }
    // MotionFieldStackCount: topo_sort_refs visits every reference that is not restricted.
    int const stack_count = static_cast<int>(std::ranges::count_if(
        std::span{derived.order_hints}.first(static_cast<size_t>(total)),
        [](int32_t const h) {
            return h != restricted_order_hint;
        }
    ));
    if (stack_count < 2) {
        derived.tip_past = derived.closest_past;
        derived.tip_future = derived.closest_future;
        return;
    }
    bool const both = derived.num_future_refs > 0 && derived.num_past_refs > 0;
    if (sequence.inter.tip != TipMode::Disabled && (both || derived.num_past_refs >= 2)) {
        derived.tip_past = static_cast<int8_t>(sort_ref[static_cast<size_t>(cur_idx)]);
        derived.tip_future =
            static_cast<int8_t>(sort_ref[static_cast<size_t>(both ? cur_idx + 1 : cur_idx - 1)]);
    } else {
        derived.tip_past = -1;
        derived.tip_future = -1;
    }
}

// choose_primary_secondary_ref_frame() and set_primary_ref_frame_and_ctx(), and the reference
// lists of 7.8, for the frame's final base_q_idx.
DerivedReferences derive(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    References const refs = references(sequence, context, frame);
    RefList const list = ref_list(sequence, context, refs, frame);
    DerivedReferences derived;
    auto const order_hint = static_cast<int32_t>(frame.order_hint);
    derived.num_total_refs = static_cast<uint8_t>(list.count);
    derived.ref_frame_idx = list.slots;
    for (int i = 0; i < list.count; ++i) {
        auto const at = static_cast<size_t>(i);
        int const slot = list.slots[at];
        derived.order_hints[at] = refs.order_hint(slot);
        if (refs.restricted(slot)) {
            continue;
        }
        int const dist = relative_dist(order_hint, refs.order_hint(slot));
        auto const hint = [&](int const ref) {
            return refs.order_hint(list.slots[static_cast<size_t>(ref)]);
        };
        if (dist > 0) {
            ++derived.num_past_refs;
            if (derived.closest_past < 0
                || dist < relative_dist(order_hint, hint(derived.closest_past))) {
                derived.closest_past = static_cast<int8_t>(i);
            }
        } else if (dist < 0) {
            ++derived.num_future_refs;
            if (derived.furthest_future < 0 || hint(derived.furthest_future) < hint(i)) {
                derived.furthest_future = static_cast<int8_t>(i);
            }
            if (derived.closest_future < 0 || hint(i) < hint(derived.closest_future)) {
                derived.closest_future = static_cast<int8_t>(i);
            }
        }
    }

    InterFrameParams const& inter = inter_of(frame);
    if (inter.use_ref_frame_mvs) {
        tip_references(sequence, frame, derived);
    }
    uint8_t primary = primary_ref_none;
    uint8_t secondary = primary_ref_none;
    if (!is_switch(frame)) {
        int primary_qp_diff = 512;
        int secondary_qp_diff = 512;
        int32_t primary_d = 0;
        int32_t secondary_d = 0;
        int primary_ratio = 0;
        int secondary_ratio = 0;
        for (int i = 0; i < list.count; ++i) {
            int const slot = list.slots[static_cast<size_t>(i)];
            ReferenceFrame const& ref = refs.at(slot);
            if (ref.frame_type != FrameType::Inter || !refs.first_slot_with_ref(slot)
                || refs.restricted(slot)) {
                continue;
            }
            int32_t const d = ref.order_hint;
            int const ratio = area_log2(ref);
            int const qp_diff = std::abs(ref.base_q_idx - frame.quantization.base_q_idx);
            if (qp_diff < primary_qp_diff
                || (qp_diff == primary_qp_diff
                    && is_ref_better(order_hint, d, primary_d, ratio, primary_ratio))) {
                secondary = primary;
                secondary_qp_diff = primary_qp_diff;
                secondary_d = primary_d;
                secondary_ratio = primary_ratio;
                primary = static_cast<uint8_t>(i);
                primary_qp_diff = qp_diff;
                primary_d = d;
                primary_ratio = ratio;
            } else if (
                qp_diff < secondary_qp_diff
                || (qp_diff == secondary_qp_diff
                    && is_ref_better(order_hint, d, secondary_d, ratio, secondary_ratio))
            ) {
                secondary = static_cast<uint8_t>(i);
                secondary_qp_diff = qp_diff;
                secondary_d = d;
                secondary_ratio = ratio;
            }
        }
        if (inter.primary_ref_frame == primary_ref_none) {
            primary = primary_ref_none;
            secondary = primary_ref_none;
        } else if (
            inter.primary_ref_frame != primary_ref_choose && inter.primary_ref_frame != primary
        ) {
            if (secondary == primary_ref_none || secondary == inter.primary_ref_frame) {
                secondary = primary;
            }
            primary = inter.primary_ref_frame;
        }
    }
    derived.derived_secondary_ref_frame = secondary;
    derived.primary_ref_frame =
        inter.primary_ref_frame == primary_ref_choose ? primary : inter.primary_ref_frame;
    derived.derived_primary_ref_frame = primary;
    derived.disable_cross_frame_cdf_init = inter.disable_cross_frame_cdf_init;
    if (primary == primary_ref_none || derived.primary_ref_frame == primary_ref_none) {
        derived.primary_ref_frame = primary_ref_none;
        derived.derived_primary_ref_frame = primary_ref_none;
        derived.disable_cross_frame_cdf_init = true;
    }
    return derived;
}

// --- Global motion, AV2 spec 5.18.9 ------------------------------------------------------------

// Round2Signed on 64 bits, n >= 1.
int64_t round2_signed_64(int64_t const x, int const n) {
    uint64_t const half = uint64_t{1} << static_cast<unsigned>(n - 1);
    auto const magnitude = static_cast<uint64_t>(x < 0 ? -x : x);
    auto const rounded = static_cast<int64_t>((magnitude + half) >> static_cast<unsigned>(n));
    return x < 0 ? -rounded : rounded;
}

// The coding of gm_params[idx] (read_global_param): WARPEDMODEL_PREC_BITS - precBits, the
// largest coded magnitude (GM_TRANS_MAX or GM_ALPHA_MAX) and the default value.
struct GmParamCoding {
    int prec_diff = 0;
    int max = 0;
    int32_t center = 0;
};

GmParamCoding gm_param_coding(int const idx) {
    bool const translation = idx < 2;
    int const prec_bits = translation ? 3 : 10; // GM_TRANS_PREC_BITS, GM_ALPHA_PREC_BITS
    return GmParamCoding{
        .prec_diff = 16 - prec_bits, // WARPEDMODEL_PREC_BITS - precBits
        .max = translation ? pow2(14) - 1 : pow2(9) - 1, // GM_TRANS_MAX, GM_ALPHA_MAX
        .center = default_warp_params[static_cast<size_t>(idx)],
    };
}

// scale_warp_model(baseParams, baseDistance, dist), with resolve_divisor (7.13.3.22). Both
// distances come from get_relative_dist, which clamps to 127, so resolve_divisor never takes its
// rounding branch for n > DIV_LUT_BITS.
WarpParams scale_warp_model(WarpParams const& base, int base_distance, int dist) NY_PRE(
    std::abs(base_distance) < (1 << detail::div_lut_bits)
) {
    if (base_distance == 0) {
        return default_warp_params;
    }
    if (base_distance < 0) {
        base_distance = -base_distance;
        dist = -dist;
    }
    int const n = std::bit_width(static_cast<unsigned>(base_distance)) - 1;
    int const e = base_distance - pow2(n);
    int const f = e * pow2(detail::div_lut_bits - n);
    int const div_shift = n + detail::div_lut_prec_bits;
    int64_t const div_factor = detail::div_lut[static_cast<size_t>(f)];
    constexpr int64_t limit = pow2(22) - 1;
    WarpParams params{};
    for (size_t i = 0; i < params.size(); ++i) {
        GmParamCoding const coding = gm_param_coding(static_cast<int>(i));
        int64_t const input = std::clamp<int64_t>(int64_t{base[i]} - coding.center, -limit, limit);
        int64_t const scaled = round2_signed_64(input * div_factor, div_shift);
        int64_t const output = std::clamp<int64_t>(
            round2_signed_64(scaled * dist, coding.prec_diff),
            -coding.max,
            coding.max
        );
        params[i] = static_cast<int32_t>(coding.center + (output * pow2(coding.prec_diff)));
    }
    return params;
}

// The base model and distance global_motion_params() scales the prediction of each model from.
struct GmBase {
    WarpParams params = default_warp_params;
    int distance = 1;
};

GmBase gm_base(
    References const& refs,
    DerivedReferences const& derived,
    GlobalMotionParams const& gm
) {
    GmBase base;
    if (gm.our_ref == derived.num_total_refs) {
        return base;
    }
    ReferenceFrame const& ref = refs.at(derived.ref_frame_idx[gm.our_ref]);
    if (ref.num_total_refs == 0) {
        return base;
    }
    base.params = ref.saved_gm_params[gm.their_ref];
    base.distance =
        relative_dist(derived.order_hints[gm.our_ref], ref.saved_order_hints[gm.their_ref]);
    return base;
}

// Whether global_motion_params() reads a model for reference `ref`: not at distance 0 and not
// restricted.
bool gm_model_signaled(FrameHeader const& frame, DerivedReferences const& derived, int const ref) {
    int32_t const hint = derived.order_hints[static_cast<size_t>(ref)];
    return relative_dist(static_cast<int32_t>(frame.order_hint), hint) != 0
           && hint != restricted_order_hint;
}

// gm_params[idx] is (x << precDiff) + center for x in [-mx, mx].
bool gm_param_codable(WarpParams const& params, int const idx) {
    GmParamCoding const coding = gm_param_coding(idx);
    int64_t const offset = int64_t{params[static_cast<size_t>(idx)]} - coding.center;
    int64_t const step = pow2(coding.prec_diff);
    return offset % step == 0 && std::abs(offset / step) <= coding.max;
}

// The parameters read_global_param reads for a model type, in reading order.
std::span<int const> gm_coded_params(GlobalMotionType const type) {
    static constexpr std::array<int, 6> order{2, 3, 4, 5, 0, 1};
    static constexpr std::array<int, 4> rot_zoom_order{2, 3, 0, 1};
    switch (type) {
    case GlobalMotionType::Affine:
        return order;
    case GlobalMotionType::RotZoom:
        return rot_zoom_order;
    default:
        return {};
    }
}

// --- Frame filter sources, AV2 spec 5.20.10.6 --------------------------------------------------

constexpr int frame_filter_slots = 64; // matchIndices are below 64

// What search_frame_filters finds for a plane: the classes of the frame's own plane and the
// reference filters, in search order.
struct FrameFilterSources {
    int num_classes = 1;
    bool nopcw = true; // lr_tools_disable[0][RESTORE_PC_WIENER]
    int num_ref_filters = 0;
    std::array<WienerNsCoeffs, frame_filter_slots> ref_filters{};
};

FrameFilterSources frame_filter_sources(
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame,
    DerivedReferences const* const derived,
    int const plane,
    int const num_classes
) {
    auto const& tools = sequence.filter.restoration;
    FrameFilterSources sources;
    sources.num_classes = num_classes;
    sources.nopcw = !tools || tools->disable_pc_wiener;
    int const min_pc_wiener = plane > 0 || sources.nopcw ? 0 : 16;
    int const max_ref_filters = (sources.nopcw ? 16 : 64) - num_classes - min_pc_wiener;
    if (derived == nullptr || is_switch(frame)) {
        return sources;
    }
    for (size_t ref = 0; ref < derived->num_total_refs; ++ref) {
        if (derived->order_hints[ref] == restricted_order_hint) {
            continue;
        }
        ReferenceFrame const& slot = refs.at(derived->ref_frame_idx[ref]);
        for (int check = 0; check < (plane > 0 ? 2 : 1); ++check) {
            int const check_plane = check == 0 ? plane : 3 - plane;
            auto const& filters = slot.frame_filters[static_cast<size_t>(check_plane)];
            if (!filters) {
                continue;
            }
            int const count = plane == 0 ? filters->num_classes : 1;
            for (int i = 0; i < count && sources.num_ref_filters < max_ref_filters; ++i) {
                sources.ref_filters[static_cast<size_t>(sources.num_ref_filters++)] =
                    filters->classes[static_cast<size_t>(i)].coeffs;
            }
        }
    }
    return sources;
}

// The frame filters temporal_pred_flag copies from reference `ref`, or nothing when the reference
// has none for the plane (RefFrameFiltersOn[refIdx][refPlane] is 0).
std::optional<WienerNsFrameFilters> temporal_frame_filters(
    ReferenceFrame const& ref,
    int const plane
) {
    auto const& own = ref.frame_filters[static_cast<size_t>(plane)];
    auto const& source =
        plane > 0 && !own ? ref.frame_filters[static_cast<size_t>(3 - plane)] : own;
    if (!source) {
        return std::nullopt;
    }
    WienerNsFrameFilters copy;
    copy.num_classes = plane == 0 ? source->num_classes : 1;
    for (size_t c = 0; c < copy.num_classes; ++c) {
        copy.classes[c].coeffs = source->classes[c].coeffs;
    }
    return copy;
}

// --- Tiles, AV2 spec 5.18.7.2 to 5.18.7.7 ------------------------------------------------------

// tile_log2(blkSize, target)
int tile_log2(uint32_t const block, uint32_t const target) {
    int k = 0;
    while ((uint64_t{block} << static_cast<unsigned>(k)) < target) {
        ++k;
    }
    return k;
}

// The limits tile_params() derives before reading any syntax.
struct TileLimits {
    uint32_t mi_cols = 0;
    uint32_t mi_rows = 0;
    uint32_t sb_cols = 0;
    uint32_t sb_rows = 0;
    uint32_t max_width_sb = 0;
    int min_log2_cols = 0;
    int max_log2_cols = 0;
    int max_log2_rows = 0;
    int min_log2_tiles = 0;
};

TileLimits tile_limits(SequenceHeader const& sequence, FrameHeader const& frame) {
    TileLimits limits;
    limits.mi_cols = mi_count(frame.frame_width);
    limits.mi_rows = mi_count(frame.frame_height);
    auto const sb_shift = static_cast<unsigned>(frame_sb_mi_log2(sequence, frame));
    uint32_t const sb4x4 = 1U << sb_shift;
    limits.sb_cols = (limits.mi_cols + sb4x4 - 1) >> sb_shift;
    limits.sb_rows = (limits.mi_rows + sb4x4 - 1) >> sb_shift;
    uint32_t max_area_sb = limits.sb_cols * limits.sb_rows;
    limits.max_width_sb = limits.sb_cols;
    if (sequence.level_idx != max_parameters_level) {
        size_t const tier = sequence.tier == Tier::High ? 1 : 0;
        size_t const level = sequence.level_idx;
        limits.max_width_sb =
            (tile_width_scaling_factor[tier][level] * max_tile_width) >> (sb_shift + 4);
        max_area_sb =
            (tile_area_scaling_factor[tier][level] * max_tile_area) >> ((2 * (sb_shift + 2)) + 2);
    }
    limits.min_log2_cols = tile_log2(limits.max_width_sb, limits.sb_cols);
    limits.max_log2_cols = tile_log2(1, std::min<uint32_t>(limits.sb_cols, max_tile_cols));
    limits.max_log2_rows = tile_log2(1, std::min<uint32_t>(limits.sb_rows, max_tile_rows));
    limits.min_log2_tiles =
        std::max(limits.min_log2_cols, tile_log2(max_area_sb, limits.sb_rows * limits.sb_cols));
    return limits;
}

// The tile grid a decoder derives: TileCols, TileRows, their log2 and MiColStarts/MiRowStarts.
struct TileLayout {
    int cols = 0;
    int rows = 0;
    int cols_log2 = 0;
    int rows_log2 = 0;
    std::array<uint32_t, max_tile_cols + 1> mi_col_starts{};
    std::array<uint32_t, max_tile_rows + 1> mi_row_starts{};

    [[nodiscard]] int count() const {
        return cols * rows;
    }
};

// uniform_spacing(tileLog2, mis, sbSize): superblock starts, written to `starts`, and the count.
int uniform_spacing(
    int const tile_log2_count,
    uint32_t const mis,
    int const sb_mi_log2,
    auto& starts
) {
    auto const shift = static_cast<unsigned>(sb_mi_log2);
    uint32_t const sbs = (mis + (1U << shift) - 1) >> shift;
    uint32_t const full_sbs = mis >> shift;
    uint32_t const tile_sb = full_sbs >> static_cast<unsigned>(tile_log2_count);
    uint32_t const extra_sbs =
        tile_sb == 0 ? sbs : full_sbs - (tile_sb << static_cast<unsigned>(tile_log2_count));
    uint32_t start = 0;
    int i = 0;
    for (; std::cmp_less(i, 1U << static_cast<unsigned>(tile_log2_count)) && start < sbs; ++i) {
        starts[static_cast<size_t>(i)] = start;
        start += tile_sb + (std::cmp_less(i, extra_sbs) ? 1 : 0);
    }
    return i;
}

// The row log2 range of uniform spacing once the column count is known.
int min_log2_tile_rows(TileLimits const& limits, int const cols_log2) {
    return std::max(limits.min_log2_tiles - cols_log2, 0);
}

// MaxTileHeightSb of explicit spacing.
uint32_t max_tile_height_sb(TileLimits const& limits, uint32_t const widest_sb) {
    uint32_t area = limits.sb_rows * limits.sb_cols;
    if (limits.min_log2_tiles > 0) {
        area >>= static_cast<unsigned>(limits.min_log2_tiles + 1);
    }
    return std::max<uint32_t>(area / widest_sb, 1);
}

std::expected<TileLayout, std::string_view> uniform_layout(
    SequenceHeader const& sequence,
    TileLimits const& limits,
    UniformTileSpacing const& spacing
) {
    auto const in_range = [](int const value, int const min, int const max) {
        return value >= min && value <= std::max(min, max);
    };
    if (!in_range(spacing.cols_log2, limits.min_log2_cols, limits.max_log2_cols)) {
        return Error{"uniform TileColsLog2 outside [minLog2TileCols, maxLog2TileCols]"};
    }
    TileLayout layout;
    int const sb_mi_log2 = seq_sb_mi_log2(sequence);
    std::array<uint32_t, max_tile_cols> starts{};
    layout.cols = uniform_spacing(spacing.cols_log2, limits.mi_cols, sb_mi_log2, starts);
    layout.cols_log2 = tile_log2(1, static_cast<uint32_t>(layout.cols));
    for (size_t i = 0; std::cmp_less(i, layout.cols); ++i) {
        layout.mi_col_starts[i] = starts[i] << static_cast<unsigned>(sb_mi_log2);
    }
    int const min_rows = min_log2_tile_rows(limits, layout.cols_log2);
    if (!in_range(spacing.rows_log2, min_rows, limits.max_log2_rows)) {
        return Error{"uniform TileRowsLog2 outside [minLog2TileRows, maxLog2TileRows]"};
    }
    layout.rows = uniform_spacing(spacing.rows_log2, limits.mi_rows, sb_mi_log2, starts);
    layout.rows_log2 = tile_log2(1, static_cast<uint32_t>(layout.rows));
    for (size_t i = 0; std::cmp_less(i, layout.rows); ++i) {
        layout.mi_row_starts[i] = starts[i] << static_cast<unsigned>(sb_mi_log2);
    }
    return layout;
}

// Fills `mi_starts` from `sizes` and checks them against the explicit spacing limits.
std::expected<void, std::string_view> explicit_starts(
    std::span<uint32_t const> const sizes,
    uint32_t const total_sb,
    uint32_t const max_size_sb,
    int const max_count,
    int const sb_mi_log2,
    std::span<uint32_t> const mi_starts
) {
    if (sizes.empty() || std::cmp_greater(sizes.size(), max_count)) {
        return Error{"TileCols and TileRows must be in [1, MAX_TILE_COLS or MAX_TILE_ROWS]"};
    }
    uint32_t start = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (start >= total_sb || sizes[i] < 1
            || sizes[i] > std::min(total_sb - start, max_size_sb)) {
            return Error{"explicit tile size outside ns() range"};
        }
        mi_starts[i] = start << static_cast<unsigned>(sb_mi_log2);
        start += sizes[i];
    }
    if (start != total_sb) {
        return Error{"explicit tile sizes must add up to the frame in superblocks"};
    }
    return {};
}

std::expected<TileLayout, std::string_view> explicit_layout(
    int const sb_mi_log2,
    TileLimits const& limits,
    ExplicitTileSpacing const& spacing
) {
    TileLayout layout;
    std::span<uint32_t const> const widths = spacing.col_widths_sb;
    auto const cols_ok = explicit_starts(
        widths,
        limits.sb_cols,
        limits.max_width_sb,
        max_tile_cols,
        sb_mi_log2,
        layout.mi_col_starts
    );
    if (!cols_ok) {
        return Error{cols_ok.error()};
    }
    uint32_t const widest = std::ranges::max(widths);
    auto const rows_ok = explicit_starts(
        spacing.row_heights_sb,
        limits.sb_rows,
        max_tile_height_sb(limits, widest),
        max_tile_rows,
        sb_mi_log2,
        layout.mi_row_starts
    );
    if (!rows_ok) {
        return Error{rows_ok.error()};
    }
    layout.cols = static_cast<int>(widths.size());
    layout.rows = static_cast<int>(spacing.row_heights_sb.size());
    layout.cols_log2 = tile_log2(1, static_cast<uint32_t>(layout.cols));
    layout.rows_log2 = tile_log2(1, static_cast<uint32_t>(layout.rows));
    return layout;
}

std::expected<TileLayout, std::string_view> tile_layout(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TileLimits const limits = tile_limits(sequence, frame);
    auto layout = std::visit(
        [&](auto const& spacing) {
            if constexpr (std::is_same_v<std::decay_t<decltype(spacing)>, UniformTileSpacing>) {
                return uniform_layout(sequence, limits, spacing);
            } else {
                return explicit_layout(frame_sb_mi_log2(sequence, frame), limits, spacing);
            }
        },
        frame.tile_info.spacing
    );
    if (layout) {
        layout->mi_col_starts[static_cast<size_t>(layout->cols)] = limits.mi_cols;
        layout->mi_row_starts[static_cast<size_t>(layout->rows)] = limits.mi_rows;
    }
    return layout;
}

// context_update_tile_id is read only when CDFs are not averaged across tiles.
bool context_update_tile_id_signaled(SequenceHeader const& sequence, TileLayout const& layout) {
    return layout.count() > 1
           && sequence.transform_quant_entropy.cdf_averaging != CdfAveraging::Tiles;
}

// --- Filter syntax helpers ---------------------------------------------------------------------

// Whether gdf_params() reads gdf_per_block, AV2 spec 5.18.7.9. AVM reads it when its count of
// GDF blocks over all tiles exceeds 1 (init_gdf); a second tile always makes the frame wider or
// taller than one block, so the two conditions agree.
bool gdf_per_block_signaled(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    uint32_t const sb_width = 1U << static_cast<unsigned>(frame_sb_mi_log2(sequence, frame) + 2);
    uint32_t block = std::max(sb_width, gdf_min_size);
    if (sequence.filter.gdf_unit_matches_sb_size) {
        block = sb_width;
    } else if (sb_width == 64) {
        uint32_t starts = 0;
        for (size_t i = 0; std::cmp_less(i, layout.cols); ++i) {
            starts |= layout.mi_col_starts[i];
        }
        for (size_t i = 0; std::cmp_less(i, layout.rows); ++i) {
            starts |= layout.mi_row_starts[i];
        }
        if ((starts & 16U) != 0) {
            block = 64;
        }
    }
    return mi_count(frame.frame_width) * mi_size > block
           || mi_count(frame.frame_height) * mi_size > block
           || (sequence.filter.disable_loopfilters_across_tiles && layout.count() > 1);
}

// indexToTool of lr_params(): RESTORE_NONE, the tools lr_tools_disable leaves on, and
// RESTORE_SWITCHABLE when at least two tools are on.
struct RestorationTools {
    std::array<RestorationType, 4> tools{};
    int count = 0; // n of tool_index ns(n)
};

RestorationTools restoration_tools(LoopRestorationTools const& disable, int const plane) {
    RestorationTools result;
    result.tools[0] = RestorationType::None;
    int tools_count = 1;
    if (plane == 0 && !disable.disable_pc_wiener) {
        result.tools[static_cast<size_t>(tools_count++)] = RestorationType::PcWiener;
    }
    bool const nonsep_off =
        plane == 0 ? disable.disable_wiener_nonsep : disable.disable_chroma_wiener_nonsep;
    if (!nonsep_off) {
        result.tools[static_cast<size_t>(tools_count++)] = RestorationType::WienerNonsep;
    }
    bool const allow_switchable = tools_count > 2;
    result.tools[static_cast<size_t>(tools_count)] = RestorationType::Switchable;
    result.count = tools_count + (allow_switchable ? 1 : 0);
    return result;
}

std::span<RestorationType const> restoration_choices(RestorationTools const& tools) {
    return std::span{tools.tools}.first(static_cast<size_t>(tools.count));
}

bool restoration_allowed(RestorationTools const& tools, RestorationType const type) {
    return std::ranges::contains(restoration_choices(tools), type);
}

// tool_index of `type`: its position among the tools lr_tools_disable leaves on.
uint32_t restoration_index(RestorationTools const& tools, RestorationType const type) NY_PRE(
    restoration_allowed(tools, type)
) {
    std::span<RestorationType const> const choices = restoration_choices(tools);
    return static_cast<uint32_t>(std::ranges::find(choices, type) - choices.begin());
}

bool plane_uses_restoration(FrameHeader const& frame, int const first, int const last) {
    for (int plane = first; plane <= last; ++plane) {
        if (frame.restoration.types[static_cast<size_t>(plane)] != RestorationType::None) {
            return true;
        }
    }
    return false;
}

// The shifts lr_luma_* and lr_chroma_* can express for the frame's superblock size.
bool restoration_shift_allowed(int const sb_mi_log2, uint8_t const shift) {
    // Every superblock size codes use_half_size, 128x128 and smaller add use_max_size, and
    // 64x64 adds use_quarter_size (5.18.7.11).
    switch (sb_mi_log2) {
    case 4:
        return shift <= 3;
    case 5:
        return shift <= 2;
    default:
        return shift <= 1;
    }
}

int ccso_used_offset_count(CcsoPlaneParams const& params) {
    int const intervals = params.bo_only ? 1 : ccso_input_interval - (params.edge_clf ? 1 : 0);
    return intervals * intervals * static_cast<int>(1U << params.max_band_log2);
}

bool ccso_edge_clf_signaled(CcsoPlaneParams const& params) {
    return !params.bo_only && ccso_quant_size[params.scale_idx][params.quant_idx] != 0;
}

// --- Writer, AV2 spec 5.18 ---------------------------------------------------------------------

// Frame type, long term ids, output flags, order hint and the primary reference signalling of
// AV2 spec 5.18.2.
void write_frame_type_and_order(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (sequence.single_picture_header) {
        return;
    }
    if (frame.obu_type == ObuType::Switch) {
        writer.put_bit(inter_of(frame).restricted_prediction_switch);
    } else if (is_tile_group_obu(frame.obu_type)) {
        writer.put_bit(frame.frame_type == FrameType::Inter); // frame_is_inter
    }
    int const lt_bits = sequence.inter.long_term_frame_id_bits;
    if (frame.frame_type == FrameType::Key) {
        writer.put_literal(frame.long_term_id ? *frame.long_term_id + 1U : 0U, lt_bits);
    }
    if (frame.obu_type == ObuType::OpenLoopKey && lt_bits != 0) {
        writer.put_literal(static_cast<uint32_t>(frame.ref_long_term_ids.size()), 3);
        for (uint8_t const id : frame.ref_long_term_ids) {
            writer.put_literal(id, lt_bits);
        }
    }
    if (frame.obu_type != ObuType::OpenLoopKey) {
        writer.put_bit(frame.immediate_output);
    }
    if (!frame.immediate_output && !sequence.layers.monotonic_output_order) {
        writer.put_bit(frame.implicit_output);
    }
    if (!is_switch(frame)) {
        writer.put_bit(frame_size_override(sequence, frame));
    }
    writer.put_literal(
        frame.order_hint & order_hint_mask(sequence),
        sequence.inter.order_hint_bits
    );
    if (frame_is_intra(frame) || is_switch(frame)) {
        return;
    }
    InterFrameParams const& inter = inter_of(frame);
    bool const signal = inter.primary_ref_frame != primary_ref_choose;
    writer.put_bit(signal); // signal_primary_ref_frame
    if (!is_tip_obu(frame.obu_type)) {
        writer.put_bit(inter.disable_cross_frame_cdf_init);
    }
    if (signal) {
        writer.put_literal(inter.primary_ref_frame, 3);
    }
}

int lowest_set_bit(uint32_t const flags) {
    return std::countr_zero(flags);
}

// refresh_frame_flags
void write_refresh_frame_flags(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    int const ref_frames = sequence.inter.num_ref_frames;
    int const short_bits = ceil_log2(static_cast<uint32_t>(ref_frames));
    bool const short_flags = sequence.inter.enable_short_refresh_frame_flags;
    if (frame.frame_type == FrameType::Key) {
        if (frame.obu_type == ObuType::ClosedLoopKey && sequence.layers.max_mlayer_id == 0) {
            return;
        }
        if (short_flags) {
            writer.put_literal(
                static_cast<uint32_t>(lowest_set_bit(frame.refresh_frame_flags)),
                short_bits
            );
        } else {
            writer.put_literal(frame.refresh_frame_flags, ref_frames);
        }
        return;
    }
    if (short_flags && !is_switch(frame)) {
        writer.put_bit(frame.refresh_frame_flags != 0); // has_refresh_frame_flags
        if (frame.refresh_frame_flags != 0) {
            writer.put_literal(
                static_cast<uint32_t>(lowest_set_bit(frame.refresh_frame_flags)),
                short_bits
            );
        }
    } else {
        writer.put_literal(frame.refresh_frame_flags, ref_frames);
    }
}

// AV2 spec 5.18.3.3
void write_screen_content_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (sequence.screen_content.screen_content_tools == SeqForce::PerFrame) {
        writer.put_bit(frame.allow_screen_content_tools);
    }
    if (frame.allow_screen_content_tools
        && sequence.screen_content.integer_mv == SeqForce::PerFrame) {
        writer.put_bit(frame.force_integer_mv);
    }
}

// AV2 spec 5.18.3.4
void write_intrabc_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    writer.put_bit(frame.intrabc.has_value());
    if (!frame.intrabc) {
        return;
    }
    IntraBcParams const& intrabc = *frame.intrabc;
    if (frame_is_intra(frame)) {
        writer.put_bit(intrabc.allow_global);
        if (intrabc.allow_global) {
            writer.put_bit(intrabc.allow_local);
        }
    }
    if (!sequence.inter.allow_frame_max_bvp_drl_bits) {
        return;
    }
    uint32_t const seq_minus_1 = sequence.inter.max_bvp_drl_bits - 1U;
    uint32_t const minus_1 = intrabc.max_bvp_drl_bits - 1U;
    writer.put_bit(minus_1 != seq_minus_1); // change_bvp_drl
    if (minus_1 != seq_minus_1) {
        writer.put_ns(max_ref_bv_stack_size - 2, minus_1 - (minus_1 > seq_minus_1 ? 1U : 0U));
    }
}

void put_frame_size(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    writer.put_literal(frame.frame_width - 1, sequence.frame_width_bits);
    writer.put_literal(frame.frame_height - 1, sequence.frame_height_bits);
}

// The reference frame_size_with_refs() takes the frame size from (found_ref = 1): the first
// that is not restricted and has the frame's size; -1 when there is none.
int found_ref(References const& refs, RefList const& list, FrameHeader const& frame) {
    for (int i = 0; i < list.count; ++i) {
        int const slot = list.slots[static_cast<size_t>(i)];
        if (refs.valid(slot) && !refs.restricted(slot)
            && refs.at(slot).frame_width == frame.frame_width
            && refs.at(slot).frame_height == frame.frame_height) {
            return i;
        }
    }
    return -1;
}

// frame_size() or frame_size_with_refs() of an inter frame, AV2 spec 5.18.4.
void write_inter_frame_size(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    References const& refs,
    FrameHeader const& frame
) {
    if (is_switch(frame)) {
        put_frame_size(writer, sequence, frame); // frame_size_override_flag is 1
        return;
    }
    if (!frame_size_override(sequence, frame)) {
        return;
    }
    RefList const list = size_ref_list(sequence, context, refs, frame);
    int const found = found_ref(refs, list, frame);
    for (int i = 0; i < list.count; ++i) {
        writer.put_bit(i == found); // found_ref
        if (i == found) {
            return;
        }
    }
    put_frame_size(writer, sequence, frame);
}

// Whether frame_header_info() reads the TIP syntax (tip_frame_mode and what it guards).
bool tip_signaled(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    return sequence.inter.tip != TipMode::Disabled && inter_of(frame).use_ref_frame_mvs
           && derived.num_total_refs >= 2 && !bru_inactive(frame);
}

// usesEqualWeight
bool tip_uses_equal_weight(
    SequenceHeader const& sequence,
    InterFrameParams const& inter,
    DerivedReferences const& derived
) {
    return sequence.inter.enable_tip_refinemv && derived.num_future_refs > 0
           && derived.num_past_refs > 0
           && (inter.opfl_refine != OpflRefine::None || sequence.inter.enable_refinemv);
}

// opfl_refine_type of a TIP_FRAME_AS_OUTPUT frame.
OpflRefine tip_output_opfl_refine(SequenceHeader const& sequence) {
    bool const off =
        !sequence.inter.enable_tip_refinemv || sequence.inter.opfl_refine == OpflRefine::None;
    return off ? OpflRefine::None : OpflRefine::All;
}

// frame_opfl_refine_type(), AV2 spec 5.18.3.2.
void write_opfl_refine_type(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (tip_output(frame) || sequence.inter.opfl_refine != OpflRefine::Auto) {
        return;
    }
    OpflRefine const type = inter_of(frame).opfl_refine;
    writer.put_bit(type == OpflRefine::Switchable); // opfl_refine_type
    if (type != OpflRefine::Switchable) {
        writer.put_bit(type == OpflRefine::All); // opfl_refine_all
    }
}

// tip_frame_mode to tip_regular of AV2 spec 5.18.2.
void write_tip_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    InterFrameParams const& inter = inter_of(frame);
    if (!tip_output_enabled(sequence) || !is_tip_obu(frame.obu_type)) {
        writer.put_bit(inter.tip.has_value()); // tip_frame_mode
    }
    write_opfl_refine_type(writer, sequence, frame);
    if (!inter.tip) {
        return;
    }
    TipParams const& tip = *inter.tip;
    if (sequence.inter.enable_tip_hole_fill) {
        writer.put_bit(tip.allow_hole_fill);
    }
    if (!tip_uses_equal_weight(sequence, inter, derived)) {
        writer.put_literal(tip.global_wtd_index, 3);
    }
    if (tip.mode != TipFrameMode::AsOutput) {
        return;
    }
    bool const zero = tip.global_mv[0] == 0 && tip.global_mv[1] == 0;
    writer.put_bit(zero); // tip_mv_zero
    if (!zero) {
        for (int8_t const mv : tip.global_mv) {
            writer.put_literal(static_cast<uint32_t>(std::abs(mv)), 4); // tip_mv_row, tip_mv_col
        }
        for (int8_t const mv : tip.global_mv) {
            if (mv != 0) {
                writer.put_bit(mv < 0); // tip_mv_row_sign, tip_mv_col_sign
            }
        }
    }
    writer.put_bit(tip.interp_filter == InterpolationFilter::Sharp); // tip_sharp
    if (tip.interp_filter != InterpolationFilter::Sharp) {
        writer.put_bit(tip.interp_filter == InterpolationFilter::EightTap); // tip_regular
    }
}

// The motion vector syntax of an inter frame from max_drl_bits_minus_1 to
// frame_enabled_motion_modes.
void write_mv_params(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    InterFrameParams const& inter = inter_of(frame);
    if (sequence.inter.allow_frame_max_drl_bits) {
        uint32_t const seq_minus_1 = sequence.inter.max_drl_bits - 1U;
        uint32_t const minus_1 = inter.max_drl_bits - 1U;
        writer.put_bit(minus_1 != seq_minus_1); // change_drl
        if (minus_1 != seq_minus_1) {
            writer.put_ns(max_ref_mv_stack_size - 2, minus_1 - (minus_1 > seq_minus_1 ? 1U : 0U));
        }
    }
    if (!frame.force_integer_mv) {
        writer.put_bit(inter.mv_precision == MvPrecision::QuarterPel); // use_qtr_precision_mv
        if (inter.mv_precision != MvPrecision::QuarterPel) {
            writer.put_bit(inter.mv_precision == MvPrecision::EighthPel); // allow_high_precision_mv
        }
    }
    bool const switchable = inter.interpolation_filter == InterpolationFilter::Switchable;
    writer.put_bit(switchable); // is_filter_switchable
    if (!switchable) {
        writer.put_literal(static_cast<uint32_t>(inter.interpolation_filter), 2);
    }
    if (!sequence.inter.frame_motion_modes_present) {
        return;
    }
    MotionModes const& seq_modes = sequence.inter.enabled_motion_modes;
    std::array<std::pair<bool, bool>, 4> const modes{
        {
            {seq_modes.interintra, inter.motion_modes.interintra},
            {seq_modes.local_warp, inter.motion_modes.local_warp},
            {seq_modes.delta_warp, inter.motion_modes.delta_warp},
            {seq_modes.extend_warp, inter.motion_modes.extend_warp},
        },
    };
    for (auto const& [enabled, on] : modes) {
        if (enabled) {
            writer.put_bit(on); // frame_enabled_motion_modes
        }
    }
}

// The syntax of an inter frame from frame_explicit_ref_frame_map to frame_enabled_motion_modes.
void write_inter_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    InterFrameParams const& inter = inter_of(frame);
    References const refs = references(sequence, context, frame);
    if (!is_switch(frame) && sequence.inter.explicit_ref_frame_map) {
        writer.put_bit(inter.ref_frame_idx.has_value()); // frame_explicit_ref_frame_map
    }
    if (inter.ref_frame_idx) {
        writer.put_literal(static_cast<uint32_t>(inter.ref_frame_idx->size()), 3);
        int const bits = ceil_log2(sequence.inter.num_ref_frames);
        for (uint8_t const slot : *inter.ref_frame_idx) {
            writer.put_literal(slot, bits);
        }
    }
    write_inter_frame_size(writer, sequence, context, refs, frame);
    int const total = derived.num_total_refs;
    if (sequence.inter.enable_bru && frame.frame_type == FrameType::Inter
        && !is_tip_obu(frame.obu_type)) {
        writer.put_bit(inter.bru.has_value()); // use_bru
        if (inter.bru) {
            writer.put_literal(inter.bru->ref, ceil_log2(static_cast<uint32_t>(total)));
            writer.put_bit(inter.bru->inactive);
        }
    }
    if (!is_switch(frame) && sequence.inter.enable_ref_frame_mvs && !bru_inactive(frame)) {
        writer.put_bit(inter.use_ref_frame_mvs);
    }
    if (inter.use_ref_frame_mvs && total > 1 && frame_sb_mi_log2(sequence, frame) != 4) {
        writer.put_bit(inter.tmvp_sample_step == 2); // tmvp_sample_step_minus_1
    }
    if (tip_signaled(sequence, frame, derived)) {
        write_tip_params(writer, sequence, frame, derived);
    } else if (!bru_inactive(frame)) {
        write_opfl_refine_type(writer, sequence, frame);
    }
    if (header_only(frame)) {
        return;
    }
    write_screen_content_params(writer, sequence, frame);
    write_intrabc_params(writer, sequence, frame);
    write_mv_params(writer, sequence, frame);
}

void write_uniform_log2(BitWriter& writer, int const value, int const min, int const max) {
    for (int log2 = min; log2 < value; ++log2) {
        writer.put_bit(true);
    }
    if (value < max) {
        writer.put_bit(false);
    }
}

void write_explicit_sizes(
    BitWriter& writer,
    std::span<uint32_t const> const sizes,
    uint32_t const total_sb,
    uint32_t const max_size_sb
) {
    uint32_t start = 0;
    for (uint32_t const size : sizes) {
        writer.put_ns(std::min(total_sb - start, max_size_sb), size - 1);
        start += size;
    }
}

// AV2 spec 5.18.7.2 and 5.18.7.3 without sequence tile info.
void write_tile_info(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    TileLimits const limits = tile_limits(sequence, frame);
    TileInfo const& info = frame.tile_info;
    if (auto const* uniform = std::get_if<UniformTileSpacing>(&info.spacing)) {
        writer.put_bit(true);
        write_uniform_log2(writer, uniform->cols_log2, limits.min_log2_cols, limits.max_log2_cols);
        write_uniform_log2(
            writer,
            uniform->rows_log2,
            min_log2_tile_rows(limits, layout.cols_log2),
            limits.max_log2_rows
        );
    } else {
        auto const& spacing = std::get<ExplicitTileSpacing>(info.spacing);
        writer.put_bit(false);
        write_explicit_sizes(writer, spacing.col_widths_sb, limits.sb_cols, limits.max_width_sb);
        uint32_t const widest = std::ranges::max(spacing.col_widths_sb);
        write_explicit_sizes(
            writer,
            spacing.row_heights_sb,
            limits.sb_rows,
            max_tile_height_sb(limits, widest)
        );
    }
    if (layout.count() > 1 && !tip_output(frame)) {
        if (context_update_tile_id_signaled(sequence, layout)) {
            writer.put_literal(info.context_update_tile_id, layout.rows_log2 + layout.cols_log2);
        }
        writer.put_literal(info.tile_size_bytes - 1U, 2);
    }
}

// read_delta_q(), AV2 spec 5.18.6.3
void put_delta_q(BitWriter& writer, int8_t const delta_q) {
    writer.put_bit(delta_q != 0);
    if (delta_q != 0) {
        writer.put_su(delta_q, delta_q_bits);
    }
}

// AV2 spec 5.18.6.1. A TIP output frame reads no DC delta.
void write_quantization_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    QuantizationParams const& q = frame.quantization;
    bool const tip = tip_output(frame);
    bool const uv_dc = !tip && tools.uv_dc_delta_q_enabled;
    writer.put_literal(q.base_q_idx, sequence.bit_depth == BitDepth::Eight ? 8 : 9);
    if (!tip && tools.y_dc_delta_q_enabled) {
        put_delta_q(writer, q.delta_q_y_dc);
    }
    if (num_planes(sequence) == 1 || (!tools.uv_ac_delta_q_enabled && !uv_dc)) {
        return;
    }
    bool const diff_uv_delta = q.delta_q_u_dc != q.delta_q_v_dc || q.delta_q_u_ac != q.delta_q_v_ac;
    if (tools.separate_uv_delta_q) {
        writer.put_bit(diff_uv_delta);
    }
    if (uv_dc) {
        put_delta_q(writer, q.delta_q_u_dc);
    }
    if (tools.uv_ac_delta_q_enabled) {
        put_delta_q(writer, q.delta_q_u_ac);
    }
    if (diff_uv_delta) {
        if (uv_dc) {
            put_delta_q(writer, q.delta_q_v_dc);
        }
        if (tools.uv_ac_delta_q_enabled) {
            put_delta_q(writer, q.delta_q_v_ac);
        }
    }
}

// seg_info(MaxSegments), AV2 spec 5.4.9
void write_seg_info(
    BitWriter& writer,
    SequenceHeader const& sequence,
    SegmentationParams const& seg
) {
    for (int i = 0; i < max_segment_count(sequence); ++i) {
        SegmentFeatures const& features = seg.segments[static_cast<size_t>(i)];
        writer.put_bit(features.alt_q.has_value());
        if (features.alt_q) {
            writer.put_su(*features.alt_q, 1 + alt_q_bits);
        }
        writer.put_bit(features.skip);
        writer.put_bit(features.global_mv);
    }
}

// Whether segmentation_params() reads segmentation_update_map: DerivedPrimaryRefFrame is not
// PRIMARY_REF_NONE.
bool segmentation_map_signaled(DerivedReferences const* const derived) {
    return derived != nullptr && derived->derived_primary_ref_frame != primary_ref_none;
}

// AV2 spec 5.18.7.1
void write_segmentation_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences const* const derived
) {
    writer.put_bit(frame.segmentation.has_value());
    if (!frame.segmentation) {
        return;
    }
    std::optional<SegmentationInfo> const& seq_info = sequence.segment.seg_info;
    bool reuse = seq_info.has_value();
    if (seq_info && seq_info->allow_seg_info_change) {
        reuse = same_features(seq_info->segments, frame.segmentation->segments);
        writer.put_bit(reuse); // reuse_seg_info
    }
    if (!reuse) {
        write_seg_info(writer, sequence, *frame.segmentation);
    }
    if (segmentation_map_signaled(derived)) {
        writer.put_bit(frame.segmentation->update_map);
        if (frame.segmentation->update_map && !is_switch(frame)) {
            writer.put_bit(frame.segmentation->temporal_update);
        }
    }
}

// AV2 spec 5.18.6.2
void write_qm_params(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    writer.put_bit(frame.qm.has_value());
    if (!frame.qm) {
        return;
    }
    constexpr int qm_level_bits = 4;
    QmParams const& qm = *frame.qm;
    if (frame.segmentation) {
        writer.put_literal(qm.count - 1U, 2);
    }
    for (size_t i = 0; i < qm.count; ++i) {
        QmLevels const& levels = qm.levels[i];
        writer.put_literal(levels.y, qm_level_bits);
        if (num_planes(sequence) == 1) {
            continue;
        }
        bool const same_as_y = levels.u == levels.y && levels.v == levels.y;
        writer.put_bit(same_as_y);
        if (!same_as_y) {
            writer.put_literal(levels.u, qm_level_bits);
            if (sequence.transform_quant_entropy.separate_uv_delta_q) {
                writer.put_literal(levels.v, qm_level_bits);
            }
        }
    }
}

// qm_index of each lossy segment, AV2 spec 5.18.2.
void write_qm_index(BitWriter& writer, SequenceHeader const& sequence, FrameHeader const& frame) {
    if (!frame.qm) {
        return;
    }
    int const bits = ceil_log2(frame.qm->count);
    for (int id = 0; id < max_segment_count(sequence); ++id) {
        if (!segment_is_lossless(sequence, frame, id)) {
            writer.put_literal(frame.qm->segment_index[static_cast<size_t>(id)], bits);
        }
    }
}

// allow_tcq and allow_parity_hiding, AV2 spec 5.18.2.
void write_tcq_and_parity_hiding(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    if (!lossless && tools.tcq == TcqMode::PerFrame) {
        writer.put_bit(frame.allow_tcq);
    }
    if (!lossless && tools.enable_parity_hiding && !frame.allow_tcq) {
        writer.put_bit(frame.allow_parity_hiding);
    }
}

// Whether deblocking_filter_params() reads allow_df_sub_pu (the frame is not coded lossless).
bool df_sub_pu_signaled(SequenceHeader const& sequence, FrameHeader const& frame) {
    return sequence.inter.enable_df_sub_pu && frame.frame_type == FrameType::Inter;
}

// AV2 spec 5.18.5.2 with cur_mfh_id 0, for a frame that is not coded lossless.
void write_deblocking_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (df_sub_pu_signaled(sequence, frame)) {
        writer.put_bit(inter_of(frame).allow_df_sub_pu);
    }
    DeblockingParams const& df = frame.deblocking;
    writer.put_bit(df.apply[0]);
    writer.put_bit(df.apply[1]);
    if (num_planes(sequence) > 1 && (df.apply[0] || df.apply[1])) {
        writer.put_bit(df.apply[2]);
        writer.put_bit(df.apply[3]);
    }
    int const bits = sequence.filter.df_par_bits;
    int const offset = static_cast<int>(1U << static_cast<unsigned>(bits - 1));
    for (size_t i = 0; i < 4; ++i) {
        if (!df.apply[i]) {
            continue;
        }
        int8_t const inferred = i == 1 ? df.delta_q[0] : int8_t{0};
        writer.put_bit(df.delta_q[i] != inferred); // df_delta_q_present
        if (df.delta_q[i] != inferred) {
            writer.put_literal(static_cast<uint32_t>(df.delta_q[i] + offset), bits);
        }
    }
}

// AV2 spec 5.18.7.9
void write_gdf_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.gdf.has_value());
    }
    if (!frame.gdf) {
        return;
    }
    if (gdf_per_block_signaled(sequence, frame, layout)) {
        writer.put_bit(frame.gdf->per_block);
    }
    writer.put_literal(frame.gdf->pic_qc_idx, 2);
    writer.put_literal(frame.gdf->pic_scale_idx, 2);
}

void put_cdef_strength(BitWriter& writer, CdefStrength const& strength) {
    writer.put_bit(strength.primary == 0); // cdef_*_pri_zero
    if (strength.primary != 0) {
        writer.put_literal(strength.primary, 4);
    }
    writer.put_literal(strength.secondary == 4 ? 3U : strength.secondary, 2);
}

// AV2 spec 5.18.7.10
void write_cdef_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.cdef.has_value());
    }
    if (!frame.cdef) {
        return;
    }
    CdefParams const& cdef = *frame.cdef;
    writer.put_literal(cdef.damping - 3U, 2);
    writer.put_literal(cdef.strength_count - 1U, 3);
    if (sequence.filter.cdef_on_skip_txfm == CdefOnSkipTxfm::Adaptive) {
        writer.put_bit(cdef.on_skip_txfm);
    }
    for (size_t i = 0; i < cdef.strength_count; ++i) {
        put_cdef_strength(writer, cdef.luma[i]);
        if (num_planes(sequence) > 1) {
            put_cdef_strength(writer, cdef.chroma[i]);
        }
    }
}

// --- Frame-level Wiener filters (AV2 spec 5.18.7.11 and 5.20.10.6) -----------------------------

constexpr int match_groups = 3; // the zero and earlier classes, reference frames, PC Wiener
constexpr int pc_wiener_translated_taps = 12; // get_translated_pc_wiener is 0 from tap 12 on

// get_translated_pc_wiener without the shuffle: Pc_Wiener_Filters[0][filt][j] for j < 12,
// rounded to WIENER_NS_PREC_BITS (the same precision, so unchanged) and clipped to the luma
// coefficient range. Computed from Filter/restoration_tables.cpp (Bitstream cannot include
// Filter); the frame header oracle compares it with AVM's translate_pcwiener_filters_to_wienerns.
constexpr auto translated_pc_wiener = std::to_array<std::array<int8_t, pc_wiener_translated_taps>>({
    {39, 39, -14, -14, -16, -16, 7, 7, -1, -3, 1, 7},
    {-1, 3, 1, -1, -2, -1, 0, 0, 1, 0, 0, 0},
    {12, 14, -5, -6, -6, 2, 1, -1, 2, -1, 1, 1},
    {39, 23, -7, -6, -12, -7, -2, -3, 3, 2, 2, 1},
    {5, 12, -1, -2, -4, 15, 1, -5, -1, -7, 1, 2},
    {8, 8, -3, -3, -2, -4, 0, 2, 0, 0, 0, 1},
    {5, 7, -2, -3, -2, -3, 1, 1, 0, 0, 0, 1},
    {16, 16, -7, -6, 11, -6, -3, 1, -3, 2, 2, 1},
    {18, 39, -3, -14, 3, -16, -2, 5, -4, 1, 0, 4},
    {16, 4, -6, -1, -1, -6, 0, 1, 0, 2, 1, 0},
    {-7, 11, 7, -3, -2, 11, 0, -5, 0, -3, -1, 1},
    {21, 26, -6, -8, -10, 7, 1, -4, 1, -3, 2, 2},
    {5, 7, -2, -4, -3, -1, 1, 0, 1, 0, 0, 1},
    {14, 15, -6, -5, -4, -4, 1, 1, 0, 0, 1, 1},
    {9, 10, -4, -4, -6, 0, 1, 0, 2, -1, 1, 1},
    {25, 17, -6, -4, -12, -9, 1, 0, 3, 2, 1, 0},
    {13, 13, -4, -5, 3, -7, -2, 1, -1, 2, 1, 1},
    {4, 7, -1, -3, -5, -4, 1, 1, 2, 1, 0, 0},
    {8, 33, 0, -13, -10, 1, 2, -2, 2, -1, 0, 3},
    {-2, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {11, 11, -5, -5, -4, -5, 1, 1, 1, 1, 1, 1},
    {-2, 17, 4, -3, 7, -6, -3, 2, -3, 0, -1, 1},
    {30, 15, -7, 0, -5, -13, 0, 1, -1, 2, 1, 0},
    {33, 26, -8, -4, 7, -12, -4, 0, -5, 0, 2, 2},
    {8, 10, -4, -5, -4, -4, 1, 1, 1, 1, 1, 1},
    {23, 24, -8, -8, -1, -9, -1, 1, -1, 1, 2, 2},
    {18, 39, -5, -10, -11, -9, 5, 3, -2, -1, -1, 3},
    {7, 15, -3, -6, -5, -5, 2, 2, 0, 0, 0, 2},
    {12, 9, -5, -3, -8, -5, 2, 1, 2, 1, 1, 0},
    {11, 8, -4, -1, -5, -6, 1, 1, 0, 1, 1, 0},
    {3, 3, 0, 1, -2, 13, 0, -4, -1, -4, 1, 1},
    {4, 3, 2, 2, -4, 15, 0, -6, 1, -6, 0, 0},
    {13, 16, -7, -5, 15, -3, -3, 2, -6, 1, 1, 1},
    {32, 20, 1, 9, 15, 15, -7, -7, -7, -7, -2, -2},
    {16, 18, -6, -7, -9, -9, 2, 2, 2, 2, 1, 1},
    {10, 11, -3, -3, -7, 8, 1, -3, 2, -4, 1, 1},
    {36, -1, -12, 4, 15, 15, -8, -8, -5, -6, 7, 1},
    {36, 12, -12, -3, -11, 5, 1, -1, 3, -3, 2, 1},
    {1, 1, 0, -1, -2, -3, 0, 1, 1, 1, 0, 0},
    {11, 11, -5, -5, -1, -4, 0, 1, 0, 1, 1, 1},
    {5, 7, -3, -4, -3, -1, 1, 0, 1, 0, 1, 1},
    {8, 14, -3, -4, -4, -8, 1, 3, 0, 1, 0, 1},
    {28, 39, -9, -13, -13, -16, 3, 6, 1, 2, 0, 3},
    {1, 1, 0, -1, -3, -2, 1, 0, 1, 1, 0, 0},
    {17, 17, -5, -1, 2, 5, -1, -2, -3, -4, 1, 1},
    {8, 12, -1, -4, 3, -5, -2, -1, -2, 2, 1, 1},
    {4, 8, -2, -2, -5, -3, 2, 1, 1, 0, 0, 0},
    {-3, 6, 2, -2, 1, -2, 0, 1, -1, 0, -1, 1},
    {5, 6, -1, -2, -4, 4, 0, -2, 1, -2, 1, 1},
    {14, 12, -4, -5, -8, -7, 1, 0, 3, 3, 1, 0},
    {17, 18, -7, -8, -8, -3, 1, 0, 2, 0, 2, 2},
    {39, 18, -14, -3, -5, -14, 1, 1, -1, 4, 3, 0},
    {17, 0, -4, 2, 15, -5, -5, 0, -5, 2, 1, 0},
    {16, 14, -6, -5, -2, -8, 0, 2, -1, 1, 1, 2},
    {39, 2, -10, 8, 15, 15, -8, -8, -7, -8, 6, 1},
    {18, 7, -4, 1, -10, 2, 1, -2, 2, -2, 1, 0},
    {39, 39, -13, -14, -16, -16, 6, 5, 6, 4, 1, 3},
    {24, 22, -7, -5, 15, -6, -5, -2, -6, 0, 2, 2},
    {28, 0, -9, 9, -10, 14, 2, -1, -1, -8, 2, 0},
    {2, 2, -1, -1, -2, -1, 1, 0, 1, 0, 0, 0},
    {-5, 11, 6, -3, 15, -3, -6, 1, -3, 0, -1, 1},
    {39, 32, -9, 3, -6, 12, -1, -5, -6, -8, 2, 1},
    {5, 4, -2, -1, -4, -4, 1, 1, 1, 1, 0, 0},
    {25, 25, -8, -8, -7, -5, 1, 0, 0, 0, 1, 2},
});

// Shuffled_Index (5.20.10.6).
constexpr std::array<uint8_t, frame_filter_slots> shuffled_index{
    16, 7,  58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36, 17, 44,
    32, 34, 4,  24, 52, 31, 37, 11, 33, 19, 35, 6,  22, 53, 63, 25, 41, 47, 1,  59, 0,  28,
    40, 55, 48, 8,  5,  51, 9,  46, 56, 60, 15, 2,  13, 14, 57, 29, 3,  20, 39, 10,
};

// Decode_Num_Filter_Classes; num_filter_classes_idx is the position of NumFilterClasses.
constexpr std::array<uint8_t, 8> decode_num_filter_classes{1, 2, 3, 4, 6, 8, 12, 16};

// The group counts read_wienerns_filter starts from: NumFilterClasses, the reference frame
// filters and the PC Wiener filters.
std::array<int, match_groups> frame_filter_group_counts(
    FrameFilterSources const& sources,
    int const plane
) {
    int const classes = sources.num_classes;
    int const refs = sources.num_ref_filters;
    return {classes, refs, plane > 0 || sources.nopcw ? 0 : frame_filter_slots - classes - refs};
}

// predict_group: the first group with the highest count.
int predict_group(std::array<int, match_groups> const& counts) {
    int pred = 0;
    for (int i = 1; i < match_groups; ++i) {
        if (counts[static_cast<size_t>(i)] > counts[static_cast<size_t>(pred)]) {
            pred = i;
        }
    }
    return pred;
}

// The group a match index of class c falls in, given the counts at the start
// (frame_filter_group_counts); -1 when class c cannot name it.
int match_group(std::array<int, match_groups> const& counts, int const c, int const match) {
    if (match <= c) {
        return 0;
    }
    if (match < counts[0]) {
        return -1;
    }
    if (match < counts[0] + counts[1]) {
        return 1;
    }
    return match < counts[0] + counts[1] + counts[2] ? 2 : -1;
}

// fill_first_slot_of_bank_with_filter_match: the filter class c is predicted from.
WienerNsCoeffs predicted_frame_filter(
    WienerNsFrameFilters const& filters,
    FrameFilterSources const& sources,
    int const match
) {
    WienerNsCoeffs coeffs{};
    if (match == 0) {
        return coeffs;
    }
    if (std::cmp_less(match, filters.num_classes)) {
        return filters.classes[static_cast<size_t>(match - 1)].coeffs;
    }
    int const pc_index = match - filters.num_classes - sources.num_ref_filters;
    if (pc_index < 0) {
        return sources.ref_filters[static_cast<size_t>(match - filters.num_classes)];
    }
    auto const& pc = translated_pc_wiener[shuffled_index[static_cast<size_t>(pc_index)]];
    std::ranges::copy(pc, coeffs.begin());
    return coeffs;
}

// decode_subexp (5.18.9.5): v in [0, num_syms).
void put_subexp(BitWriter& writer, int const num_syms, int const k, int const v) {
    int i = 0;
    int mk = 0;
    while (true) {
        int const b2 = i != 0 ? k + i - 1 : k;
        int const a = pow2(b2);
        if (num_syms <= mk + (3 * a)) {
            writer.put_ns(static_cast<uint32_t>(num_syms - mk), static_cast<uint32_t>(v - mk));
            return;
        }
        bool const more = v >= mk + a;
        writer.put_bit(more); // subexp_more_bits
        if (!more) {
            writer.put_literal(static_cast<uint32_t>(v - mk), b2); // subexp_bits
            return;
        }
        ++i;
        mk += a;
    }
}

// decode_signed_subexp_with_ref(low, high, r, k) (5.18.9.3): v in [low, high).
void put_signed_subexp_with_ref(
    BitWriter& writer,
    int const low,
    int const high,
    int const r,
    int const k,
    int const v
) {
    put_subexp(writer, high - low, k, recenter_finite(high - low, r - low, v - low));
}

// read_wienerns_filter(plane, 0, 0, 1): the match indices, merged_param of every class, then
// the coefficients of the classes that are not merged.
void write_frame_filters(
    BitWriter& writer,
    FrameFilterSources const& sources,
    int const plane,
    WienerNsFrameFilters const& filters
) {
    bool const chroma = plane > 0;
    int const num_classes = filters.num_classes;
    std::array<int, match_groups> counts = frame_filter_group_counts(sources, plane);
    std::array<int, match_groups> const base{0, counts[0], counts[0] + counts[1]};
    std::array<int, match_groups> hits{};
    for (int c = 0; c < num_classes; ++c) {
        int const match = filters.classes[static_cast<size_t>(c)].match_index;
        counts[0] = c + 1;
        int pred = predict_group(hits);
        if (c == 0) {
            pred = counts[1] > 2 ? 1 : predict_group(counts);
        }
        int const group = match_group(frame_filter_group_counts(sources, plane), c, match);
        int zeros = 0;
        for (int i = 0; i < match_groups; ++i) {
            zeros += i != pred && counts[static_cast<size_t>(i)] == 0 ? 1 : 0;
        }
        if (zeros != 2) {
            writer.put_bit(group != pred); // use_alt_group
        }
        if (group != pred && zeros == 0) {
            writer.put_bit((group > pred ? group - 1 : group) != 0); // group_bit
        }
        auto const g = static_cast<size_t>(group);
        int const n = counts[g];
        if (n > 1) {
            put_signed_subexp_with_ref(writer, base[g], base[g] + n, base[g] + (n / 2), 4, match);
        }
        ++hits[g];
    }
    std::array<bool, wiener_ns_classes> merged{};
    for (int c = 0; c < num_classes; ++c) {
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        merged[static_cast<size_t>(c)] =
            cls.coeffs == predicted_frame_filter(filters, sources, cls.match_index);
        writer.put_bit(merged[static_cast<size_t>(c)]); // merged_param
    }
    for (int c = 0; c < num_classes; ++c) {
        if (merged[static_cast<size_t>(c)]) {
            continue;
        }
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        WienerNsCoeffs const ref = predicted_frame_filter(filters, sources, cls.match_index);
        int const subset = wiener_ns_subset(chroma, cls.coeffs);
        for (int s = 0; s < wiener_ns_subset_count(chroma) - 1; ++s) {
            writer.put_bit(s < subset); // wiener_ns_length
            if (s >= subset) {
                break;
            }
        }
        bool const sym = chroma && subset > 0 && wiener_ns_symmetric(cls.coeffs);
        if (chroma && subset > 0) {
            writer.put_bit(sym); // wiener_ns_uv_sym
        }
        auto const& present = wiener_ns_taps_present[chroma ? 1U : 0U][static_cast<size_t>(subset)];
        for (int j = 0; j < wiener_ns_coeff_count(chroma); ++j) {
            auto const at = static_cast<size_t>(j);
            if (present[at] != 0) {
                int const min = wiener_ns_min(chroma, j);
                int const k = wiener_ns_k(chroma, j);
                put_signed_subexp_with_ref(
                    writer,
                    min,
                    min + pow2(k),
                    ref[at],
                    k - 3,
                    cls.coeffs[at]
                );
            }
            if (sym && j >= wiener_ns_short_coeffs) {
                ++j;
            }
        }
    }
}

std::expected<void, std::string_view> validate_frame_filters(
    FrameFilterSources const& sources,
    int const plane,
    WienerNsFrameFilters const& filters
) {
    bool const chroma = plane > 0;
    int const num_classes = filters.num_classes;
    if (chroma ? num_classes != 1
               : !std::ranges::contains(decode_num_filter_classes, filters.num_classes)) {
        return Error{
            "NumFilterClasses is one of Decode_Num_Filter_Classes for luma and 1 for chroma"
        };
    }
    std::array<int, match_groups> const counts = frame_filter_group_counts(sources, plane);
    for (int c = 0; c < wiener_ns_classes; ++c) {
        WienerNsFrameClass const& cls = filters.classes[static_cast<size_t>(c)];
        if (c >= num_classes) {
            if (cls != WienerNsFrameClass{}) {
                return Error{"frame filter classes from NumFilterClasses on are zero"};
            }
            continue;
        }
        if (match_group(counts, c, cls.match_index) < 0) {
            return Error{"a frame filter match index names a filter its class cannot reach"};
        }
        if (!wiener_ns_coeffs_valid(chroma, cls.coeffs)) {
            return Error{"frame filter coefficients lie outside Wiener_Ns_Taps_Min and _K"};
        }
    }
    return {};
}

// lr_luma_use_* and lr_chroma_use_*
void put_restoration_shift(BitWriter& writer, int const sb_mi_log2, uint8_t const shift) {
    writer.put_bit(shift == 1); // use_half_size
    if (shift == 1 || sb_mi_log2 == 6) {
        return;
    }
    writer.put_bit(shift == 0); // use_max_size
    if (shift == 0 || sb_mi_log2 == 5) {
        return;
    }
    writer.put_bit(shift == 2); // use_quarter_size
}

// numRefFrames of lr_params(): the references temporal_pred_flag can copy filters from.
int lr_ref_frames(FrameHeader const& frame, DerivedReferences const* const derived) {
    return derived == nullptr || is_switch(frame) ? 0 : derived->num_total_refs;
}

// AV2 spec 5.18.7.11
void write_lr_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    LoopRestorationTools const& disable,
    FrameHeader const& frame,
    References const& refs,
    DerivedReferences const* const derived
) {
    RestorationParams const& lr = frame.restoration;
    int const ref_frames = lr_ref_frames(frame, derived);
    for (int plane = 0; plane < num_planes(sequence); ++plane) {
        RestorationTools const tools = restoration_tools(disable, plane);
        auto const p = static_cast<size_t>(plane);
        RestorationType const type = lr.types[p];
        writer.put_ns(static_cast<uint32_t>(tools.count), restoration_index(tools, type));
        if (type == RestorationType::WienerNonsep || type == RestorationType::Switchable) {
            writer.put_bit(lr.frame_filters[p].has_value()); // frame_filters_on
        }
        std::optional<uint8_t> const temporal = lr.temporal_ref[p];
        if (lr.frame_filters[p] && ref_frames > 0) {
            writer.put_bit(temporal.has_value()); // temporal_pred_flag
        }
        if (temporal && ref_frames > 1) {
            writer.put_literal(*temporal, ceil_log2(static_cast<uint32_t>(ref_frames)));
        }
        if (auto const& filters = lr.frame_filters[p]; plane == 0 && filters && !temporal) {
            auto const index = std::ranges::find(decode_num_filter_classes, filters->num_classes)
                               - decode_num_filter_classes.begin();
            writer.put_literal(static_cast<uint32_t>(index), 3); // num_filter_classes_idx
        }
    }
    int const sb_mi_log2 = frame_sb_mi_log2(sequence, frame);
    if (plane_uses_restoration(frame, 0, 0)) {
        put_restoration_shift(writer, sb_mi_log2, lr.luma_unit_shift);
    }
    if (plane_uses_restoration(frame, 1, 2)) {
        put_restoration_shift(writer, sb_mi_log2, lr.chroma_unit_shift);
    }
    for (int plane = 0; plane < num_planes(sequence); ++plane) {
        auto const p = static_cast<size_t>(plane);
        std::optional<WienerNsFrameFilters> const& filters = lr.frame_filters[p];
        if (filters && !lr.temporal_ref[p]) {
            FrameFilterSources const sources =
                frame_filter_sources(sequence, refs, frame, derived, plane, filters->num_classes);
            write_frame_filters(writer, sources, plane, *filters);
        }
    }
}

void write_ccso_plane(BitWriter& writer, CcsoPlaneParams const& params) {
    writer.put_bit(params.bo_only);
    writer.put_literal(params.scale_idx, 2);
    if (!params.bo_only) {
        writer.put_literal(params.quant_idx, 2);
        writer.put_literal(params.ext_filter, 3);
        if (ccso_edge_clf_signaled(params)) {
            writer.put_bit(params.edge_clf);
        }
    }
    writer.put_literal(params.max_band_log2, params.bo_only ? 3 : 2);
    for (size_t i = 0; std::cmp_less(i, ccso_used_offset_count(params)); ++i) {
        // tu(7): the index in unary, without the terminating zero at the maximum.
        uint8_t const index = params.offset_idx[i];
        for (uint8_t k = 0; k < ccso_offset_idx_max; ++k) {
            writer.put_bit(index != k);
            if (index == k) {
                break;
            }
        }
    }
}

// Whether ccso_params() reads reuse_ccso and sb_reuse_ccso.
bool ccso_reuse_signaled(FrameHeader const& frame) {
    return !frame_is_intra(frame) && !is_switch(frame);
}

// AV2 spec 5.18.7.12
void write_ccso_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences const* const derived
) {
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.ccso.has_value());
    }
    if (!frame.ccso) {
        return;
    }
    for (size_t plane = 0; std::cmp_less(plane, num_planes(sequence)); ++plane) {
        std::optional<CcsoPlaneParams> const& params = frame.ccso->planes[plane];
        writer.put_bit(params.has_value());
        if (!params) {
            continue;
        }
        CcsoReuse const& reuse = frame.ccso->reuse[plane];
        if (ccso_reuse_signaled(frame)) {
            writer.put_bit(reuse.params); // reuse_ccso
            writer.put_bit(reuse.blocks); // sb_reuse_ccso
        }
        if (reuse.params || reuse.blocks) {
            writer.put_literal(reuse.ref, ceil_log2(derived->num_total_refs)); // ccso_ref_idx
        }
        if (!reuse.params) {
            write_ccso_plane(writer, *params);
        }
    }
}

bool film_grain_signaled(SequenceHeader const& sequence, FrameHeader const& frame) {
    return sequence.film_grain_params_present && (frame.immediate_output || frame.implicit_output);
}

// AV2 spec 5.18.10.1
void write_film_grain_config(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!film_grain_signaled(sequence, frame)) {
        return;
    }
    if (!sequence.single_picture_header) {
        writer.put_bit(frame.film_grain.has_value());
    }
    if (frame.film_grain) {
        writer.put_literal(frame.film_grain->model_id, 3);
        writer.put_literal(frame.film_grain->grain_seed, 16);
    }
}

// The filter syntax of AV2 spec 5.18.2, from deblocking_filter_params() to ccso_params().
void write_filter_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    References const& refs,
    DerivedReferences const* const derived
) {
    bool const lossless = coded_lossless(sequence, frame);
    if (lossless) {
        return;
    }
    FilterTools const& tools = sequence.filter;
    write_deblocking_params(writer, sequence, frame);
    if (tools.enable_gdf) {
        write_gdf_params(writer, sequence, frame, layout);
    }
    if (tools.enable_cdef) {
        write_cdef_params(writer, sequence, frame);
    }
    if (tools.restoration) {
        write_lr_params(writer, sequence, *tools.restoration, frame, refs, derived);
    }
    if (tools.enable_ccso) {
        write_ccso_params(writer, sequence, frame, derived);
    }
}

// read_global_param(ref, idx)
void put_global_param(
    BitWriter& writer,
    WarpParams const& prev,
    WarpParams const& params,
    int const idx
) {
    GmParamCoding const coding = gm_param_coding(idx);
    auto const at = static_cast<size_t>(idx);
    int const r = asr(prev[at] - coding.center, coding.prec_diff);
    int const v = asr(params[at] - coding.center, coding.prec_diff);
    put_signed_subexp_with_ref(writer, -coding.max, coding.max + 1, r, 3, v);
}

// AV2 spec 5.18.9.1
void write_global_motion_params(
    BitWriter& writer,
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    if (!sequence.inter.enable_global_motion) {
        return;
    }
    std::optional<GlobalMotionParams> const& gm = inter_of(frame).global_motion;
    writer.put_bit(gm.has_value()); // use_global_motion
    if (!gm) {
        return;
    }
    int const total = derived.num_total_refs;
    if (!is_switch(frame)) {
        writer.put_ns(static_cast<uint32_t>(total + 1), gm->our_ref);
    }
    if (std::cmp_not_equal(gm->our_ref, total)) {
        ReferenceFrame const& ref = refs.at(derived.ref_frame_idx[gm->our_ref]);
        if (ref.num_total_refs > 0) {
            writer.put_ns(ref.num_total_refs, gm->their_ref);
        }
    }
    GmBase const base = gm_base(refs, derived, *gm);
    for (int r = 0; r < total; ++r) {
        if (!gm_model_signaled(frame, derived, r)) {
            continue;
        }
        int const dist = relative_dist(
            static_cast<int32_t>(frame.order_hint),
            derived.order_hints[static_cast<size_t>(r)]
        );
        WarpParams const prev = scale_warp_model(base.params, base.distance, dist);
        GlobalMotionModel const& model = gm->models[static_cast<size_t>(r)];
        writer.put_bit(model.type != GlobalMotionType::Identity); // is_global
        if (model.type != GlobalMotionType::Identity) {
            writer.put_bit(model.type == GlobalMotionType::RotZoom); // is_rot_zoom
        }
        for (int const idx : gm_coded_params(model.type)) {
            put_global_param(writer, prev, model.params, idx);
        }
    }
}

// --- Validation --------------------------------------------------------------------------------

std::expected<void, std::string_view> validate_frame_type(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (is_key_obu(frame.obu_type)) {
        if (frame.frame_type != FrameType::Key) {
            return Error{"a key OBU carries a KEY_FRAME"};
        }
    } else if (is_tile_group_obu(frame.obu_type)) {
        if (frame.frame_type != FrameType::IntraOnly && frame.frame_type != FrameType::Inter) {
            return Error{"a tile group OBU carries an INTRA_ONLY_FRAME or an INTER_FRAME"};
        }
    } else if (frame.obu_type == ObuType::Switch) {
        if (frame.frame_type != FrameType::Switch) {
            return Error{"a switch OBU carries a SWITCH_FRAME"};
        }
    } else if (is_tip_obu(frame.obu_type)) {
        if (frame.frame_type != FrameType::Inter) {
            return Error{"a TIP OBU carries an INTER_FRAME"};
        }
    } else {
        return Error{"the OBU type does not carry a ported frame header (not bridge, RAS or SEF)"};
    }
    bool const inter_type = frame.frame_type == FrameType::Inter || is_switch(frame);
    if (inter_type != frame.inter.has_value()) {
        return Error{"inter holds the syntax of INTER_FRAME and SWITCH_FRAME headers exactly"};
    }
    if (frame.inter && frame.inter->restricted_prediction_switch && !is_switch(frame)) {
        return Error{"restricted_prediction_switch is read for switch frames only"};
    }
    if (sequence.single_picture_header && frame.obu_type != ObuType::ClosedLoopKey) {
        return Error{"a single picture header frame is a closed loop key"};
    }
    if (sequence.layers.still_picture
        && (frame.frame_type != FrameType::Key || !frame.immediate_output)) {
        return Error{"still pictures are shown key frames"};
    }
    int const lt_bits = sequence.inter.long_term_frame_id_bits;
    uint32_t const lt_limit = (1U << static_cast<unsigned>(lt_bits)) - 1;
    if (frame.long_term_id
        && (frame.frame_type != FrameType::Key || *frame.long_term_id >= lt_limit)) {
        return Error{"LongTermId is -1 except for key frames, below 2^long_term_frame_id_bits - 1"};
    }
    bool const lists_ids = frame.obu_type == ObuType::OpenLoopKey && lt_bits != 0;
    if ((!lists_ids && !frame.ref_long_term_ids.empty())
        || std::cmp_greater(frame.ref_long_term_ids.size(), max_long_term_refs)
        || std::ranges::any_of(frame.ref_long_term_ids, [&](uint8_t const id) {
               return id >= lt_limit;
           })) {
        return Error{"ref_long_term_id is read for open loop keys, at most 7, below 2^bits - 1"};
    }
    return {};
}

// Layer ids within the sequence header's maxima (6.2.2), on a layer the OBU header can carry.
std::expected<void, std::string_view> validate_layers(
    SequenceHeader const& sequence,
    FrameLayerIds const& layers,
    ObuType const obu_type
) {
    if (layers.tlayer_id > sequence.layers.max_tlayer_id
        || layers.mlayer_id > sequence.layers.max_mlayer_id
        || layers.xlayer_id >= global_xlayer_id) {
        return Error{
            "OBU layer ids must be at most max_tlayer_id and max_mlayer_id, xlayer below 31"
        };
    }
    // Spec 6.2.2 and 6.4 (mlayer_dependency_map).
    bool const key_or_switch = obu_type == ObuType::ClosedLoopKey
                               || obu_type == ObuType::OpenLoopKey || obu_type == ObuType::Switch;
    if (key_or_switch && layers.tlayer_id != 0) {
        return Error{"a key or switch OBU has obu_tlayer_id 0"};
    }
    if (obu_type == ObuType::Switch) {
        for (int m = 0; m < max_num_mlayers; ++m) {
            if (std::cmp_not_equal(m, layers.mlayer_id)
                && mlayer_depends(sequence.layers, layers.mlayer_id, m)) {
                return Error{"a switch frame's embedded layer depends on no other"};
            }
        }
    }
    return {};
}

// What a frame header reads from the reference slots must be what 7.23 can have saved.
std::expected<void, std::string_view> validate_context(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context
) {
    for (std::optional<ReferenceFrame> const& slot : context.slots) {
        if (!slot) {
            continue;
        }
        ReferenceFrame const& ref = *slot;
        if (ref.num_total_refs > refs_per_frame || ref.frame_width < 1 || ref.frame_height < 1
            || ref.order_hint < restricted_order_hint || ref.order_hint >= max_display_order_hint
            || ref.tlayer_id > sequence.layers.max_tlayer_id
            || ref.mlayer_id > sequence.layers.max_mlayer_id) {
            return Error{"a reference slot holds values 7.23 cannot save"};
        }
        for (std::optional<WienerNsFrameFilters> const& filters : ref.frame_filters) {
            if (filters && (filters->num_classes < 1 || filters->num_classes > wiener_ns_classes)) {
                return Error{"a reference slot holds values 7.23 cannot save"};
            }
        }
    }
    // Slots with one RefCounter hold one decoded frame, which a refresh stored in all of them at
    // once: they agree, and the open loop key refresh holds all of them or none.
    for (size_t i = 0; i < context.slots.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            auto const& a = context.slots[i];
            auto const& b = context.slots[j];
            if (!a || !b || a->counter != b->counter) {
                continue;
            }
            if (*a != *b
                || ((context.olk_refresh >> i) & 1U) != ((context.olk_refresh >> j) & 1U)) {
                return Error{"slots holding one frame (RefCounter) agree, in OlkRefresh too"};
            }
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_output_and_refresh(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    bool const sph = sequence.single_picture_header;
    if ((sph && !frame.immediate_output)
        || (frame.obu_type == ObuType::OpenLoopKey && frame.immediate_output)) {
        return Error{
            "immediate_output_frame is inferred: 1 for single pictures, 0 for open loop keys"
        };
    }
    if (frame.implicit_output
        && (frame.immediate_output || sequence.layers.monotonic_output_order || sph)) {
        return Error{"implicit_output_frame is 0 unless read"};
    }
    References const refs = references(sequence, context, frame);
    if (frame.order_hint >= max_display_order_hint
        || frame.order_hint != frame_display_order_hint(sequence, refs, frame)) {
        return Error{"OrderHint is what get_disp_order_hint gives for its low OrderHintBits bits"};
    }
    int const ref_frames = sequence.inter.num_ref_frames;
    uint32_t const all_frames = (1U << static_cast<unsigned>(ref_frames)) - 1;
    uint32_t const flags = frame.refresh_frame_flags;
    if ((flags & ~all_frames) != 0) {
        return Error{"refresh_frame_flags beyond NumRefFrames"};
    }
    bool const refresh_all =
        frame.obu_type == ObuType::ClosedLoopKey && sequence.layers.max_mlayer_id == 0;
    if (refresh_all && flags != all_frames) {
        return Error{"a closed loop key with one embedded layer refreshes every frame"};
    }
    bool const short_flags =
        sequence.inter.enable_short_refresh_frame_flags && !refresh_all && !is_switch(frame);
    bool const zero_allowed = frame.frame_type != FrameType::Key;
    if (short_flags && std::popcount(flags) != 1 && (!zero_allowed || flags != 0)) {
        return Error{"short refresh frame flags refresh exactly one frame (or none, not for keys)"};
    }
    if (!is_regular_obu(frame.obu_type) && (flags & context.olk_refresh) != 0) {
        return Error{"a leading frame does not refresh the slots open loop keys refreshed"};
    }
    if (frame.frame_type == FrameType::IntraOnly && ref_frames > 1 && flags == all_frames) {
        return Error{"an intra only frame cannot refresh every frame"};
    }
    if (!frame.immediate_output && flags == 0) {
        return Error{"a frame that is not output immediately must refresh a frame"};
    }
    return {};
}

std::expected<void, std::string_view> validate_frame_size(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (frame.frame_width < 1 || frame.frame_height < 1
        || frame.frame_width > sequence.max_frame_width
        || frame.frame_height > sequence.max_frame_height) {
        return Error{"frame size must be in [1, maximum frame size]"};
    }
    if (sequence.single_picture_header && frame_size_override(sequence, frame)) {
        return Error{"a single picture header frame has the maximum size"};
    }
    if (sequence.cropping_window) {
        CroppingWindow const& crop = *sequence.cropping_window;
        uint64_t const w = frame.frame_width;
        uint64_t const h = frame.frame_height;
        uint64_t const left = (crop.left * w) / sequence.max_frame_width;
        uint64_t const right = w - ((crop.right * w) / sequence.max_frame_width);
        uint64_t const top = (crop.top * h) / sequence.max_frame_height;
        uint64_t const bottom = h - ((crop.bottom * h) / sequence.max_frame_height);
        if (right <= left || bottom <= top) {
            return Error{"CropWidth and CropHeight must be greater than 0"};
        }
        bool const mono = sequence.chroma_format == ChromaFormat::Yuv400;
        bool const odd_left = max_chroma_subsampling(sequence) == 1 && (left & 1U) != 0;
        bool const odd_top = subsampling_y(sequence) == 1 && (top & 1U) != 0;
        if (!mono && (odd_left || odd_top)) {
            return Error{"CropLeft and CropTop must be multiples of the chroma subsampling"};
        }
    }
    return {};
}

// The reference map, primary reference, frame size ratios and backward reference update of an
// inter frame (6.17 and 6.17.4), before anything is derived from them.
std::expected<void, std::string_view> validate_references(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    References const refs = references(sequence, context, frame);
    InterFrameParams const& inter = inter_of(frame);
    if (is_switch(frame) ? !inter.ref_frame_idx
                         : inter.ref_frame_idx && !sequence.inter.explicit_ref_frame_map) {
        return Error{
            "switch frames signal their references, others only with explicit_ref_frame_map"
        };
    }
    uint32_t const allowed = allowed_frames(context, frame);
    if (inter.ref_frame_idx) {
        std::vector<uint8_t> const& slots = *inter.ref_frame_idx;
        if (std::cmp_greater(slots.size(), active_num_ref_frames(sequence))) {
            return Error{"num_total_refs is at most ActiveNumRefFrames"};
        }
        for (uint8_t const slot : slots) {
            if (!refs.valid(slot)) {
                return Error{"ref_frame_idx names a valid slot below NumRefFrames"};
            }
            if (!refs.dependent(slot)) {
                return Error{"a reference's layers are in the layer dependency maps"};
            }
            // The spec restricts only the implicit references (AllowedFrames); AVM's decoder
            // rejects explicit ones outside the open loop key's refresh too.
            if (!slot_allowed(allowed, slot)) {
                return Error{"in an open loop key's temporal unit, references are in OlkRefresh"};
            }
        }
    }
    RefList const list = ref_list(sequence, context, refs, frame);
    for (int i = 0; i < list.count; ++i) {
        if (!valid_ref_frame_size(
                refs.at(list.slots[static_cast<size_t>(i)]),
                frame.frame_width,
                frame.frame_height
            )) {
            return Error{"the frame is at most 2x smaller and 16x larger than each reference"};
        }
    }
    uint8_t const primary = inter.primary_ref_frame;
    if (is_switch(frame) ? primary != primary_ref_none : primary > primary_ref_choose) {
        return Error{"primary_ref_frame is f(3) or chosen, PRIMARY_REF_NONE in switch frames"};
    }
    if (primary < primary_ref_none
        && (std::cmp_greater_equal(primary, list.count) || refs.restricted(list.slots[primary]))) {
        return Error{"primary_ref_frame names a reference below NumTotalRefs, not restricted"};
    }
    if ((is_switch(frame) || is_tip_obu(frame.obu_type)) && inter.disable_cross_frame_cdf_init) {
        return Error{"disable_cross_frame_cdf_init is 0 unless read"};
    }
    if (!inter.bru) {
        return {};
    }
    BruParams const& bru = *inter.bru;
    if (!sequence.inter.enable_bru || frame.frame_type != FrameType::Inter
        || is_tip_obu(frame.obu_type)) {
        return Error{"use_bru needs enable_bru and an INTER_FRAME in a tile group OBU"};
    }
    if (std::cmp_greater_equal(bru.ref, list.count) || refs.restricted(list.slots[bru.ref])) {
        return Error{"bru_ref names a reference below NumTotalRefs that is not restricted"};
    }
    int const slot = list.slots[bru.ref];
    ReferenceFrame const& ref = refs.at(slot);
    if (ref.frame_width != frame.frame_width || ref.frame_height != frame.frame_height
        || !frame.immediate_output
        || (frame.refresh_frame_flags & (1U << static_cast<unsigned>(slot))) == 0) {
        return Error{"a BRU frame has its reference's size, is output and refreshes its slot"};
    }
    for (int i = 0; i < refs.count(); ++i) {
        if (refs.valid(i) && std::cmp_less(frame.order_hint, refs.order_hint(i))) {
            return Error{"a BRU frame's OrderHint is at least every valid RefOrderHint"};
        }
    }
    for (int i = 0; i < list.count; ++i) {
        if (std::cmp_not_equal(i, bru.ref)
            && refs.at(list.slots[static_cast<size_t>(i)]).counter == ref.counter) {
            return Error{"no other reference holds the frame bru_ref names"};
        }
    }
    return {};
}

// The conformance requirements of the setup TIP motion field process (AV2 spec 7.10.1), which a
// frame with TIP_FRAME_AS_REF or TIP_FRAME_AS_OUTPUT invokes.
std::expected<void, std::string_view> validate_tip_references(
    References const& refs,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    if (derived.tip_past < 0 || derived.tip_future < 0) {
        return Error{"TIP needs ClosestPast and ClosestFuture after motion field estimation"};
    }
    bool const has_both_refs = derived.closest_past >= 0 && derived.closest_future >= 0;
    if (!has_both_refs && derived.num_past_refs < 2) {
        return Error{"TIP needs references on both sides or two past references"};
    }
    ReferenceFrame const& past = refs.at(slot_of(derived, derived.tip_past));
    ReferenceFrame const& future = refs.at(slot_of(derived, derived.tip_future));
    auto const by_type = [](ReferenceFrame const& ref) {
        return ref.frame_type != FrameType::IntraOnly && ref.frame_type != FrameType::Key;
    };
    auto const by_size = [&](ReferenceFrame const& ref) {
        return ref.frame_width == frame.frame_width && ref.frame_height == frame.frame_height;
    };
    if (!(by_type(past) || by_type(future)) || !by_size(past) || !by_size(future)) {
        return Error{"TIP interpolates frames of the frame's size, one of them not intra"};
    }
    return {};
}

// The inter syntax from use_ref_frame_mvs to frame_enabled_motion_modes.
std::expected<void, std::string_view> validate_inter_tools(
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    InterFrameParams const& inter = inter_of(frame);
    InterTools const& tools = sequence.inter;
    int const total = derived.num_total_refs;
    bool const mvs_read = !is_switch(frame) && tools.enable_ref_frame_mvs && !bru_inactive(frame);
    if (!mvs_read && inter.use_ref_frame_mvs) {
        return Error{"use_ref_frame_mvs is 0 unless read"};
    }
    bool const step_read =
        inter.use_ref_frame_mvs && total > 1 && frame_sb_mi_log2(sequence, frame) != 4;
    if (inter.tmvp_sample_step != 1 && (!step_read || inter.tmvp_sample_step != 2)) {
        return Error{"ProjStep is 1, or 2 when tmvp_sample_step_minus_1 is read"};
    }
    bool const tip_read = tip_signaled(sequence, frame, derived);
    bool const as_output = tip_output_enabled(sequence) && is_tip_obu(frame.obu_type);
    if (is_tip_obu(frame.obu_type) && (!tip_read || !as_output)) {
        return Error{"a TIP OBU needs TIP_FRAME_AS_OUTPUT (EnableTipOutput, two references, MVs)"};
    }
    if (inter.tip && !tip_read) {
        return Error{"TipFrameMode is TIP_FRAME_DISABLED unless tip_frame_mode is read"};
    }
    if (inter.tip) {
        TipParams const& tip = *inter.tip;
        if ((tip.mode == TipFrameMode::AsOutput) != as_output
            || (tip.mode != TipFrameMode::AsOutput && tip.mode != TipFrameMode::AsRef)) {
            return Error{"TIP_FRAME_AS_OUTPUT exactly in TIP OBUs, TIP_FRAME_AS_REF otherwise"};
        }
        if ((!tools.enable_tip_hole_fill && tip.allow_hole_fill) || tip.global_wtd_index > 7
            || (tip_uses_equal_weight(sequence, inter, derived) && tip.global_wtd_index != 0)) {
            return Error{"allow_tip_hole_fill and tip_global_wtd_index are 0 unless read"};
        }
        bool const mv_ok = std::ranges::all_of(tip.global_mv, [](int8_t const mv) {
            return mv >= -max_tip_global_mv && mv <= max_tip_global_mv;
        });
        bool const filter_ok = tip.interp_filter == InterpolationFilter::EightTap
                               || tip.interp_filter == InterpolationFilter::Smooth
                               || tip.interp_filter == InterpolationFilter::Sharp;
        if (tip.mode == TipFrameMode::AsRef
            && (tip.global_mv != std::array<int8_t, 2>{}
                || tip.interp_filter != InterpolationFilter::Sharp || tip.apply_deblocking)) {
            return Error{"TIP_FRAME_AS_REF holds no TIP global MV, EIGHTTAP_SHARP, no deblocking"};
        }
        if (!mv_ok || !filter_ok || (tip.apply_deblocking && !inter.allow_df_sub_pu)) {
            return Error{"TipGlobalMv within 15, TipInterpFilter regular, smooth or sharp"};
        }
        if (auto const ok = validate_tip_references(refs, frame, derived); !ok) {
            return ok;
        }
    }
    OpflRefine const opfl = inter.opfl_refine;
    auto const opfl_ok = [&] {
        if (tip_output(frame)) {
            return opfl == tip_output_opfl_refine(sequence);
        }
        if (!tip_read && bru_inactive(frame)) {
            return opfl == OpflRefine::None;
        }
        return tools.opfl_refine == OpflRefine::Auto ? opfl != OpflRefine::Auto
                                                     : opfl == tools.opfl_refine;
    };
    if (!opfl_ok()) {
        return Error{"opfl_refine_type is the sequence's unless read or derived"};
    }
    if (header_only(frame)) {
        if (inter.max_drl_bits != tools.max_drl_bits || inter.mv_precision != MvPrecision::OnePel
            || inter.interpolation_filter != InterpolationFilter::EightTap
            || inter.motion_modes.any()) {
            return Error{"TIP output and BRU inactive frames hold the documented MV defaults"};
        }
        return {};
    }
    if (inter.max_drl_bits < 1 || inter.max_drl_bits > max_ref_mv_stack_size - 1
        || (!tools.allow_frame_max_drl_bits && inter.max_drl_bits != tools.max_drl_bits)) {
        return Error{"max_drl_bits is 1..5, the sequence's without allow_frame_max_drl_bits"};
    }
    MvPrecision const precision = inter.mv_precision;
    bool const precision_ok = frame.force_integer_mv ? precision == MvPrecision::OnePel
                                                     : precision == MvPrecision::HalfPel
                                                           || precision == MvPrecision::QuarterPel
                                                           || precision == MvPrecision::EighthPel;
    if (!precision_ok) {
        return Error{"FrameMvPrecision is ONE_PEL with force_integer_mv, else half to eighth"};
    }
    if (inter.interpolation_filter > InterpolationFilter::Switchable) {
        return Error{"interpolation_filter is f(2) or SWITCHABLE"};
    }
    MotionModes const& seq_modes = tools.enabled_motion_modes;
    MotionModes const& modes = inter.motion_modes;
    bool const modes_ok = tools.frame_motion_modes_present
                              ? (seq_modes.interintra || !modes.interintra)
                                    && (seq_modes.local_warp || !modes.local_warp)
                                    && (seq_modes.delta_warp || !modes.delta_warp)
                                    && (seq_modes.extend_warp || !modes.extend_warp)
                              : modes == seq_modes;
    if (!modes_ok) {
        return Error{"frame_enabled_motion_modes are among the sequence's, equal unless read"};
    }
    return {};
}

std::expected<void, std::string_view> validate_screen_content_and_intrabc(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (header_only(frame)) {
        if (frame.allow_screen_content_tools || frame.force_integer_mv || frame.intrabc) {
            return Error{
                "TIP output and BRU inactive frames hold no screen content tools or IntraBC"
            };
        }
        return {};
    }
    SeqForce const scc = sequence.screen_content.screen_content_tools;
    if (scc != SeqForce::PerFrame && frame.allow_screen_content_tools != (scc == SeqForce::On)) {
        return Error{"allow_screen_content_tools is inferred from seq_force_screen_content_tools"};
    }
    SeqForce const imv = sequence.screen_content.integer_mv;
    bool const inferred_imv = frame.allow_screen_content_tools && imv == SeqForce::On;
    bool const imv_read = frame.allow_screen_content_tools && imv == SeqForce::PerFrame;
    if (!imv_read && frame.force_integer_mv != inferred_imv) {
        return Error{"force_integer_mv is inferred unless read"};
    }
    if (!frame.intrabc) {
        return {};
    }
    IntraBcParams const& intrabc = *frame.intrabc;
    if (!intrabc.allow_global && !intrabc.allow_local) {
        return Error{"allow_local_intrabc is inferred as 1 without allow_global_intrabc"};
    }
    if (!frame_is_intra(frame) && intrabc.allow_global) {
        return Error{"inter frames infer allow_global_intrabc 0"};
    }
    if (intrabc.max_bvp_drl_bits < 1 || intrabc.max_bvp_drl_bits > 3) {
        return Error{"max_bvp_drl_bits_minus_1 is in [0, 2]"};
    }
    if (!sequence.inter.allow_frame_max_bvp_drl_bits
        && intrabc.max_bvp_drl_bits != sequence.inter.max_bvp_drl_bits) {
        return Error{"max_bvp_drl_bits is the sequence value without allow_frame_max_bvp_drl_bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_tile_info(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    TileInfo const& info = frame.tile_info;
    bool const id_signaled =
        context_update_tile_id_signaled(sequence, layout) && !tip_output(frame);
    if (std::cmp_greater_equal(info.context_update_tile_id, layout.count())
        || (!id_signaled && info.context_update_tile_id != 0)) {
        return Error{"context_update_tile_id must be below the tile count, 0 unless read"};
    }
    if (info.tile_size_bytes < 1 || info.tile_size_bytes > 4) {
        return Error{"tile_size_bytes_minus_1 is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_quantization(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    QuantizationParams const& q = frame.quantization;
    if (q.base_q_idx >= (sequence.bit_depth == BitDepth::Eight ? 256U : 512U)) {
        return Error{"base_q_idx is f(8) at 8 bits and f(9) at 10 bits"};
    }
    auto const in_range = [](int8_t const v) {
        return v >= -max_delta_q - 1 && v <= max_delta_q;
    };
    if (!in_range(q.delta_q_y_dc) || !in_range(q.delta_q_u_dc) || !in_range(q.delta_q_u_ac)
        || !in_range(q.delta_q_v_dc) || !in_range(q.delta_q_v_ac)) {
        return Error{"delta q is su(7)"};
    }
    // A TIP output frame reads no DC delta.
    bool const tip = tip_output(frame);
    if ((tip || !tools.y_dc_delta_q_enabled) && q.delta_q_y_dc != 0) {
        return Error{"DeltaQYDc is 0 unless read"};
    }
    bool const mono = num_planes(sequence) == 1;
    auto const dc_ok = [&](int8_t const dc, int8_t const ac) {
        if (mono) {
            return dc == 0;
        }
        if (tools.equal_ac_dc_q) {
            return dc == ac;
        }
        return (!tip && tools.uv_dc_delta_q_enabled) || dc == 0;
    };
    auto const ac_ok = [&](int8_t const ac) {
        return (!mono && tools.uv_ac_delta_q_enabled) || ac == 0;
    };
    if (!dc_ok(q.delta_q_u_dc, q.delta_q_u_ac) || !dc_ok(q.delta_q_v_dc, q.delta_q_v_ac)
        || !ac_ok(q.delta_q_u_ac) || !ac_ok(q.delta_q_v_ac)) {
        return Error{"chroma delta q values the syntax does not carry hold their inferred value"};
    }
    if (!tools.separate_uv_delta_q
        && (q.delta_q_v_dc != q.delta_q_u_dc || q.delta_q_v_ac != q.delta_q_u_ac)) {
        return Error{"V delta q equals U without separate_uv_delta_q"};
    }
    if (frame.delta_q_res && (q.base_q_idx == 0 || *frame.delta_q_res > 3)) {
        return Error{"delta_q_present needs base_q_idx > 0; delta_q_res is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_segmentation(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    DerivedReferences const* const derived
) {
    if (!frame.segmentation) {
        return {};
    }
    SegmentationParams const& seg = *frame.segmentation;
    if (!segmentation_map_signaled(derived) && (!seg.update_map || seg.temporal_update)) {
        return Error{"without a DerivedPrimaryRefFrame, update_map is 1 and temporal_update 0"};
    }
    if (seg.temporal_update && (!seg.update_map || is_switch(frame))) {
        return Error{"segmentation_temporal_update needs update_map, and is 0 in switch frames"};
    }
    for (int i = 0; i < max_segments; ++i) {
        SegmentFeatures const& features = seg.segments[static_cast<size_t>(i)];
        if (i >= max_segment_count(sequence)
            && (features.alt_q || features.skip || features.global_mv)) {
            return Error{"segment features beyond MaxSegments"};
        }
        if (features.alt_q
            && (*features.alt_q < -max_segment_alt_q || *features.alt_q > max_segment_alt_q)) {
            return Error{"SEG_LVL_ALT_Q value beyond Segmentation_Feature_Max"};
        }
    }
    std::optional<SegmentationInfo> const& seq_info = sequence.segment.seg_info;
    if (seq_info && !seq_info->allow_seg_info_change
        && !same_features(seq_info->segments, seg.segments)) {
        return Error{
            "without seq_allow_seg_info_change the frame reuses the sequence segment info"
        };
    }
    return {};
}

std::expected<void, std::string_view> validate_qm(
    SequenceHeader const& sequence,
    FrameHeader const& frame
) {
    if (!frame.qm) {
        return {};
    }
    QmParams const& qm = *frame.qm;
    if (qm.count < 1 || qm.count > max_qm_count || (!frame.segmentation && qm.count != 1)) {
        return Error{"pic_qm_num_minus_1 is 2 bits, and 0 without segmentation"};
    }
    for (size_t i = 0; i < max_qm_count; ++i) {
        QmLevels const& levels = qm.levels[i];
        if (i >= qm.count) {
            if (levels != QmLevels{}) {
                return Error{"quantizer matrix levels beyond pic_qm_num are 0"};
            }
            continue;
        }
        if (levels.y > 15 || levels.u > 15 || levels.v > 15) {
            return Error{"qm levels are 4 bits"};
        }
        if (num_planes(sequence) == 1 && (levels.u != levels.y || levels.v != levels.y)) {
            return Error{"monochrome qm_u and qm_v hold qm_y"};
        }
        bool const same_as_y = levels.u == levels.y && levels.v == levels.y;
        if (!same_as_y && !sequence.transform_quant_entropy.separate_uv_delta_q
            && levels.v != levels.u) {
            return Error{"qm_v equals qm_u without separate_uv_delta_q"};
        }
    }
    for (int id = 0; id < max_segments; ++id) {
        uint8_t const index = qm.segment_index[static_cast<size_t>(id)];
        bool const read =
            id < max_segment_count(sequence) && !segment_is_lossless(sequence, frame, id);
        if (index >= qm.count || (!read && index != 0)) {
            return Error{"qm_index must be below pic_qm_num, 0 where it is not read"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_tcq_parity_tx(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    TransformQuantEntropyTools const& tools = sequence.transform_quant_entropy;
    bool const tcq_inferred = !lossless && tools.tcq == TcqMode::Enabled;
    if ((lossless || tools.tcq != TcqMode::PerFrame) && frame.allow_tcq != tcq_inferred) {
        return Error{"allow_tcq is inferred unless chosen per frame"};
    }
    if ((lossless || !tools.enable_parity_hiding || frame.allow_tcq) && frame.allow_parity_hiding) {
        return Error{"allow_parity_hiding is 0 unless read"};
    }
    if ((frame.tx_mode == TxMode::Only4x4) != lossless) {
        return Error{"TxMode is ONLY_4X4 exactly for coded lossless frames"};
    }
    if (frame.reduced_tx_set > 3) {
        return Error{"reduced_tx_set is 2 bits"};
    }
    return {};
}

std::expected<void, std::string_view> validate_deblocking(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    bool const lossless
) {
    if (frame.inter && frame.inter->allow_df_sub_pu
        && (lossless || !df_sub_pu_signaled(sequence, frame))) {
        return Error{"allow_df_sub_pu is 0 unless read"};
    }
    DeblockingParams const& df = frame.deblocking;
    bool const chroma_read = !lossless && num_planes(sequence) > 1 && (df.apply[0] || df.apply[1]);
    if ((lossless && (df.apply[0] || df.apply[1]))
        || (!chroma_read && (df.apply[2] || df.apply[3]))) {
        return Error{"apply_deblocking_filter is 0 unless read"};
    }
    int const half = static_cast<int>(1U << static_cast<unsigned>(sequence.filter.df_par_bits - 1));
    for (size_t i = 0; i < 4; ++i) {
        if (!df.apply[i] && df.delta_q[i] != 0) {
            return Error{"DfDeltaQ is 0 for a plane without deblocking"};
        }
        if (df.delta_q[i] < -half || df.delta_q[i] >= half) {
            return Error{"DfDeltaQ must fit df_par_bits"};
        }
    }
    return {};
}

std::expected<void, std::string_view> validate_gdf_cdef(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless
) {
    bool const sph = sequence.single_picture_header;
    bool const gdf_read = !lossless && sequence.filter.enable_gdf;
    if ((!gdf_read && frame.gdf) || (gdf_read && sph && !frame.gdf)) {
        return Error{"gdf_frame_enable is 0 without GDF and 1 for single pictures"};
    }
    if (frame.gdf) {
        GdfParams const& gdf = *frame.gdf;
        if (gdf.pic_qc_idx > 3 || gdf.pic_scale_idx > 3) {
            return Error{"gdf_pic_qc_idx and gdf_pic_scale_idx are 2 bits"};
        }
        if (gdf.per_block && !gdf_per_block_signaled(sequence, frame, layout)) {
            return Error{"gdf_per_block is 0 unless read"};
        }
    }
    bool const cdef_read = !lossless && sequence.filter.enable_cdef;
    if ((!cdef_read && frame.cdef) || (cdef_read && sph && !frame.cdef)) {
        return Error{"cdef_frame_enable is 0 without CDEF and 1 for single pictures"};
    }
    if (!frame.cdef) {
        return {};
    }
    CdefParams const& cdef = *frame.cdef;
    if (cdef.damping < 3 || cdef.damping > 6 || cdef.strength_count < 1
        || cdef.strength_count > max_cdef_strengths) {
        return Error{"cdef_damping_minus_3 and cdef_strengths_minus_1 out of range"};
    }
    CdefOnSkipTxfm const on_skip = sequence.filter.cdef_on_skip_txfm;
    if (on_skip != CdefOnSkipTxfm::Adaptive
        && cdef.on_skip_txfm != (on_skip == CdefOnSkipTxfm::AlwaysOn)) {
        return Error{"cdef_on_skip_txfm_frame_enable is inferred unless adaptive"};
    }
    for (size_t i = 0; i < max_cdef_strengths; ++i) {
        for (CdefStrength const& s : {cdef.luma[i], cdef.chroma[i]}) {
            if (s.primary > 15 || s.secondary == 3 || s.secondary > 4) {
                return Error{"CDEF primary strength is 0..15, secondary 0, 1, 2 or 4"};
            }
        }
        bool const chroma_unused = i >= cdef.strength_count || num_planes(sequence) == 1;
        if ((i >= cdef.strength_count && cdef.luma[i] != CdefStrength{})
            || (chroma_unused && cdef.chroma[i] != CdefStrength{})) {
            return Error{"CDEF strengths that are not read are 0"};
        }
    }
    return {};
}

// check_ru_size() of 6.17.7.7: restoration units do not cross inner tile boundaries.
bool restoration_units_fit_tiles(FrameHeader const& frame, TileLayout const& layout) {
    uint32_t const luma =
        static_cast<uint32_t>(restoration_tilesize_max) >> frame.restoration.luma_unit_shift;
    uint32_t const chroma =
        static_cast<uint32_t>(restoration_tilesize_max) >> frame.restoration.chroma_unit_shift;
    uint32_t const ru = std::max(luma, chroma);
    for (size_t i = 0; std::cmp_less(i + 1, layout.cols); ++i) {
        if (((layout.mi_col_starts[i + 1] - layout.mi_col_starts[i]) * mi_size) % ru != 0) {
            return false;
        }
    }
    for (size_t i = 0; std::cmp_less(i + 1, layout.rows); ++i) {
        if (((layout.mi_row_starts[i + 1] - layout.mi_row_starts[i]) * mi_size) % ru != 0) {
            return false;
        }
    }
    return true;
}

std::expected<void, std::string_view> validate_restoration(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless,
    References const& refs,
    DerivedReferences const* const derived
) {
    RestorationParams const& lr = frame.restoration;
    bool const read = !lossless && sequence.filter.restoration.has_value();
    for (int plane = 0; plane < 3; ++plane) {
        RestorationType const type = lr.types[static_cast<size_t>(plane)];
        if (!read || plane >= num_planes(sequence)) {
            if (type != RestorationType::None) {
                return Error{"FrameRestorationType is RESTORE_NONE unless read"};
            }
            continue;
        }
        if (!restoration_allowed(restoration_tools(*sequence.filter.restoration, plane), type)) {
            return Error{"FrameRestorationType is a tool lr_tools_disable leaves on"};
        }
    }
    for (int plane = 0; plane < 3; ++plane) {
        auto const p = static_cast<size_t>(plane);
        std::optional<WienerNsFrameFilters> const& filters = lr.frame_filters[p];
        std::optional<uint8_t> const temporal = lr.temporal_ref[p];
        if (!filters) {
            if (temporal) {
                return Error{"temporal_pred_flag needs frame_filters_on"};
            }
            continue;
        }
        RestorationType const type = lr.types[p];
        if (type != RestorationType::WienerNonsep && type != RestorationType::Switchable) {
            return Error{"frame_filters_on only for a plane of type WienerNonsep or Switchable"};
        }
        if (temporal) {
            if (*temporal >= lr_ref_frames(frame, derived)) {
                return Error{
                    "rst_ref_pic_idx is below numRefFrames (0 in intra and switch frames)"
                };
            }
            // The spec allows a restricted reference; AVM's decoder rejects it.
            if (derived->order_hints[*temporal] == restricted_order_hint) {
                return Error{"temporal_pred_flag copies from a reference that is not restricted"};
            }
            std::optional<WienerNsFrameFilters> const copy =
                temporal_frame_filters(refs.at(derived->ref_frame_idx[*temporal]), plane);
            if (!copy) {
                return Error{"temporal_pred_flag needs RefFrameFiltersOn[refIdx][refPlane]"};
            }
            if (*filters != *copy) {
                return Error{"temporally predicted frame filters are the reference's"};
            }
            continue;
        }
        FrameFilterSources const sources =
            frame_filter_sources(sequence, refs, frame, derived, plane, filters->num_classes);
        if (auto const valid = validate_frame_filters(sources, plane, *filters); !valid) {
            return valid;
        }
    }
    bool const luma = plane_uses_restoration(frame, 0, 0);
    bool const chroma = plane_uses_restoration(frame, 1, 2);
    if ((!luma && lr.luma_unit_shift != 3) || (!chroma && lr.chroma_unit_shift != 3)) {
        return Error{"a restoration size shift is 3 when no plane of its kind uses restoration"};
    }
    int const sb_mi_log2 = frame_sb_mi_log2(sequence, frame);
    if ((luma && !restoration_shift_allowed(sb_mi_log2, lr.luma_unit_shift))
        || (chroma && !restoration_shift_allowed(sb_mi_log2, lr.chroma_unit_shift))) {
        return Error{"restoration unit size not expressible for this superblock size"};
    }
    uint32_t const chroma_size = (static_cast<uint32_t>(restoration_tilesize_max)
                                  >> static_cast<unsigned>(max_chroma_subsampling(sequence)))
                                 >> lr.chroma_unit_shift;
    if (chroma && chroma_size < (64U >> static_cast<unsigned>(subsampling_y(sequence)))) {
        return Error{"chroma restoration units must be at least 64 >> SubsamplingY"};
    }
    // check_ru_size belongs to lr_params(), which a frame without restoration does not read.
    if (read && !restoration_units_fit_tiles(frame, layout)) {
        return Error{"restoration units must not cross inner tile boundaries"};
    }
    return {};
}

std::expected<void, std::string_view> validate_ccso_plane(CcsoPlaneParams const& p) {
    if (p.scale_idx > 3 || p.quant_idx > 3 || p.ext_filter > 6) {
        return Error{"ccso_scale_idx, ccso_quant_idx or ccso_ext_filter out of range"};
    }
    if (p.bo_only && (p.quant_idx != 0 || p.ext_filter != 0 || p.edge_clf)) {
        return Error{"band offset only infers ccso_quant_idx, ccso_ext_filter and ccso_edge_clf 0"};
    }
    if (p.edge_clf && !ccso_edge_clf_signaled(p)) {
        return Error{"ccso_edge_clf is 0 for a zero quantizer step"};
    }
    // ccso_max_band_log2 is f(3) with band offset only and f(2) otherwise.
    if (p.max_band_log2 > (p.bo_only ? ccso_max_band_log2 : 3)) {
        return Error{"ccso_max_band_log2 out of range"};
    }
    for (size_t i = 0; i < p.offset_idx.size(); ++i) {
        if (p.offset_idx[i] > ccso_offset_idx_max
            || (std::cmp_greater_equal(i, ccso_used_offset_count(p)) && p.offset_idx[i] != 0)) {
            return Error{"ccso_offset_idx is tu(7), 0 beyond the coded offsets"};
        }
    }
    return {};
}

// CcsoLumaSizeLog2
int ccso_luma_size_log2(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout
) {
    if (sequence.filter.ccso_unit_matches_sb_size) {
        return frame_sb_mi_log2(sequence, frame) + 2; // + MI_SIZE_LOG2
    }
    uint32_t starts = 0;
    for (size_t i = 0; std::cmp_less(i, layout.cols); ++i) {
        starts |= layout.mi_col_starts[i];
    }
    for (size_t i = 0; std::cmp_less(i, layout.rows); ++i) {
        starts |= layout.mi_row_starts[i];
    }
    if ((starts & 63U) == 0) {
        return 8;
    }
    return (starts & 31U) == 0 ? 7 : 6;
}

// reuse_ccso, sb_reuse_ccso and ccso_ref_idx of one plane with CCSO.
// One plane of CcsoParams that has CCSO.
struct CcsoReusePlane {
    int index = 0;
    CcsoPlaneParams const& params;
    CcsoReuse const& reuse;
};

std::expected<void, std::string_view> validate_ccso_reuse(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    References const& refs,
    DerivedReferences const* const derived,
    CcsoReusePlane const& plane
) {
    CcsoPlaneParams const& params = plane.params;
    CcsoReuse const& reuse = plane.reuse;
    if (!reuse.params && !reuse.blocks) {
        if (reuse.ref != 0) {
            return Error{"ccso_ref_idx is 0 unless read"};
        }
        return validate_ccso_plane(params);
    }
    if (!ccso_reuse_signaled(frame)) {
        return Error{"reuse_ccso and sb_reuse_ccso are 0 in intra and switch frames"};
    }
    if (reuse.ref >= derived->num_total_refs
        || derived->order_hints[reuse.ref] == restricted_order_hint) {
        return Error{"ccso_ref_idx names a reference below NumTotalRefs, not restricted"};
    }
    ReferenceFrame const& ref = refs.at(derived->ref_frame_idx[reuse.ref]);
    std::optional<CcsoPlaneParams> const& saved = ref.ccso[static_cast<size_t>(plane.index)];
    if (!saved) {
        return Error{"SavedCcsoPlanes of the CCSO reference is 1"};
    }
    if (reuse.params ? params != *saved : !validate_ccso_plane(params)) {
        return Error{"reused CCSO parameters are the reference's, others are in range"};
    }
    int const size_log2 = ccso_luma_size_log2(sequence, frame, layout);
    if (reuse.blocks
        && (mi_count(ref.frame_width) != mi_count(frame.frame_width)
            || mi_count(ref.frame_height) != mi_count(frame.frame_height)
            || std::cmp_not_equal(ref.ccso_luma_size_log2, size_log2) || size_log2 != 8)) {
        return Error{"sb_reuse_ccso needs the reference's MiRows, MiCols and 256x256 CCSO blocks"};
    }
    return {};
}

std::expected<void, std::string_view> validate_ccso_and_film_grain(
    SequenceHeader const& sequence,
    FrameHeader const& frame,
    TileLayout const& layout,
    bool const lossless,
    References const& refs,
    DerivedReferences const* const derived
) {
    bool const sph = sequence.single_picture_header;
    bool const ccso_read = !lossless && sequence.filter.enable_ccso;
    if ((!ccso_read && frame.ccso) || (ccso_read && sph && !frame.ccso)) {
        return Error{"ccso_frame_flag is 0 without CCSO and 1 for single pictures"};
    }
    if (frame.ccso) {
        for (int plane = 0; plane < 3; ++plane) {
            auto const p = static_cast<size_t>(plane);
            std::optional<CcsoPlaneParams> const& params = frame.ccso->planes[p];
            CcsoReuse const& reuse = frame.ccso->reuse[p];
            if (!params) {
                if (reuse.params || reuse.blocks || reuse.ref != 0) {
                    return Error{"CCSO reuse only for planes with CCSO"};
                }
                continue;
            }
            if (plane >= num_planes(sequence)) {
                return Error{"ccso_planes beyond NumPlanes"};
            }
            auto const ok = validate_ccso_reuse(
                sequence,
                frame,
                layout,
                refs,
                derived,
                CcsoReusePlane{.index = plane, .params = *params, .reuse = reuse}
            );
            if (!ok) {
                return ok;
            }
        }
    }
    bool const grain_read = film_grain_signaled(sequence, frame);
    if ((!grain_read && frame.film_grain) || (grain_read && sph && !frame.film_grain)) {
        return Error{"apply_grain is 0 unless read, and 1 for single pictures"};
    }
    if (frame.film_grain && frame.film_grain->model_id > 7) {
        return Error{"fgm_id is 3 bits"};
    }
    return {};
}

// The quantizer a frame derives instead of reading it: from bru_ref for an inactive BRU frame,
// the average of ClosestPast and ClosestFuture (after 7.9) for a TIP output frame without
// explicit QP.
QuantizationParams derived_quantizer(
    References const& refs,
    DerivedReferences const& derived,
    FrameHeader const& frame
) {
    QuantizationParams q;
    std::optional<BruParams> const& bru = inter_of(frame).bru;
    if (bru && bru->inactive) {
        ReferenceFrame const& ref = refs.at(slot_of(derived, bru->ref));
        q.base_q_idx = ref.base_q_idx;
        q.delta_q_u_ac = ref.delta_q_u_ac;
        q.delta_q_v_ac = ref.delta_q_v_ac;
        return q;
    }
    ReferenceFrame const& past = refs.at(slot_of(derived, derived.tip_past));
    ReferenceFrame const& future = refs.at(slot_of(derived, derived.tip_future));
    q.base_q_idx = static_cast<uint16_t>((past.base_q_idx + future.base_q_idx + 1) / 2);
    q.delta_q_u_ac = static_cast<int8_t>(asr(past.delta_q_u_ac + future.delta_q_u_ac + 1, 1));
    q.delta_q_v_ac = static_cast<int8_t>(asr(past.delta_q_v_ac + future.delta_q_v_ac + 1, 1));
    return q;
}

bool same_quantizer(QuantizationParams const& a, QuantizationParams const& b) {
    return a.base_q_idx == b.base_q_idx && a.delta_q_y_dc == b.delta_q_y_dc
           && a.delta_q_u_dc == b.delta_q_u_dc && a.delta_q_u_ac == b.delta_q_u_ac
           && a.delta_q_v_dc == b.delta_q_v_dc && a.delta_q_v_ac == b.delta_q_v_ac;
}

bool default_tile_info(TileInfo const& info) {
    auto const* uniform = std::get_if<UniformTileSpacing>(&info.spacing);
    return uniform != nullptr && uniform->cols_log2 == 0 && uniform->rows_log2 == 0
           && info.context_update_tile_id == 0 && info.tile_size_bytes == 4;
}

// A TIP output frame or one with bru_inactive: what it reads after the motion vector syntax,
// and the defaults of everything else.
std::expected<void, std::string_view> validate_header_only(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    InterFrameParams const& inter = inter_of(frame);
    bool const tip = tip_output(frame);
    if (tip && sequence.inter.enable_tip_explicit_qp) {
        if (auto const ok = validate_quantization(sequence, frame); !ok) {
            return ok;
        }
        if (frame.delta_q_res) {
            return Error{"a TIP output frame reads no delta_q_present"};
        }
    } else if (!same_quantizer(
                   frame.quantization,
                   derived_quantizer(references(sequence, context, frame), derived, frame)
               )) {
        return Error{"a quantizer that is not read is derived from the references"};
    }
    if (inter.allow_df_sub_pu && (!tip || !sequence.inter.enable_df_sub_pu)) {
        return Error{"allow_df_sub_pu is 0 unless read"};
    }
    if (tip && tip_of(inter).apply_deblocking) {
        auto const layout = tile_layout(sequence, frame);
        if (!layout) {
            return Error{layout.error()};
        }
        if (auto const ok = validate_tile_info(sequence, frame, *layout); !ok) {
            return ok;
        }
    } else if (!default_tile_info(frame.tile_info)) {
        return Error{"tile info that is not read holds the defaults"};
    }
    FrameHeader const defaults;
    RestorationParams const& lr = frame.restoration;
    bool const restoration_default = lr.types == defaults.restoration.types
                                     && lr.luma_unit_shift == 3 && lr.chroma_unit_shift == 3
                                     && lr.frame_filters == defaults.restoration.frame_filters
                                     && lr.temporal_ref == defaults.restoration.temporal_ref;
    bool const deblocking_default = frame.deblocking.apply == defaults.deblocking.apply
                                    && frame.deblocking.delta_q == defaults.deblocking.delta_q;
    if (frame.disable_cdf_update || frame.segmentation || frame.qm || frame.delta_q_res
        || frame.allow_tcq || frame.allow_parity_hiding || !deblocking_default || frame.gdf
        || frame.cdef || !restoration_default || frame.ccso || frame.tx_mode != TxMode::Select
        || frame.reduced_tx_set != 0 || inter.reference_select || inter.skip_mode_present
        || inter.allow_bawp || inter.allow_warpmv_mode || inter.global_motion) {
        return Error{"TIP output and BRU inactive frames hold the defaults of what they skip"};
    }
    if (inter.bru && !inter.bru->tile_active.empty()) {
        return Error{"bru_tile_active is not read for an inactive frame"};
    }
    return validate_ccso_and_film_grain(
        sequence,
        frame,
        TileLayout{},
        true,
        references(sequence, context, frame),
        &derived
    );
}

// use_global_motion with our_ref, their_ref and the models, AV2 spec 6.17.9.
std::expected<void, std::string_view> validate_global_motion(
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame,
    DerivedReferences const& derived
) {
    std::optional<GlobalMotionParams> const& gm = inter_of(frame).global_motion;
    if (!gm) {
        return {};
    }
    if (!sequence.inter.enable_global_motion) {
        return Error{"use_global_motion needs enable_global_motion"};
    }
    int const total = derived.num_total_refs;
    if (std::cmp_greater(gm->our_ref, total)
        || (is_switch(frame) && std::cmp_not_equal(gm->our_ref, total))) {
        return Error{"our_ref is at most NumTotalRefs, and NumTotalRefs in switch frames"};
    }
    int their_count = 0;
    if (std::cmp_less(gm->our_ref, total)) {
        if (derived.order_hints[gm->our_ref] == restricted_order_hint) {
            return Error{"our_ref names a reference that is not restricted"};
        }
        ReferenceFrame const& ref = refs.at(derived.ref_frame_idx[gm->our_ref]);
        their_count = ref.num_total_refs;
        if (std::cmp_less(gm->their_ref, their_count)
            && ref.saved_order_hints[gm->their_ref] == restricted_order_hint) {
            return Error{"SavedOrderHints[refIdx][their_ref] is not restricted"};
        }
    }
    if (their_count == 0 ? gm->their_ref != 0
                         : std::cmp_greater_equal(gm->their_ref, their_count)) {
        return Error{"their_ref is below RefNumTotalRefs of our_ref, 0 unless read"};
    }
    for (int r = 0; r < refs_per_frame; ++r) {
        GlobalMotionModel const& model = gm->models[static_cast<size_t>(r)];
        if (r >= total || !gm_model_signaled(frame, derived, r)) {
            if (model != GlobalMotionModel{}) {
                return Error{"a global motion model that is not read is the identity"};
            }
            continue;
        }
        WarpParams const& params = model.params;
        bool ok = false;
        switch (model.type) {
        case GlobalMotionType::Identity:
            ok = params == default_warp_params;
            break;
        case GlobalMotionType::RotZoom:
            ok = params[4] == -params[3] && params[5] == params[2];
            break;
        case GlobalMotionType::Affine:
            ok = true;
            break;
        }
        for (int const idx : gm_coded_params(model.type)) {
            ok = ok && gm_param_codable(params, idx);
        }
        if (!ok) {
            return Error{"a global motion model's parameters are codable for its type"};
        }
    }
    return {};
}

// The syntax of an inter frame after the filters: frame_reference_mode() to
// global_motion_params(), and bru_tile_active.
std::expected<void, std::string_view> validate_inter_tail(
    SequenceHeader const& sequence,
    References const& refs,
    FrameHeader const& frame,
    TileLayout const& layout,
    DerivedReferences const& derived
) {
    InterFrameParams const& inter = inter_of(frame);
    if ((is_switch(frame) && inter.skip_mode_present)
        || (!sequence.inter.enable_bawp && inter.allow_bawp)
        || (!inter.motion_modes.delta_warp && inter.allow_warpmv_mode)) {
        return Error{"skip_mode_present, allow_bawp and allow_warpmv_mode are 0 unless read"};
    }
    if (inter.bru) {
        size_t const expected = layout.count() > 1 ? static_cast<size_t>(layout.count()) : 0;
        if (inter.bru->tile_active.size() != expected) {
            return Error{"bru_tile_active has one flag per tile with more than one tile"};
        }
    }
    return validate_global_motion(sequence, refs, frame, derived);
}

} // namespace

// AV2 spec 6.17 (frame header semantics)
std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    auto const start_ok = validate_frame_type(sequence, frame)
                              .and_then([&] {
                                  return validate_layers(sequence, context.layers, frame.obu_type);
                              })
                              .and_then([&] {
                                  return validate_context(sequence, context);
                              })
                              .and_then([&] {
                                  return validate_output_and_refresh(sequence, context, frame);
                              })
                              .and_then([&] {
                                  return validate_frame_size(sequence, frame);
                              });
    if (!start_ok) {
        return start_ok;
    }
    std::optional<DerivedReferences> derived;
    if (frame.inter) {
        if (auto const ok = validate_references(sequence, context, frame); !ok) {
            return ok;
        }
        derived = derive(sequence, context, frame);
        if (auto const ok = validate_inter_tools(
                sequence,
                references(sequence, context, frame),
                frame,
                *derived
            );
            !ok) {
            return ok;
        }
    }
    if (auto const ok = validate_screen_content_and_intrabc(sequence, frame); !ok) {
        return ok;
    }
    if (derived && header_only(frame)) {
        return validate_header_only(sequence, context, frame, *derived);
    }
    DerivedReferences const* const derived_refs = derived ? &*derived : nullptr;
    References const refs = references(sequence, context, frame);
    auto const layout = tile_layout(sequence, frame);
    if (!layout) {
        return Error{layout.error()};
    }
    auto const header_ok = validate_tile_info(sequence, frame, *layout)
                               .and_then([&] {
                                   return validate_quantization(sequence, frame);
                               })
                               .and_then([&] {
                                   return validate_segmentation(sequence, frame, derived_refs);
                               });
    if (!header_ok) {
        return header_ok;
    }
    bool const lossless = coded_lossless(sequence, frame);
    return validate_qm(sequence, frame)
        .and_then([&] {
            return validate_tcq_parity_tx(sequence, frame, lossless);
        })
        .and_then([&] {
            return validate_deblocking(sequence, frame, lossless);
        })
        .and_then([&] {
            return validate_gdf_cdef(sequence, frame, *layout, lossless);
        })
        .and_then([&] {
            return validate_restoration(sequence, frame, *layout, lossless, refs, derived_refs);
        })
        .and_then([&] {
            return validate_ccso_and_film_grain(
                sequence,
                frame,
                *layout,
                lossless,
                refs,
                derived_refs
            );
        })
        .and_then([&] -> std::expected<void, std::string_view> {
            if (!derived) {
                return {};
            }
            return validate_inter_tail(sequence, refs, frame, *layout, *derived);
        });
}

std::expected<void, std::string_view> validate(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    ShowExistingFrameHeader const& frame
) {
    if (!is_sef_obu(frame.obu_type) || sequence.single_picture_header) {
        return Error{"a show existing frame is an SEF OBU, not with a single picture header"};
    }
    auto const start_ok = validate_layers(sequence, context.layers, frame.obu_type).and_then([&] {
        return validate_context(sequence, context);
    });
    if (!start_ok) {
        return start_ok;
    }
    References const refs{sequence, context, false};
    if (!refs.valid(frame.frame_to_show_map_idx)) {
        return Error{"frame_to_show_map_idx names a valid slot below NumRefFrames"};
    }
    ReferenceFrame const& ref = refs.at(frame.frame_to_show_map_idx);
    // AVM rejects a restricted frame either way (see Docs/avm-spec-divergences.md).
    if (ref.order_hint == restricted_order_hint) {
        return Error{"frame_to_show_map_idx names a slot that is not restricted"};
    }
    if (!frame.order_hint) {
        if (ref.shown || ref.implicit_output || ref.immediate_output) {
            return Error{"derive_sef_order_hint shows a frame not yet output nor marked for it"};
        }
    } else if (
        *frame.order_hint >= max_display_order_hint
        || *frame.order_hint
               != display_order_hint(sequence, refs, *frame.order_hint & order_hint_mask(sequence))
    ) {
        return Error{"OrderHint is what get_disp_order_hint gives for sef_order_hint"};
    }
    if (frame.film_grain
        && (!sequence.film_grain_params_present || frame.film_grain->model_id > 7)) {
        return Error{"apply_grain is 0 without film grain; fgm_id is 3 bits"};
    }
    return {};
}

DerivedReferences derive_references(
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    return derive(sequence, context, frame);
}

// AV2 spec 5.18.2 with cur_mfh_id 0.
void write_frame_header(
    BitWriter& writer,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame
) {
    std::optional<DerivedReferences> const derived =
        frame.inter ? std::optional{derive(sequence, context, frame)} : std::nullopt;
    DerivedReferences const* const derived_refs = derived ? &*derived : nullptr;
    References const refs = references(sequence, context, frame);
    writer.put_uvlc(0); // cur_mfh_id
    writer.put_uvlc(sequence.seq_header_id); // seq_header_id_in_frame_header
    write_frame_type_and_order(writer, sequence, frame);
    write_refresh_frame_flags(writer, sequence, frame);
    if (derived) {
        write_inter_params(writer, sequence, context, frame, *derived);
    } else {
        if (frame_size_override(sequence, frame)) {
            put_frame_size(writer, sequence, frame);
        }
        write_screen_content_params(writer, sequence, frame);
        write_intrabc_params(writer, sequence, frame);
    }
    if (tip_output(frame)) {
        InterFrameParams const& inter = inter_of(frame);
        if (sequence.inter.enable_tip_explicit_qp) {
            write_quantization_params(writer, sequence, frame);
        }
        if (sequence.inter.enable_df_sub_pu) {
            writer.put_bit(inter.allow_df_sub_pu);
        }
        if (inter.allow_df_sub_pu) {
            writer.put_bit(tip_of(inter).apply_deblocking); // apply_deblocking_filter_tip
        }
        if (tip_of(inter).apply_deblocking) {
            write_tile_info(writer, sequence, frame, *tile_layout(sequence, frame));
        }
    }
    if (header_only(frame)) {
        write_film_grain_config(writer, sequence, frame);
        return;
    }
    TileLayout const layout = *tile_layout(sequence, frame);
    bool const lossless = coded_lossless(sequence, frame);
    writer.put_bit(frame.disable_cdf_update);
    write_tile_info(writer, sequence, frame, layout);
    write_quantization_params(writer, sequence, frame);
    write_segmentation_params(writer, sequence, frame, derived_refs);
    write_qm_params(writer, sequence, frame);
    if (frame.quantization.base_q_idx > 0) {
        writer.put_bit(frame.delta_q_res.has_value()); // delta_q_present
        if (frame.delta_q_res) {
            writer.put_literal(*frame.delta_q_res, 2);
        }
    }
    write_qm_index(writer, sequence, frame);
    write_tcq_and_parity_hiding(writer, sequence, frame, lossless);
    write_filter_params(writer, sequence, frame, layout, refs, derived_refs);
    if (!lossless) {
        writer.put_bit(frame.tx_mode == TxMode::Select); // tx_mode_select
    }
    if (derived) {
        InterFrameParams const& inter = inter_of(frame);
        writer.put_bit(inter.reference_select);
        if (!is_switch(frame)) {
            writer.put_bit(inter.skip_mode_present);
        }
        if (sequence.inter.enable_bawp) {
            writer.put_bit(inter.allow_bawp);
        }
        if (inter.motion_modes.delta_warp) {
            writer.put_bit(inter.allow_warpmv_mode);
        }
    }
    writer.put_literal(frame.reduced_tx_set, 2);
    if (derived) {
        write_global_motion_params(writer, sequence, refs, frame, *derived);
    }
    write_film_grain_config(writer, sequence, frame);
}

void write_frame_header_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    FrameHeader const& frame,
    std::span<uint8_t const> const tile_group_payload
) {
    BitWriter header;
    if (!is_tip_obu(frame.obu_type)) {
        header.put_bit(true); // is_first_tile_group
    }
    write_frame_header(header, sequence, context, frame);
    std::vector<uint8_t> payload;
    if (header_only(frame)) {
        header.put_trailing_bits();
        payload.assign(header.bytes().begin(), header.bytes().end());
    } else {
        int const tiles = tile_layout(sequence, frame)->count();
        if (tiles > 1) {
            header.put_bit(false); // tile_start_and_end_present_flag
        }
        if (frame.inter && frame.inter->bru && tiles > 1) {
            for (bool const active : frame.inter->bru->tile_active) {
                header.put_bit(active); // bru_tile_active
            }
        }
        header.put_byte_alignment();
        payload.assign(header.bytes().begin(), header.bytes().end());
        payload.insert(payload.end(), tile_group_payload.begin(), tile_group_payload.end());
    }
    FrameLayerIds const layers = context.layers;
    ObuHeader const obu_header{
        .type = frame.obu_type,
        .tlayer_id = layers.tlayer_id,
        .mlayer_id = layers.mlayer_id,
        .xlayer_id = layers.xlayer_id,
    };
    write_obu(out, obu_header, payload);
}

void write_show_existing_frame_obu(
    std::vector<uint8_t>& out,
    SequenceHeader const& sequence,
    FrameHeaderContext const& context,
    ShowExistingFrameHeader const& frame
) {
    BitWriter header;
    header.put_uvlc(0); // cur_mfh_id
    header.put_uvlc(sequence.seq_header_id); // seq_header_id_in_frame_header
    header.put_literal(frame.frame_to_show_map_idx, ceil_log2(sequence.inter.num_ref_frames));
    header.put_bit(!frame.order_hint.has_value()); // derive_sef_order_hint
    if (frame.order_hint) {
        header.put_literal(
            *frame.order_hint & order_hint_mask(sequence),
            sequence.inter.order_hint_bits
        );
    }
    if (sequence.film_grain_params_present) {
        header.put_bit(frame.film_grain.has_value()); // apply_grain
        if (frame.film_grain) {
            header.put_literal(frame.film_grain->model_id, 3);
            header.put_literal(frame.film_grain->grain_seed, 16);
        }
    }
    header.put_trailing_bits();
    FrameLayerIds const layers = context.layers;
    ObuHeader const obu_header{
        .type = frame.obu_type,
        .tlayer_id = layers.tlayer_id,
        .mlayer_id = layers.mlayer_id,
        .xlayer_id = layers.xlayer_id,
    };
    write_obu(out, obu_header, header.bytes());
}

} // namespace nyav2
