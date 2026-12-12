#include "Codec/inter_frame.hpp"

#include "Codec/stream_headers.hpp"
#include "Common/order_hint.hpp"
#include "Entropy/mv_writer.hpp"
#include "Inter/motion_field.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>

namespace nyav2 {

namespace {

[[nodiscard]] RefFrame ref_or_none(int8_t const index) {
    return index < 0 ? RefFrame::None : inter_ref(index);
}

void set_motion_models(InterFrame& frame, InterFrameParams const& params) {
    frame.tools.enabled_motion_modes = {
        false,
        params.motion_modes.interintra,
        params.motion_modes.local_warp,
        params.motion_modes.delta_warp,
        params.motion_modes.extend_warp,
    };
    if (!params.global_motion) {
        return;
    }
    for (size_t i = 0; std::cmp_less(i, frame.tools.num_total_refs); ++i) {
        auto const& model = params.global_motion->models[i];
        if (model.type != GlobalMotionType::Identity) {
            frame.tools.global_motion[i] = true;
            frame.prediction.gm_type[i] = model.type == GlobalMotionType::RotZoom
                                              ? WarpModelType::RotZoom
                                              : WarpModelType::Affine;
            frame.prediction.gm_params[i].params = model.params;
        }
    }
}

} // namespace

InterFrame make_inter_frame(
    SequenceControl const& sequence,
    PictureControl const& picture,
    MotionFieldScratch& scratch,
    MotionField& field
) {
    SequenceHeader const header = make_sequence_header(
        sequence,
        picture.frame.screen_sequence,
        picture.cfl_filter,
        picture.intra_edges
    );
    FrameHeader const frame =
        make_frame_header(sequence, header, picture, picture.coding->filters.params);
    // An inter frame's header has inter parameters. Not a contract: the optional access
    // checker does not see through one.
    if (!frame.inter) {
        std::unreachable();
    }
    InterFrameParams const& params = *frame.inter;
    InterTools const& seq = header.inter;
    DerivedReferences const& derived = picture.frame.derived;
    int const refs = derived.num_total_refs;

    InterFrame out;
    InterFrameTools& tools = out.tools;
    tools.num_total_refs = refs;
    tools.num_same_ref_compound = std::min<int>(seq.num_same_ref_compound, refs);
    tools.order_hint = static_cast<int>(frame.order_hint);
    for (size_t i = 0; std::cmp_less(i, refs); ++i) {
        tools.ref_order_hints[i] = derived.order_hints[i];
    }
    tools.furthest_future =
        derived.furthest_future >= 0 ? int{derived.furthest_future} : no_ref_frame;
    tools.reference_select = params.reference_select;
    tools.skip_mode_present = params.skip_mode_present;
    tools.allow_warpmv_mode = params.allow_warpmv_mode;
    tools.enable_six_param_warp_delta = seq.enable_six_param_warp_delta;
    set_motion_models(out, params);
    tools.opfl_refine = params.opfl_refine;
    tools.enable_refinemv = seq.enable_refinemv;
    tools.enable_cwp = seq.enable_cwp;
    tools.enable_masked_compound = seq.enable_masked_compound;
    tools.allow_bawp = params.allow_bawp;
    tools.enable_adaptive_mvd = seq.enable_adaptive_mvd;
    tools.enable_mvd_sign_derive = seq.enable_mvd_sign_derive;
    tools.force_integer_mv = frame.force_integer_mv;
    tools.frame_precision = params.mv_precision;
    tools.per_block_precision = seq.enable_flex_mvres;
    tools.max_drl_bits = params.max_drl_bits;
    if (params.interpolation_filter == InterpolationFilter::Switchable) {
        tools.interpolation_filter.reset();
    } else {
        tools.interpolation_filter = picture.frame.inter.interpolation_filter;
    }

    MvPredFrame& prediction = out.prediction;
    prediction.mi_rows = sequence.mi_rows;
    prediction.mi_cols = sequence.mi_cols;
    prediction.sb_size = sequence.superblock_size;
    prediction.order_hint = static_cast<int>(frame.order_hint);
    for (size_t i = 0; std::cmp_less(i, refs); ++i) {
        int const hint = derived.order_hints[i];
        prediction.order_hints[i] = hint;
        int const distance = relative_dist(prediction.order_hint, hint);
        prediction.frame_distance[i] = hint == restricted_order_hint ? -distance : distance;
    }
    prediction.num_past_refs = derived.num_past_refs;
    prediction.num_future_refs = derived.num_future_refs;
    prediction.orig_closest_past = ref_or_none(derived.closest_past);
    prediction.orig_closest_future = ref_or_none(derived.closest_future);
    prediction.closest_past =
        params.use_ref_frame_mvs ? ref_or_none(derived.tip_past) : prediction.orig_closest_past;
    prediction.closest_future =
        params.use_ref_frame_mvs ? ref_or_none(derived.tip_future) : prediction.orig_closest_future;
    prediction.frame_mv_precision = params.mv_precision;
    prediction.frame_is_intra = false;
    prediction.use_ref_frame_mvs = params.use_ref_frame_mvs;
    prediction.enable_mv_traj = seq.enable_mv_traj;
    prediction.enable_refmvbank = seq.enable_refmvbank;
    prediction.drl_reorder = seq.drl_reorder;
    prediction.max_drl_bits_minus_1 = params.max_drl_bits - 1;
    prediction.max_bvp_drl_bits_minus_1 = seq.max_bvp_drl_bits - 1;
    // skip_mode_params: the first two references, or the first twice where their distances
    // differ by more than one picture (a restricted reference counts as distance 0).
    if (refs > 1) {
        auto const distance = [&](size_t i) {
            return derived.order_hints[i] == restricted_order_hint
                       ? 0
                       : std::abs(prediction.frame_distance[i]);
        };
        out.skip_mode_frame = {0, std::abs(distance(0) - distance(1)) > 1 ? 0 : 1};
    }
    // 7.9: the references' saved motion projected onto the frame for the temporal candidates.
    // The pair it leaves in ClosestPast and ClosestFuture is the TIP pair the frame header
    // derived (None without TIP).
    if (params.use_ref_frame_mvs) {
        std::array<SavedMotionField const*, refs_per_frame> saved{};
        for (size_t i = 0; std::cmp_less(i, refs); ++i) {
            saved[i] = &picture.references[i]->saved_motion_field();
        }
        [[maybe_unused]] ProjectedMotionField const projected = project_motion_field(
            prediction,
            {
                .frame_width = sequence.width,
                .frame_height = sequence.height,
                .num_total_refs = refs,
                .proj_step = params.tmvp_sample_step,
                .enable_tip = seq.tip != TipMode::Disabled,
                .reduced_ref_frame_mvs_mode = seq.reduced_ref_frame_mvs_mode,
                .bru_ref = RefFrame::None,
            },
            std::span{saved}.first(static_cast<size_t>(refs)),
            scratch,
            field
        );
        NY_ASSERT(
            projected.closest_past == prediction.closest_past
            && projected.closest_future == prediction.closest_future
        );
    } else {
        reset_motion_field(field, sequence.mi_rows, sequence.mi_cols);
    }
    return out;
}

InterNeighbour inter_neighbour(
    bool const skip_mode,
    bool const skip,
    bool const masked_compound,
    MvPrecision const frame_precision,
    MvRefBlock const& motion,
    InterpFilter const frame_filter
) {
    auto const& ref_frame = motion.ref_frame;
    bool const is_inter = motion.is_inter;
    auto const number = [](RefFrame const ref) {
        return ref == RefFrame::None ? no_ref_frame : static_cast<int>(ref);
    };
    return {
        .ref_frames = {number(ref_frame[0]), number(ref_frame[1])},
        .is_inter = is_inter,
        .skip_mode = skip_mode,
        .skip = skip,
        .use_amvd = is_inter && motion.use_amvd,
        .comp_group_idx = masked_compound ? 1 : 0,
        .interp_filter = is_inter ? motion.filter : frame_filter,
        .motion_mode = motion.motion_mode,
        .use_most_probable_precision = is_inter && motion.precision == frame_precision,
        .precision = is_inter ? motion.precision : frame_precision,
    };
}

InterpFilter choose_interpolation_filter(
    SequenceControl const& sequence,
    PictureControl const& picture,
    SuperblockMotion& motion
) {
    PictureFeatures const& features = picture.features;
    MvPrecision const precision = picture.frame.inter.mv_precision;
    constexpr uint8_t first_search_level = interp_filter_count;
    if (features.inter_frame_filter < first_search_level) {
        return static_cast<InterpFilter>(features.inter_frame_filter);
    }
    // Every filter predicts a whole-sample vector alike.
    if (precision <= MvPrecision::OnePel) {
        return InterpFilter::EightTap;
    }
    DerivedReferences const& derived = picture.frame.derived;
    auto const order_hint = static_cast<int>(picture.frame.order_hint);
    int nearest = -1;
    int nearest_distance = 0;
    int const refs = derived.num_total_refs;
    for (int ref = 0; ref < refs; ++ref) {
        int const hint = derived.order_hints[static_cast<size_t>(ref)];
        if (hint == restricted_order_hint) {
            continue;
        }
        int const distance = std::abs(relative_dist(order_hint, hint));
        if (nearest < 0 || distance < nearest_distance) {
            nearest = ref;
            nearest_distance = distance;
        }
    }
    if (nearest < 0) {
        return InterpFilter::EightTap;
    }
    ReferenceEntry const& entry = *picture.references[static_cast<size_t>(nearest)];
    SearchPlane const plane = search_plane(entry.reconstruction(), 0);
    MotionReference const reference{
        .ref = nearest,
        .plane = plane,
        .pyramid = entry.reconstruction_pyramid().planes(plane),
    };
    ConstPlaneView const source = picture.source.coded_plane(0);
    std::inplace_vector<SearchPlane, max_pyramid_levels> const source_planes =
        picture.source_pyramid.planes(search_plane(picture.source, 0));
    // The plan of the picture's own estimation; a picture that runs none (`motion_search_level`
    // 0) gets the least one.
    MotionEstimationPlan const plan =
        motion_estimation_plan(features, picture.source_pyramid.levels());
    MotionSearchKernels const kernels = motion_kernels(*sequence.kernels);
    auto const no_cost = [](std::span<Mv const>, std::span<MotionCost> const costs) {
        std::ranges::fill(costs, MotionCost{0});
    };

    // EIGHTTAP_SMOOTH is no candidate. It wins this comparison on the pictures far from their
    // reference, where averaging the reference's noise lowers the error, and those are the
    // pictures the rest refer to: the blur is passed on, which one step of prediction cannot see.
    constexpr std::array filters{
        InterpFilter::EightTap,
        InterpFilter::EightTapSharp,
    };
    constexpr int block_side = motion_area_side / 2;
    std::array<MotionCost, filters.size()> error{};
    // Every fourth area of every fourth row, every second of every second, or every area.
    constexpr std::array<int, 3> strides{4, 2, 1};
    size_t const sample = features.inter_frame_filter - first_search_level;
    int const step = motion_area_side * strides[std::min(sample, strides.size() - 1)];
    for (int y = 0; y + motion_area_side <= source.height; y += step) {
        for (int x = 0; x + motion_area_side <= source.width; x += step) {
            motion.estimate(
                {.x = x, .y = y, .width = motion_area_side, .height = motion_area_side},
                source,
                source_planes,
                {&reference, 1},
                plan,
                kernels
            );
            for (int by = y; by < y + motion_area_side; by += block_side) {
                for (int bx = x; bx < x + motion_area_side; bx += block_side) {
                    std::optional<MotionEstimate> const estimate =
                        motion.find(nearest, bx, by, block_side, block_side);
                    if (!estimate) {
                        continue;
                    }
                    std::array<Mv, 1> const start{to_mv(estimate->match.mv)};
                    SearchBlock const target{
                        .source = source.subview(bx, by, block_side, block_side),
                        .x = bx,
                        .y = by,
                    };
                    for (size_t f = 0; f < filters.size(); ++f) {
                        error[f] += subpel_search(
                                        target,
                                        plane,
                                        {
                                            .starts = start,
                                            .pattern = square_pattern,
                                            .precision = precision,
                                            .max_moves = 2,
                                            .filter = filters[f],
                                        },
                                        sequence.bit_depth,
                                        no_cost,
                                        kernels
                        )
                                        .distortion;
                    }
                }
            }
        }
    }
    return filters[static_cast<size_t>(std::ranges::min_element(error) - error.begin())];
}

std::array<int, 2> skip_mode_refs(
    InterNeighbours const& npos_buf,
    std::array<int, 2> const skip_mode_frame,
    MvPredFrame const& frame
) {
    for (InterNeighbour const& neighbour : npos_buf.list()) {
        if (neighbour.ref_frames[0] == tip_frame) {
            int const a = static_cast<int>(frame.closest_past);
            int const b = static_cast<int>(frame.closest_future);
            return {std::min(a, b), std::max(a, b)};
        }
        if (is_inter_ref_frame(neighbour.ref_frames[0])
            && is_inter_ref_frame(neighbour.ref_frames[1])) {
            return neighbour.ref_frames;
        }
        if (is_inter_ref_frame(neighbour.ref_frames[0])) {
            break;
        }
    }
    return skip_mode_frame;
}

int new_mv_context(MvPredBlock const& block, MvPredFrame const& frame, MvRefGrid const& grid) {
    bool const compound = block.ref_frame[1] != RefFrame::None;
    int new_mv_count = 0;
    // 7.11.3, scan_point_ctx.
    auto const scan = [&](int const delta_row, int const delta_col) {
        int const row = block.mi_row + delta_row;
        int const col = block.mi_col + delta_col;
        MiTile const& tile = block.tile;
        if (row < tile.row_start || row >= tile.row_end || col < tile.col_start
            || col >= tile.col_end) {
            return false;
        }
        MvRefBlock const* const neighbour = grid.block_at(row, col);
        if (neighbour == nullptr || !neighbour->is_inter) {
            return false;
        }
        PredictionMode const mode = neighbour->mode;
        if (!compound) {
            for (size_t list = 0; list < 2; ++list) {
                if (neighbour->ref_frame[list] == block.ref_frame[0]) {
                    bool const has_new = mode == PredictionMode::NewNewMv
                                         || mode == PredictionMode::NewMv
                                         || (list == 0 ? mode == PredictionMode::NewNearMv
                                                             || mode == PredictionMode::JointNewMv
                                                       : mode == PredictionMode::NearNewMv);
                    if (has_new) {
                        new_mv_count = std::min(3, new_mv_count + 1);
                    }
                    return true;
                }
            }
            return false;
        }
        bool found = neighbour->ref_frame[0] == RefFrame::Tip
                     && frame.closest_past == block.ref_frame[0]
                     && frame.closest_future == block.ref_frame[1];
        found = found
                || (neighbour->ref_frame[0] == block.ref_frame[0]
                    && neighbour->ref_frame[1] == block.ref_frame[1]);
        if (found && has_newmv(mode)) {
            new_mv_count = std::min(3, new_mv_count + 1);
        }
        return found;
    };
    int const bw4 = block_width_mi(block.size);
    int const bh4 = block_height_mi(block.size);
    bool const left_a = scan(bh4 - 1, -1);
    bool const above_a = scan(-1, bw4 - 1);
    bool const left_b = scan(0, -1);
    bool const above_b = scan(-1, 0);
    int const nearest = ((above_a || above_b) ? 1 : 0) + ((left_a || left_b) ? 1 : 0);
    return nearest + (new_mv_count > 0 ? 2 : 0);
}

} // namespace nyav2
