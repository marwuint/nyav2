#include "Codec/tip_prediction.hpp"

#include "Codec/decision_search.hpp"
#include "Codec/tip_field.hpp"
#include "Common/bit_math.hpp"
#include "Inter/motion_field.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace nyav2 {
namespace {

struct TipRegion {
    int plane;
    int x;
    int y;
    Mv base;
};

// AV2 spec 7.10.6 and 7.13.3.2, equal weights and no optical flow. Samples
// are rounded only after averaging the two predictions.
void tip_region(
    SequenceControl const& sequence,
    PictureControl const& picture,
    TipRegion region,
    PlaneView dst,
    InterWorkspace& workspace
) {
    auto const [plane, x, y, base] = region;
    if (!picture.inter) {
        std::unreachable();
    }
    auto const& frame = picture.inter->prediction;
    auto const& field = picture.coding->motion_field;
    int const sx = plane == 0 ? 0 : subsampling_x(sequence.format);
    int const sy = plane == 0 ? 0 : subsampling_y(sequence.format);
    int const width = 16 / (1 + sx);
    int const height = 16 / (1 + sy);
    std::array const refs{ref_index(frame.closest_past), ref_index(frame.closest_future)};
    std::array<std::array<InterPred, 256>, 2> samples{};
    for (int i = 0; i < dst.height; i += height) {
        for (int j = 0; j < dst.width; j += width) {
            int const px = x + j;
            int const py = y + i;
            auto const vectors =
                tip_vectors(frame, field, py * (1 + sy) / 8, px * (1 + sx) / 8, base);
            std::array<ConstInterPredView, 2> lists{};
            for (size_t list = 0; list < 2; ++list) {
                auto const& reference = picture.references[refs[list]]->reconstruction();
                auto const position =
                    inter_position(px, py, vectors[list], MvUnit::EighthLuma, {.x = sx, .y = sy});
                InterPredView const pred(samples[list].data(), width, width, height);
                predict_inter_compound(
                    reference.coded_plane(plane),
                    position,
                    InterpFilter::EightTapSharp,
                    pred,
                    sequence.bit_depth,
                    convolve_kernels(*sequence.kernels, &workspace)
                );
                lists[list] = pred;
            }
            sequence.kernels->compound_average(
                lists[0],
                lists[1],
                cwp_equal,
                dst.subview(j, i, width, height),
                sequence.bit_depth
            );
        }
    }
}

} // namespace

// Limit the initial search to two-sided pairs and complete 16x16 regions.
// Compare a sample of the interpolated luma against both colocated references.
void choose_tip_reference(
    SequenceControl const& sequence,
    PictureControl& picture,
    MotionFieldScratch& scratch
) {
    if (!picture.inter) {
        std::unreachable();
    }
    auto& inter = *picture.inter;
    auto const& frame = inter.prediction;
    if (!picture.frame.inter.use_ref_frame_mvs || sequence.width % 16 != 0
        || sequence.height % 16 != 0 || frame.num_past_refs == 0 || frame.num_future_refs == 0
        || !is_frame_ref(frame.closest_past) || !is_frame_ref(frame.closest_future)) {
        return;
    }
    auto const past = ref_index(frame.closest_past);
    auto const future = ref_index(frame.closest_future);
    if (picture.references[past]->saved_motion_field().kind == SavedFrameKind::Intra
        && picture.references[future]->saved_motion_field().kind == SavedFrameKind::Intra) {
        return;
    }
    int const offset = std::min(
        max_frame_distance,
        relative_dist(frame.order_hints[future], frame.order_hints[past])
    );
    if (offset <= 0) {
        return;
    }
    auto const src = std::as_const(picture.source).coded_plane(0);
    auto const first = picture.references[past]->reconstruction().coded_plane(0);
    auto const second = picture.references[future]->reconstruction().coded_plane(0);
    setup_tip_field(picture.coding->motion_field, offset, true);
    int64_t tip = 0;
    int64_t previous = 0;
    int64_t next = 0;
    InterWorkspace workspace{};
    std::array<Sample, 256> samples{};
    PlaneView const tmp(samples.data(), 16, 16, 16);
    for (int y = 0; y < sequence.height; y += 64) {
        for (int x = 0; x < sequence.width; x += 64) {
            tip_region(sequence, picture, {.plane = 0, .x = x, .y = y, .base = {}}, tmp, workspace);
            for (int i = 0; i < 16; ++i) {
                for (size_t j = 0; j < 16; ++j) {
                    auto const col = static_cast<size_t>(x) + j;
                    int const v = src.row(y + i)[col];
                    tip += std::abs(v - tmp.row(i)[j]);
                    previous += std::abs(v - first.row(y + i)[col]);
                    next += std::abs(v - second.row(y + i)[col]);
                }
            }
        }
    }
    if (tip > std::min(previous, next)) {
        // With TIP disabled, regular temporal predictors read the projected
        // motion field before TIP scaling and hole filling.
        inter = make_inter_frame(sequence, picture, scratch, picture.coding->motion_field);
        return;
    }
    inter.tools.tip_enabled = true;
    picture.frame.inter.tip = TipFrameMode::AsRef;
}

// The unreferenced pictures can use a header-only output without changing the
// later frames' reference or CDF state. Compare all planes to the filtered result.
void choose_tip_output(SequenceControl const& sequence, PictureControl& picture) {
    if (picture.plan.is_reference || !picture.frame.inter.tip || !sequence.inter_tools.tip_output) {
        return;
    }
    InterWorkspace workspace{};
    std::array<Sample, 256> samples{};
    auto const evaluate = [&](bool write) {
        int64_t delta = 0;
        for (int plane = 0; plane < picture.source.plane_count(); ++plane) {
            int const w = 16 / (1 + (plane == 0 ? 0 : subsampling_x(sequence.format)));
            int const h = 16 / (1 + (plane == 0 ? 0 : subsampling_y(sequence.format)));
            PlaneView const tmp(samples.data(), w, w, h);
            auto const src = std::as_const(picture.source).coded_plane(plane);
            auto const recon = picture.reconstruction->coded_plane(plane);
            for (int y = 0; y < sequence.height / 16 * h; y += h) {
                for (int x = 0; x < sequence.width / 16 * w; x += w) {
                    tip_region(
                        sequence,
                        picture,
                        {.plane = plane, .x = x, .y = y, .base = {}},
                        tmp,
                        workspace
                    );
                    auto const block = recon.subview(x, y, w, h);
                    for (int i = 0; i < h; ++i) {
                        auto const row = block.row(i);
                        if (write) {
                            std::ranges::copy(tmp.row(i), row.begin());
                            continue;
                        }
                        for (size_t j = 0; j < row.size(); ++j) {
                            int const v = src.row(y + i)[static_cast<size_t>(x) + j];
                            int const a = v - tmp.row(i)[j];
                            int const b = v - row[j];
                            delta += (a * a) - (b * b);
                        }
                    }
                }
            }
        }
        return delta;
    };
    if (evaluate(false) <= 0) {
        evaluate(true);
        picture.frame.inter.tip = TipFrameMode::AsOutput;
    }
}

void set_tip_output_header(FrameHeader& frame, PictureControl const& picture) {
    auto const& setup = picture.frame;
    auto const reference = [&](int ref) -> ReferenceFrame const& {
        auto const index = picture.plan.reference_slots[static_cast<size_t>(ref)];
        return *setup.context.slots[index];
    };
    // AV2 spec 5.18.2. Without explicit QP the decoder averages the base index
    // and both chroma AC deltas with Round2, including for negative deltas.
    auto const& past = reference(setup.derived.tip_past);
    auto const& future = reference(setup.derived.tip_future);
    frame.obu_type = picture.plan.leading ? ObuType::LeadingTip : ObuType::RegularTip;
    frame.quantization = {
        .base_q_idx = static_cast<uint16_t>(round_shift(past.base_q_idx + future.base_q_idx, 1)),
        .delta_q_u_ac =
            static_cast<int8_t>(round_shift(past.delta_q_u_ac + future.delta_q_u_ac, 1)),
        .delta_q_v_ac =
            static_cast<int8_t>(round_shift(past.delta_q_v_ac + future.delta_q_v_ac, 1)),
    };
    frame.allow_screen_content_tools = false;
    frame.tile_info = {};
    frame.segmentation.reset();
    frame.qm.reset();
    frame.tx_mode = TxMode::Select;
    frame.reduced_tx_set = 0;
    frame.delta_q_res.reset();
    frame.allow_tcq = false;
    frame.allow_parity_hiding = false;
    frame.deblocking = {};
    frame.gdf.reset();
    frame.cdef.reset();
    frame.restoration = {};
    frame.ccso.reset();
    if (!frame.inter) {
        std::unreachable();
    }
    frame.inter->primary_ref_frame = primary_ref_choose;
    frame.inter->interpolation_filter = InterpolationFilter::EightTap;
    frame.inter->motion_modes =
        {.interintra = false, .local_warp = false, .delta_warp = false, .extend_warp = false};
}

namespace decision {

void SuperblockSearch::predict_tip_block(
    PartitionBlock const& block,
    InterChoice const& choice,
    int planes
) {
    for (int plane = 0; plane < planes; ++plane) {
        int const w = block_width(block.size) / (1 + ss_x(plane));
        int const h = block_height(block.size) / (1 + ss_y(plane));
        PlaneView const dst(buffers_.inter_prediction[static_cast<size_t>(plane)].data(), w, w, h);
        tip_region(
            sequence_,
            picture_,
            {
                .plane = plane,
                .x = block.mi_col * 4 / (1 + ss_x(plane)),
                .y = block.mi_row * 4 / (1 + ss_y(plane)),
                .base = choice.mv[0],
            },
            dst,
            *buffers_.inter
        );
    }
}

} // namespace decision
} // namespace nyav2
