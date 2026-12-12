#include "Codec/inter_frame.hpp"
#include "Codec/reference_manager.hpp"
#include "Codec/stream_headers.hpp"
#include "Codec/tip_field.hpp"
#include "check.hpp"

#include <array>
#include <ranges>
#include <utility>

namespace {

void check_tip_output() {
    using namespace nyav2;
    EncoderConfig config;
    config.width = config.height = 64;
    config.thread_count = 1;
    config.inter_tools.tip = ToolSwitch::On;
    config.inter_tools.tip_output = ToolSwitch::On;
    config.screen_content = ScreenContent::Force;
    config.decisions.qm = true;
    auto const sequence = SequenceControl::create(config);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto const header = make_sequence_header(*sequence, true, CflFilter::Default, {});
    PictureControl picture(*sequence, std::move(*Picture::create(64, 64, sequence->format, 0)), 1);
    picture.type = FrameType::Inter;
    picture.plan.kind = PictureKind::Inter;
    picture.plan.is_reference = false;
    picture.plan.reference_slots = {3, 1};
    picture.qindex = 120;
    FrameSetup& setup = picture.frame;
    setup.order_hint = 1;
    setup.inter.use_ref_frame_mvs = true;
    setup.inter.tip = TipFrameMode::AsOutput;
    setup.derived.tip_past = 0;
    setup.derived.tip_future = 1;
    auto& past = setup.context.slots[3].emplace();
    auto& future = setup.context.slots[1].emplace();
    past.frame_width = past.frame_height = future.frame_width = future.frame_height = 64;
    future.counter = 1;
    future.frame_type = FrameType::Inter;
    future.order_hint = 2;
    future.immediate_output = false;
    future.implicit_output = true;
    future.base_q_idx = 131;

    // A header-only frame inherits its quantizer from the two reference slots.
    // The full header validator checks every field skipped by TIP output.
    LoopFilterParams filters;
    filters.cdef.emplace();
    filters.gdf.emplace();
    filters.ccso.emplace();
    constexpr std::array toggle{false, true};
    for (auto const [chroma, screen, segments] :
         std::views::cartesian_product(toggle, toggle, toggle)) {
        past.delta_q_u_ac = chroma ? -9 : 0;
        future.delta_q_u_ac = chroma ? -2 : 0;
        past.delta_q_v_ac = chroma ? -4 : 0;
        future.delta_q_v_ac = chroma ? 11 : 0;
        picture.screen_content = screen;
        if (segments) {
            picture.segmentation.emplace();
            picture.delta_q_res.reset();
        } else {
            picture.segmentation.reset();
            picture.delta_q_res = 2;
        }
        auto const frame = make_frame_header(*sequence, header, picture, filters);
        CHECK(frame.obu_type == ObuType::RegularTip);
        CHECK(frame.quantization.base_q_idx == 130);
        CHECK(frame.quantization.delta_q_u_ac == (chroma ? -5 : 0));
        CHECK(frame.quantization.delta_q_v_ac == (chroma ? 4 : 0));
        CHECK(!frame.allow_screen_content_tools);
        CHECK(!frame.segmentation);
        CHECK(validate(header, setup.context, frame).has_value());
    }
}

} // namespace

int main() {
    check_tip_output();
    using namespace nyav2;
    auto field = make_motion_field(4, 20);
    field.samples[0] = {.valid = true, .offset = 2, .mv = {.row = 8, .col = -16}};
    setup_tip_field(field, 4, true);
    CHECK(field.at(1, 7).valid);
    CHECK(!field.at(1, 8).valid);
    CHECK(field.at(1, 7).offset == 4);
    CHECK(field.at(1, 7).mv == (Mv{.row = 16, .col = -32}));
    MvPredFrame frame;
    frame.order_hint = 3;
    frame.order_hints = {2, 6};
    constexpr auto past = inter_ref(0);
    constexpr auto future = inter_ref(1);
    frame.closest_past = past;
    frame.closest_future = future;
    auto const projected = tip_vectors(frame, field, 1, 7, {.row = 2, .col = -1});
    CHECK(projected[0] == (Mv{.row = 6, .col = -9}));
    CHECK(projected[1] == (Mv{.row = -10, .col = 23}));
    CHECK(tip_vectors(frame, field, 0, 9, {})[0] == Mv{});
    auto pair = make_motion_field(2, 4);
    pair.samples[0] = {.valid = true, .offset = 4, .mv = {.row = -3, .col = 3}};
    pair.samples[1] = {.valid = true, .offset = 4, .mv = {.row = 2, .col = -2}};
    setup_tip_field(pair, 4, true);
    CHECK(pair.at(0, 0).mv == (Mv{.row = -1, .col = 1}));
    CHECK(pair.at(0, 1).mv == pair.at(0, 0).mv);
    InterNeighbours neighbours;
    neighbours.count = 1;
    neighbours.entries[0].ref_frames = {tip_frame, no_ref_frame};
    auto const refs = skip_mode_refs(neighbours, {2, 3}, frame);
    CHECK(refs[0] == 0);
    CHECK(refs[1] == 1);

    // Every 8x8 cell in the TIP region takes the expanded pair at its origin.
    ModeInfoGrid grid(4, 4);
    auto& block = grid.place(PlaneGroup::Luma, {.size = BlockSize::Block16x16});
    block.is_inter = true;
    block.ref_frame = {tip_frame, no_ref_frame};
    block.mv[0] = {.row = 2, .col = -1};
    FrameSetup setup;
    setup.inter.tip = TipFrameMode::AsRef;
    setup.order_hint = 3;
    setup.derived.order_hints = {2, 6};
    SavedMotionField saved;
    saved.width8 = 2;
    saved.height8 = 2;
    saved.mvs.resize(4);
    field.samples[1].mv = {};
    save_block_motion(grid, setup, saved, &frame, &field);
    for (auto const& sample : saved.mvs) {
        CHECK(sample.ref_frame[0] == past);
        CHECK(sample.ref_frame[1] == future);
        CHECK(sample.mv[0] == projected[0]);
        CHECK(sample.mv[1] == projected[1]);
    }
    setup.inter.tip = TipFrameMode::AsOutput;
    save_block_motion(grid, setup, saved, &frame, &field);
    CHECK(saved.mvs[0].mv[0] == (Mv{.row = 4, .col = -8}));
    CHECK(saved.mvs[3].mv[1] == (Mv{.row = -12, .col = 24}));
    return check_result();
}
