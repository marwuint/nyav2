#include "Codec/block_geometry.hpp"
#include "Codec/candidate_policy.hpp"
#include "Codec/speed_features.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <span>

// The preset policy's partition rules that read cheap evidence before the search: the depth
// window around the sides motion estimation predicts, rectangles only where the motion points
// at them, PARTITION_NONE skipped next to small neighbours, and the cost exits the answer
// carries. Each rule at level 0 leaves the answer as it was.

namespace {

using nyav2::all_candidates;
using nyav2::BlockRect;
using nyav2::BlockSize;
using nyav2::DecisionPicture;
using nyav2::motion_square_count;
using nyav2::motion_square_slot;
using nyav2::PartitionCandidates;
using nyav2::PartitionFeatures;
using nyav2::PartitionSet;
using nyav2::PartitionType;
using nyav2::PictureFeatures;
using nyav2::PresetPolicy;
using nyav2::SquareMotion;

using Area = std::array<SquareMotion, motion_square_count>;

// The rate multiplier of qindex 145 at 10 bits: a bit is worth about 281 squared errors.
constexpr int64_t rdmult = 576000;

// Every square of the area, each with `per_sample(side)` SAD per sample and the vector
// `vector(x, y)` for the square at (x, y).
template<typename PerSample, typename Vector>
Area area_of(PerSample const& per_sample, Vector const& vector) {
    Area area;
    for (int side = 8; side <= 64; side *= 2) {
        for (int y = 0; y < 64; y += side) {
            for (int x = 0; x < 64; x += side) {
                auto const [row, col] = vector(x, y);
                area[motion_square_slot(side, x, y)] = {
                    .sad = static_cast<uint32_t>(per_sample(side) * side * side),
                    .ref = 0,
                    .row = static_cast<int16_t>(row),
                    .col = static_cast<int16_t>(col),
                };
            }
        }
    }
    return area;
}

// One vector everywhere, and a SAD that splitting does not lower: the area is one block.
Area uniform_area() {
    return area_of(
        [](int) {
            return 6;
        },
        [](int, int) {
            return std::array{0, 0};
        }
    );
}

// Splitting lowers the SAD at every size, and no square is flat: the area is 8x8 blocks.
Area busy_area() {
    return area_of(
        [](int side) {
            return side * 4;
        },
        [](int, int) {
            return std::array{0, 0};
        }
    );
}

// The left half moves one way and the right half another, each half uniform.
Area halves_area() {
    return area_of(
        [](int) {
            return 6;
        },
        [](int x, int) {
            return x < 32 ? std::array{0, 0} : std::array{5, 5};
        }
    );
}

PartitionSet square_legal() {
    PartitionSet legal;
    for (PartitionType const p : {PartitionType::None, PartitionType::Horz, PartitionType::Vert}) {
        legal.insert(p);
    }
    return legal;
}

PartitionSet rect_legal() {
    return square_legal();
}

PartitionCandidates answer(
    PictureFeatures const& speed,
    BlockRect rect,
    std::span<SquareMotion const> motion,
    BlockSize left = BlockSize::Invalid,
    BlockSize above = BlockSize::Invalid
) {
    DecisionPicture const picture{.speed = speed, .qindex = 145, .mi_rows = 270, .mi_cols = 480};
    bool const square = block_width(rect.size) == block_height(rect.size);
    PartitionFeatures features{
        .block =
            {
                .picture = &picture,
                .rect = rect,
                .luma = {},
                .left_joint_mode = 0,
                .above_joint_mode = 0,
                .left_size = left,
                .above_size = above,
                .source = {},
            },
        .legal = square ? square_legal() : rect_legal(),
        .depth = rect.size == BlockSize::Block64x64 ? 0 : 1,
        .rect_depth = square ? 0 : 1,
        .rdmult = rdmult,
        .motion = motion,
    };
    return PresetPolicy{}.partitions(features);
}

bool has(PartitionCandidates const& candidates, PartitionType p) {
    return std::ranges::find(candidates.items, p) != candidates.items.end();
}

// A quadtree preset (rect level 0) with every new rule off.
PictureFeatures quadtree() {
    PictureFeatures speed;
    speed.rect_partition_level = 0;
    speed.partition_early_exit = 0;
    return speed;
}

constexpr BlockRect whole{.mi_row = 16, .mi_col = 32, .size = BlockSize::Block64x64};
constexpr BlockRect quadrant{.mi_row = 16, .mi_col = 32, .size = BlockSize::Block32x32};
constexpr BlockRect small{.mi_row = 16, .mi_col = 32, .size = BlockSize::Block16x16};

void the_new_rules_at_level_0_change_nothing() {
    PictureFeatures const speed = quadtree();
    Area const busy = busy_area();
    for (BlockRect const rect : {whole, quadrant, small}) {
        PartitionCandidates const with =
            answer(speed, rect, busy, BlockSize::Block8x8, BlockSize::Block8x8);
        PartitionCandidates const without = answer(speed, rect, {});
        CHECK(with == without);
    }
}

// The window keeps one depth below the finest predicted side and one above the coarsest.
void the_depth_window_follows_the_motion() {
    PictureFeatures speed = quadtree();
    speed.partition_depth_prediction = 2;
    speed.partition_depth_window = 3;
    Area const uniform = uniform_area();
    // Predicted 64: the area is coded whole or split once.
    PartitionCandidates const top = answer(speed, whole, uniform);
    CHECK(has(top, PartitionType::None));
    CHECK(has(top, PartitionType::Horz));
    PartitionCandidates const below = answer(speed, quadrant, uniform);
    CHECK(has(below, PartitionType::None));
    CHECK(!has(below, PartitionType::Horz));

    // Predicted 8: the 64x64 and 32x32 blocks are not coded whole.
    Area const busy = busy_area();
    PartitionCandidates const busy_top = answer(speed, whole, busy);
    CHECK(!has(busy_top, PartitionType::None));
    CHECK(has(busy_top, PartitionType::Horz));
    CHECK(!has(answer(speed, quadrant, busy), PartitionType::None));
    PartitionCandidates const busy_small = answer(speed, small, busy);
    CHECK(has(busy_small, PartitionType::None));
    CHECK(has(busy_small, PartitionType::Horz));

    // Without motion (an intra picture) the window has nothing to follow.
    CHECK(answer(speed, quadrant, {}) == answer(quadtree(), quadrant, {}));
}

// A square whose SAD per sample is small for the search's lambda is predicted whole even where
// splitting would lower it.
void a_flat_square_is_predicted_whole() {
    PictureFeatures speed = quadtree();
    speed.partition_depth_prediction = 3;
    speed.partition_depth_window = 4;
    Area const faint = area_of(
        [](int side) {
            return side == 64 ? 1 : 0;
        },
        [](int, int) {
            return std::array{0, 0};
        }
    );
    CHECK(!has(answer(speed, quadrant, faint), PartitionType::Horz));
}

// A flat area with one 16x16 square that moves differently: the area's mean SAD looks flat,
// but its quadrant holding that square is not, so the window still reaches 16x16 there.
void a_small_hot_spot_keeps_the_small_blocks() {
    PictureFeatures speed = quadtree();
    speed.partition_depth_prediction = 3;
    speed.partition_depth_window = 4;
    Area spot = uniform_area();
    // 16x16 at (48, 48): its SAD, and every square holding it, grow by 200 per sample of it.
    constexpr uint32_t extra = 200 * 16 * 16;
    spot[motion_square_slot(16, 48, 48)].sad += extra;
    spot[motion_square_slot(32, 32, 32)].sad += extra;
    spot[motion_square_slot(64, 0, 0)].sad += extra;
    for (int y = 48; y < 64; y += 8) {
        for (int x = 48; x < 64; x += 8) {
            spot[motion_square_slot(8, x, y)].sad += extra / 4;
        }
    }
    // Flat on average over the area, but not predicted whole.
    CHECK(!has(answer(speed, whole, spot), PartitionType::None));
    CHECK(has(answer(speed, whole, uniform_area()), PartitionType::None));
    PartitionCandidates const corner =
        answer(speed, {.mi_row = 24, .mi_col = 40, .size = BlockSize::Block32x32}, spot);
    CHECK(has(corner, PartitionType::Horz));
    // Without the spot the whole area is one block: no split of the 32x32 quadrant.
    CHECK(!has(
        answer(speed, {.mi_row = 24, .mi_col = 40, .size = BlockSize::Block32x32}, uniform_area()),
        PartitionType::Horz
    ));
}

// Rectangles where the halves of the area move apart; a square always keeps a way down.
void rectangles_follow_the_motion() {
    PictureFeatures speed;
    speed.rect_partition_level = 2;
    speed.partition_early_exit = 0;
    speed.partition_rect_motion = 3;
    Area const halves = halves_area();
    // The top half spans both motions; the left half has one.
    BlockRect const top{.mi_row = 16, .mi_col = 32, .size = BlockSize::Block64x32};
    BlockRect const left{.mi_row = 16, .mi_col = 32, .size = BlockSize::Block32x64};
    CHECK(!has(answer(speed, top, halves), PartitionType::None));
    CHECK(has(answer(speed, left, halves), PartitionType::None));
    // The square splits only by VERT, into the halves that move alike.
    PartitionCandidates const square = answer(speed, whole, halves);
    CHECK(has(square, PartitionType::None));
    CHECK(has(square, PartitionType::Vert));
    CHECK(!has(square, PartitionType::Horz));
    // With one motion everywhere no rectangle is promising, and HORZ stays the way down.
    PartitionCandidates const uniform = answer(speed, whole, uniform_area());
    CHECK(has(uniform, PartitionType::Horz));
    CHECK(!has(uniform, PartitionType::Vert));
    CHECK(!has(answer(speed, top, uniform_area()), PartitionType::None));
    // Off: the preset's rectangles.
    speed.partition_rect_motion = 0;
    CHECK(has(answer(speed, top, halves), PartitionType::None));
}

void measured_halves_can_overrule_vector_agreement() {
    using enum PartitionType;
    DecisionPicture picture;
    auto& speed = picture.speed;
    speed.rect_partition_level = 2;
    speed.partition_rect_motion = 3;
    Area area = uniform_area();
    area[0].sad = 40000;
    PartitionFeatures features;
    features.block.picture = &picture;
    features.block.rect = whole;
    features.legal = square_legal();
    features.motion = area;
    features.sad_lambda_q8 = 256;
    features.splits = {.horizontal = 39000, .vertical = 26000};
    auto const choices = [&] {
        return PresetPolicy{}.partitions(features);
    };
    CHECK(!has(choices(), Vert));
    speed.partition_evidence = 1;
    CHECK(has(choices(), Vert));
    CHECK(has(choices(), Horz));
    speed.partition_evidence = 2;
    CHECK(has(choices(), Vert));
    CHECK(!has(choices(), Horz));
    features.block.rect.size = BlockSize::Block32x64;
    CHECK(has(choices(), None));
    features.block.rect = whole;
    // Neither a weak preference nor a small part of the four-way gain
    // should open VERT. Missing children or halves must also fall back.
    features.splits.horizontal = 27000;
    CHECK(!has(choices(), Vert));
    features.splits = {.horizontal = 39000, .vertical = 36000};
    CHECK(!has(choices(), Vert));
    features.splits = {.vertical = 26000};
    CHECK(!has(choices(), Vert));
    features.splits.horizontal = 39000;
    area[1].sad = nyav2::no_motion_sad;
    PartitionCandidates const missing = choices();
    speed.partition_evidence = 0;
    CHECK(choices() == missing);
    speed.partition_evidence = 2;
    area[1].sad = 6144;
    features.legal = {};
    features.legal.insert(Horz);
    CHECK(has(choices(), Horz));
    CHECK(!has(choices(), Vert));
    features.legal = square_legal();
    features.splits = {.horizontal = 26000, .vertical = 39000};
    speed.partition_rect_motion = 0;
    CHECK(has(choices(), Horz));
    CHECK(!has(choices(), Vert));
}

void none_is_skipped_next_to_small_neighbours() {
    PictureFeatures speed = quadtree();
    speed.partition_none_skip = 1;
    CHECK(!has(
        answer(speed, whole, {}, BlockSize::Block16x16, BlockSize::Block8x8),
        PartitionType::None
    ));
    CHECK(
        has(answer(speed, whole, {}, BlockSize::Block32x32, BlockSize::Block8x8),
            PartitionType::None)
    );
    // A neighbour outside the picture is no evidence.
    CHECK(
        has(answer(speed, whole, {}, BlockSize::Invalid, BlockSize::Block8x8), PartitionType::None)
    );
    speed.partition_none_skip = 2;
    CHECK(!has(
        answer(speed, whole, {}, BlockSize::Block32x32, BlockSize::Block32x16),
        PartitionType::None
    ));
    CHECK(
        has(answer(speed, whole, {}, BlockSize::Block64x64, BlockSize::Block32x16),
            PartitionType::None)
    );
    // From level 3 one small neighbour is enough.
    speed.partition_none_skip = 3;
    CHECK(!has(
        answer(speed, whole, {}, BlockSize::Block64x64, BlockSize::Block32x16),
        PartitionType::None
    ));
    CHECK(
        has(answer(speed, whole, {}, BlockSize::Block64x64, BlockSize::Invalid),
            PartitionType::None)
    );
    // Below 32x32 the neighbours say too little.
    CHECK(
        has(answer(speed, small, {}, BlockSize::Block8x8, BlockSize::Block8x8), PartitionType::None)
    );
}

void motion_bounds_leave_an_escape() {
    DecisionPicture picture{.speed = quadtree(), .inter_picture = true};
    picture.speed.partition_refinement = 3;
    Area motion = uniform_area();
    PartitionFeatures features{
        .block = {.picture = &picture, .rect = quadrant, .luma = {}},
        .legal = square_legal(),
        .rdmult = rdmult,
        .motion = motion,
        .temporal_layer = 3,
        .sad_lambda_q8 = nyav2::satd_multiplier_q8(rdmult),
    };
    PresetPolicy const policy;
    auto const stop = [&](int bits) {
        return policy.stop_after_none(features, {.cost = bits * rdmult, .has_coefficients = true});
    };
    auto const whole_kept = [&] {
        auto const candidates = policy.partitions(features);
        CHECK(has(candidates, PartitionType::Horz));
        return has(candidates, PartitionType::None);
    };
    CHECK(whole_kept());
    CHECK(stop(200));
    CHECK(!stop(201));
    features.block.rect = small;
    CHECK(stop(112));
    CHECK(!stop(113));
    features.block.rect = quadrant;
    features.block.left_size = BlockSize::Block8x8;
    features.colocated_side = 16;
    CHECK(!stop(1));
    CHECK(whole_kept());

    motion = busy_area();
    CHECK(!whole_kept());
    CHECK(!stop(1));
    features.colocated_side = 32;
    CHECK(whole_kept());
    motion[motion_square_slot(16, 0, 0)].col = 8;
    motion[motion_square_slot(16, 16, 0)].ref = 1;
    CHECK(!whole_kept());
    motion[motion_square_slot(16, 0, 0)].sad = nyav2::no_motion_sad;
    CHECK(whole_kept());
    CHECK(!stop(1));
    features.motion = {};
    CHECK(whole_kept());
    CHECK(!stop(1));
    motion = busy_area();
    features.motion = motion;
    picture.speed.partition_refinement = 0;
    CHECK(whole_kept());
    CHECK(!stop(1));
}

void projected_blocks_need_current_evidence() {
    DecisionPicture picture{.speed = quadtree(), .inter_picture = true};
    Area motion = uniform_area();
    PartitionFeatures features{
        .block = {.picture = &picture, .rect = quadrant, .luma = {}},
        .legal = square_legal(),
        .rdmult = rdmult,
        .motion = motion,
        .temporal_layer = 3,
        .sad_lambda_q8 = nyav2::satd_multiplier_q8(rdmult),
    };
    PresetPolicy const policy;
    auto const stop = [&](int bits, bool support = true, int eob = 1) {
        return policy.stop_after_none(
            features,
            {
                .cost = bits * rdmult,
                .has_coefficients = true,
                .eob_sum = eob,
                .projected_whole = support,
            }
        );
    };
    picture.speed.partition_refinement = 3;
    features.block.luma.gradient_x = 16384;
    features.block.luma.gradient_y = 16384;
    CHECK(!stop(512));
    picture.speed.partition_refinement = 4;
    CHECK(!stop(512, false));
    CHECK(stop(2048));
    CHECK(!stop(2049));
    CHECK(!stop(512, true, 129));
    features.block.luma.gradient_x = 4096;
    CHECK(!stop(512));
    features.block.luma.gradient_y = 4096;
    CHECK(!stop(512));
    features.block.luma.gradient_x = 16384;
    features.block.luma.gradient_y = 16384;
    // Same total SAD, but one quadrant is markedly harder than another.
    motion[motion_square_slot(16, 0, 0)].sad += 513;
    motion[motion_square_slot(16, 0, 16)].sad -= 513;
    CHECK(!stop(512));
    motion = uniform_area();
    motion[motion_square_slot(32, 0, 0)].sad *= 2;
    CHECK(!stop(512));
    motion = uniform_area();
    motion[motion_square_slot(16, 16, 0)].sad = nyav2::no_motion_sad;
    CHECK(!stop(512));
    motion = uniform_area();
    features.block.rect = whole;
    CHECK(!stop(256));
    features.block.rect = small;
    CHECK(stop(512));
    CHECK(!stop(513));
    features.motion = {};
    CHECK(!stop(1));
}

void sparse_intra_still_has_to_be_cheap() {
    DecisionPicture picture{.speed = quadtree()};
    PartitionFeatures features{
        .block = {.picture = &picture, .rect = small, .luma = {}},
        .legal = square_legal(),
        .rdmult = rdmult,
        .motion = {},
    };
    auto const stop = [&](int bits, int eob) {
        return PresetPolicy{}.stop_after_none(
            features,
            {.cost = bits * rdmult, .has_coefficients = true, .eob_sum = eob}
        );
    };
    picture.speed.partition_refinement = 3;
    CHECK(!stop(64, 16));
    picture.speed.partition_refinement = 4;
    CHECK(stop(64, 16));
    CHECK(!stop(65, 16));
    CHECK(!stop(64, 17));
    features.block.rect = quadrant;
    CHECK(stop(96, 64));
    CHECK(!stop(97, 1));
    picture.inter_picture = true;
    CHECK(!stop(96, 64));
}

// The zero-residual exit asks for a cheaper PARTITION_NONE, and the child exit for a closer
// race, as the levels rise; at level 0 both keep the plain search.
void the_exits_tighten_with_the_level() {
    PictureFeatures speed = quadtree();
    CHECK(answer(speed, whole, {}).refine_count == all_candidates);
    CHECK(nyav2::child_exit_cost(160, all_candidates) == nyav2::infeasible_cost);
    CHECK(nyav2::child_exit_cost(nyav2::infeasible_cost, 112) == nyav2::infeasible_cost);
    speed.partition_early_exit = 1;
    PartitionCandidates const any = answer(speed, whole, {});
    CHECK(any.exact_count == all_candidates);
    uint8_t previous_exit = all_candidates;
    uint8_t previous_child = all_candidates;
    for (uint8_t level = 1; level <= 3; ++level) {
        speed.partition_exit_cost = level;
        speed.partition_child_exit = level;
        PartitionCandidates const out = answer(speed, whole, {});
        CHECK(out.exact_count < previous_exit);
        CHECK(out.refine_count < previous_child);
        // A first quadrant costing 60 can still win with three siblings costing 10 each.
        CHECK(nyav2::child_exit_cost(160, out.refine_count) == 160 - (20 * level));
        CHECK(nyav2::child_exit_cost(161, out.refine_count) == 161 - (20 * level));
        previous_exit = out.exact_count;
        previous_child = out.refine_count;
    }
    // A skip based only on predicted motion has a stricter exit. A 64x64
    // block still gets the usual threshold.
    speed.large_blocks = 1;
    BlockRect const large{.size = BlockSize::Block128x128};
    CHECK(answer(speed, large, {}).exact_count == 1);
    CHECK(answer(speed, whole, {}).exact_count == previous_exit);
    speed.large_blocks = 2;
    PartitionCandidates const forced = answer(speed, large, {});
    CHECK(forced.items.size() == 1);
    CHECK(has(forced, PartitionType::None));
    // Without the zero-residual exit the gate has nothing to gate.
    speed.partition_early_exit = 0;
    CHECK(answer(speed, whole, {}).early_exit == nyav2::EarlyExit::None);
}

} // namespace

int main() {
    the_new_rules_at_level_0_change_nothing();
    the_depth_window_follows_the_motion();
    a_flat_square_is_predicted_whole();
    a_small_hot_spot_keeps_the_small_blocks();
    rectangles_follow_the_motion();
    measured_halves_can_overrule_vector_agreement();
    none_is_skipped_next_to_small_neighbours();
    motion_bounds_leave_an_escape();
    projected_blocks_need_current_evidence();
    sparse_intra_still_has_to_be_cheap();
    the_exits_tighten_with_the_level();
    return check_result();
}
