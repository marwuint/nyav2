#pragma once

#include "Common/sample.hpp"
#include "Intra/intra_predictors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// Directional intra prediction of AV2 (AVM's zone 1, 2 and 3 predictors, their IDIF forms
// and the IBP blend). Each predictor fills the whole of `dst`; width and height come from
// the view and must satisfy is_intra_block_size.
//
// Angles are in degrees, 0 < angle < 270, measured as in AVM: 90 is vertical, 180 is
// horizontal. Zone 1 is 0 < angle < 90 (from the above edge), zone 2 is 90 < angle < 180
// (both edges), zone 3 is 180 < angle < 270 (from the left edge).
//
// `mrl_index` (0 to 3) selects the reference line for multiple reference line prediction;
// line n sits n samples further from the block, and the edges are that line.

// `IntraEdge` and `ConstIntraEdge`, the reference samples of one edge, are in
// `Intra/intra_predictors.hpp`.

// AVM: MRL_LINE_NUMBER - 1.
inline constexpr int max_mrl_index = 3;

// AVM: max_base_x / max_base_y of zones 1 and 3. The last edge index the prediction
// depends on; samples past it are replaced by this one.
[[nodiscard]] constexpr int directional_max_base(int width, int height, int mrl_index) {
    return width + height - 1 + (2 * mrl_index);
}

// AVM: av2_get_dx. Horizontal step per row in 1/64 sample; meaningful in zones 1 and 2,
// 1 elsewhere.
[[nodiscard]] int directional_dx(int angle) NY_PRE(angle > 0 && angle < 270);

// AVM: av2_get_dy. Vertical step per column in 1/64 sample; meaningful in zones 2 and 3,
// 1 elsewhere.
[[nodiscard]] int directional_dy(int angle) NY_PRE(angle > 0 && angle < 270);

// The two steps of a zone 2 prediction, from directional_dx and directional_dy of one angle.
struct DirectionalStep {
    int dx = 0;
    int dy = 0;
};

// Zone kernels with 2-tap interpolation at 1/32 sample.

// AVM: av2_highbd_dr_prediction_z1_c. Reads above[0] to above[directional_max_base].
void predict_directional_z1(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(dx > 0) NY_PRE(
    mrl_index >= 0 && mrl_index <= max_mrl_index
) NY_PRE(above.lead >= 0 && above.end() > directional_max_base(dst.width, dst.height, mrl_index));

// AVM: av2_highbd_dr_prediction_z2_c. Reads above[-1 - mrl_index] to above[width - 1] and
// left[-1 - mrl_index] to left[height - 1].
void predict_directional_z2(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, DirectionalStep step, int mrl_index) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    step.dx > 0 && step.dy > 0
) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead > mrl_index && above.end() >= dst.width) NY_PRE(left.lead > mrl_index && left.end() >= dst.height);

// AVM: av2_highbd_dr_prediction_z3_c. Reads left[0] to left[directional_max_base].
void predict_directional_z3(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(dy > 0) NY_PRE(
    mrl_index >= 0 && mrl_index <= max_mrl_index
) NY_PRE(left.lead >= 0 && left.end() > directional_max_base(dst.width, dst.height, mrl_index));

// Zone kernels with the 4-tap IDIF interpolation at 1/32 sample, clipped to `depth`.

// AVM: av2_highbd_dr_prediction_z1_idif_c. Reads above[-1] to above[directional_max_base + 2].
void predict_directional_z1_idif(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dx > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead >= 1 && above.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

// AVM: av2_highbd_dr_prediction_z2_idif_c. Reads above[-2 - mrl_index] to above[width] and
// left[-2 - mrl_index] to left[height].
void predict_directional_z2_idif(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, DirectionalStep step, int mrl_index, BitDepth depth) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    step.dx > 0 && step.dy > 0
) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead > mrl_index + 1 && above.end() > dst.width) NY_PRE(left.lead > mrl_index + 1 && left.end() > dst.height);

// AVM: av2_highbd_dr_prediction_z3_idif_c. Reads left[-1] to left[directional_max_base + 2].
void predict_directional_z3_idif(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dy > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(left.lead >= 1 && left.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

// The IDIF zone kernels the encoder dispatches (`KernelTable`), by their common type.
using DirectionalZ1IdifFn =
    void (*)(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth);
using DirectionalZ2IdifFn = void (*)(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    DirectionalStep step,
    int mrl_index,
    BitDepth depth
);
using DirectionalZ3IdifFn =
    void (*)(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth);

// The zone kernels `predict_directional_idif` and `predict_ibp_second_idif` run: the scalar
// ones by default, the dispatch table's when the caller passes them (`intra_kernels` in
// Kernel/kernel_table.hpp; Intra cannot include Kernel).
struct DirectionalKernels {
    DirectionalZ1IdifFn z1_idif = predict_directional_z1_idif;
    DirectionalZ2IdifFn z2_idif = predict_directional_z2_idif;
    DirectionalZ3IdifFn z3_idif = predict_directional_z3_idif;
};

// True when both edges cover what any angle's predictor reads or, for the IDIF form, pads:
// indices -2 - mrl_index to directional_max_base + 2.
[[nodiscard]] constexpr bool directional_edges_fit(
    int width,
    int height,
    int mrl_index,
    ConstIntraEdge edge
) {
    return edge.lead >= 2 + mrl_index
           && edge.end() > directional_max_base(width, height, mrl_index) + 2;
}

// AVM: highbd_dr_predictor. Picks the zone kernel for `angle`; 90 and 180 are predict_v
// and predict_h.
void predict_directional(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, int angle, int mrl_index, BitDepth depth) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(angle > 0 && angle < 270) NY_PRE(
    mrl_index >= 0 && mrl_index <= max_mrl_index
) NY_PRE(directional_edges_fit(dst.width, dst.height, mrl_index, above)) NY_PRE(directional_edges_fit(dst.width, dst.height, mrl_index, left));

// AVM: highbd_dr_predictor_idif. As predict_directional with the IDIF kernels. Before
// predicting it writes the padding those kernels read past the edge into the edges, as AVM
// does: zone 1 copies above[max_base] to the next two samples, zone 3 does the same on
// left, and zone 2 copies edge[-1 - mrl_index] to edge[-2 - mrl_index] on both edges and,
// when mrl_index is 0, above[width - 1] to above[width] and left[height - 1] to
// left[height].
void predict_directional_idif(PlaneView dst, IntraEdge above, IntraEdge left, int angle, int mrl_index, BitDepth depth, DirectionalKernels const& kernels = {}) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(angle > 0 && angle < 270) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(directional_edges_fit(dst.width, dst.height, mrl_index, above)) NY_PRE(directional_edges_fit(dst.width, dst.height, mrl_index, left));

// Intra bi-directional prediction (IBP): a zone 1 or zone 3 prediction blended with a
// second prediction from the opposite edge at the mirrored angle.

// AVM: IBP_WEIGHT_SIZE, DIR_MODES_0_90, IBP_WEIGHT_SHIFT and IBP_WEIGHT_MAX.
inline constexpr int ibp_weight_size = 16;
inline constexpr int ibp_mode_count = 17;
inline constexpr int ibp_weight_shift = 7;
inline constexpr int ibp_weight_max = 128;

// Weight of the first prediction, by row band, column band and IBP mode index.
using IbpWeights =
    std::array<std::array<std::array<uint16_t, ibp_mode_count>, ibp_weight_size>, ibp_weight_size>;

// AVM: init_ibp_info, the table AVM keeps in AV2_COMMON::ibp_directional_weights.
[[nodiscard]] IbpWeights const& ibp_weights();

// AVM: angle_to_mode_index. The IBP mode index of a zone 1 angle; a zone 3 angle uses
// 270 - angle.
[[nodiscard]] int ibp_mode_index(int angle) NY_PRE(angle > 0 && angle < 90);

// AVM: is_ibp_enabled.
[[nodiscard]] bool ibp_mode_is_enabled(int mode_index) NY_PRE(mode_index >= 0 && mode_index < 16);

// AVM: highbd_second_dr_predictor. The second IBP prediction of a zone 1 angle (zone 3
// at 180 + angle, from left) or a zone 3 angle (zone 1 at angle - 180, from above), on
// reference line 0.
void predict_ibp_second(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, int angle) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    (angle > 0 && angle < 90) || (angle > 180 && angle < 270)
) NY_PRE(directional_edges_fit(dst.width, dst.height, 0, above)) NY_PRE(directional_edges_fit(dst.width, dst.height, 0, left));

// AVM: highbd_second_dr_predictor_idif. As predict_ibp_second with the IDIF kernels;
// first copies edge[max_base] to the next two samples of the edge it reads.
void predict_ibp_second_idif(PlaneView dst, IntraEdge above, IntraEdge left, int angle, BitDepth depth, DirectionalKernels const& kernels = {}) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    (angle > 0 && angle < 90) || (angle > 180 && angle < 270)
) NY_PRE(directional_edges_fit(dst.width, dst.height, 0, above)) NY_PRE(directional_edges_fit(dst.width, dst.height, 0, left));

// AVM: av2_highbd_ibp_dr_prediction_z1_c. dst = round((dst * w + second * (128 - w)) / 128)
// with w = weights[row band][column band][mode_index].
void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

// AVM: av2_highbd_ibp_dr_prediction_z3_c. As blend_ibp_z1 with
// w = weights[column band][row band][mode_index].
void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

// The type of `blend_ibp_z1` and `blend_ibp_z3`, and of their variants.
using IbpBlendFn =
    void (*)(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second);

// The AVX2 variants (intra_directional_avx2.cpp): the same contracts and output at every bit
// depth.
namespace avx2 {

void predict_directional_z1_idif(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dx > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead >= 1 && above.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

void predict_directional_z2_idif(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, DirectionalStep step, int mrl_index, BitDepth depth) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    step.dx > 0 && step.dy > 0
) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead > mrl_index + 1 && above.end() > dst.width) NY_PRE(left.lead > mrl_index + 1 && left.end() > dst.height);

void predict_directional_z3_idif(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dy > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(left.lead >= 1 && left.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

} // namespace avx2

// The AVX-512 variants (intra_directional_avx512.cpp): the same contracts and output; the ones
// that cannot fill a register of 32 samples run the AVX2 variants.
namespace avx512 {

void predict_directional_z1_idif(PlaneView dst, ConstIntraEdge above, int dx, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dx > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead >= 1 && above.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

void predict_directional_z2_idif(PlaneView dst, ConstIntraEdge above, ConstIntraEdge left, DirectionalStep step, int mrl_index, BitDepth depth) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(
    step.dx > 0 && step.dy > 0
) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(above.lead > mrl_index + 1 && above.end() > dst.width) NY_PRE(left.lead > mrl_index + 1 && left.end() > dst.height);

void predict_directional_z3_idif(PlaneView dst, ConstIntraEdge left, int dy, int mrl_index, BitDepth depth) NY_PRE(
    is_intra_block_size(dst.width, dst.height)
) NY_PRE(dy > 0) NY_PRE(mrl_index >= 0 && mrl_index <= max_mrl_index) NY_PRE(left.lead >= 1 && left.end() > directional_max_base(dst.width, dst.height, mrl_index) + 2);

void blend_ibp_z1(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

void blend_ibp_z3(IbpWeights const& weights, int mode_index, PlaneView dst, ConstPlaneView second) NY_PRE(
    mode_index >= 0 && mode_index < ibp_mode_count
) NY_PRE(is_intra_block_size(dst.width, dst.height)) NY_PRE(second.width == dst.width && second.height == dst.height);

} // namespace avx512

} // namespace nyav2
