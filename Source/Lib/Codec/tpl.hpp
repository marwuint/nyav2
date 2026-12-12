#pragma once

#include "Codec/decision_map.hpp"
#include "Codec/motion_estimation.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/motion_search.hpp"

#include <cstdint>
#include <inplace_vector>
#include <optional>
#include <span>
#include <vector>

// Temporal dependency model, after libaom tpl_model.c (`mc_flow`, `r0`) and SVT-AV1's TPL
// dispenser. The analysis reads sources only. Propagation is integer and in decode order, so
// it does not depend on threads.
//
// `mc_flow` hands a reference `(intra + inherited) * (intra - inter) / intra`, split by area
// over the blocks the moved block covers. `r = sum(intra) / sum(intra + inherited)` (libaom's
// `r0`). The quantizer step is the top layer's times `sqrt(r)`. With delta q, a key or
// base-layer superblock uses the fourth root of `r_sb / r`, in steps of 4 within +-32.
// Without delta q, lambda scales by `r_sb / r` (libaom `av1_get_cb_rdmult`). Superblock priors
// are the lowest layer only.

namespace nyav2 {

struct PictureControl;
class SequenceControl;

inline constexpr int tpl_block_side = 16;
inline constexpr int max_tpl_references = 2;

// A vector of the analysis, in whole luma samples. The search reaches a few hundred samples.
struct TplMv {
    int16_t row = 0;
    int16_t col = 0;

    friend constexpr bool operator==(TplMv, TplMv) = default;
};

// One block of a source picture as the analysis measured it: 16 bytes.
struct TplBlock {
    // SATD of the best intra prediction, at least 1.
    uint32_t intra_cost = 1;
    // SATD of the best inter prediction, at most `intra_cost`; `intra_cost` when no reference
    // predicts the block better.
    uint32_t inter_cost = 1;
    // That prediction's vector.
    TplMv mv;
    // Which of `TplStats::references` it reads, -1 for none.
    int16_t reference = -1;
};

// A source picture that another picture's analysis reads.
struct SourceReference {
    int64_t display_order = -1;
    PictureControl const* picture = nullptr;
};

// The analysis of one picture. Its arrays are allocated with the picture, once, when the
// sequence runs the model.
struct TplStats {
    // Blocks of `tpl_block_side` luma samples over the coded area, `width` x `height`, in
    // raster order; those on the right and bottom edges may be 8 samples wide or high.
    int width = 0;
    int height = 0;
    int cols = 0;
    int rows = 0;
    std::vector<TplBlock> blocks;
    // The display order of each reference a block may name.
    std::inplace_vector<int64_t, max_tpl_references> references;
    bool analysed = false;
    // Per block, the cost the later pictures inherit; empty until propagated.
    std::vector<int64_t> inherited;
    // With bounded TPL only. A second propagation discounts indirect dependencies.
    // The filter records the nearest neighbours' MSE per block, 255 for no match.
    std::vector<int64_t> damped;
    std::vector<uint8_t> filter_error;
    std::vector<uint8_t> sb_limits;
};

// Whether the sequence runs the model: a lookahead, and pictures that are not all keys.
[[nodiscard]] bool tpl_enabled(SequenceControl const& sequence);

// The analysis of a picture of `sequence`, with its arrays allocated when the sequence runs the
// model and empty otherwise.
[[nodiscard]] TplStats tpl_layout(SequenceControl const& sequence);

// The number of blocks of the analysis of a picture of `sequence`.
[[nodiscard]] size_t tpl_block_count(SequenceControl const& sequence);

// The analysis runs in strips of `tpl_strip_side` luma rows, which write disjoint blocks.
inline constexpr int tpl_strip_side = motion_area_side;

[[nodiscard]] int tpl_strip_count(SequenceControl const& sequence);

// Measures the blocks of strip `strip` of `picture` against its `lookahead_sources`, with
// `motion` as scratch. The picture's source pyramid and every reference's must be built.
void analyse_tpl_strip(
    SequenceControl const& sequence,
    PictureControl& picture,
    int strip,
    SuperblockMotion& motion
) NY_PRE(strip >= 0 && strip < tpl_strip_count(sequence));

// One measured picture of the window, in decode order.
struct TplWindowPicture {
    int64_t display_order = 0;
    TplStats const* stats = nullptr;
};

// Writes into `inherited` the cost each block of `window[0]` inherits from the pictures after
// it in `window`, which all share its layout. A reference outside the window inherits nothing.
// `workspace` holds the costs of the later pictures; a caller keeps it, and `inherited`, from
// call to call, so that neither allocates once they have reached their size.
void propagate_tpl(
    std::span<TplWindowPicture const> window,
    std::vector<int64_t>& workspace,
    std::vector<int64_t>& inherited,
    bool damp = false
) NY_PRE(!window.empty());

// The share of the picture's cost that no later picture inherits, r0, in 1/65536; nullopt
// before propagation.
[[nodiscard]] std::optional<int> tpl_retained_q16(TplStats const& stats);

// The quantizer index offset from `leaf_qindex` whose step is the leaf's times sqrt(r0).
[[nodiscard]] int tpl_picture_offset(int retained_q16, int leaf_qindex, BitDepth depth) NY_PRE(
    retained_q16 > 0 && retained_q16 <= 65536
);

inline constexpr int tpl_delta_q_step = 4;
inline constexpr int tpl_max_delta_q = 32;

// Writes into `priors` the superblock priors of a propagated key or base-layer picture coded at
// `picture.qindex`: offsets with delta q, lambda scales without. Leaves `priors` empty when the
// picture is of a higher layer or has no propagation, or the sequence sets only picture
// quantizers.
void tpl_superblock_priors(
    SequenceControl const& sequence,
    PictureControl& picture,
    std::vector<SuperblockCell>& priors
);

} // namespace nyav2
