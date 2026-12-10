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

// The temporal dependency model (TPL), after libaom's tpl_model.c and SVT-AV1's TPL dispenser:
// how much of each source picture the pictures coded after it inherit through motion.
//
// The MotionEstimation stage measures every 16x16 luma block of a source picture: the SATD of
// its best intra prediction from the neighbouring source samples, and the SATD of its best
// full-sample prediction from the sources of its nearest references, found by the hierarchical
// motion estimation of Codec/motion_estimation.hpp on the source pyramids. The analysis reads
// sources only, so it can run a whole lookahead window ahead of coding.
//
// Which sources a picture may read. Picture decision releases pictures in decode order, and the
// InitialRateControl stage holds each picture until the `lookahead` pictures after it in decode
// order have passed motion estimation. So while picture R is in motion estimation every
// picture N with decode(R) - decode(N) <= lookahead is still held, and no stage writes its
// source: picture decision gives R exactly those of its references (`lookahead_sources`).

namespace nyav2 {

struct PictureControl;
class SequenceControl;

inline constexpr int tpl_block_side = 16;
inline constexpr int max_tpl_references = 2;

// One block of a source picture as the analysis measured it.
struct TplBlock {
    // SATD of the best intra prediction, at least 1.
    uint32_t intra_cost = 1;
    // SATD of the best inter prediction, at most `intra_cost`; `intra_cost` when no reference
    // predicts the block better.
    uint32_t inter_cost = 1;
    // Which of `TplStats::references` that prediction reads, -1 for none.
    int reference = -1;
    // Its vector, in whole luma samples.
    FullpelMv mv;
};

// A source picture that another picture's analysis reads.
struct SourceReference {
    int64_t display_order = -1;
    PictureControl const* picture = nullptr;
};

// The analysis of one picture.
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
};

// Whether the sequence runs the model: a lookahead, and pictures that are not all keys.
[[nodiscard]] bool tpl_enabled(SequenceControl const& sequence);

[[nodiscard]] TplStats tpl_layout(SequenceControl const& sequence);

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

} // namespace nyav2
