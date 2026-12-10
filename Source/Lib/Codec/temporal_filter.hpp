#pragma once

#include "Codec/motion_estimation.hpp"
#include "Common/picture.hpp"
#include "Common/reproducibility.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"

#include <cstdint>
#include <span>

// Motion-compensated temporal filtering of key and base-layer pictures, after libvpx's and
// libaom's ARNR filter (temporal_filter.c) and SVT-AV1's: before such a picture is coded, its
// source is replaced by a weighted average of itself and its neighbours' sources, each moved
// onto it by motion estimation. The noise that the average removes would otherwise cost bits in
// the picture and in every picture that predicts from it.
//
// For each 16x16 luma block and each neighbour, the motion estimation of
// Codec/motion_estimation.hpp on the source pyramids gives a full-sample vector, and the SSE of
// the moved block gives the block a weight of 2, 1 or 0. Each sample of the moved block then
// adds a weight of (16 - min(16, (3 * SSE of the 3x3 window / its size) >> strength)) times
// the block's weight; the picture's own samples weigh 32. Chroma follows the luma vector. All of
// it is integer.
//
// The picture is coded once, filtered, and shown so; no overlay frame codes the original after
// it. Every picture of the structure is shown and none is coded twice, and an overlay would cost
// a frame per mini-GOP to restore noise the metrics barely see, which is why SVT-AV1 leaves its
// overlays off by default too.
//
// Neighbours. Up to three on each side in display order, the nearest first, and only pictures
// the InitialRateControl stage holds behind the filtered one in decode order: they stay alive
// until it is coded, and they are not base-layer pictures, so no other filter writes them. With
// a lookahead of one mini-GOP a base-layer picture therefore has its past neighbours only, and
// a key its future ones.

namespace nyav2 {

struct PictureControl;
class SequenceControl;

inline constexpr int max_filter_neighbours_per_side = 3;
inline constexpr int max_filter_neighbours = 2 * max_filter_neighbours_per_side;
// The filter runs in strips of this many luma rows, which write disjoint samples.
inline constexpr int filter_strip_side = motion_area_side;

// A source picture beside the filtered one.
struct PrefilterNeighbour {
    // Pictures after the filtered one in display order; negative before it.
    int distance = 0;
    Picture const* source = nullptr;
};

// A temporal prefilter that replaces the encoder's (LookaheadConfig::prefilter). It runs once
// per filtered picture, on one thread, and must write every coded sample of `out`, which has
// the size, format and border of `centre`. A filter that is not a function of its inputs, or
// that differs between machines, is NonReproducible, and so is the run.
class TemporalPrefilter {
  public:
    TemporalPrefilter() = default;
    TemporalPrefilter(TemporalPrefilter const&) = delete;
    TemporalPrefilter& operator=(TemporalPrefilter const&) = delete;
    TemporalPrefilter(TemporalPrefilter&&) = delete;
    TemporalPrefilter& operator=(TemporalPrefilter&&) = delete;
    virtual ~TemporalPrefilter() = default;

    virtual void filter(
        Picture const& centre,
        std::span<PrefilterNeighbour const> neighbours,
        BitDepth depth,
        Picture& out
    ) const = 0;

    [[nodiscard]] virtual Reproducibility reproducibility() const = 0;
};

// Whether the sequence filters: the setting, a lookahead, and pictures that are not all keys.
[[nodiscard]] bool temporal_filter_enabled(SequenceControl const& sequence);

// The noise level of a luma plane (Immerkaer's estimate on the samples away from edges, as
// libaom's av1_estimate_noise_from_single_plane), in 1/256 of an 8-bit sample; -1 when too few
// samples lie away from edges to tell.
[[nodiscard]] int estimate_noise_q8(ConstPlaneView luma, BitDepth depth);

// The filter strength, 0 to 6: libaom's ARNR default of 5, lower for little noise and higher for
// much, and lower at fine quantizers.
[[nodiscard]] int filter_strength(int noise_q8, int qindex, BitDepth depth);

// Filters strip `strip` of `picture`'s source with its `filter_neighbours` into `out`, with
// `motion` as scratch.
void filter_strip(
    SequenceControl const& sequence,
    PictureControl const& picture,
    int strength,
    int strip,
    SuperblockMotion& motion,
    Picture& out
) NY_PRE(strength >= 0 && strength <= 6);

[[nodiscard]] int filter_strip_count(SequenceControl const& sequence);

} // namespace nyav2
