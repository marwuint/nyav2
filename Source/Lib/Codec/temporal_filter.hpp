#pragma once

#include "Codec/motion_estimation.hpp"
#include "Codec/tpl.hpp"
#include "Common/picture.hpp"
#include "Common/reproducibility.hpp"
#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/convolve.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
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

struct KernelTable;
struct PictureControl;
class SequenceControl;

inline constexpr int max_filter_neighbours_per_side = 3;
inline constexpr int max_filter_neighbours = 2 * max_filter_neighbours_per_side;
// The pictures that follow `after` in display order and are coded with a later mini-GOP, nearest
// first (see `PictureControl::following`).
struct FollowingSources {
    int64_t after = -1;
    std::inplace_vector<SourceReference, max_filter_neighbours_per_side> sources;
};

// The filter runs in strips of this many luma rows, which write disjoint samples.
inline constexpr int filter_strip_side = motion_area_side;

// The per-sample sums of one plane of one 64x64 luma area. A sample's weights add up to at most
// 32 for its own and 32 for each neighbour, and its total to that times the largest sample.
class FilterAccumulator {
  public:
    // Starts the area over with its own samples, `own`. `add` and `finish` run the kernels of
    // `kernels`.
    void start(ConstPlaneView own, KernelTable const& kernels);

    // Adds `predicted`, the moved block of a neighbour at (x, y) of the area, with libvpx's
    // per-sample weights against `centre`.
    void add(
        ConstPlaneView centre,
        ConstPlaneView predicted,
        int x,
        int y,
        int block_weight,
        int strength
    );

    // Writes the weighted means into `target`, the area of the filtered plane.
    void finish(PlaneView target) const;

    [[nodiscard]] int width() const {
        return width_;
    }

    [[nodiscard]] int height() const {
        return height_;
    }

  private:
    static constexpr size_t area_samples = static_cast<size_t>(motion_area_side) * motion_area_side;
    std::array<uint16_t, area_samples> count_{};
    std::array<uint32_t, area_samples> total_{};
    int width_ = 0;
    int height_ = 0;
    KernelTable const* kernels_ = nullptr;
};

// What one worker of the filter reuses from strip to strip: 72 KB of sums and the motion
// search's scratch.
struct FilterScratch {
    SuperblockMotion motion;
    std::array<FilterAccumulator, 3> planes;
    InterWorkspace inter;
};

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

// Filters strip `strip` of `picture`'s source with its `filter_neighbours` into `out`, the
// buffer that becomes the picture's source, with a worker's `scratch`.
void filter_strip(
    SequenceControl const& sequence,
    PictureControl const& picture,
    int strength,
    int strip,
    FilterScratch& scratch,
    Picture& out
) NY_PRE(strength >= -1 && strength <= 8);

[[nodiscard]] int filter_strip_count(SequenceControl const& sequence);

} // namespace nyav2
