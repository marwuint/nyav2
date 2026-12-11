#pragma once

#include "Bitstream/frame_type.hpp"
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

// Motion-compensated temporal filtering of key, base-layer and layer 1 pictures, after
// libvpx's and libaom's ARNR filter (temporal_filter.c) and SVT-AV1's (temporal_filtering.c):
// before such a picture is coded, its source is replaced by a weighted average of itself and
// its neighbours' sources, each moved onto it by motion estimation. What the average removes
// (noise, and detail that does not survive from one picture to the next) would otherwise cost
// bits in the picture and in every picture that predicts from it.
//
// For each 16x16 luma block and each neighbour, the motion estimation of
// Codec/motion_estimation.hpp on the source pyramids gives a full-sample vector, one step of
// the codec's sub-sample search (Inter/motion_search.hpp) refines it to an eighth of a sample,
// and the codec's sharp interpolation filter builds the moved block, as SVT-AV1's and libaom's
// filters do: with full-sample vectors the average blurs whatever moves by a fraction of a
// sample. The SSE of the moved block gives the block a weight of 2, 1 or 0. Each sample of the
// moved block then adds a weight of (16 - min(16, (3 * SSE of the 3x3 window / its size) >>
// strength)) times the block's weight; the picture's own samples weigh 32. Chroma follows the
// luma vector. All of it is integer.
//
// The picture is coded once, filtered, and shown so; no overlay frame codes the original after
// it. Every picture of the structure is shown and none is coded twice, and an overlay would cost
// a frame per mini-GOP to restore noise the metrics barely see, which is why SVT-AV1 leaves its
// overlays off by default too.
//
// Neighbours (`filter_reach`). A key takes the six pictures after it, a base-layer picture two
// on each side and, in structures of four layers and more, a layer 1 picture one on each side,
// the nearest first, never past another filtered picture. A neighbour is a picture that is coded
// after the filtered one and is not filtered itself, so its source is alive and unchanged while the
// filter reads it:
// - the pictures the InitialRateControl stage holds behind the filtered one in decode order, and
// - for a base-layer picture, the first pictures of the next mini-GOP, which the picture
//   decision hands over (`FollowingSources`): they depend on the base-layer picture, directly
//   or through one another, so none is coded before it.
// Without the second kind a base-layer picture was filtered from its past alone.
//
// A source without noise is not filtered (`filter_noise_floor_q8`): where no noise separates
// two pictures, every difference between them is content, and the filter can only cost. On a
// clean rendered clip it lost 4 to 23% in PSNR-Y, more with every step of strength (ticket 87).

namespace nyav2 {

struct KernelTable;
struct PictureControl;
class SequenceControl;

inline constexpr int filter_key_reach = 6;
inline constexpr int filter_base_reach = 2;
inline constexpr int filter_layer1_reach = 1;
// A key has no neighbours before it and the others have fewer than three on each side, and six
// neighbours of weight 32 beside the picture's own 32 keep a sample's weights below 256
// (Filter/temporal_kernels.hpp).
inline constexpr int max_filter_neighbours = 6;

// Layer 1 is filtered in structures of this many temporal layers and more. In a shorter one
// the layer 1 pictures are among the nearest neighbours of the base-layer pictures, and a
// filtered picture is nobody's neighbour.
inline constexpr int filter_layer1_min_levels = 4;

// The neighbours on each side a picture of this type and temporal layer is filtered with, in a
// structure of `levels` temporal layers; 0 for a picture that is not filtered.
[[nodiscard]] constexpr int filter_reach(
    FrameType const type,
    int const temporal_layer,
    int const levels
) {
    if (type == FrameType::Key) {
        return filter_key_reach;
    }
    if (temporal_layer == 0) {
        return filter_base_reach;
    }
    return temporal_layer == 1 && levels >= filter_layer1_min_levels ? filter_layer1_reach : 0;
}

// The pictures that follow `after` in display order and are coded with a later mini-GOP, nearest
// first (see `PictureControl::following`).
struct FollowingSources {
    int64_t after = -1;
    std::inplace_vector<SourceReference, filter_base_reach> sources;
};

// The noise level below which a source is not filtered, in 1/256 of an 8-bit sample.
inline constexpr int filter_noise_floor_q8 = 32;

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

// What one worker of the filter reuses from strip to strip: 72 KB of sums, the motion search's
// scratch and the interpolation's.
struct FilterScratch {
    SuperblockMotion motion;
    std::array<FilterAccumulator, 3> planes;
    InterWorkspace inter{};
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
// much, and lower at fine quantizers, where the picture is coded closely enough for the
// filter's own error to show. libaom takes half of what its q lacks to 16 there; a third is
// what a sweep of fixed strengths found best (ticket 87).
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
) NY_PRE(strength >= 0 && strength <= 6);

[[nodiscard]] int filter_strip_count(SequenceControl const& sequence);

} // namespace nyav2
