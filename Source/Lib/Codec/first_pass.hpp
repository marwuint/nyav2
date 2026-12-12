#pragma once

#include "Common/sample.hpp"
#include "Globals/contracts.hpp"
#include "Inter/motion_search.hpp"
#include "Kernel/kernel_table.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The first pass: what the encoder measures of every source picture before it plans or codes
// it. Scene-cut detection (Codec/scene_detection.hpp) and the rate model
// (Codec/rate_control.hpp) read it, and the statistics file carries it to a later pass.
//
// It runs on the smallest level of the source's luma pyramid (a quarter of the width and of
// the height), in 8x8 blocks, so a block stands for 32x32 luma samples:
// - by itself (`first_pass_intra`, any thread): the luma histogram and mean of each of 4x4
//   regions, as SVT-AV1's picture analysis gathers them, and each block's spatial cost, the
//   Hadamard SATD of its samples without the DC term;
// - against the picture before it in display order (`first_pass_inter`): each block's temporal
//   cost, the SATD of its difference from the best block of a small motion search, as x264's
//   lookahead and libaom's first pass measure a picture against the last one.
//
// Everything is integer and each picture is measured in one piece, so the statistics do not
// depend on threads or on the instruction set.

namespace nyav2 {

inline constexpr int first_pass_block_side = 8;
inline constexpr int scene_regions_per_side = 4;
inline constexpr int scene_region_count = scene_regions_per_side * scene_regions_per_side;
inline constexpr int scene_histogram_bins = 256;

// One region's luma histogram, in 8-bit levels, and its mean level.
struct RegionHistogram {
    std::array<uint32_t, scene_histogram_bins> bins{};
    uint32_t samples = 0;
    uint8_t mean = 0;
};

// The statistics of one picture.
struct FirstPassStats {
    // Blocks measured. 0 for a picture too small to hold one.
    int32_t blocks = 0;
    // Sum of the blocks' spatial costs.
    int64_t intra_cost = 0;
    // Sum over the blocks of the smaller of the temporal and the spatial cost, and the blocks
    // whose spatial cost is the smaller. For the first picture, and before `first_pass_inter`,
    // every block is such a block.
    int64_t inter_cost = 0;
    int32_t intra_blocks = 0;
    // Mean luma in 8-bit levels.
    uint8_t mean = 0;

    friend constexpr bool operator==(FirstPassStats const&, FirstPassStats const&) = default;
};

// A picture's first pass: the statistics, and what the next picture's and the scene detector's
// measurements read. Allocated once with the picture.
struct FirstPassPicture {
    FirstPassStats stats;
    std::array<RegionHistogram, scene_region_count> regions{};
    // Each block's spatial cost, in raster order.
    std::vector<uint32_t> block_costs;
    // Transient motion evidence for the planner. The second pass repeats the same
    // motion search even when the statistics file came from a different preset.
    int32_t fast_blocks = 0;
    // Transient scene evidence. Blocks on which the picture two back beats both
    // intra and the previous picture, and the total cost using that reference or intra.
    int32_t second_ref_blocks = 0;
    int64_t second_ref_cost = 0;
    int block_cols = 0;
    int block_rows = 0;

    void clear();
};

// A first pass sized for pictures whose coded luma is `coded_width` x `coded_height` samples,
// and the blocks it measures in each.
[[nodiscard]] FirstPassPicture first_pass_layout(int coded_width, int coded_height) NY_PRE(
    coded_width >= 4 && coded_height >= 4
);
[[nodiscard]] int32_t first_pass_blocks(int coded_width, int coded_height) NY_PRE(
    coded_width >= 4 && coded_height >= 4
);

// The plane the first pass analyses: the smallest level of `pyramid`, `full` being level 0.
[[nodiscard]] SearchPlane first_pass_plane(MotionPyramid const& pyramid, SearchPlane full);

// Whether `picture` is laid out for a plane of this size: its blocks lie inside the plane.
[[nodiscard]] constexpr bool first_pass_fits(SearchPlane plane, FirstPassPicture const& picture) {
    return picture.block_cols * first_pass_block_side <= plane.width()
           && picture.block_rows * first_pass_block_side <= plane.height();
}

// Measures `plane` by itself: the regions, the block costs and the spatial statistics. The
// temporal statistics are those of a picture with no predecessor.
void first_pass_intra(
    SearchPlane plane,
    BitDepth depth,
    KernelTable const& kernels,
    FirstPassPicture& picture
) NY_PRE(search_plane_valid(plane)) NY_PRE(first_pass_fits(plane, picture));

// Scratch for the second reference search. When both sources are still in
// the decision window, compare directly against the older pyramid. Otherwise
// save just the plane and border the next inter measurement will read.
struct FirstPassReference {
    std::vector<Sample> samples;
    std::vector<uint32_t> coded_costs;

    void save(SearchPlane plane);
    void compare(
        SearchPlane plane,
        SearchPlane older,
        KernelTable const& kernels,
        FirstPassPicture& picture,
        std::vector<int8_t>& motion
    ) const;
};

// Measures `plane` against `previous`, the plane of the picture before it in display order,
// and replaces the temporal statistics of `picture`, which `first_pass_intra` has filled from
// `plane`. Both planes have the same size and borders. `motion` is scratch the caller keeps.
// With `second`, keep the coded costs for compare() and consume any saved plane.
void first_pass_inter(
    SearchPlane plane,
    SearchPlane previous,
    KernelTable const& kernels,
    FirstPassPicture& picture,
    std::vector<int8_t>& motion,
    FirstPassReference* second = nullptr
) NY_PRE(search_plane_valid(plane) && search_plane_valid(previous)) NY_PRE(first_pass_fits(plane, picture));

// One picture's line of the statistics file: what the first pass measured, how the picture
// was planned and what coding it cost. Two-pass VBR reads the file of an earlier encode.
struct PassRecord {
    int64_t display_order = 0;
    int64_t decode_order = 0;
    // 0 key, 1 inter (Bitstream/frame_type.hpp).
    int frame_type = 0;
    int temporal_layer = 0;
    bool scene_cut = false;
    int qindex = 0;
    int64_t bits = 0;
    FirstPassStats stats;

    friend constexpr bool operator==(PassRecord const&, PassRecord const&) = default;
};

// The statistics file is text: a header line naming the format and its version, a line of
// column names, and one line of tab-separated integers per picture in decode order.
inline constexpr std::string_view pass_file_magic = "nyav2-pass-stats 1";

[[nodiscard]] std::string pass_file_header();
[[nodiscard]] std::string format_pass_record(PassRecord const& record);

// The records of a whole file. The error names the line that is wrong.
[[nodiscard]] std::expected<std::vector<PassRecord>, std::string> parse_pass_file(
    std::string_view text
);

} // namespace nyav2
