#include "Codec/first_pass.hpp"
#include "Codec/motion_estimation.hpp"
#include "Common/picture.hpp"
#include "Common/sample.hpp"
#include "Inter/motion_search.hpp"
#include "Kernel/kernel_table.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The hashes and sample positions here shift non-negative values.
// NOLINTBEGIN(bugprone-signed-bitwise)

// What the first pass promises: the blocks it measures, the statistics of a picture by itself
// and against the picture before it, and the statistics file that carries them.
namespace {

using namespace nyav2;

constexpr int border = 64;
// The texture is a function of the position; this keeps positions shifted by a few samples
// non-negative.
constexpr int texture_pad = 4096;
constexpr int grid_spacing = 64;

uint32_t mix(uint32_t hash) {
    hash ^= hash >> 15;
    hash *= 0x2C1B3C6DU;
    hash ^= hash >> 12;
    hash *= 0x297A2D39U;
    hash ^= hash >> 15;
    return hash;
}

uint32_t position_hash(int x, int y, uint32_t seed) {
    return mix(
        (static_cast<uint32_t>(x) * 0x9E3779B1U) ^ (static_cast<uint32_t>(y) * 0x85EBCA6BU)
        ^ (seed * 0xC2B2AE35U)
    );
}

// 8-bit white noise, the same for every call with the same arguments.
int noise(int x, int y, uint32_t seed) {
    return static_cast<int>(position_hash(x + texture_pad, y + texture_pad, seed) >> 24);
}

// 8-bit levels interpolated between random values 64 samples apart, with a little noise on top:
// smooth enough for a search that descends toward the best block, with texture in every block.
int smooth(int x, int y, uint32_t seed) {
    int const px = x + texture_pad;
    int const py = y + texture_pad;
    int const gx = px / grid_spacing;
    int const gy = py / grid_spacing;
    int const fx = px % grid_spacing;
    int const fy = py % grid_spacing;
    auto const corner = [&](int dx, int dy) {
        return static_cast<int>(position_hash(gx + dx, gy + dy, seed) >> 24);
    };
    int const top = (corner(0, 0) * (grid_spacing - fx)) + (corner(1, 0) * fx);
    int const bottom = (corner(0, 1) * (grid_spacing - fx)) + (corner(1, 1) * fx);
    int const value = ((top * (grid_spacing - fy)) + (bottom * fy)) >> 12;
    int const detail = static_cast<int>(position_hash(px, py, seed + 1) >> 29);
    return std::min(value + detail, 255);
}

KernelTable const& kernels() {
    return select_kernel_table();
}

// A luma picture of `width` x `height` (multiples of 8) whose 8-bit level at (x, y) is
// `level_at(x, y)`, shifted up to `depth`, with its border extended.
template<typename Level>
Picture make_picture(int width, int height, BitDepth depth, Level const& level_at) {
    Picture picture = Picture::create(width, height, ChromaFormat::Yuv400, border).value();
    PlaneView const plane = picture.coded_plane(0);
    int const shift = bit_count(depth) - 8;
    for (int y = 0; y < plane.height; ++y) {
        for (int x = 0; x < plane.width; ++x) {
            plane.row(y)[static_cast<size_t>(x)] = static_cast<Sample>(level_at(x, y) << shift);
        }
    }
    extend_borders(picture);
    return picture;
}

// A picture with the luma pyramid the first pass reads.
struct Frame {
    Picture picture;
    MotionPyramid pyramid;
};

template<typename Level>
Frame make_frame(int width, int height, BitDepth depth, Level const& level_at) {
    Frame frame{
        .picture = make_picture(width, height, depth, level_at),
        .pyramid =
            MotionPyramid::create(width, height, motion_pyramid_levels(width, height), border),
    };
    frame.pyramid.build(std::as_const(frame.picture).coded_plane(0), motion_kernels(kernels()));
    return frame;
}

SearchPlane analysed(Frame const& frame) {
    return first_pass_plane(frame.pyramid, search_plane(frame.picture, 0));
}

// The layout for a plane that is itself what the first pass analyses: that plane is a quarter
// of the size of a picture with three pyramid levels, which `width` x `height` times four is.
FirstPassPicture plane_layout(int width, int height) {
    return first_pass_layout(width * 4, height * 4);
}

// The first pass of a picture by itself, run directly on the luma of `picture`.
FirstPassPicture measure_plane(Picture const& picture, BitDepth depth) {
    ConstPlaneView const coded = picture.coded_plane(0);
    FirstPassPicture measured = plane_layout(coded.width, coded.height);
    first_pass_intra(search_plane(picture, 0), depth, kernels(), measured);
    return measured;
}

constexpr int frame_width = 1024;
constexpr int frame_height = 512;

FirstPassPicture measure_intra(Frame const& frame, BitDepth depth) {
    FirstPassPicture measured = first_pass_layout(frame_width, frame_height);
    first_pass_intra(analysed(frame), depth, kernels(), measured);
    return measured;
}

FirstPassPicture measure_inter(Frame const& frame, Frame const& previous, BitDepth depth) {
    FirstPassPicture measured = measure_intra(frame, depth);
    std::vector<int8_t> motion;
    first_pass_inter(analysed(frame), analysed(previous), kernels(), measured, motion);
    return measured;
}

constexpr std::array<BitDepth, 2> depths{BitDepth::Eight, BitDepth::Ten};

// --- Blocks --------------------------------------------------------------------------------

struct LayoutCase {
    int width;
    int height;
    int cols;
    int rows;
};

// A picture is measured in 8x8 blocks of its smallest pyramid level, a quarter of its size when
// it has three levels: 1920x1080 is 60x33 blocks, and a picture too small for one has none.
void blocks_follow_the_smallest_pyramid_level() {
    constexpr std::array<LayoutCase, 11> cases{
        {
            {.width = 1920, .height = 1080, .cols = 60, .rows = 33},
            {.width = 1280, .height = 720, .cols = 40, .rows = 22},
            {.width = 3840, .height = 2160, .cols = 120, .rows = 67},
            {.width = 128, .height = 72, .cols = 4, .rows = 2},
            {.width = 64, .height = 64, .cols = 2, .rows = 2},
            // Two pyramid levels, then one.
            {.width = 32, .height = 32, .cols = 2, .rows = 2},
            {.width = 16, .height = 16, .cols = 2, .rows = 2},
            {.width = 24, .height = 16, .cols = 3, .rows = 2},
            {.width = 8, .height = 8, .cols = 1, .rows = 1},
            // Too small for a block.
            {.width = 4, .height = 4, .cols = 0, .rows = 0},
            {.width = 4, .height = 64, .cols = 0, .rows = 8},
        },
    };
    for (LayoutCase const& c : cases) {
        FirstPassPicture const layout = first_pass_layout(c.width, c.height);
        CHECK(layout.block_cols == c.cols);
        CHECK(layout.block_rows == c.rows);
        CHECK(first_pass_blocks(c.width, c.height) == c.cols * c.rows);
        CHECK(layout.block_costs.size() == static_cast<size_t>(c.cols * c.rows));
    }
    CHECK(first_pass_blocks(1920, 1080) == 1980);
    CHECK(first_pass_blocks(4, 4) == 0);
}

// A fresh layout has measured nothing.
void a_layout_starts_empty() {
    FirstPassPicture const layout = first_pass_layout(1920, 1080);
    CHECK(layout.stats == FirstPassStats{});
    CHECK(std::ranges::all_of(layout.regions, [](RegionHistogram const& region) {
        return region.samples == 0 && region.mean == 0;
    }));
}

// --- A picture by itself ---------------------------------------------------------------------

// A flat plane costs nothing to code by itself, whatever its level, and every region of it has
// that level as its mean and all its samples in one histogram bin.
void a_flat_plane_has_no_intra_cost() {
    for (BitDepth const depth : depths) {
        for (int const level : {0, 1, 100, 255}) {
            Picture const picture = make_picture(64, 64, depth, [&](int, int) {
                return level;
            });
            FirstPassPicture const measured = measure_plane(picture, depth);
            CHECK(measured.stats.blocks == 64);
            CHECK(measured.stats.intra_cost == 0);
            CHECK(std::cmp_equal(measured.stats.mean, level));
            for (RegionHistogram const& region : measured.regions) {
                CHECK(std::cmp_equal(region.mean, level));
                CHECK(region.samples == 256);
                CHECK(region.bins[static_cast<size_t>(level)] == 256);
            }
        }
    }
}

// A plane with texture has a positive cost, which is the sum of its blocks' costs.
void a_textured_plane_has_an_intra_cost() {
    for (BitDepth const depth : depths) {
        Picture const picture = make_picture(64, 64, depth, [](int x, int y) {
            return noise(x, y, 7);
        });
        FirstPassPicture const measured = measure_plane(picture, depth);
        CHECK(measured.stats.intra_cost > 0);
        CHECK(measured.block_costs.size() == 64);
        CHECK(
            std::accumulate(measured.block_costs.begin(), measured.block_costs.end(), int64_t{0})
            == measured.stats.intra_cost
        );
        CHECK(std::ranges::any_of(measured.block_costs, [](uint32_t cost) {
            return cost > 0;
        }));
    }
}

// The cost does not see the level of a block, only its texture: the same texture on a brighter
// base costs the same.
void the_intra_cost_ignores_the_level() {
    Picture const dark = make_picture(64, 64, BitDepth::Eight, [](int x, int y) {
        return noise(x, y, 3) / 2;
    });
    Picture const bright = make_picture(64, 64, BitDepth::Eight, [](int x, int y) {
        return 100 + (noise(x, y, 3) / 2);
    });
    FirstPassPicture const a = measure_plane(dark, BitDepth::Eight);
    FirstPassPicture const b = measure_plane(bright, BitDepth::Eight);
    CHECK(a.stats.intra_cost > 0);
    CHECK(a.stats.intra_cost == b.stats.intra_cost);
    CHECK(a.stats.mean + 100 == b.stats.mean);
}

// The plane is split into 4x4 regions in raster order, each with its own mean and histogram.
void regions_are_a_four_by_four_grid_in_raster_order() {
    for (BitDepth const depth : depths) {
        Picture const picture = make_picture(64, 64, depth, [](int x, int y) {
            return 10 + (12 * (((y / 16) * 4) + (x / 16)));
        });
        FirstPassPicture const measured = measure_plane(picture, depth);
        for (size_t region = 0; region < measured.regions.size(); ++region) {
            auto const level = static_cast<uint32_t>(10 + (12 * region));
            CHECK(measured.regions[region].mean == level);
            CHECK(measured.regions[region].samples == 256);
            CHECK(measured.regions[region].bins[level] == 256);
        }
        // The mean of the region means 10, 22, ..., 190.
        CHECK(measured.stats.mean == 100);
    }
}

// Each region's histogram adds up to the samples of the region, and the regions together to the
// samples of the plane, also when the plane does not divide into equal regions.
void histograms_add_up_to_the_samples() {
    for (BitDepth const depth : depths) {
        for (auto const [width, height] :
             {std::pair{64, 64}, std::pair{40, 24}, std::pair{16, 16}}) {
            Picture const picture = make_picture(width, height, depth, [](int x, int y) {
                return noise(x, y, 11);
            });
            FirstPassPicture const measured = measure_plane(picture, depth);
            uint64_t total = 0;
            for (RegionHistogram const& region : measured.regions) {
                uint64_t const sum =
                    std::accumulate(region.bins.begin(), region.bins.end(), uint64_t{0});
                CHECK(sum == region.samples);
                total += region.samples;
            }
            CHECK(total == static_cast<uint64_t>(width) * static_cast<uint64_t>(height));
        }
    }
}

// The statistics are in 8-bit levels: a 10-bit picture that is an 8-bit one shifted up by two
// bits has the histograms and means of the 8-bit one.
void eight_and_ten_bit_pictures_have_the_same_histograms() {
    auto const level = [](int x, int y) {
        return noise(x, y, 5);
    };
    Picture const eight = make_picture(64, 64, BitDepth::Eight, level);
    Picture const ten = make_picture(64, 64, BitDepth::Ten, level);
    FirstPassPicture const a = measure_plane(eight, BitDepth::Eight);
    FirstPassPicture const b = measure_plane(ten, BitDepth::Ten);
    CHECK(a.stats.mean == b.stats.mean);
    CHECK(a.stats.blocks == b.stats.blocks);
    for (size_t region = 0; region < a.regions.size(); ++region) {
        CHECK(a.regions[region].mean == b.regions[region].mean);
        CHECK(a.regions[region].samples == b.regions[region].samples);
        CHECK(a.regions[region].bins == b.regions[region].bins);
    }
}

// A picture with no predecessor has temporal statistics of its own spatial ones: every block is
// an intra block.
void a_picture_by_itself_is_all_intra() {
    Picture const picture = make_picture(64, 64, BitDepth::Ten, [](int x, int y) {
        return noise(x, y, 2);
    });
    FirstPassPicture const measured = measure_plane(picture, BitDepth::Ten);
    CHECK(measured.stats.inter_cost == measured.stats.intra_cost);
    CHECK(measured.stats.intra_blocks == measured.stats.blocks);
}

// Measuring a picture again gives the same statistics.
void measuring_again_gives_the_same_statistics() {
    Picture const picture = make_picture(40, 24, BitDepth::Ten, [](int x, int y) {
        return smooth(x, y, 4);
    });
    FirstPassPicture measured = measure_plane(picture, BitDepth::Ten);
    FirstPassPicture const first = measured;
    first_pass_intra(search_plane(picture, 0), BitDepth::Ten, kernels(), measured);
    CHECK(measured.stats == first.stats);
    CHECK(measured.block_costs == first.block_costs);
    CHECK(measured.regions[5].bins == first.regions[5].bins);
}

// --- A picture against the one before it --------------------------------------------------------

void the_second_reference_only_counts_strict_improvements() {
    auto const level = [](int x, int y) {
        return noise(x, y, 3);
    };
    Picture const scene = make_picture(64, 64, BitDepth::Ten, level);
    Picture const flash = make_picture(64, 64, BitDepth::Ten, [](int, int) {
        return 255;
    });
    SearchPlane const original = search_plane(scene, 0);
    SearchPlane const white = search_plane(flash, 0);
    FirstPassPicture picture = measure_plane(scene, BitDepth::Ten);
    std::vector<int8_t> motion;
    first_pass_inter(original, white, kernels(), picture, motion);
    FirstPassStats const single = picture.stats;
    FirstPassReference saved;
    saved.save(original);
    first_pass_inter(original, white, kernels(), picture, motion, &saved);
    CHECK(picture.stats == single);
    CHECK(picture.second_ref_cost == 0);
    CHECK(picture.second_ref_blocks == single.blocks);
    CHECK(saved.samples.empty());
    // The longer live window still owns the older source. Searching it
    // directly must produce the same result as searching the saved plane.
    FirstPassReference live;
    first_pass_inter(original, white, kernels(), picture, motion, &live);
    live.compare(original, original, kernels(), picture, motion);
    CHECK(picture.stats == single);
    CHECK(picture.second_ref_cost == 0);
    CHECK(picture.second_ref_blocks == single.blocks);
    CHECK(live.samples.capacity() == 0);
    // Both references predict perfectly. A tie gives no vote to the older one.
    saved.save(original);
    first_pass_inter(original, original, kernels(), picture, motion, &saved);
    CHECK(picture.second_ref_blocks == 0);
    saved.save(white);
    first_pass_inter(original, original, kernels(), picture, motion, &saved);
    CHECK(picture.second_ref_cost == single.inter_cost);
    CHECK(picture.second_ref_blocks == 0);
    first_pass_inter(original, white, kernels(), picture, motion, &saved);
    CHECK(picture.second_ref_cost == 0);
    CHECK(picture.second_ref_blocks == 0);
}

// A picture equal to the one before it is predicted without error: the temporal cost is 0 and no
// block is better coded by itself.
void a_repeated_picture_costs_nothing_to_predict() {
    for (BitDepth const depth : depths) {
        auto const level = [](int x, int y) {
            return smooth(x, y, 1);
        };
        Frame const previous = make_frame(frame_width, frame_height, depth, level);
        Frame const current = make_frame(frame_width, frame_height, depth, level);
        FirstPassPicture const measured = measure_inter(current, previous, depth);
        CHECK(measured.stats.intra_cost > 0);
        CHECK(measured.stats.inter_cost == 0);
        CHECK(measured.stats.intra_blocks == 0);
        CHECK(measured.stats.blocks == first_pass_blocks(frame_width, frame_height));
        CHECK(measured.fast_blocks == 0);
    }
}

// A picture that is the one before it moved by a few samples is found by the motion search:
// predicted, it costs far less than coded by itself, and few blocks are better coded by
// themselves.
void a_moved_picture_is_found_by_the_search() {
    struct Move {
        int dx;
        int dy;
    };

    for (BitDepth const depth : depths) {
        Frame const previous = make_frame(frame_width, frame_height, depth, [](int x, int y) {
            return smooth(x, y, 1);
        });
        for (Move const move :
             {Move{.dx = 8, .dy = 0}, Move{.dx = 8, .dy = 4}, Move{.dx = -12, .dy = 8}}) {
            Frame const current = make_frame(frame_width, frame_height, depth, [&](int x, int y) {
                return smooth(x - move.dx, y - move.dy, 1);
            });
            FirstPassPicture const measured = measure_inter(current, previous, depth);
            CHECK(measured.stats.intra_cost > 0);
            CHECK(measured.stats.inter_cost * 4 < measured.stats.intra_cost);
            CHECK(measured.stats.intra_blocks * 4 < measured.stats.blocks);
            CHECK(measured.fast_blocks > 0);
        }
    }
}

// A picture with nothing in common with the one before it is no cheaper to predict than to code
// by itself: the costs are close and most blocks are intra blocks.
void an_unrelated_picture_costs_what_it_costs_by_itself() {
    for (BitDepth const depth : depths) {
        Frame const previous = make_frame(frame_width, frame_height, depth, [](int x, int y) {
            return noise(x, y, 1);
        });
        Frame const current = make_frame(frame_width, frame_height, depth, [](int x, int y) {
            return noise(x, y, 2);
        });
        FirstPassPicture const measured = measure_inter(current, previous, depth);
        CHECK(measured.stats.intra_cost > 0);
        CHECK(measured.stats.inter_cost * 10 >= measured.stats.intra_cost * 9);
        CHECK(measured.stats.intra_blocks * 4 >= measured.stats.blocks * 3);
    }
}

// Each block takes the smaller of its two costs, so the picture's temporal cost never exceeds its
// spatial one, and the blocks counted as intra are blocks of the picture.
void the_inter_cost_never_exceeds_the_intra_cost() {
    Frame const smooth_frame =
        make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
            return smooth(x, y, 1);
        });
    Frame const moved = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return smooth(x - 8, y - 4, 1);
    });
    Frame const noisy = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return noise(x, y, 9);
    });
    Frame const flat = make_frame(frame_width, frame_height, BitDepth::Ten, [](int, int) {
        return 128;
    });
    std::array<Frame const*, 4> const frames{&smooth_frame, &moved, &noisy, &flat};
    for (Frame const* const current : frames) {
        for (Frame const* const previous : frames) {
            FirstPassPicture const measured = measure_inter(*current, *previous, BitDepth::Ten);
            CHECK(measured.stats.inter_cost <= measured.stats.intra_cost);
            CHECK(measured.stats.inter_cost >= 0);
            CHECK(measured.stats.intra_blocks >= 0);
            CHECK(measured.stats.intra_blocks <= measured.stats.blocks);
        }
    }
}

// The motion search changes only the temporal statistics: the picture's own are as
// `first_pass_intra` left them.
void the_inter_pass_keeps_the_spatial_statistics() {
    Frame const previous = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return smooth(x, y, 1);
    });
    Frame const current = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return smooth(x - 8, y, 1);
    });
    FirstPassPicture const alone = measure_intra(current, BitDepth::Ten);
    FirstPassPicture const against = measure_inter(current, previous, BitDepth::Ten);
    CHECK(alone.stats.blocks == against.stats.blocks);
    CHECK(alone.stats.intra_cost == against.stats.intra_cost);
    CHECK(alone.stats.mean == against.stats.mean);
    CHECK(alone.block_costs == against.block_costs);
    for (size_t region = 0; region < alone.regions.size(); ++region) {
        CHECK(alone.regions[region].bins == against.regions[region].bins);
        CHECK(alone.regions[region].mean == against.regions[region].mean);
    }
}

// The statistics do not depend on what the scratch held, or on measuring twice.
void the_inter_pass_gives_the_same_statistics_every_time() {
    Frame const previous = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return smooth(x, y, 1);
    });
    Frame const current = make_frame(frame_width, frame_height, BitDepth::Ten, [](int x, int y) {
        return smooth(x - 8, y - 4, 1);
    });
    FirstPassPicture measured = measure_intra(current, BitDepth::Ten);
    std::vector<int8_t> motion;
    first_pass_inter(analysed(current), analysed(previous), kernels(), measured, motion);
    FirstPassStats const first = measured.stats;
    motion.assign(size_t{5}, int8_t{7});
    first_pass_inter(analysed(current), analysed(previous), kernels(), measured, motion);
    CHECK(measured.stats == first);
}

// --- The statistics file
// ---------------------------------------------------------------------------

PassRecord record(int64_t display, int64_t decode) {
    return {
        .display_order = display,
        .decode_order = decode,
        .frame_type = display == 0 ? 0 : 1,
        .temporal_layer = static_cast<int>(display % 4),
        .scene_cut = display == 0,
        .qindex = 100 + static_cast<int>(display),
        .bits = 123456789012LL + display,
        .stats = {
            .blocks = 1980,
            .intra_cost = 9876543210LL + display,
            .inter_cost = 1234567890LL + display,
            .intra_blocks = static_cast<int32_t>(display),
            .mean = static_cast<uint8_t>(30 + display),
        },
    };
}

std::string file_of(std::vector<PassRecord> const& records) {
    std::string text = pass_file_header();
    for (PassRecord const& r : records) {
        text += format_pass_record(r);
    }
    return text;
}

bool names(
    std::expected<std::vector<PassRecord>, std::string> const& result,
    std::string_view line
) {
    return !result.has_value() && result.error().contains(line);
}

// The file starts with the magic that names the format and its version, on a line of its own.
void the_header_starts_with_the_magic() {
    std::string const header = pass_file_header();
    CHECK(header.starts_with(pass_file_magic));
    CHECK(header.size() > pass_file_magic.size());
    CHECK(header[pass_file_magic.size()] == '\n');
}

// A record is one line, and records read back as they were written, in order.
void records_round_trip() {
    CHECK(std::ranges::count(format_pass_record(record(3, 1)), '\n') == 1);
    CHECK(format_pass_record(record(3, 1)).back() == '\n');

    std::vector<PassRecord> const records{record(0, 0), record(8, 1), record(4, 2), record(2, 3)};
    auto const parsed = parse_pass_file(file_of(records));
    CHECK(parsed.has_value());
    if (parsed.has_value()) {
        CHECK(*parsed == records);
    }
}

// The extremes of every field survive the file.
void extreme_records_round_trip() {
    PassRecord const largest{
        .display_order = INT64_MAX,
        .decode_order = INT64_MAX,
        .frame_type = 1,
        .temporal_layer = 255,
        .scene_cut = true,
        .qindex = 65535,
        .bits = INT64_MAX,
        .stats = {
            .blocks = INT32_MAX,
            .intra_cost = INT64_MAX,
            .inter_cost = INT64_MAX,
            .intra_blocks = INT32_MAX,
            .mean = 255,
        },
    };
    PassRecord const zero{};
    std::vector<PassRecord> const records{largest, zero};
    auto const parsed = parse_pass_file(file_of(records));
    CHECK(parsed.has_value());
    if (parsed.has_value()) {
        CHECK(*parsed == records);
    }
}

// A file with no pictures yet has no records.
void a_file_of_only_a_header_has_no_records() {
    auto const parsed = parse_pass_file(pass_file_header());
    CHECK(parsed.has_value());
    if (parsed.has_value()) {
        CHECK(parsed->empty());
    }
}

// A file of another format, or of another version of this one, or no file, is refused at line 1.
void a_wrong_magic_is_refused() {
    std::string const header = pass_file_header();
    std::string const after_magic = header.substr(pass_file_magic.size());

    CHECK(names(parse_pass_file("other-format 1" + after_magic), "line 1"));
    CHECK(names(parse_pass_file(""), "line 1"));
    CHECK(names(parse_pass_file(file_of({record(0, 0)}).substr(5)), "line 1"));
}

void a_wrong_version_is_refused() {
    std::string const header = pass_file_header();
    std::string version(pass_file_magic);
    version.back() = '2';
    std::string const text =
        version + header.substr(pass_file_magic.size()) + format_pass_record(record(0, 0));
    CHECK(names(parse_pass_file(text), "line 1"));
    version.back() = '0';
    CHECK(names(parse_pass_file(version + header.substr(pass_file_magic.size())), "line 1"));
}

// A line with fewer fields than a record, or more, is no record, and the error names its line.
void a_short_or_long_line_is_refused() {
    std::string line = format_pass_record(record(5, 2));
    line.pop_back();
    std::string const short_line = line.substr(0, line.rfind('\t')) + '\n';
    std::string const long_line = line + "\t1\n";

    std::string const good = file_of({record(0, 0), record(8, 1)});
    // Lines 1 and 2 are the header, so the first record is line 3.
    CHECK(names(parse_pass_file(good + short_line), "line 5"));
    CHECK(names(parse_pass_file(good + long_line), "line 5"));
    CHECK(names(parse_pass_file(pass_file_header() + short_line), "line 3"));
    CHECK(names(parse_pass_file(pass_file_header() + "\t\t\n"), "line 3"));
    CHECK(names(parse_pass_file(pass_file_header() + "7\n"), "line 3"));
}

// A field that is not a number is refused, the error names its line, and nothing before it is
// returned.
void a_field_that_is_not_a_number_is_refused() {
    std::string const line = format_pass_record(record(5, 2));
    std::string const good = file_of({record(0, 0)});
    for (std::string_view const bad : {"x", "1x", "-", "1.5", " 1", ""}) {
        std::string broken = line;
        // Replace the last field, the mean.
        broken.replace(broken.rfind('\t') + 1, std::string::npos, std::string(bad) + '\n');
        auto const result = parse_pass_file(good + broken);
        CHECK(names(result, "line 4"));
    }
    std::string first_field = line;
    first_field.replace(0, 1, "x");
    CHECK(names(parse_pass_file(pass_file_header() + first_field), "line 3"));
}

// A number outside what the field means is refused at its line: a frame type that is neither key
// nor inter, a flag that is not 0 or 1, more intra blocks than blocks, a negative block count.
void a_value_out_of_range_is_refused() {
    auto const refused = [](auto const& edit) {
        PassRecord r = record(5, 2);
        edit(r);
        return names(parse_pass_file(pass_file_header() + format_pass_record(r)), "line 3");
    };
    CHECK(refused([](PassRecord& r) {
        r.frame_type = 2;
    }));
    CHECK(refused([](PassRecord& r) {
        r.frame_type = -1;
    }));
    CHECK(refused([](PassRecord& r) {
        r.qindex = 65536;
    }));
    CHECK(refused([](PassRecord& r) {
        r.qindex = -1;
    }));
    CHECK(refused([](PassRecord& r) {
        r.temporal_layer = 256;
    }));
    CHECK(refused([](PassRecord& r) {
        r.stats.intra_blocks = r.stats.blocks + 1;
    }));
    CHECK(refused([](PassRecord& r) {
        r.stats.blocks = -1;
        r.stats.intra_blocks = -1;
    }));
}

// The error of a bad record deep in a file names that record's line, not the first.
void the_error_names_the_line_that_is_wrong() {
    std::string text = file_of({record(0, 0), record(8, 1), record(4, 2)});
    text += "not a record\n";
    text += format_pass_record(record(2, 3));
    auto const result = parse_pass_file(text);
    CHECK(names(result, "line 6"));
    CHECK(!names(result, "line 3"));
}

} // namespace

int main() {
    blocks_follow_the_smallest_pyramid_level();
    a_layout_starts_empty();
    a_flat_plane_has_no_intra_cost();
    a_textured_plane_has_an_intra_cost();
    the_intra_cost_ignores_the_level();
    regions_are_a_four_by_four_grid_in_raster_order();
    histograms_add_up_to_the_samples();
    eight_and_ten_bit_pictures_have_the_same_histograms();
    a_picture_by_itself_is_all_intra();
    measuring_again_gives_the_same_statistics();
    the_second_reference_only_counts_strict_improvements();
    a_repeated_picture_costs_nothing_to_predict();
    a_moved_picture_is_found_by_the_search();
    an_unrelated_picture_costs_what_it_costs_by_itself();
    the_inter_cost_never_exceeds_the_intra_cost();
    the_inter_pass_keeps_the_spatial_statistics();
    the_inter_pass_gives_the_same_statistics_every_time();
    the_header_starts_with_the_magic();
    records_round_trip();
    extreme_records_round_trip();
    a_file_of_only_a_header_has_no_records();
    a_wrong_magic_is_refused();
    a_wrong_version_is_refused();
    a_short_or_long_line_is_refused();
    a_field_that_is_not_a_number_is_refused();
    a_value_out_of_range_is_refused();
    the_error_names_the_line_that_is_wrong();
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
