#include "Codec/motion_estimation.hpp"
#include "Codec/picture_control.hpp"
#include "Codec/sequence_control.hpp"
#include "Codec/temporal_filter.hpp"
#include "Common/picture.hpp"
#include "check.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

// The hashes and sample positions here shift non-negative values.
// NOLINTBEGIN(bugprone-signed-bitwise)

// What the temporal filter promises: neighbours that show the picture again, moved or not,
// leave it as it is; neighbours with their own noise average it away, also when they are moved
// by a fraction of a sample; the noise estimate tells a clean picture from a noisy one; and a
// picture's type and layer give the neighbours it takes.
namespace {

using namespace nyav2;

constexpr int width = 256;
constexpr int height = 128;

uint32_t mix(uint32_t hash) {
    hash ^= hash >> 15;
    hash *= 0xC2B2AE35U;
    hash ^= hash >> 13;
    return hash;
}

// A texture of 2x2 cells at position (x, y) of what the picture shows, plus `noise` in
// [-noise, noise] that differs with `seed`.
Sample texture(int x, int y, int noise, uint32_t seed) {
    auto const u = static_cast<uint32_t>(x);
    auto const v = static_cast<uint32_t>(y);
    int value =
        64 + static_cast<int>((mix(((u / 2) * 2654435761U) ^ ((v / 2) * 0x85EBCA6BU)) >> 12) & 127);
    if (noise > 0) {
        uint32_t const n = mix((u * 0x27D4EB2FU) ^ (v * 0x165667B1U) ^ (seed * 0x9E3779B9U));
        value += static_cast<int>(n % static_cast<uint32_t>((2 * noise) + 1)) - noise;
    }
    return static_cast<Sample>(value);
}

std::expected<SequenceControl, ConfigError> sequence_of(int w, int h) {
    EncoderConfig config;
    config.width = w;
    config.height = h;
    config.thread_count = 1;
    return SequenceControl::create(config);
}

// A picture showing the texture moved by (dx, dy), in every plane, with its pyramid.
PictureControl make(
    SequenceControl const& sequence,
    int dx,
    int dy,
    int noise,
    uint32_t seed,
    int64_t display_order
) {
    auto source =
        Picture::create(sequence.width, sequence.height, sequence.format, sequence.border);
    CHECK(source.has_value());
    for (int p = 0; p < source->plane_count(); ++p) {
        PlaneView const plane = source->coded_plane(p);
        int const shift = p == 0 ? 0 : 1;
        for (int y = 0; y < plane.height; ++y) {
            for (int x = 0; x < plane.width; ++x) {
                plane.row(y)[static_cast<size_t>(x)] = texture(
                    (x - (dx >> shift)) + (p * 4096),
                    y - (dy >> shift),
                    noise,
                    seed + static_cast<uint32_t>(p)
                );
            }
        }
    }
    PictureControl picture(sequence, std::move(*source), 0);
    picture.display_order = display_order;
    extend_borders(picture.source);
    picture.source_pyramid.build(
        std::as_const(picture.source).coded_plane(0),
        motion_kernels(*sequence.kernels)
    );
    return picture;
}

Picture filtered(SequenceControl const& sequence, PictureControl const& centre, int strength) {
    auto out = Picture::create(sequence.width, sequence.height, sequence.format, sequence.border);
    CHECK(out.has_value());
    auto const scratch = std::make_unique<FilterScratch>();
    for (int strip = 0; strip < filter_strip_count(sequence); ++strip) {
        filter_strip(sequence, centre, strength, strip, *scratch, *out);
    }
    return std::move(*out);
}

// The sum of squared differences of plane `p` of `a` and `b` inside `margin` of the edges.
int64_t sse(ConstPlaneView const a, ConstPlaneView const b, int const margin) {
    int64_t total = 0;
    for (int y = margin; y < a.height - margin; ++y) {
        for (int x = margin; x < a.width - margin; ++x) {
            int const d = static_cast<int>(a.row(y)[static_cast<size_t>(x)])
                          - static_cast<int>(b.row(y)[static_cast<size_t>(x)]);
            total += int64_t{d} * d;
        }
    }
    return total;
}

void neighbours_that_show_the_picture_again_leave_it() {
    auto const sequence = sequence_of(width, height);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    // In place, and moved by up to 12 samples a picture; the vectors must find the moves.
    for (int const step : {0, 4, 12}) {
        PictureControl centre = make(*sequence, 0, 0, 0, 0, 3);
        std::vector<PictureControl> around;
        around.reserve(4);
        for (int const distance : {-2, -1, 1, 2}) {
            around.push_back(
                make(*sequence, step * distance, (step / 2) * distance, 0, 0, 3 + distance)
            );
        }
        for (PictureControl const& neighbour : around) {
            centre.filter_neighbours.push_back(
                {.display_order = neighbour.display_order, .picture = &neighbour}
            );
        }
        for (int const strength : {0, 6}) {
            Picture const out = filtered(*sequence, centre, strength);
            for (int p = 0; p < out.plane_count(); ++p) {
                int const margin = step == 0 ? 0 : ((2 * step) + 16) >> (p == 0 ? 0 : 1);
                CHECK(
                    sse(std::as_const(centre.source).coded_plane(p), out.coded_plane(p), margin)
                    == 0
                );
            }
        }
    }
}

void neighbours_with_their_own_noise_average_it_away() {
    auto const sequence = sequence_of(width, height);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    PictureControl const clean = make(*sequence, 0, 0, 0, 0, 3);
    PictureControl centre = make(*sequence, 0, 0, 3, 1, 3);
    std::vector<PictureControl> around;
    around.reserve(4);
    uint32_t seed = 2;
    for (int const distance : {-2, -1, 1, 2}) {
        around.push_back(make(*sequence, 4 * distance, 2 * distance, 3, seed, 3 + distance));
        seed += 7;
    }
    for (PictureControl const& neighbour : around) {
        centre.filter_neighbours.push_back(
            {.display_order = neighbour.display_order, .picture = &neighbour}
        );
    }
    Picture const out = filtered(*sequence, centre, 5);
    for (int p = 0; p < out.plane_count(); ++p) {
        int const margin = 24 >> (p == 0 ? 0 : 1);
        int64_t const before =
            sse(std::as_const(clean.source).coded_plane(p),
                std::as_const(centre.source).coded_plane(p),
                margin);
        int64_t const after =
            sse(std::as_const(clean.source).coded_plane(p), out.coded_plane(p), margin);
        // Five pictures of independent noise: the average of the weights keeps well under half.
        CHECK(after * 2 < before);
    }
}

// A smooth pattern at position (x, y), in 10-bit samples, plus `noise` in [-noise, noise] that
// differs with `seed`. Smooth, so that it has a value between samples.
Sample wave(double x, double y, int noise, uint32_t seed, int column, int row) {
    constexpr double pi = std::numbers::pi;
    double const value = 512.0 + (180.0 * std::sin(2.0 * pi * x / 13.0))
                         + (120.0 * std::sin(2.0 * pi * ((x / 29.0) + (y / 17.0))));
    auto const u = static_cast<uint32_t>(column);
    auto const v = static_cast<uint32_t>(row);
    uint32_t const n = mix((u * 0x27D4EB2FU) ^ (v * 0x165667B1U) ^ (seed * 0x9E3779B9U));
    int const jitter =
        noise > 0 ? static_cast<int>(n % static_cast<uint32_t>((2 * noise) + 1)) - noise : 0;
    return static_cast<Sample>(std::lround(value) + jitter);
}

// A picture showing the wave moved by (dx, dy) luma samples, which need not be whole, with its
// pyramid.
PictureControl make_wave(
    SequenceControl const& sequence,
    double dx,
    double dy,
    int noise,
    uint32_t seed,
    int64_t display_order
) {
    auto source =
        Picture::create(sequence.width, sequence.height, sequence.format, sequence.border);
    CHECK(source.has_value());
    for (int p = 0; p < source->plane_count(); ++p) {
        PlaneView const plane = source->coded_plane(p);
        double const scale = p == 0 ? 1.0 : 2.0;
        for (int y = 0; y < plane.height; ++y) {
            for (int x = 0; x < plane.width; ++x) {
                plane.row(y)[static_cast<size_t>(x)] = wave(
                    (x * scale) - dx,
                    (y * scale) - dy,
                    noise,
                    seed + static_cast<uint32_t>(p),
                    x,
                    y
                );
            }
        }
    }
    PictureControl picture(sequence, std::move(*source), 0);
    picture.display_order = display_order;
    extend_borders(picture.source);
    picture.source_pyramid.build(
        std::as_const(picture.source).coded_plane(0),
        motion_kernels(*sequence.kernels)
    );
    return picture;
}

// Neighbours moved by three quarters of a sample a picture: no whole vector lays them on the
// picture, and an average of them at whole vectors would blur it. The filter moves them by
// fractions, so their noise still averages away and the pattern stays.
void neighbours_moved_by_a_fraction_of_a_sample_average_noise_away() {
    auto const sequence = sequence_of(width, height);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    constexpr int noise = 12;
    PictureControl const clean = make_wave(*sequence, 0.0, 0.0, 0, 0, 3);
    PictureControl centre = make_wave(*sequence, 0.0, 0.0, noise, 1, 3);
    std::vector<PictureControl> around;
    around.reserve(4);
    uint32_t seed = 2;
    for (int const distance : {-2, -1, 1, 2}) {
        around.push_back(
            make_wave(*sequence, 0.75 * distance, 0.25 * distance, noise, seed, 3 + distance)
        );
        seed += 7;
    }
    for (PictureControl const& neighbour : around) {
        centre.filter_neighbours.push_back(
            {.display_order = neighbour.display_order, .picture = &neighbour}
        );
    }
    Picture const out = filtered(*sequence, centre, 5);
    int64_t const before =
        sse(std::as_const(clean.source).coded_plane(0),
            std::as_const(centre.source).coded_plane(0),
            24);
    int64_t const after = sse(std::as_const(clean.source).coded_plane(0), out.coded_plane(0), 24);
    CHECK(after * 2 < before);
}

void the_reach_follows_the_picture() {
    for (int levels = 1; levels <= 6; ++levels) {
        // A key has only pictures after it; six of them fill the filter's weights.
        CHECK(filter_reach(FrameType::Key, 0, levels) == 6);
        CHECK(filter_reach(FrameType::Inter, 0, levels) == 2);
        // In a short structure layer 1 pictures are the base-layer pictures' neighbours.
        CHECK(filter_reach(FrameType::Inter, 1, levels) == (levels >= 4 ? 1 : 0));
        for (int layer = 2; layer < 6; ++layer) {
            CHECK(filter_reach(FrameType::Inter, layer, levels) == 0);
        }
        CHECK(filter_reach(FrameType::Key, 0, levels) <= max_filter_neighbours);
        CHECK(2 * filter_reach(FrameType::Inter, 0, levels) <= max_filter_neighbours);
    }
}

void the_noise_estimate_tells_clean_from_noisy() {
    auto const sequence = sequence_of(width, height);
    CHECK(sequence.has_value());
    if (!sequence) {
        return;
    }
    auto flat = Picture::create(width, height, sequence->format, sequence->border);
    CHECK(flat.has_value());
    auto noisy = Picture::create(width, height, sequence->format, sequence->border);
    CHECK(noisy.has_value());
    PlaneView const clean_luma = flat->coded_plane(0);
    PlaneView const noisy_luma = noisy->coded_plane(0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            clean_luma.row(y)[static_cast<size_t>(x)] = static_cast<Sample>(100 + (x / 32));
            noisy_luma.row(y)[static_cast<size_t>(x)] = static_cast<Sample>(
                100 + (x / 32)
                + static_cast<int>(mix(static_cast<uint32_t>((y * width) + x) * 2654435761U) % 7)
                - 3
            );
        }
    }
    int const clean_noise = estimate_noise_q8(std::as_const(*flat).coded_plane(0), BitDepth::Eight);
    int const noisy_noise =
        estimate_noise_q8(std::as_const(*noisy).coded_plane(0), BitDepth::Eight);
    CHECK(clean_noise >= 0);
    CHECK(clean_noise < 64);
    // Uniform noise in [-3, 3] has a sigma of 2, 512 in Q8; the estimate is within a quarter.
    CHECK(noisy_noise > 384);
    CHECK(noisy_noise < 640);
    CHECK(
        filter_strength(clean_noise, 128, BitDepth::Eight)
        < filter_strength(noisy_noise, 128, BitDepth::Eight)
    );
    // Fine quantizers filter less: below libaom's q of 16, an AC step of 512 at 8 bits.
    CHECK(
        filter_strength(noisy_noise, 72, BitDepth::Eight)
        < filter_strength(noisy_noise, 128, BitDepth::Eight)
    );
    CHECK(
        filter_strength(noisy_noise, 100, BitDepth::Eight)
        == filter_strength(noisy_noise, 128, BitDepth::Eight)
    );
    // The same step against the samples' range filters alike at every depth: 10 bits take two
    // more doublings of the step, 48 indices.
    for (int qindex = 1; qindex <= 255; ++qindex) {
        CHECK(
            filter_strength(noisy_noise, qindex, BitDepth::Eight)
            == filter_strength(noisy_noise, qindex + 48, BitDepth::Ten)
        );
    }
}

} // namespace

int main() {
    neighbours_that_show_the_picture_again_leave_it();
    neighbours_with_their_own_noise_average_it_away();
    neighbours_moved_by_a_fraction_of_a_sample_average_noise_away();
    the_reach_follows_the_picture();
    the_noise_estimate_tells_clean_from_noisy();
    return check_result();
}

// NOLINTEND(bugprone-signed-bitwise)
