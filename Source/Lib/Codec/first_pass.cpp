#include "Codec/first_pass.hpp"

#include "Codec/motion_estimation.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <ranges>
#include <system_error>

namespace nyav2 {

namespace {

constexpr int block_side = first_pass_block_side;
constexpr size_t pass_block_samples = static_cast<size_t>(block_side) * block_side;

// Where the sample at (x, y) of a block is in its residual.
[[nodiscard]] constexpr size_t sample_in_block(int x, int y) {
    return (static_cast<size_t>(y) * static_cast<size_t>(block_side)) + static_cast<size_t>(x);
}

// The search follows the gradient from the best of three predictors for at most this many
// steps, and a vector reaches at most this many samples of the analysed plane.
constexpr int max_search_steps = 8;
constexpr int max_pass_vector = 16;

using BlockResidual = std::array<Residual, pass_block_samples>;
using BlockCoeffs = std::array<Coeff, pass_block_samples>;

struct PassVector {
    int x = 0;
    int y = 0;

    friend constexpr bool operator==(PassVector, PassVector) = default;
};

// The SATD of `residual` with and without its DC term.
struct BlockSatd {
    uint32_t all = 0;
    uint32_t ac = 0;
};

[[nodiscard]] BlockSatd pass_block_satd(BlockResidual const& residual, KernelTable const& kernels) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): hadamard_8x8 writes all of it.
    [[gnu::uninitialized]] BlockCoeffs coeffs;
    kernels.hadamard_8x8(
        ConstResidualView(residual.data(), block_side, block_side, block_side),
        coeffs
    );
    auto const all = static_cast<uint32_t>(kernels.satd(coeffs));
    return {.all = all, .ac = all - static_cast<uint32_t>(std::abs(coeffs[0]))};
}

[[nodiscard]] int block_count(int samples) {
    return samples / block_side;
}

// The blocks along `length` luma samples of a picture whose smallest pyramid level, the one
// the first pass analyses, is `shift` levels down.
[[nodiscard]] int blocks_along(int length, int shift) {
    return block_count(length >> shift); // NOLINT(bugprone-signed-bitwise): not negative.
}

// The region a sample belongs to along one axis of `size` samples.
[[nodiscard]] int scene_region_of(int position, int size) {
    return std::min((position * scene_regions_per_side) / size, scene_regions_per_side - 1);
}

} // namespace

void FirstPassPicture::clear() {
    stats = {};
    fast_blocks = 0;
    second_ref_blocks = 0;
    second_ref_cost = 0;
    regions = {};
}

FirstPassPicture first_pass_layout(int coded_width, int coded_height) {
    int const shift = motion_pyramid_levels(coded_width, coded_height) - 1;
    FirstPassPicture picture;
    picture.block_cols = blocks_along(coded_width, shift);
    picture.block_rows = blocks_along(coded_height, shift);
    picture.block_costs.resize(
        static_cast<size_t>(picture.block_cols) * static_cast<size_t>(picture.block_rows)
    );
    return picture;
}

int32_t first_pass_blocks(int coded_width, int coded_height) {
    int const shift = motion_pyramid_levels(coded_width, coded_height) - 1;
    return blocks_along(coded_width, shift) * blocks_along(coded_height, shift);
}

SearchPlane first_pass_plane(MotionPyramid const& pyramid, SearchPlane full) {
    return pyramid.planes(full).back();
}

void first_pass_intra(
    SearchPlane const plane,
    BitDepth const depth,
    KernelTable const& kernels,
    FirstPassPicture& picture
) {
    picture.clear();
    ConstPlaneView const coded =
        plane.padded.subview(plane.border_x, plane.border_y, plane.width(), plane.height());
    auto const shift = static_cast<unsigned>(bit_count(depth) - 8);
    std::array<uint64_t, scene_region_count> sums{};
    for (int y = 0; y < coded.height; ++y) {
        size_t const region_row =
            static_cast<size_t>(scene_region_of(y, coded.height)) * scene_regions_per_side;
        std::span<Sample const> const row = coded.row(y);
        for (int x = 0; x < coded.width; ++x) {
            size_t const region = region_row + static_cast<size_t>(scene_region_of(x, coded.width));
            uint32_t const level = std::min(uint32_t{row[static_cast<size_t>(x)]} >> shift, 255U);
            ++picture.regions[region].bins[level];
            sums[region] += level;
        }
    }
    uint64_t total = 0;
    uint64_t samples = 0;
    for (size_t region = 0; region < picture.regions.size(); ++region) {
        RegionHistogram& histogram = picture.regions[region];
        for (uint32_t const count : histogram.bins) {
            histogram.samples += count;
        }
        if (histogram.samples > 0) {
            histogram.mean =
                static_cast<uint8_t>((sums[region] + (histogram.samples / 2)) / histogram.samples);
        }
        total += sums[region];
        samples += histogram.samples;
    }
    if (samples > 0) {
        picture.stats.mean = static_cast<uint8_t>((total + (samples / 2)) / samples);
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): filled for each block.
    [[gnu::uninitialized]] BlockResidual residual;
    size_t index = 0;
    for (int row = 0; row < picture.block_rows; ++row) {
        for (int col = 0; col < picture.block_cols; ++col) {
            size_t const first = static_cast<size_t>(col) * static_cast<size_t>(block_side);
            for (int y = 0; y < block_side; ++y) {
                std::span<Sample const> const samples_row = coded.row((row * block_side) + y);
                for (int x = 0; x < block_side; ++x) {
                    residual[sample_in_block(x, y)] =
                        static_cast<Residual>(samples_row[first + static_cast<size_t>(x)]);
                }
            }
            uint32_t const cost = pass_block_satd(residual, kernels).ac;
            picture.block_costs[index++] = cost;
            picture.stats.intra_cost += cost;
        }
    }
    picture.stats.blocks = picture.block_rows * picture.block_cols;
    picture.stats.inter_cost = picture.stats.intra_cost;
    picture.stats.intra_blocks = picture.stats.blocks;
}

namespace {

[[nodiscard]] SearchPlane search_area(SearchPlane plane) {
    int const x = std::min(max_pass_vector, plane.border_x);
    int const y = std::min(max_pass_vector, plane.border_y);
    return {
        .padded = plane.padded.subview(
            plane.border_x - x,
            plane.border_y - y,
            plane.width() + (2 * x),
            plane.height() + (2 * y)
        ),
        .border_x = x,
        .border_y = y,
    };
}

// Both references use the same search and independent motion predictors.
template<typename Score>
void measure_motion(
    SearchPlane const plane,
    SearchPlane const previous,
    KernelTable const& kernels,
    FirstPassPicture const& picture,
    std::vector<int8_t>& motion,
    Score score
) {
    NY_ASSERT(plane.width() == previous.width() && plane.height() == previous.height());
    NY_ASSERT(plane.border_x == previous.border_x && plane.border_y == previous.border_y);
    int const cols = picture.block_cols;
    int const rows = picture.block_rows;
    // The vectors of the row above, x then y for each block.
    motion.assign(static_cast<size_t>(cols) * 2, 0);
    int const reach_x = std::min(max_pass_vector, plane.border_x);
    int const reach_y = std::min(max_pass_vector, plane.border_y);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): filled for each block.
    [[gnu::uninitialized]] BlockResidual residual;
    size_t index = 0;
    for (int row = 0; row < rows; ++row) {
        PassVector left{};
        for (int col = 0; col < cols; ++col) {
            int const x0 = plane.border_x + (col * block_side);
            int const y0 = plane.border_y + (row * block_side);
            ConstPlaneView const source = plane.padded.subview(x0, y0, block_side, block_side);
            auto const reference = [&](PassVector const vector) {
                return previous.padded
                    .subview(x0 + vector.x, y0 + vector.y, block_side, block_side);
            };
            auto const sad = [&](PassVector const vector) {
                return kernels.sad(source, reference(vector));
            };
            auto const col_index = static_cast<size_t>(col) * 2;
            PassVector const above{.x = motion[col_index], .y = motion[col_index + 1]};
            PassVector best{};
            uint32_t best_sad = sad(best);
            for (PassVector const candidate : {left, above}) {
                if (candidate != best) {
                    uint32_t const candidate_sad = sad(candidate);
                    if (candidate_sad < best_sad) {
                        best_sad = candidate_sad;
                        best = candidate;
                    }
                }
            }
            for (int step = 0; step < max_search_steps && best_sad > 0; ++step) {
                PassVector const centre = best;
                for (PassVector const offset : {
                         PassVector{.x = -1, .y = 0},
                         PassVector{.x = 1, .y = 0},
                         PassVector{.x = 0, .y = -1},
                         PassVector{.x = 0, .y = 1},
                     }) {
                    PassVector const candidate{.x = centre.x + offset.x, .y = centre.y + offset.y};
                    if (std::abs(candidate.x) > reach_x || std::abs(candidate.y) > reach_y) {
                        continue;
                    }
                    uint32_t const candidate_sad = sad(candidate);
                    if (candidate_sad < best_sad) {
                        best_sad = candidate_sad;
                        best = candidate;
                    }
                }
                if (best == centre) {
                    break;
                }
            }
            ConstPlaneView const predicted = reference(best);
            for (int y = 0; y < block_side; ++y) {
                std::span<Sample const> const source_row = source.row(y);
                std::span<Sample const> const predicted_row = predicted.row(y);
                for (int x = 0; x < block_side; ++x) {
                    auto const at = static_cast<size_t>(x);
                    residual[sample_in_block(x, y)] =
                        static_cast<Residual>(source_row[at] - predicted_row[at]);
                }
            }
            uint32_t const temporal = pass_block_satd(residual, kernels).all;
            score(index++, temporal, best);
            motion[col_index] = static_cast<int8_t>(best.x);
            motion[col_index + 1] = static_cast<int8_t>(best.y);
            left = best;
        }
    }
}

} // namespace

void FirstPassReference::save(SearchPlane plane) {
    ConstPlaneView const area = search_area(plane).padded;
    auto const width = static_cast<size_t>(area.width);
    samples.resize(width * static_cast<size_t>(area.height));
    for (int y = 0; y < area.height; ++y) {
        std::ranges::copy(area.row(y), samples.data() + (width * static_cast<size_t>(y)));
    }
}

void FirstPassReference::compare(
    SearchPlane plane,
    SearchPlane older,
    KernelTable const& kernels,
    FirstPassPicture& picture,
    std::vector<int8_t>& motion
) const {
    NY_ASSERT(coded_costs.size() == picture.block_costs.size());
    measure_motion(
        plane,
        older,
        kernels,
        picture,
        motion,
        [&](size_t index, uint32_t temporal, PassVector) {
            if (temporal < coded_costs[index]) {
                ++picture.second_ref_blocks;
            }
            picture.second_ref_cost += std::min(temporal, picture.block_costs[index]);
        }
    );
}

void first_pass_inter(
    SearchPlane plane,
    SearchPlane previous,
    KernelTable const& kernels,
    FirstPassPicture& picture,
    std::vector<int8_t>& motion,
    FirstPassReference* second
) {
    if (second != nullptr) {
        second->coded_costs.resize(picture.block_costs.size());
    }
    int64_t inter_cost = 0;
    int32_t intra_blocks = 0;
    int32_t fast_blocks = 0;
    measure_motion(
        plane,
        previous,
        kernels,
        picture,
        motion,
        [&](size_t index, uint32_t temporal, PassVector best) {
            uint32_t const spatial = picture.block_costs[index];
            if (spatial < temporal) {
                ++intra_blocks;
            }
            // Two samples of the smallest pyramid level normally span eight source
            // pixels. Ignore vectors that predict no better than an intra block.
            if (temporal < spatial && std::max(std::abs(best.x), std::abs(best.y)) >= 2) {
                ++fast_blocks;
            }
            uint32_t const cost = std::min(temporal, spatial);
            inter_cost += cost;
            if (second != nullptr) {
                second->coded_costs[index] = cost;
            }
        }
    );
    picture.fast_blocks = fast_blocks;
    picture.stats.inter_cost = inter_cost;
    picture.stats.intra_blocks = intra_blocks;
    picture.second_ref_blocks = 0;
    picture.second_ref_cost = 0;
    if (second != nullptr && !second->samples.empty()) {
        SearchPlane const area = search_area(plane);
        SearchPlane saved = area;
        int const width = area.padded.width;
        NY_ASSERT(std::ssize(second->samples) == int64_t{width} * area.padded.height);
        saved.padded = ConstPlaneView(second->samples.data(), width, width, area.padded.height);
        second->compare(area, saved, kernels, picture, motion);
        second->samples.clear();
    }
}

namespace {

constexpr std::string_view pass_columns =
    "display\tdecode\ttype\tlayer\tscene_cut\tqindex\tbits\tblocks\tintra_cost\tinter_cost"
    "\tintra_blocks\tmean";
constexpr size_t pass_column_count = 12;

} // namespace

std::string pass_file_header() {
    return std::format("{}\n{}\n", pass_file_magic, pass_columns);
}

std::string format_pass_record(PassRecord const& record) {
    return std::format(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        record.display_order,
        record.decode_order,
        record.frame_type,
        record.temporal_layer,
        record.scene_cut ? 1 : 0,
        record.qindex,
        record.bits,
        record.stats.blocks,
        record.stats.intra_cost,
        record.stats.inter_cost,
        record.stats.intra_blocks,
        record.stats.mean
    );
}

std::expected<std::vector<PassRecord>, std::string> parse_pass_file(std::string_view const text) {
    std::vector<PassRecord> records;
    int line_number = 0;
    for (auto const part : std::views::split(text, '\n')) {
        std::string_view const line(part.begin(), part.end());
        ++line_number;
        if (line_number == 1) {
            if (line != pass_file_magic) {
                return std::unexpected("line 1: not a pass statistics file of this version");
            }
            continue;
        }
        if (line_number == 2) {
            if (line != pass_columns) {
                return std::unexpected("line 2: unexpected columns");
            }
            continue;
        }
        if (line.empty()) {
            continue;
        }
        std::array<int64_t, pass_column_count> values{};
        size_t count = 0;
        for (auto const field_part : std::views::split(line, '\t')) {
            std::string_view const field(field_part.begin(), field_part.end());
            int64_t value = 0;
            auto const [end, error] =
                std::from_chars(field.data(), field.data() + field.size(), value);
            if (count == values.size() || error != std::errc{}
                || end != field.data() + field.size()) {
                return std::unexpected(std::format("line {}: not a record", line_number));
            }
            values[count++] = value;
        }
        if (count != values.size()) {
            return std::unexpected(std::format("line {}: not a record", line_number));
        }
        bool const in_range = values[2] >= 0 && values[2] <= 1 && values[3] >= 0 && values[3] <= 255
                              && values[4] >= 0 && values[4] <= 1 && values[5] >= 0
                              && values[5] <= 65535 && values[7] >= 0 && values[7] <= INT32_MAX
                              && values[10] >= 0 && values[10] <= values[7] && values[11] >= 0
                              && values[11] <= 255;
        if (!in_range) {
            return std::unexpected(std::format("line {}: value out of range", line_number));
        }
        records.push_back({
            .display_order = values[0],
            .decode_order = values[1],
            .frame_type = static_cast<int>(values[2]),
            .temporal_layer = static_cast<int>(values[3]),
            .scene_cut = values[4] == 1,
            .qindex = static_cast<int>(values[5]),
            .bits = values[6],
            .stats = {
                .blocks = static_cast<int32_t>(values[7]),
                .intra_cost = values[8],
                .inter_cost = values[9],
                .intra_blocks = static_cast<int32_t>(values[10]),
                .mean = static_cast<uint8_t>(values[11]),
            },
        });
    }
    if (line_number < 2) {
        return std::unexpected("line 1: not a pass statistics file of this version");
    }
    return records;
}

} // namespace nyav2
