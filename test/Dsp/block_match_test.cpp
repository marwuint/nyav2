// The block-matching kernels against their definitions: `downsample_2x2` against the formula,
// `sad_grid` against `sad` on each cell, at every size the predicate accepts, at 8, 10 and 12
// bits, with random samples and the extremes of each depth, at odd strides; and every level of
// the kernel table against the scalar kernels.

#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Kernel/kernel_table.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::PlaneView;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

enum class Fill : uint8_t {
    Random,
    Zero,
    Max,
};

// A plane of `width` x `height` with a stride that is not a multiple of anything useful.
struct TestPlane {
    std::vector<Sample> samples;
    ptrdiff_t stride = 0;
    int width = 0;
    int height = 0;

    TestPlane(int w, int h, BitDepth depth, Fill fill, std::mt19937& rng)
        : stride(w + 3)
        , width(w)
        , height(h) {
        samples.resize(static_cast<size_t>(stride) * static_cast<size_t>(h));
        std::uniform_int_distribution<int> value(0, nyav2::max_sample(depth));
        std::ranges::generate(samples, [&] {
            switch (fill) {
            case Fill::Random:
                return static_cast<Sample>(value(rng));
            case Fill::Zero:
                return Sample{0};
            case Fill::Max:
                return nyav2::max_sample(depth);
            }
            return Sample{0};
        });
    }

    [[nodiscard]] PlaneView view() {
        return {samples.data(), stride, width, height};
    }

    [[nodiscard]] ConstPlaneView const_view() const {
        return {samples.data(), stride, width, height};
    }
};

static_assert(nyav2::sad_grid_max_cells == 256);

void downsample_matches_formula(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        for (Fill const fill : {Fill::Random, Fill::Max}) {
            for (int const w : {1, 2, 3, 7, 16, 33}) {
                for (int const h : {1, 2, 5, 16}) {
                    TestPlane const src((2 * w) + (w % 2), (2 * h) + 1, depth, fill, rng);
                    TestPlane dst(w, h, depth, Fill::Zero, rng);
                    nyav2::downsample_2x2(src.const_view(), dst.view());
                    ConstPlaneView const in = src.const_view();
                    PlaneView const out = dst.view();
                    for (int r = 0; r < h; ++r) {
                        for (int c = 0; c < w; ++c) {
                            auto const at = [&](int y, int x) {
                                return uint32_t{in.data[(y * in.stride) + x]};
                            };
                            uint32_t const sum = at(2 * r, 2 * c) + at(2 * r, (2 * c) + 1)
                                                 + at((2 * r) + 1, 2 * c)
                                                 + at((2 * r) + 1, (2 * c) + 1);
                            CHECK(out.data[(r * out.stride) + c] == (sum + 2) / 4);
                        }
                    }
                }
            }
        }
    }
}

// Every cell of the grid against `sad` of that cell.
void check_grid(ConstPlaneView src, ConstPlaneView ref, int cell_rows) {
    std::array<uint32_t, nyav2::sad_grid_max_cells> sads{};
    sads.fill(0xdeadbeef);
    nyav2::sad_grid(src, ref, cell_rows, sads);
    int const cols = src.width / 8;
    int const rows = src.height / cell_rows;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            uint32_t const expected = nyav2::sad(
                src.subview(c * 8, r * cell_rows, 8, cell_rows),
                ref.subview(c * 8, r * cell_rows, 8, cell_rows)
            );
            CHECK(sads[static_cast<size_t>((r * cols) + c)] == expected);
        }
    }
    // Nothing beyond the grid is written.
    CHECK(
        std::ranges::all_of(
            std::span(sads).subspan(static_cast<size_t>(rows * cols)),
            [](uint32_t v) {
                return v == 0xdeadbeef;
            }
        )
    );
}

void sad_grid_matches_sad(std::mt19937& rng) {
    int cases = 0;
    for (BitDepth const depth : depths) {
        for (auto const [fill_a, fill_b] : {
                 std::array{Fill::Random, Fill::Random},
                 std::array{Fill::Zero, Fill::Max},
                 std::array{Fill::Max, Fill::Zero},
             }) {
            for (int w = 8; w <= 128; w += 8) {
                for (int h = 8; h <= 128; h += 8) {
                    TestPlane const a(w, h, depth, fill_a, rng);
                    TestPlane const b(w, h, depth, fill_b, rng);
                    check_grid(a.const_view(), b.const_view(), 8);
                    ++cases;
                }
                for (int h = 4; h <= 64; h += 4) {
                    TestPlane const a(w, h, depth, fill_a, rng);
                    TestPlane const b(w, h, depth, fill_b, rng);
                    check_grid(a.const_view(), b.const_view(), 4);
                    ++cases;
                }
            }
        }
    }
    CHECK(cases == 3 * 3 * 16 * 32);
}

void predicates() {
    std::array<uint32_t, nyav2::sad_grid_max_cells> sads{};
    std::array<Sample, 4> sample{};
    auto const view = [&](int w, int h) {
        return ConstPlaneView(sample.data(), 1, w, h);
    };
    auto const out = [&](int w, int h) {
        return PlaneView(sample.data(), 1, w, h);
    };
    CHECK(nyav2::sad_grid_args_valid(view(128, 128), view(128, 128), 8, sads));
    CHECK(nyav2::sad_grid_args_valid(view(128, 64), view(128, 64), 4, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(128, 128), view(128, 128), 4, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(136, 8), view(136, 8), 8, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(12, 8), view(12, 8), 8, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(8, 12), view(8, 12), 8, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(8, 8), view(16, 8), 8, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(8, 8), view(8, 8), 2, sads));
    CHECK(!nyav2::sad_grid_args_valid(view(16, 8), view(16, 8), 8, std::span(sads).first(1)));
    CHECK(nyav2::sad_grid_args_valid(view(16, 8), view(16, 8), 8, std::span(sads).first(2)));
    constexpr auto row_slots = static_cast<size_t>(nyav2::sad_grid_row_max_positions)
                               * static_cast<size_t>(nyav2::sad_grid_max_cells);
    std::array<uint32_t, row_slots> row{};
    CHECK(nyav2::sad_grid_row_args_valid(view(64, 64), view(71, 64), 8, 8, row));
    CHECK(nyav2::sad_grid_row_args_valid(view(8, 4), view(8, 4), 4, 1, row));
    CHECK(!nyav2::sad_grid_row_args_valid(view(64, 64), view(70, 64), 8, 8, row));
    CHECK(!nyav2::sad_grid_row_args_valid(view(64, 64), view(71, 64), 8, 0, row));
    CHECK(!nyav2::sad_grid_row_args_valid(view(64, 64), view(71, 64), 8, 9, row));
    CHECK(!nyav2::sad_grid_row_args_valid(view(64, 64), view(71, 32), 8, 8, row));
    CHECK(!nyav2::sad_grid_row_args_valid(view(64, 64), view(71, 64), 2, 8, row));
    CHECK(nyav2::downsample_2x2_args_valid(view(4, 5), out(2, 2)));
    CHECK(!nyav2::downsample_2x2_args_valid(view(3, 4), out(2, 2)));
    CHECK(!nyav2::downsample_2x2_args_valid(view(4, 4), out(0, 2)));
}

// Each position of `sad_grid_row` is `sad_grid` at that column, including the 12-bit maximum
// (8 rows * 4095 = 32760 in a 16-bit lane) and a reference that is only `positions - 1` wider.
void sad_grid_row_matches_sad(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        for (int const positions : {1, 2, 5, 7, 8}) {
            for (int const width : {8, 16, 24, 32, 40, 64, 128}) {
                for (auto const [rows, height] :
                     {std::pair{8, 8}, std::pair{8, 64}, std::pair{4, 4}}) {
                    for (Fill const fill : {Fill::Random, Fill::Max}) {
                        int const ref_width = width + positions - 1;
                        TestPlane const src(width, height, depth, fill, rng);
                        TestPlane const ref(
                            ref_width,
                            height,
                            depth,
                            fill == Fill::Max ? Fill::Zero : Fill::Random,
                            rng
                        );
                        int const cols = width / 8;
                        int const cell_rows = height / rows;
                        int const cells = cols * cell_rows;
                        std::vector<uint32_t> got(
                            static_cast<size_t>(positions * cells),
                            0xdeadbeefU
                        );
                        nyav2::sad_grid_row(
                            src.const_view(),
                            ref.const_view(),
                            rows,
                            positions,
                            got
                        );
                        for (int p = 0; p < positions; ++p) {
                            ConstPlaneView const
                                shifted(ref.const_view().data + p, ref.stride, width, height);
                            std::array<uint32_t, nyav2::sad_grid_max_cells> one{};
                            nyav2::sad_grid(src.const_view(), shifted, rows, one);
                            for (int i = 0; i < cells; ++i) {
                                CHECK(
                                    got[static_cast<size_t>((p * cells) + i)]
                                    == one[static_cast<size_t>(i)]
                                );
                            }
                        }
                        if (fill == Fill::Max && width == 8 && height == 8 && rows == 8) {
                            uint32_t const full =
                                64U * static_cast<uint32_t>(nyav2::max_sample(depth));
                            CHECK(got[0] == full);
                        }
                    }
                }
            }
        }
    }
}

void table_matches_scalar(std::mt19937& rng) {
    for (size_t level = 0; level < nyav2::cpu_level_count; ++level) {
        nyav2::KernelTable const& table =
            nyav2::kernel_table(static_cast<nyav2::CpuLevel>(level));
        CHECK(table.sad_grid != nullptr);
        CHECK(table.downsample_2x2 != nullptr);
        for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
            TestPlane const a(64, 64, depth, Fill::Random, rng);
            TestPlane const b(64, 64, depth, Fill::Random, rng);
            std::array<uint32_t, nyav2::sad_grid_max_cells> got{};
            std::array<uint32_t, nyav2::sad_grid_max_cells> want{};
            table.sad_grid(a.const_view(), b.const_view(), 8, got);
            nyav2::sad_grid(a.const_view(), b.const_view(), 8, want);
            CHECK(got == want);
            TestPlane got_half(32, 32, depth, Fill::Zero, rng);
            TestPlane want_half(32, 32, depth, Fill::Zero, rng);
            table.downsample_2x2(a.const_view(), got_half.view());
            nyav2::downsample_2x2(a.const_view(), want_half.view());
            CHECK(got_half.samples == want_half.samples);
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(59); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    downsample_matches_formula(rng);
    sad_grid_matches_sad(rng);
    sad_grid_row_matches_sad(rng);
    predicates();
    table_matches_scalar(rng);
    return check_result();
}
