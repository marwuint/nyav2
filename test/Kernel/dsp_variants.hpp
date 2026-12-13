#pragma once

#include "Dsp/block_match.hpp"
#include "Dsp/distortion.hpp"
#include "Dsp/hadamard.hpp"
#include "Dsp/residual.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <print>
#include <random>
#include <span>

// Variant tests of the Dsp kernels: every block shape they accept, samples of every bit depth
// up to 12 (these kernels take no depth, or document 12 bits), random and extreme inputs,
// guarded buffers (variant_check.hpp).

namespace nyav2::test {

inline constexpr std::array<BitDepth, 3> sample_depths{
    BitDepth::Eight,
    BitDepth::Ten,
    BitDepth::Twelve,
};

struct BlockCase {
    int width = 0;
    int height = 0;
    BitDepth depth = BitDepth::Ten;
    Fill fill = Fill::Random;
    int pad = 0;
};

inline void report(char const* kernel, BlockCase const& c) {
    std::println(
        stderr,
        "  {}: {}x{}, {} bits, fill {}, pad {}",
        kernel,
        c.width,
        c.height,
        bit_count(c.depth),
        static_cast<int>(c.fill),
        c.pad
    );
}

// Every width from 1 to `side` with a random height, the reverse, and the largest block with
// extreme samples, at every depth.
template<typename F>
void for_each_block(int side, std::mt19937& rng, F const& f) {
    std::uniform_int_distribution<int> small(1, 9);
    std::uniform_int_distribution<int> fill(0, static_cast<int>(every_fill.size()) - 1);
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : sample_depths) {
        for (int s = 1; s <= side; ++s) {
            auto const how = every_fill[static_cast<size_t>(fill(rng))];
            f(BlockCase{
                .width = s,
                .height = small(rng),
                .depth = depth,
                .fill = how,
                .pad = pad(rng),
            });
            f(BlockCase{
                .width = small(rng),
                .height = s,
                .depth = depth,
                .fill = how,
                .pad = pad(rng),
            });
        }
        for (Fill const how : every_fill) {
            f(BlockCase{.width = side, .height = side, .depth = depth, .fill = how, .pad = 1});
        }
    }
}

// Blocks with both sides a multiple of 4, the shapes that the SIMD paths of `sad`, `sse` and
// `variance` take: every width path (4, 8, 16, 32, 64, 128, multiples of 8, and 4 more than
// those) with heights short and tall, up to the 256 rows whose sums fill a 32-bit lane.
template<typename F>
void for_each_block_of_4s(std::mt19937& rng, F const& f) {
    constexpr std::array<int, 17>
        widths{4, 8, 12, 16, 20, 24, 28, 32, 36, 48, 60, 64, 100, 128, 132, 252, 256};
    constexpr std::array<int, 9> heights{4, 8, 12, 16, 20, 64, 128, 252, 256};
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : sample_depths) {
        for (int const width : widths) {
            for (int const height : heights) {
                for (Fill const how : {Fill::Random, Fill::Max}) {
                    f(BlockCase{
                        .width = width,
                        .height = height,
                        .depth = depth,
                        .fill = how,
                        .pad = pad(rng),
                    });
                }
            }
        }
    }
}

// A kernel of two blocks with a result, against the scalar one.
template<typename Result, typename Scalar, typename Variant>
void check_block_pair(char const* name, Scalar scalar, Variant variant, std::mt19937& rng) {
    auto const check_block = [&](BlockCase const& c) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<Sample> const a(c.width, c.height, c.pad, flush, 0x5A5A);
            Guarded<Sample> const b(c.width, c.height, c.pad + 1, flush, 0x5A5A);
            fill(a, c.fill, 0, max_sample(c.depth), rng);
            // Against all zeros as well, so the extremes of a difference are reached.
            fill(b, c.fill == Fill::Max ? Fill::Zero : c.fill, 0, max_sample(c.depth), rng);
            Result const want = scalar(a.cview(), b.cview(), c.depth);
            for (Sample const guard : guard_values<Sample>) {
                Guarded<Sample> const x(c.width, c.height, c.pad, flush, guard);
                Guarded<Sample> const y(c.width, c.height, c.pad + 1, flush, guard);
                x.copy_from(a);
                y.copy_from(b);
                bool const ok = variant(x.cview(), y.cview(), c.depth) == want;
                CHECK(ok);
                if (!ok) {
                    report(name, c);
                }
            }
        }
    };
    for_each_block(max_distortion_side, rng, check_block);
    for_each_block_of_4s(rng, check_block);
}

inline void check_sad(KernelTable const& table, std::mt19937& rng) {
    check_block_pair<uint32_t>(
        "sad",
        [](ConstPlaneView a, ConstPlaneView b, BitDepth) {
            return sad(a, b);
        },
        [&](ConstPlaneView a, ConstPlaneView b, BitDepth) {
            return table.sad(a, b);
        },
        rng
    );
}

inline void check_sse(KernelTable const& table, std::mt19937& rng) {
    check_block_pair<int64_t>(
        "sse",
        [](ConstPlaneView a, ConstPlaneView b, BitDepth) {
            return sse(a, b);
        },
        [&](ConstPlaneView a, ConstPlaneView b, BitDepth) {
            return table.sse(a, b);
        },
        rng
    );
}

struct VarianceValues {
    uint32_t variance = 0;
    uint32_t sse = 0;

    friend bool operator==(VarianceValues, VarianceValues) = default;
};

inline void check_variance(KernelTable const& table, std::mt19937& rng) {
    check_block_pair<VarianceValues>(
        "variance",
        [](ConstPlaneView a, ConstPlaneView b, BitDepth depth) {
            VarianceResult const r = variance(a, b, depth);
            return VarianceValues{.variance = r.variance, .sse = r.sse};
        },
        [&](ConstPlaneView a, ConstPlaneView b, BitDepth depth) {
            VarianceResult const r = table.variance(a, b, depth);
            return VarianceValues{.variance = r.variance, .sse = r.sse};
        },
        rng
    );
}

// The residual of every block shape, with and without its SSE: the residual block and the SSE
// against the scalar kernels, and nothing written outside the view.
inline void check_compute_residual_kind(
    char const* name,
    bool with_sse,
    KernelTable const& table,
    std::mt19937& rng
) {
    auto const check_block = [&](BlockCase const& c) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Guarded<Sample> const a(c.width, c.height, c.pad, flush, 0x5A5A);
            Guarded<Sample> const b(c.width, c.height, c.pad + 1, flush, 0x5A5A);
            fill(a, c.fill, 0, max_sample(c.depth), rng);
            fill(b, c.fill == Fill::Max ? Fill::Zero : c.fill, 0, max_sample(c.depth), rng);
            Guarded<Residual> const want(c.width, c.height, c.pad + 2, flush, 0);
            int64_t const want_sse = with_sse
                                         ? compute_residual_sse(a.cview(), b.cview(), want.view())
                                         : (compute_residual(a.cview(), b.cview(), want.view()), 0);
            for (Residual const guard : guard_values<Residual>) {
                Guarded<Sample> const
                    x(c.width, c.height, c.pad, flush, static_cast<Sample>(guard));
                Guarded<Sample> const
                    y(c.width, c.height, c.pad + 1, flush, static_cast<Sample>(guard));
                x.copy_from(a);
                y.copy_from(b);
                Guarded<Residual> const got(c.width, c.height, c.pad + 2, flush, guard);
                int64_t got_sse = 0;
                if (with_sse) {
                    got_sse = table.compute_residual_sse(x.cview(), y.cview(), got.view());
                } else {
                    table.compute_residual(x.cview(), y.cview(), got.view());
                }
                bool const ok = got.same_samples(want) && got.intact() && got_sse == want_sse;
                CHECK(ok);
                if (!ok) {
                    report(name, c);
                }
            }
        }
    };
    for_each_block(max_distortion_side, rng, check_block);
    for_each_block_of_4s(rng, check_block);
}

inline void check_compute_residual(KernelTable const& table, std::mt19937& rng) {
    check_compute_residual_kind("compute_residual", false, table, rng);
}

inline void check_compute_residual_sse(KernelTable const& table, std::mt19937& rng) {
    check_compute_residual_kind("compute_residual_sse", true, table, rng);
}

// Residuals of the whole int16 range, so that -32768 is counted as 32768.
inline void check_residual_abs_sum(KernelTable const& table, std::mt19937& rng) {
    auto const check_block = [&](BlockCase const& c) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            for (int const low : {-max_sample(c.depth), -32767, -32768}) {
                Guarded<Residual> const r(c.width, c.height, c.pad, flush, 0x5A5A);
                fill(r, c.fill, low, std::min(-low, 32767), rng);
                uint32_t const want = residual_abs_sum(r.cview());
                bool const ok = table.residual_abs_sum(r.cview()) == want;
                CHECK(ok);
                if (!ok) {
                    report("residual_abs_sum", c);
                }
            }
        }
    };
    for_each_block(max_distortion_side, rng, check_block);
    for_each_block_of_4s(rng, check_block);
}

// Every grid shape: widths 8 to 128 in cells of 8, heights in cells of 4 or 8 rows.
inline void check_sad_grid(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> fill_index(0, static_cast<int>(every_fill.size()) - 1);
    for (BitDepth const depth : sample_depths) {
        for (int const rows : {4, 8}) {
            for (int width = sad_grid_cell_width; width <= sad_grid_max_side;
                 width += sad_grid_cell_width) {
                for (int height = rows; height <= sad_grid_max_side / (8 / rows); height += rows) {
                    BlockCase const c{
                        .width = width,
                        .height = height,
                        .depth = depth,
                        .fill = every_fill[static_cast<size_t>(fill_index(rng))],
                        .pad = height % 3,
                    };
                    int const cells = (width / sad_grid_cell_width) * (height / rows);
                    Flush const flush = (height / rows) % 2 == 0 ? Flush::End : Flush::Start;
                    Guarded<Sample> const a(width, height, c.pad, flush, 0x5A5A);
                    Guarded<Sample> const b(width, height, c.pad, flush, 0x5A5A);
                    fill(a, c.fill, 0, max_sample(depth), rng);
                    fill(b, c.fill == Fill::Max ? Fill::Zero : c.fill, 0, max_sample(depth), rng);
                    Guarded<uint32_t> const want(cells, 1, 0, flush, 0);
                    sad_grid(
                        a.cview(),
                        b.cview(),
                        rows,
                        std::span(want.view().data, static_cast<size_t>(cells))
                    );
                    for (uint32_t const guard : guard_values<uint32_t>) {
                        Guarded<Sample> const
                            x(width, height, c.pad, flush, static_cast<Sample>(guard));
                        Guarded<Sample> const
                            y(width, height, c.pad, flush, static_cast<Sample>(guard));
                        x.copy_from(a);
                        y.copy_from(b);
                        Guarded<uint32_t> const got(cells, 1, 0, flush, guard);
                        table.sad_grid(
                            x.cview(),
                            y.cview(),
                            rows,
                            std::span(got.view().data, static_cast<size_t>(cells))
                        );
                        bool const ok = got.same_samples(want) && got.intact();
                        CHECK(ok);
                        if (!ok) {
                            report("sad_grid", c);
                        }
                    }
                }
            }
        }
    }
}

// Every position count, the widths that end inside an AVX2 pair or an AVX-512 register, and
// maximum samples (an 8-row cell of 12-bit extremes is 32760 per lane, just inside int16).
inline void check_sad_grid_row(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> fill_index(0, static_cast<int>(every_fill.size()) - 1);
    auto const check = [&](int width,
                           int height,
                           int rows,
                           int positions,
                           BitDepth depth,
                           Fill fill_a,
                           Fill fill_b,
                           int pad,
                           Flush flush) {
        BlockCase const c{
            .width = width,
            .height = height,
            .depth = depth,
            .fill = fill_a,
            .pad = pad,
        };
        int const cells = (width / sad_grid_cell_width) * (height / rows);
        int const ref_width = width + positions - 1;
        int const out_count = positions * cells;
        Guarded<Sample> const a(width, height, pad, flush, 0x5A5A);
        Guarded<Sample> const b(ref_width, height, pad, flush, 0x5A5A);
        fill(a, fill_a, 0, max_sample(depth), rng);
        fill(b, fill_b, 0, max_sample(depth), rng);
        Guarded<uint32_t> const want(out_count, 1, 0, flush, 0);
        sad_grid_row(
            a.cview(),
            b.cview(),
            rows,
            positions,
            std::span(want.view().data, static_cast<size_t>(out_count))
        );
        for (uint32_t const guard : guard_values<uint32_t>) {
            Guarded<Sample> const x(width, height, pad, flush, static_cast<Sample>(guard));
            Guarded<Sample> const y(ref_width, height, pad, flush, static_cast<Sample>(guard));
            x.copy_from(a);
            y.copy_from(b);
            Guarded<uint32_t> const got(out_count, 1, 0, flush, guard);
            table.sad_grid_row(
                x.cview(),
                y.cview(),
                rows,
                positions,
                std::span(got.view().data, static_cast<size_t>(out_count))
            );
            bool const same = got.same_samples(want) && got.intact() && x.intact() && y.intact();
            CHECK(same);
            if (!same) {
                std::println(
                    stderr,
                    "  sad_grid_row: {}x{} rows {} positions {} {} bits fill {} pad {}",
                    width,
                    height,
                    rows,
                    positions,
                    bit_count(depth),
                    static_cast<int>(fill_a),
                    pad
                );
                report("sad_grid_row", c);
            }
        }
    };
    for (BitDepth const depth : sample_depths) {
        for (int const rows : {4, 8}) {
            int const max_height = sad_grid_max_side / (8 / rows);
            for (int positions = 1; positions <= sad_grid_row_max_positions; ++positions) {
                for (int width = sad_grid_cell_width; width <= sad_grid_max_side;
                     width += sad_grid_cell_width) {
                    // Every cell row on the narrow shapes; every fourth on the wide ones, which
                    // is where a missed tail would already have shown at the short heights.
                    int const step = width >= 64 ? rows * 4 : rows;
                    for (int height = rows; height <= max_height; height += step) {
                        Fill const fill = every_fill[static_cast<size_t>(fill_index(rng))];
                        Flush const flush = (height / rows) % 2 == 0 ? Flush::End : Flush::Start;
                        check(
                            width,
                            height,
                            rows,
                            positions,
                            depth,
                            fill,
                            fill == Fill::Max ? Fill::Zero : fill,
                            height % 3,
                            flush
                        );
                    }
                }
            }
            // Maximum samples, flush against both pages, including a one-cell and a tail width.
            for (Flush const flush : {Flush::End, Flush::Start}) {
                check(8, rows, rows, 8, depth, Fill::Max, Fill::Zero, 0, flush);
                check(8, max_height, rows, 1, depth, Fill::Zero, Fill::Max, 0, flush);
                check(24, rows, rows, 5, depth, Fill::Max, Fill::Zero, 0, flush);
                check(40, rows, rows, 8, depth, Fill::Extremes, Fill::Extremes, 0, flush);
                check(
                    64,
                    std::min(64, max_height),
                    rows,
                    8,
                    depth,
                    Fill::Max,
                    Fill::Zero,
                    0,
                    flush
                );
                check(128, rows, rows, 8, depth, Fill::Zero, Fill::Max, 0, flush);
            }
        }
    }
}

inline void check_downsample_2x2(KernelTable const& table, std::mt19937& rng) {
    for_each_block(128, rng, [&](BlockCase const& c) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            // A source of odd width or height has a last column or row no output reads.
            int const extra = c.pad % 2;
            Guarded<Sample> const
                src((2 * c.width) + extra, (2 * c.height) + extra, c.pad, flush, 0x5A5A);
            fill(src, c.fill, 0, max_sample(c.depth), rng);
            Guarded<Sample> const want(c.width, c.height, c.pad, flush, 0);
            downsample_2x2(src.cview(), want.view());
            for (Sample const guard : guard_values<Sample>) {
                Guarded<Sample> const
                    in((2 * c.width) + extra, (2 * c.height) + extra, c.pad, flush, guard);
                in.copy_from(src);
                Guarded<Sample> const got(c.width, c.height, c.pad, flush, guard);
                table.downsample_2x2(in.cview(), got.view());
                bool const ok = got.same_samples(want) && got.intact();
                CHECK(ok);
                if (!ok) {
                    report("downsample_2x2", c);
                }
            }
        }
    });
}

// Residuals of every depth, and of the whole int16 range: the first pass wraps as the scalar
// one does.
inline void check_hadamard_8x8(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (int trial = 0; trial < 400; ++trial) {
        int const limit =
            trial % 4 == 3 ? 32767 : max_sample(sample_depths[static_cast<size_t>(trial % 3)]);
        BlockCase const c{
            .width = 8,
            .height = 8,
            .depth = BitDepth::Ten,
            .fill = every_fill[static_cast<size_t>(trial) % every_fill.size()],
            .pad = pad(rng),
        };
        Flush const flush = trial % 2 == 0 ? Flush::End : Flush::Start;
        Guarded<Residual> const diff(8, 8, c.pad, flush, 0x5A5A);
        fill(diff, c.fill, -limit, limit, rng);
        Guarded<Coeff> const want(64, 1, 0, flush, 0);
        hadamard_8x8(diff.cview(), std::span(want.view().data, 64));
        for (Coeff const guard : guard_values<Coeff>) {
            Guarded<Residual> const in(8, 8, c.pad, flush, static_cast<Residual>(guard));
            in.copy_from(diff);
            Guarded<Coeff> const got(64, 1, 0, flush, guard);
            table.hadamard_8x8(in.cview(), std::span(got.view().data, 64));
            bool const ok = got.same_samples(want) && got.intact();
            CHECK(ok);
            if (!ok) {
                report("hadamard_8x8", c);
            }
        }
    }
}

// Every length up to that of a 32x32 transform, with values a SATD sum holds.
inline void check_satd(KernelTable const& table, std::mt19937& rng) {
    for (int length = 0; length <= 1024 + 9; ++length) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            Fill const how = every_fill[static_cast<size_t>(length) % every_fill.size()];
            Guarded<Coeff> const coeff(length, 1, 0, flush, 0x5A5A5A5A);
            fill(coeff, how, -0x100000, 0x100000, rng);
            std::span<Coeff const> const values(coeff.view().data, static_cast<size_t>(length));
            bool const ok = table.satd(values) == satd(values);
            CHECK(ok);
            if (!ok) {
                std::println(stderr, "  satd: length {}", length);
            }
        }
    }
}

// Blocks of whole 8x8 tiles: every shape the search takes and the largest, residuals of every
// depth and of the whole int16 range (the first pass wraps as the scalar one does).
inline void check_hadamard_satd(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    int trial = 0;
    for (int width = 0; width <= max_hadamard_satd_side; width += 8) {
        for (int const height : {0, 8, 16, 24, 64, 256}) {
            for (int const limit : {int{max_sample(BitDepth::Ten)}, 32767}) {
                Fill const how = every_fill[static_cast<size_t>(trial) % every_fill.size()];
                Flush const flush = trial % 2 == 0 ? Flush::End : Flush::Start;
                ++trial;
                int const stride_pad = pad(rng);
                Guarded<Residual> const diff(width, height, stride_pad, flush, 0x5A5A);
                fill(diff, how, -limit, limit, rng);
                int64_t const want = hadamard_satd(diff.cview());
                for (Residual const guard : guard_values<Residual>) {
                    Guarded<Residual> const in(width, height, stride_pad, flush, guard);
                    in.copy_from(diff);
                    bool const ok = table.hadamard_satd(in.cview()) == want;
                    CHECK(ok);
                    if (!ok) {
                        std::println(
                            stderr,
                            "  hadamard_satd: {}x{}, limit {}, fill {}, pad {}",
                            width,
                            height,
                            limit,
                            static_cast<int>(how),
                            stride_pad
                        );
                    }
                }
            }
        }
    }
}

inline void check_min_dc_v_h_satd(KernelTable const& table, std::mt19937& rng) {
    for (int const width : {8, 16}) {
        for (int const height : {8, 16}) {
            for (BitDepth const depth : sample_depths) {
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    for (Fill const how : every_fill) {
                        Guarded<Sample> const src(width, height, 7, flush, 0x5555);
                        Guarded<Sample> const top(width, 1, 0, flush, 0x5555);
                        Guarded<Sample> const side(height, 1, 0, flush, 0x5555);
                        Sample const limit = max_sample(depth);
                        fill(src, how, 0, limit, rng);
                        fill(top, Fill::Random, 0, limit, rng);
                        fill(side, Fill::Extremes, 0, limit, rng);
                        auto const above = top.cview().row(0);
                        auto const left = side.cview().row(0);
                        Sample const dc = how == Fill::Max ? Sample{0} : limit;
                        uint32_t const want = min_dc_v_h_satd(src.cview(), dc, above, left);
                        for (Sample const guard : guard_values<Sample>) {
                            Guarded<Sample> const in(width, height, 7, flush, guard);
                            in.copy_from(src);
                            CHECK(table.min_dc_v_h_satd(in.cview(), dc, above, left) == want);
                        }
                    }
                }
            }
        }
    }
}

} // namespace nyav2::test
