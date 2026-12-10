#pragma once

#include "Common/sample.hpp"
#include "Filter/cdef_block.hpp"
#include "Kernel/inter_variants.hpp"
#include "Kernel/kernel_table.hpp"
#include "Kernel/variant_check.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <utility>

// Variant tests of the in-loop filters, restoration and CCSO, the GDF and the deblocking
// filter: every size, bit depth and filter kind the kernel takes, random and extreme inputs,
// with guarded buffers (variant_check.hpp).

namespace nyav2::test {

// A sample for `fill`'s patterns, at (x, y) of the block that starts at the origin.
inline int pattern_sample(Fill how, int x, int y, int max, std::mt19937& rng) {
    std::uniform_int_distribution<int> value(0, max);
    switch (how) {
    case Fill::Random:
        return value(rng);
    case Fill::Zero:
        return 0;
    case Fill::Max:
        return max;
    case Fill::Extremes:
        return (rng() & 1U) != 0 ? max : 0;
    case Fill::Alternate:
        return (x + y) % 2 != 0 ? max : 0;
    }
    return 0;
}

inline void check_cdef_find_dir(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : every_depth) {
        for (int round = 0; round < 60; ++round) {
            Fill const how = every_fill[static_cast<size_t>(round) % every_fill.size()];
            for (Flush const flush : {Flush::End, Flush::Start}) {
                int const stride_pad = pad(rng);
                Guarded<Sample> const src(8, 8, stride_pad, flush, 0x5A5A);
                // Blocks of one level, of one gradient and noise, as well as the fills.
                int const level = static_cast<int>(rng() % (max_sample(depth) + 1U));
                int const spread =
                    static_cast<int>(1U << (rng() % static_cast<unsigned>(bit_count(depth) + 1)));
                for (int y = 0; y < 8; ++y) {
                    for (int x = 0; x < 8; ++x) {
                        int v = pattern_sample(how, x, y, max_sample(depth), rng);
                        if (round % 3 == 0) {
                            v = std::min<int>(
                                max_sample(depth),
                                level + static_cast<int>(rng() % static_cast<unsigned>(spread))
                            );
                        }
                        src.at(x, y) = static_cast<Sample>(v);
                    }
                }
                CdefDirection const want = cdef_find_dir(src.cview(), depth);
                for (Sample const guard : guard_values<Sample>) {
                    Guarded<Sample> const in(8, 8, stride_pad, flush, guard);
                    in.copy_from(src);
                    CdefDirection const got = table.cdef_find_dir(in.cview(), depth);
                    CHECK(got == want);
                    if (!(got == want)) {
                        std::println(
                            stderr,
                            "  cdef_find_dir: {} bits, round {}: dir {} var {}, want dir {} var {}",
                            bit_count(depth),
                            round,
                            got.dir,
                            got.var,
                            want.dir,
                            want.var
                        );
                    }
                }
            }
        }
    }
}

// A padded CDEF input buffer around a block of `width` x `height`: two rows above and below
// it and eight columns left and right (`cdef_bstride` wide), the block's origin at
// (`cdef_hborder`, `cdef_vborder`). The window a kernel may read is the block with two
// samples around it; the rest of the buffer holds `guard`.
struct CdefInput {
    CdefInput(int width, int height, Flush flush, Sample guard)
        : buffer(cdef_bstride, height + (2 * cdef_vborder), 0, flush, guard)
        , width_(width)
        , height_(height) {}

    [[nodiscard]] ConstPlaneView block() const {
        return {
            &buffer.at(cdef_hborder, cdef_vborder),
            cdef_bstride,
            width_,
            height_,
        };
    }

    // Copies the window of `other`, and fills the rest with the guard value.
    void copy_window(CdefInput const& other) const {
        for (int y = -2; y < height_ + 2; ++y) {
            for (int x = -2; x < width_ + 2; ++x) {
                buffer.at(cdef_hborder + x, cdef_vborder + y) =
                    other.buffer.at(cdef_hborder + x, cdef_vborder + y);
            }
        }
    }

    Guarded<Sample> buffer;

  private:
    int width_;
    int height_;
};

// Fills the window of `in`. A border sample is CDEF_VERY_LARGE for the sides `edges` names
// (bit 0: left, 1: right, 2: top, 3: bottom), as outside the frame.
inline void fill_cdef_window(
    CdefInput const& in,
    Fill how,
    BitDepth depth,
    unsigned edges,
    std::mt19937& rng
) {
    ConstPlaneView const block = in.block();
    int const max = max_sample(depth);
    int const level = static_cast<int>(rng() % (static_cast<unsigned>(max) + 1U));
    int const spread =
        static_cast<int>(1U << (rng() % static_cast<unsigned>(bit_count(depth) + 1)));
    bool const near_level = how == Fill::Random && (rng() & 1U) != 0;
    for (int y = -2; y < block.height + 2; ++y) {
        for (int x = -2; x < block.width + 2; ++x) {
            int v = pattern_sample(how, x, y, max, rng);
            if (near_level) {
                v = std::min(max, level + static_cast<int>(rng() % static_cast<unsigned>(spread)));
            }
            bool const outside =
                ((edges & 1U) != 0 && x < 0) || ((edges & 2U) != 0 && x >= block.width)
                || ((edges & 4U) != 0 && y < 0) || ((edges & 8U) != 0 && y >= block.height);
            in.buffer.at(cdef_hborder + x, cdef_vborder + y) =
                outside ? cdef_very_large : static_cast<Sample>(v);
        }
    }
}

inline void check_cdef_filter_block(KernelTable const& table, std::mt19937& rng) {
    constexpr std::array<std::pair<int, int>, 4> sizes{{{4, 4}, {4, 8}, {8, 4}, {8, 8}}};
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> damping(0, 15);
    for (BitDepth const depth : every_depth) {
        auto const coeff_shift = static_cast<unsigned>(bit_count(depth) - 8);
        // The strengths AVM's own test uses (primary 0..19, secondary {0, 1, 2, 4}, shifted by
        // the coefficient shift), the extremes the precondition admits, and random ones.
        auto const strength = [&](bool primary) {
            switch (rng() % 6) {
            case 0:
                return 0;
            case 1:
                return cdef_max_strength;
            case 2:
                return 1;
            default:
                break;
            }
            if (primary) {
                return static_cast<int>((rng() % 20U) << coeff_shift);
            }
            return static_cast<int>(std::array{0U, 1U, 2U, 4U}[rng() % 4U] << coeff_shift);
        };
        for (auto const [width, height] : sizes) {
            for (int dir = 0; dir < 8; ++dir) {
                for (int round = 0; round < 12; ++round) {
                    int const pri = strength(true);
                    int const sec = strength(false);
                    CdefFilterKind const kind = round % 4 == 3
                                                    ? static_cast<CdefFilterKind>(rng() % 4U)
                                                    : cdef_filter_kind(pri, sec);
                    CdefFilterParams const params{
                        .pri_strength = pri,
                        .sec_strength = sec,
                        .dir = dir,
                        .pri_damping = damping(rng),
                        .sec_damping = damping(rng),
                        .depth = depth,
                    };
                    Fill const how = every_fill[static_cast<size_t>(round) % every_fill.size()];
                    unsigned const edges = round % 3 == 0 ? static_cast<unsigned>(rng() % 16U) : 0U;
                    int const dst_pad = pad(rng);
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        CdefInput const src(width, height, flush, 0);
                        fill_cdef_window(src, how, depth, edges, rng);
                        Guarded<Sample> const want(width, height, dst_pad, flush, 0);
                        cdef_filter_block(kind, want.view(), src.block(), params);
                        for (Sample const guard : guard_values<Sample>) {
                            CdefInput const in(width, height, flush, guard);
                            in.copy_window(src);
                            Guarded<Sample> const got(width, height, dst_pad, flush, guard);
                            table.cdef_filter_block(kind, got.view(), in.block(), params);
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  cdef_filter_block: kind {}, {}x{}, {} bits, dir {}, pri {} "
                                    "sec {}, damping {} {}, fill {}, edges {}",
                                    static_cast<int>(kind),
                                    width,
                                    height,
                                    bit_count(depth),
                                    dir,
                                    pri,
                                    sec,
                                    params.pri_damping,
                                    params.sec_damping,
                                    static_cast<int>(how),
                                    edges
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace nyav2::test
