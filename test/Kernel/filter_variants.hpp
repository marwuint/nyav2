#pragma once

#include "Common/sample.hpp"
#include "Filter/ccso_block.hpp"
#include "Filter/cdef_block.hpp"
#include "Filter/cdef_search.hpp"
#include "Filter/deblock_kernels.hpp"
#include "Filter/gdf_block.hpp"
#include "Filter/restoration_kernels.hpp"
#include "Filter/temporal_kernels.hpp"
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
#include <span>
#include <utility>
#include <vector>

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

// A block of `width` x `height` samples in a buffer that holds `reach_rows` rows and
// `reach_cols` columns around it, and nothing else but the stride's padding.
struct PaddedBlock {
    PaddedBlock(int width, int height, NonsepReach reach, int pad, Flush flush, Sample guard)
        : buffer(width + (2 * reach.cols), height + (2 * reach.rows), pad, flush, guard)
        , reach_(reach)
        , width_(width)
        , height_(height) {}

    [[nodiscard]] ConstPlaneView block() const {
        return {&buffer.at(reach_.cols, reach_.rows), buffer.view().stride, width_, height_};
    }

    // Fills the window, including the border, as `fill` does.
    void fill_window(Fill how, BitDepth depth, std::mt19937& rng) const {
        for (int y = 0; y < buffer.view().height; ++y) {
            for (int x = 0; x < buffer.view().width; ++x) {
                buffer.at(x, y) =
                    static_cast<Sample>(pattern_sample(how, x, y, max_sample(depth), rng));
            }
        }
    }

    Guarded<Sample> buffer;

  private:
    NonsepReach reach_;
    int width_;
    int height_;
};

// A filter for every coefficient position a config of the restoration kernels uses.
inline std::vector<int16_t> random_nonsep_filter(Fill how, std::mt19937& rng) {
    std::vector<int16_t> filter(20);
    std::uniform_int_distribution<int> value(-128, 127);
    for (int16_t& c : filter) {
        switch (how) {
        case Fill::Zero:
            c = 0;
            break;
        case Fill::Max:
            c = 2000;
            break;
        case Fill::Extremes:
            c = static_cast<int16_t>((rng() & 1U) != 0 ? 2000 : -2000);
            break;
        default:
            c = static_cast<int16_t>(value(rng));
            break;
        }
    }
    return filter;
}

// Taps no AVM filter has: three taps of one position, a tap at the centre of a filter that
// subtracts it, and mirror taps that are not neighbours in the list.
inline NonsepFilterConfig odd_nonsep_config(bool subtract_center, bool with_second) {
    static constexpr auto taps = std::to_array<NonsepTap>({
        {0, 1, 0},
        {1, 0, 1},
        {-1, 0, 1},
        {0, 0, 1},
        {2, 1, 2},
        {0, -1, 0},
        {-2, 2, 3},
        {0, 0, 4},
        {1, 1, 5},
    });
    static constexpr auto taps2 = std::to_array<NonsepTap>({
        {1, 0, 6},
        {-1, 0, 6},
        {0, 2, 7},
        {1, -1, 8},
    });
    return {
        .prec_bits = 5,
        .taps = taps,
        .taps2 = with_second ? std::span<NonsepTap const>(taps2) : std::span<NonsepTap const>(),
        .subtract_center = subtract_center,
    };
}

inline std::vector<NonsepFilterConfig> nonsep_configs(bool dual) {
    std::vector<NonsepFilterConfig> configs;
    for (bool const is_uv : {false, true}) {
        for (bool const centre : {false, true}) {
            NonsepFilterConfig const config =
                centre ? wienerns_filter_config_with_center(is_uv) : wienerns_filter_config(is_uv);
            if (config.taps2.empty() != dual) {
                configs.push_back(config);
            }
        }
    }
    if (!dual) {
        configs.push_back(pc_wiener_filter_config());
    }
    configs.push_back(odd_nonsep_config(false, dual));
    configs.push_back(odd_nonsep_config(true, dual));
    return configs;
}

inline void report_nonsep(
    char const* name,
    NonsepFilterConfig const& config,
    int w,
    int h,
    Fill how,
    BitDepth depth
) {
    std::println(
        stderr,
        "  {}: {}x{}, {} taps, {} second, subtract {}, {} bits, fill {}",
        name,
        w,
        h,
        config.taps.size(),
        config.taps2.size(),
        config.subtract_center,
        bit_count(depth),
        static_cast<int>(how)
    );
}

// `convolve_nonsep` or `convolve_nonsep_dual` on every block size from 1x1 to 8x8.
template<bool Dual>
void check_nonsep(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (NonsepFilterConfig const& config : nonsep_configs(Dual)) {
        NonsepReach reach = nonsep_reach(config.taps);
        if (Dual) {
            NonsepReach const second = nonsep_reach(config.taps2);
            reach.rows = std::max(reach.rows, second.rows);
            reach.cols = std::max(reach.cols, second.cols);
        }
        for (BitDepth const depth : every_depth) {
            for (int h = 1; h <= 8; ++h) {
                for (int w = 1; w <= 8; ++w) {
                    Fill const how = every_fill[static_cast<size_t>(rng() % every_fill.size())];
                    std::vector<int16_t> const filter = random_nonsep_filter(how, rng);
                    int const block_pad = pad(rng);
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        PaddedBlock const src(w, h, reach, block_pad, flush, 0);
                        PaddedBlock const src2(w, h, reach, block_pad, flush, 0);
                        src.fill_window(how, depth, rng);
                        src2.fill_window(how, depth, rng);
                        Guarded<Sample> const want(w, h, block_pad, flush, 0);
                        if constexpr (Dual) {
                            convolve_nonsep_dual(
                                want.view(),
                                src.block(),
                                src2.block(),
                                config,
                                filter,
                                depth
                            );
                        } else {
                            convolve_nonsep(want.view(), src.block(), config, filter, depth);
                        }
                        for (Sample const guard : guard_values<Sample>) {
                            PaddedBlock const in(w, h, reach, block_pad, flush, guard);
                            PaddedBlock const in2(w, h, reach, block_pad, flush, guard);
                            in.buffer.copy_from(src.buffer);
                            in2.buffer.copy_from(src2.buffer);
                            Guarded<Sample> const got(w, h, block_pad, flush, guard);
                            if constexpr (Dual) {
                                table.convolve_nonsep_dual(
                                    got.view(),
                                    in.block(),
                                    in2.block(),
                                    config,
                                    filter,
                                    depth
                                );
                            } else {
                                table
                                    .convolve_nonsep(got.view(), in.block(), config, filter, depth);
                            }
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                report_nonsep(
                                    Dual ? "convolve_nonsep_dual" : "convolve_nonsep",
                                    config,
                                    w,
                                    h,
                                    how,
                                    depth
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_convolve_nonsep(KernelTable const& table, std::mt19937& rng) {
    check_nonsep<false>(table, rng);
}

inline void check_convolve_nonsep_dual(KernelTable const& table, std::mt19937& rng) {
    check_nonsep<true>(table, rng);
}

inline void check_pc_wiener_filter(KernelTable const& table, std::mt19937& rng) {
    NonsepReach const reach = nonsep_reach(pc_wiener_filter_config().taps);
    std::uniform_int_distribution<int> pad(0, 9);
    constexpr std::array<int, 6> widths{4, 8, 12, 16, 36, 64};
    constexpr std::array<int, 4> heights{4, 8, 12, 20};
    for (BitDepth const depth : every_depth) {
        for (int const w : widths) {
            for (int const h : heights) {
                for (int set_index = 0; set_index < pc_wiener_filter_sets; ++set_index) {
                    Fill const how = every_fill[static_cast<size_t>(rng() % every_fill.size())];
                    int const block_pad = pad(rng);
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        PaddedBlock const src(w, h, reach, block_pad, flush, 0);
                        src.fill_window(how, depth, rng);
                        Guarded<uint8_t> const classes(w / 4, h / 4, block_pad, flush, 0);
                        for (size_t i = 0; i < classes.size(); ++i) {
                            classes[i] = static_cast<uint8_t>(rng() % pc_wiener_lut_classes);
                        }
                        Guarded<Sample> const want(w, h, block_pad, flush, 0);
                        pc_wiener_filter(
                            want.view(),
                            src.block(),
                            classes.cview(),
                            set_index,
                            depth
                        );
                        for (Sample const guard : guard_values<Sample>) {
                            PaddedBlock const in(w, h, reach, block_pad, flush, guard);
                            in.buffer.copy_from(src.buffer);
                            Guarded<Sample> const got(w, h, block_pad, flush, guard);
                            table.pc_wiener_filter(
                                got.view(),
                                in.block(),
                                classes.cview(),
                                set_index,
                                depth
                            );
                            bool const ok = got.same_samples(want) && got.intact();
                            CHECK(ok);
                            if (!ok) {
                                std::println(
                                    stderr,
                                    "  pc_wiener_filter: {}x{}, set {}, {} bits, fill {}",
                                    w,
                                    h,
                                    set_index,
                                    bit_count(depth),
                                    static_cast<int>(how)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

inline void check_pc_wiener_classify(KernelTable const& table, std::mt19937& rng) {
    constexpr NonsepReach reach{.rows = pc_wiener_border, .cols = pc_wiener_border};
    std::uniform_int_distribution<int> pad(0, 9);
    std::uniform_int_distribution<int> qstep(1, 65536);
    for (BitDepth const depth : every_depth) {
        for (int w = 4; w <= pc_wiener_max_width; w += 4) {
            for (int const h : {4, 8, 12, 16, 28}) {
                Fill const how = every_fill[static_cast<size_t>(rng() % every_fill.size())];
                PcWienerQvalLut const lut = make_pc_wiener_qval_lut(qstep(rng), depth);
                int const block_pad = pad(rng);
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    PaddedBlock const src(w, h, reach, block_pad, flush, 0);
                    src.fill_window(how, depth, rng);
                    // Smooth images with a few steps as well as the fills: the classes are
                    // decided by the gradients, which noise saturates.
                    if (rng() % 3 == 0) {
                        int const step = 1 + static_cast<int>(rng() % 64U);
                        for (int y = 0; y < src.buffer.view().height; ++y) {
                            for (int x = 0; x < src.buffer.view().width; ++x) {
                                int const v = std::min(
                                    static_cast<int>(max_sample(depth)),
                                    (((x / 3) + (y / 5)) * step) + static_cast<int>(rng() % 3U)
                                );
                                src.buffer.at(x, y) = static_cast<Sample>(v);
                            }
                        }
                    }
                    Guarded<uint8_t> const tskip(w / 4, h / 4, block_pad, flush, 0);
                    for (size_t i = 0; i < tskip.size(); ++i) {
                        tskip[i] = static_cast<uint8_t>(rng() % 2U);
                    }
                    Guarded<uint8_t> const want(w / 4, h / 4, block_pad, flush, 0);
                    pc_wiener_classify(want.view(), src.block(), tskip.cview(), lut, depth);
                    for (uint8_t const guard : guard_values<uint8_t>) {
                        PaddedBlock const in(w, h, reach, block_pad, flush, guard);
                        in.buffer.copy_from(src.buffer);
                        Guarded<uint8_t> const got(w / 4, h / 4, block_pad, flush, guard);
                        table.pc_wiener_classify(got.view(), in.block(), tskip.cview(), lut, depth);
                        bool const ok = got.same_samples(want) && got.intact();
                        CHECK(ok);
                        if (!ok) {
                            std::println(
                                stderr,
                                "  pc_wiener_classify: {}x{}, {} bits, fill {}",
                                w,
                                h,
                                bit_count(depth),
                                static_cast<int>(how)
                            );
                        }
                    }
                }
            }
        }
    }
}

inline void check_filter_add(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : every_depth) {
        for (int h = 1; h <= filter_block_max_side; ++h) {
            for (int w = 1; w <= filter_block_max_side; ++w) {
                Fill const how = every_fill[static_cast<size_t>(rng() % every_fill.size())];
                Fill const moved_how = every_fill[static_cast<size_t>(rng() % every_fill.size())];
                int const block_weight = static_cast<int>(rng() % 3U);
                // Strengths of the filter at this depth: 0 to 6, and twice the depth less 8.
                int const strength =
                    (rng() % 4U) == 0 ? static_cast<int>(rng() % (filter_max_strength + 1U))
                                      : static_cast<int>(rng() % 7U) + (2 * (bit_count(depth) - 8));
                int const block_pad = pad(rng);
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    Guarded<Sample> const centre(w, h, block_pad, flush, 0);
                    Guarded<Sample> const moved(w, h, block_pad, flush, 0);
                    fill(centre, how, 0, max_sample(depth), rng);
                    fill(moved, moved_how, 0, max_sample(depth), rng);
                    // A moved block near the centre as well: the weights depend on the error.
                    if (rng() % 2 == 0) {
                        for (size_t i = 0; i < moved.size(); ++i) {
                            int const noise = static_cast<int>(rng() % 9U) - 4;
                            moved[i] = static_cast<Sample>(
                                std::clamp<int>(centre[i] + noise, 0, max_sample(depth))
                            );
                        }
                    }
                    Guarded<uint16_t> const count(w, h, block_pad, flush, 0);
                    Guarded<uint32_t> const total(w, h, block_pad, flush, 0);
                    for (size_t i = 0; i < count.size(); ++i) {
                        count[i] = static_cast<uint16_t>(
                            rng() % 3U == 0 ? 0xFFF0U + (rng() % 16U) : rng() % 256U
                        );
                        total[i] = rng() % 5U == 0
                                       ? 0xFFFFFFF0U + static_cast<uint32_t>(rng() % 16U)
                                       : static_cast<uint32_t>(rng() % 1000000U);
                    }
                    Guarded<uint16_t> const want_count(w, h, block_pad, flush, 0);
                    Guarded<uint32_t> const want_total(w, h, block_pad, flush, 0);
                    want_count.copy_from(count);
                    want_total.copy_from(total);
                    filter_add(
                        centre.cview(),
                        moved.cview(),
                        want_count.view(),
                        want_total.view(),
                        block_weight,
                        strength
                    );
                    for (uint16_t const guard : guard_values<uint16_t>) {
                        Guarded<Sample> const in_centre(w, h, block_pad, flush, guard);
                        Guarded<Sample> const in_moved(w, h, block_pad, flush, guard);
                        in_centre.copy_from(centre);
                        in_moved.copy_from(moved);
                        Guarded<uint16_t> const got_count(w, h, block_pad, flush, guard);
                        Guarded<uint32_t> const got_total(w, h, block_pad, flush, guard);
                        got_count.copy_from(count);
                        got_total.copy_from(total);
                        table.filter_add(
                            in_centre.cview(),
                            in_moved.cview(),
                            got_count.view(),
                            got_total.view(),
                            block_weight,
                            strength
                        );
                        bool const ok = got_count.same_samples(want_count)
                                        && got_total.same_samples(want_total) && got_count.intact()
                                        && got_total.intact();
                        CHECK(ok);
                        if (!ok) {
                            std::println(
                                stderr,
                                "  filter_add: {}x{}, {} bits, weight {}, strength {}, fill {} {}",
                                w,
                                h,
                                bit_count(depth),
                                block_weight,
                                strength,
                                static_cast<int>(how),
                                static_cast<int>(moved_how)
                            );
                        }
                    }
                }
            }
        }
    }
}

inline void check_filter_finish(KernelTable const& table, std::mt19937& rng) {
    auto const below = [&](uint32_t n) {
        return static_cast<uint32_t>(rng() % n);
    };
    std::uniform_int_distribution<int> pad(0, 9);
    for (int const w : {1, 2, 5, 7, 8, 9, 15, 16, 17, 24, 33, 64}) {
        for (int const h : {1, 2, 3, 16}) {
            for (int round = 0; round < 6; ++round) {
                int const block_pad = pad(rng);
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    Guarded<uint16_t> const count(w, h, block_pad, flush, 1);
                    Guarded<uint32_t> const total(w, h, block_pad, flush, 0);
                    for (size_t i = 0; i < count.size(); ++i) {
                        auto const n = static_cast<uint32_t>(1 + (rng() % 255U));
                        uint32_t const value = round == 0 ? 255U : n;
                        count[i] = static_cast<uint16_t>(round == 1 ? 1U : value);
                        // The most a total can hold: the count times the largest sample.
                        uint32_t const most = static_cast<uint32_t>(count[i]) * 4095U;
                        uint32_t t = below(most + 1U);
                        if (round >= 3) {
                            // A weighted mean of samples, near a rounding boundary.
                            t = (static_cast<uint32_t>(count[i]) * below(4096U))
                                + below(count[i] + 1U);
                            t = std::min(t, most);
                        }
                        total[i] = round == 2 ? most : t;
                    }
                    Guarded<Sample> const want(w, h, block_pad, flush, 0);
                    filter_finish(count.cview(), total.cview(), want.view());
                    for (Sample const guard : guard_values<Sample>) {
                        Guarded<uint16_t> const in_count(w, h, block_pad, flush, 1);
                        Guarded<uint32_t> const in_total(w, h, block_pad, flush, guard);
                        in_count.copy_from(count);
                        in_total.copy_from(total);
                        Guarded<Sample> const got(w, h, block_pad, flush, guard);
                        table.filter_finish(in_count.cview(), in_total.cview(), got.view());
                        bool const ok = got.same_samples(want) && got.intact();
                        CHECK(ok);
                        if (!ok) {
                            std::println(stderr, "  filter_finish: {}x{}, round {}", w, h, round);
                        }
                    }
                }
            }
        }
    }
}

// A bound drawn so that a filter's thresholds are off, tiny, small or anything.
inline int deblock_threshold(std::mt19937& rng) {
    switch (rng() % 4U) {
    case 0:
        return 0;
    case 1:
        return 1 + static_cast<int>(rng() % 16U);
    case 2:
        return 1 + static_cast<int>(rng() % 512U);
    default:
        return static_cast<int>(rng() % 65536U);
    }
}

// The texture of the samples of a window across an edge, `before` of them, then the rest: a
// line is one that makes the filter choice take every outcome: noise, a step at the edge, a
// ramp, or no structure at all.
struct DeblockTexture {
    int kind = 0;
    int before = 0;
    int level = 0;
    int amplitude = 0;
    int max = 0;
};

inline int deblock_window_sample(DeblockTexture const& texture, int across, std::mt19937& rng) {
    std::uniform_int_distribution<int> noise(-texture.amplitude, texture.amplitude);
    int value = 0;
    switch (texture.kind) {
    case 0:
        return std::uniform_int_distribution<int>(0, texture.max)(rng);
    case 1:
        value = texture.level + noise(rng);
        break;
    case 2:
        value = texture.level + (across >= texture.before ? texture.amplitude * 4 : 0) + noise(rng);
        break;
    default:
        value = texture.level + ((across - texture.before) * texture.amplitude) + (noise(rng) / 4);
        break;
    }
    return std::clamp(value, 0, texture.max);
}

// One row of 64-bit sums as the span a kernel takes.
template<typename T>
[[nodiscard]] std::span<T> row_span(Guarded<T> const& row) {
    return {&row.at(0, 0), row.size()};
}

inline void check_cdef_pair_totals(KernelTable const& table, std::mt19937& rng) {
    // Every number of chroma candidates, so that every length of the last partial register
    // occurs, with the buffers against the page on either side.
    for (int chroma_count = 1; chroma_count <= 64; ++chroma_count) {
        for (Flush const flush : {Flush::End, Flush::Start}) {
            int const luma_count = 1 + static_cast<int>(rng() % 64U);
            int const units = static_cast<int>(rng() % 12U);
            Guarded<uint64_t> const luma(units * luma_count, 1, 0, flush, 0);
            Guarded<uint64_t> const chroma(units * chroma_count, 1, 0, flush, 0);
            Guarded<uint64_t> const best(units, 1, 0, flush, 0);
            // Costs of every size the contract allows (below 2^62), and a `best` that is
            // sometimes above every sum, sometimes below, sometimes equal to one.
            auto const cost = [&] {
                return (uint64_t{rng()} << (rng() % 29U))
                       | (rng() % 4U == 0 ? uint64_t{1} << 60U : 0U);
            };
            for (size_t i = 0; i < luma.size(); ++i) {
                luma[i] = cost();
            }
            for (size_t i = 0; i < chroma.size(); ++i) {
                chroma[i] = cost();
            }
            for (size_t unit = 0; unit < best.size(); ++unit) {
                switch (rng() % 4U) {
                case 0:
                    best[unit] = uint64_t{1} << 62U;
                    break;
                case 1:
                    best[unit] = luma[unit * static_cast<size_t>(luma_count)]
                                 + chroma[unit * static_cast<size_t>(chroma_count)];
                    break;
                default:
                    best[unit] = 2 * cost();
                    break;
                }
            }
            Guarded<uint64_t> const want(luma_count * chroma_count, 1, 0, flush, 0);
            Guarded<uint64_t> const got(luma_count * chroma_count, 1, 0, flush, 0);
            for (size_t i = 0; i < want.size(); ++i) {
                want[i] = rng();
                got[i] = want[i];
            }
            auto const counts =
                std::pair(static_cast<size_t>(luma_count), static_cast<size_t>(chroma_count));
            cdef_pair_totals(
                row_span(luma),
                row_span(chroma),
                row_span(best),
                counts.first,
                counts.second,
                row_span(want)
            );
            table.cdef_pair_totals(
                row_span(luma),
                row_span(chroma),
                row_span(best),
                counts.first,
                counts.second,
                row_span(got)
            );
            CHECK(got.same_samples(want));
            CHECK(got.intact());
        }
    }
}

inline void check_deblock_edge(KernelTable const& table, std::mt19937& rng) {
    std::array<int, 9> reached{};
    std::uniform_int_distribution<int> pad(0, 9);
    constexpr std::array<int, 7> negative_lengths{0, 4, 6, 8, 10, 14, 18};
    constexpr std::array<int, 5> positive_lengths{4, 8, 10, 14, 18};
    for (EdgeDirection const dir : {EdgeDirection::Vertical, EdgeDirection::Horizontal}) {
        bool const horizontal = dir == EdgeDirection::Horizontal;
        for (int const negative : negative_lengths) {
            for (int const positive : positive_lengths) {
                for (BitDepth const depth : every_depth) {
                    // The samples a side may read: four, or eight for a longer filter.
                    int const before = negative > 8 ? 8 : 4;
                    int const after = positive > 8 ? 8 : 4;
                    int const width = horizontal ? 4 : before + after;
                    int const height = horizontal ? before + after : 4;
                    int const max = max_sample(depth);
                    for (int round = 0; round < 48; ++round) {
                        int const stride_pad = pad(rng);
                        Guarded<Sample> const src(width, height, stride_pad, Flush::End, 0);
                        int const kind = round % 4;
                        int const level = static_cast<int>(rng() % static_cast<unsigned>(max + 1));
                        int const amplitude = static_cast<int>(
                            1U << (rng() % static_cast<unsigned>(bit_count(depth)))
                        );
                        DeblockTexture const texture{
                            .kind = kind,
                            .before = before,
                            .level = level,
                            .amplitude = amplitude,
                            .max = max,
                        };
                        for (int y = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x) {
                                src.at(x, y) = static_cast<Sample>(
                                    deblock_window_sample(texture, horizontal ? y : x, rng)
                                );
                            }
                        }
                        DeblockEdgeParams const params{
                            .filt_width_neg = negative,
                            .filt_width_pos = positive,
                            .q_thresh = deblock_threshold(rng),
                            .side_thresh = deblock_threshold(rng),
                            .depth = depth,
                            .is_lossless_neg = rng() % 8U == 0,
                            .is_lossless_pos = rng() % 8U == 0,
                        };
                        // The segment of a window: its first sample past the edge.
                        auto const segment = [&](Guarded<Sample> const& window) {
                            PlaneView const view = window.view();
                            return PlaneView{
                                &window.at(horizontal ? 0 : before, horizontal ? before : 0),
                                view.stride,
                                horizontal ? 4 : 1,
                                horizontal ? 1 : 4,
                            };
                        };
                        Guarded<Sample> const want(width, height, stride_pad, Flush::End, 0);
                        want.copy_from(src);
                        reached[static_cast<size_t>(
                            deblock_filter_choice(dir, segment(want), params)
                        )]++;
                        deblock_edge(dir, segment(want), params);
                        for (Flush const flush : {Flush::End, Flush::Start}) {
                            for (Sample const guard : guard_values<Sample>) {
                                Guarded<Sample> const got(width, height, stride_pad, flush, guard);
                                got.copy_from(src);
                                table.deblock_edge(dir, segment(got), params);
                                CHECK(got.same_samples(want));
                                CHECK(got.intact());
                            }
                        }
                    }
                }
            }
        }
    }
    // Every filter choice a long filter reaches was exercised.
    for (int const choice : {0, 1, 2, 3, 4, 6, 8}) {
        CHECK(reached[static_cast<size_t>(choice)] > 0);
    }
}

inline void check_ccso_filter_block(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    constexpr std::array<int, 12> widths{2, 4, 8, 15, 16, 17, 24, 32, 33, 48, 64, 70};
    constexpr std::array<int, 6> heights{1, 2, 3, 4, 8, 9};
    constexpr std::array<std::array<int, 2>, 3> subsampling{{{0, 0}, {1, 1}, {1, 0}}};
    // The luma the classifier reaches: two columns on each side and a row above and below.
    constexpr int reach_x = 2;
    constexpr int reach_y = 1;
    for (BitDepth const depth : every_depth) {
        int const max = max_sample(depth);
        for (int round = 0; round < 1500; ++round) {
            auto const [sub_x, sub_y] = subsampling[rng() % subsampling.size()];
            int const width = widths[rng() % widths.size()];
            int const height = heights[rng() % heights.size()];
            if (sub_x != 0 && width % 2 != 0) {
                continue;
            }
            int const luma_width = width * (1 + sub_x);
            int const luma_height = height * (1 + sub_y);
            CcsoBlockParams const params{
                .quant_step = ccso_quant_sz[rng() % 4U][rng() % 4U],
                .filter_support = static_cast<int>(rng() % ccso_filter_support_count),
                .max_band_log2 = static_cast<int>(rng() % 7U),
                .edge_clf = static_cast<int>(rng() % 2U),
                .bo_only = rng() % 4U == 0,
                .depth = depth,
                .sub_x = sub_x,
                .sub_y = sub_y,
            };
            CcsoOffsets offsets{};
            int const spread = round % 3 == 0 ? 127 : 7;
            for (int8_t& offset : offsets) {
                offset = static_cast<int8_t>(
                    static_cast<int>(rng() % static_cast<unsigned>((2 * spread) + 1)) - spread
                );
            }
            int const stride_pad = pad(rng);
            Guarded<Sample> const dst(width, height, stride_pad, Flush::End, 0);
            Guarded<Sample> const luma_buffer(
                luma_width + (2 * reach_x),
                luma_height + (2 * reach_y),
                stride_pad,
                Flush::End,
                0
            );
            int const kind = round % 3;
            int const level = static_cast<int>(rng() % static_cast<unsigned>(max + 1));
            int const spread_luma = std::max(1, 2 * params.quant_step);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    dst.at(x, y) = static_cast<Sample>(rng() % static_cast<unsigned>(max + 1));
                }
            }
            for (int y = 0; y < luma_height + (2 * reach_y); ++y) {
                for (int x = 0; x < luma_width + (2 * reach_x); ++x) {
                    int value = 0;
                    if (kind == 0) {
                        value = static_cast<int>(rng() % static_cast<unsigned>(max + 1));
                    } else if (kind == 1) {
                        value = std::clamp(
                            level
                                + static_cast<int>(
                                    rng() % static_cast<unsigned>((2 * spread_luma) + 1)
                                )
                                - spread_luma,
                            0,
                            max
                        );
                    } else {
                        value = (rng() & 1U) != 0 ? max : 0;
                    }
                    luma_buffer.at(x, y) = static_cast<Sample>(value);
                }
            }
            auto const luma_view = [&](Guarded<Sample> const& buffer) {
                return ConstPlaneView(
                    &buffer.at(reach_x, reach_y),
                    buffer.view().stride,
                    luma_width,
                    luma_height
                );
            };
            Guarded<Sample> const want(width, height, stride_pad, Flush::End, 0);
            want.copy_from(dst);
            ccso_filter_block(want.view(), luma_view(luma_buffer), offsets, params);
            for (Flush const flush : {Flush::End, Flush::Start}) {
                for (Sample const guard : guard_values<Sample>) {
                    Guarded<Sample> const got(width, height, stride_pad, flush, guard);
                    got.copy_from(dst);
                    Guarded<Sample> const luma_copy(
                        luma_width + (2 * reach_x),
                        luma_height + (2 * reach_y),
                        stride_pad,
                        flush,
                        guard
                    );
                    luma_copy.copy_from(luma_buffer);
                    table.ccso_filter_block(got.view(), luma_view(luma_copy), offsets, params);
                    CHECK(got.same_samples(want));
                    CHECK(got.intact());
                    CHECK(luma_copy.intact());
                }
            }
        }
    }
}

// A GDF unit's window: its samples and `gdf_border` around them, of one of four textures
// (random, smooth, a ramp, extremes) so that the inputs reach their clips.
inline void fill_gdf_window(
    Guarded<Sample> const& window,
    BitDepth depth,
    int round,
    std::mt19937& rng
) {
    int const max = max_sample(depth);
    int const level = static_cast<int>(rng() % static_cast<unsigned>(max + 1));
    int const amplitude = static_cast<int>(1U << (rng() % static_cast<unsigned>(bit_count(depth))));
    auto const noise = [&](int bound) {
        return static_cast<int>(rng() % static_cast<unsigned>(bound + 1));
    };
    auto const view = window.view();
    for (int y = 0; y < view.height; ++y) {
        for (int x = 0; x < view.width; ++x) {
            int value = 0;
            switch (round % 4) {
            case 0:
                value = noise(max);
                break;
            case 1:
                value = level + noise(2 * amplitude) - amplitude;
                break;
            case 2:
                value = level + (((x + y) * amplitude) / 4) + noise(amplitude);
                break;
            default:
                value = (rng() & 1U) != 0 ? max : 0;
                break;
            }
            window.at(x, y) = static_cast<Sample>(std::clamp(value, 0, max));
        }
    }
}

// The per-group features of a unit in guarded buffers.
struct GdfFeatureBuffers {
    GdfFeatureBuffers(int width, int height, int pad, Flush flush, Sample guard)
        : lap{
              Guarded<Sample>(width / 2, height / 2, pad, flush, guard),
              Guarded<Sample>(width / 2, height / 2, pad, flush, guard),
              Guarded<Sample>(width / 2, height / 2, pad, flush, guard),
              Guarded<Sample>(width / 2, height / 2, pad, flush, guard),
          }
        , cls(width / 2, height / 2, pad, flush, static_cast<uint8_t>(guard)) {}

    [[nodiscard]] GdfFeatures features() const {
        return {
            .lap = {lap[0].view(), lap[1].view(), lap[2].view(), lap[3].view()},
            .cls = cls.view(),
        };
    }

    [[nodiscard]] bool intact() const {
        return lap[0].intact() && lap[1].intact() && lap[2].intact() && lap[3].intact()
               && cls.intact();
    }

    [[nodiscard]] bool same_as(GdfFeatureBuffers const& other) const {
        return lap[0].same_samples(other.lap[0]) && lap[1].same_samples(other.lap[1])
               && lap[2].same_samples(other.lap[2]) && lap[3].same_samples(other.lap[3])
               && cls.same_samples(other.cls);
    }

    void copy_from(GdfFeatureBuffers const& other) const {
        for (size_t i = 0; i < lap.size(); ++i) {
            lap[i].copy_from(other.lap[i]);
        }
        cls.copy_from(other.cls);
    }

    std::array<Guarded<Sample>, gdf_num_dirs> lap;
    Guarded<uint8_t> cls;
};

// The sizes of a unit the tests take: even, and from narrower than a vector to wider than two.
inline constexpr std::array<int, 12> gdf_test_widths{2, 4, 8, 14, 16, 18, 24, 30, 32, 34, 48, 64};
inline constexpr std::array<int, 6> gdf_test_heights{2, 4, 6, 8, 16, 18};

inline void check_gdf_lap_and_cls(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : every_depth) {
        for (int round = 0; round < 400; ++round) {
            int const width = gdf_test_widths[rng() % gdf_test_widths.size()];
            int const height = gdf_test_heights[rng() % gdf_test_heights.size()];
            int const stride_pad = pad(rng);
            Guarded<Sample> const source(
                gdf_window_extent(width),
                gdf_window_extent(height),
                stride_pad,
                Flush::End,
                0
            );
            fill_gdf_window(source, depth, round, rng);
            GdfFeatureBuffers const want(width, height, stride_pad, Flush::End, 0);
            gdf_set_lap_and_cls_unit(source.cview(), depth, want.features());
            for (Flush const flush : {Flush::End, Flush::Start}) {
                for (Sample const guard : guard_values<Sample>) {
                    Guarded<Sample> const window(
                        gdf_window_extent(width),
                        gdf_window_extent(height),
                        stride_pad,
                        flush,
                        guard
                    );
                    window.copy_from(source);
                    GdfFeatureBuffers const got(width, height, stride_pad, flush, guard);
                    table.gdf_set_lap_and_cls_unit(window.cview(), depth, got.features());
                    CHECK(got.same_as(want));
                    CHECK(got.intact());
                }
            }
        }
    }
}

inline void check_gdf_inference(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    for (BitDepth const depth : every_depth) {
        // The curvature sums keep 16 bits, and fewer at 8 bits.
        unsigned const lap_bound =
            (1U << static_cast<unsigned>(16 - (10 - std::min(bit_count(depth), 10)))) - 1U;
        for (int ref_dst_idx = 0; ref_dst_idx < gdf_ref_dst_count; ++ref_dst_idx) {
            for (int qp_idx = 0; qp_idx < gdf_qp_count; ++qp_idx) {
                for (int round = 0; round < 8; ++round) {
                    int const width = gdf_test_widths[rng() % gdf_test_widths.size()];
                    int const height = gdf_test_heights[rng() % gdf_test_heights.size()];
                    int const stride_pad = pad(rng);
                    Guarded<Sample> const source(
                        gdf_window_extent(width),
                        gdf_window_extent(height),
                        stride_pad,
                        Flush::End,
                        0
                    );
                    fill_gdf_window(source, depth, round, rng);
                    GdfFeatureBuffers const features(width, height, stride_pad, Flush::End, 0);
                    gdf_set_lap_and_cls_unit(source.cview(), depth, features.features());
                    if (round % 2 == 1) {
                        // Features of any value, to reach every quantizer cell.
                        for (auto const& lap : features.lap) {
                            for (size_t i = 0; i < lap.size(); ++i) {
                                lap[i] = static_cast<Sample>(rng() % (lap_bound + 1U));
                            }
                        }
                        for (size_t i = 0; i < features.cls.size(); ++i) {
                            features.cls[i] = static_cast<uint8_t>(rng() % 4U);
                        }
                    }
                    Guarded<Residual> const want(width, height, stride_pad, Flush::End, 0);
                    gdf_inference_unit(
                        source.cview(),
                        depth,
                        qp_idx,
                        ref_dst_idx,
                        ConstGdfFeatures(features.features()),
                        want.view()
                    );
                    for (Flush const flush : {Flush::End, Flush::Start}) {
                        for (Sample const guard : guard_values<Sample>) {
                            Guarded<Sample> const window(
                                gdf_window_extent(width),
                                gdf_window_extent(height),
                                stride_pad,
                                flush,
                                guard
                            );
                            window.copy_from(source);
                            GdfFeatureBuffers const input(width, height, stride_pad, flush, guard);
                            input.copy_from(features);
                            Guarded<Residual> const
                                got(width, height, stride_pad, flush, static_cast<Residual>(guard));
                            table.gdf_inference_unit(
                                window.cview(),
                                depth,
                                qp_idx,
                                ref_dst_idx,
                                ConstGdfFeatures(input.features()),
                                got.view()
                            );
                            CHECK(got.same_samples(want));
                            CHECK(got.intact());
                        }
                    }
                }
            }
        }
    }
}

inline void check_gdf_compensation(KernelTable const& table, std::mt19937& rng) {
    std::uniform_int_distribution<int> pad(0, 9);
    constexpr std::array<int, 11> widths{1, 2, 3, 8, 15, 16, 17, 31, 32, 33, 64};
    constexpr std::array<int, 4> heights{1, 2, 3, 8};
    for (BitDepth const depth : every_depth) {
        int const max = max_sample(depth);
        for (int scale = 1; scale <= gdf_max_pixel_scale; ++scale) {
            for (int round = 0; round < 60; ++round) {
                int const width = widths[rng() % widths.size()];
                int const height = heights[rng() % heights.size()];
                int const stride_pad = pad(rng);
                Guarded<Sample> const rec(width, height, stride_pad, Flush::End, 0);
                Guarded<Residual> const err(width, height, stride_pad, Flush::End, 0);
                for (size_t i = 0; i < rec.size(); ++i) {
                    rec[i] = static_cast<Sample>(
                        round % 3 == 0 ? (rng() & 1U) * static_cast<unsigned>(max)
                                       : rng() % static_cast<unsigned>(max + 1)
                    );
                    // The error of the network lies in [-128, 127]; the ends are the extremes.
                    int const extreme = (rng() & 1U) != 0 ? 127 : -128;
                    err[i] = static_cast<Residual>(
                        round % 4 == 0 ? extreme : static_cast<int>(rng() % 256U) - 128
                    );
                }
                Guarded<Sample> const want(width, height, stride_pad, Flush::End, 0);
                want.copy_from(rec);
                gdf_compensation_unit(want.view(), err.cview(), depth, scale);
                for (Flush const flush : {Flush::End, Flush::Start}) {
                    for (Sample const guard : guard_values<Sample>) {
                        Guarded<Sample> const got(width, height, stride_pad, flush, guard);
                        got.copy_from(rec);
                        Guarded<Residual> const
                            input(width, height, stride_pad, flush, static_cast<Residual>(guard));
                        input.copy_from(err);
                        table.gdf_compensation_unit(got.view(), input.cview(), depth, scale);
                        CHECK(got.same_samples(want));
                        CHECK(got.intact());
                    }
                }
            }
        }
    }
}

} // namespace nyav2::test
