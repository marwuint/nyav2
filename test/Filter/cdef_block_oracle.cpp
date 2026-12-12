#include "Filter/cdef_block.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/cdef_block.h"
#include "config/av2_rtcd.h"
}

// AVM's cdef_block.o reaches the SIMD dispatch pointers, and defining them here keeps the
// linker from pulling in av2_rtcd.o and with it every optional AVM dependency (tflite). The
// test calls only the `_c` functions, so the pointers are never used.
extern "C" {
// NOLINTBEGIN(readability-identifier-naming)
decltype(&av2_cdef_filter_16_0_c) av2_cdef_filter_16_0 = av2_cdef_filter_16_0_c;
decltype(&av2_cdef_filter_16_1_c) av2_cdef_filter_16_1 = av2_cdef_filter_16_1_c;
decltype(&av2_cdef_filter_16_2_c) av2_cdef_filter_16_2 = av2_cdef_filter_16_2_c;
decltype(&av2_cdef_filter_16_3_c) av2_cdef_filter_16_3 = av2_cdef_filter_16_3_c;
decltype(&av2_cdef_find_dir_c) av2_cdef_find_dir = av2_cdef_find_dir_c;
decltype(&av2_cdef_find_dir_dual_c) av2_cdef_find_dir_dual = av2_cdef_find_dir_dual_c;
// NOLINTEND(readability-identifier-naming)
}

namespace {

using nyav2::BitDepth;
using nyav2::CdefFilterKind;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array<std::pair<int, int>, 4> block_sizes{{{8, 8}, {8, 4}, {4, 8}, {4, 4}}};
constexpr int padded_rows = 8 + (2 * nyav2::cdef_vborder);

using ReferenceFilter = void (*)(
    uint16_t* dst16,
    int dstride,
    uint16_t const* in,
    int pri_strength,
    int sec_strength,
    int dir,
    int pri_damping,
    int sec_damping,
    int coeff_shift,
    int block_width,
    int block_height
);

constexpr std::array<ReferenceFilter, 4> reference_filters{
    av2_cdef_filter_16_0_c,
    av2_cdef_filter_16_1_c,
    av2_cdef_filter_16_2_c,
    av2_cdef_filter_16_3_c,
};

void check_tables() {
    CHECK(nyav2::cdef_bstride == CDEF_BSTRIDE);
    CHECK(nyav2::cdef_inbuf_size == CDEF_INBUF_SIZE);
    CHECK(nyav2::cdef_vborder == CDEF_VBORDER);
    CHECK(nyav2::cdef_hborder == CDEF_HBORDER);
    CHECK(nyav2::cdef_very_large == CDEF_VERY_LARGE);
    for (int dir = -2; dir < 10; ++dir) {
        for (size_t k = 0; k < 2; ++k) {
            CHECK(nyav2::cdef_direction(dir)[k] == av2_cdef_directions[dir][k]);
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        CHECK(nyav2::cdef_sec_taps[i] == av2_cdef_sec_taps[i]);
        for (size_t k = 0; k < 2; ++k) {
            CHECK(nyav2::cdef_pri_taps[i][k] == av2_cdef_pri_taps[i][k]);
        }
    }
}

// Same random blocks go to AVM's direction search and ours: random textures of every
// amplitude and offset, plus flat and extreme blocks.
void check_find_dir(std::mt19937& rng) {
    std::array<Sample, 8 * 8> block{};
    for (BitDepth const depth : depths) {
        int const bits_per_sample = nyav2::bit_count(depth);
        int const coeff_shift = bits_per_sample - 8;
        auto const run = [&] {
            int32_t ref_var = 0;
            int const ref_dir = av2_cdef_find_dir_c(block.data(), 8, &ref_var, coeff_shift);
            nyav2::CdefDirection const got =
                nyav2::cdef_find_dir({block.data(), 8, 8, 8}, depth);
            CHECK(got.dir == ref_dir);
            CHECK(got.var == ref_var);
        };
        for (Sample const fill : {Sample{0}, nyav2::max_sample(depth)}) {
            block.fill(fill);
            run();
            for (size_t i = 0; i < block.size(); ++i) {
                block[i] = ((i / 8 + i % 8) % 2 == 0) ? Sample{0} : nyav2::max_sample(depth);
            }
            run();
            for (size_t i = 0; i < block.size(); ++i) {
                block[i] = (i % 8 < 4) ? Sample{0} : nyav2::max_sample(depth);
            }
            run();
            for (size_t i = 0; i < block.size(); ++i) {
                block[i] = (i / 8 < 4) ? Sample{0} : nyav2::max_sample(depth);
            }
            run();
        }
        // Flat, checker, and axis-aligned blocks above already take every direction the
        // search returns. A few hundred random textures cover the remaining sample mixes.
        for (int round = 0; round < 512; ++round) {
            int const bits = static_cast<int>(rng() % static_cast<unsigned>(bits_per_sample)) + 1;
            int const level = static_cast<int>(rng() % (1U << bits_per_sample));
            for (Sample& s : block) {
                int const v = static_cast<int>(rng() & ((1U << bits) - 1U)) + level;
                s = static_cast<Sample>(std::min(v, static_cast<int>(nyav2::max_sample(depth))));
            }
            run();
        }
    }
}

void fill_border(std::vector<Sample>& buf, unsigned boundary) {
    int const rows = padded_rows;
    int const stride = nyav2::cdef_bstride;
    int const hb = nyav2::cdef_hborder;
    int const vb = nyav2::cdef_vborder;
    auto const fill = [&](int row_begin, int row_end, int col_begin, int col_end) {
        for (int i = row_begin; i < row_end; ++i) {
            for (int j = col_begin; j < col_end; ++j) {
                buf[static_cast<size_t>((i * stride) + j)] = nyav2::cdef_very_large;
            }
        }
    };
    if ((boundary & 1U) != 0) {
        fill(0, rows, 0, hb);
    }
    if ((boundary & 2U) != 0) {
        fill(0, rows, hb + 8, stride);
    }
    if ((boundary & 4U) != 0) {
        fill(0, vb, 0, stride);
    }
    if ((boundary & 8U) != 0) {
        fill(vb + 8, rows, 0, stride);
    }
}

// All 4 filter kinds, every direction, block size, depth, strength pair that AVM's own test
// uses (primary 0..19 << coeff_shift, secondary {0,1,2,4} << coeff_shift), several dampings,
// random images with and without CDEF_VERY_LARGE borders.
void check_filter(std::mt19937& rng) {
    std::vector<Sample> buf(static_cast<size_t>(padded_rows * nyav2::cdef_bstride));
    constexpr int dst_stride = 16;
    std::array<Sample, dst_stride * 8> ref_dst{};
    std::array<Sample, dst_stride * 8> got_dst{};
    for (BitDepth const depth : depths) {
        int const bits_per_sample = nyav2::bit_count(depth);
        int const coeff_shift = bits_per_sample - 8;
        // constrain() branches on a zero threshold and on bit_width(threshold). AVM's
        // strengths are (0..19) << coeff_shift; the power-of-two edges cover the widths
        // those values skip at 10 and 12 bits.
        std::array<int, 48> pri_values{};
        int pri_count = 0;
        auto const add_pri = [&](int const pri) {
            int const limit = 19 << coeff_shift;
            if (pri < 0 || pri > limit) {
                return;
            }
            for (int i = 0; i < pri_count; ++i) {
                if (pri_values[static_cast<size_t>(i)] == pri) {
                    return;
                }
            }
            pri_values[static_cast<size_t>(pri_count)] = pri;
            ++pri_count;
        };
        for (int base = 0; base <= 19; ++base) {
            add_pri(base << coeff_shift);
        }
        for (int bit = 0; bit < 16; ++bit) {
            int const edge = 1 << bit;
            add_pri(edge);
            add_pri(edge - 1);
        }
        for (int round = 0; round < 4; ++round) {
            int const bits = static_cast<int>(rng() % static_cast<unsigned>(bits_per_sample)) + 1;
            int const level = static_cast<int>(rng() % (1U << bits_per_sample));
            for (Sample& s : buf) {
                int const v = static_cast<int>(rng() & ((1U << bits) - 1U)) + level;
                s = static_cast<Sample>(std::min(v, static_cast<int>(nyav2::max_sample(depth))));
            }
            fill_border(buf, round % 16 == 0 ? 0U : static_cast<unsigned>(rng() % 16));
            Sample const* const origin = buf.data() + nyav2::cdef_hborder
                                         + (nyav2::cdef_vborder * nyav2::cdef_bstride);
            for (auto const& [width, height] : block_sizes) {
                for (int dir = 0; dir < 8; ++dir) {
                    for (int pi = 0; pi < pri_count; ++pi) {
                        int const pri = pri_values[static_cast<size_t>(pi)];
                        for (int const sec_base : {0, 1, 2, 4}) {
                            int const sec = sec_base << coeff_shift;
                            for (int damp = 0; damp < 4; ++damp) {
                                int const pri_damping = 3 + coeff_shift + damp;
                                int const sec_damping = 3 + coeff_shift + damp;
                                CdefFilterKind const kind = nyav2::cdef_filter_kind(pri, sec);
                                ref_dst.fill(0);
                                got_dst.fill(0);
                                reference_filters[static_cast<size_t>(kind)](
                                    ref_dst.data(),
                                    dst_stride,
                                    origin,
                                    pri,
                                    sec,
                                    dir,
                                    pri_damping,
                                    sec_damping,
                                    coeff_shift,
                                    width,
                                    height
                                );
                                nyav2::cdef_filter_block(
                                    kind,
                                    {got_dst.data(), dst_stride, width, height},
                                    {origin, nyav2::cdef_bstride, width, height},
                                    {
                                        .pri_strength = pri,
                                        .sec_strength = sec,
                                        .dir = dir,
                                        .pri_damping = pri_damping,
                                        .sec_damping = sec_damping,
                                        .depth = depth,
                                    }
                                );
                                CHECK(got_dst == ref_dst);
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260101);
    check_tables();
    check_find_dir(rng);
    check_filter(rng);
    return check_result();
}
