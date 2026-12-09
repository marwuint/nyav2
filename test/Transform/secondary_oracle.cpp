#include "Transform/secondary.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/secondary_tx.h"

void fwd_stxfm_c(int*, int*, int, uint8_t, int, int);
void inv_stxfm_c(int*, int*, int, uint8_t, int, int);
}

namespace {

using nyav2::BitDepth;

constexpr int dst_sentinel = 0x5A5A5A5A;
constexpr int buffer_size = 64;
constexpr int random_cases = 40;
constexpr std::array<BitDepth, 3> bit_depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

long compared = 0;

// Compares one flat generated table with AVM's multi-dimensional one, entry by entry.
template<typename Ours, typename Theirs>
void compare_table(char const* name, Ours const& ours, Theirs const& theirs) {
    static_assert(sizeof(theirs) == sizeof(typename Ours::value_type) * std::tuple_size_v<Ours>);
    auto const* flat = reinterpret_cast<typename Ours::value_type const*>(&theirs);
    bool same = true;
    for (size_t i = 0; i < ours.size(); ++i) {
        same = same && ours[i] == flat[i];
    }
    if (!same) {
        std::println(stderr, "table {} differs", name);
    }
    CHECK(same);
    compared += static_cast<long>(ours.size());
}

void compare_tables() {
    compare_table(
        "most_probable_stx_mapping",
        nyav2::most_probable_stx_mapping,
        ::most_probable_stx_mapping
    );
    compare_table(
        "inv_most_probable_stx_mapping",
        nyav2::inv_most_probable_stx_mapping,
        ::inv_most_probable_stx_mapping
    );
    compare_table(
        "most_probable_stx_mapping_adst_adst",
        nyav2::most_probable_stx_mapping_adst_adst,
        ::most_probable_stx_mapping_ADST_ADST
    );
    compare_table(
        "inv_most_probable_stx_mapping_adst_adst",
        nyav2::inv_most_probable_stx_mapping_adst_adst,
        ::inv_most_probable_stx_mapping_ADST_ADST
    );
    compare_table("stx_transpose_mapping", nyav2::stx_transpose_mapping, ::stx_transpose_mapping);
    compare_table(
        "stx_scan_orders_transpose_4x4",
        nyav2::stx_scan_orders_transpose_4x4,
        ::stx_scan_orders_transpose_4x4
    );
    compare_table(
        "stx_scan_orders_transpose_8x8",
        nyav2::stx_scan_orders_transpose_8x8,
        ::stx_scan_orders_transpose_8x8
    );
    compare_table("stx_scan_orders_4x4", nyav2::stx_scan_orders_4x4, ::stx_scan_orders_4x4);
    compare_table("stx_scan_orders_8x8", nyav2::stx_scan_orders_8x8, ::stx_scan_orders_8x8);
    compare_table("coeff8x8_mapping", nyav2::coeff8x8_mapping, ::coeff8x8_mapping);
    compare_table("ist_4x4_kernel", nyav2::ist_4x4_kernel, ::ist_4x4_kernel);
    compare_table("ist_8x8_kernel", nyav2::ist_8x8_kernel, ::ist_8x8_kernel);
}

// Both kernels accumulate in `int`. With inputs inside bd + 8 bits that is only safe if no
// kernel row or column has an L1 norm of 4096 or more (2^19 * 2^12 = 2^31).
void check_accumulator_headroom() {
    long worst = 0;
    for (int size_class = nyav2::stx_size_4x4; size_class <= nyav2::stx_size_adst;
         ++size_class) {
        int const width = nyav2::stx_input_count(size_class);
        int const height = nyav2::stx_output_count(size_class);
        for (int set = 0; set < nyav2::stx_set_count(size_class); ++set) {
            for (int idx = 0; idx < nyav2::stx_kernels_per_set; ++idx) {
                auto const kernel = nyav2::ist_kernel(set, idx, size_class);
                for (int row = 0; row < height; ++row) {
                    long sum = 0;
                    for (int col = 0; col < width; ++col) {
                        sum += std::abs(kernel[static_cast<size_t>(row * width + col)]);
                    }
                    worst = std::max(worst, sum);
                }
                for (int col = 0; col < width; ++col) {
                    long sum = 0;
                    for (int row = 0; row < height; ++row) {
                        sum += std::abs(kernel[static_cast<size_t>(row * width + col)]);
                    }
                    worst = std::max(worst, sum);
                }
            }
        }
    }
    std::println("largest kernel L1 norm: {}", worst);
    CHECK(worst < 4096);
}

enum class Direction {
    Forward,
    Inverse
};

// Runs AVM and ours on `src` (whose first `in_count` entries are meaningful) and checks that
// the whole output buffer is identical, including the entries neither writes.
void compare(
    Direction const direction,
    std::vector<int> const& src,
    int const set,
    int const idx,
    int const size_class,
    BitDepth const bd
) {
    std::vector<int> input = src;
    std::vector<int> expected(buffer_size, dst_sentinel);
    std::vector<int> got(buffer_size, dst_sentinel);
    if (direction == Direction::Forward) {
        fwd_stxfm_c(
            input.data(),
            expected.data(),
            set,
            static_cast<uint8_t>(idx),
            size_class,
            nyav2::bit_count(bd)
        );
        nyav2::forward_secondary_transform(src, got, set, idx, size_class, bd);
    } else {
        inv_stxfm_c(
            input.data(),
            expected.data(),
            set,
            static_cast<uint8_t>(idx),
            size_class,
            nyav2::bit_count(bd)
        );
        nyav2::inverse_secondary_transform(src, got, set, idx, size_class, bd);
    }
    ++compared;
    bool const same = got == expected;
    if (!same) {
        std::println(
            stderr,
            "{} mismatch: set={} idx={} size_class={} bd={}",
            direction == Direction::Forward ? "forward" : "inverse",
            set,
            idx,
            size_class,
            nyav2::bit_count(bd)
        );
    }
    CHECK(same);
}

} // namespace

int main() {
    compare_tables();
    check_accumulator_headroom();

    std::mt19937 rng(20260209);
    auto const uniform = [&rng](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };

    for (Direction const direction : {Direction::Forward, Direction::Inverse}) {
        for (int size_class = nyav2::stx_size_4x4; size_class <= nyav2::stx_size_adst;
             ++size_class) {
            int const in_count = direction == Direction::Forward
                                     ? nyav2::stx_input_count(size_class)
                                     : nyav2::stx_output_count(size_class);
            for (int set = 0; set < nyav2::stx_set_count(size_class); ++set) {
                for (int idx = 0; idx < nyav2::stx_kernels_per_set; ++idx) {
                    for (BitDepth const bd : bit_depths) {
                        // Coefficients are clamped to bd + 8 bits before the secondary
                        // transform, which is the legal input range.
                        int const lo = -(1 << (nyav2::bit_count(bd) + 7));
                        int const hi = (1 << (nyav2::bit_count(bd) + 7)) - 1;
                        std::vector<int> src(buffer_size, 0);
                        auto const run = [&] {
                            compare(direction, src, set, idx, size_class, bd);
                        };
                        auto const fill = [&](int a, int b) {
                            for (int i = 0; i < in_count; ++i) {
                                src[static_cast<size_t>(i)] = uniform(a, b);
                            }
                        };

                        for (int n = 0; n < random_cases; ++n) {
                            fill(lo, hi);
                            run();
                            fill(-64, 63);
                            run();
                            fill(-4096, 4095);
                            run();
                        }
                        // Only the extremes: all minimum, all maximum, random signs.
                        std::fill_n(src.begin(), in_count, lo);
                        run();
                        std::fill_n(src.begin(), in_count, hi);
                        run();
                        std::fill_n(src.begin(), in_count, 0);
                        run();
                        for (int n = 0; n < random_cases; ++n) {
                            for (int i = 0; i < in_count; ++i) {
                                src[static_cast<size_t>(i)] = uniform(0, 1) != 0 ? hi : lo;
                            }
                            run();
                        }
                        // Inputs aligned with the sign of one kernel row (forward) or
                        // column (inverse) drive that output to its largest magnitude.
                        auto const kernel = nyav2::ist_kernel(set, idx, size_class);
                        int const width = nyav2::stx_input_count(size_class);
                        int const height = nyav2::stx_output_count(size_class);
                        int const lines = direction == Direction::Forward ? height : width;
                        for (int line = 0; line < lines; ++line) {
                            for (int i = 0; i < in_count; ++i) {
                                int const weight =
                                    direction == Direction::Forward
                                        ? kernel[static_cast<size_t>(line * width + i)]
                                        : kernel[static_cast<size_t>(i * width + line)];
                                src[static_cast<size_t>(i)] = weight >= 0 ? hi : lo;
                            }
                            run();
                            for (int i = 0; i < in_count; ++i) {
                                src[static_cast<size_t>(i)] = -src[static_cast<size_t>(i)] - 1;
                            }
                            run();
                        }
                    }
                }
            }
        }
    }
    std::println("compared {} table entries and transform runs", compared);
    return check_result();
}
