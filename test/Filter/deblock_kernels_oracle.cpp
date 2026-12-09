#include "Filter/deblock_kernels.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>

extern "C" {
#include "avm_dsp/loopfilter.h"
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::DeblockEdgeParams;
using nyav2::EdgeDirection;
using nyav2::PlaneView;
using nyav2::Sample;

// Square window with the edge at (origin, origin). Across the edge the filter reads eight
// samples each way, so the window keeps the edge eight samples from its border.
constexpr int window_dim = 24;
constexpr int origin = 12;
constexpr ptrdiff_t window_stride = window_dim + 5; // not the window width, to catch stride bugs
constexpr size_t window_size = static_cast<size_t>(window_stride * window_dim);
constexpr size_t origin_index = static_cast<size_t>(origin * window_stride + origin);

using Window = std::array<uint16_t, window_size>;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// Every filter length pair the filter accepts (see the contracts in deblock_kernels.hpp).
constexpr std::array<int, 7> neg_lengths{0, 4, 6, 8, 10, 14, 18};
constexpr std::array<int, 5> pos_lengths{4, 8, 10, 14, 18};

// Return values of the filter choice that a run must reach.
constexpr std::array<int, 7> choices{0, 1, 2, 3, 4, 6, 8};

constexpr int rounds_per_case = 3000;

// The engine yields 64-bit values, so draws are narrowed to a bounded 32-bit range here.
uint32_t below(std::mt19937& rng, uint32_t bound) {
    return static_cast<uint32_t>(rng() % bound);
}

void check_tables() {
    for (size_t i = 0; i < nyav2::deblock_w_mult.size(); ++i) {
        CHECK(nyav2::deblock_w_mult[i] == w_mult[i]);
    }
    for (size_t i = 0; i < nyav2::deblock_q_thresh_mults.size(); ++i) {
        CHECK(nyav2::deblock_q_thresh_mults[i] == q_thresh_mults[i]);
    }
    for (size_t i = 0; i < nyav2::deblock_q_first.size(); ++i) {
        CHECK(nyav2::deblock_q_first[i] == q_first[i]);
    }
    CHECK(nyav2::deblock_max_filter_taps == MAX_DBL_FLT_LEN);
}

// Fills the window with one of four textures: random samples, a flat area with noise, a step
// across the edge with noise, or pure extremes. Every texture is generated over the whole
// window, so writes outside the filter's reach show up in the comparison.
void fill_window(std::mt19937& rng, Window& window, uint32_t max_value, bool horizontal) {
    uint32_t const kind = below(rng, 4);
    uint32_t const flat = below(rng, max_value + 1);
    uint32_t const other = below(rng, max_value + 1);
    int const step_at = static_cast<int>(below(rng, 17)) - 8;
    uint32_t const noise = (below(rng, 2) == 0) ? below(rng, 4) : below(rng, 64);
    for (int row = 0; row < window_dim; ++row) {
        for (int col = 0; col < window_dim; ++col) {
            int const across = horizontal ? row - origin : col - origin;
            uint32_t value = 0;
            switch (kind) {
            case 0:
                value = below(rng, max_value + 1);
                break;
            case 1:
                value = flat;
                break;
            case 2:
                value = across < step_at ? flat : other;
                break;
            default:
                value = (below(rng, 2) == 0) ? 0 : max_value;
                break;
            }
            if (kind == 1 || kind == 2) {
                int const jitter =
                    static_cast<int>(below(rng, 2 * noise + 1)) - static_cast<int>(noise);
                value = static_cast<uint32_t>(
                    std::clamp(static_cast<int>(value) + jitter, 0, static_cast<int>(max_value))
                );
            }
            window[static_cast<size_t>((row * window_stride) + col)] = static_cast<uint16_t>(value);
        }
    }
}

// Thresholds are uint16 upstream. Cover the extremes and small values, which is where the
// filter decisions change, and the full range.
uint16_t pick_threshold(std::mt19937& rng) {
    switch (below(rng, 8)) {
    case 0:
        return 0;
    case 1:
        return 1;
    case 2:
        return 65535;
    case 3:
    case 4:
    case 5:
        return static_cast<uint16_t>(below(rng, 256));
    default:
        return static_cast<uint16_t>(below(rng, 65536));
    }
}

struct Coverage {
    std::array<int, 9> choice_hits{};
    int changed = 0;
};

// Filters the same random edge with AVM and with ours and compares the decision and the whole
// window.
void run_case(
    std::mt19937& rng,
    EdgeDirection const dir,
    BitDepth const depth,
    int const neg,
    int const pos,
    Coverage& coverage
) {
    bool const horizontal = dir == EdgeDirection::Horizontal;
    auto const max_value = static_cast<uint32_t>(nyav2::max_sample(depth));
    int const bits = nyav2::bit_count(depth);
    ptrdiff_t const pitch = window_stride;

    Window input{};
    fill_window(rng, input, max_value, horizontal);
    auto q_thresh = static_cast<uint16_t>(pick_threshold(rng));
    auto side_thresh = static_cast<uint16_t>(pick_threshold(rng));
    int const lossless_neg = static_cast<int>(below(rng, 4) == 0);
    int const lossless_pos = static_cast<int>(below(rng, 4) == 0);

    Window ref = input;
    uint16_t* const ref_origin = ref.data() + origin_index;
    int ref_choice = 0;
    if (horizontal) {
        ref_choice = filt_choice_highbd(
            ref_origin,
            static_cast<int>(pitch),
            neg,
            pos,
            q_thresh,
            side_thresh,
            ref_origin + 3
        );
        avm_highbd_lpf_horizontal_generic_c(
            ref_origin,
            static_cast<int>(pitch),
            neg,
            pos,
            &q_thresh,
            &side_thresh,
            bits,
            lossless_neg,
            lossless_pos
        );
    } else {
        ref_choice = filt_choice_highbd(
            ref_origin,
            1,
            neg,
            pos,
            q_thresh,
            side_thresh,
            ref_origin + (3 * pitch)
        );
        avm_highbd_lpf_vertical_generic_c(
            ref_origin,
            static_cast<int>(pitch),
            neg,
            pos,
            &q_thresh,
            &side_thresh,
            bits,
            lossless_neg,
            lossless_pos
        );
    }

    Window got = input;
    Sample* const got_origin = got.data() + origin_index;
    PlaneView const edge =
        horizontal ? PlaneView{got_origin, pitch, 4, 1} : PlaneView{got_origin, pitch, 1, 4};
    DeblockEdgeParams const params{
        .filt_width_neg = neg,
        .filt_width_pos = pos,
        .q_thresh = q_thresh,
        .side_thresh = side_thresh,
        .depth = depth,
        .is_lossless_neg = lossless_neg != 0,
        .is_lossless_pos = lossless_pos != 0,
    };
    int const got_choice = nyav2::deblock_filter_choice(dir, edge, params);
    nyav2::deblock_edge(dir, edge, params);

    CHECK(got_choice == ref_choice);
    CHECK(got == ref);

    if (got_choice >= 0 && got_choice <= 8) {
        coverage.choice_hits[static_cast<size_t>(got_choice)] += 1;
    }
    if (ref != input) {
        coverage.changed += 1;
    }
}

// Every legal filter length pair, both directions and every bit depth. Each group must also
// reach every decision outcome, so that the comparisons cover the whole decision tree and not
// only its common branches.
void check_edges(std::mt19937& rng) {
    for (EdgeDirection const dir : {EdgeDirection::Horizontal, EdgeDirection::Vertical}) {
        for (BitDepth const depth : depths) {
            Coverage coverage{};
            for (int const neg : neg_lengths) {
                for (int const pos : pos_lengths) {
                    for (int round = 0; round < rounds_per_case; ++round) {
                        run_case(rng, dir, depth, neg, pos, coverage);
                    }
                }
            }
            for (int const value : choices) {
                CHECK(coverage.choice_hits[static_cast<size_t>(value)] > 0);
            }
            CHECK(coverage.changed > 0);
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260101);
    check_tables();
    check_edges(rng);
    return check_result();
}
