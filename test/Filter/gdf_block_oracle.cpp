#include "Filter/gdf_block.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/gdf_block.h"
#include "config/av2_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::ConstGdfFeatures;
using nyav2::GdfFeatures;
using nyav2::PlaneView;
using nyav2::Residual;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr int border = nyav2::gdf_border;

// Unit sizes (width, height) in samples: the smallest unit, thin and tall ones, and sizes that
// are not multiples of 4 or 8.
constexpr std::array<std::array<int, 2>, 9> unit_sizes{{
    {2, 2},
    {4, 2},
    {2, 6},
    {8, 8},
    {16, 12},
    {18, 10},
    {34, 20},
    {64, 64},
    {128, 4},
}};

uint32_t below(std::mt19937& rng, uint32_t bound) {
    return static_cast<uint32_t>(rng() % bound);
}

// Kinds of reconstruction content. The extremes make the curvature sums as large as they can
// get, and the noise kinds keep them small so that every filter class and table entry is used.
enum class Content : uint8_t {
    Uniform,
    Smooth,
    Checkerboard,
    Maximum,
    Zero,
    Stripes,
    ExtremeNoise,
    LowNoise,
    Count,
};
constexpr int content_count = static_cast<int>(Content::Count);

void fill_window(
    std::vector<Sample>& samples,
    ptrdiff_t stride,
    int width,
    int height,
    BitDepth depth,
    Content content,
    std::mt19937& rng
) {
    int const max = nyav2::max_sample(depth);
    int const base = static_cast<int>(below(rng, static_cast<uint32_t>(max) + 1));
    int const slope_x = static_cast<int>(below(rng, 9)) - 4;
    int const slope_y = static_cast<int>(below(rng, 9)) - 4;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int value = 0;
            switch (content) {
            case Content::Uniform:
                value = static_cast<int>(below(rng, static_cast<uint32_t>(max) + 1));
                break;
            case Content::Smooth:
                value = base + (slope_x * x) + (slope_y * y) + static_cast<int>(below(rng, 5)) - 2;
                break;
            case Content::Checkerboard:
                value = ((x + y) % 2 == 0) ? 0 : max;
                break;
            case Content::Maximum:
                value = max;
                break;
            case Content::Zero:
                value = 0;
                break;
            case Content::Stripes:
                value = (x % 2 == 0) ? 0 : max;
                break;
            case Content::ExtremeNoise:
                value = below(rng, 2) == 0 ? 0 : max;
                break;
            case Content::LowNoise:
                value = base + static_cast<int>(below(rng, 33)) - 16;
                break;
            case Content::Count:
                break;
            }
            samples[static_cast<size_t>((y * stride) + x)] =
                static_cast<Sample>(std::clamp(value, 0, max));
        }
    }
}

// A unit and the `gdf_border` samples around it, with a row stride that is not the width.
struct Window {
    int unit_width;
    int unit_height;
    ptrdiff_t stride;
    std::vector<Sample> samples;

    Window(int width, int height)
        : unit_width(width)
        , unit_height(height)
        , stride(width + (2 * border) + 5)
        , samples(static_cast<size_t>(stride * (height + (2 * border))), 0) {}

    [[nodiscard]] nyav2::ConstPlaneView view() const {
        return {samples.data(), stride, unit_width + (2 * border), unit_height + (2 * border)};
    }

    // Pointer to the sample at (y, x) of the unit, as AVM takes its `rec_pnt`.
    [[nodiscard]] Sample const* at(int y, int x) const {
        return samples.data() + ((y + border) * stride) + x + border;
    }
};

// AVM's feature buffers: lap rows are 32-bit words that hold each value twice, class rows
// hold 32-bit words.
struct AvmFeatures {
    int lap_stride; // in 16-bit units, as `gdf_lap_y_stride`
    int cls_stride;
    std::array<std::vector<uint16_t>, 4> lap;
    std::vector<uint32_t> cls;
    std::array<uint16_t*, 4> lap_ptrs{};

    AvmFeatures(int unit_width, int unit_height, bool garbage, std::mt19937& rng)
        : lap_stride(unit_width + 16)
        , cls_stride((unit_width / 2) + 16)
        , cls(static_cast<size_t>(((unit_height / 2) + 2) * cls_stride), 0) {
        for (size_t d = 0; d < lap.size(); ++d) {
            lap[d].assign(static_cast<size_t>(((unit_height / 2) + 2) * lap_stride), 0);
            lap_ptrs[d] = lap[d].data();
            if (garbage) {
                for (uint16_t& v : lap[d]) {
                    v = static_cast<uint16_t>(rng());
                }
            }
        }
        if (garbage) {
            for (uint32_t& v : cls) {
                v = static_cast<uint32_t>(rng());
            }
        }
    }
};

// Our feature buffers, one value per 2x2 group, with a stride that is not the width.
struct OurFeatures {
    int width;
    int height;
    ptrdiff_t stride;
    std::array<std::vector<Sample>, 4> lap;
    std::vector<uint8_t> cls;

    OurFeatures(int unit_width, int unit_height)
        : width(unit_width / 2)
        , height(unit_height / 2)
        , stride(width + 3)
        , cls(static_cast<size_t>(stride * height), 0xAA) {
        for (auto& plane : lap) {
            plane.assign(static_cast<size_t>(stride * height), 0xAAAA);
        }
    }

    [[nodiscard]] GdfFeatures views() {
        return {
            .lap =
                {
                    PlaneView{lap[0].data(), stride, width, height},
                    PlaneView{lap[1].data(), stride, width, height},
                    PlaneView{lap[2].data(), stride, width, height},
                    PlaneView{lap[3].data(), stride, width, height},
                },
            .cls = {cls.data(), stride, width, height},
        };
    }
};

void check_tables() {
    for (int k = 0; k < nyav2::gdf_rec_inputs; ++k) {
        for (int c = 0; c < 2; ++c) {
            CHECK(
                nyav2::gdf_coordinates_fwd[static_cast<size_t>(k)][static_cast<size_t>(c)]
                == gdf_guided_sample_coordinates_fwd[k][c]
            );
            CHECK(
                nyav2::gdf_coordinates_bwd[static_cast<size_t>(k)][static_cast<size_t>(c)]
                == gdf_guided_sample_coordinates_bwd[k][c]
            );
        }
    }
    for (int k = 0; k < nyav2::gdf_inputs; ++k) {
        CHECK(
            nyav2::gdf_vertical_masks[static_cast<size_t>(k)]
            == gdf_guided_sample_vertical_masks[k]
        );
        CHECK(
            nyav2::gdf_horizontal_masks[static_cast<size_t>(k)]
            == gdf_guided_sample_horizontal_masks[k]
        );
        CHECK(nyav2::gdf_mixed_masks[static_cast<size_t>(k)] == gdf_guided_sample_mixed_masks[k]);
    }
    CHECK(nyav2::gdf_rec_inputs == GDF_NET_INP_REC_NUM);
    CHECK(nyav2::gdf_grd_inputs == GDF_NET_INP_GRD_NUM);
    CHECK(nyav2::gdf_classes == GDF_TRAIN_CLS_NUM);
    CHECK(nyav2::gdf_lut_indices == GDF_NET_LUT_IDX_NUM);
    CHECK(nyav2::gdf_qp_count == GDF_TRAIN_QP_NUM);
    CHECK(nyav2::gdf_ref_dst_count - 1 == GDF_TRAIN_REFDST_NUM);
    CHECK(nyav2::gdf_intra_lut_size == GDF_NET_LUT_IDX_INTRA_MAX);
    CHECK(nyav2::gdf_inter_lut_size == GDF_NET_LUT_IDX_INTER_MAX);

    long compared = 0;
    auto const same = [&](auto const& ours, auto const& theirs) {
        static_assert(
            sizeof(theirs)
            == sizeof(typename std::remove_cvref_t<decltype(ours)>::value_type)
                   * std::tuple_size_v<std::remove_cvref_t<decltype(ours)>>
        );
        auto const* flat =
            reinterpret_cast<typename std::remove_cvref_t<decltype(ours)>::value_type const*>(
                &theirs
            );
        bool equal = true;
        for (size_t i = 0; i < ours.size(); ++i) {
            equal = equal && ours[i] == flat[i];
        }
        compared += static_cast<long>(ours.size());
        CHECK(equal);
    };
    same(nyav2::gdf_intra_alpha_table, ::gdf_intra_alpha_table);
    same(nyav2::gdf_inter_alpha_table, ::gdf_inter_alpha_table);
    same(nyav2::gdf_intra_weight_table, ::gdf_intra_weight_table);
    same(nyav2::gdf_inter_weight_table, ::gdf_inter_weight_table);
    same(nyav2::gdf_intra_bias_table, ::gdf_intra_bias_table);
    same(nyav2::gdf_inter_bias_table, ::gdf_inter_bias_table);
    same(nyav2::gdf_intra_error_table, ::gdf_intra_error_table);
    same(nyav2::gdf_inter_error_table, ::gdf_inter_error_table);
    CHECK(compared == 528 + 2640 + 1584 + 7920 + 72 + 360 + 24576 + 30000);

    // The accessors address the right slice, and the bias does not depend on the class (the
    // spec stores it once per index).
    for (int ref_dst = 0; ref_dst < nyav2::gdf_ref_dst_count; ++ref_dst) {
        for (int qp = 0; qp < nyav2::gdf_qp_count; ++qp) {
            int16_t const* alpha = ref_dst == 0 ? ::gdf_intra_alpha_table[qp]
                                                : ::gdf_inter_alpha_table[ref_dst - 1][qp];
            int16_t const* weight = ref_dst == 0 ? ::gdf_intra_weight_table[qp]
                                                 : ::gdf_inter_weight_table[ref_dst - 1][qp];
            int32_t const* bias =
                ref_dst == 0 ? ::gdf_intra_bias_table[qp] : ::gdf_inter_bias_table[ref_dst - 1][qp];
            int8_t const* error = ref_dst == 0 ? ::gdf_intra_error_table[qp]
                                               : ::gdf_inter_error_table[ref_dst - 1][qp];
            CHECK(nyav2::gdf_alpha(ref_dst, qp).data() == nyav2::gdf_alpha(ref_dst, qp).data());
            bool equal = true;
            for (size_t i = 0; i < nyav2::gdf_alpha(ref_dst, qp).size(); ++i) {
                equal = equal && nyav2::gdf_alpha(ref_dst, qp)[i] == alpha[i];
            }
            for (size_t i = 0; i < nyav2::gdf_weight(ref_dst, qp).size(); ++i) {
                equal = equal && nyav2::gdf_weight(ref_dst, qp)[i] == weight[i];
            }
            for (size_t i = 0; i < nyav2::gdf_bias(ref_dst, qp).size(); ++i) {
                equal = equal && nyav2::gdf_bias(ref_dst, qp)[i] == bias[i];
            }
            for (size_t i = 0; i < nyav2::gdf_error(ref_dst, qp).size(); ++i) {
                equal = equal && nyav2::gdf_error(ref_dst, qp)[i] == error[i];
            }
            CHECK(equal);
            CHECK(nyav2::gdf_error(ref_dst, qp).size() == (ref_dst == 0 ? 4096U : 1000U));
            for (size_t idx = 0; idx < nyav2::gdf_lut_indices; ++idx) {
                for (size_t cls = 1; cls < nyav2::gdf_classes; ++cls) {
                    CHECK(
                        nyav2::gdf_bias(ref_dst, qp)[(idx * nyav2::gdf_classes) + cls]
                        == nyav2::gdf_bias(ref_dst, qp)[idx * nyav2::gdf_classes]
                    );
                }
            }
        }
    }
}

// Same random reconstruction goes to AVM's feature kernel and ours. AVM's output buffers start
// zeroed and then full of garbage, to show that the result does not depend on their old
// contents.
void check_features(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        for (auto const& [width, height] : unit_sizes) {
            Window window(width, height);
            for (int kind = 0; kind < content_count; ++kind) {
                for (int round = 0; round < 6; ++round) {
                    fill_window(
                        window.samples,
                        window.stride,
                        width + (2 * border),
                        height + (2 * border),
                        depth,
                        static_cast<Content>(kind),
                        rng
                    );
                    OurFeatures ours(width, height);
                    nyav2::gdf_set_lap_and_cls_unit(window.view(), depth, ours.views());
                    for (bool const garbage : {false, true}) {
                        AvmFeatures theirs(width, height, garbage, rng);
                        // AVM starts one sample above and left of the unit.
                        ::gdf_set_lap_and_cls_unit_c(
                            0,
                            height,
                            0,
                            width,
                            window.at(-1, -1),
                            static_cast<int>(window.stride),
                            nyav2::bit_count(depth),
                            theirs.lap_ptrs.data(),
                            theirs.lap_stride,
                            theirs.cls.data(),
                            theirs.cls_stride
                        );
                        bool equal = true;
                        for (int row = 0; row < height / 2; ++row) {
                            for (int col = 0; col < width / 2; ++col) {
                                for (size_t d = 0; d < 4; ++d) {
                                    size_t const at =
                                        static_cast<size_t>((row * theirs.lap_stride) + (2 * col));
                                    Sample const mine =
                                        ours.lap[d][static_cast<size_t>((row * ours.stride) + col)];
                                    equal = equal && theirs.lap[d][at] == mine
                                            && theirs.lap[d][at + 1] == mine;
                                }
                                equal = equal
                                        && theirs.cls[static_cast<size_t>(
                                               (row * theirs.cls_stride) + col
                                           )]
                                               == ours.cls[static_cast<size_t>(
                                                   (row * ours.stride) + col
                                               )];
                            }
                        }
                        CHECK(equal);
                    }
                }
            }
        }
    }
}

// Random features go to both inference kernels, for every network and quantizer index. This
// reaches class and curvature values that real content seldom produces.
void check_inference(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        int const shift = 10 - std::min(nyav2::bit_count(depth), 10);
        for (auto const& [width, height] : unit_sizes) {
            Window window(width, height);
            int const half_w = width / 2;
            int const half_h = height / 2;
            for (int kind = 0; kind < content_count; ++kind) {
                fill_window(
                    window.samples,
                    window.stride,
                    width + (2 * border),
                    height + (2 * border),
                    depth,
                    static_cast<Content>(kind),
                    rng
                );
                for (int mode = 0; mode < 3; ++mode) {
                    // Features: real ones from the kernel, random ones, or the largest values.
                    OurFeatures ours(width, height);
                    AvmFeatures theirs(width, height, true, rng);
                    if (mode == 0) {
                        nyav2::gdf_set_lap_and_cls_unit(window.view(), depth, ours.views());
                    } else {
                        for (int row = 0; row < half_h; ++row) {
                            for (int col = 0; col < half_w; ++col) {
                                ours.cls[static_cast<size_t>((row * ours.stride) + col)] =
                                    static_cast<uint8_t>(below(rng, 4));
                                for (auto& plane : ours.lap) {
                                    uint32_t const value = mode == 1 ? below(rng, 65536) : 65535;
                                    plane[static_cast<size_t>((row * ours.stride) + col)] =
                                        static_cast<Sample>(value);
                                }
                            }
                        }
                    }
                    for (int row = 0; row < half_h; ++row) {
                        for (int col = 0; col < half_w; ++col) {
                            theirs.cls[static_cast<size_t>((row * theirs.cls_stride) + col)] =
                                ours.cls[static_cast<size_t>((row * ours.stride) + col)];
                            for (size_t d = 0; d < 4; ++d) {
                                size_t const at =
                                    static_cast<size_t>((row * theirs.lap_stride) + (2 * col));
                                theirs.lap[d][at] =
                                    ours.lap[d][static_cast<size_t>((row * ours.stride) + col)];
                                theirs.lap[d][at + 1] = theirs.lap[d][at];
                            }
                        }
                    }
                    for (int ref_dst = 0; ref_dst < nyav2::gdf_ref_dst_count; ++ref_dst) {
                        for (int qp = 0; qp < nyav2::gdf_qp_count; ++qp) {
                            ptrdiff_t const err_stride = width + 16;
                            std::vector<int16_t> their_err(
                                static_cast<size_t>(err_stride * height),
                                0x5A5A
                            );
                            std::vector<Residual> our_err(
                                static_cast<size_t>((width + 7) * height),
                                0x5A5A
                            );
                            ::gdf_inference_unit_c(
                                0,
                                height,
                                0,
                                width,
                                qp,
                                window.at(0, 0),
                                static_cast<int>(window.stride),
                                theirs.lap_ptrs.data(),
                                theirs.lap_stride,
                                theirs.cls.data(),
                                theirs.cls_stride,
                                their_err.data(),
                                static_cast<int>(err_stride),
                                shift,
                                ref_dst
                            );
                            nyav2::gdf_inference_unit(
                                window.view(),
                                depth,
                                qp,
                                ref_dst,
                                ConstGdfFeatures(ours.views()),
                                {our_err.data(), width + 7, width, height}
                            );
                            bool equal = true;
                            for (int y = 0; y < height; ++y) {
                                for (int x = 0; x < width; ++x) {
                                    equal = equal
                                            && their_err[static_cast<size_t>((y * err_stride) + x)]
                                                   == our_err[static_cast<size_t>(
                                                       (y * (width + 7)) + x
                                                   )];
                                }
                                // Nothing is written between rows.
                                for (int x = width; x < width + 7; ++x) {
                                    equal = equal
                                            && our_err[static_cast<size_t>((y * (width + 7)) + x)]
                                                   == 0x5A5A;
                                }
                            }
                            CHECK(equal);
                        }
                    }
                }
            }
        }
    }
}

void check_compensation(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        int const max = nyav2::max_sample(depth);
        int const err_shift = 12 - nyav2::bit_count(depth);
        for (auto const& [width, height] : unit_sizes) {
            for (int scale = 1; scale <= nyav2::gdf_max_pixel_scale; ++scale) {
                for (int mode = 0; mode < 5; ++mode) {
                    ptrdiff_t const rec_stride = width + 5;
                    ptrdiff_t const err_stride = width + 9;
                    std::vector<Sample> rec(static_cast<size_t>(rec_stride * height));
                    std::vector<int16_t> err(static_cast<size_t>(err_stride * height));
                    for (Sample& s : rec) {
                        // Every kind: mid range, either end of the range.
                        s = static_cast<Sample>(
                            mode == 1 ? 0
                            : mode == 2
                                ? max
                                : static_cast<int>(below(rng, static_cast<uint32_t>(max) + 1))
                        );
                    }
                    for (int16_t& e : err) {
                        e = static_cast<int16_t>(
                            mode == 3 ? (below(rng, 2) == 0 ? -128 : 127)
                                      : static_cast<int>(below(rng, 256)) - 128
                        );
                    }
                    std::vector<Sample> rec_theirs = rec;
                    std::vector<int16_t> err_theirs = err;
                    ::gdf_compensation_unit_c(
                        rec_theirs.data(),
                        static_cast<int>(rec_stride),
                        err_theirs.data(),
                        static_cast<int>(err_stride),
                        err_shift,
                        scale,
                        max,
                        height,
                        width
                    );
                    nyav2::gdf_compensation_unit(
                        {rec.data(), rec_stride, width, height},
                        {err.data(), err_stride, width, height},
                        depth,
                        scale
                    );
                    CHECK(rec == rec_theirs);
                }
            }
        }
    }
}

// The spec's process (7.20.5) written out literally for one unit, on the reconstruction, with
// tables from the spec's layout. Returns the filtered unit.
std::vector<Sample> spec_filter(
    Window const& window,
    BitDepth depth,
    int qp_idx,
    int ref_dst_idx,
    int pixel_scale,
    bool* sum_exceeds_16_bits
) {
    int const w = window.unit_width;
    int const h = window.unit_height;
    int const bit_depth = nyav2::bit_count(depth);
    auto const sample = [&](int x, int y) {
        return static_cast<int>(*window.at(y, x));
    };
    // grad[d][i][j] for i < h + 2, j < w + 2, at unit coordinates (j - 1, i - 1).
    std::vector<std::array<int, 4>> grad(static_cast<size_t>((h + 2) * (w + 2)));
    for (int i = 0; i < h + 2; ++i) {
        for (int j = 0; j < w + 2; ++j) {
            for (int d = 0; d < 4; ++d) {
                int const dx = d == 0 ? 0 : 1;
                int const dy = d == 0 ? 1 : d == 1 ? 0 : d == 2 ? 1 : -1;
                int const a = sample(j - 1 - dx, i - 1 - dy);
                int const b = sample(j - 1, i - 1);
                int const c = sample(j - 1 + dx, i - 1 + dy);
                grad[static_cast<size_t>((i * (w + 2)) + j)][static_cast<size_t>(d)] =
                    std::abs((b * 2) - a - c);
            }
        }
    }
    auto const grad_sum = [&](int d, int i, int j) {
        int total = 0;
        for (int i2 = 0; i2 < 4; ++i2) {
            for (int j2 = 0; j2 < 4; ++j2) {
                total += grad[static_cast<size_t>(((i + i2) * (w + 2)) + j + j2)]
                             [static_cast<size_t>(d)];
            }
        }
        return total;
    };
    std::vector<int> cls_of(static_cast<size_t>((h / 2) * (w / 2)));
    for (int i = 0; i < h / 2; ++i) {
        for (int j = 0; j < w / 2; ++j) {
            std::array<int, 4> str{};
            for (int d = 0; d < 4; ++d) {
                str[static_cast<size_t>(d)] = grad_sum(d, i * 2, j * 2);
                *sum_exceeds_16_bits = *sum_exceeds_16_bits || str[static_cast<size_t>(d)] > 65535;
            }
            int cls = str[0] > str[1] ? 0 : 1;
            cls |= str[2] > str[3] ? 0 : 2;
            cls_of[static_cast<size_t>((i * (w / 2)) + j)] = cls;
        }
    }
    int const scale = ref_dst_idx == 0 ? 8 : 5;
    std::vector<Sample> out(static_cast<size_t>(w * h));
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            int const cls = cls_of[static_cast<size_t>(((i >> 1) * (w / 2)) + (j >> 1))];
            std::array<int, 3> gdf_idx{};
            for (int k = 0; k < 22; ++k) {
                int const alpha =
                    nyav2::gdf_alpha(ref_dst_idx, qp_idx)[static_cast<size_t>((k * 4) + cls)];
                int comb = 0;
                if (k < 18) {
                    int const dy = nyav2::gdf_coordinates_bwd[static_cast<size_t>(k)][0];
                    int const dx = nyav2::gdf_coordinates_bwd[static_cast<size_t>(k)][1];
                    int const sample2 = sample(j, i);
                    int const above = std::clamp(
                        (sample(j - dx, i - dy) - sample2) * (1 << (10 - std::min(10, bit_depth))),
                        -alpha,
                        alpha
                    );
                    int const below_v = std::clamp(
                        (sample(j + dx, i + dy) - sample2) * (1 << (10 - std::min(10, bit_depth))),
                        -alpha,
                        alpha
                    );
                    comb = std::clamp(above + below_v, -512, 511);
                } else {
                    int v = grad_sum(k - 18, (i >> 1) << 1, (j >> 1) << 1);
                    v = bit_depth == 8 ? v >> 2 : v >> 4;
                    comb = std::min(v, alpha);
                }
                for (size_t idx = 0; idx < 3; ++idx) {
                    gdf_idx[idx] += comb
                                    * nyav2::gdf_weight(
                                        ref_dst_idx,
                                        qp_idx
                                    )[(idx * 88) + static_cast<size_t>((k * 4) + cls)];
                }
            }
            int pos = 0;
            for (size_t idx = 0; idx < 3; ++idx) {
                // The spec keeps one bias per index. AVM keeps one per class with equal values.
                int const product =
                    (gdf_idx[idx] + nyav2::gdf_bias(ref_dst_idx, qp_idx)[idx * 4]) * scale;
                int const v =
                    product >= 0 ? (product + (1 << 14)) >> 15 : -((-product + (1 << 14)) >> 15);
                pos = (pos * scale * 2) + std::clamp(v, -scale, scale - 1) + scale;
            }
            int const err = nyav2::gdf_error(ref_dst_idx, qp_idx)[static_cast<size_t>(pos)];
            int const scaled = err * pixel_scale;
            int const shift = 12 - bit_depth;
            int const rounded = shift == 0
                                    ? scaled
                                    : (scaled >= 0 ? (scaled + (1 << (shift - 1))) >> shift
                                                   : -((-scaled + (1 << (shift - 1))) >> shift));
            out[static_cast<size_t>((i * w) + j)] = static_cast<Sample>(
                std::clamp(sample(j, i) + rounded, 0, static_cast<int>(nyav2::max_sample(depth)))
            );
        }
    }
    return out;
}

// The three kernels in the order the frame driver calls them, against the spec's process. The
// spec does not reduce the curvature sums to 16 bits, AVM does at 12 bits: the two agree
// unless a sum exceeds 16 bits, which `spec_filter` reports and which is left out here. See
// Docs/avm-spec-divergences.md.
void check_against_spec(std::mt19937& rng) {
    long exceeded = 0;
    for (BitDepth const depth : depths) {
        for (auto const& [width, height] : unit_sizes) {
            Window window(width, height);
            for (int kind = 0; kind < content_count; ++kind) {
                fill_window(
                    window.samples,
                    window.stride,
                    width + (2 * border),
                    height + (2 * border),
                    depth,
                    static_cast<Content>(kind),
                    rng
                );
                for (int ref_dst : {0, 1, 3, 5}) {
                    int const qp = static_cast<int>(below(rng, 6));
                    int const pixel_scale = static_cast<int>(below(rng, 4)) + 1;
                    bool big = false;
                    std::vector<Sample> const expected =
                        spec_filter(window, depth, qp, ref_dst, pixel_scale, &big);
                    if (big) {
                        ++exceeded;
                        CHECK(nyav2::bit_count(depth) == 12);
                        continue;
                    }
                    OurFeatures features(width, height);
                    nyav2::gdf_set_lap_and_cls_unit(window.view(), depth, features.views());
                    std::vector<Residual> err(static_cast<size_t>(width * height));
                    nyav2::gdf_inference_unit(
                        window.view(),
                        depth,
                        qp,
                        ref_dst,
                        ConstGdfFeatures(features.views()),
                        {err.data(), width, width, height}
                    );
                    std::vector<Sample> got(static_cast<size_t>(width * height));
                    for (int y = 0; y < height; ++y) {
                        for (int x = 0; x < width; ++x) {
                            got[static_cast<size_t>((y * width) + x)] = *window.at(y, x);
                        }
                    }
                    nyav2::gdf_compensation_unit(
                        {got.data(), width, width, height},
                        {err.data(), width, width, height},
                        depth,
                        pixel_scale
                    );
                    CHECK(got == expected);
                }
            }
        }
    }
    // Checkerboards and noise at the largest amplitude do reach sums above 16 bits at 12 bits.
    CHECK(exceeded > 0);
}

} // namespace

int main() {
    std::mt19937 rng(0x6DF);
    check_tables();
    check_features(rng);
    check_inference(rng);
    check_compensation(rng);
    check_against_spec(rng);
    return check_result();
}
