#include "Filter/restoration_kernels.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/convolve.h"
#include "av2/common/quant_common.h"
#include "av2/common/restoration.h"
#include "avm_dsp/avm_dsp_common.h"
#include "config/av2_rtcd.h"

// No header declares this; it is a `T` symbol of libavm.a.
void apply_pc_wiener_highbd(
    uint16_t const* dgd,
    int width,
    int height,
    int stride,
    uint16_t* dst,
    int dst_stride,
    uint8_t const* tskip,
    int tskip_stride,
    uint8_t* wiener_class_id,
    int wiener_class_id_stride,
    bool is_uv,
    int bit_depth,
    bool classify_only,
    int16_t const (*pcwiener_filters_luma)[NUM_PC_WIENER_TAPS_LUMA],
    uint8_t const* filter_selector,
    PcwienerBuffers* buffers,
    bool tskip_zero_flag,
    const struct AV2Common* cm,
    MB_MODE_INFO** mbmi_ptr_procunit,
    int mi_stride,
    int ss_x,
    int ss_y,
    bool const* lossless_segment
);
}

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::NonsepTap;
using nyav2::PlaneView;
using nyav2::Sample;

constexpr std::array<BitDepth, 3> depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// ---------------------------------------------------------------------------------------
// Tables

template<size_t N>
void check_taps(std::array<NonsepTap, N> const& mine, int const (*avm)[3]) {
    for (size_t i = 0; i < N; ++i) {
        CHECK(mine[i].row == avm[i][NONSEP_ROW_ID]);
        CHECK(mine[i].col == avm[i][NONSEP_COL_ID]);
        CHECK(mine[i].pos == avm[i][NONSEP_BUF_POS]);
    }
}

void check_filter_params(bool is_uv) {
    WienernsFilterParameters const& avm = is_uv ? wienerns_filter_uv : wienerns_filter_y;
    NonsepFilterConfig const& avm_config = avm.nsfilter_config;
    nyav2::NonsepFilterConfig const mine = nyav2::wienerns_filter_config(is_uv);
    CHECK(mine.prec_bits == avm_config.prec_bits);
    CHECK(static_cast<int>(mine.taps.size()) == avm_config.num_pixels);
    CHECK(static_cast<int>(mine.taps2.size()) == avm_config.num_pixels2);
    CHECK(mine.subtract_center == (avm_config.subtract_center != 0));
    CHECK(avm_config.strict_bounds == 0);
    for (size_t i = 0; i < mine.taps.size(); ++i) {
        CHECK(mine.taps[i].row == avm_config.config[i][NONSEP_ROW_ID]);
        CHECK(mine.taps[i].col == avm_config.config[i][NONSEP_COL_ID]);
        CHECK(mine.taps[i].pos == avm_config.config[i][NONSEP_BUF_POS]);
    }
    for (size_t i = 0; i < mine.taps2.size(); ++i) {
        CHECK(mine.taps2[i].row == avm_config.config2[i][NONSEP_ROW_ID]);
        CHECK(mine.taps2[i].col == avm_config.config2[i][NONSEP_COL_ID]);
        CHECK(mine.taps2[i].pos == avm_config.config2[i][NONSEP_BUF_POS]);
    }

    std::span<nyav2::WienerNsCoeffRange const> const ranges =
        nyav2::wienerns_coeff_ranges(is_uv);
    CHECK(static_cast<int>(ranges.size()) == avm.ncoeffs);
    for (size_t i = 0; i < ranges.size(); ++i) {
        CHECK(ranges[i].bits == avm.coeffs[i][WIENERNS_BIT_ID]);
        CHECK(ranges[i].min == avm.coeffs[i][WIENERNS_MIN_ID]);
        CHECK(ranges[i].par == avm.coeffs[i][WIENERNS_PAR_ID]);
    }
    for (int subset = 0; subset < nyav2::wienerns_subsets; ++subset) {
        auto const row = nyav2::wienerns_subset(is_uv, subset);
        for (size_t i = 0; i < row.size(); ++i) {
            // AVM has no fourth chroma subset, and the spec leaves it empty.
            bool const present = subset < avm.nsubsets && static_cast<int>(i) < avm.ncoeffs
                                 && avm.subset_config[subset][i] != 0;
            CHECK((row[i] != 0) == present);
        }
    }
}

void check_wienerns_tables() {
    check_taps(nyav2::wienerns_taps_y, wienerns_simd_large_config_y);
    check_taps(nyav2::wienerns_taps_pc, wienerns_simd_config_y);
    check_taps(nyav2::wienerns_taps_uv_from_uv, wienerns_simd_config_uv_from_uv);
    check_taps(nyav2::wienerns_taps_uv_from_uvonly, wienerns_simd_config_uv_from_uvonly);
    check_taps(nyav2::wienerns_taps_uv_from_y, wienerns_simd_config_uv_from_y);
    check_filter_params(false);
    check_filter_params(true);
    CHECK(nyav2::wienerns_prec_bits == wienerns_filter_y.nsfilter_config.prec_bits);
    CHECK(nyav2::wienerns_prec_bits == wienerns_filter_uv.nsfilter_config.prec_bits);
    CHECK(nyav2::wienerns_taps_y_count == wienerns_filter_y.nsfilter_config.num_pixels);
    CHECK(nyav2::wienerns_taps_uv_count == wienerns_filter_uv.nsfilter_config.num_pixels);
    CHECK(nyav2::wienerns_coeffs_chroma == WIENERNS_SIGNALED_TAPS_MAX);

    // The configuration AVM runs after `adjust_filter_to_non_subtract_center`.
    for (bool const is_uv : {false, true}) {
        nyav2::NonsepFilterConfig const base = nyav2::wienerns_filter_config(is_uv);
        nyav2::NonsepFilterConfig const full = nyav2::wienerns_filter_config_with_center(is_uv);
        CHECK(!full.subtract_center);
        CHECK(full.taps.size() == base.taps.size() + 1);
        CHECK(full.taps.back().row == 0 && full.taps.back().col == 0);
        CHECK(full.taps2.empty() == base.taps2.empty());
        if (is_uv) {
            CHECK(full.taps2.size() == base.taps2.size() + 1);
            CHECK(full.taps2.back().row == 0 && full.taps2.back().col == 0);
        }
    }
}

void check_pc_wiener_tables() {
    using namespace nyav2;
    CHECK(pc_wiener_block_size == PC_WIENER_BLOCK_SIZE);
    CHECK(pc_wiener_num_features == NUM_PC_WIENER_FEATURES);
    CHECK(pc_wiener_coeffs == NUM_PC_WIENER_TAPS_LUMA);
    CHECK(pc_wiener_prec_bits == PC_WIENER_PREC_FILTER);
    CHECK(pc_wiener_prec_feature == PC_WIENER_PREC_FEATURE);
    CHECK(pc_wiener_lead == PC_WIENER_FEATURE_LEAD_LUMA);
    CHECK(pc_wiener_lag == PC_WIENER_FEATURE_LAG_LUMA);
    CHECK(pc_wiener_num_filters == NUM_PC_WIENER_FILTERS);
    CHECK(pc_wiener_lut_classes == NUM_PC_WIENER_LUT_CLASSES);
    CHECK(pc_wiener_lut_size == PC_WIENER_LUT_SIZE);
    CHECK(pc_wiener_max_width == RESTORATION_PROC_UNIT_SIZE);
    CHECK(
        pc_wiener_taps
        == static_cast<int>(sizeof(wienerns_simd_config_y) / sizeof(wienerns_simd_config_y[0]))
    );
    for (size_t i = 0; i < 4; ++i) {
        CHECK(pc_wiener_normalizer[i] == feature_normalizers_luma[i]);
        CHECK(pc_wiener_mode_offsets[i] == mode_offsets[i]);
        for (size_t k = 0; k < 3; ++k) {
            CHECK(pc_wiener_mode_weights[i][k] == mode_weights[i][k]);
        }
        // The class decision weighs the thresholds as 8^(3 - i) and drops 5 bits.
        CHECK(pc_wiener_thresholds[i] == (1 << (3 * (3 - static_cast<int>(i)))));
    }
    CHECK(pc_wiener_normalizer[4] == tskip_normalizer);
    CHECK(pc_wiener_threshold_shift == 5);

    for (int qindex = 0; qindex < 400; ++qindex) {
        CHECK(pc_wiener_filter_set_index(qindex) == get_filter_set_index(qindex, 0));
        CHECK(
            pc_wiener_filter_set_index(qindex)
            == get_filter_set_index(qindex / 2, qindex - (qindex / 2))
        );
    }
    for (int set = 0; set < pc_wiener_filter_sets; ++set) {
        int16_t const(*avm_filters)[NUM_PC_WIENER_TAPS_LUMA] = get_filter_set(set);
        auto const filters = pc_wiener_filter_set(set);
        for (size_t f = 0; f < NUM_PC_WIENER_FILTERS; ++f) {
            for (size_t k = 0; k < NUM_PC_WIENER_TAPS_LUMA; ++k) {
                CHECK(filters[(f * NUM_PC_WIENER_TAPS_LUMA) + k] == avm_filters[f][k]);
            }
        }
        uint8_t const* const avm_selector = get_filter_selector(set);
        auto const selector = pc_wiener_filter_selector(set);
        for (size_t c = 0; c < NUM_PC_WIENER_LUT_CLASSES; ++c) {
            CHECK(selector[c] == avm_selector[c]);
        }
        for (int const classes : {1, 2, 3, 4, 6, 8, 12, 16}) {
            uint8_t const* const avm_sub = get_pc_wiener_sub_classifier(classes, set);
            auto const sub = pc_wiener_sub_classifier(classes, set);
            for (size_t c = 0; c < NUM_PC_WIENER_LUT_CLASSES; ++c) {
                CHECK(sub[c] == avm_sub[c]);
            }
        }
    }
    for (size_t i = 0; i < PC_WIENER_LUT_SIZE; ++i) {
        CHECK(pc_wiener_lut_to_class[i] == pc_wiener_lut_to_class_index[i]);
    }
    for (int classes : {1, 2, 3, 4, 6, 8, 12, 16}) {
        CHECK(nyav2::encode_num_filter_classes(classes) == ::encode_num_filter_classes(classes));
    }
    for (int code = 0; code < 8; ++code) {
        CHECK(nyav2::decode_num_filter_classes(code) == ::decode_num_filter_classes(code));
    }
}

// ---------------------------------------------------------------------------------------
// Non-separable convolution

// Rows of three ints, as AVM stores a tap list.
std::vector<int> avm_taps(std::span<NonsepTap const> taps) {
    std::vector<int> flat;
    for (NonsepTap const& tap : taps) {
        flat.insert(flat.end(), {tap.row, tap.col, tap.pos});
    }
    return flat;
}

// One filter configuration the kernels see, with the symmetry flags AVM selects its kernel
// from.
struct ConvolveCase {
    std::string_view name;
    nyav2::NonsepFilterConfig config;
    int asymmetric = 0;
    int asymmetric2 = 0;
    bool dual = false;
    bool is_uv = false;
};

std::vector<ConvolveCase> convolve_cases() {
    std::vector<ConvolveCase> cases;
    for (bool const is_uv : {false, true}) {
        nyav2::NonsepFilterConfig const sub = nyav2::wienerns_filter_config(is_uv);
        nyav2::NonsepFilterConfig const full = nyav2::wienerns_filter_config_with_center(is_uv);
        int const asym2 = is_uv ? static_cast<int>(sub.taps2.size()) : 0;
        cases.push_back(
            {is_uv ? "uv subtract center" : "luma subtract center", sub, 0, asym2, is_uv, is_uv}
        );
        cases.push_back(
            {is_uv ? "uv with center" : "luma with center", full, 0, asym2, is_uv, is_uv}
        );
    }
    // Luma taps plus the center tap, kept as an offset.
    nyav2::NonsepFilterConfig luma_offset = nyav2::wienerns_filter_config(false);
    luma_offset.taps = std::span{nyav2::wienerns_taps_y};
    cases.push_back({"luma subtract center with offset tap", luma_offset, 0, 0, false, false});
    cases.push_back({"pc wiener", nyav2::pc_wiener_filter_config(), 0, 0, false, false});
    // Chroma on chroma only (the encoder's single-plane filter).
    nyav2::NonsepFilterConfig uv_only = nyav2::wienerns_filter_config(true);
    uv_only.taps2 = {};
    cases.push_back({"uv only subtract center", uv_only, 0, 0, false, true});
    uv_only.subtract_center = false;
    uv_only.taps = std::span{nyav2::wienerns_taps_uv_from_uvonly};
    cases.push_back({"uv only with center", uv_only, 0, 0, false, true});
    // The same sums through AVM's kernels for partly or fully asymmetric filters.
    nyav2::NonsepFilterConfig mixed = nyav2::pc_wiener_filter_config();
    cases.push_back({"mixed symmetric", mixed, 6, 0, false, false});
    mixed.subtract_center = true;
    mixed.taps = std::span{nyav2::wienerns_taps_pc}.first(24);
    cases.push_back({"asymmetric subtract center", mixed, 6, 0, false, false});
    nyav2::NonsepFilterConfig dual_general = nyav2::wienerns_filter_config(true);
    cases.push_back({"uv general dual", dual_general, 4, 0, true, true});
    dual_general = nyav2::wienerns_filter_config_with_center(true);
    cases.push_back({"uv general dual with center", dual_general, 2, 4, true, true});
    return cases;
}

struct AvmConfig {
    std::vector<int> taps;
    std::vector<int> taps2;
    NonsepFilterConfig config{};

    explicit AvmConfig(ConvolveCase const& c)
        : taps(avm_taps(c.config.taps))
        , taps2(avm_taps(c.config.taps2)) {
        config.prec_bits = c.config.prec_bits;
        config.num_pixels = static_cast<int>(c.config.taps.size());
        config.num_pixels2 = static_cast<int>(c.config.taps2.size());
        config.config = reinterpret_cast<int const(*)[3]>(taps.data());
        config.config2 = reinterpret_cast<int const(*)[3]>(taps2.data());
        config.strict_bounds = 0;
        config.subtract_center = c.config.subtract_center ? 1 : 0;
        config.asymmetric = c.asymmetric;
        config.asymmetric2 = c.asymmetric2;
    }
};

// Plane with room for a block and the widest reach of any tap.
constexpr int plane_stride = 32;
constexpr int plane_rows = 32;
constexpr int block_origin = 12;
constexpr int dst_stride = 16;

enum class Content : uint8_t {
    Noise,
    Extreme,
    Flat,
    Level,
    Count
};

void fill_plane(std::vector<Sample>& plane, BitDepth depth, Content content, std::mt19937& rng) {
    Sample const peak = nyav2::max_sample(depth);
    int const bits = static_cast<int>(rng() % static_cast<unsigned>(nyav2::bit_count(depth))) + 1;
    auto const level = static_cast<int>(rng() % (static_cast<unsigned>(peak) + 1U));
    for (size_t i = 0; i < plane.size(); ++i) {
        switch (content) {
        case Content::Noise:
            plane[i] = static_cast<Sample>(rng() % (static_cast<unsigned>(peak) + 1U));
            break;
        case Content::Extreme:
            plane[i] = (rng() & 1U) != 0 ? peak : Sample{0};
            break;
        case Content::Flat:
            plane[i] = static_cast<Sample>(level);
            break;
        case Content::Level:
        case Content::Count:
            plane[i] = static_cast<Sample>(std::min(
                static_cast<int>(rng() & ((1U << bits) - 1U)) + level,
                static_cast<int>(peak)
            ));
            break;
        }
    }
}

enum class Coefficients : uint8_t {
    Random,
    Minimum,
    Maximum,
    Mixed,
    Count
};

// Coefficients inside the signalled range of each tap, at its limits or inside it. Taps with no
// signalled range (the center taps) take any value that fits the filter precision.
std::vector<int16_t> make_filter(bool is_uv, Coefficients mode, std::mt19937& rng) {
    constexpr size_t size = 24;
    std::vector<int16_t> filter(size, 0);
    auto const ranges = nyav2::wienerns_coeff_ranges(is_uv);
    for (size_t pos = 0; pos < size; ++pos) {
        int low = -256;
        int high = 255;
        if (pos < ranges.size()) {
            low = ranges[pos].min;
            high = ranges[pos].min + (1 << ranges[pos].bits) - 1;
        }
        int value = low + static_cast<int>(rng() % static_cast<unsigned>(high - low + 1));
        if (mode == Coefficients::Minimum || (mode == Coefficients::Mixed && (rng() & 1U) != 0)) {
            value = low;
        } else if (mode == Coefficients::Maximum || mode == Coefficients::Mixed) {
            value = high;
        }
        filter[pos] = static_cast<int16_t>(value);
    }
    return filter;
}

void check_convolve_case(ConvolveCase const& c, std::mt19937& rng) {
    AvmConfig const avm(c);
    std::vector<Sample> plane(plane_rows * plane_stride);
    std::vector<Sample> plane2(plane_rows * plane_stride);
    std::array<Sample, dst_stride * 8> ref_dst{};
    std::array<Sample, dst_stride * 8> got_dst{};
    for (BitDepth const depth : depths) {
        for (int round = 0; round < 48; ++round) {
            auto const content = static_cast<Content>(round % 4);
            auto const mode = static_cast<Coefficients>((round / 4) % 4);
            fill_plane(plane, depth, content, rng);
            fill_plane(plane2, depth, static_cast<Content>((round + 1) % 4), rng);
            std::vector<int16_t> const filter = make_filter(c.is_uv, mode, rng);
            Sample const* const origin =
                plane.data() + (block_origin * plane_stride) + block_origin;
            Sample const* const origin2 =
                plane2.data() + (block_origin * plane_stride) + block_origin;
            for (int width = 1; width <= 8; width += width < 4 ? 1 : 2) {
                int const height = std::clamp(static_cast<int>(rng() % 8U) + 1, 1, 8);
                ref_dst.fill(0xBEEF);
                got_dst.fill(0xBEEF);
                int const bd = nyav2::bit_count(depth);
                if (c.dual) {
                    av2_convolve_nonsep_dual_highbd(
                        origin,
                        width,
                        height,
                        plane_stride,
                        origin2,
                        plane_stride,
                        &avm.config,
                        filter.data(),
                        ref_dst.data(),
                        dst_stride,
                        bd
                    );
                    nyav2::convolve_nonsep_dual(
                        {got_dst.data(), dst_stride, width, height},
                        {origin, plane_stride, width, height},
                        {origin2, plane_stride, width, height},
                        c.config,
                        filter,
                        depth
                    );
                } else if (width <= 4 && height <= 4 && (round & 1) != 0) {
                    av2_convolve_nonsep_blk4x4_highbd(
                        origin,
                        width,
                        height,
                        plane_stride,
                        &avm.config,
                        filter.data(),
                        ref_dst.data(),
                        dst_stride,
                        bd
                    );
                    nyav2::convolve_nonsep(
                        {got_dst.data(), dst_stride, width, height},
                        {origin, plane_stride, width, height},
                        c.config,
                        filter,
                        depth
                    );
                } else {
                    av2_convolve_nonsep_blk8x8_highbd(
                        origin,
                        width,
                        height,
                        plane_stride,
                        &avm.config,
                        filter.data(),
                        ref_dst.data(),
                        dst_stride,
                        bd
                    );
                    nyav2::convolve_nonsep(
                        {got_dst.data(), dst_stride, width, height},
                        {origin, plane_stride, width, height},
                        c.config,
                        filter,
                        depth
                    );
                }
                if (got_dst != ref_dst) {
                    std::println(
                        stderr,
                        "convolve mismatch: {} depth {} round {} width {} height {}",
                        c.name,
                        bd,
                        round,
                        width,
                        height
                    );
                }
                CHECK(got_dst == ref_dst);
            }
        }
    }
}

void check_convolve(std::mt19937& rng) {
    for (ConvolveCase const& c : convolve_cases()) {
        check_convolve_case(c, rng);
    }
}

// Reach of every filter the decoder runs, against what the test plane provides.
void check_reach() {
    for (ConvolveCase const& c : convolve_cases()) {
        nyav2::NonsepReach const reach = nyav2::nonsep_reach(c.config.taps);
        CHECK(reach.rows <= 4 && reach.cols <= 4);
        nyav2::NonsepReach const reach2 = nyav2::nonsep_reach(c.config.taps2);
        CHECK(reach2.rows <= 2 && reach2.cols <= 2);
    }
    nyav2::NonsepReach const luma = nyav2::nonsep_reach(nyav2::wienerns_taps_y);
    CHECK(luma.rows == 4 && luma.cols == 4);
}

// ---------------------------------------------------------------------------------------
// Luma downsampling for the cross-component taps

void check_downsample(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        for (int round = 0; round < 40; ++round) {
            constexpr int src_stride = 40;
            std::vector<Sample> src(static_cast<size_t>(src_stride * 40));
            fill_plane(src, depth, static_cast<Content>(round % 4), rng);
            int const width = (static_cast<int>(rng() % 8U) + 1) * 2;
            int const height = (static_cast<int>(rng() % 8U) + 1) * 2;
            std::vector<Sample> ref(static_cast<size_t>(width * height));
            std::vector<Sample> got(ref.size());
            for (int ds_type = 0; ds_type < 4; ++ds_type) {
                calc_wienerns_ds_luma_420_c(
                    src.data(),
                    src_stride,
                    ref.data(),
                    width,
                    ds_type,
                    height,
                    width,
                    1,
                    1,
                    0
                );
                nyav2::wienerns_downsample_luma(
                    {got.data(), width, width, height},
                    {src.data(), src_stride, 2 * width, 2 * height},
                    ds_type,
                    1,
                    1
                );
                CHECK(got == ref);
            }
            // Other subsamplings take the top left sample of each group, as AVM's
            // make_wienerns_ds_luma does.
            for (auto const& [ss_x, ss_y] : {std::pair{0, 0}, std::pair{1, 0}, std::pair{0, 1}}) {
                for (int r = 0; r < height; ++r) {
                    for (int c = 0; c < width; ++c) {
                        ref[static_cast<size_t>((r * width) + c)] = src[static_cast<size_t>(
                            ((1 + ss_y) * r * src_stride) + ((1 + ss_x) * c)
                        )];
                    }
                }
                nyav2::wienerns_downsample_luma(
                    {got.data(), width, width, height},
                    {src.data(), src_stride, 2 * width, 2 * height},
                    round % 4,
                    ss_x,
                    ss_y
                );
                CHECK(got == ref);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Pixel classified Wiener filter

// Largest quantizer index of a bit depth (AVM MAXQ_8_BITS, MAXQ_10_BITS and MAXQ).
int max_qindex(BitDepth depth) {
    return depth == BitDepth::Eight ? 255 : depth == BitDepth::Ten ? 303 : 351;
}

// AVM's `fill_qval_given_tskip_lut` and `get_qstep` are static, so the test carries their
// source. Only the quantizer step comes from AVM's library.
void avm_fill_qval_lut(int qindex, int bit_depth, int lut[256][NUM_PC_WIENER_FEATURES]) {
    int qstep_shift = 0;
    int qstep = av2_ac_quant_QTX(qindex, 0, 0, static_cast<avm_bit_depth_t>(bit_depth));
    qstep_shift = ((bit_depth - 8) + 2) + QUANT_TABLE_BITS;
    qstep_shift += 8;
    int const bit_depth_shift = bit_depth - 8;
    if (bit_depth_shift != 0) {
        qstep = ROUND_POWER_OF_TWO_SIGNED(qstep, bit_depth_shift);
        qstep_shift -= bit_depth_shift;
    }
    int const tskip_shift = 8;
    int const diff_shift = qstep_shift - tskip_shift;
    for (int tskip = 0; tskip < 255; ++tskip) {
        int const tskip_shifted = tskip * (1 << diff_shift);
        int const tskip_qstep_prod = ROUND_POWER_OF_TWO_SIGNED(tskip * qstep, tskip_shift);
        for (int i = 0; i < NUM_PC_WIENER_FEATURES; ++i) {
            int32_t qval = (mode_weights[i][0] * tskip_shifted) + (mode_weights[i][1] * qstep)
                           + (mode_weights[i][2] * tskip_qstep_prod);
            qval = ROUND_POWER_OF_TWO_SIGNED(qval, qstep_shift);
            qval += mode_offsets[i];
            lut[tskip][i] = 255 * qval;
        }
    }
}

void check_qval_lut() {
    for (BitDepth const depth : depths) {
        int const bd = nyav2::bit_count(depth);
        for (int qindex = 0; qindex <= max_qindex(depth); ++qindex) {
            int avm[256][NUM_PC_WIENER_FEATURES] = {};
            avm_fill_qval_lut(qindex, bd, avm);
            int const qstep = av2_ac_quant_QTX(qindex, 0, 0, static_cast<avm_bit_depth_t>(bd));
            nyav2::PcWienerQvalLut const mine = nyav2::make_pc_wiener_qval_lut(qstep, depth);
            for (size_t t = 0; t < 255; ++t) {
                for (size_t i = 0; i < NUM_PC_WIENER_FEATURES; ++i) {
                    CHECK(mine.value[t][i] == avm[t][i]);
                }
            }
        }
    }
}

// Line buffers for `apply_pc_wiener_highbd`, sized as AVM allocates them for a 64-wide unit.
struct AvmPcBuffers {
    std::vector<std::vector<int16_t>> lines;
    std::vector<std::vector<int>> sums;
    std::vector<int8_t> tskip_sum;
    PcwienerBuffers buffers{};

    AvmPcBuffers() {
        int const width = RESTORATION_PROC_UNIT_SIZE + MAX_FEATURE_LENGTH - 1;
        buffers.buffer_width = width;
        lines.assign(
            NUM_FEATURE_LINE_BUFFERS,
            std::vector<int16_t>(static_cast<size_t>(width) + 16)
        );
        sums.assign(NUM_PC_WIENER_FEATURES, std::vector<int>(static_cast<size_t>(width) + 16));
        tskip_sum.assign(static_cast<size_t>(width) + 16, 0);
        for (size_t i = 0; i < lines.size(); ++i) {
            buffers.feature_line_buffers[i] = lines[i].data();
        }
        for (size_t i = 0; i < sums.size(); ++i) {
            buffers.feature_sum_buffers[i] = sums[i].data();
        }
        buffers.tskip_sum_buffer = tskip_sum.data();
    }
};

// A region of the luma plane with room for the samples the classifier reads around it.
struct Region {
    static constexpr int margin = 8;
    static constexpr int stride = 96;
    std::vector<Sample> plane;
    int width = 0;
    int height = 0;

    Region(int width_in, int height_in)
        : plane(static_cast<size_t>(stride * (height_in + (2 * margin))), 0)
        , width(width_in)
        , height(height_in) {}

    [[nodiscard]] Sample* origin() {
        return plane.data() + (margin * stride) + margin;
    }
};

void fill_region(Region& region, BitDepth depth, int variant, std::mt19937& rng) {
    Sample const peak = nyav2::max_sample(depth);
    int const bits =
        (static_cast<int>(rng() % static_cast<unsigned>(nyav2::bit_count(depth)))) + 1;
    auto const level = static_cast<int>(rng() % (static_cast<unsigned>(peak) + 1U));
    int const slope = static_cast<int>(rng() % 5U);
    for (size_t i = 0; i < region.plane.size(); ++i) {
        int value = 0;
        if (variant % 3 == 0) {
            value = static_cast<int>(rng() & ((1U << bits) - 1U)) + level;
        } else if (variant % 3 == 1) {
            value = level + (slope * static_cast<int>(i % Region::stride))
                    + static_cast<int>(rng() & ((1U << (bits / 2)) - 1U));
        } else {
            value = (rng() & 1U) != 0 ? peak : 0;
        }
        region.plane[i] = static_cast<Sample>(std::clamp(value, 0, static_cast<int>(peak)));
    }
}

void check_pc_wiener_region(
    int width,
    int height,
    BitDepth depth,
    int variant,
    std::mt19937& rng,
    std::set<int>& seen_classes
) {
    AvmPcBuffers avm_buffers;
    Region region(width, height);
    fill_region(region, depth, variant, rng);
    int const blocks_w = width / 4;
    int const blocks_h = height / 4;
    std::vector<uint8_t> tskip(static_cast<size_t>(blocks_w * blocks_h));
    unsigned const density = rng() % 4U;
    for (uint8_t& t : tskip) {
        t = density == 0 ? 0 : static_cast<uint8_t>(rng() % (density + 1U) != 0 ? 1 : 0);
    }
    bool const tskip_zero = std::ranges::all_of(tskip, [](uint8_t t) {
        return t == 0;
    });

    int const bd = nyav2::bit_count(depth);
    int const qindex = static_cast<int>(rng() % static_cast<unsigned>(max_qindex(depth) + 1));
    avm_fill_qval_lut(qindex, bd, avm_buffers.buffers.qval_given_tskip_lut);
    nyav2::PcWienerQvalLut const lut = nyav2::make_pc_wiener_qval_lut(
        av2_ac_quant_QTX(qindex, 0, 0, static_cast<avm_bit_depth_t>(bd)),
        depth
    );

    std::vector<uint8_t> ref_classes(tskip.size(), 0xFF);
    std::vector<Sample> ref_dst(static_cast<size_t>(Region::stride * height), 0xBEEF);
    apply_pc_wiener_highbd(
        region.origin(),
        width,
        height,
        Region::stride,
        ref_dst.data(),
        Region::stride,
        tskip.data(),
        blocks_w,
        ref_classes.data(),
        blocks_w,
        false,
        bd,
        true,
        nullptr,
        nullptr,
        &avm_buffers.buffers,
        tskip_zero,
        nullptr,
        nullptr,
        0,
        0,
        0,
        nullptr
    );

    std::vector<uint8_t> got_classes(tskip.size(), 0xFF);
    nyav2::pc_wiener_classify(
        {got_classes.data(), blocks_w, blocks_w, blocks_h},
        {region.origin(), Region::stride, width, height},
        {tskip.data(), blocks_w, blocks_w, blocks_h},
        lut,
        depth
    );
    if (got_classes != ref_classes) {
        std::println(
            stderr,
            "classify mismatch: {}x{} depth {} variant {}",
            width,
            height,
            bd,
            variant
        );
    }
    CHECK(got_classes == ref_classes);
    seen_classes.insert(ref_classes.begin(), ref_classes.end());

    // Filtering with the classes AVM found, through every filter set.
    int const set_index = get_filter_set_index(qindex, 0);
    CHECK(set_index == nyav2::pc_wiener_filter_set_index(qindex));
    std::vector<uint8_t> classes2(tskip.size(), 0);
    apply_pc_wiener_highbd(
        region.origin(),
        width,
        height,
        Region::stride,
        ref_dst.data(),
        Region::stride,
        tskip.data(),
        blocks_w,
        classes2.data(),
        blocks_w,
        false,
        bd,
        false,
        get_filter_set(set_index),
        get_filter_selector(set_index),
        &avm_buffers.buffers,
        tskip_zero,
        nullptr,
        nullptr,
        0,
        0,
        0,
        nullptr
    );
    CHECK(classes2 == ref_classes);
    std::vector<Sample> got_dst(ref_dst.size(), 0xBEEF);
    nyav2::pc_wiener_filter(
        {got_dst.data(), Region::stride, width, height},
        {region.origin(), Region::stride, width, height},
        {ref_classes.data(), blocks_w, blocks_w, blocks_h},
        set_index,
        depth
    );
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            size_t const i = static_cast<size_t>((r * Region::stride) + c);
            if (got_dst[i] != ref_dst[i]) {
                std::println(
                    stderr,
                    "filter mismatch: {}x{} depth {} variant {} at {},{}",
                    width,
                    height,
                    bd,
                    variant,
                    r,
                    c
                );
                ++check_failures();
                return;
            }
        }
    }
}

void check_pc_wiener(std::mt19937& rng) {
    std::set<int> seen_classes;
    for (BitDepth const depth : depths) {
        for (int round = 0; round < 1500; ++round) {
            int const width = round % 5 == 0 ? 64 : (static_cast<int>(rng() % 16U) + 1) * 4;
            int const height = (static_cast<int>(rng() % 18U) + 1) * 4;
            check_pc_wiener_region(width, height, depth, round, rng, seen_classes);
        }
    }
    // Random textures should reach most of the 256 classes.
    CHECK(seen_classes.size() > 200);
    std::println("pc wiener classes seen: {}", seen_classes.size());
}

} // namespace

int main() {
    // AVM picks its kernels at run time. Pin the portable C ones before the first call.
    setenv("AVM_SIMD_CAPS", "0", 1);
    av2_rtcd();
    std::mt19937 rng(20260601);
    check_wienerns_tables();
    check_pc_wiener_tables();
    check_reach();
    check_convolve(rng);
    check_downsample(rng);
    check_qval_lut();
    check_pc_wiener(rng);
    return check_result();
}
