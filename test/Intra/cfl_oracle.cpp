#include "Common/picture.hpp"
#include "Common/tx_size.hpp"
#include "Intra/cfl.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "av2/common/cfl.h"
#include "config/av2_rtcd.h"

// Not in a public header; it is a `T` symbol of libavm.a.
void av2_cfl_predict_hbd_c(
    int16_t const* ac_buf_q3,
    uint16_t* dst,
    int dst_stride,
    int alpha_q3,
    int bit_depth,
    int width,
    int height
);
}

namespace {

using nyav2::BitDepth;
using nyav2::CflAcView;
using nyav2::CflFilter;
using nyav2::CflPlane;
using nyav2::ChromaFormat;
using nyav2::ConstCflAcView;
using nyav2::ConstPlaneView;
using nyav2::PlaneView;
using nyav2::Sample;
using nyav2::TxSize;

constexpr uint16_t guard = 0xBEEF;
constexpr int avm_line = CFL_BUF_LINE;

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
constexpr std::array<ChromaFormat, 3> formats =
    {ChromaFormat::Yuv420, ChromaFormat::Yuv422, ChromaFormat::Yuv444};
constexpr std::array<CflFilter, 3> filters =
    {CflFilter::Default, CflFilter::Filter121, CflFilter::Colocated};

struct Size {
    int w;
    int h;
    bool is_tx; // one of the 25 transform sizes, which AVM has per-size functions for
    TxSize tx;
};

// The 25 transform sizes, then the luma partitions of 128 samples that `cfl_store` also handles.
std::vector<Size> all_sizes() {
    std::vector<Size> sizes;
    for (size_t i = 0; i < nyav2::tx_size_count; ++i) {
        auto const tx = static_cast<TxSize>(i);
        sizes.push_back({nyav2::tx_width(tx), nyav2::tx_height(tx), true, tx});
    }
    sizes.push_back({128, 128, false, TxSize::Invalid});
    sizes.push_back({128, 64, false, TxSize::Invalid});
    sizes.push_back({64, 128, false, TxSize::Invalid});
    return sizes;
}

int max_of(BitDepth depth) {
    return static_cast<int>(nyav2::max_sample(depth));
}

// Pattern 0..4 are fixed extremes, 5..7 are random extremes, the rest random in range.
constexpr int pattern_count = 14;

int draw(int pattern, int x, int y, int max, std::mt19937& rng) {
    switch (pattern) {
    case 0:
        return 0;
    case 1:
        return max;
    case 2:
        return ((x + y) & 1) != 0 ? max : 0;
    case 3:
        return (y & 1) != 0 ? max : 0;
    case 4:
        return (x & 1) != 0 ? max : 0;
    case 5:
    case 6:
    case 7:
        return (rng() & 1U) != 0 ? max : 0;
    default:
        return static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
    }
}

// A zeroed AVM decoder block context. MACROBLOCKD is large, so it lives on the heap.
struct AvmBlock {
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mi = &mbmi;

    AvmBlock() {
        xd->mi = &mi;
    }

    // Back to the zeroed state in place. A fresh allocation per case costs mmap and page faults
    // for every one of the thousands of cases, which a sanitizer makes far worse.
    void reset() {
        std::memset(xd.get(), 0, sizeof(MACROBLOCKD));
        mbmi = MB_MODE_INFO{};
        xd->mi = &mi;
    }
};

// ---------------------------------------------------------------------------------------------
// subsample_luma

// Spec 7.13.5, array L, transcribed: `frame` is the luma plane, the block starts at luma sample
// (x0, y0). Returns the block's L values.
constexpr int spec_filters_420[3][3][3] = {
    {{0, 0, 0}, {0, 2, 2}, {0, 2, 2}},
    {{0, 0, 0}, {1, 2, 1}, {1, 2, 1}},
    {{0, 1, 0}, {1, 4, 1}, {0, 1, 0}},
};
constexpr int spec_filters_422[3][3] = {{0, 4, 4}, {2, 4, 2}, {0, 8, 0}};

std::vector<int> spec_luma(
    std::vector<Sample> const& frame,
    int frame_stride,
    int x0,
    int y0,
    int w_chroma,
    int h_chroma,
    ChromaFormat format,
    int filter_index
) {
    int const sub_x = nyav2::subsampling_x(format);
    int const sub_y = nyav2::subsampling_y(format);
    int const start_x = x0 >> sub_x;
    int const start_y = y0 >> sub_y;
    std::vector<int> out(static_cast<size_t>(w_chroma * h_chroma));
    for (int i = 0; i < h_chroma; ++i) {
        int const luma_y = (start_y + i) << sub_y;
        bool const clamp_y = i == 0 || luma_y % 64 == 0;
        for (int j = 0; j < w_chroma; ++j) {
            int const luma_x = (start_x + j) << sub_x;
            bool const clamp_x = j == 0 || luma_x % 64 == 0;
            int t = 0;
            for (int dy = -sub_y; dy <= sub_y; ++dy) {
                for (int dx = -sub_x; dx <= sub_x; ++dx) {
                    int const yy = luma_y + (clamp_y ? std::max(dy, 0) : dy);
                    int const xx = luma_x + (clamp_x ? std::max(dx, 0) : dx);
                    int const v = frame[static_cast<size_t>((yy * frame_stride) + xx)];
                    if (sub_x != 0 && sub_y != 0) {
                        t += spec_filters_420[filter_index][dy + sub_y][dx + sub_x] * v;
                    } else if (sub_x != 0) {
                        t += spec_filters_422[filter_index][dx + sub_x] * v;
                    } else {
                        t = 8 * v;
                    }
                }
            }
            out[static_cast<size_t>((i * w_chroma) + j)] = t;
        }
    }
    return out;
}

using Output = std::vector<uint16_t>; // AVM layout: CFL_BUF_LINE stride

// Every AVM function that reaches the kernel for this configuration.
std::vector<Output> avm_subsample(
    Size s,
    ChromaFormat format,
    CflFilter filter,
    std::vector<Sample> const& in,
    ptrdiff_t stride,
    int sub_x,
    int sub_y
) {
    std::vector<Output> results;
    auto const fresh = [] {
        return Output(static_cast<size_t>(avm_line * avm_line), guard);
    };
    auto const filter_type = static_cast<int>(filter);

    // The generic functions AVM exports.
    {
        Output out = fresh();
        bool have = true;
        if (format == ChromaFormat::Yuv444) {
            cfl_luma_subsampling_444_hbd_c(
                in.data(),
                static_cast<int>(stride),
                out.data(),
                s.w,
                s.h
            );
        } else if (format == ChromaFormat::Yuv422) {
            cfl_adaptive_luma_subsampling_422_hbd_c(
                in.data(),
                static_cast<int>(stride),
                out.data(),
                s.w,
                s.h,
                filter_type
            );
        } else if (filter == CflFilter::Filter121) {
            cfl_luma_subsampling_420_hbd_121_c(
                in.data(),
                static_cast<int>(stride),
                out.data(),
                s.w,
                s.h
            );
        } else if (filter == CflFilter::Colocated) {
            cfl_luma_subsampling_420_hbd_colocated_c(
                in.data(),
                static_cast<int>(stride),
                out.data(),
                s.w,
                s.h
            );
        } else {
            have = false; // the plain 4:2:0 kernel is static; see the per-size and cfl_store paths
        }
        if (have) {
            results.push_back(std::move(out));
        }
    }
    // Spec index 3 means the default filter; AVM's else branches take it.
    if (filter == CflFilter::Default && format == ChromaFormat::Yuv422) {
        Output out = fresh();
        cfl_adaptive_luma_subsampling_422_hbd_c(
            in.data(),
            static_cast<int>(stride),
            out.data(),
            s.w,
            s.h,
            3
        );
        results.push_back(std::move(out));
    }
    // The per-size functions, which wrap the static kernels.
    if (s.is_tx) {
        auto const tx = static_cast<TX_SIZE>(s.tx);
        av2_cfl_subsample_hbd_fn fn = nullptr;
        if (format == ChromaFormat::Yuv444) {
            fn = av2_cfl_get_luma_subsampling_444_hbd_c(tx);
        } else if (format == ChromaFormat::Yuv422) {
            fn =
                filter == CflFilter::Default ? av2_cfl_get_luma_subsampling_422_hbd_c(tx) : nullptr;
        } else if (filter == CflFilter::Default) {
            fn = av2_cfl_get_luma_subsampling_420_hbd_c(tx);
        } else if (filter == CflFilter::Filter121) {
            fn = av2_cfl_get_luma_subsampling_420_hbd_121_c(tx);
        } else {
            fn = av2_cfl_get_luma_subsampling_420_hbd_colocated_c(tx);
        }
        if (fn != nullptr) {
            Output out = fresh();
            fn(in.data(), static_cast<int>(stride), out.data());
            results.push_back(std::move(out));
        }
    }
    // cfl_store, which picks the kernel and handles blocks wider than 64.
    AvmBlock block;
    for (int const type : {filter_type, filter == CflFilter::Default ? 3 : filter_type}) {
        block.reset();
        CFL_CTX* cfl = &block.xd->cfl;
        cfl->subsampling_x = sub_x;
        cfl->subsampling_y = sub_y;
        std::fill(std::begin(cfl->recon_buf_q3), std::end(cfl->recon_buf_q3), guard);
        cfl_store(block.xd.get(), cfl, in.data(), static_cast<int>(stride), 0, 0, s.w, s.h, type);
        results.emplace_back(std::begin(cfl->recon_buf_q3), std::end(cfl->recon_buf_q3));
    }
    return results;
}

int test_subsample(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : all_sizes()) {
        for (ChromaFormat const format : formats) {
            int const sub_x = nyav2::subsampling_x(format);
            int const sub_y = nyav2::subsampling_y(format);
            int const ow = s.w >> sub_x;
            int const oh = s.h >> sub_y;
            for (CflFilter const filter : filters) {
                for (BitDepth const depth : depths) {
                    int const max = max_of(depth);
                    for (int pattern = 0; pattern < pattern_count; ++pattern) {
                        ptrdiff_t const stride = s.w + 5;
                        std::vector<Sample> in(static_cast<size_t>(stride * s.h));
                        for (int y = 0; y < s.h; ++y) {
                            for (int x = 0; x < s.w; ++x) {
                                in[static_cast<size_t>((y * stride) + x)] =
                                    static_cast<Sample>(draw(pattern, x, y, max, rng));
                            }
                        }
                        ptrdiff_t const out_stride = ow + 3;
                        std::vector<Sample> ours(static_cast<size_t>(out_stride * oh), guard);
                        nyav2::subsample_luma(
                            ConstPlaneView(in.data(), stride, s.w, s.h),
                            PlaneView(ours.data(), out_stride, ow, oh),
                            format,
                            filter
                        );
                        for (int y = 0; y < oh; ++y) {
                            for (ptrdiff_t x = ow; x < out_stride; ++x) {
                                CHECK(ours[static_cast<size_t>((y * out_stride) + x)] == guard);
                            }
                        }
                        for (Output const& ref :
                             avm_subsample(s, format, filter, in, stride, sub_x, sub_y)) {
                            bool same = true;
                            for (int y = 0; y < oh; ++y) {
                                for (int x = 0; x < ow; ++x) {
                                    same = same
                                           && ours[static_cast<size_t>((y * out_stride) + x)]
                                                  == ref[static_cast<size_t>((y * avm_line) + x)];
                                }
                            }
                            CHECK(same);
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    return cases;
}

// The spec's array L for a block at an aligned position inside a larger luma frame. Our kernel
// sees only the block, so this checks the left and top clamping against the spec's absolute
// `% 64` tests, and that nothing outside the block is read.
int test_subsample_spec(std::mt19937& rng) {
    constexpr int frame_size = 384;
    int cases = 0;
    for (Size const s : all_sizes()) {
        for (ChromaFormat const format : formats) {
            int const sub_x = nyav2::subsampling_x(format);
            int const sub_y = nyav2::subsampling_y(format);
            int const ow = s.w >> sub_x;
            int const oh = s.h >> sub_y;
            for (CflFilter const filter : filters) {
                std::vector<Sample> frame(static_cast<size_t>(frame_size * frame_size));
                for (Sample& v : frame) {
                    v = static_cast<Sample>(rng() % 4096U);
                }
                // A block sits on a multiple of its own size, so also on a multiple of 64
                // when it is that wide.
                for (int const kx : {0, 1, 2}) {
                    for (int const ky : {0, 1, 2}) {
                        int const x0 = kx * s.w;
                        int const y0 = ky * s.h;
                        if (x0 + s.w + 1 > frame_size || y0 + s.h + 1 > frame_size) {
                            continue;
                        }
                        std::vector<int> const spec = spec_luma(
                            frame,
                            frame_size,
                            x0,
                            y0,
                            ow,
                            oh,
                            format,
                            static_cast<int>(filter)
                        );
                        std::vector<Sample> ours(static_cast<size_t>(ow * oh), guard);
                        ConstPlaneView const
                            block(frame.data() + (y0 * frame_size) + x0, frame_size, s.w, s.h);
                        nyav2::subsample_luma(
                            block,
                            PlaneView(ours.data(), ow, ow, oh),
                            format,
                            filter
                        );
                        bool same = true;
                        for (size_t i = 0; i < ours.size(); ++i) {
                            same = same && ours[i] == spec[i];
                        }
                        CHECK(same);
                        ++cases;
                    }
                }
            }
        }
    }
    return cases;
}

// ---------------------------------------------------------------------------------------------
// subtract_block_average, subtract_luma_average, cfl_alpha_from_index, predict_cfl

constexpr int max_q3 = 8 * 4095;

// Fills a Q3 luma buffer (AVM layout) and a view of ours with the same values.
void fill_q3(
    std::vector<uint16_t>& avm_buf,
    int w,
    int h,
    int pattern,
    int max,
    std::mt19937& rng
) {
    std::fill(avm_buf.begin(), avm_buf.end(), guard);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int v = draw(pattern, x, y, 8 * max, rng);
            if (pattern >= 8) {
                v = static_cast<int>(rng() % static_cast<uint32_t>((8 * max) + 1));
            }
            avm_buf[static_cast<size_t>((y * avm_line) + x)] = static_cast<uint16_t>(v);
        }
    }
}

int test_subtract_block_average(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : all_sizes()) {
        if (!s.is_tx) {
            continue;
        }
        auto const fn = av2_cfl_get_subtract_average_fn_c(static_cast<TX_SIZE>(s.tx));
        for (BitDepth const depth : depths) {
            for (int pattern = 0; pattern < pattern_count; ++pattern) {
                std::vector<uint16_t> src(static_cast<size_t>(avm_line * avm_line));
                fill_q3(src, s.w, s.h, pattern, max_of(depth), rng);
                std::vector<int16_t> ref(
                    static_cast<size_t>(avm_line * avm_line),
                    static_cast<int16_t>(guard)
                );
                fn(src.data(), ref.data());

                std::vector<int16_t> ours(
                    static_cast<size_t>(avm_line * avm_line),
                    static_cast<int16_t>(guard)
                );
                nyav2::subtract_block_average(
                    ConstPlaneView(src.data(), avm_line, s.w, s.h),
                    CflAcView(ours.data(), avm_line, s.w, s.h)
                );
                CHECK(ours == ref);
                ++cases;
            }
        }
    }
    return cases;
}

int test_predict(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : all_sizes()) {
        if (!s.is_tx) {
            continue;
        }
        for (BitDepth const depth : depths) {
            int const max = max_of(depth);
            for (int pattern = 0; pattern < pattern_count; ++pattern) {
                // Stored luma, its average, and the DC prediction in the chroma block.
                std::vector<uint16_t> recon(static_cast<size_t>(avm_line * avm_line));
                fill_q3(recon, s.w, s.h, pattern, max, rng);
                int const average =
                    pattern == 0   ? 0
                    : pattern == 1 ? 8 * max
                                   : static_cast<int>(rng() % static_cast<uint32_t>((8 * max) + 1));
                // The DC prediction in the chroma block is uniform, and AVM's SIMD predictors read
                // only its first sample for every row. `noise` is not uniform; only the C
                // predictor, which reads each sample as the spec does, takes that.
                int const dc_value = pattern == 0 ? 0
                                     : pattern == 1
                                         ? max
                                         : static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
                std::vector<Sample> const dc(
                    static_cast<size_t>(s.w * s.h),
                    static_cast<Sample>(dc_value)
                );
                std::vector<Sample> noise(static_cast<size_t>(s.w * s.h));
                for (int y = 0; y < s.h; ++y) {
                    for (int x = 0; x < s.w; ++x) {
                        noise[static_cast<size_t>((y * s.w) + x)] =
                            static_cast<Sample>(draw(pattern, x, y, max, rng));
                    }
                }
                // The AC values both sides must agree on.
                std::vector<int16_t> ac(static_cast<size_t>(avm_line * avm_line), 0);
                nyav2::subtract_luma_average(
                    ConstPlaneView(recon.data(), avm_line, s.w, s.h),
                    CflAcView(ac.data(), avm_line, s.w, s.h),
                    average
                );

                AvmBlock block;
                auto const run = [&](int cfl_idx,
                                     int alpha_idx,
                                     int joint_sign,
                                     int implicit_alpha,
                                     int plane,
                                     int alpha_q3_ours) {
                    block.reset();
                    CFL_CTX* cfl = &block.xd->cfl;
                    std::copy(recon.begin(), recon.end(), cfl->recon_buf_q3);
                    cfl->buf_width = s.w;
                    cfl->buf_height = s.h;
                    cfl->avg_l = static_cast<uint16_t>(average);
                    block.xd->bd = static_cast<int>(depth);
                    block.mbmi.cfl_idx = static_cast<uint8_t>(cfl_idx);
                    block.mbmi.cfl_alpha_idx = static_cast<uint8_t>(alpha_idx);
                    block.mbmi.cfl_alpha_signs = static_cast<int8_t>(joint_sign);
                    block.mbmi.cfl_implicit_alpha[plane - 1] = implicit_alpha;

                    std::vector<Sample> ref = dc;
                    av2_cfl_predict_block(
                        true,
                        false,
                        block.xd.get(),
                        ref.data(),
                        s.w,
                        static_cast<TX_SIZE>(s.tx),
                        plane,
                        false,
                        false,
                        0,
                        0
                    );

                    std::vector<Sample> ours = dc;
                    nyav2::predict_cfl(
                        ConstCflAcView(ac.data(), avm_line, s.w, s.h),
                        PlaneView(ours.data(), s.w, s.w, s.h),
                        alpha_q3_ours,
                        depth
                    );
                    CHECK(ours == ref);
                    ++cases;

                    // The same scaled alpha on a block that is not uniform, against the C
                    // predictor.
                    std::vector<Sample> ref_noise = noise;
                    av2_cfl_predict_hbd_c(
                        ac.data(),
                        ref_noise.data(),
                        s.w,
                        alpha_q3_ours,
                        static_cast<int>(depth),
                        s.w,
                        s.h
                    );
                    std::vector<Sample> ours_noise = noise;
                    nyav2::predict_cfl(
                        ConstCflAcView(ac.data(), avm_line, s.w, s.h),
                        PlaneView(ours_noise.data(), s.w, s.w, s.h),
                        alpha_q3_ours,
                        depth
                    );
                    CHECK(ours_noise == ref_noise);
                    ++cases;
                };

                // Every explicit alpha: all 64 magnitude pairs, all 8 joint signs, both planes.
                // Only the first few patterns cover them all; the rest take a sample.
                bool const all = pattern < 3;
                for (int alpha_idx = 0; alpha_idx < 64; ++alpha_idx) {
                    for (int joint_sign = 0; joint_sign < nyav2::cfl_joint_sign_count;
                         ++joint_sign) {
                        if (!all && ((alpha_idx + joint_sign) % 7) != 0) {
                            continue;
                        }
                        for (int plane = 1; plane <= 2; ++plane) {
                            int const alpha = nyav2::cfl_alpha_from_index(
                                static_cast<uint8_t>(alpha_idx),
                                joint_sign,
                                plane == 1 ? CflPlane::U : CflPlane::V
                            );
                            run(CFL_EXPLICIT,
                                alpha_idx,
                                joint_sign,
                                0,
                                plane,
                                alpha << nyav2::cfl_add_bits_alpha);
                        }
                    }
                }
                // Derived alpha, including the largest magnitude.
                for (int const alpha :
                     {-nyav2::cfl_max_alpha,
                      -300,
                      -64,
                      -1,
                      0,
                      1,
                      33,
                      255,
                      nyav2::cfl_max_alpha}) {
                    run(CFL_DERIVED_ALPHA, 0, 1, alpha, 1, alpha);
                    run(CFL_DERIVED_ALPHA, 0, 1, alpha, 2, alpha);
                }
            }
        }
    }
    return cases;
}

// ---------------------------------------------------------------------------------------------
// Division helpers

// A random value with a random number of significant bits, so that every width of operand is seen.
int32_t random_magnitude(std::mt19937& rng, int max_bits) {
    int const bits = static_cast<int>(rng() % static_cast<uint32_t>(max_bits + 1));
    if (bits == 0) {
        return 0;
    }
    uint32_t const mask = bits >= 32 ? 0xFFFFFFFFU : ((1U << bits) - 1U);
    return static_cast<int32_t>((rng() & mask) | (1U << (bits - 1)));
}

int test_resolve_division(std::mt19937& rng) {
    int cases = 0;
    // AVM rounds the numerator with `N + (1 << (shiftN - 8))` in 32-bit arithmetic, which
    // overflows for |N| above INT32_MAX - 2^22. The spec's Round2 does not wrap.
    constexpr int64_t avm_overflow_start = int64_t{INT32_MAX} - (int64_t{1} << 22);
    auto const check = [&](int32_t n, int32_t d, int shift) {
        int const ours = nyav2::resolve_division(n, d, shift);
        if (std::abs(int64_t{n}) <= avm_overflow_start) {
            int const ref = resolve_divisor_32_CfL(n, d, static_cast<int16_t>(shift));
            CHECK(ours == ref);
        } else {
            // The numerator is as large as it gets: the result is the largest AVM computes for
            // this denominator, or one step more.
            int const below = resolve_divisor_32_CfL(
                n < 0 ? -static_cast<int32_t>(avm_overflow_start)
                      : static_cast<int32_t>(avm_overflow_start),
                d,
                static_cast<int16_t>(shift)
            );
            CHECK(std::abs(ours) >= std::abs(below));
        }
        ++cases;
    };
    for (int shift = 0; shift <= 14; ++shift) {
        for (int const n : {0, 1, -1, 2, 127, 128, 129, 255, 256, 257, INT32_MAX, -INT32_MAX}) {
            for (int const d : {0, 1, 2, 3, 127, 128, 129, 255, 256, 257, INT32_MAX}) {
                check(n, d, shift);
            }
        }
        // The values above hit the overflow boundary. A few thousand random pairs per shift
        // cover the remaining magnitudes; the function is a rounded quotient.
        for (int i = 0; i < 4000; ++i) {
            int32_t n = random_magnitude(rng, 31);
            if ((rng() & 1U) != 0) {
                n = -n;
            }
            check(n, random_magnitude(rng, 31), shift);
        }
        // Operands of similar size, where the quotient is near 2^shift.
        for (int i = 0; i < 2000; ++i) {
            int32_t const d = random_magnitude(rng, 31);
            int32_t const n = d >> (rng() % 3U);
            check(((rng() & 1U) != 0) ? -n : n, d, shift);
        }
    }
    return cases;
}

int test_derive_alpha(std::mt19937& rng) {
    int cases = 0;
    // Sums over random point sets. A point is a luma value (Q0, as `>> 3` leaves it) and a chroma
    // value; the sums stay within 32 bits.
    for (BitDepth const depth : depths) {
        int const max = max_of(depth);
        int const max_count =
            std::min(1 << 14, static_cast<int>(INT32_MAX / (static_cast<int64_t>(max) * max)));
        for (int i = 0; i < 2000; ++i) {
            int const count =
                static_cast<int>(rng() % static_cast<uint32_t>(std::min(max_count, 64) + 1));
            int sum_x = 0;
            int sum_y = 0;
            int sum_xx = 0;
            int sum_xy = 0;
            int const slope_kind = static_cast<int>(rng() % 4U);
            for (int k = 0; k < count; ++k) {
                int const x = static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
                int y = static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
                if (slope_kind == 1) {
                    y = std::clamp(x + static_cast<int>(rng() % 8U) - 4, 0, max);
                } else if (slope_kind == 2) {
                    y = max - x;
                } else if (slope_kind == 3) {
                    y = x / 4;
                }
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_xy += x * y;
            }
            for (int const shift : {0, 3, 8, 14}) {
                int const ours = nyav2::derive_linear_parameters_alpha(
                    sum_x,
                    sum_y,
                    sum_xx,
                    sum_xy,
                    count,
                    shift
                );
                int const ref =
                    derive_linear_parameters_alpha(sum_x, sum_y, sum_xx, sum_xy, count, shift);
                CHECK(ours == ref);
                ++cases;
            }
        }
    }
    return cases;
}

// ---------------------------------------------------------------------------------------------
// cfl_neighbour_luma, cfl_derived_alpha

// Against AVM's fetches, the luma average and the derived alpha (cfl_implicit_fetch_neighbor_luma,
// cfl_calc_luma_dc, cfl_implicit_fetch_neighbor_chroma, cfl_derive_implicit_scaling_factor) for
// blocks inside the picture, where AVM's repeat from the picture width on never starts.
int test_neighbours(std::mt19937& rng) {
    constexpr int luma_size = 256;
    auto cm = std::make_unique<AV2_COMMON>();
    AvmBlock avm;
    int cases = 0;
    int derived_nonzero = 0;
    std::vector<Sample> luma(static_cast<size_t>(luma_size * luma_size));
    std::array<std::vector<Sample>, 2> chroma;
    for (ChromaFormat const format : formats) {
        int const ssx = nyav2::subsampling_x(format);
        int const ssy = nyav2::subsampling_y(format);
        int const cw = luma_size >> ssx;
        int const ch = luma_size >> ssy;
        for (auto& plane : chroma) {
            plane.resize(static_cast<size_t>(cw * ch));
        }
        for (BitDepth const depth : depths) {
            int const max = max_of(depth);
            for (int round = 0; round < 400; ++round) {
                int const pattern = static_cast<int>(rng() % static_cast<uint32_t>(pattern_count));
                for (int y = 0; y < luma_size; ++y) {
                    for (int x = 0; x < luma_size; ++x) {
                        luma[static_cast<size_t>((y * luma_size) + x)] =
                            static_cast<Sample>(draw(pattern, x, y, max, rng));
                    }
                }
                for (int y = 0; y < ch; ++y) {
                    for (int x = 0; x < cw; ++x) {
                        // Chroma that follows luma, so that the fitted line has a slope.
                        int const l =
                            luma[static_cast<size_t>(((y << ssy) * luma_size) + (x << ssx))];
                        int const noise = static_cast<int>(rng() % 9U) - 4;
                        chroma[0][static_cast<size_t>((y * cw) + x)] =
                            static_cast<Sample>(std::clamp((l / 2) + noise, 0, max));
                        chroma[1][static_cast<size_t>((y * cw) + x)] =
                            static_cast<Sample>(std::clamp(max - l + noise, 0, max));
                    }
                }
                for (int k = 0; k < 8; ++k) {
                    int const w = 4 << (rng() % 5U);
                    int const h = 4 << (rng() % 5U);
                    if (w > 4 * h || h > 4 * w) {
                        continue;
                    }
                    // A luma position on an 8-sample grid with room for the reads around it.
                    int const lw = w << ssx;
                    int const lh = h << ssy;
                    int const x = 8
                                  * (1
                                     + static_cast<int>(
                                         rng() % static_cast<uint32_t>((luma_size - lw - 8) / 8)
                                     ));
                    int const y = 8
                                  * (1
                                     + static_cast<int>(
                                         rng() % static_cast<uint32_t>((luma_size - lh - 8) / 8)
                                     ));
                    bool const top_sb = (rng() & 1U) != 0;
                    nyav2::CflPlace const place{
                        .x = x >> ssx,
                        .y = y >> ssy,
                        .width = w,
                        .height = h,
                        .format = format,
                        .filter = filters[rng() % 3U],
                        .depth = depth,
                        .have_above = (rng() % 4U) != 0,
                        .have_left = (rng() % 4U) != 0,
                        .superblock_top = top_sb ? y : y - 8,
                        .coded_width = luma_size,
                        .coded_height = luma_size,
                    };
                    nyav2::CflNeighbours const ours = nyav2::cfl_neighbour_luma(
                        ConstPlaneView(luma.data(), luma_size, luma_size, luma_size),
                        place
                    );
                    avm.reset();
                    MACROBLOCKD& xd = *avm.xd;
                    cm->seq_params.cfl_ds_filter_index = static_cast<uint8_t>(place.filter);
                    xd.bd = static_cast<int>(depth);
                    xd.cfl.subsampling_x = ssx;
                    xd.cfl.subsampling_y = ssy;
                    xd.mi_row = y / 4;
                    xd.mi_col = x / 4;
                    avm.mbmi.chroma_ref_info.mi_row_chroma_base = y / 4;
                    avm.mbmi.chroma_ref_info.mi_col_chroma_base = x / 4;
                    xd.chroma_up_available = place.have_above;
                    xd.chroma_left_available = place.have_left;
                    xd.plane[0].dst.buf = luma.data() + (y * luma_size) + x;
                    xd.plane[0].dst.stride = luma_size;
                    xd.plane[0].dst.width = luma_size;
                    xd.plane[0].dst.height = luma_size;
                    for (int plane = 1; plane <= 2; ++plane) {
                        auto& buffer = chroma[static_cast<size_t>(plane - 1)];
                        xd.plane[plane].dst.buf = buffer.data() + (place.y * cw) + place.x;
                        xd.plane[plane].dst.stride = cw;
                        xd.plane[plane].dst.width = cw;
                        xd.plane[plane].dst.height = ch;
                    }
                    TX_SIZE const tx = get_tx_size(w, h);
                    cfl_implicit_fetch_neighbor_luma(cm.get(), &xd, 0, 0, top_sb ? 1 : 0, lw, lh);
                    cfl_calc_luma_dc(&xd, 0, 0, tx);
                    CHECK(ours.luma_average_q3 == xd.cfl.avg_l);
                    int const step_w = w > 32 ? 2 : 1;
                    int const step_h = h > 32 ? 2 : 1;
                    for (int i = 0; i < w; ++i) {
                        int const ref = place.have_above && i % step_w == 0
                                            ? xd.cfl.recon_yuv_buf_above[0][i] >> 3
                                            : 0;
                        CHECK(ours.above[static_cast<size_t>(i)] == ref);
                    }
                    for (int j = 0; j < h; ++j) {
                        int const ref = place.have_left && j % step_h == 0
                                            ? xd.cfl.recon_yuv_buf_left[0][j] >> 3
                                            : 0;
                        CHECK(ours.left[static_cast<size_t>(j)] == ref);
                    }
                    for (int plane = 1; plane <= 2; ++plane) {
                        cfl_implicit_fetch_neighbor_chroma(cm.get(), &xd, plane, 0, 0, tx);
                        cfl_derive_implicit_scaling_factor(&xd, plane, 0, 0, tx);
                        auto const& buffer = chroma[static_cast<size_t>(plane - 1)];
                        int const alpha = nyav2::cfl_derived_alpha(
                            ConstPlaneView(buffer.data(), cw, cw, ch),
                            place,
                            ours
                        );
                        CHECK(alpha == avm.mbmi.cfl_implicit_alpha[plane - 1]);
                        derived_nonzero += alpha != 0 ? 1 : 0;
                    }
                    ++cases;
                }
            }
        }
    }
    CHECK(derived_nonzero > cases / 2);
    return cases;
}

int test_derive_block_alpha(std::mt19937& rng) {
    int cases = 0;
    for (Size const s : all_sizes()) {
        for (BitDepth const depth : depths) {
            int const max = max_of(depth);
            if (static_cast<int64_t>(s.w) * s.h * max * max > INT32_MAX) {
                continue; // AVM's 32-bit sums overflow; the contract excludes these
            }
            for (int pattern = 0; pattern < pattern_count; ++pattern) {
                std::vector<uint16_t> luma(static_cast<size_t>(avm_line * avm_line));
                fill_q3(luma, s.w, s.h, pattern, max, rng);
                ptrdiff_t const chroma_stride = s.w + 3;
                std::vector<uint16_t> chroma(static_cast<size_t>(chroma_stride * s.h));
                // Chroma follows luma, its inverse, or noise, so that alpha takes many values.
                int const relation = static_cast<int>(rng() % 3U);
                for (int y = 0; y < s.h; ++y) {
                    for (int x = 0; x < s.w; ++x) {
                        int const l = luma[static_cast<size_t>((y * avm_line) + x)] >> 3;
                        int c = draw(pattern, x, y, max, rng);
                        if (pattern >= 8 && relation == 0) {
                            c = std::clamp(l + static_cast<int>(rng() % 9U) - 4, 0, max);
                        } else if (pattern >= 8 && relation == 1) {
                            c = std::clamp((max - l) / 2, 0, max);
                        }
                        chroma[static_cast<size_t>((y * chroma_stride) + x)] =
                            static_cast<uint16_t>(c);
                    }
                }
                int ref = 0;
                cfl_derive_block_implicit_scaling_factor(
                    luma.data(),
                    chroma.data(),
                    s.w,
                    s.h,
                    avm_line,
                    static_cast<int>(chroma_stride),
                    &ref
                );
                int const ours = nyav2::derive_block_alpha(
                    ConstPlaneView(luma.data(), avm_line, s.w, s.h),
                    ConstPlaneView(chroma.data(), chroma_stride, s.w, s.h),
                    depth
                );
                CHECK(ours == ref);
                ++cases;
            }
        }
    }
    return cases;
}

int test_division_scale_shift(std::mt19937& rng) {
    int cases = 0;
    // AVM adds the rounding bias to a 32-bit denominator; that wraps from here on.
    constexpr uint32_t wrap_start = 0xFFFFFFFFU - 0xFFFFU;
    auto const check = [&](uint32_t denom) {
        auto const ours = nyav2::get_division_scale_shift(denom);
        int scale = 0;
        int32_t round = 0;
        int shift = 0;
        // The spec result for the wrapped range is AVM's result one rounding step below it.
        uint32_t const probe = denom >= wrap_start ? 0xFFFDFFFFU : denom;
        get_division_scale_shift(probe, &scale, &round, &shift);
        CHECK(ours.scale == scale);
        CHECK(ours.shift == shift);
        ++cases;
    };
    for (uint32_t d = 1; d < (1U << 20); ++d) {
        check(d);
    }
    for (int bit = 0; bit < 32; ++bit) {
        for (int delta = -40; delta <= 40; ++delta) {
            uint64_t const d =
                (uint64_t{1} << bit) + static_cast<uint64_t>(static_cast<int64_t>(delta));
            if (d >= 1 && d <= 0xFFFFFFFFULL) {
                check(static_cast<uint32_t>(d));
            }
        }
        // Next to the points where the rounding changes the normalised value.
        for (int i = 0; i < 400; ++i) {
            uint64_t const base = (uint64_t{1} << bit) + ((uint64_t{rng()} % (uint64_t{1} << bit)));
            if (base >= 1 && base <= 0xFFFFFFFFULL) {
                check(static_cast<uint32_t>(base));
            }
        }
    }
    // Every denominator below 2^20 and each bit's neighbourhood are already checked.
    // The wrap is the range where AVM's 32-bit bias overflows.
    for (uint32_t d = wrap_start - 100; d != 0; ++d) {
        check(d); // up to and including 0xFFFFFFFF
    }
    return cases;
}

int test_mul_fixed32_adapt(std::mt19937& rng) {
    int cases = 0;
    // gauss_back_substitute with two equations leaves x[0] = C[0][col] - mul_fixed32_adapt(
    // C[0][1], C[1][col], bits); with C[0][col] = 0 that is the negated product.
    auto const check = [&](int32_t a, int32_t b, int shift) {
        int32_t c[MHCCP_NUM_PARAMS][MHCCP_NUM_PARAMS + 1] = {};
        int32_t x[MHCCP_NUM_PARAMS] = {};
        c[0][1] = a;
        c[1][2] = b;
        gauss_back_substitute(x, c, 2, 2, 0, shift);
        int32_t const ref = -x[0];
        CHECK(nyav2::mul_fixed32_adapt(a, b, shift) == ref);
        ++cases;
    };
    constexpr std::array<int32_t, 12> edges =
        {0, 1, -1, 2, 3, 255, 65535, 65536, 1 << 29, 1 << 30, INT32_MAX, -INT32_MAX};
    for (int shift = -2; shift <= 45; ++shift) {
        for (int32_t const a : edges) {
            for (int32_t const b : edges) {
                check(a, b, shift);
                check(-a, b, shift);
            }
        }
    }
    for (int i = 0; i < 20000; ++i) {
        int32_t a = random_magnitude(rng, 31);
        int32_t b = random_magnitude(rng, 31);
        if ((rng() & 1U) != 0) {
            a = -a;
        }
        if ((rng() & 1U) != 0) {
            b = -b;
        }
        check(a, b, static_cast<int>(rng() % 40U) - 2);
    }
    // The shifts the codec uses.
    for (int i = 0; i < 10000; ++i) {
        int32_t a = random_magnitude(rng, 31);
        int32_t b = random_magnitude(rng, 31);
        if ((rng() & 1U) != 0) {
            a = -a;
        }
        check(a, b, (rng() & 1U) != 0 ? 16 : static_cast<int>(rng() % 32U));
    }
    return cases;
}

// ---------------------------------------------------------------------------------------------
// Shape of the API, which AVM has no counterpart for.

void test_api() {
    CHECK(nyav2::cfl_filter_from_index(0) == CflFilter::Default);
    CHECK(nyav2::cfl_filter_from_index(1) == CflFilter::Filter121);
    CHECK(nyav2::cfl_filter_from_index(2) == CflFilter::Colocated);
    CHECK(nyav2::cfl_filter_from_index(3) == CflFilter::Default);

    // Table 6.27 of the specification: (signU, signV) for each cfl_alpha_signs.
    constexpr int table[8][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}, {2, 0}, {2, 1}, {2, 2}};
    for (int js = 0; js < 8; ++js) {
        // alpha index 0x0A: cfl_alpha_u = 1, cfl_alpha_v = 2, so magnitudes 2 and 3.
        auto const alpha_of = [&](int sign, int magnitude) {
            return sign == 0 ? 0 : (sign == 2 ? magnitude : -magnitude);
        };
        CHECK(nyav2::cfl_alpha_from_index(0x0A, js, CflPlane::U) == alpha_of(table[js][0], 2));
        CHECK(nyav2::cfl_alpha_from_index(0x0A, js, CflPlane::V) == alpha_of(table[js][1], 3));
    }

    CHECK(nyav2::is_cfl_luma_region(ConstPlaneView(nullptr, 8, 8, 8), ChromaFormat::Yuv420));
    CHECK(!nyav2::is_cfl_luma_region(ConstPlaneView(nullptr, 8, 7, 8), ChromaFormat::Yuv420));
    CHECK(nyav2::is_cfl_luma_region(ConstPlaneView(nullptr, 8, 8, 7), ChromaFormat::Yuv422));
    CHECK(!nyav2::is_cfl_luma_region(ConstPlaneView(nullptr, 8, 8, 8), ChromaFormat::Yuv400));
    CHECK(
        !nyav2::is_cfl_luma_region(ConstPlaneView(nullptr, 256, 256, 256), ChromaFormat::Yuv444)
    );
    CHECK(nyav2::resolve_division(0, 5, 8) == 0);
    CHECK(nyav2::resolve_division(5, 0, 8) == 0);
}

} // namespace

int main() {
    // cfl_store and av2_cfl_predict_block call through the dispatch table.
    av2_rtcd();
    std::mt19937 rng(20260606);
    test_api();
    int const subsample = test_subsample(rng);
    int const subsample_spec = test_subsample_spec(rng);
    int const average = test_subtract_block_average(rng);
    int const predict = test_predict(rng);
    int const division = test_resolve_division(rng);
    int const alpha = test_derive_alpha(rng);
    int const block_alpha = test_derive_block_alpha(rng);
    int const neighbours = test_neighbours(rng);
    int const scale_shift = test_division_scale_shift(rng);
    int const mul = test_mul_fixed32_adapt(rng);
    std::println(
        "cfl_oracle: subsample {}, subsample vs spec {}, block average {}, predict {}, "
        "resolve_division {}, "
        "alpha {}, block alpha {}, neighbours {}, division scale {}, mul_fixed32_adapt {}",
        subsample,
        subsample_spec,
        average,
        predict,
        division,
        alpha,
        block_alpha,
        neighbours,
        scale_shift,
        mul
    );
    return check_result();
}
