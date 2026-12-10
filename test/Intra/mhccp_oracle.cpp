#include "Common/picture.hpp"
#include "Common/tx_size.hpp"
#include "Intra/cfl.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <print>
#include <random>
#include <vector>

extern "C" {
#include "av2/common/cfl.h"
#include "config/av2_rtcd.h"
}

// MHCCP (cfl_index CFL_MULTI) against AVM's kernels, in 4:2:0: the luma and chroma reference
// fetches, the parameter derivation and the prediction. The extent of the reference, which
// AVM works out from the partition around the block, is the caller's; the encoder
// conformance cases check it against both decoders.

namespace {

using nyav2::BitDepth;
using nyav2::CflFilter;
using nyav2::ChromaFormat;
using nyav2::ConstPlaneView;
using nyav2::MhccpParameters;
using nyav2::MhccpPlace;
using nyav2::MhccpReference;
using nyav2::MhccpSamples;
using nyav2::PlaneView;
using nyav2::Sample;

constexpr int avm_stride = CFL_BUF_LINE * 2;
constexpr int luma_size = 192;
constexpr int chroma_size = luma_size / 2;

// A zeroed AVM block context with the CfL buffers. MACROBLOCKD is large: on the heap.
struct AvmBlock {
    std::unique_ptr<MACROBLOCKD> xd = std::make_unique<MACROBLOCKD>();
    MB_MODE_INFO mbmi{};
    MB_MODE_INFO* mi = &mbmi;

    AvmBlock() {
        std::memset(xd.get(), 0, sizeof(MACROBLOCKD));
        xd->mi = &mi;
    }
};

// Luma that is smooth, noisy or flat, and chroma that is a quadratic of the luma with noise,
// or noise alone, so that the parameters range from degenerate to well conditioned.
void fill(
    std::vector<Sample>& luma,
    std::vector<Sample>& chroma,
    BitDepth depth,
    std::mt19937& rng
) {
    int const max = static_cast<int>(nyav2::max_sample(depth));
    int const kind = static_cast<int>(rng() % 4U);
    int const base = static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
    for (int y = 0; y < luma_size; ++y) {
        for (int x = 0; x < luma_size; ++x) {
            int value = base;
            if (kind == 1) {
                value = static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
            } else if (kind >= 2) {
                value =
                    base + ((x * 7 + y * 3) % 61) * max / 128 + static_cast<int>(rng() % 9U) - 4;
            }
            luma[static_cast<size_t>((y * luma_size) + x)] =
                static_cast<Sample>(std::clamp(value, 0, max));
        }
    }
    int const a = static_cast<int>(rng() % 65U) - 32;
    int const b = static_cast<int>(rng() % 33U) - 16;
    for (int y = 0; y < chroma_size; ++y) {
        for (int x = 0; x < chroma_size; ++x) {
            int const l = luma[static_cast<size_t>((2 * y * luma_size) + (2 * x))];
            int value = static_cast<int>(rng() % static_cast<uint32_t>(max + 1));
            if (kind != 1) {
                int64_t const square = int64_t{l} * l / (max + 1);
                value = (max / 2) + (a * (l - (max / 2)) / 16) + static_cast<int>(b * square / 64)
                        + static_cast<int>(rng() % 5U) - 2;
            }
            chroma[static_cast<size_t>((y * chroma_size) + x)] =
                static_cast<Sample>(std::clamp(value, 0, max));
        }
    }
}

int test_mhccp(std::mt19937& rng) {
    constexpr std::array<int, 4> sizes = {4, 8, 16, 32};
    constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};
    constexpr std::array<CflFilter, 3> filters = {
        CflFilter::Default,
        CflFilter::Filter121,
        CflFilter::Colocated,
    };
    std::vector<Sample> luma(static_cast<size_t>(luma_size * luma_size));
    std::vector<Sample> chroma(static_cast<size_t>(chroma_size * chroma_size));
    std::vector<uint16_t> avm_luma(static_cast<size_t>(avm_stride * avm_stride));
    std::vector<uint16_t> avm_chroma(static_cast<size_t>(avm_stride * avm_stride));
    AvmBlock avm;
    auto reference = std::make_unique<MhccpReference>();
    auto reference_chroma = std::make_unique<MhccpSamples>();
    int cases = 0;
    int nontrivial = 0;
    BitDepth depth = BitDepth::Eight;
    for (int round = 0; round < 6000; ++round) {
        if (round % 8 == 0) {
            depth = depths[rng() % depths.size()];
            fill(luma, chroma, depth, rng);
        }
        int const w = sizes[rng() % sizes.size()];
        int const h = sizes[rng() % sizes.size()];
        // Chroma positions on a 4-sample grid with room for the neighbours and the reference.
        int const x = 4 * static_cast<int>(1 + (rng() % 6U));
        int const y = 4 * static_cast<int>(1 + (rng() % 6U));
        int const yl = 2 * y;
        bool const top_of_superblock = (rng() % 3U) == 0;
        MhccpPlace place{
            .block =
                {
                    .x = x,
                    .y = y,
                    .width = w,
                    .height = h,
                    .format = ChromaFormat::Yuv420,
                    .filter = filters[rng() % filters.size()],
                    .depth = depth,
                    .have_above = (rng() % 4U) != 0,
                    .have_left = (rng() % 4U) != 0,
                    .superblock_top =
                        top_of_superblock
                            ? yl
                            : std::max(0, yl - (8 * static_cast<int>(1 + (rng() % 2U)))),
                    .coded_width = luma_size,
                    .coded_height = luma_size,
                },
            .above_right = 4 * static_cast<int>(rng() % static_cast<uint32_t>((w / 4) + 1)),
            .below_left = 4 * static_cast<int>(rng() % static_cast<uint32_t>((h / 4) + 1)),
            .tile_right = 0,
            .tile_bottom = 0,
        };
        // The tile ends at the block, inside the corner reach, or beyond it.
        int const right = 2 * (x + w);
        int const bottom = 2 * (y + h);
        place.tile_right = right + (2 * 4 * static_cast<int>(rng() % 10U));
        place.tile_bottom = bottom + (2 * 4 * static_cast<int>(rng() % 10U));
        ConstPlaneView const luma_view(luma.data(), luma_size, luma_size, luma_size);
        ConstPlaneView const chroma_view(chroma.data(), chroma_size, chroma_size, chroma_size);
        nyav2::mhccp_luma_reference(luma_view, place, *reference);
        MhccpReference const& r = *reference;
        nyav2::mhccp_chroma_reference(chroma_view, place, r, *reference_chroma);
        MhccpSamples const& c = *reference_chroma;

        // AVM's extent (mhccp_implicit_fetch_neighbor_luma), in luma lines and samples.
        int const above_lines = r.above * 2;
        int const left_lines = r.left * 2;
        int const top_right = place.block.have_above ? std::min(2 * place.above_right, 2 * w) : 0;
        int const bottom_left = place.block.have_left ? std::min(2 * place.below_left, 2 * h) : 0;
        int ref_width = std::min(128, left_lines + (2 * w) + top_right);
        if ((2 * x) + (2 * w) + top_right >= place.tile_right) {
            ref_width = place.tile_right - (2 * x) + left_lines;
        }
        int ref_height = std::min(128, above_lines + (2 * h) + bottom_left);
        if (yl + (2 * h) + bottom_left >= place.tile_bottom) {
            ref_height = above_lines + place.tile_bottom - yl;
        }
        ref_width = std::min(ref_width, 128);
        ref_height = std::min(ref_height, 128);
        CHECK(r.width == ref_width / 2 && r.height == ref_height / 2);
        bool const sb_boundary = place.block.superblock_top == yl;
        std::ranges::fill(avm_luma, uint16_t{0});
        std::ranges::fill(avm_chroma, uint16_t{0});
        if (above_lines > 0 || left_lines > 0) {
            av2_mhccp_implicit_fetch_neighbor_luma_420_c(
                luma.data() + ((yl - above_lines) * luma_size) + (2 * x) - left_lines,
                luma_size,
                above_lines,
                left_lines,
                sb_boundary ? 1 : 0,
                ref_width,
                ref_height,
                1,
                static_cast<uint8_t>(place.block.filter),
                2 * w,
                2 * h,
                avm_luma.data(),
                avm_stride
            );
        }
        av2_mhccp_implicit_fetch_neighbor_chroma_c(
            chroma.data() + ((y - r.above) * chroma_size) + x - r.left,
            chroma_size,
            get_tx_size(w, h),
            r.above,
            r.left,
            sb_boundary ? 1 : 0,
            r.width,
            r.height,
            avm_chroma.data()
        );
        // The luma wherever cfl_ref_luma_avail holds; the chroma where the statistics read it.
        // With no neighbours AVM fetches nothing and the parameters predict mid-grey.
        bool const fetched = above_lines > 0 || left_lines > 0;
        int luma_wrong = 0;
        int chroma_wrong = 0;
        for (int i = 0; i < r.height; ++i) {
            for (int j = 0; j < r.width; ++j) {
                bool const available =
                    (i < r.above || j < r.left + w) && (i < r.above + h || j < r.left);
                auto const at = static_cast<size_t>((i * avm_stride) + j);
                auto const ui = static_cast<size_t>(i);
                auto const uj = static_cast<size_t>(j);
                if (fetched && available && r.luma[ui][uj] != avm_luma[at] >> 3U) {
                    ++luma_wrong;
                }
                bool const statistic = i >= 1 && j >= 1 && i < r.height - 1 && j < r.width - 1
                                       && (i < r.above || j < r.left);
                if (statistic && c[ui][uj] != avm_chroma[at]) {
                    ++chroma_wrong;
                }
            }
        }
        CHECK(luma_wrong == 0);
        CHECK(chroma_wrong == 0);

        MACROBLOCKD& xd = *avm.xd;
        xd.bd = static_cast<int>(depth);
        std::memcpy(
            xd.cfl.mhccp_ref_buf_q3[0],
            avm_luma.data(),
            avm_luma.size() * sizeof(uint16_t)
        );
        std::memcpy(
            xd.cfl.mhccp_ref_buf_q3[1],
            avm_chroma.data(),
            avm_chroma.size() * sizeof(uint16_t)
        );
        for (int direction = 0; direction < nyav2::mhccp_directions; ++direction) {
            av2_mhccp_derive_multi_param_hv_c(
                &xd,
                1,
                r.above,
                r.left,
                r.width,
                r.height,
                direction,
                sb_boundary ? 1 : 0
            );
            MhccpParameters const ours = nyav2::mhccp_parameters(r, c, direction, depth);
            bool same = true;
            for (size_t k = 0; k < ours.size(); ++k) {
                same = same && ours[k] == avm.mbmi.mhccp_implicit_param[0][k];
            }
            CHECK(same);
            nontrivial += ours[0] != 0 || ours[1] != 0 ? 1 : 0;

            std::array<Sample, 32 * 32> predicted{};
            std::array<uint16_t, 32 * 32> expected{};
            nyav2::predict_mhccp(r, ours, direction, PlaneView(predicted.data(), w, w, h), depth);
            std::array<int32_t, 3> params = {ours[0], ours[1], ours[2]};
            mhccp_predict_hv_hbd_c(
                xd.cfl.mhccp_ref_buf_q3[0] + r.left + (r.above * avm_stride),
                expected.data(),
                r.above > 0,
                r.left > 0,
                w,
                params.data(),
                static_cast<int>(depth),
                w,
                h,
                direction
            );
            CHECK(
                std::ranges::equal(
                    std::span(predicted).first(static_cast<size_t>(w * h)),
                    std::span(expected).first(static_cast<size_t>(w * h))
                )
            );
            ++cases;
        }
    }
    CHECK(nontrivial > cases / 2);
    return cases;
}

} // namespace

int main() {
    av2_rtcd();
    std::mt19937 rng(20261210);
    int const cases = test_mhccp(rng);
    std::println("mhccp_oracle: {} cases", cases);
    return check_result();
}
