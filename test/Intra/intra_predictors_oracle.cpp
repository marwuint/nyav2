#include "Intra/intra_predictors.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <span>
#include <vector>

extern "C" {
#include "config/avm_dsp_rtcd.h"
}

namespace {

using nyav2::BitDepth;
using nyav2::PlaneView;
using nyav2::Sample;

using AvmFn = void (*)(uint16_t*, ptrdiff_t, uint16_t const*, uint16_t const*, int);

enum class Kind {
    Dc,
    DcTop,
    DcLeft,
    Dc128,
    V,
    H,
    Paeth,
    Smooth,
    SmoothV,
    SmoothH,
};

struct Size {
    int w;
    int h;
};

// Every size AVM defines (the rtcd header also lists 2x2, which has no definition).
constexpr std::array<Size, 25> sizes = {{
    {4, 4},   {8, 8},   {16, 16}, {32, 32}, {64, 64}, {4, 8},  {8, 4},  {8, 16}, {16, 8},
    {16, 32}, {32, 16}, {32, 64}, {64, 32}, {4, 16},  {16, 4}, {8, 32}, {32, 8}, {16, 64},
    {64, 16}, {4, 32},  {32, 4},  {8, 64},  {64, 8},  {4, 64}, {64, 4},
}};

constexpr std::array<BitDepth, 3> depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// Neighbour storage: index 0 is above[-1] (top-left); above[i] is at i + 1.
constexpr size_t neighbour_len = 64 + 2;
constexpr uint16_t guard = 0xBEEF;

struct Neighbours {
    std::array<Sample, neighbour_len + 1> above_buf{};
    std::array<Sample, neighbour_len> left{};

    Sample* above() {
        return above_buf.data() + 1;
    }

    Sample top_left() const {
        return above_buf[0];
    }
};

AvmFn avm_function(Kind kind, Size s) {
    // clang-format off
#define AVM_SIZES(NAME)                                                                            \
    if (s.w == 4 && s.h == 4) return avm_highbd_##NAME##_4x4_c;                                    \
    if (s.w == 8 && s.h == 8) return avm_highbd_##NAME##_8x8_c;                                    \
    if (s.w == 16 && s.h == 16) return avm_highbd_##NAME##_16x16_c;                                \
    if (s.w == 32 && s.h == 32) return avm_highbd_##NAME##_32x32_c;                                \
    if (s.w == 64 && s.h == 64) return avm_highbd_##NAME##_64x64_c;                                \
    if (s.w == 4 && s.h == 8) return avm_highbd_##NAME##_4x8_c;                                    \
    if (s.w == 8 && s.h == 4) return avm_highbd_##NAME##_8x4_c;                                    \
    if (s.w == 8 && s.h == 16) return avm_highbd_##NAME##_8x16_c;                                  \
    if (s.w == 16 && s.h == 8) return avm_highbd_##NAME##_16x8_c;                                  \
    if (s.w == 16 && s.h == 32) return avm_highbd_##NAME##_16x32_c;                                \
    if (s.w == 32 && s.h == 16) return avm_highbd_##NAME##_32x16_c;                                \
    if (s.w == 32 && s.h == 64) return avm_highbd_##NAME##_32x64_c;                                \
    if (s.w == 64 && s.h == 32) return avm_highbd_##NAME##_64x32_c;                                \
    if (s.w == 4 && s.h == 16) return avm_highbd_##NAME##_4x16_c;                                  \
    if (s.w == 16 && s.h == 4) return avm_highbd_##NAME##_16x4_c;                                  \
    if (s.w == 8 && s.h == 32) return avm_highbd_##NAME##_8x32_c;                                  \
    if (s.w == 32 && s.h == 8) return avm_highbd_##NAME##_32x8_c;                                  \
    if (s.w == 16 && s.h == 64) return avm_highbd_##NAME##_16x64_c;                                \
    if (s.w == 64 && s.h == 16) return avm_highbd_##NAME##_64x16_c;                                \
    if (s.w == 4 && s.h == 32) return avm_highbd_##NAME##_4x32_c;                                  \
    if (s.w == 32 && s.h == 4) return avm_highbd_##NAME##_32x4_c;                                  \
    if (s.w == 8 && s.h == 64) return avm_highbd_##NAME##_8x64_c;                                  \
    if (s.w == 64 && s.h == 8) return avm_highbd_##NAME##_64x8_c;                                  \
    if (s.w == 4 && s.h == 64) return avm_highbd_##NAME##_4x64_c;                                  \
    if (s.w == 64 && s.h == 4) return avm_highbd_##NAME##_64x4_c;                                  \
    return nullptr
    // clang-format on
    switch (kind) {
    case Kind::Dc: {
        AVM_SIZES(dc_predictor);
    }
    case Kind::DcTop: {
        AVM_SIZES(dc_top_predictor);
    }
    case Kind::DcLeft: {
        AVM_SIZES(dc_left_predictor);
    }
    case Kind::Dc128: {
        AVM_SIZES(dc_128_predictor);
    }
    case Kind::V: {
        AVM_SIZES(v_predictor);
    }
    case Kind::H: {
        AVM_SIZES(h_predictor);
    }
    case Kind::Paeth: {
        AVM_SIZES(paeth_predictor);
    }
    case Kind::Smooth: {
        AVM_SIZES(smooth_predictor);
    }
    case Kind::SmoothV: {
        AVM_SIZES(smooth_v_predictor);
    }
    case Kind::SmoothH: {
        AVM_SIZES(smooth_h_predictor);
    }
    }
    return nullptr;
}

void run_ours(Kind kind, PlaneView dst, Neighbours& n, int w, int h, BitDepth depth) {
    std::span<Sample const> const above(n.above(), static_cast<size_t>(w) + 1);
    std::span<Sample const> const left(n.left.data(), static_cast<size_t>(h) + 1);
    switch (kind) {
    case Kind::Dc:
        nyav2::predict_dc(dst, above, left, depth);
        break;
    case Kind::DcTop:
        nyav2::predict_dc_top(dst, above, left, depth);
        break;
    case Kind::DcLeft:
        nyav2::predict_dc_left(dst, above, left, depth);
        break;
    case Kind::Dc128:
        nyav2::predict_dc_128(dst, above, left, depth);
        break;
    case Kind::V:
        nyav2::predict_v(dst, above, left, depth);
        break;
    case Kind::H:
        nyav2::predict_h(dst, above, left, depth);
        break;
    case Kind::Paeth:
        nyav2::predict_paeth(dst, above, left, n.top_left(), depth);
        break;
    case Kind::Smooth:
        nyav2::predict_smooth(dst, above, left, depth);
        break;
    case Kind::SmoothV:
        nyav2::predict_smooth_v(dst, above, left, depth);
        break;
    case Kind::SmoothH:
        nyav2::predict_smooth_h(dst, above, left, depth);
        break;
    }
}

// Neighbour patterns: 0..4 are fixed extremes, the rest random in range or random extremes.
void fill_neighbours(Neighbours& n, int pattern, int max, std::mt19937& rng) {
    auto const draw = [&](bool is_above) -> Sample {
        switch (pattern) {
        case 0:
            return 0;
        case 1:
            return static_cast<Sample>(max);
        case 2:
            return static_cast<Sample>(is_above ? 0 : max);
        case 3:
            return static_cast<Sample>(is_above ? max : 0);
        case 4:
            return static_cast<Sample>((rng() & 1U) != 0 ? max : 0);
        default:
            return static_cast<Sample>(rng() % static_cast<uint32_t>(max + 1));
        }
    };
    for (Sample& v : n.above_buf) {
        v = draw(true);
    }
    for (Sample& v : n.left) {
        v = draw(false);
    }
}

} // namespace

int main() {
    constexpr std::array kinds = {
        Kind::Dc,
        Kind::DcTop,
        Kind::DcLeft,
        Kind::Dc128,
        Kind::V,
        Kind::H,
        Kind::Paeth,
        Kind::Smooth,
        Kind::SmoothV,
        Kind::SmoothH,
    };
    constexpr int patterns = 5 + 40;
    std::mt19937 rng(20260101);
    int cases = 0;
    for (Kind const kind : kinds) {
        for (Size const s : sizes) {
            AvmFn const avm = avm_function(kind, s);
            CHECK(avm != nullptr);
            if (avm == nullptr) {
                continue;
            }
            ptrdiff_t const stride = s.w + 5;
            for (BitDepth const depth : depths) {
                int const max = static_cast<int>(nyav2::max_sample(depth));
                for (int pattern = 0; pattern < patterns; ++pattern) {
                    Neighbours n;
                    fill_neighbours(n, pattern, max, rng);
                    size_t const total = static_cast<size_t>(stride * s.h);
                    std::vector<uint16_t> ref(total, guard);
                    std::vector<uint16_t> ours(total, guard);
                    avm(ref.data(), stride, n.above(), n.left.data(), static_cast<int>(depth));
                    run_ours(kind, PlaneView(ours.data(), stride, s.w, s.h), n, s.w, s.h, depth);
                    CHECK(ours == ref);
                    ++cases;
                }
            }
        }
    }
    std::println("intra_predictors_oracle: {} cases", cases);
    return check_result();
}
