#include "Codec/cfl_filter.hpp"

#include <algorithm>
#include <array>

namespace nyav2 {

namespace {

// Estimate CfL on 8x8 chroma blocks. Fit the slope independently on U and V, using
// the block means as the DC terms so an offset cannot favour one filter.
constexpr int cfl_sample_side = 8;
constexpr int cfl_sample_count = cfl_sample_side * cfl_sample_side;

[[nodiscard]] int64_t prediction_error(
    ConstPlaneView chroma,
    ConstPlaneView luma,
    ConstCflAcView ac,
    BitDepth depth,
    KernelTable const& kernels
) {
    int sum = 0;
    for (int y = 0; y < cfl_sample_side; ++y) {
        for (Sample const value : chroma.row(y)) {
            sum += value;
        }
    }
    std::array<Sample, cfl_sample_count> prediction{};
    prediction.fill(static_cast<Sample>((sum + (cfl_sample_count / 2)) / cfl_sample_count));
    PlaneView const dst(prediction.data(), cfl_sample_side, cfl_sample_side, cfl_sample_side);
    kernels.predict_cfl(ac, dst, derive_block_alpha(luma, chroma, depth), depth);
    return static_cast<int64_t>(kernels.sad(chroma, dst));
}

} // namespace

CflFilter choose_cfl_filter(Picture const& source, BitDepth depth, KernelTable const& kernels) {
    ChromaFormat const format = source.format();
    if (format != ChromaFormat::Yuv420 && format != ChromaFormat::Yuv422) {
        return CflFilter::Default;
    }
    int const sy = 1 + subsampling_y(format);
    std::array<int64_t, 3> errors{};
    std::array<Sample, cfl_sample_count> luma{};
    std::array<int16_t, cfl_sample_count> ac{};
    PlaneView const q3(luma.data(), cfl_sample_side, cfl_sample_side, cfl_sample_side);
    CflAcView const centered(ac.data(), cfl_sample_side, cfl_sample_side, cfl_sample_side);
    // One sample block per 32x32 area, limited to complete visible blocks.
    for (int y = 0; y + (cfl_sample_side * sy) <= source.height(); y += 32) {
        for (int x = 0; x + (cfl_sample_side * 2) <= source.width(); x += 32) {
            ConstPlaneView const block =
                source.plane(0).subview(x, y, cfl_sample_side * 2, cfl_sample_side * sy);
            for (size_t i = 0; i < errors.size(); ++i) {
                kernels.subsample_luma(block, q3, format, static_cast<CflFilter>(i));
                subtract_block_average(q3, centered);
                for (int p = 1; p <= 2; ++p) {
                    ConstPlaneView const chroma =
                        source.plane(p).subview(x / 2, y / sy, cfl_sample_side, cfl_sample_side);
                    errors[i] += prediction_error(chroma, q3, centered, depth, kernels);
                }
            }
        }
    }
    return static_cast<CflFilter>(std::ranges::min_element(errors) - errors.begin());
}

} // namespace nyav2
