#include "Codec/cfl_filter.hpp"
#include "check.hpp"

#include <random>

namespace {

using namespace nyav2;

void identifies_filter(ChromaFormat format, BitDepth depth) {
    auto picture = Picture::create(16, 8 * (1 + subsampling_y(format)), format, 0);
    CHECK(picture.has_value());
    KernelTable const& kernels = select_kernel_table();
    CHECK(choose_cfl_filter(*picture, depth, kernels) == CflFilter::Default);
    std::mt19937 rng{3097}; // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::uniform_int_distribution<int> value(0, max_sample(depth));
    PlaneView const y = picture->plane(0);
    for (int row = 0; row < y.height; ++row) {
        for (auto& sample : y.row(row)) {
            sample = static_cast<Sample>(value(rng));
        }
    }
    for (CflFilter const filter :
         {CflFilter::Default, CflFilter::Filter121, CflFilter::Colocated}) {
        // U follows the filtered luma, V its inverse.
        PlaneView const u = picture->plane(1);
        PlaneView const v = picture->plane(2);
        subsample_luma(y, u, format, filter);
        for (int row = 0; row < u.height; ++row) {
            for (size_t x = 0; x < u.row(row).size(); ++x) {
                u.row(row)[x] /= 8;
                v.row(row)[x] = static_cast<Sample>(max_sample(depth) - u.row(row)[x]);
            }
        }
        CHECK(choose_cfl_filter(*picture, depth, kernels) == filter);
        CHECK(choose_cfl_filter(*picture, depth, kernel_table(CpuLevel::Scalar)) == filter);
    }
}

} // namespace

int main() {
    for (BitDepth const depth : {BitDepth::Eight, BitDepth::Ten}) {
        identifies_filter(ChromaFormat::Yuv420, depth);
        identifies_filter(ChromaFormat::Yuv422, depth);
        for (ChromaFormat const format :
             {ChromaFormat::Yuv400, ChromaFormat::Yuv444, ChromaFormat::Yuv420}) {
            auto picture = Picture::create(7, 7, format, 0);
            CHECK(choose_cfl_filter(*picture, depth, select_kernel_table()) == CflFilter::Default);
        }
    }
    return check_result();
}
