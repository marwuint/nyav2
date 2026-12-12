#include "Codec/intra_edges.hpp"
#include "Intra/intra_block.hpp"
#include "check.hpp"

#include <array>
#include <random>

namespace {

using namespace nyav2;

void identifies_settings(BitDepth depth) {
    constexpr int side = 16;
    constexpr int width = side * 3;
    std::array<Sample, size_t{width} * width> data{};
    PlaneView const luma(data.data(), width, width, width);
    KernelTable const& kernels = select_kernel_table();
    CHECK(choose_intra_edges(luma, depth, kernels) == IntraEdges{});
    std::mt19937 rng(6021); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    std::uniform_int_distribution<int> value(0, max_sample(depth));
    for (Sample& sample : data) {
        sample = static_cast<Sample>(value(rng));
    }
    // A diagonal prediction reads the filtered edges and blends the opposite
    // direction with IBP. Only its own pair of switches gives a perfect match.
    for (bool const ibp : {false, true}) {
        for (bool const filter : {false, true}) {
            IntraEdges const edges{.ibp = ibp, .filter = filter};
            predict_intra_block(
                luma.subview(side, side, side, side),
                luma,
                side,
                side,
                {
                    .mode = PredictionMode::D45,
                    .enable_ibp = ibp,
                    .enable_edge_filter = filter,
                    .depth = depth,
                },
                {.above = side, .left = side, .above_right = side, .below_left = side}
            );
            CHECK(choose_intra_edges(luma, depth, kernels) == edges);
            CHECK(choose_intra_edges(luma, depth, kernel_table(CpuLevel::Scalar)) == edges);
        }
    }
}

} // namespace

int main() {
    identifies_settings(nyav2::BitDepth::Eight);
    identifies_settings(nyav2::BitDepth::Ten);
    return check_result();
}
