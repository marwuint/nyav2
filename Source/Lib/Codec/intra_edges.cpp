#include "Codec/intra_edges.hpp"

#include "Intra/intra_block.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace nyav2 {

namespace {

constexpr int edge_sample_side = 16;

// Measure the best mode for each setting. Use the source as a proxy for the
// reconstructed edges, with complete top and left extensions. Vertical and
// horizontal prediction provide the same alternatives with every setting.
[[nodiscard]] uint32_t best_error(
    ConstPlaneView luma,
    int x,
    int y,
    IntraEdges edges,
    BitDepth depth,
    KernelTable const& kernels
) {
    constexpr IntraNeighbours neighbours{
        .above = edge_sample_side,
        .left = edge_sample_side,
        .above_right = edge_sample_side,
        .below_left = edge_sample_side,
    };
    constexpr std::array modes{
        PredictionMode::Dc,
        PredictionMode::V,
        PredictionMode::H,
        PredictionMode::D45,
        PredictionMode::D67,
        PredictionMode::D113,
        PredictionMode::D135,
        PredictionMode::D157,
        PredictionMode::D203,
    };
    std::array<Sample, size_t{edge_sample_side} * edge_sample_side> samples{};
    PlaneView const
        prediction(samples.data(), edge_sample_side, edge_sample_side, edge_sample_side);
    ConstPlaneView const block = luma.subview(x, y, edge_sample_side, edge_sample_side);
    uint32_t best = std::numeric_limits<uint32_t>::max();
    IntraKernels const intra = intra_kernels(kernels);
    for (PredictionMode const mode : modes) {
        predict_intra_block(
            prediction,
            luma,
            x,
            y,
            {
                .mode = mode,
                .enable_ibp = edges.ibp,
                .enable_edge_filter = edges.filter,
                .depth = depth,
            },
            neighbours,
            intra
        );
        best = std::min(best, kernels.sad(block, prediction));
    }
    return best;
}

} // namespace

IntraEdges choose_intra_edges(ConstPlaneView luma, BitDepth depth, KernelTable const& kernels) {
    constexpr std::array settings{
        IntraEdges{},
        IntraEdges{.ibp = false},
        IntraEdges{.filter = false},
        IntraEdges{.ibp = false, .filter = false},
    };
    std::array<uint64_t, settings.size()> error{};
    // One interior block every 128 samples. Ties and pictures too small to
    // sample keep both tools enabled.
    for (int y = edge_sample_side; y + (2 * edge_sample_side) <= luma.height; y += 128) {
        for (int x = edge_sample_side; x + (2 * edge_sample_side) <= luma.width; x += 128) {
            for (size_t i = 0; i < settings.size(); ++i) {
                error[i] += best_error(luma, x, y, settings[i], depth, kernels);
            }
        }
    }
    auto const* const best = std::ranges::min_element(error);
    return settings[static_cast<size_t>(best - error.begin())];
}

} // namespace nyav2
