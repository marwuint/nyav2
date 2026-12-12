#include "Intra/dip.hpp"

#include "Common/bit_math.hpp"
#include "Intra/dip_pairs.hpp"
#include "Intra/dip_weights.hpp"

#include <algorithm>
#include <bit>

namespace nyav2 {

// Pack the columns of Dip_Weights in pairs. Each multiply-add consumes two features
// and produces a partial sum for each output sample in consecutive 32-bit lanes.
// The last column is paired with zero.
constexpr DipPairs dip_pairs = [] {
    DipPairs out{};
    for (size_t m = 0; m < dip_weights.size(); ++m) {
        for (size_t i = 0; i < dip_weights[m].size(); ++i) {
            for (size_t k = 0; k < dip_weights[m][i].size(); ++k) {
                out[m][k / 2][(2 * i) + (k % 2)] = dip_weights[m][i][k];
            }
        }
    }
    return out;
}();

namespace {

// AV2 spec 7.13.2.4. Four averages along the edge and one beyond it.
void average_edge(std::array<Sample, 11>& features, ConstIntraEdge edge, int length, size_t side) {
    int const down = length / 4;
    for (int i = 0; i < 5; ++i) {
        int sum = 0;
        for (int j = 0; j < down; ++j) {
            sum += edge[(i * down) + j];
        }
        size_t const index = i == 4 ? 9 + side : 1 + (side * 4) + static_cast<size_t>(i);
        features[index] = static_cast<Sample>((sum + (down / 2)) / down);
    }
}

// AV2 spec 7.13.2.6. Write the horizontal interpolation to its final rows in dst,
// then fill the gaps vertically. Both interpolations truncate.
void resample(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    std::array<Sample, 64> const& pred,
    bool transpose
) {
    int const up_x = std::max(1, dst.width / 8);
    int const up_y = std::max(1, dst.height / 8);
    int const down_x = std::max(1, 8 / dst.width);
    int const down_y = std::max(1, 8 / dst.height);
    int const shift_x = std::countr_zero(static_cast<unsigned>(up_x));
    int const shift_y = std::countr_zero(static_cast<unsigned>(up_y));
    for (int i = 0; i < std::min(dst.height, 8); ++i) {
        int const y = ((i + 1) * up_y) - 1;
        auto const row = dst.row(y);
        int start = left[y];
        for (int j = 0; j < std::min(dst.width, 8); ++j) {
            int const r = i * down_y;
            int const c = j * down_x;
            int const end = pred[static_cast<size_t>(transpose ? (c * 8) + r : (r * 8) + c)];
            for (int k = 1; k <= up_x; ++k) {
                row[static_cast<size_t>((j * up_x) + k - 1)] =
                    static_cast<Sample>(asr(((up_x - k) * start) + (k * end), shift_x));
            }
            start = end;
        }
        for (int k = 1; k < up_y; ++k) {
            auto const previous =
                i == 0 ? above.from_origin() : std::span<Sample const>(dst.row(y - up_y));
            auto const between = dst.row(y - up_y + k);
            for (size_t x = 0; x < row.size(); ++x) {
                between[x] =
                    static_cast<Sample>(asr(((up_y - k) * previous[x]) + (k * row[x]), shift_y));
            }
        }
    }
}

} // namespace

// AV2 spec 7.13.2.5. The largest possible product sum fits in a signed 32-bit word.
void dip_matrix(DipFeatures input, DipOutput output, unsigned mode, BitDepth depth) {
    for (size_t i = 0; i < output.size(); ++i) {
        int sum = 0;
        for (size_t k = 0; k < input.size(); ++k) {
            sum += dip_weights[mode][i][k] * input[k];
        }
        output[i] =
            static_cast<Sample>(std::clamp<int>(round_shift(sum, 10), 0, max_sample(depth)));
    }
}

void predict_dip(
    PlaneView dst,
    ConstIntraEdge above,
    ConstIntraEdge left,
    uint8_t dip,
    BitDepth depth,
    DipMatrixFn matrix
) {
    bool const transpose = dip > dip_matrices;
    std::array<Sample, 11> features{};
    features[0] = above[-1];
    average_edge(features, above, dst.width, transpose ? 1 : 0);
    average_edge(features, left, dst.height, transpose ? 0 : 1);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    [[gnu::uninitialized]] std::array<Sample, 64> pred;
    matrix(features, pred, (dip - 1U) % dip_matrices, depth);
    resample(dst, above, left, pred, transpose);
}

} // namespace nyav2
