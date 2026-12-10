#include "Dsp/residual.hpp"

#include <cstdlib>

namespace nyav2 {

void compute_residual(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    for (int y = 0; y < source.height; ++y) {
        Sample const* const from = source.data + (y * source.stride);
        Sample const* const predicted = prediction.data + (y * prediction.stride);
        Residual* const out = residual.data + (y * residual.stride);
        for (int x = 0; x < source.width; ++x) {
            out[x] = static_cast<Residual>(from[x] - predicted[x]);
        }
    }
}

int64_t compute_residual_sse(
    ConstPlaneView const source,
    ConstPlaneView const prediction,
    ResidualView const residual
) {
    int64_t total = 0;
    for (int y = 0; y < source.height; ++y) {
        Sample const* const from = source.data + (y * source.stride);
        Sample const* const predicted = prediction.data + (y * prediction.stride);
        Residual* const out = residual.data + (y * residual.stride);
        for (int x = 0; x < source.width; ++x) {
            int const diff = from[x] - predicted[x];
            out[x] = static_cast<Residual>(diff);
            total += int64_t{diff} * diff;
        }
    }
    return total;
}

uint32_t residual_abs_sum(ConstResidualView const residual) {
    uint32_t total = 0;
    for (int y = 0; y < residual.height; ++y) {
        Residual const* const row = residual.data + (y * residual.stride);
        for (int x = 0; x < residual.width; ++x) {
            total += static_cast<uint32_t>(std::abs(int{row[x]}));
        }
    }
    return total;
}

} // namespace nyav2
