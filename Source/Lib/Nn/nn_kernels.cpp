#include "Nn/nn_kernels.hpp"

#include <array>
#include <cmath>
#include <numeric>

namespace nyav2 {

// Iterators, not operator[]: with _GLIBCXX_ASSERTIONS an indexed span checks every element,
// which stops GCC from vectorising the loop. The contract has checked the lengths once.

int32_t nn_dot(std::span<int16_t const> a, std::span<int16_t const> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), int32_t{0});
}

void nn_conv_row(
    std::span<int32_t> acc,
    std::span<int16_t const> input,
    std::span<int16_t const> taps,
    int stride
) {
    auto const step = static_cast<ptrdiff_t>(stride);
    ptrdiff_t start = 0;
    for (int32_t& out : acc) {
        out = std::inner_product(taps.begin(), taps.end(), input.begin() + start, out);
        start += step;
    }
}

float nn_dot_f32(std::span<float const> a, std::span<float const> b) {
    std::array<float, 32> sums{};
    auto with = b.begin();
    size_t at = 0;
    for (float const value : a) {
        sums[at] = std::fma(value, *with++, sums[at]);
        at = (at + 1) % sums.size();
    }
    for (size_t half = sums.size() / 2; half > 0; half /= 2) {
        for (size_t j = 0; j < half; ++j) {
            sums[j] += sums[j + half];
        }
    }
    return sums[0];
}

} // namespace nyav2
