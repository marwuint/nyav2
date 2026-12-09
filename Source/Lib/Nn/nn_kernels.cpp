#include "Nn/nn_kernels.hpp"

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

} // namespace nyav2
