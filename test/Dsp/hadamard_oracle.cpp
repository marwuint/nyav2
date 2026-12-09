#include "Dsp/hadamard.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::ConstResidualView;
using nyav2::Sample;

// The AVM headers are not included, so the `_c` kernels are declared by hand. Each is a `T`
// symbol in libavm.a.
extern "C" {
void avm_highbd_hadamard_8x8_c(int16_t const* src_diff, ptrdiff_t src_stride, int32_t* coeff);
void avm_highbd_hadamard_16x16_c(int16_t const* src_diff, ptrdiff_t src_stride, int32_t* coeff);
void avm_highbd_hadamard_32x32_c(int16_t const* src_diff, ptrdiff_t src_stride, int32_t* coeff);
int avm_satd_c(int32_t const* coeff, int length);
unsigned int avm_highbd_avg_4x4_c(uint16_t const* s, int p);
unsigned int avm_highbd_avg_8x8_c(uint16_t const* s, int p);
void avm_highbd_minmax_8x8_c(
    uint16_t const* s,
    int p,
    uint16_t const* d,
    int dp,
    int* min,
    int* max
);
}

using AvmHadamard = void (*)(int16_t const*, ptrdiff_t, int32_t*);
using OurHadamard = void (*)(ConstResidualView, std::span<nyav2::Coeff>);
using AvmAvg = unsigned int (*)(uint16_t const*, int);
using OurAvg = uint32_t (*)(ConstPlaneView);

constexpr int random_rounds = 16;
constexpr int stride_padding = 7;
constexpr std::array depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

// Random draws, then the two extremes of the range.
enum class Fill {
    Random,
    Min,
    Max
};
constexpr std::array fills{Fill::Random, Fill::Min, Fill::Max};

// Residuals span the full 12-bit range, which covers 8- and 10-bit inputs too.
constexpr int residual_limit = 4095;
// Largest 32x32 coefficient magnitude (20 bits).
constexpr int32_t coeff_limit = 1 << 20;

// A block inside a padded buffer, so stride > width and the padding is garbage.
struct ResidualBlock {
    std::vector<int16_t> samples;
    ptrdiff_t stride = 0;
    int size = 0;

    [[nodiscard]] ConstResidualView view() const {
        return {samples.data(), stride, size, size};
    }
};

struct PixelBlock {
    std::vector<Sample> samples;
    ptrdiff_t stride = 0;
    int width = 0;
    int height = 0;

    [[nodiscard]] ConstPlaneView view() const {
        return {samples.data(), stride, width, height};
    }
};

int16_t residual_value(std::mt19937& rng, Fill const fill) {
    switch (fill) {
    case Fill::Random:
        return static_cast<int16_t>(
            static_cast<int>(rng() % ((2 * residual_limit) + 1)) - residual_limit
        );
    case Fill::Min:
        return static_cast<int16_t>(-residual_limit);
    case Fill::Max:
        return static_cast<int16_t>(residual_limit);
    }
    return 0;
}

Sample pixel_value(std::mt19937& rng, Sample const max, Fill const fill) {
    switch (fill) {
    case Fill::Random:
        return static_cast<Sample>(rng() % (uint32_t{max} + 1U));
    case Fill::Min:
        return 0;
    case Fill::Max:
        return max;
    }
    return 0;
}

ResidualBlock make_residual(std::mt19937& rng, int const size, Fill const fill) {
    ResidualBlock block;
    block.size = size;
    block.stride = size + stride_padding;
    block.samples.resize(static_cast<size_t>(block.stride * size));
    for (int y = 0; y < size; ++y) {
        for (ptrdiff_t x = 0; x < block.stride; ++x) {
            bool const inside = x < size;
            // Padding is never read by either side, so it gets random residuals.
            int16_t const value =
                inside ? residual_value(rng, fill) : residual_value(rng, Fill::Random);
            block.samples[static_cast<size_t>((y * block.stride) + x)] = value;
        }
    }
    return block;
}

PixelBlock make_pixels(
    std::mt19937& rng,
    int const width,
    int const height,
    BitDepth const depth,
    Fill const fill
) {
    PixelBlock block;
    block.width = width;
    block.height = height;
    block.stride = width + stride_padding;
    block.samples.resize(static_cast<size_t>(block.stride * height));
    Sample const max = nyav2::max_sample(depth);
    for (int y = 0; y < height; ++y) {
        for (ptrdiff_t x = 0; x < block.stride; ++x) {
            bool const inside = x < width;
            Sample const value =
                inside ? pixel_value(rng, max, fill) : pixel_value(rng, max, Fill::Random);
            block.samples[static_cast<size_t>((y * block.stride) + x)] = value;
        }
    }
    return block;
}

void check_hadamard(
    std::mt19937& rng,
    int const size,
    AvmHadamard const avm,
    OurHadamard const ours
) {
    std::vector<int32_t> expected(static_cast<size_t>(size * size));
    std::vector<int32_t> actual(expected.size());
    for (Fill const fill : fills) {
        int const rounds = fill == Fill::Random ? random_rounds : 1;
        for (int round = 0; round < rounds; ++round) {
            ResidualBlock const block = make_residual(rng, size, fill);
            avm(block.samples.data(), block.stride, expected.data());
            ours(block.view(), actual);
            CHECK(actual == expected);
        }
    }
}

void check_satd(std::mt19937& rng) {
    constexpr std::array lengths{16, 64, 256, 1024};
    for (int const length : lengths) {
        for (Fill const fill : fills) {
            int const rounds = fill == Fill::Random ? random_rounds : 1;
            for (int round = 0; round < rounds; ++round) {
                std::vector<int32_t> coeff(static_cast<size_t>(length));
                for (int32_t& value : coeff) {
                    switch (fill) {
                    case Fill::Random:
                        value = static_cast<int32_t>(
                                    rng() % static_cast<uint32_t>((2 * coeff_limit) + 1)
                                )
                                - coeff_limit;
                        break;
                    case Fill::Min:
                        value = -coeff_limit;
                        break;
                    case Fill::Max:
                        value = coeff_limit;
                        break;
                    }
                }
                int const expected = avm_satd_c(coeff.data(), length);
                CHECK(nyav2::satd(coeff) == expected);
            }
        }
    }
}

void check_avg(std::mt19937& rng, int const size, AvmAvg const avm, OurAvg const ours) {
    for (BitDepth const depth : depths) {
        for (Fill const fill : fills) {
            for (int round = 0; round < random_rounds; ++round) {
                PixelBlock const block = make_pixels(rng, size, size, depth, fill);
                unsigned int const expected =
                    avm(block.samples.data(), static_cast<int>(block.stride));
                CHECK(ours(block.view()) == expected);
            }
        }
    }
}

void check_minmax(std::mt19937& rng) {
    for (BitDepth const depth : depths) {
        // Every pairing of fills, so all-max against all-min and identical extremes are covered.
        for (Fill const fill_a : fills) {
            for (Fill const fill_b : fills) {
                for (int round = 0; round < random_rounds; ++round) {
                    PixelBlock const a = make_pixels(rng, 8, 8, depth, fill_a);
                    PixelBlock const b = make_pixels(rng, 8, 8, depth, fill_b);
                    int expected_min = 0;
                    int expected_max = 0;
                    avm_highbd_minmax_8x8_c(
                        a.samples.data(),
                        static_cast<int>(a.stride),
                        b.samples.data(),
                        static_cast<int>(b.stride),
                        &expected_min,
                        &expected_max
                    );
                    nyav2::MinMax const got = nyav2::minmax_8x8(a.view(), b.view());
                    CHECK(got.min == expected_min);
                    CHECK(got.max == expected_max);
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260609);
    check_hadamard(rng, 8, avm_highbd_hadamard_8x8_c, nyav2::hadamard_8x8);
    check_hadamard(rng, 16, avm_highbd_hadamard_16x16_c, nyav2::hadamard_16x16);
    check_hadamard(rng, 32, avm_highbd_hadamard_32x32_c, nyav2::hadamard_32x32);
    check_satd(rng);
    check_avg(rng, 4, avm_highbd_avg_4x4_c, nyav2::avg_4x4);
    check_avg(rng, 8, avm_highbd_avg_8x8_c, nyav2::avg_8x8);
    check_minmax(rng);
    return check_result();
}
