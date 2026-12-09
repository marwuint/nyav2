#include "Dsp/distortion.hpp"
#include "check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using nyav2::BitDepth;
using nyav2::ConstPlaneView;
using nyav2::Sample;

// Every block size for which AVM exports avm_highbd_sadWxH_c.
#define SAD_SIZES(X)                                                                               \
    X(4, 4)                                                                                        \
    X(4, 8)                                                                                        \
    X(4, 16)                                                                                       \
    X(4, 32)                                                                                       \
    X(4, 64)                                                                                       \
    X(8, 4)                                                                                        \
    X(8, 8)                                                                                        \
    X(8, 16)                                                                                       \
    X(8, 32)                                                                                       \
    X(8, 64)                                                                                       \
    X(12, 12)                                                                                      \
    X(12, 20)                                                                                      \
    X(16, 4)                                                                                       \
    X(16, 8)                                                                                       \
    X(16, 16)                                                                                      \
    X(16, 32)                                                                                      \
    X(16, 64)                                                                                      \
    X(20, 12)                                                                                      \
    X(20, 20)                                                                                      \
    X(32, 4)                                                                                       \
    X(32, 8)                                                                                       \
    X(32, 16)                                                                                      \
    X(32, 32)                                                                                      \
    X(32, 64)                                                                                      \
    X(64, 4)                                                                                       \
    X(64, 8)                                                                                       \
    X(64, 16)                                                                                      \
    X(64, 32)                                                                                      \
    X(64, 64)                                                                                      \
    X(64, 128)                                                                                     \
    X(128, 64)                                                                                     \
    X(128, 128)                                                                                    \
    X(128, 256)                                                                                    \
    X(256, 128)                                                                                    \
    X(256, 256)

// Every block size for which AVM exports avm_highbd_{8,10,12}_varianceWxH_c.
#define VARIANCE_SIZES(X)                                                                          \
    X(2, 2)                                                                                        \
    X(2, 4)                                                                                        \
    X(4, 2)                                                                                        \
    X(4, 4)                                                                                        \
    X(4, 8)                                                                                        \
    X(4, 16)                                                                                       \
    X(4, 32)                                                                                       \
    X(4, 64)                                                                                       \
    X(8, 4)                                                                                        \
    X(8, 8)                                                                                        \
    X(8, 16)                                                                                       \
    X(8, 32)                                                                                       \
    X(8, 64)                                                                                       \
    X(16, 4)                                                                                       \
    X(16, 8)                                                                                       \
    X(16, 16)                                                                                      \
    X(16, 32)                                                                                      \
    X(16, 64)                                                                                      \
    X(32, 4)                                                                                       \
    X(32, 8)                                                                                       \
    X(32, 16)                                                                                      \
    X(32, 32)                                                                                      \
    X(32, 64)                                                                                      \
    X(64, 4)                                                                                       \
    X(64, 8)                                                                                       \
    X(64, 16)                                                                                      \
    X(64, 32)                                                                                      \
    X(64, 64)                                                                                      \
    X(64, 128)                                                                                     \
    X(128, 64)                                                                                     \
    X(128, 128)                                                                                    \
    X(128, 256)                                                                                    \
    X(256, 128)                                                                                    \
    X(256, 256)

// The rtcd header is generated per build, so declare the `_c` kernels by hand. Every one is a
// `T` symbol in libavm.a.
extern "C" {
#define DECLARE_SAD(w, h)                                                                          \
    unsigned int avm_highbd_sad##w##x##h##_c(                                                      \
        uint16_t const* src,                                                                       \
        int src_stride,                                                                            \
        uint16_t const* ref,                                                                       \
        int ref_stride                                                                             \
    );
#define DECLARE_VARIANCE_DEPTH(depth, w, h)                                                        \
    uint32_t avm_highbd_##depth##_variance##w##x##h##_c(                                           \
        uint16_t const* src,                                                                       \
        int src_stride,                                                                            \
        uint16_t const* ref,                                                                       \
        int ref_stride,                                                                            \
        uint32_t* sse                                                                              \
    );
#define DECLARE_VARIANCE(w, h)                                                                     \
    DECLARE_VARIANCE_DEPTH(8, w, h)                                                                \
    DECLARE_VARIANCE_DEPTH(10, w, h)                                                               \
    DECLARE_VARIANCE_DEPTH(12, w, h)
SAD_SIZES(DECLARE_SAD)
VARIANCE_SIZES(DECLARE_VARIANCE)
int64_t avm_highbd_sse_c(
    uint16_t const* a,
    int a_stride,
    uint16_t const* b,
    int b_stride,
    int width,
    int height
);
}

using SadFn = unsigned int (*)(uint16_t const*, int, uint16_t const*, int);
using VarianceFn = uint32_t (*)(uint16_t const*, int, uint16_t const*, int, uint32_t*);

struct SadCase {
    int width;
    int height;
    SadFn fn;
};

struct VarianceCase {
    int width;
    int height;
    std::array<VarianceFn, 3> fn; // 8, 10, 12 bits
};

#define SAD_ENTRY(w, h) {w, h, avm_highbd_sad##w##x##h##_c},
#define VARIANCE_ENTRY(w, h)                                                                       \
    {w,                                                                                            \
     h,                                                                                            \
     {avm_highbd_8_variance##w##x##h##_c,                                                          \
      avm_highbd_10_variance##w##x##h##_c,                                                         \
      avm_highbd_12_variance##w##x##h##_c}},

constexpr auto sad_cases = std::to_array<SadCase>({SAD_SIZES(SAD_ENTRY)});
constexpr auto variance_cases = std::to_array<VarianceCase>({VARIANCE_SIZES(VARIANCE_ENTRY)});

constexpr int random_rounds = 12;
constexpr int stride_padding = 7;
constexpr std::array depths{BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

enum class Fill {
    Random,
    ZeroVsMax,
    MaxVsZero,
    CheckerVsInverse
};
constexpr std::array fills{Fill::Random, Fill::ZeroVsMax, Fill::MaxVsZero, Fill::CheckerVsInverse};

// A block inside a padded buffer, so stride > width and the padding is garbage.
struct Block {
    std::vector<Sample> samples;
    ptrdiff_t stride = 0;
    int width = 0;
    int height = 0;

    [[nodiscard]] ConstPlaneView view() const {
        return {samples.data(), stride, width, height};
    }
};

Block make_block(std::mt19937& rng, int width, int height, BitDepth depth, Fill fill, bool second) {
    Block block;
    block.width = width;
    block.height = height;
    block.stride = width + stride_padding;
    block.samples.resize(static_cast<size_t>(block.stride * height));
    Sample const max = nyav2::max_sample(depth);
    for (int y = 0; y < height; ++y) {
        for (ptrdiff_t x = 0; x < block.stride; ++x) {
            bool const inside = x < width;
            Sample value = static_cast<Sample>(rng() % (uint32_t{max} + 1U));
            if (inside) {
                switch (fill) {
                case Fill::Random:
                    break;
                case Fill::ZeroVsMax:
                    value = second ? max : 0;
                    break;
                case Fill::MaxVsZero:
                    value = second ? 0 : max;
                    break;
                case Fill::CheckerVsInverse:
                    value = ((x + y) % 2 == 0) != second ? max : 0;
                    break;
                }
            }
            block.samples[static_cast<size_t>((y * block.stride) + x)] = value;
        }
    }
    return block;
}

void check_sad(std::mt19937& rng) {
    for (SadCase const& c : sad_cases) {
        for (BitDepth const depth : depths) {
            for (Fill const fill : fills) {
                int const rounds = fill == Fill::Random ? random_rounds : 1;
                for (int round = 0; round < rounds; ++round) {
                    Block const a = make_block(rng, c.width, c.height, depth, fill, false);
                    Block const b = make_block(rng, c.width, c.height, depth, fill, true);
                    uint32_t const expected = c.fn(
                        a.samples.data(),
                        static_cast<int>(a.stride),
                        b.samples.data(),
                        static_cast<int>(b.stride)
                    );
                    CHECK(nyav2::sad(a.view(), b.view()) == expected);
                }
            }
        }
    }
}

void check_sse_one(std::mt19937& rng, int width, int height) {
    for (BitDepth const depth : depths) {
        for (Fill const fill : fills) {
            int const rounds = fill == Fill::Random ? random_rounds : 1;
            for (int round = 0; round < rounds; ++round) {
                Block const a = make_block(rng, width, height, depth, fill, false);
                Block const b = make_block(rng, width, height, depth, fill, true);
                int64_t const expected = avm_highbd_sse_c(
                    a.samples.data(),
                    static_cast<int>(a.stride),
                    b.samples.data(),
                    static_cast<int>(b.stride),
                    width,
                    height
                );
                CHECK(nyav2::sse(a.view(), b.view()) == expected);
            }
        }
    }
}

void check_sse(std::mt19937& rng) {
    for (VarianceCase const& c : variance_cases) {
        check_sse_one(rng, c.width, c.height);
    }
    // avm_highbd_sse_c takes any size, so cover odd ones too.
    constexpr std::array<std::array<int, 2>, 6> odd_sizes{{
        {1, 1},
        {3, 5},
        {17, 9},
        {33, 1},
        {1, 33},
        {250, 131},
    }};
    for (auto const& [width, height] : odd_sizes) {
        check_sse_one(rng, width, height);
    }
}

void check_variance(std::mt19937& rng) {
    for (VarianceCase const& c : variance_cases) {
        for (size_t d = 0; d < depths.size(); ++d) {
            BitDepth const depth = depths[d];
            for (Fill const fill : fills) {
                int const rounds = fill == Fill::Random ? random_rounds : 1;
                for (int round = 0; round < rounds; ++round) {
                    Block const a = make_block(rng, c.width, c.height, depth, fill, false);
                    Block const b = make_block(rng, c.width, c.height, depth, fill, true);
                    uint32_t expected_sse = 0;
                    uint32_t const expected_variance = c.fn[d](
                        a.samples.data(),
                        static_cast<int>(a.stride),
                        b.samples.data(),
                        static_cast<int>(b.stride),
                        &expected_sse
                    );
                    nyav2::VarianceResult const got =
                        nyav2::variance(a.view(), b.view(), depth);
                    CHECK(got.variance == expected_variance);
                    CHECK(got.sse == expected_sse);
                }
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20240607);
    check_sad(rng);
    check_sse(rng);
    check_variance(rng);
    return check_result();
}
