#include "Transform/forward_2d.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

extern "C" {
#include "av2/common/blockd.h"
#include "avm_dsp/txfm_common.h"

// No public header declares the _c variants of these; all are `T` symbols in libavm.a.
void fwd_txfm_c(int16_t const*, tran_low_t*, int, TxfmParam*);
void av2_lossless_fwd_idtx_c(int16_t const*, tran_low_t*, int, TxfmParam*);
void av2_highbd_fwht4x4_c(int16_t const*, tran_low_t*, int);
}

namespace {

using nyav2::BitDepth;
using nyav2::ConstResidualView;
using nyav2::ForwardTransformParams;
using nyav2::TxSize;
using nyav2::TxType;

constexpr int coeff_sentinel = 0x5A5A5A5A;
constexpr int16_t padding_garbage = 32767;
constexpr int random_cases = 12;
constexpr int impulse_cases = 8;
constexpr std::array<BitDepth, 3> bit_depths = {BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve};

long compared = 0;

// Every (size, type) pair AVM can code: the union over intra and inter blocks and all
// reduced-set settings of the types each transform set allows, plus DCT_DCT.
std::set<std::pair<int, int>> avm_legal_pairs() {
    std::set<std::pair<int, int>> pairs;
    for (int size = 0; size < TX_SIZES_ALL; ++size) {
        auto const tx_size = static_cast<TX_SIZE>(size);
        pairs.emplace(size, DCT_DCT);
        for (int is_inter = 0; is_inter <= 1; ++is_inter) {
            for (int reduced = 0; reduced <= 2; ++reduced) {
                TxSetType const set = av2_get_ext_tx_set_type(tx_size, is_inter, reduced);
                uint16_t flags = av2_ext_tx_used_flag[set];
                if (set == EXT_TX_SET_LONG_SIDE_64 || set == EXT_TX_SET_LONG_SIDE_32) {
                    adjust_ext_tx_used_flag(tx_size, set, &flags);
                }
                for (int type = 0; type < TX_TYPES; ++type) {
                    if (av2_ext_tx_used[set][type] != 0 && ((flags >> type) & 1) != 0) {
                        pairs.emplace(size, type);
                    }
                }
            }
        }
    }
    return pairs;
}

struct Residual {
    std::vector<int16_t> data;
    int stride;
    int width;
    int height;

    [[nodiscard]] ConstResidualView view() const {
        return {data.data(), stride, width, height};
    }
};

Residual make_residual(int const width, int const height, std::mt19937& rng) {
    std::uniform_int_distribution<int> padding(0, 7);
    Residual r{{}, width + padding(rng), width, height};
    r.data.assign(static_cast<size_t>(r.stride * height), padding_garbage);
    return r;
}

void fill(Residual& r, auto&& value_at) {
    for (int y = 0; y < r.height; ++y) {
        for (int x = 0; x < r.width; ++x) {
            r.data[static_cast<size_t>((y * r.stride) + x)] = static_cast<int16_t>(value_at(x, y));
        }
    }
}

// The range `forward_transform_2d` documents but, being O(1), does not check: every residual
// of the view lies in [-max_sample, max_sample]. The padding between rows is not residual.
bool residual_in_range(Residual const& residual, BitDepth const depth) {
    int const limit = nyav2::max_sample(depth);
    ConstResidualView const view = residual.view();
    for (int y = 0; y < view.height; ++y) {
        auto const row = view.row(y);
        if (!std::ranges::all_of(row, [limit](int16_t const v) {
                return v >= -limit && v <= limit;
            })) {
            return false;
        }
    }
    return true;
}

void compare_2d(
    Residual const& residual,
    TX_SIZE const avm_size,
    TX_TYPE const avm_type,
    bool const use_ddt,
    BitDepth const depth
) {
    CHECK(residual_in_range(residual, depth));
    TxfmParam avm{};
    avm.tx_type = avm_type;
    avm.tx_size = avm_size;
    avm.use_ddt = use_ddt ? 1 : 0;
    avm.bd = nyav2::bit_count(depth);
    std::vector<tran_low_t> expected(4096, coeff_sentinel);
    fwd_txfm_c(residual.data.data(), expected.data(), residual.stride, &avm);

    ForwardTransformParams const params{
        .tx_size = static_cast<TxSize>(avm_size),
        .tx_type = static_cast<TxType>(avm_type),
        .bit_depth = depth,
        .lossless = false,
        .use_ddt = use_ddt,
    };
    size_t const coded = static_cast<size_t>(
        nyav2::coded_tx_width(params.tx_size) * nyav2::coded_tx_height(params.tx_size)
    );
    std::vector<int> got(coded + 3, coeff_sentinel);
    nyav2::forward_transform_2d(residual.view(), got, params);

    ++compared;
    bool const same =
        std::equal(got.begin(), got.begin() + static_cast<ptrdiff_t>(coded), expected.begin())
        && got[coded] == coeff_sentinel && got[coded + 2] == coeff_sentinel;
    if (!same) {
        std::println(
            stderr,
            "2d mismatch: size={} type={} ddt={} bd={}",
            static_cast<int>(avm_size),
            static_cast<int>(avm_type),
            use_ddt,
            nyav2::bit_count(depth)
        );
    }
    CHECK(same);
}

void run_pair(int const size, int const type, std::mt19937& rng) {
    auto const avm_size = static_cast<TX_SIZE>(size);
    auto const avm_type = static_cast<TX_TYPE>(type);
    int const width = tx_size_wide[avm_size];
    int const height = tx_size_high[avm_size];
    auto const uniform = [&rng](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    for (BitDepth const depth : bit_depths) {
        if (depth == BitDepth::Twelve && (width == 64 || height == 64)) {
            continue; // Overflows `int` in AVM too; the contract rejects it.
        }
        int const limit = nyav2::max_sample(depth);
        for (bool const use_ddt : {false, true}) {
            Residual r = make_residual(width, height, rng);
            for (int n = 0; n < random_cases; ++n) {
                // Alternate between full range, small values and sparse blocks.
                int const kind = n % 3;
                fill(r, [&](int, int) {
                    if (kind == 0) {
                        return uniform(-limit, limit);
                    }
                    if (kind == 1) {
                        return uniform(-8, 8);
                    }
                    return uniform(0, 7) == 0 ? uniform(-limit, limit) : 0;
                });
                compare_2d(r, avm_size, avm_type, use_ddt, depth);
            }
            // Constant, checkerboard and stripe blocks at the range limits.
            fill(r, [&](int, int) {
                return limit;
            });
            compare_2d(r, avm_size, avm_type, use_ddt, depth);
            fill(r, [&](int, int) {
                return -limit;
            });
            compare_2d(r, avm_size, avm_type, use_ddt, depth);
            fill(r, [&](int x, int y) {
                return ((x + y) & 1) != 0 ? limit : -limit;
            });
            compare_2d(r, avm_size, avm_type, use_ddt, depth);
            fill(r, [&](int x, int) {
                return (x & 1) != 0 ? limit : -limit;
            });
            compare_2d(r, avm_size, avm_type, use_ddt, depth);
            fill(r, [&](int, int y) {
                return (y & 1) != 0 ? limit : -limit;
            });
            compare_2d(r, avm_size, avm_type, use_ddt, depth);
            // A single non-zero sample at random positions.
            for (int n = 0; n < impulse_cases; ++n) {
                int const px = uniform(0, width - 1);
                int const py = uniform(0, height - 1);
                int const value = n % 2 == 0 ? limit : -limit;
                fill(r, [&](int x, int y) {
                    return x == px && y == py ? value : 0;
                });
                compare_2d(r, avm_size, avm_type, use_ddt, depth);
            }
        }
    }
}

void run_lossless(std::mt19937& rng) {
    auto const uniform = [&rng](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    for (BitDepth const depth : bit_depths) {
        int const limit = nyav2::max_sample(depth);
        Residual r = make_residual(4, 4, rng);
        for (int n = 0; n < 300; ++n) {
            switch (n % 4) {
            case 0:
                fill(r, [&](int, int) {
                    return uniform(-limit, limit);
                });
                break;
            case 1:
                fill(r, [&](int, int) {
                    return uniform(-3, 3);
                });
                break;
            case 2:
                fill(r, [&](int, int) {
                    return uniform(0, 1) == 0 ? limit : -limit;
                });
                break;
            default:
                fill(r, [&](int, int) {
                    return n % 8 == 3 ? limit : -limit;
                });
                break;
            }
            CHECK(residual_in_range(r, depth));
            std::array<tran_low_t, 16> expected{};
            av2_highbd_fwht4x4_c(r.data.data(), expected.data(), r.stride);
            TxfmParam avm{};
            avm.tx_type = DCT_DCT;
            avm.tx_size = TX_4X4;
            avm.lossless = 1;
            avm.bd = nyav2::bit_count(depth);
            std::array<tran_low_t, 16> expected_2d{};
            fwd_txfm_c(r.data.data(), expected_2d.data(), r.stride, &avm);

            std::array<int, 16> direct{};
            nyav2::forward_wht4x4(r.view(), direct);
            std::array<int, 16> via_2d{};
            nyav2::forward_transform_2d(
                r.view(),
                via_2d,
                {.tx_size = TxSize::Tx4x4,
                 .tx_type = TxType::DctDct,
                 .bit_depth = depth,
                 .lossless = true,
                 .use_ddt = false}
            );
            ++compared;
            CHECK(direct == expected);
            CHECK(expected_2d == expected);
            CHECK(via_2d == expected);
        }

        // Lossless identity, every transform size.
        for (int size = 0; size < TX_SIZES_ALL; ++size) {
            auto const avm_size = static_cast<TX_SIZE>(size);
            Residual big = make_residual(tx_size_wide[avm_size], tx_size_high[avm_size], rng);
            for (int n = 0; n < 6; ++n) {
                fill(big, [&](int, int) {
                    return n < 4 ? uniform(-limit, limit) : (n == 4 ? limit : -limit);
                });
                TxfmParam avm{};
                avm.tx_type = IDTX;
                avm.tx_size = avm_size;
                avm.lossless = 1;
                avm.bd = nyav2::bit_count(depth);
                std::vector<tran_low_t> expected(4096, coeff_sentinel);
                av2_lossless_fwd_idtx_c(big.data.data(), expected.data(), big.stride, &avm);
                std::vector<int> got(static_cast<size_t>(tx_size_2d[avm_size]), coeff_sentinel);
                nyav2::forward_lossless_idtx(big.view(), got, static_cast<TxSize>(avm_size));
                ++compared;
                CHECK(std::equal(got.begin(), got.end(), expected.begin()));
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(20260211);

    auto const legal = avm_legal_pairs();
    // Every pair AVM can code must be one this port has kernels for. The port also has the
    // pairs whose kernels exist but AVM's transform sets never offer (32x32 and 32x64 with a
    // 1D DCT); those are compared with AVM too.
    int supported = 0;
    for (int size = 0; size < TX_SIZES_ALL; ++size) {
        for (int type = 0; type < TX_TYPES; ++type) {
            bool const ours = nyav2::forward_transform_supported(
                static_cast<TxSize>(size),
                static_cast<TxType>(type)
            );
            CHECK(!legal.contains({size, type}) || ours);
            if (ours) {
                run_pair(size, type, rng);
                ++supported;
            }
        }
    }
    run_lossless(rng);
    std::println(
        "forward_2d_oracle: {} comparisons, {} (size, type) pairs ({} of them used by AVM)",
        compared,
        supported,
        legal.size()
    );
    return check_result();
}
