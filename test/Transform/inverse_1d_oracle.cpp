#include "Transform/inverse_1d.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <span>
#include <vector>

// AVM keeps these in av2/common/idct.c without a header. All are `T` symbols in libavm.a.
extern "C" {
using AvmInverse1d = void (*)(int const*, int*, int, int, int, int, int, int);

void inv_transform_1d_c(int const*, int*, int, int, int, int, int, int, int, int);
void inv_txfm_dct2_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_dct2_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_dct2_size16_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_dct2_size32_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_idtx_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_idtx_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_idtx_size16_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_idtx_size32_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_adst_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_adst_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_adst_size16_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fdst_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fdst_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fdst_size16_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_ddtx_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_ddtx_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_ddtx_size16_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fddt_size4_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fddt_size8_c(int const*, int*, int, int, int, int, int, int);
void inv_txfm_fddt_size16_c(int const*, int*, int, int, int, int, int, int);
}

namespace {

using nyav2::Inverse1dParams;
using nyav2::Kernel1d;

struct Case {
    Kernel1d kernel;
    int size;
    AvmInverse1d avm;
    char const* name;
};

constexpr auto cases = std::to_array<Case>({
    {Kernel1d::Dct2, 4, inv_txfm_dct2_size4_c, "dct2_4"},
    {Kernel1d::Dct2, 8, inv_txfm_dct2_size8_c, "dct2_8"},
    {Kernel1d::Dct2, 16, inv_txfm_dct2_size16_c, "dct2_16"},
    {Kernel1d::Dct2, 32, inv_txfm_dct2_size32_c, "dct2_32"},
    {Kernel1d::Idtx, 4, inv_txfm_idtx_size4_c, "idtx_4"},
    {Kernel1d::Idtx, 8, inv_txfm_idtx_size8_c, "idtx_8"},
    {Kernel1d::Idtx, 16, inv_txfm_idtx_size16_c, "idtx_16"},
    {Kernel1d::Idtx, 32, inv_txfm_idtx_size32_c, "idtx_32"},
    {Kernel1d::Adst, 4, inv_txfm_adst_size4_c, "adst_4"},
    {Kernel1d::Adst, 8, inv_txfm_adst_size8_c, "adst_8"},
    {Kernel1d::Adst, 16, inv_txfm_adst_size16_c, "adst_16"},
    {Kernel1d::Fdst, 4, inv_txfm_fdst_size4_c, "fdst_4"},
    {Kernel1d::Fdst, 8, inv_txfm_fdst_size8_c, "fdst_8"},
    {Kernel1d::Fdst, 16, inv_txfm_fdst_size16_c, "fdst_16"},
    {Kernel1d::Ddtx, 4, inv_txfm_ddtx_size4_c, "ddtx_4"},
    {Kernel1d::Ddtx, 8, inv_txfm_ddtx_size8_c, "ddtx_8"},
    {Kernel1d::Ddtx, 16, inv_txfm_ddtx_size16_c, "ddtx_16"},
    {Kernel1d::Fddt, 4, inv_txfm_fddt_size4_c, "fddt_4"},
    {Kernel1d::Fddt, 8, inv_txfm_fddt_size8_c, "fddt_8"},
    {Kernel1d::Fddt, 16, inv_txfm_fddt_size16_c, "fddt_16"},
});

constexpr int max_line = 64;
constexpr int dst_sentinel = 0x5A5A5A5A;
constexpr int random_cases_per_config = 1500;
constexpr int extreme_cases_per_config = 200;
constexpr std::array<int, 3> bit_depths = {8, 10, 12};
// Shifts AVM uses for inverse transforms (inv_tx_shift), plus the smallest legal one.
constexpr std::array<int, 7> shifts = {1, 6, 7, 10, 11, 12, 13};

long compared = 0;

// Runs both implementations on `src` and checks that every element of `dst`, including the
// ones neither writes, is identical.
void compare(Case const& c, std::vector<int> const& src, Inverse1dParams const& p) {
    auto const dst_size = static_cast<size_t>(c.size * p.line);
    std::vector<int> expected(dst_size, dst_sentinel);
    std::vector<int> got(dst_size, dst_sentinel);
    std::vector<int> via_dispatch(dst_size, dst_sentinel);
    std::vector<int> expected_dispatch(dst_size, dst_sentinel);
    c.avm(
        src.data(),
        expected.data(),
        p.shift,
        p.line,
        p.skip_line,
        p.zero_line,
        p.coef_min,
        p.coef_max
    );
    inv_transform_1d_c(
        src.data(),
        expected_dispatch.data(),
        p.shift,
        p.line,
        p.skip_line,
        p.zero_line,
        p.coef_min,
        p.coef_max,
        static_cast<int>(c.kernel),
        std::countr_zero(static_cast<unsigned>(c.size)) - 2
    );
    std::span<nyav2::Coeff const> const input(
        src.data(),
        static_cast<size_t>(c.size * (p.line - p.skip_line))
    );
    switch (c.kernel) {
    case Kernel1d::Dct2:
        nyav2::inverse_dct2(c.size, input, got, p);
        break;
    case Kernel1d::Idtx:
        nyav2::inverse_idtx(c.size, input, got, p);
        break;
    case Kernel1d::Adst:
        nyav2::inverse_adst(c.size, input, got, p);
        break;
    case Kernel1d::Fdst:
        nyav2::inverse_fdst(c.size, input, got, p);
        break;
    case Kernel1d::Ddtx:
        nyav2::inverse_ddtx(c.size, input, got, p);
        break;
    case Kernel1d::Fddt:
        nyav2::inverse_fddt(c.size, input, got, p);
        break;
    }
    nyav2::inverse_transform_1d(c.kernel, c.size, input, via_dispatch, p);
    ++compared;
    bool const same =
        got == expected && via_dispatch == expected_dispatch && expected_dispatch == expected;
    if (!same) {
        std::println(
            stderr,
            "{} mismatch: shift={} line={} skip={} clamp=[{},{}]",
            c.name,
            p.shift,
            p.line,
            p.skip_line,
            p.coef_min,
            p.coef_max
        );
    }
    CHECK(same);
}

} // namespace

int main() {
    std::mt19937 rng(20260209);
    auto const uniform = [&rng](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };

    for (Case const& c : cases) {
        for (int const bd : bit_depths) {
            // Coefficients are clamped to bd + 8 bits before the first pass, so that is the
            // legal input range. AVM's two passes clamp their output to the same range and
            // to bd + 1 bits.
            int const coef_lo = -(1 << (bd + 7));
            int const coef_hi = (1 << (bd + 7)) - 1;
            std::vector<int> src(static_cast<size_t>(c.size * max_line));

            auto const random_params = [&]() {
                Inverse1dParams p{};
                p.shift =
                    shifts[static_cast<size_t>(uniform(0, static_cast<int>(shifts.size()) - 1))];
                p.line = uniform(1, max_line);
                p.skip_line = uniform(0, 3) == 0 ? p.line : uniform(0, p.line - 1);
                p.zero_line = uniform(0, 32);
                switch (uniform(0, 2)) {
                case 0:
                    p.coef_min = coef_lo;
                    p.coef_max = coef_hi;
                    break;
                case 1:
                    p.coef_min = -(1 << bd);
                    p.coef_max = (1 << bd) - 1;
                    break;
                default: {
                    int const a = uniform(coef_lo, coef_hi);
                    int const b = uniform(coef_lo, coef_hi);
                    p.coef_min = std::min(a, b);
                    p.coef_max = std::max(a, b);
                    break;
                }
                }
                return p;
            };

            for (int n = 0; n < random_cases_per_config; ++n) {
                bool const sparse = uniform(0, 2) == 0;
                for (int& v : src) {
                    v = sparse && uniform(0, 7) != 0 ? 0 : uniform(coef_lo, coef_hi);
                }
                compare(c, src, random_params());
            }

            // Every coefficient at one of the range limits: the largest sums the kernels
            // can see, and the case where intermediate int overflow would first show up.
            for (int n = 0; n < extreme_cases_per_config; ++n) {
                int const pattern = uniform(0, 2);
                for (size_t i = 0; i < src.size(); ++i) {
                    bool const high = pattern == 0   ? uniform(0, 1) == 1
                                      : pattern == 1 ? true
                                                     : (i % 2) == 0;
                    src[i] = high ? coef_hi : coef_lo;
                }
                compare(c, src, random_params());
            }

            // A single non-zero coefficient at every position of a line, every value in
            // {min, -1, 1, max}, so each matrix entry is exercised on its own.
            for (int const impulse : {coef_lo, -1, 1, coef_hi}) {
                for (int pos = 0; pos < c.size; ++pos) {
                    std::ranges::fill(src, 0);
                    src[static_cast<size_t>(pos)] = impulse;
                    Inverse1dParams p = random_params();
                    p.line = uniform(1, max_line);
                    p.skip_line = 0;
                    compare(c, src, p);
                }
            }
        }
    }
    std::println(
        "inverse_1d_oracle: {} comparisons across {} kernel/size pairs",
        compared,
        cases.size()
    );
    return check_result();
}
