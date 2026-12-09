#include "Transform/forward_1d.hpp"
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

// AVM keeps these in av2/encoder/hybrid_fwd_txfm.c without a public header. All are `T`
// symbols in libavm.a.
extern "C" {
using AvmForward1d = void (*)(int const*, int*, int, int, int, int);

void fwd_transform_1d_c(int const*, int*, int, int, int, int, int, int);
void fwd_txfm_dct2_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_dct2_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_dct2_size16_c(int const*, int*, int, int, int, int);
void fwd_txfm_dct2_size32_c(int const*, int*, int, int, int, int);
void fwd_txfm_dct2_size64_c(int const*, int*, int, int, int, int);
void fwd_txfm_idtx_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_idtx_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_idtx_size16_c(int const*, int*, int, int, int, int);
void fwd_txfm_idtx_size32_c(int const*, int*, int, int, int, int);
void fwd_txfm_adst_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_adst_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_adst_size16_c(int const*, int*, int, int, int, int);
void fwd_txfm_fdst_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_fdst_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_fdst_size16_c(int const*, int*, int, int, int, int);
void fwd_txfm_ddtx_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_ddtx_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_ddtx_size16_c(int const*, int*, int, int, int, int);
void fwd_txfm_fddt_size4_c(int const*, int*, int, int, int, int);
void fwd_txfm_fddt_size8_c(int const*, int*, int, int, int, int);
void fwd_txfm_fddt_size16_c(int const*, int*, int, int, int, int);
}

namespace {

using nyav2::Forward1dParams;
using nyav2::Kernel1d;

struct Case {
    Kernel1d kernel;
    int size;
    AvmForward1d avm;
    char const* name;
};

constexpr auto cases = std::to_array<Case>({
    {Kernel1d::Dct2, 4, fwd_txfm_dct2_size4_c, "dct2_4"},
    {Kernel1d::Dct2, 8, fwd_txfm_dct2_size8_c, "dct2_8"},
    {Kernel1d::Dct2, 16, fwd_txfm_dct2_size16_c, "dct2_16"},
    {Kernel1d::Dct2, 32, fwd_txfm_dct2_size32_c, "dct2_32"},
    {Kernel1d::Dct2, 64, fwd_txfm_dct2_size64_c, "dct2_64"},
    {Kernel1d::Idtx, 4, fwd_txfm_idtx_size4_c, "idtx_4"},
    {Kernel1d::Idtx, 8, fwd_txfm_idtx_size8_c, "idtx_8"},
    {Kernel1d::Idtx, 16, fwd_txfm_idtx_size16_c, "idtx_16"},
    {Kernel1d::Idtx, 32, fwd_txfm_idtx_size32_c, "idtx_32"},
    {Kernel1d::Adst, 4, fwd_txfm_adst_size4_c, "adst_4"},
    {Kernel1d::Adst, 8, fwd_txfm_adst_size8_c, "adst_8"},
    {Kernel1d::Adst, 16, fwd_txfm_adst_size16_c, "adst_16"},
    {Kernel1d::Fdst, 4, fwd_txfm_fdst_size4_c, "fdst_4"},
    {Kernel1d::Fdst, 8, fwd_txfm_fdst_size8_c, "fdst_8"},
    {Kernel1d::Fdst, 16, fwd_txfm_fdst_size16_c, "fdst_16"},
    {Kernel1d::Ddtx, 4, fwd_txfm_ddtx_size4_c, "ddtx_4"},
    {Kernel1d::Ddtx, 8, fwd_txfm_ddtx_size8_c, "ddtx_8"},
    {Kernel1d::Ddtx, 16, fwd_txfm_ddtx_size16_c, "ddtx_16"},
    {Kernel1d::Fddt, 4, fwd_txfm_fddt_size4_c, "fddt_4"},
    {Kernel1d::Fddt, 8, fwd_txfm_fddt_size8_c, "fddt_8"},
    {Kernel1d::Fddt, 16, fwd_txfm_fddt_size16_c, "fddt_16"},
});

constexpr int max_line = 64;
constexpr int dst_sentinel = 0x5A5A5A5A;
constexpr int random_cases_per_config = 1500;
constexpr int extreme_cases_per_config = 200;
constexpr std::array<int, 3> bit_depths = {8, 10, 12};
// Shifts AVM uses for forward transforms (fwd_tx_shift), plus 0, which upstream also accepts.
constexpr std::array<int, 7> shifts = {0, 1, 2, 3, 4, 10, 14};

long compared = 0;

// Runs both implementations on `src` and checks that every element of `dst`, including the
// ones neither writes, is identical.
void compare(Case const& c, std::vector<int> const& src, Forward1dParams const& p) {
    auto const dst_size = static_cast<size_t>(c.size * p.line);
    std::vector<int> expected(dst_size, dst_sentinel);
    std::vector<int> expected_dispatch(dst_size, dst_sentinel);
    std::vector<int> got(dst_size, dst_sentinel);
    std::vector<int> via_dispatch(dst_size, dst_sentinel);
    c.avm(src.data(), expected.data(), p.shift, p.line, p.skip_line, p.zero_line);
    fwd_transform_1d_c(
        src.data(),
        expected_dispatch.data(),
        p.shift,
        p.line,
        p.skip_line,
        p.zero_line,
        static_cast<int>(c.kernel),
        std::countr_zero(static_cast<unsigned>(c.size)) - 2
    );
    std::span<nyav2::Coeff const> const input(
        src.data(),
        static_cast<size_t>((c.size * p.line) - p.skip_line)
    );
    switch (c.kernel) {
    case Kernel1d::Dct2:
        nyav2::forward_dct2(c.size, input, got, p);
        break;
    case Kernel1d::Idtx:
        nyav2::forward_idtx(c.size, input, got, p);
        break;
    case Kernel1d::Adst:
        nyav2::forward_adst(c.size, input, got, p);
        break;
    case Kernel1d::Fdst:
        nyav2::forward_fdst(c.size, input, got, p);
        break;
    case Kernel1d::Ddtx:
        nyav2::forward_ddtx(c.size, input, got, p);
        break;
    case Kernel1d::Fddt:
        nyav2::forward_fddt(c.size, input, got, p);
        break;
    }
    nyav2::forward_transform_1d(c.kernel, c.size, input, via_dispatch, p);
    ++compared;
    // The 64-point kernel leaves the outputs [64 - zero_line, 64) unwritten only for a zero_line
    // other than 0 or 32, which the contract rules out. Everything else is written.
    bool const same =
        got == expected && via_dispatch == expected_dispatch && expected_dispatch == expected;
    if (!same) {
        std::println(
            stderr,
            "{} mismatch: shift={} line={} skip={} zero={}",
            c.name,
            p.shift,
            p.line,
            p.skip_line,
            p.zero_line
        );
    }
    CHECK(same);
}

} // namespace

int main() {
    std::mt19937 rng(20260210);
    auto const uniform = [&rng](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };

    for (Case const& c : cases) {
        for (int const bd : bit_depths) {
            if (bd == 12 && c.size == 64) {
                continue; // Sums overflow `int` in AVM too; forward_transform_2d rejects it.
            }
            // The column pass sees residuals of bd + 1 bits; the row pass sees coefficients
            // clamped to bd + 8 bits at most. Cover the larger range for both.
            int const lo = -(1 << (bd + 7));
            int const hi = (1 << (bd + 7)) - 1;
            std::vector<int> src(static_cast<size_t>(c.size * max_line));

            auto const random_params = [&]() {
                Forward1dParams p{};
                p.shift =
                    shifts[static_cast<size_t>(uniform(0, static_cast<int>(shifts.size()) - 1))];
                p.line = uniform(1, max_line);
                p.skip_line = uniform(0, 3) == 0 ? p.line : uniform(0, p.line - 1);
                // zero_line is 0 or 32 upstream, and only the 64-point kernel reads it.
                p.zero_line = uniform(0, 1) * 32;
                return p;
            };

            for (int n = 0; n < random_cases_per_config; ++n) {
                bool const sparse = uniform(0, 2) == 0;
                for (int& v : src) {
                    v = sparse && uniform(0, 7) != 0 ? 0 : uniform(lo, hi);
                }
                compare(c, src, random_params());
            }

            // Every sample at a range limit: the largest sums the kernels can see.
            for (int n = 0; n < extreme_cases_per_config; ++n) {
                int const pattern = uniform(0, 2);
                for (size_t i = 0; i < src.size(); ++i) {
                    bool const high = pattern == 0   ? uniform(0, 1) == 1
                                      : pattern == 1 ? true
                                                     : (i % 2) == 0;
                    src[i] = high ? hi : lo;
                }
                compare(c, src, random_params());
            }

            // A single non-zero sample at every position of the first vector, with every
            // value in {min, -1, 1, max}, so each matrix entry is exercised on its own.
            for (int const impulse : {lo, -1, 1, hi}) {
                for (int pos = 0; pos < c.size; ++pos) {
                    Forward1dParams p = random_params();
                    p.skip_line = 0;
                    std::ranges::fill(src, 0);
                    // Element `pos` of vector 0.
                    src[static_cast<size_t>(pos * p.line)] = impulse;
                    compare(c, src, p);
                }
            }
        }
    }
    std::println(
        "forward_1d_oracle: {} comparisons across {} kernel/size pairs",
        compared,
        cases.size()
    );
    return check_result();
}
