#pragma once

#include "Globals/contracts.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace nyav2 {

// The inner loop of the search for a frame's list of CDEF strengths, SVT-AV1's
// `svt_search_one_dual`: given what each unit costs with the strengths already in the list
// (`best`), what would the frame cost with one more pair of a luma and a chroma strength?
//
// `luma` holds `luma_count` sums of squared errors per unit and `chroma` `chroma_count`, unit
// after unit. For every pair (j, k) the kernel adds, over the units u,
//
//     min( best[u], luma[u][j] + chroma[u][k] )
//
// to `totals[j * chroma_count + k]`. Sums stay below 2^62, so the additions cannot wrap.

[[nodiscard]] constexpr bool cdef_pair_totals_args_valid(
    std::span<uint64_t const> luma,
    std::span<uint64_t const> chroma,
    std::span<uint64_t const> best,
    size_t luma_count,
    size_t chroma_count,
    std::span<uint64_t const> totals
) {
    return luma_count > 0 && chroma_count > 0 && luma.size() == best.size() * luma_count
           && chroma.size() == best.size() * chroma_count
           && totals.size() == luma_count * chroma_count;
}

void cdef_pair_totals(
    std::span<uint64_t const> luma,
    std::span<uint64_t const> chroma,
    std::span<uint64_t const> best,
    size_t luma_count,
    size_t chroma_count,
    std::span<uint64_t> totals
) NY_PRE(cdef_pair_totals_args_valid(luma, chroma, best, luma_count, chroma_count, totals));

// The AVX2 variant (cdef_search_avx2.cpp): the same contract and output.
namespace avx2 {

void cdef_pair_totals(
    std::span<uint64_t const> luma,
    std::span<uint64_t const> chroma,
    std::span<uint64_t const> best,
    size_t luma_count,
    size_t chroma_count,
    std::span<uint64_t> totals
) NY_PRE(cdef_pair_totals_args_valid(luma, chroma, best, luma_count, chroma_count, totals));

} // namespace avx2

// The AVX-512 variant (cdef_search_avx512.cpp): the same contract and output.
namespace avx512 {

void cdef_pair_totals(
    std::span<uint64_t const> luma,
    std::span<uint64_t const> chroma,
    std::span<uint64_t const> best,
    size_t luma_count,
    size_t chroma_count,
    std::span<uint64_t> totals
) NY_PRE(cdef_pair_totals_args_valid(luma, chroma, best, luma_count, chroma_count, totals));

} // namespace avx512

// The kernel the strength decision runs: the scalar one by default, the encoder's dispatch
// table's when it passes it (`cdef_search_kernels` in Kernel/kernel_table.hpp).
struct CdefSearchKernels {
    void (*pair_totals)(
        std::span<uint64_t const>,
        std::span<uint64_t const>,
        std::span<uint64_t const>,
        size_t,
        size_t,
        std::span<uint64_t>
    ) = cdef_pair_totals;
};

} // namespace nyav2
