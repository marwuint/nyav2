#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace nyav2 {

// -DNYAV2_SEARCH_CENSUS writes sparse per-worker histograms at thread exit.
// Sum rows with the same name and index. No synchronization in the hot path.
template<size_t N>
struct CensusName {
    std::array<char, N> text;

    constexpr explicit(false) CensusName(auto const& name)
        : text(std::to_array(name)) {}
};

CensusName(auto const& name) -> CensusName<sizeof(name)>;

template<CensusName Name, typename Count = size_t>
void census(size_t index = 0, Count count = 1) {
#ifdef NYAV2_SEARCH_CENSUS
    struct Histogram {
        std::array<uint64_t, 256> bins{};

        ~Histogram() {
            for (size_t i = 0; i < bins.size(); ++i) {
                if (bins[i] != 0) {
                    std::fprintf(
                        stderr,
                        "census %s %zu %llu\n",
                        Name.text.data(),
                        i,
                        static_cast<unsigned long long>(bins[i])
                    );
                }
            }
        }
    };

    static thread_local Histogram histogram;
    histogram.bins.at(index) += static_cast<uint64_t>(count);
#else
    static_cast<void>(index);
    static_cast<void>(count);
#endif
}

} // namespace nyav2
